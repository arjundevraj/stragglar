// Spin-wait schedule executor for single-node AllReduce over NVLink (Sec. 6.1).
//
// Each rank runs one persistent kernel per collective; ranks synchronize only through flags in GPU memory.
// Transport is pull-based (the receiver reads over NVLink), per transfer:
//  * direct: data already final in the sender's buffer D is read straight from it; the sender only bumps a head counter.
//  * FIFO: other data is staged by the sender in a FIFO of K slots x SL floats; the receiver reads the slot and returns
//    a credit through the sender's tail counter.
// An exchange with the straggler runs symmetrically over FIFOs (KIND_XCH) or, with direct reads, as reducer + copier.
//
// A program is a list of steps; each step is a set of ops run concurrently by disjoint warp groups. One fused op:
//   acc = (IN ? D[inUnit] : 0) + sum over recv peers;   D[outUnit] = acc (if OUT);   acc -> FIFO of each send peer
// Groups of >= 3 warps that post after every slice reserve one warp for the fence and flag stores.
// The buffer is split into units (8 for ring/rhd/allpairs, 7 for LEAP, 1 for direct); each unit is split across
// C channels (thread blocks) and P pieces, and the schedule runs once per piece so that pieces pipeline.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define MAX_RANKS 8
#define MAX_PEERS 7
#define MAX_STEPS 32
#define MAX_OPS 160
#define MAX_OPS_PER_STEP 8  // two named barriers per op, ids 1..15
#define FLAG_STRIDE 8  // u64s between flags (64B)
#ifndef LZ_UNR
#define LZ_UNR 4  // 16-byte loads in flight per thread per source
#endif

struct Op {
  int8_t nRecv, nSend, nDSend, nUnits;  // nSend: FIFO sends; nDSend: direct sends
  int16_t inUnit, outUnit;
  int8_t recvPeer[MAX_PEERS];
  int8_t sendPeer[MAX_PEERS];
  int8_t dsendPeer[MAX_PEERS];
  uint8_t dRecv;  // bit j: recv j reads the peer's D directly
  int8_t eager;   // direct sends post all slices when the op starts
  int8_t warp0, nWarps;
  int16_t kind;   // op_kind(nRecv, nSend, IN, OUT); op_kind(0, 0, 0, 0) = flags only
};

struct Step {
  int16_t op0, nOps;
};

struct RankProg {
  int32_t nSteps, nOps;
  int32_t nPre;                  // leading pre-work steps, hoisted across pieces (see Algo::nPre)
  Step steps[MAX_STEPS];
  Op ops[MAX_OPS];
};

// Op shapes the executor has a copy loop for: (#recv peers, #FIFO send peers,
// reads D[in], writes D[out]). (0, 0, 0, 0) moves no data (direct sends only).
#define LZ_OP_SHAPES(X) \
  X(0, 0, 0, 0) X(0, 1, 1, 0) X(1, 1, 1, 0) X(1, 0, 1, 1) X(1, 0, 0, 1) X(7, 0, 1, 1) \
  X(1, 1, 1, 1) X(1, 1, 0, 1) X(0, 7, 1, 0) /* final data via FIFO (transport 0) */ \
  X(6, 0, 1, 1) /* direct ReduceScatter: n-2 peers reduce into one unit */ \
  X(1, 7, 1, 1) /* direct_sag over FIFOs: reduce rank 7's unit, fan the sum out to the other 7 */
__host__ __device__ constexpr int op_kind(int nR, int nS, bool in, bool out) {
  return nR * 64 + nS * 4 + in * 2 + out;
}
static constexpr int KIND_XCH = 1023;  // symmetric exchange over FIFOs
static constexpr int KIND_XCHCOPY = 1022;  // same, but this end only copies what comes back (direct_sag's rank 7)
inline bool op_supported(int k) {
#define LZ_X(nr, ns, in, out) if (k == op_kind(nr, ns, in, out)) return true;
  LZ_OP_SHAPES(LZ_X)
#undef LZ_X
  return false;
}

struct ExecArgs {
  float* D;                      // this rank's data buffer
  float* Dpeer[MAX_RANKS];       // every rank's D (direct reads)
  // Each rank's FIFO region [peer][ch][K][SL] holds its outgoing slices; peers read them over NVLink.
  float* fifoLocal;              // my region, indexed by peer
  float* fifoRemote[MAX_RANKS];  // peer's region, block for me
  uint64_t* headIn;              // [src][ch] (written by src)
  uint64_t* headOut[MAX_RANKS];  // &peer.headIn[me][0]
  uint64_t* tailIn;              // [dst][ch] (credits written by dst)
  uint64_t* tailOut[MAX_RANKS];  // &peer.tailIn[me][0]
  uint64_t* cnt;                 // local counters: [0][peer][ch]=sent, [1][peer][ch]=received
  const RankProg* prog;          // used directly when decisionRing is null
  // Runtime schedule selection (PyTorch extension; null in bench.cu): the kernel is launched unconditionally and reads
  // the straggler from decisionRing, host-mapped memory the control plane writes as (call_id << 8 | straggler).
  const RankProg* progBase;      // array of NR programs, indexed by straggler id
  const uint64_t* decisionRing;  // device alias of the pinned ring, or null
  uint64_t* selDev;              // device scratch: block 0 relays the decision
  uint64_t* cpTimes;             // optional host-mapped [slot][2]: globaltimer before/after the decision read (block 0)
  int decSlots;
  uint64_t* entryFlag;           // straggler's slot for me (records when I entered), may be null
  uint64_t epoch;
  size_t U;                      // unit length (floats, multiple of 4)
  int C, P, SL, K, cntStride;
  int bf16;                      // D/FIFO hold bf16 pairs packed in 4-byte words: reduce as bf16
  // Remainder words the unit schedule does not cover; block 0 all-reduces them (tail_allreduce).
  float* remIn;                 // local: [src][2 parity][TAIL_WORDS]
  float* remOut[MAX_RANKS];     // peer p's tailIn[me] base
  uint64_t* remFlagIn;          // local: [src][2 parity] * FLAG_STRIDE
  uint64_t* remFlagOut[MAX_RANKS];
  size_t remOff;                // word offset of the remainder in D
  int nRem;                     // remainder words (0 = none)
  int nRanks;
};
#define TAIL_WORDS 32

// ---------------------------------------------------------------- memory ops
// Flags cross GPUs, so they need .sys scope.
#define LZ_SCOPE "sys"
__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire." LZ_SCOPE ".global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.release." LZ_SCOPE ".global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel." LZ_SCOPE ";" ::: "memory");
}
__device__ __forceinline__ void st_relaxed_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed." LZ_SCOPE ".global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void named_barrier(int id, int nThreads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nThreads) : "memory");
}
__device__ __forceinline__ float4 ld_cg4(const float* p) {
  return __ldcg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ void st4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ void add4(float4& a, const float4 b) {
  a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
}
// The same 16 bytes as 8 bf16: unpack to fp32, add, round back to bf16.
__device__ __forceinline__ float bf16x2_add(float fa, float fb) {
  __nv_bfloat162 a2 = *reinterpret_cast<__nv_bfloat162*>(&fa);
  __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&fb);
  float2 x = __bfloat1622float2(a2), y = __bfloat1622float2(b2);
  x.x += y.x; x.y += y.y;
  __nv_bfloat162 r = __float22bfloat162_rn(x);
  return *reinterpret_cast<float*>(&r);
}
__device__ __forceinline__ void add4_bf16(float4& a, const float4 b) {
  a.x = bf16x2_add(a.x, b.x); a.y = bf16x2_add(a.y, b.y);
  a.z = bf16x2_add(a.z, b.z); a.w = bf16x2_add(a.w, b.w);
}
__device__ __forceinline__ uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// ------------------------------------------------------------- data movement
__host__ __device__ constexpr int atLeast1(int n) { return n > 0 ? n : 1; }

// One unrolled iteration: U float4s per thread, `stride` floats apart, all in bounds.
template <int NRV, int NSD, bool IN, bool OUT, int U>
__device__ __forceinline__ void move_iter(int i, int stride, const float* in, float* out,
                                          const float* const (&rp)[atLeast1(NRV)],
                                          float* const (&sp)[atLeast1(NSD)], bool bf16) {
  float4 acc[U];
  if constexpr (IN) {
#pragma unroll
    for (int u = 0; u < U; ++u) acc[u] = ld_cg4(in + i + u * stride);
  }
#pragma unroll
  for (int j = 0; j < NRV; ++j) {
    float4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = ld_cg4(rp[j] + i + u * stride);
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (IN || j > 0) { if (bf16) add4_bf16(acc[u], v[u]); else add4(acc[u], v[u]); }
      else acc[u] = v[u];
    }
  }
  if constexpr (OUT) {
#pragma unroll
    for (int u = 0; u < U; ++u) st4(out + i + u * stride, acc[u]);
  }
#pragma unroll
  for (int j = 0; j < NSD; ++j)
#pragma unroll
    for (int u = 0; u < U; ++u) st4(sp[j] + i + u * stride, acc[u]);
}

// Move one slice of len floats (multiple of 4) with nThreads worker threads.
template <int NRV, int NSD, bool IN, bool OUT>
__device__ __forceinline__ void move(int tid, int nThreads, int len, const float* in, float* out,
                                     const float* const (&rp)[atLeast1(NRV)],
                                     float* const (&sp)[atLeast1(NSD)], bool bf16) {
  constexpr int U = NRV > 1 ? 2 : LZ_UNR;
  const int stride = nThreads * 4;
  int i = tid * 4;
  for (; i + (U - 1) * stride < len; i += U * stride) move_iter<NRV, NSD, IN, OUT, U>(i, stride, in, out, rp, sp, bf16);
  for (; i < len; i += stride) move_iter<NRV, NSD, IN, OUT, 1>(i, stride, in, out, rp, sp, bf16);
}

// Flags per (peer, channel) count slices. Ordering follows NCCL's Simple protocol: the sender fences, then stores
// the head; receivers poll with relaxed loads and read data with ld.cg.
__device__ __forceinline__ uint64_t ld_relaxed_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed." LZ_SCOPE ".global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_head(const ExecArgs& a, int src, int ch, uint64_t need) {
  const uint64_t* h = a.headIn + ((size_t)src * a.cntStride + ch) * FLAG_STRIDE;
  while (ld_relaxed_sys(h) < need) {}
}
__device__ __forceinline__ void wait_credit(const ExecArgs& a, int dst, int ch, uint64_t need) {
  const uint64_t* tl = a.tailIn + ((size_t)dst * a.cntStride + ch) * FLAG_STRIDE;
  while (ld_relaxed_sys(tl) + a.K < need) {}  // slot free once tail + K >= need
}
__device__ __forceinline__ void post_head(const ExecArgs& a, int dst, int ch, uint64_t v) {
  fence_acq_rel_sys();  // make the whole group's data stores visible first
  st_relaxed_sys(a.headOut[dst] + (size_t)ch * FLAG_STRIDE, v);
}
__device__ __forceinline__ void post_credit(const ExecArgs& a, int src, int ch, uint64_t v) {
  st_relaxed_sys(a.tailOut[src] + (size_t)ch * FLAG_STRIDE, v);
}

// This channel's part of every unit for piece p: channel ch owns a ragged
// 1/C share of the unit (16-byte granularity), split into P near-equal pieces.
struct Piece { size_t base; int len; };
__device__ __forceinline__ Piece piece_of(const ExecArgs& a, int ch, int p) {
  const size_t U4 = a.U / 4;
  const size_t c0 = U4 * ch / a.C * 4, chLen = U4 * (ch + 1) / a.C * 4 - c0;
  const size_t pl = ((chLen + a.P - 1) / a.P + 3) / 4 * 4;
  const size_t off = min((size_t)p * pl, chLen);
  return {c0 + off, (int)min(pl, chLen - off)};
}

// A warp group running one op. Workers wait, move data and (without a post
// warp) post; the post warp, if any, only fences and posts.
struct Grp {
  int tid, nWork, nAll, barWork, barAll;
};

// Per-slice posts, one lane per flag: FIFO heads, credits, then (non-eager)
// direct heads.
template <int NRV, int NSD>
__device__ __forceinline__ void post_slice(const ExecArgs& a, const Op& op, int lane, int ch,
                                           const int (&rPeer)[atLeast1(NRV)], const uint64_t (&rC)[atLeast1(NRV)],
                                           const int (&sPeer)[atLeast1(NSD)], const uint64_t (&sC)[atLeast1(NSD)],
                                           const uint64_t (&dC)[MAX_PEERS], int t) {
#pragma unroll
  for (int j = 0; j < NSD; ++j) if (lane == j) post_head(a, sPeer[j], ch, sC[j] + t + 1);
#pragma unroll
  for (int j = 0; j < NRV; ++j) if (lane == NSD + j) post_credit(a, rPeer[j], ch, rC[j] + t + 1);
  if (!op.eager) {
#pragma unroll
    for (int j = 0; j < MAX_PEERS; ++j)
      if (j < op.nDSend && lane == NSD + NRV + j) post_head(a, op.dsendPeer[j], ch, dC[j] + t + 1);
  }
}

// Execute one op for one piece.
template <int NRV, int NSD, bool IN, bool OUT>
__device__ void run_op_t(const ExecArgs& a, const Op& op, const Piece pc, int ch, const Grp g,
                         uint64_t* sCnt /*[2][8]*/) {
  constexpr int NR1 = atLeast1(NRV), NS1 = atLeast1(NSD);
  const int slicesPerSeg = (pc.len + a.SL - 1) / a.SL;
  const int T = slicesPerSeg * op.nUnits;
  const size_t fifoCh = (size_t)ch * a.K * a.SL;            // one channel's FIFO
  const size_t fifoSrc = (size_t)a.C * a.K * a.SL;          // one source's FIFOs
  const bool postWarp = g.nWork != g.nAll;

  int rPeer[NR1], sPeer[NS1];
  uint64_t rC[NR1], sC[NS1], dC[MAX_PEERS];
  const float* rF[NR1];  // the sender's FIFO block for me, or (direct) its D at this piece
  float* sF[NS1];
#pragma unroll
  for (int j = 0; j < NRV; ++j) {
    rPeer[j] = op.recvPeer[j];
    rC[j] = sCnt[8 + rPeer[j]];
    rF[j] = (op.dRecv >> j & 1) ? a.Dpeer[rPeer[j]] + pc.base : a.fifoRemote[rPeer[j]] + fifoCh;
  }
#pragma unroll
  for (int j = 0; j < NSD; ++j) {
    sPeer[j] = op.sendPeer[j];
    sC[j] = sCnt[sPeer[j]];
    sF[j] = a.fifoLocal + sPeer[j] * fifoSrc + fifoCh;  // stage outgoing slices locally
  }
#pragma unroll
  for (int j = 0; j < MAX_PEERS; ++j) dC[j] = j < op.nDSend ? sCnt[op.dsendPeer[j]] : 0;

  // Data already in D when the op starts: announce every slice before any wait.
  if (op.eager && g.tid == 0 && T > 0) {
    fence_acq_rel_sys();
#pragma unroll
    for (int j = 0; j < MAX_PEERS; ++j)
      if (j < op.nDSend) st_relaxed_sys(a.headOut[op.dsendPeer[j]] + (size_t)ch * FLAG_STRIDE, dC[j] + T);
  }

  if constexpr (NRV > 0 || NSD > 0) {
    if (g.tid >= g.nWork) {  // post warp: one barrier per slice
      for (int t = 0; t < T; ++t) {
        named_barrier(g.barAll, g.nAll);
        post_slice<NRV, NSD>(a, op, g.tid - g.nWork, ch, rPeer, rC, sPeer, sC, dC, t);
      }
      return;
    }
    for (int t = 0; t < T; ++t) {
      const int seg = t / slicesPerSeg;
      const int off = (t % slicesPerSeg) * a.SL;
      const int len = min(a.SL, pc.len - off);
      const float* rp[NR1];
      float* sp[NS1];
#pragma unroll
      for (int j = 0; j < NRV; ++j)
        rp[j] = rF[j] + ((op.dRecv >> j & 1) ? (size_t)(op.outUnit + seg) * a.U + off
                                             : (size_t)((rC[j] + t) % a.K) * a.SL);
#pragma unroll
      for (int j = 0; j < NSD; ++j) sp[j] = sF[j] + (size_t)((sC[j] + t) % a.K) * a.SL;
      const float* in = IN ? a.D + (size_t)(op.inUnit + seg) * a.U + pc.base + off : nullptr;
      float* out = OUT ? a.D + (size_t)(op.outUnit + seg) * a.U + pc.base + off : nullptr;

      // 1) wait (one thread per flag)  2) move data  3) post heads / credits
#pragma unroll
      for (int j = 0; j < NRV; ++j) if (g.tid == j) wait_head(a, rPeer[j], ch, rC[j] + t + 1);
#pragma unroll
      for (int j = 0; j < NSD; ++j) if (g.tid == NRV + j) wait_credit(a, sPeer[j], ch, sC[j] + t + 1);
      named_barrier(g.barWork, g.nWork);
      move<NRV, NSD, IN, OUT>(g.tid, g.nWork, len, in, out, rp, sp, a.bf16 != 0);
      named_barrier(g.barAll, g.nAll);
      if (!postWarp) post_slice<NRV, NSD>(a, op, g.tid, ch, rPeer, rC, sPeer, sC, dC, t);
    }
  }
  if (g.tid == 0) {
#pragma unroll
    for (int j = 0; j < NRV; ++j) sCnt[8 + rPeer[j]] = rC[j] + T;
#pragma unroll
    for (int j = 0; j < NSD; ++j) sCnt[sPeer[j]] = sC[j] + T;
#pragma unroll
    for (int j = 0; j < MAX_PEERS; ++j) if (j < op.nDSend) sCnt[op.dsendPeer[j]] = dC[j] + T;
  }
}

// Symmetric exchange with peer p over FIFOs: push the local unit first, then
// reduce the peer's copy into D. COPY: overwrite D with the peer's finished unit instead.
template <bool COPY>
__device__ void run_xch_fifo(const ExecArgs& a, const Op& op, const Piece pc, int ch, const Grp g,
                             uint64_t* sCnt /*[2][8]*/) {
  const int slicesPerSeg = (pc.len + a.SL - 1) / a.SL;
  const int T = slicesPerSeg * op.nUnits;
  const size_t fifoCh = (size_t)ch * a.K * a.SL, fifoSrc = (size_t)a.C * a.K * a.SL;
  const bool postWarp = g.nWork != g.nAll;
  const int p = op.recvPeer[0];  // == op.sendPeer[0]
  const uint64_t rC = sCnt[8 + p], sC = sCnt[p];
  const bool dRecv = COPY && (op.dRecv & 1);
  const float* rF = dRecv ? a.Dpeer[p] + pc.base : a.fifoRemote[p] + fifoCh;
  float* sF = a.fifoLocal + p * fifoSrc + fifoCh;

  if (g.tid >= g.nWork) {  // post warp: two barriers per slice
    for (int t = 0; t < T; ++t) {
      named_barrier(g.barAll, g.nAll);
      if (g.tid == g.nWork) post_head(a, p, ch, sC + t + 1);
      named_barrier(g.barAll, g.nAll);
      if (g.tid == g.nWork) post_credit(a, p, ch, rC + t + 1);
    }
    return;
  }
  for (int t = 0; t < T; ++t) {
    const int seg = t / slicesPerSeg;
    const int off = (t % slicesPerSeg) * a.SL;
    const int len = min(a.SL, pc.len - off);
    const float* rp[1] = {rF + (dRecv ? (size_t)(op.outUnit + seg) * a.U + off : (size_t)((rC + t) % a.K) * a.SL)};
    float* sp[1] = {sF + (size_t)((sC + t) % a.K) * a.SL};
    const float* in = a.D + (size_t)(op.inUnit + seg) * a.U + pc.base + off;
    float* out = a.D + (size_t)(op.outUnit + seg) * a.U + pc.base + off;
    if (g.tid == 0) wait_credit(a, p, ch, sC + t + 1);
    named_barrier(g.barWork, g.nWork);
    move<0, 1, true, false>(g.tid, g.nWork, len, in, nullptr, rp, sp, a.bf16 != 0);
    named_barrier(g.barAll, g.nAll);
    if (!postWarp && g.tid == 0) post_head(a, p, ch, sC + t + 1);
    if (g.tid == 0) wait_head(a, p, ch, rC + t + 1);
    named_barrier(g.barWork, g.nWork);
    if constexpr (COPY) move<1, 0, false, true>(g.tid, g.nWork, len, in, out, rp, sp, a.bf16 != 0);
    else move<1, 0, true, true>(g.tid, g.nWork, len, in, out, rp, sp, a.bf16 != 0);
    named_barrier(g.barAll, g.nAll);
    if (!postWarp && g.tid == 0) post_credit(a, p, ch, rC + t + 1);
  }
  if (g.tid == 0) { sCnt[8 + p] = rC + T; sCnt[p] = sC + T; }
}

__device__ __forceinline__ void run_op(const ExecArgs& a, const Op& op, const Piece pc, int ch, const Grp g,
                                       uint64_t* sCnt) {
  switch (op.kind) {
#define LZ_CASE(nr, ns, in, out) \
    case op_kind(nr, ns, in, out): run_op_t<nr, ns, in, out>(a, op, pc, ch, g, sCnt); break;
    LZ_OP_SHAPES(LZ_CASE)
#undef LZ_CASE
    case KIND_XCH: run_xch_fifo<false>(a, op, pc, ch, g, sCnt); break;
    case KIND_XCHCOPY: run_xch_fifo<true>(a, op, pc, ch, g, sCnt); break;
    default: __trap();
  }
}

// Pick the program for the straggler chosen by the control plane. Block 0 polls the host-mapped decision and relays
// it to the other blocks, so all C blocks must be co-resident (checked in configure_buffers).
__device__ __forceinline__ const RankProg* select_prog(const ExecArgs& a) {
  if (!a.decisionRing) return a.prog;
  __shared__ int sSel;
  if (threadIdx.x == 0) {
    uint64_t v;
    if (blockIdx.x == 0) {  // the only block that touches PCIe-mapped memory
      const uint64_t* slot = a.decisionRing + (a.epoch % (uint64_t)a.decSlots);
      const uint64_t t0 = globaltimer();
      while (((v = ld_relaxed_sys(slot)) >> 8) != a.epoch) {}
      const uint64_t t1 = globaltimer();
      if (a.cpTimes) { a.cpTimes[(a.epoch % (uint64_t)a.decSlots) * 2] = t0; a.cpTimes[(a.epoch % (uint64_t)a.decSlots) * 2 + 1] = t1; }
      st_release_sys(a.selDev, v);
    } else {
      while (((v = ld_acquire_sys(a.selDev)) >> 8) != a.epoch) {}
    }
    sSel = (int)(v & 0xFF);
  }
  __syncthreads();
  return a.progBase + sSel;
}

// Remainder AllReduce by block 0: push my words to every peer, set a flag, wait for all flags, sum locally.
// Two parity slots suffice: a rank can be at most one call ahead of its peers.
__device__ void tail_allreduce(const ExecArgs& a) {
  const int tid = threadIdx.x;
  const int par = (int)(a.epoch & 1);
  const int n = a.nRem;
  float mine = 0.f;
  if (tid < n) mine = a.D[a.remOff + tid];
  if (tid < n)
    for (int p = 0; p < a.nRanks; ++p)
      a.remOut[p][(size_t)par * TAIL_WORDS + tid] = mine;      // into peer p's slot [me][par]
  __syncthreads();
  if (tid < a.nRanks) {
    fence_acq_rel_sys();
    st_relaxed_sys(a.remFlagOut[tid] + (size_t)par * FLAG_STRIDE, a.epoch);
  }
  if (tid < a.nRanks) {
    const uint64_t* f = a.remFlagIn + ((size_t)tid * 2 + par) * FLAG_STRIDE;
    while (ld_acquire_sys(f) < a.epoch) {}
  }
  __syncthreads();
  if (tid < n) {
    if (a.bf16) {
      float2 acc = make_float2(0.f, 0.f);
      for (int r = 0; r < a.nRanks; ++r) {
        float w = __ldcg(a.remIn + ((size_t)r * 2 + par) * TAIL_WORDS + tid);
        __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&w);
        float2 v = __bfloat1622float2(b2); acc.x += v.x; acc.y += v.y;
      }
      __nv_bfloat162 o = __float22bfloat162_rn(acc);
      a.D[a.remOff + tid] = *reinterpret_cast<float*>(&o);
    } else {
      float acc = 0.f;
      for (int r = 0; r < a.nRanks; ++r) acc += __ldcg(a.remIn + ((size_t)r * 2 + par) * TAIL_WORDS + tid);
      a.D[a.remOff + tid] = acc;
    }
  }
}

__global__ void __launch_bounds__(512, 1) lazy_exec_kernel(ExecArgs a) {
  __shared__ uint64_t sCnt[16];
  __shared__ Step sSteps[MAX_STEPS];
  __shared__ Op sOps[MAX_OPS];
  const int ch = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32;

  // Announce arrival, then wait for the control plane's decision.
  if (ch == 0 && tid == 0 && a.entryFlag) st_release_sys(a.entryFlag, a.epoch);

  a.prog = select_prog(a);
  const int nSteps = a.prog->nSteps, nOps = a.prog->nOps;
  for (int i = tid; i < nSteps; i += blockDim.x) sSteps[i] = a.prog->steps[i];
  for (int i = tid; i < nOps; i += blockDim.x) sOps[i] = a.prog->ops[i];
  if (tid < 16) sCnt[tid] = a.cnt[((size_t)(tid / 8) * 8 + (tid % 8)) * a.cntStride + ch];
  __syncthreads();

  // Run the pre-work steps of every piece first (they overlap the straggler's delay), then the main steps.
  const int nPre = min(a.prog->nPre, nSteps);
  for (int phase = 0; phase < 2; ++phase)
  for (int p = 0; p < a.P; ++p) {
    const Piece pc = piece_of(a, ch, p);
    const int s0 = phase == 0 ? 0 : nPre, s1 = phase == 0 ? nPre : nSteps;
    for (int s = s0; s < s1; ++s) {
      const Step st = sSteps[s];
      for (int k = 0; k < st.nOps; ++k) {
        const Op& op = sOps[st.op0 + k];
        if (warp >= op.warp0 && warp < op.warp0 + op.nWarps) {
          // A group of >= 3 warps that posts heads after each slice gets a dedicated post warp.
          const bool pw = (op.nSend > 0 || (op.nDSend > 0 && !op.eager)) && op.nWarps >= 3;
          Grp g;
          g.tid = tid - op.warp0 * 32;
          g.nAll = op.nWarps * 32;
          g.nWork = pw ? g.nAll - 32 : g.nAll;
          g.barAll = 1 + 2 * k;
          g.barWork = pw ? 2 + 2 * k : g.barAll;
          run_op(a, op, pc, ch, g, sCnt);
        }
      }
      __syncthreads();
    }
  }
  if (tid < 16) a.cnt[((size_t)(tid / 8) * 8 + (tid % 8)) * a.cntStride + ch] = sCnt[tid];
  if (a.nRem > 0 && ch == 0) tail_allreduce(a);
}

// ------------------------------------------------------------ helper kernels
// Test pattern: small integers, exact in fp32 when summed over 8 ranks, different per element.
__device__ __forceinline__ float pattern(int r, size_t i) {
  uint32_t x = (uint32_t)i * 0x9E3779B1u ^ (uint32_t)(i >> 32) * 0x7FEB352Du ^ (uint32_t)(r + 1) * 0x85EBCA77u;
  x ^= x >> 15; x *= 0x2C1B3C6Du; x ^= x >> 12; x *= 0x297A2D39u; x ^= x >> 15;
  return (float)(x & 31u);
}

__global__ void fill_kernel(float* D, int r, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    D[i] = pattern(r, i);
}

// Counts elements that differ from sum_{q<nRanks} pattern(q, i).
__global__ void verify_kernel(const float* D, size_t n, int nRanks, unsigned long long* nBad,
                              unsigned long long* firstBad) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float e = 0.f;
    for (int q = 0; q < nRanks; ++q) e += pattern(q, i);
    if (D[i] != e) {
      atomicAdd(nBad, 1ull);
      atomicMin(firstBad, (unsigned long long)i);
    }
  }
}

// All-to-all flag barrier across ranks (one block of >= nRanks threads).
__global__ void barrier_kernel(uint64_t** barSlots /*[r] -> &ctrl_r.bar[0]*/, int me, int nRanks, uint64_t epoch) {
  int t = threadIdx.x;
  if (t < nRanks) st_release_sys(barSlots[t] + me * FLAG_STRIDE, epoch);
  if (t < nRanks) {
    while (ld_acquire_sys(barSlots[me] + t * FLAG_STRIDE) < epoch) {}
  }
}

// Straggler delay: spin on the global timer, then record how many ranks had
// already entered the collective (i.e. finished any pre-work) at arrival.
__global__ void sleep_kernel(uint64_t ns, const uint64_t* entrySlots, int nRanksToCheck, uint64_t epoch,
                             int* nEnteredAtArrival) {
  uint64_t t0 = globaltimer();
  while (globaltimer() - t0 < ns) {}
  int c = 0;
  for (int r = 0; r < nRanksToCheck; ++r) c += ld_acquire_sys(entrySlots + r * FLAG_STRIDE) >= epoch;
  *nEnteredAtArrival = c;
}

// Marks "rank me has entered the collective" in the straggler's memory.
__global__ void entry_kernel(uint64_t* slot, uint64_t epoch) { st_release_sys(slot, epoch); }

// Rank `me` signals completion to the timing rank.
__global__ void done_kernel(uint64_t* slot, uint64_t epoch) { st_release_sys(slot, epoch); }

// Timing rank waits until every rank has signalled completion.
__global__ void donewait_kernel(const uint64_t* slots, int nRanks, uint64_t epoch) {
  int t = threadIdx.x;
  if (t < nRanks) {
    while (ld_acquire_sys(slots + t * FLAG_STRIDE) < epoch) {}
  }
}
