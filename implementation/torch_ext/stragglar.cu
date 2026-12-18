// Multi-process LEAP AllReduce for torchtitan's DDP gradient reduction (PyTorch extension, Sec. 6).
// Runs the CUDA executor (code/lazy/lazy_kernels.cuh) with transport 0, where only the FIFOs and head/tail flags are
// peer-visible. They live in one torch SymmetricMemory allocation; ExecArgs.D points at the gradient tensor.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <cstdlib>
#include <sched.h>
#include <vector>

#include "../../code/lazy/lazy_kernels.cuh"
#include "../../code/lazy/schedules.h"
#include "control_plane.h"

namespace stragglar {

// ---------------------------------------------------------------- schedules
// variant[s]: this rank's program when rank s is the straggler. Built once at init.
struct Schedules {
  RankProg host[NR];
  RankProg* dev = nullptr;           // device array of NR programs
  int n_warps = 0;
  bool ring_paired = false;          // caps piece length at (K/2)*SL, see plan_pieces
  int n_units = NR - 1;              // 7 for LEAP, 8 for ring/rhd, 1 for direct
  bool has_straggler_role = false;   // false for baselines: all 8 variants identical
};

// Two schedule sets, so one process can use different algorithms on different calls (e.g. Ring on the last bucket).
static constexpr int MAX_SLOTS = 2;
static Schedules g_sched_arr[MAX_SLOTS];
#define g_sched (g_sched_arr[0])
static ControlBlock* g_cb = nullptr;
static int g_rank = -1, g_world = 0;
static uint64_t g_epoch = 0;
static int g_last_sched = -1;              // schedule actually launched, for introspection
static bool g_last_used_cp = false;        // did the last allreduce() go through the control plane
static char* g_cb_dev = nullptr;           // device alias of the SAME shared block (cudaHostRegister)
static size_t g_cb_bytes = 0;
static uint64_t* g_sel_dev = nullptr;      // block 0 relays the decision here
static bool g_cp_started = false;          // this process has (logically) started the control plane
static std::thread g_cp_thread;            // exists only in the deciding process (rank 0)
static std::atomic<bool> g_cp_stop{false};
static uint64_t* g_cp_k_host = nullptr;    // per-process host-mapped [slots][2]: kernel globaltimer before/after the decision read
static uint64_t* g_cp_k_dev = nullptr;
static inline uint64_t* cb_dev_u64(const void* host_field) {   // device alias of a field of the shared block
  return reinterpret_cast<uint64_t*>(g_cb_dev + (reinterpret_cast<const char*>(host_field) - reinterpret_cast<const char*>(g_cb)));
}

// Build all 8 straggler variants of `algo` for this rank and upload them.
void build_schedules(const std::string& algo, int rank, int world, int n_warps,
                     int slot) {
  TORCH_CHECK(world == NR, "stragglar: built for ", NR, " ranks, got ", world);
  TORCH_CHECK(slot >= 0 && slot < MAX_SLOTS, "stragglar: bad slot ", slot);
  Schedules& S = g_sched_arr[slot];
  g_rank = rank; g_world = world; S.n_warps = n_warps;
  for (int s = 0; s < NR; ++s) {
    Algo a;
    TORCH_CHECK(build_algo(algo, a), "unknown algorithm ", algo);
    // Only LEAP has a straggler role; a baseline gets 8 identical variants.
    const bool straggler_role = (a.prework != 0);
    if (straggler_role) {
      prepend_prework_rs(a);                       // 7-rank RS folded in
      relabel_straggler(a, s);                     // rank s plays the straggler
    }
    std::string e = validate(a, /*directFinal=*/false);   // transport 0, end-to-end
    TORCH_CHECK(e.empty(), "schedule ", algo, " straggler=", s, " invalid: ", e);
    e = serialize(a, rank, n_warps, S.host[s]);
    TORCH_CHECK(e.empty(), "serialize failed for straggler=", s, ": ", e);
    S.ring_paired = a.ringPairing;
    S.n_units = a.nUnits;
    S.has_straggler_role = straggler_role;
  }
  if (!S.dev)
    C10_CUDA_CHECK(cudaMalloc(&S.dev, sizeof(RankProg) * NR));
  C10_CUDA_CHECK(cudaMemcpy(S.dev, S.host,
                            sizeof(RankProg) * NR, cudaMemcpyHostToDevice));
}

// Attach the shared-memory control block (created in Python) and register it with the CUDA driver as host-mapped
// memory, so this GPU can write ready[me] and poll decision[] directly.
void attach_control_block(int64_t addr, int64_t bytes) {
  g_cb = reinterpret_cast<ControlBlock*>(addr);
  g_cb_bytes = (size_t)bytes;
  TORCH_CHECK(bytes >= (int64_t)sizeof(ControlBlock), "stragglar: control block too small");
  TORCH_CHECK((addr & 4095) == 0 && (bytes & 4095) == 0, "stragglar: control block must be page-aligned");
  C10_CUDA_CHECK(cudaHostRegister(g_cb, g_cb_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
  void* dev = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&dev, g_cb, 0));
  g_cb_dev = reinterpret_cast<char*>(dev);
}

// --------------------------------------------------------------- execution

struct Buffers {
  float* fifo_local = nullptr;
  std::vector<float*> fifo_remote;   // [peer]
  uint64_t* head_in = nullptr;
  std::vector<uint64_t*> head_out;
  uint64_t* tail_in = nullptr;
  std::vector<uint64_t*> tail_out;
  uint64_t* cnt = nullptr;
  int C = 0, K = 0, SL = 0, cnt_stride = 0;
  float* tail_data_in = nullptr;             // [src][2][TAIL_WORDS]
  std::vector<float*> tail_data_out_tmp;     // peer p's tail_data_in[me]
  uint64_t* tail_flag_in = nullptr;          // [src][2] * FLAG_STRIDE
  std::vector<uint64_t*> tail_flag_out;
};

static Buffers g_buf;

// Carve the symmetric allocation into FIFO + flag regions. `peer_ptrs[i]` is
// rank i's base pointer for the same allocation, as SymmetricMemory reports it.
void configure_buffers(std::vector<int64_t> peer_ptrs, int64_t local_cnt_ptr,
                       int C, int K, int SL) {
  const size_t fifo_per_src = (size_t)C * K * SL;                 // floats
  const size_t fifo_bytes = fifo_per_src * NR * sizeof(float);
  const size_t flag_slots = (size_t)NR * C * FLAG_STRIDE;  // u64s
  g_buf.C = C; g_buf.K = K; g_buf.SL = SL; g_buf.cnt_stride = C;
  g_buf.fifo_remote.assign(NR, nullptr);
  g_buf.head_out.assign(NR, nullptr);
  g_buf.tail_out.assign(NR, nullptr);
  g_buf.tail_data_out_tmp.assign(NR, nullptr);
  g_buf.tail_flag_out.assign(NR, nullptr);
  for (int p = 0; p < NR; ++p) {
    auto base = reinterpret_cast<char*>(peer_ptrs[p]);
    // peer p's FIFO block that holds slices destined for me
    g_buf.fifo_remote[p] = reinterpret_cast<float*>(base) + (size_t)g_rank * fifo_per_src;
    auto heads = reinterpret_cast<uint64_t*>(base + fifo_bytes);
    auto tails = heads + flag_slots;
    // I write into peer p's head slot for me, and read my own
    g_buf.head_out[p] = heads + (size_t)g_rank * C * FLAG_STRIDE;
    g_buf.tail_out[p] = tails + (size_t)g_rank * C * FLAG_STRIDE;
    // remainder area after the credit flags: data [NR][2][TAIL_WORDS] floats,
    // then flags [NR][2] * FLAG_STRIDE u64 (see tail_allreduce)
    auto tdata = reinterpret_cast<float*>(tails + flag_slots);
    auto tflags = reinterpret_cast<uint64_t*>(tdata + (size_t)NR * 2 * TAIL_WORDS);
    g_buf.tail_out[p] = tails + (size_t)g_rank * C * FLAG_STRIDE;
    g_buf.tail_flag_out[p] = tflags + (size_t)g_rank * 2 * FLAG_STRIDE;
    g_buf.tail_data_out_tmp[p] = tdata + (size_t)g_rank * 2 * TAIL_WORDS;
    if (p == g_rank) {
      g_buf.fifo_local = reinterpret_cast<float*>(base);
      g_buf.head_in = heads;
      g_buf.tail_in = tails;
      g_buf.tail_data_in = tdata;
      g_buf.tail_flag_in = tflags;
    }
  }
  g_buf.cnt = reinterpret_cast<uint64_t*>(local_cnt_ptr);

  // select_prog() makes every block wait on block 0, so all C blocks must be co-resident.
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sms, cudaDevAttrMultiProcessorCount, (int)at::cuda::current_device()));
  TORCH_CHECK(C <= sms, "stragglar: channels=", C, " exceeds ", sms,
              " SMs; the blocks would not be co-resident and the runtime "
              "schedule selection would deadlock");
}

// ------------------------------------------------------- control-plane thread
// One decider thread per node (rank 0's process); see control_plane.h.
void stop_control_plane();
static void control_plane_loop() {
  DeciderState st;
  const char* core = std::getenv("STRAGGLAR_CP_CORE");
  if (core) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(std::atoi(core), &set);
    sched_setaffinity(0, sizeof(set), &set);
  }
  while (!g_cp_stop.load(std::memory_order_relaxed)) {
    if (decider_step(g_cb, g_world, st) == 0) {
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }
}

void start_control_plane(int64_t slots) {
  TORCH_CHECK(g_cb && g_cb_dev, "stragglar: control block not attached");
  TORCH_CHECK(slots <= CP_SLOTS, "stragglar: the decision ring is fixed at CP_SLOTS=", CP_SLOTS);
  TORCH_CHECK(g_rank >= 0, "stragglar: build_schedules() must run before start_control_plane()");
  if (!g_cp_k_host) {
    C10_CUDA_CHECK(cudaHostAlloc(&g_cp_k_host, CP_SLOTS * 2 * sizeof(uint64_t), cudaHostAllocMapped));
    std::memset(g_cp_k_host, 0, CP_SLOTS * 2 * sizeof(uint64_t));
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&g_cp_k_dev, g_cp_k_host, 0));
  }
  g_cp_started = true;
  if (g_rank != 0 || g_cp_thread.joinable()) return;   // one decider per node
  g_cp_stop = false;
  g_cp_thread = std::thread(control_plane_loop);
}

void stop_control_plane() {
  if (!g_cp_thread.joinable()) return;
  g_cp_stop = true;
  g_cp_thread.join();
}

// Teardown (atexit, registered by stragglar_setup): stop the decider, then unregister the mapping.
static ControlBlock* g_cb_snapshot = nullptr;
void detach_control_block() {
  stop_control_plane();
  if (g_cb && g_cb_dev) {
    if (!g_cb_snapshot) g_cb_snapshot = new ControlBlock;
    std::memcpy((void*)g_cb_snapshot, (const void*)g_cb, sizeof(ControlBlock));
    cudaHostUnregister(g_cb);
    g_cb = g_cb_snapshot;
  }
  g_cb_dev = nullptr;
}

int64_t control_plane_progress() { return g_cb ? (int64_t)__atomic_load_n(&g_cb->progress, __ATOMIC_ACQUIRE) : 0; }

// [witnessed, all_ready, timeout, published, then 8 per-id counts] -- node-wide (one decider)
std::vector<int64_t> control_plane_stats() {
  std::vector<int64_t> v(4 + NR, 0);
  if (!g_cb || !g_cp_started) return v;
  for (int i = 0; i < 4 + NR; ++i) v[i] = (int64_t)__atomic_load_n(&g_cb->stats[i], __ATOMIC_RELAXED);
  return v;
}

// Number of pieces, as in bench.cu's make_layout(): piece length is at most lmul * SL, and at most (K/2) * SL because
// the spliced pre-work ring pairs sends with the peer's next step.
int64_t plan_pieces(int64_t numel, int C, int SL, int K, int lmul, bool ring_paired,
                    int nU) {
  const size_t U = ((size_t)(numel + nU - 1) / nU + 3) / 4 * 4;
  const size_t maxCh = (U / 4 + C - 1) / C * 4;   // longest channel share
  size_t Lmax = (size_t)lmul * SL;
  if (ring_paired) Lmax = std::min(Lmax, (size_t)(K / 2) * SL);
  TORCH_CHECK(Lmax > 0, "stragglar: K must be >= 2 for a ring-paired schedule");
  const size_t p = (maxCh + Lmax - 1) / Lmax;
  return (int64_t)(p < 1 ? 1 : p);
}

// Same bound, as a check on a caller-supplied P: refuse a configuration that would hang.
static void check_pieces(int64_t numel, int C, int SL, int K, int P, bool ring_paired,
                         int nU) {
  if (!ring_paired) return;
  const size_t U = ((size_t)(numel + nU - 1) / nU + 3) / 4 * 4;
  const size_t maxCh = (U / 4 + C - 1) / C * 4;
  const size_t pieceLen = (maxCh + P - 1) / P;
  const size_t slices = (pieceLen + SL - 1) / SL;
  TORCH_CHECK(slices <= (size_t)K,
              "stragglar: P=", P, " gives ", slices, " slices per step but the FIFO holds K=",
              K, "; a ring-paired schedule would deadlock. Pass P<=0 to derive it.");
}

// One AllReduce. `t`: contiguous fp32, numel a multiple of the unit alignment. P <= 0 derives the piece count.
// The launch is unconditional; the kernel reads the straggler from the decision ring. straggler >= 0 forces one (tests).
void allreduce(at::Tensor t, int P, int n_threads, int lmul, int64_t straggler,
               int slot) {
  TORCH_CHECK(slot >= 0 && slot < MAX_SLOTS, "stragglar: bad slot ", slot);
  const Schedules& S = g_sched_arr[slot];
  TORCH_CHECK(S.dev, "stragglar: slot ", slot, " has no schedules built");
  const bool bf16 = t.scalar_type() == at::kBFloat16;
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && (t.scalar_type() == at::kFloat || bf16),
              "stragglar: expected contiguous cuda float or bfloat16 tensor");
  TORCH_CHECK(!bf16 || t.numel() % 2 == 0, "stragglar: bf16 numel must be even");
  // bf16 is moved as packed pairs in 4-byte words; only the reduce differs.
  const int64_t words = bf16 ? t.numel() / 2 : t.numel();
  auto stream = at::cuda::getCurrentCUDAStream();
  // All ranks issue the same sequence of AllReduces, so the call counter advances at enqueue time, unsynchronized.
  const uint64_t epoch = ++g_epoch;
  ExecArgs a{};
  bool bypass_cp = false;
  a.D = reinterpret_cast<float*>(t.data_ptr());
  a.bf16 = bf16 ? 1 : 0;
  a.fifoLocal = g_buf.fifo_local;
  for (int p = 0; p < NR; ++p) {
    a.fifoRemote[p] = g_buf.fifo_remote[p];
    a.headOut[p] = g_buf.head_out[p];
    a.tailOut[p] = g_buf.tail_out[p];
    a.Dpeer[p] = nullptr;             // unused at transport 0
  }
  a.headIn = g_buf.head_in;
  a.tailIn = g_buf.tail_in;
  a.cnt = g_buf.cnt;
  a.progBase = S.dev;
  if (straggler >= 0) {                 // tests: pin the schedule, skip the ring
    a.prog = S.dev + (int)straggler;
    a.decisionRing = nullptr;
    g_last_sched = (int)straggler;
  } else if (!S.has_straggler_role) {
    // A baseline (ring, rhd, ...) bypasses the control plane.
    a.prog = S.dev;
    a.decisionRing = nullptr;
    g_last_sched = 0;
    bypass_cp = true;
  } else {
    TORCH_CHECK(g_cp_started && g_cb_dev, "stragglar: control plane not started");
    a.decisionRing = cb_dev_u64(&g_cb->decision[0]);   // the shared ring, device alias
    a.selDev = g_sel_dev;
    a.decSlots = CP_SLOTS;
    a.cpTimes = g_cp_k_dev;
    g_last_sched = -1;                  // resolved on the device
  }
  a.epoch = epoch;
  // The kernel's arrival marks this rank ready. Calls that bypass the control plane do not announce.
  a.entryFlag = bypass_cp ? nullptr : cb_dev_u64(&g_cb->ready[g_rank].v);   // ready[me] in the shared block
  g_last_used_cp = !bypass_cp;
  const int nUnits = S.n_units;                    // 7 for LEAP, 8 for ring
  // The unit schedule covers the largest multiple of nUnits*4 words; the
  // remainder (< nUnits*4 <= 32 words) is reduced by block 0's tail exchange.
  const int64_t head = words - words % (nUnits * 4);
  TORCH_CHECK(head > 0, "stragglar: buffer too small (", words, " words)");
  a.remOff = (size_t)head; a.nRem = (int)(words - head); a.nRanks = NR;
  a.remIn = g_buf.tail_data_in; a.remFlagIn = g_buf.tail_flag_in;
  for (int p = 0; p < NR; ++p) { a.remOut[p] = g_buf.tail_data_out_tmp[p]; a.remFlagOut[p] = g_buf.tail_flag_out[p]; }
  a.U = head / nUnits;
  const int pieces = P > 0 ? P : (int)plan_pieces(head, g_buf.C, g_buf.SL, g_buf.K,
                                                  lmul, S.ring_paired, nUnits);
  check_pieces(head, g_buf.C, g_buf.SL, g_buf.K, pieces, S.ring_paired, nUnits);
  a.C = g_buf.C; a.P = pieces; a.SL = g_buf.SL; a.K = g_buf.K;
  a.cntStride = g_buf.cnt_stride;
  lazy_exec_kernel<<<g_buf.C, n_threads, 0, stream>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Per-rank monotonic slice counters, [2][NR][cntStride]: [0]=sent, [1]=received.
// Allocated once and never reset.
int64_t alloc_counters(int C) {
  uint64_t* p = nullptr;
  const size_t n = (size_t)2 * NR * C;
  C10_CUDA_CHECK(cudaMalloc(&p, n * sizeof(uint64_t)));
  C10_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(uint64_t)));
  return reinterpret_cast<int64_t>(p);
}

// Allocates the device word block 0 uses to relay the decision to the other blocks.
int64_t alloc_ready_flag() {
  if (!g_sel_dev) {
    C10_CUDA_CHECK(cudaMalloc(&g_sel_dev, sizeof(uint64_t)));
    C10_CUDA_CHECK(cudaMemset(g_sel_dev, 0, sizeof(uint64_t)));
  }
  return 0;
}

// This rank's readiness word in the shared block (highest call it announced).
uint64_t read_ready_flag() {
  return (g_cb && g_rank >= 0) ? g_cb->ready[g_rank].v.load(std::memory_order_acquire) : 0;
}
int64_t last_schedule() { return g_last_sched; }


// Buffer length must be a multiple of this: nUnits units x float4.
int64_t unit_align(int slot) { return (int64_t)g_sched_arr[slot].n_units * 4; }

int64_t control_block_bytes() { return sizeof(ControlBlock); }
// Decision published for call `call_id` (1-based, one per executor call), or -1
// if not published / already overwritten in the ring (cp_slots entries).
int64_t decision_at(int64_t call_id) {
  if (!g_cb || call_id <= 0) return -1;
  return cp_decision(g_cb, (uint64_t)call_id);
}
int64_t current_call() { return (int64_t)g_epoch; }
bool last_call_used_cp() { return g_last_used_cp; }
bool has_straggler_role(int slot) {
  TORCH_CHECK(slot >= 0 && slot < MAX_SLOTS, "stragglar: bad slot ", slot);
  return g_sched_arr[slot].dev != nullptr && g_sched_arr[slot].has_straggler_role;
}
bool control_plane_running() { return g_cp_started; }

// Timing of one call's control-plane decision (see g_cp_t / g_cp_k_host), or empty if overwritten.
std::vector<int64_t> cp_call_times(int64_t call_id) {
  std::vector<int64_t> v;
  if (!g_cb || !g_cp_started || call_id <= 0 || g_rank < 0) return v;
  if (cp_decision(g_cb, (uint64_t)call_id) < 0) return v;
  const int slot = cp_slot((uint64_t)call_id);
  // [t_arr = decider first saw THIS rank ready, t_seen = first n-1 sighting, t_pub, how, kernel t0, t1]
  const uint64_t* K = g_cp_k_host ? g_cp_k_host + slot * 2 : nullptr;
  v = {(int64_t)g_cb->arr_ns[slot][g_rank], (int64_t)g_cb->seen_ns[slot], (int64_t)g_cb->pub_ns[slot],
       (int64_t)g_cb->how[slot], K ? (int64_t)K[0] : 0, K ? (int64_t)K[1] : 0};
  return v;
}

int64_t last_decision() {
  return g_cb ? (int64_t)cp_decision(g_cb, g_epoch) : -99;
}

}  // namespace stragglar

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("build_schedules", &stragglar::build_schedules,
        py::arg("algo"), py::arg("rank"), py::arg("world"), py::arg("n_warps"),
        py::arg("slot") = 0);
  m.def("attach_control_block", &stragglar::attach_control_block, py::arg("addr"), py::arg("bytes"));
  m.def("configure_buffers", &stragglar::configure_buffers);
  m.def("allreduce", &stragglar::allreduce,
        py::arg("t"), py::arg("P"), py::arg("n_threads"),
        py::arg("lmul") = 4, py::arg("straggler") = -1, py::arg("slot") = 0);
  m.def("plan_pieces", &stragglar::plan_pieces,
        py::arg("numel"), py::arg("C"), py::arg("SL"), py::arg("K"),
        py::arg("lmul"), py::arg("ring_paired"), py::arg("n_units") = NR - 1);
  m.def("unit_align", &stragglar::unit_align, py::arg("slot") = 0);
  m.def("start_control_plane", &stragglar::start_control_plane,
        py::arg("slots") = 64);
  m.def("stop_control_plane", &stragglar::stop_control_plane);
  m.def("detach_control_block", &stragglar::detach_control_block);
  m.def("control_plane_progress", &stragglar::control_plane_progress);
  m.def("control_plane_stats", &stragglar::control_plane_stats);
  m.def("control_block_bytes", &stragglar::control_block_bytes);
  m.def("last_schedule", &stragglar::last_schedule);
  m.def("alloc_counters", &stragglar::alloc_counters);
  m.def("alloc_ready_flag", &stragglar::alloc_ready_flag);
  m.def("read_ready_flag", &stragglar::read_ready_flag);
  m.def("last_decision", &stragglar::last_decision);
  m.def("decision_at", &stragglar::decision_at);
  m.def("current_call", &stragglar::current_call);
  m.def("last_call_used_cp", &stragglar::last_call_used_cp);
  m.def("has_straggler_role", &stragglar::has_straggler_role, py::arg("slot") = 0);
  m.def("control_plane_running", &stragglar::control_plane_running);
  m.def("cp_call_times", &stragglar::cp_call_times);
}
