// Host-side schedule definitions,
// a symbolic validator, and serialization into device RankProgs.
#pragma once
#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>
#include "lazy_kernels.cuh"

static constexpr int NR = 8;       // ranks
static constexpr int STRAGGLER = 7;

struct HOp {
  std::vector<int> recv, send;
  int in = -1, out = -1, nUnits = 1;
  bool sendPre = false;
  // Exchanges are split into reducer/copier by split_exchanges(); a copier
  // sends D[in] but writes only what it receives (copyRecv).
  bool xch = false, copyRecv = false;
  // Transport, filled in by validate(): all sends direct or all via FIFO, and
  // bit j of dRecv set if recv j reads the sender's D directly.
  bool dSend = false;
  uint32_t dRecv = 0;
};
using HStep = std::vector<HOp>;
using HProg = std::vector<HStep>;

struct Algo {
  std::string name;
  int nUnits = 8;
  std::array<HProg, NR> prog;
  // initial contribution mask of every (rank, unit) when the kernel starts,
  // i.e. after any pre-work (7-rank ReduceScatter / AllReduce) has completed.
  std::array<std::vector<uint32_t>, NR> init;
  bool ringPairing = false;  // sends pair with the peer's NEXT op (needs K >= 2 * op slices)
  int prework = 0;           // 0 none, 1 = 7-rank ReduceScatter, 2 = 7-rank AllReduce
  // Leading pre-work steps (the folded-in ReduceScatter); the executor runs them for all pieces first.
  std::array<int, NR> nPre{};
};

// ----------------------------------------------------------- op constructors
static HOp Xch(int p, int u) {  // exchange unit u with p; both sides reduce
  HOp o; o.recv = {p}; o.send = {p}; o.in = u; o.out = u; o.sendPre = true; return o;
}
static HOp Snd(int p, int u, int n = 1) { HOp o; o.send = {p}; o.in = u; o.nUnits = n; return o; }
static HOp Rcv(int p, int u, int n = 1) { HOp o; o.recv = {p}; o.out = u; o.nUnits = n; return o; }
static HOp RcvRed(int p, int u, int n = 1) { HOp o; o.recv = {p}; o.in = u; o.out = u; o.nUnits = n; return o; }

static inline int md(int a, int n) { return ((a % n) + n) % n; }

static void default_init(Algo& a) {
  for (int r = 0; r < NR; ++r) a.init[r].assign(a.nUnits, 1u << r);
}

// Steps given as a global list of (rank, op); empty per-rank steps are dropped.
using GlobalStep = std::vector<std::pair<int, HOp>>;
static void from_global(Algo& a, const std::vector<GlobalStep>& gs) {
  for (const auto& g : gs) {
    std::array<HStep, NR> per;
    for (const auto& [r, op] : g) per[r].push_back(op);
    for (int r = 0; r < NR; ++r)
      if (!per[r].empty()) a.prog[r].push_back(per[r]);
  }
}

// --------------------------------------------------------------------- ring
// NCCL's ring: send, (n-2) x recvReduceSend, recvReduceCopySend, (n-2) x recvCopySend, recv.
static Algo build_ring() {
  Algo a; a.name = "ring"; a.nUnits = NR; a.ringPairing = true; default_init(a);
  for (int r = 0; r < NR; ++r) {
    const int nx = md(r + 1, NR), pv = md(r - 1, NR);
    auto& P = a.prog[r];
    { HOp o; o.send = {nx}; o.in = md(r - 1, NR); P.push_back({o}); }
    for (int k = 1; k <= NR - 2; ++k) { HOp o; o.recv = {pv}; o.in = md(r - 1 - k, NR); o.send = {nx}; P.push_back({o}); }
    { HOp o; o.recv = {pv}; o.in = r; o.out = r; o.send = {nx}; P.push_back({o}); }
    for (int t = 1; t <= NR - 2; ++t) { HOp o; o.recv = {pv}; o.out = md(r - t, NR); o.send = {nx}; P.push_back({o}); }
    { HOp o; o.recv = {pv}; o.out = md(r + 1, NR); P.push_back({o}); }
  }
  return a;
}

// ---------------------------------------------------------------------- rhd
// Recursive halving (partners r^1, r^2, r^4), then doubling in reverse order.
static Algo build_rhd() {
  Algo a; a.name = "rhd"; a.nUnits = NR; default_init(a);
  for (int r = 0; r < NR; ++r) {
    auto& P = a.prog[r];
    int lo[4]; lo[0] = 0;
    int sendLo[3];
    for (int L = 0; L < 3; ++L) {
      const int m = 4 >> L, q = r ^ (1 << L), b = (r >> L) & 1;
      const int keep = lo[L] + b * m;
      sendLo[L] = lo[L] + (1 - b) * m;
      P.push_back({Snd(q, sendLo[L], m), RcvRed(q, keep, m)});
      lo[L + 1] = keep;
    }
    for (int L = 2; L >= 0; --L) {
      const int m = 4 >> L, q = r ^ (1 << L);
      P.push_back({Snd(q, lo[L + 1], m), Rcv(q, sendLo[L], m)});
    }
  }
  return a;
}

// ----------------------------------------------------------------- allpairs
// ReduceScatter: every rank sends unit o to its owner o, which reduces the 7 copies. AllGather: each owner multicasts.
static Algo build_allpairs() {
  Algo a; a.name = "allpairs"; a.nUnits = NR; default_init(a);
  for (int r = 0; r < NR; ++r) {
    HStep rs, ag;
    HOp red; red.in = r; red.out = r;
    HOp mc; mc.in = r;
    for (int o = 0; o < NR; ++o) {
      if (o == r) continue;
      rs.push_back(Snd(o, o));
      red.recv.push_back(o);
      mc.send.push_back(o);
      ag.push_back(Rcv(o, o));
    }
    rs.push_back(red);
    ag.insert(ag.begin(), mc);
    a.prog[r] = {rs, ag};
  }
  return a;
}

// ------------------------------------------------------------------- direct (paper: Broadcast)
// Pre-work: 7-rank AllReduce among ranks 0..6. Then 0<->7 exchange-reduce and a binomial broadcast
// (0->1, 7->6; 0->2, 1->3, 6->4, 7->5).
static Algo build_direct() {
  Algo a; a.name = "direct"; a.nUnits = 1; a.prework = 2;
  for (int r = 0; r < NR; ++r) a.init[r] = {r == STRAGGLER ? 0x80u : 0x7Fu};
  from_global(a, {
    {{0, Xch(7, 0)}, {7, Xch(0, 0)}},
    {{0, Snd(1, 0)}, {1, Rcv(0, 0)}, {7, Snd(6, 0)}, {6, Rcv(7, 0)}},
    {{0, Snd(2, 0)}, {2, Rcv(0, 0)}, {1, Snd(3, 0)}, {3, Rcv(1, 0)},
     {6, Snd(4, 0)}, {4, Rcv(6, 0)}, {7, Snd(5, 0)}, {5, Rcv(7, 0)}},
  });
  return a;
}

// --------------------------------------------------------------- direct_sag (paper: Pipelined Broadcast)
// Same pre-work as direct. Then one step over 7 units: rank 7 exchanges unit i with rank i, which reduces it and
// forwards the finished unit, slice by slice, to the other early ranks and back to rank 7.
static Algo build_direct_sag() {
  constexpr int M = NR - 1;
  Algo a; a.name = "direct_sag"; a.nUnits = M; a.prework = 2;
  for (int r = 0; r < NR; ++r) a.init[r].assign(M, r == STRAGGLER ? 0x80u : 0x7Fu);
  GlobalStep g;
  for (int i = 0; i < M; ++i) {
    // Rank 7's half: send D[i] up front, then overwrite it with what comes back
    // (an exchange whose reduction happens on the peer only).
    HOp c = Xch(i, i); c.copyRecv = true;
    g.push_back({STRAGGLER, c});
    HOp red; red.recv = {STRAGGLER}; red.in = i; red.out = i;
    red.send.push_back(STRAGGLER);
    for (int j = 0; j < M; ++j) if (j != i) { red.send.push_back(j); g.push_back({j, Rcv(i, i)}); }
    g.push_back({i, red});
  }
  from_global(a, {g});
  return a;
}

// ----------------------------------------------------------------- LEAP (stragglar)
// Pre-work: 7-rank ReduceScatter among ranks 0..6 (rank r owns unit r). Then the n + log2(n) - 2 = 9 steps of
// Algorithm 1: in step r+1 rank r exchanges unit r with the straggler (rank 7) while the other ranks pass on finished units.
static Algo build_stragglar() {
  Algo a; a.name = "stragglar"; a.nUnits = 7; a.prework = 1;
  for (int r = 0; r < NR; ++r) {
    a.init[r].assign(7, 1u << r);
    if (r < 7) a.init[r][r] = 0x7F;
  }
  from_global(a, {
    // step 1
    {{0, Xch(7, 0)}, {7, Xch(0, 0)}},
    // step 2
    {{1, Xch(7, 1)}, {7, Xch(1, 1)}, {0, Snd(3, 0)}, {3, Rcv(0, 0)}},
    // step 3
    {{7, Xch(2, 2)}, {2, Xch(7, 2)}, {1, Snd(4, 1)}, {4, Rcv(1, 1)},
     {0, Snd(5, 0)}, {5, Rcv(0, 0)}, {3, Snd(6, 0)}, {6, Rcv(3, 0)}},
    // step 4
    {{7, Xch(3, 3)}, {3, Xch(7, 3)},
     {0, Snd(2, 0)}, {0, Rcv(2, 2)}, {2, Snd(0, 2)}, {2, Rcv(0, 0)},
     {1, Snd(5, 1)}, {1, Rcv(5, 0)}, {5, Snd(1, 0)}, {5, Rcv(1, 1)},
     {4, Snd(6, 1)}, {4, Rcv(6, 0)}, {6, Snd(4, 0)}, {6, Rcv(4, 1)}},
    // step 5
    {{7, Xch(4, 4)}, {4, Xch(7, 4)},
     {3, Snd(1, 3)}, {3, Rcv(1, 1)}, {1, Snd(3, 1)}, {1, Rcv(3, 3)},
     {0, Snd(5, 2)}, {0, Rcv(5, 1)}, {5, Snd(0, 1)}, {5, Rcv(0, 2)},
     {2, Snd(6, 2)}, {2, Rcv(6, 1)}, {6, Snd(2, 1)}, {6, Rcv(2, 2)}},
    // step 6
    {{7, Xch(5, 5)}, {5, Xch(7, 5)},
     {4, Snd(2, 4)}, {4, Rcv(2, 2)}, {2, Snd(4, 2)}, {2, Rcv(4, 4)},
     {0, Snd(3, 2)}, {0, Rcv(3, 3)}, {3, Snd(0, 3)}, {3, Rcv(0, 2)},
     {1, Snd(6, 3)}, {1, Rcv(6, 2)}, {6, Snd(1, 2)}, {6, Rcv(1, 3)}},
    // step 7
    {{7, Xch(6, 6)}, {6, Xch(7, 6)},
     {5, Snd(3, 5)}, {5, Rcv(3, 3)}, {3, Snd(5, 3)}, {3, Rcv(5, 5)},
     {0, Snd(2, 3)}, {0, Rcv(2, 4)}, {2, Snd(0, 4)}, {2, Rcv(0, 3)},
     {1, Snd(4, 3)}, {1, Rcv(4, 4)}, {4, Snd(1, 4)}, {4, Rcv(1, 3)}},
    // step 8
    {{6, Snd(4, 6)}, {6, Rcv(4, 4)}, {4, Snd(6, 4)}, {4, Rcv(6, 6)},
     {0, Snd(3, 4)}, {0, Rcv(3, 5)}, {3, Snd(0, 5)}, {3, Rcv(0, 4)},
     {1, Snd(5, 4)}, {1, Rcv(5, 5)}, {5, Snd(1, 5)}, {5, Rcv(1, 4)},
     {7, Snd(2, 6)}, {2, Rcv(7, 6)}},
    // step 9
    {{0, Snd(2, 5)}, {0, Rcv(2, 6)}, {2, Snd(0, 6)}, {2, Rcv(0, 5)},
     {1, Snd(4, 5)}, {1, Rcv(4, 6)}, {4, Snd(1, 6)}, {4, Rcv(1, 5)},
     {3, Snd(6, 5)}, {3, Rcv(6, 6)}, {6, Snd(3, 6)}, {6, Rcv(3, 5)},
     {7, Snd(5, 6)}, {5, Rcv(7, 6)}},
  });
  return a;
}

// For the direct transport an exchange becomes reducer (lower rank: reads the peer's unit, reduces, offers the
// result) + copier (higher rank: offers its unit, then copies the result back).
static void split_exchanges(Algo& a) {
  for (int r = 0; r < NR; ++r)
    for (auto& st : a.prog[r])
      for (auto& o : st)
        if (o.sendPre && o.recv.size() == 1 && o.send.size() == 1 && o.recv[0] == o.send[0]) {
          o.xch = true;
          if (r < o.recv[0]) o.sendPre = false;  // reducer: sends its result
          else o.copyRecv = true;                // copier: sends D[u] before receiving
        }
}

// ------------------------------------------------- self-contained LEAP (stragglar_sc)
// build_stragglar() assumes the 7-rank ReduceScatter already ran (bench.cu runs it with NCCL). For the PyTorch extension
// it is spliced into the schedule as a 7-rank ring (rank r ends owning unit r).
static void prepend_prework_rs(Algo& a) {
  constexpr int M = NR - 1;                 // 7 participating ranks
  std::vector<GlobalStep> steps;
  // step 0: each rank ships its unit r-1 onward
  {
    GlobalStep g;
    for (int r = 0; r < M; ++r) g.push_back({r, Snd(md(r + 1, M), md(r - 1, M))});
    steps.push_back(g);
  }
  // steps 1..M-2: receive, reduce with the local unit, forward
  for (int k = 1; k <= M - 2; ++k) {
    GlobalStep g;
    for (int r = 0; r < M; ++r) {
      HOp o;
      o.recv = {md(r - 1, M)};
      o.in = md(r - 1 - k, M);
      o.send = {md(r + 1, M)};
      g.push_back({r, o});
    }
    steps.push_back(g);
  }
  // final step: receive and land the fully reduced unit r on rank r
  {
    GlobalStep g;
    for (int r = 0; r < M; ++r) g.push_back({r, RcvRed(md(r - 1, M), r)});
    steps.push_back(g);
  }
  // splice ahead of the existing schedule
  std::array<HProg, NR> pre{};
  for (const auto& g : steps) {
    std::array<HStep, NR> per;
    for (const auto& [r, op] : g) per[r].push_back(op);
    for (int r = 0; r < NR; ++r)
      if (!per[r].empty()) pre[r].push_back(per[r]);
  }
  for (int r = 0; r < NR; ++r) {
    a.nPre[r] = (int)pre[r].size();
    pre[r].insert(pre[r].end(), a.prog[r].begin(), a.prog[r].end());
  }
  a.prog = std::move(pre);
  for (int r = 0; r < NR; ++r) a.init[r].assign(a.nUnits, 1u << r);
  a.prework = 0;
  // The spliced ring pairs each send with the peer's next step, so piece length is capped at (K/2) * SL, as for ring.
  a.ringPairing = true;
  a.name += "_selfcontained";
}

// Pairwise variant of the pre-work ReduceScatter (stragglar_scd): every rank sends each unit directly to its owner,
// which reduces the arrivals.
#ifndef LZ_RSD_SUBSTEPS
#define LZ_RSD_SUBSTEPS 3     // concurrent sends per step
#endif
static void prepend_prework_rs_direct(Algo& a) {
  constexpr int M = NR - 1;                 // 7 participating ranks
  std::vector<GlobalStep> steps;
  // Spread the 6 sends over steps of LZ_RSD_SUBSTEPS ops.
  const int per = LZ_RSD_SUBSTEPS;
  for (int base = 0; base < M - 1; base += per) {
    GlobalStep g;
    for (int r = 0; r < M; ++r) {
      int seen = 0;
      for (int q = 0; q < M; ++q) {
        if (q == r) continue;
        if (seen >= base && seen < base + per) g.push_back({r, Snd(q, q)});
        ++seen;
      }
    }
    steps.push_back(g);
  }
  // step 1: rank r reduces the M-1 copies of unit r that arrived into its own
  {
    GlobalStep g;
    for (int r = 0; r < M; ++r) {
      HOp o;
      for (int q = 0; q < M; ++q) if (q != r) o.recv.push_back(q);
      o.in = r; o.out = r;
      g.push_back({r, o});
    }
    steps.push_back(g);
  }
  std::array<HProg, NR> pre{};
  for (const auto& gs : steps) {
    std::array<HStep, NR> per;
    for (const auto& [r, op] : gs) per[r].push_back(op);
    for (int r = 0; r < NR; ++r)
      if (!per[r].empty()) pre[r].push_back(per[r]);
  }
  for (int r = 0; r < NR; ++r)
    pre[r].insert(pre[r].end(), a.prog[r].begin(), a.prog[r].end());
  a.prog = std::move(pre);
  for (int r = 0; r < NR; ++r) a.init[r].assign(a.nUnits, 1u << r);
  a.prework = 0;
  a.name += "_scdirect";
}

// --------------------------------------------- straggler relabelling
// build_stragglar() makes rank NR-1 the straggler. relabel_straggler(a, s) swaps ranks NR-1 and s everywhere
// (programs, peers, initial masks), giving the schedule in which rank s is the straggler.
static inline int swap_rank(int r, int s) {
  if (s == NR - 1) return r;
  if (r == NR - 1) return s;
  if (r == s) return NR - 1;
  return r;
}

static uint32_t swap_mask(uint32_t m, int s) {
  if (s == NR - 1) return m;
  uint32_t out = 0;
  for (int b = 0; b < NR; ++b)
    if (m >> b & 1) out |= 1u << swap_rank(b, s);
  return out;
}

// Rewrite `a` so that rank `s` plays the straggler role instead of rank NR-1.
static void relabel_straggler(Algo& a, int s) {
  if (s == NR - 1) return;
  std::array<HProg, NR> prog;
  std::array<std::vector<uint32_t>, NR> init;
  std::array<int, NR> nPre{};
  for (int r = 0; r < NR; ++r) {
    HProg P = a.prog[r];
    for (auto& st : P)
      for (auto& o : st) {
        for (auto& p : o.recv) p = swap_rank(p, s);
        for (auto& p : o.send) p = swap_rank(p, s);
      }
    prog[swap_rank(r, s)] = std::move(P);
    std::vector<uint32_t> ini = a.init[r];
    for (auto& m : ini) m = swap_mask(m, s);
    init[swap_rank(r, s)] = std::move(ini);
    nPre[swap_rank(r, s)] = a.nPre[r];
  }
  a.prog = std::move(prog);
  a.init = std::move(init);
  a.nPre = nPre;
  a.name += "_s" + std::to_string(s);
}

static bool build_algo(const std::string& n, Algo& a) {
  if (n == "ring") a = build_ring();
  else if (n == "rhd") a = build_rhd();
  else if (n == "allpairs") a = build_allpairs();
  else if (n == "direct") a = build_direct();
  else if (n == "direct_sag") a = build_direct_sag();
  else if (n == "stragglar") a = build_stragglar();
  // stragglar_sc: the ReduceScatter pre-work folded into the schedule, as the PyTorch extension runs it.
  else if (n == "stragglar_sc") { a = build_stragglar(); prepend_prework_rs(a); }
  else if (n == "stragglar_scd") { a = build_stragglar(); prepend_prework_rs_direct(a); }
  else return false;
  return true;
}

// ---------------------------------------------------------------- validator
// Symbolic execution with unbounded FIFOs; each (rank, unit) carries a bitmask of the ranks summed into it. Checks that
// every recv matches a send of the same unit and length, nothing is summed twice, no intra-step hazard or deadlock,
// and every unit ends as 0xFF.
// Also picks each transfer's transport: direct if the data is final in the sender's D or it is half of an exchange.
static bool all_final(const std::vector<uint32_t>& v) {
  for (uint32_t x : v) if (x != 0xFFu) return false;
  return true;
}

// directFinal = false keeps final data on the FIFO too; only exchanges that
// split_exchanges() turned into reducer/copier are then direct.
static std::string validate(Algo& a, bool directFinal = true) {
  struct Msg { std::vector<uint32_t> v; int src, unit; bool direct; };
  char buf[256];
  auto st = a.init;
  std::deque<Msg> q[NR][NR];  // q[src][dst]
  std::array<size_t, NR> pc{};
  std::array<bool, NR> issued{};  // independent sends of the current step already on the wire
  std::array<std::vector<char>, NR> opDone;  // ops of the current step already executed
  for (;;) {
    bool progress = false, done = true;
    for (int r = 0; r < NR; ++r) {
      if (pc[r] >= a.prog[r].size()) continue;
      done = false;
      HStep& s = a.prog[r][pc[r]];
      if (!issued[r]) {
        // Ops whose outgoing data does not depend on this step's receives
        // (pure sends, exchange copiers) put their data on the wire immediately.
        for (HOp& o : s) {
          if (!o.recv.empty() && !o.sendPre) continue;
          if (o.in < 0) return "send without local input";
          Msg m{std::vector<uint32_t>(o.nUnits), r, o.in, false};
          for (int k = 0; k < o.nUnits; ++k) m.v[k] = st[r][o.in + k];
          m.direct = o.dSend = o.xch || (directFinal && all_final(m.v));
          for (int p : o.send) q[r][p].push_back(m);
        }
        issued[r] = true;
        progress = true;
        opDone[r].assign(s.size(), 0);
        // hazards: a unit written by one op may not be touched by another op of the step
        std::vector<int> wr(a.nUnits, -1), rd(a.nUnits, -1);
        std::array<int, NR> sc{}, rc{};  // at most one send / recv per peer per step
        for (size_t i = 0; i < s.size(); ++i) {
          const HOp& o = s[i];
          if ((o.recv.empty() && o.in < 0) || o.nUnits < 1) return "empty op";
          bool hazard = false;
          for (int k = 0; k < o.nUnits; ++k) {
            if (o.in >= 0) {
              int u = o.in + k;
              if (u >= a.nUnits) return "unit oob";
              hazard |= wr[u] >= 0 && wr[u] != (int)i;
              rd[u] = i;
            }
            if (o.out >= 0) {
              int u = o.out + k;
              if (u >= a.nUnits) return "unit oob";
              hazard |= (wr[u] >= 0 && wr[u] != (int)i) || (rd[u] >= 0 && rd[u] != (int)i);
              wr[u] = i;
            }
          }
          if (hazard) { snprintf(buf, sizeof buf, "intra-step hazard rank %d step %zu", r, pc[r]); return buf; }
          for (int p : o.send) if (p == r || sc[p]++) return "bad send peer";
          for (int p : o.recv) if (p == r || rc[p]++) return "bad recv peer";
        }
      }
      // Ops of a step run concurrently, so each executes as soon as its own receives have arrived.
      bool stepDone = true;
      for (size_t i = 0; i < s.size(); ++i) {
        if (opDone[r][i]) continue;
        HOp& o = s[i];
        bool ready = true;
        for (int p : o.recv) if (q[p][r].empty()) ready = false;
        if (!ready) { stepDone = false; continue; }
        std::vector<std::vector<uint32_t>> in;
        for (size_t j = 0; j < o.recv.size(); ++j) {
          const int p = o.recv[j];
          Msg m = q[p][r].front(); q[p][r].pop_front();
          if ((int)m.v.size() != o.nUnits) { snprintf(buf, sizeof buf, "length mismatch %d->%d", p, r); return buf; }
          if (m.direct) {  // read the sender's D now; the kernel reads it at the receiver's out unit
            if (o.out < 0 || m.unit != o.out) { snprintf(buf, sizeof buf, "direct read of another unit %d->%d", p, r); return buf; }
            for (int k = 0; k < o.nUnits; ++k) m.v[k] = st[p][m.unit + k];
            o.dRecv |= 1u << j;
          }
          in.push_back(m.v);
        }
        std::vector<uint32_t> acc(o.nUnits, 0);
        for (int k = 0; k < o.nUnits; ++k) {
          if (o.in >= 0 && !o.copyRecv) acc[k] = st[r][o.in + k];
          for (auto& m : in) {
            if (acc[k] & m[k]) { snprintf(buf, sizeof buf, "double count rank %d step %zu", r, pc[r]); return buf; }
            acc[k] |= m[k];
          }
        }
        if (o.out >= 0) for (int k = 0; k < o.nUnits; ++k) st[r][o.out + k] = acc[k];
        if (!o.recv.empty() && !o.sendPre && !o.send.empty()) {  // depends on this step's receives
          Msg m{acc, r, o.out, false};
          m.direct = o.dSend = o.out >= 0 && (o.xch || (directFinal && all_final(acc)));
          for (int p : o.send) q[r][p].push_back(m);
        }
        opDone[r][i] = 1;
        progress = true;
      }
      if (!stepDone) continue;
      pc[r]++;
      issued[r] = false;
    }
    if (done) break;
    if (!progress) return "deadlock";
  }
  for (int s = 0; s < NR; ++s) for (int d = 0; d < NR; ++d) if (!q[s][d].empty()) return "unconsumed message";
  for (int r = 0; r < NR; ++r) for (int u = 0; u < a.nUnits; ++u)
    if (st[r][u] != 0xFFu) { snprintf(buf, sizeof buf, "rank %d unit %d mask %02x", r, u, st[r][u]); return buf; }
  return "";
}

// Number of transfers (op x peer) per transport, for reporting.
static void count_transfers(const Algo& a, int& nDirect, int& nFifo) {
  nDirect = nFifo = 0;
  for (int r = 0; r < NR; ++r)
    for (const auto& st : a.prog[r])
      for (const auto& o : st) (o.dSend ? nDirect : nFifo) += o.send.size();
}

// ------------------------------------------------------------ serialization
// Warp groups are sized in proportion to each op's memory streams, with at least one warp per op.
static std::string serialize(const Algo& a, int r, int nWarps, RankProg& out) {
  memset(&out, 0, sizeof out);
  const HProg& P = a.prog[r];
  if ((int)P.size() > MAX_STEPS) return "too many steps";
  int nOps = 0;
  for (size_t s = 0; s < P.size(); ++s) {
    const HStep& st = P[s];
    const int m = st.size();
    if (m > nWarps || m > MAX_OPS_PER_STEP) return "too many ops in step";
    std::vector<int> w(m), alloc(m, 1);
    int tot = 0;
    for (int i = 0; i < m; ++i) {
      const HOp& h = st[i];
      w[i] = h.recv.size() + (h.dSend ? 0 : h.send.size()) + (h.in >= 0 && !h.copyRecv) + (h.out >= 0);
      if (h.recv.empty() && h.dSend) w[i] = 0;  // flags only
      tot += w[i];
    }
    int used = m;
    for (int i = 0; tot > 0 && i < m; ++i) {  // proportional share beyond the minimum
      int extra = (int)((double)(nWarps - m) * w[i] / tot);
      alloc[i] += extra; used += extra;
    }
    for (int i = 0; used < nWarps; i = (i + 1) % m) { alloc[i]++; used++; }
    out.steps[s].op0 = nOps;
    out.steps[s].nOps = m;
    int w0 = 0;
    for (int i = 0; i < m; ++i) {
      if (nOps >= MAX_OPS) return "too many ops";
      const HOp& h = st[i];
      Op& o = out.ops[nOps++];
      o.nRecv = h.recv.size();
      o.nSend = h.dSend ? 0 : h.send.size();
      o.nDSend = h.dSend ? h.send.size() : 0;
      o.nUnits = h.nUnits;
      o.inUnit = h.in; o.outUnit = h.out;
      for (size_t j = 0; j < h.recv.size(); ++j) o.recvPeer[j] = h.recv[j];
      for (size_t j = 0; j < h.send.size(); ++j) (h.dSend ? o.dsendPeer : o.sendPeer)[j] = h.send[j];
      o.dRecv = h.dRecv;
      o.eager = h.dSend && (h.recv.empty() || h.sendPre);  // data already in D at op start
      o.warp0 = w0; o.nWarps = alloc[i];
      w0 += alloc[i];
      if (h.sendPre && !h.xch && !h.recv.empty() && !h.send.empty()) {  // symmetric exchange
        if (h.recv.size() != 1 || h.send.size() != 1 || h.recv[0] != h.send[0] || h.in < 0 || h.out < 0 || h.dSend)
          return "unsupported exchange";
        o.kind = h.copyRecv ? KIND_XCHCOPY : KIND_XCH;
      } else {
        o.kind = (o.nRecv == 0 && o.nSend == 0) ? op_kind(0, 0, false, false)
                                                : op_kind(o.nRecv, o.nSend, h.in >= 0 && !h.copyRecv, h.out >= 0);
        if (!op_supported(o.kind)) return "unsupported op shape";
      }
    }
  }
  out.nSteps = P.size();
  out.nOps = nOps;
  out.nPre = a.nPre[r];
  return "";
}
