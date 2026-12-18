// CPU-only check of the schedules run by the CUDA executor and the PyTorch extension. For every algorithm it
//   1. runs schedules.h's validator for all three transport modes: a correct AllReduce (every rank ends with all 8
//      contributions), nothing summed twice, no hazard or deadlock;
//   2. serializes every rank's program into the executor's device format;
//   3. for LEAP, repeats 1-2 with each of the 8 ranks as the straggler;
//   4. for LEAP, checks the structure of Algorithm 1: n + log2(n) - 2 = 9 rounds, rank r exchanges c_r with the
//      straggler in round r, and in rounds 1..log2(n)-1 rank r-1 sends c_{r-1} to rank r-1+log2(n).
// Exits 0 only if every check passes.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "schedules.h"

static int failures = 0;
static void check(bool ok, const std::string& what) {
  printf("  [%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// Does step `step` of rank `from`'s program send `unit` to rank `to`?
static bool has_send(const Algo& a, int from, int step, int to, int unit) {
  if (step < 0 || step >= (int)a.prog[from].size()) return false;
  for (const HOp& o : a.prog[from][step])
    for (int p : o.send)
      if (p == to && o.in == unit) return true;
  return false;
}

// Index of the step in rank r's program that exchanges `unit` with rank `peer` (-1 if none).
static int find_xch(const Algo& a, int r, int peer, int unit) {
  for (int k = 0; k < (int)a.prog[r].size(); ++k)
    if (has_send(a, r, k, peer, unit)) {
      for (const HOp& o : a.prog[r][k])
        for (int q : o.recv)
          if (q == peer && o.out == unit) return k;
    }
  return -1;
}

// A rank's program omits the rounds in which it is idle, so step indices are
// per-rank. The straggler is busy in every round (Fig. 5a), so its program
// indexes rounds directly.
static void check_leap_structure(const Algo& a) {
  const int n = NR, logn = (int)std::lround(std::log2(n));
  const int s = STRAGGLER;
  const int rounds = (int)a.prog[s].size();
  check(rounds == n + logn - 2,
        "LEAP schedule has n + log2(n) - 2 = " + std::to_string(n + logn - 2) + " rounds (Theorem 1); found " +
            std::to_string(rounds));
  bool pairs = true;
  for (int r = 0; r <= n - 2; ++r)
    pairs &= find_xch(a, s, r, r) == r && find_xch(a, r, s, r) >= 0;
  check(pairs, "round r: rank r exchanges chunk c_r with the straggler (rank 7), r = 0..n-2 (Alg. 1, line 6)");
  bool phase1 = true;
  for (int r = 1; r <= logn - 1; ++r) {
    const int k = find_xch(a, r - 1, s, r - 1);  // rank r-1 got c_{r-1} fully reduced in round r-1 ...
    phase1 &= k >= 0 && has_send(a, r - 1, k + 1, r - 1 + logn, r - 1);  // ... and sends it on in round r
  }
  check(phase1, "rounds 1..log2(n)-1: rank r-1 sends c_{r-1} to rank r-1+log2(n) (Alg. 1, line 8)");
}

int main() {
  // Paper name -> code name. stragglar = LEAP.
  struct Named { const char* code; const char* paper; };
  const std::vector<Named> algs = {
      {"ring", "Ring"}, {"rhd", "Recursive Halving/Doubling"}, {"allpairs", "MSCCL AllPairs"},
      {"direct", "Broadcast"}, {"direct_sag", "Pipelined Broadcast"},
      {"stragglar", "LEAP (after the 7-rank ReduceScatter precondition)"},
      {"stragglar_sc", "LEAP incl. the ReduceScatter precondition (as run by the PyTorch extension)"},
      {"stragglar_scd", "LEAP incl. a direct-read ReduceScatter precondition"}};
  const int nWarps = 512 / 32;  // NT = 512 threads per block, the executor's default

  for (const auto& al : algs) {
    Algo probe;
    if (!build_algo(al.code, probe)) continue;
    printf("%s  (%s)\n", al.code, al.paper);
    for (int tr = 0; tr < 3; ++tr) {
      for (int s = 0; s < NR; ++s) {
        Algo a;
        if (!build_algo(al.code, a)) continue;
        // Only LEAP runs with a straggler other than rank 7; baselines use rank 7.
        const bool isLeap = std::string(al.code).rfind("stragglar", 0) == 0;
        if (s != STRAGGLER && !isLeap) continue;
#ifdef SCHEDCHECK_NO_RELABEL
        if (s != STRAGGLER) continue;
#else
        relabel_straggler(a, s);
#endif
        if (tr == 1) split_exchanges(a);
        std::string e = validate(a, tr != 0);
        std::string ser;
        for (int r = 0; r < NR && e.empty() && ser.empty(); ++r) {
          static RankProg rp;
          ser = serialize(a, r, nWarps, rp);
        }
        const bool ok = e.empty() && ser.empty();
        if (!ok || s == STRAGGLER || s == 0)  // print 2 of the 8 positions unless one fails
          check(ok, "transport " + std::to_string(tr) + ", straggler = rank " + std::to_string(s) +
                        ": correct AllReduce, executable" + (e.empty() ? "" : " -- validator: " + e) +
                        (ser.empty() ? "" : " -- serialize: " + ser));
        else if (!ok) ++failures;
      }
    }
    if (std::string(al.code) == "stragglar") {
      Algo a;
      build_algo("stragglar", a);
      check_leap_structure(a);
    }
  }
  printf("\n%d failure(s)\n", failures);
  return failures ? 1 : 0;
}
