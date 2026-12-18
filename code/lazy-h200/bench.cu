// AllReduce microbenchmark on 8 GPUs; rank 7 is the straggler, delayed by D ms. H200 build (sm_90a).
// Build: nvcc -O3 -std=c++17 -arch=sm_90a -o lazy_bench bench.cu -lnccl
// Usage: ./lazy_bench --algs ring,rhd,allpairs,direct,direct_sag,stragglar,nccl --sizes 1048576,... \
//          --delay ideal|ideal-rs|<ms> [--C n] [--iters N] [--tune-iters N] [--out f.csv] [--SL ..] [--K ..] [--L ..] [--transport 0,1]
// Each algorithm is tuned over SL x K x L x transport (0: all data via FIFOs; 1: direct reads of final data); the
// 3 best configs are re-measured. Ranks 0..6 run their pre-work (7-rank RS for stragglar, 7-rank AR for
// direct/direct_sag) and the collective; rank 7 sleeps D ms, records evA, runs the collective and waits for all
// ranks (evB). exposed_ms = evB - evA. --delay ideal picks D per size so that all pre-work is hidden.
#include <nccl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
#include <thread>
#include "lazy_kernels.cuh"
#include "schedules.h"

#define CK(cmd) do { cudaError_t e = (cmd); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define NK(cmd) do { ncclResult_t e = (cmd); if (e != ncclSuccess) { \
  fprintf(stderr, "NCCL %s:%d %s\n", __FILE__, __LINE__, ncclGetErrorString(e)); exit(1); } } while (0)

// NCCL's channel count, used for the untimed pre-work. --C sets the executor's channel count for every algorithm.
static constexpr int NCHANNELS = 24;

static constexpr int CMAX = 64, KMAX = 8, SLMAX = 262144, NTMAX = 512;
static_assert(NCHANNELS >= 1 && NCHANNELS <= CMAX, "NCHANNELS out of range");
static constexpr int CTRL_BAR = 0, CTRL_DONE = 8 * FLAG_STRIDE, CTRL_ENTRY = 16 * FLAG_STRIDE;
static constexpr int CTRL_U64 = 24 * FLAG_STRIDE;

struct Cfg { int C, NT, SL, K, Lmul, Tr; };  // Tr: transport (see validate())
struct Layout { size_t U = 0, usedF = 0; int P = 1; };

struct RankRes {
  float* D; float* fifo; uint64_t *head, *tail, *cnt, *ctrl;
  uint64_t** barSlots;  // device array: [q] -> &ctrl_q[CTRL_BAR]
  RankProg* prog;
  unsigned long long* vbad;  // [0]=count [1]=first index
  int* nEntered;
  cudaStream_t s;
};

static RankRes R[NR];
static ncclComm_t comm[NR], sub[NR - 1];
static cudaEvent_t evA, evB;
static volatile uint64_t* gateHost;
static uint64_t epoch = 0;
static size_t maxF, fifoF;  // fifoF: floats per rank for all outgoing FIFOs (largest tuning config)

__global__ void gate_kernel(const volatile uint64_t* g, uint64_t e) { while (*g < e) {} }

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Watchdog: if a host call blocks while work is held at the gate, release the gate and report.
static std::atomic<double> g_enqT0{0.0};
static std::atomic<uint64_t> g_enqEp{0};
static void gate_watchdog() {
  for (;;) {
    usleep(100000);
    double t = g_enqT0.load();
    if (t > 0 && now_s() - t > 15) {
      fprintf(stderr, "WATCHDOG: host blocked >15 s while enqueueing epoch %lu; releasing gate "
                      "(results of this iteration are invalid)\n", (unsigned long)g_enqEp.load());
      *gateHost = g_enqEp.load();
      g_enqT0 = 0.0;
    }
  }
}

static void wait_all(double timeout_s, const char* what) {
  double t0 = now_s();
  for (int r = 0; r < NR; ++r) {
    CK(cudaSetDevice(r));
    for (;;) {
      cudaError_t e = cudaStreamQuery(R[r].s);
      if (e == cudaSuccess) break;
      if (e != cudaErrorNotReady) { fprintf(stderr, "stream %d: %s\n", r, cudaGetErrorString(e)); exit(1); }
      if (now_s() - t0 > timeout_s) {
        fprintf(stderr, "TIMEOUT (%s): rank %d did not finish (deadlock?)\n", what, r);
        _exit(2);
      }
      usleep(50);
    }
  }
}

static void setup() {
  for (int r = 0; r < NR; ++r) {
    CK(cudaSetDevice(r));
    for (int q = 0; q < NR; ++q) if (q != r) {
      cudaError_t pe = cudaDeviceEnablePeerAccess(q, 0);
      if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
      cudaGetLastError();
    }
    RankRes& x = R[r];
    CK(cudaStreamCreateWithFlags(&x.s, cudaStreamNonBlocking));
    CK(cudaMalloc(&x.D, maxF * sizeof(float)));
    CK(cudaMalloc(&x.fifo, fifoF * sizeof(float)));
    size_t flagBytes = (size_t)NR * CMAX * FLAG_STRIDE * sizeof(uint64_t);
    CK(cudaMalloc(&x.head, flagBytes)); CK(cudaMemset(x.head, 0, flagBytes));
    CK(cudaMalloc(&x.tail, flagBytes)); CK(cudaMemset(x.tail, 0, flagBytes));
    CK(cudaMalloc(&x.cnt, 2 * NR * CMAX * sizeof(uint64_t))); CK(cudaMemset(x.cnt, 0, 2 * NR * CMAX * sizeof(uint64_t)));
    CK(cudaMalloc(&x.ctrl, CTRL_U64 * sizeof(uint64_t))); CK(cudaMemset(x.ctrl, 0, CTRL_U64 * sizeof(uint64_t)));
    CK(cudaMalloc(&x.barSlots, NR * sizeof(uint64_t*)));
    CK(cudaMalloc(&x.prog, sizeof(RankProg)));
    CK(cudaMalloc(&x.vbad, 2 * sizeof(unsigned long long)));
    CK(cudaMalloc(&x.nEntered, sizeof(int)));
  }
  uint64_t* slots[NR];
  for (int q = 0; q < NR; ++q) slots[q] = R[q].ctrl + CTRL_BAR;
  for (int r = 0; r < NR; ++r) { CK(cudaSetDevice(r)); CK(cudaMemcpy(R[r].barSlots, slots, sizeof slots, cudaMemcpyHostToDevice)); }
  CK(cudaSetDevice(STRAGGLER));
  CK(cudaEventCreate(&evA)); CK(cudaEventCreate(&evB));
  uint64_t* g;
  CK(cudaHostAlloc(&g, sizeof(uint64_t), cudaHostAllocMapped | cudaHostAllocPortable));
  *g = 0; gateHost = g;

  std::thread(gate_watchdog).detach();

  // Establish all NCCL connections at init.
  setenv("NCCL_RUNTIME_CONNECT", "0", 0);
  // Native NCCL and the untimed 7-rank pre-work run on NCHANNELS channels.
  setenv("NCCL_MIN_NCHANNELS", std::to_string(NCHANNELS).c_str(), 1);
  setenv("NCCL_MAX_NCHANNELS", std::to_string(NCHANNELS).c_str(), 1);
  // Disable NVLS (in-switch reduction).
  setenv("NCCL_NVLS_ENABLE", "0", 1);
  int devs[NR]; for (int r = 0; r < NR; ++r) devs[r] = r;
  NK(ncclCommInitAll(comm, NR, devs));
  NK(ncclCommInitAll(sub, NR - 1, devs));
  for (int r = 0; r < NR; ++r) { CK(cudaSetDevice(r)); CK(cudaDeviceSynchronize()); }
}

// Units are 16-byte aligned; each is split raggedly across the C channels, and
// each channel's share into P pieces of at most Lmax floats (piece_of()).
static bool make_layout(const Algo* A, size_t sizeF, const Cfg& c, Layout& L) {
  if (!A) { L.usedF = sizeF; return true; }
  const int nU = A->nUnits;
  const size_t U = ((sizeF + nU - 1) / nU + 3) / 4 * 4;
  if (nU * U != sizeF && sizeF % nU == 0 && nU != 7) return false;  // never pad the baselines
  size_t Lmax = (size_t)c.Lmul * c.SL;
  if (A->ringPairing) Lmax = std::min(Lmax, (size_t)(c.K / 2) * c.SL);  // K >= 2 * op slices
  const size_t maxCh = (U / 4 + c.C - 1) / c.C * 4;  // longest channel share
  L.U = U; L.usedF = nU * U;
  L.P = (int)((maxCh + Lmax - 1) / Lmax);
  return U >= 4 * (size_t)c.C && L.usedF <= maxF;
}

static void upload_prog(const Algo& A, int NT) {
  for (int r = 0; r < NR; ++r) {
    static RankProg hp;
    std::string e = serialize(A, r, NT / 32, hp);
    if (!e.empty()) { fprintf(stderr, "serialize %s rank %d: %s\n", A.name.c_str(), r, e.c_str()); exit(1); }
    CK(cudaSetDevice(r));
    CK(cudaMemcpy(R[r].prog, &hp, sizeof hp, cudaMemcpyHostToDevice));
  }
}

struct IterRes { float ms; int entered; unsigned long long bad; };

// alg == nullptr -> native ncclAllReduce.
static const bool dbg = getenv("LAZY_DEBUG") != nullptr;
#define DBG(...) do { if (dbg) { fprintf(stderr, "[dbg %.3f] ", now_s()); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)

static IterRes run_iter(const Algo* A, const Layout& L, const Cfg& c, size_t sizeF, double delayMs, bool verify) {
  if (A && A->name == "null") verify = false;
  DBG("iter start %s C=%d P=%d U=%zu", A ? A->name.c_str() : "nccl", c.C, L.P, L.U);
  for (int r = 0; r < NR; ++r) {
    CK(cudaSetDevice(r));
    fill_kernel<<<1024, 512, 0, R[r].s>>>(R[r].D, r, L.usedF);
    CK(cudaMemsetAsync(R[r].nEntered, 0xff, sizeof(int), R[r].s));
  }
  wait_all(60, "fill");
  const uint64_t ep = ++epoch;
  uint64_t* ctrl7 = R[STRAGGLER].ctrl;
  g_enqEp = ep;
  g_enqT0 = now_s();

  for (int r = 0; r < NR; ++r) {
    CK(cudaSetDevice(r));
    gate_kernel<<<1, 1, 0, R[r].s>>>(gateHost, ep);
    barrier_kernel<<<1, 32, 0, R[r].s>>>(R[r].barSlots, r, NR, ep);
  }
  CK(cudaSetDevice(STRAGGLER));
  if (delayMs > 0)
    sleep_kernel<<<1, 1, 0, R[STRAGGLER].s>>>((uint64_t)(delayMs * 1e6), ctrl7 + CTRL_ENTRY, NR - 1, ep, R[STRAGGLER].nEntered);
  CK(cudaEventRecord(evA, R[STRAGGLER].s));

  if (A && A->prework) {
    NK(ncclGroupStart());
    for (int r = 0; r < NR - 1; ++r) {
      if (A->prework == 1)
        NK(ncclReduceScatter(R[r].D, R[r].D + (size_t)r * L.U, L.U, ncclFloat, ncclSum, sub[r], R[r].s));
      else
        NK(ncclAllReduce(R[r].D, R[r].D, L.usedF, ncclFloat, ncclSum, sub[r], R[r].s));  // all units (direct has one)
    }
    NK(ncclGroupEnd());
  }

  if (!A) {
    for (int r = 0; r < NR - 1; ++r) {
      CK(cudaSetDevice(r));
      entry_kernel<<<1, 1, 0, R[r].s>>>(ctrl7 + CTRL_ENTRY + r * FLAG_STRIDE, ep);
    }
    NK(ncclGroupStart());
    for (int r = 0; r < NR; ++r) NK(ncclAllReduce(R[r].D, R[r].D, sizeF, ncclFloat, ncclSum, comm[r], R[r].s));
    NK(ncclGroupEnd());
  } else {
    for (int r = 0; r < NR; ++r) {
      ExecArgs a{};
      a.D = R[r].D; a.fifoLocal = R[r].fifo;
      a.headIn = R[r].head; a.tailIn = R[r].tail; a.cnt = R[r].cnt; a.prog = R[r].prog;
      for (int q = 0; q < NR; ++q) {
        a.Dpeer[q] = R[q].D;
        a.fifoRemote[q] = R[q].fifo + (size_t)r * c.C * c.K * c.SL;
        a.headOut[q] = R[q].head + (size_t)r * CMAX * FLAG_STRIDE;
        a.tailOut[q] = R[q].tail + (size_t)r * CMAX * FLAG_STRIDE;
      }
      a.entryFlag = r < STRAGGLER ? ctrl7 + CTRL_ENTRY + r * FLAG_STRIDE : nullptr;
      a.epoch = ep; a.U = L.U; a.C = c.C; a.P = L.P; a.SL = c.SL; a.K = c.K; a.cntStride = CMAX;
      CK(cudaSetDevice(r));
      lazy_exec_kernel<<<c.C, c.NT, 0, R[r].s>>>(a);
      CK(cudaGetLastError());
    }
  }
  for (int r = 0; r < NR; ++r) {
    CK(cudaSetDevice(r));
    done_kernel<<<1, 1, 0, R[r].s>>>(ctrl7 + CTRL_DONE + r * FLAG_STRIDE, ep);
  }
  CK(cudaSetDevice(STRAGGLER));
  donewait_kernel<<<1, 32, 0, R[STRAGGLER].s>>>(ctrl7 + CTRL_DONE, NR, ep);
  CK(cudaEventRecord(evB, R[STRAGGLER].s));

  DBG("enqueued ep=%lu", (unsigned long)ep);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  *gateHost = ep;  // release every rank at once
  g_enqT0 = 0.0;
  wait_all(60 + 2 * delayMs / 1e3, A ? A->name.c_str() : "nccl");
  DBG("collective done");

  IterRes res{};
  CK(cudaSetDevice(STRAGGLER));
  CK(cudaEventElapsedTime(&res.ms, evA, evB));
  CK(cudaMemcpy(&res.entered, R[STRAGGLER].nEntered, sizeof(int), cudaMemcpyDeviceToHost));
  DBG("timing read %.4f ms", res.ms);
  if (verify) {
    for (int r = 0; r < NR; ++r) {
      CK(cudaSetDevice(r));
      unsigned long long init[2] = {0ull, ~0ull};
      CK(cudaMemcpyAsync(R[r].vbad, init, sizeof init, cudaMemcpyHostToDevice, R[r].s));
      verify_kernel<<<1024, 512, 0, R[r].s>>>(R[r].D, L.usedF, NR, R[r].vbad, R[r].vbad + 1);
    }
    for (int r = 0; r < NR; ++r) {
      unsigned long long v[2];
      CK(cudaSetDevice(r));
      CK(cudaMemcpyAsync(v, R[r].vbad, sizeof v, cudaMemcpyDeviceToHost, R[r].s));
      CK(cudaStreamSynchronize(R[r].s));
      if (v[0]) fprintf(stderr, "  !! rank %d: %llu wrong elements (first at %llu)\n", r, v[0], v[1]);
      res.bad += v[0];
    }
  }
  return res;
}

// Time the 7-rank pre-work alone (host wall clock) to size the ideal delay.
static double time_prework(size_t count, bool allreduce) {
  double best = 1e30;
  for (int it = 0; it < 4; ++it) {
    for (int r = 0; r < NR; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(R[r].s)); }
    double t0 = now_s();
    NK(ncclGroupStart());
    for (int r = 0; r < NR - 1; ++r) {
      if (allreduce) NK(ncclAllReduce(R[r].D, R[r].D, count, ncclFloat, ncclSum, sub[r], R[r].s));
      else NK(ncclReduceScatter(R[r].D, R[r].D + (size_t)r * (count / 7), count / 7, ncclFloat, ncclSum, sub[r], R[r].s));
    }
    NK(ncclGroupEnd());
    wait_all(60, "prework");
    if (it) best = std::min(best, (now_s() - t0) * 1e3);
  }
  return best;
}

static std::vector<long> parse_list(const std::string& s) {
  std::vector<long> v; std::stringstream ss(s); std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(std::stol(t));
  return v;
}
static std::vector<std::string> parse_slist(const std::string& s) {
  std::vector<std::string> v; std::stringstream ss(s); std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
  return v;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt = {
      {"algs", "ring,rhd,allpairs,direct,stragglar,nccl"}, {"sizes", "1048576,16777216,268435456"},
      {"delay", "ideal"}, {"iters", "20"}, {"warmup", "2"}, {"tune-iters", "3"},
      {"SL", "8192,32768"}, {"K", "8"}, {"L", "1,4,16"}, {"NT", "512"}, {"transport", "1"}, {"C", std::to_string(NCHANNELS)},
      {"out", ""}, {"validate-only", "0"}};
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || !opt.count(k.substr(2))) { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    opt[k.substr(2)] = argv[i + 1];
  }

  // 1) Validate every schedule symbolically before touching a GPU.
  auto algNames = parse_slist(opt["algs"]);
  std::map<std::string, std::array<Algo, 2>> algos;  // [transport]
  for (const auto& n : algNames) {
    if (n == "nccl") continue;
    if (n == "null") {  // empty program: measures the harness's fixed overhead
      Algo a; a.name = "null"; a.nUnits = NR; default_init(a);
      algos[n] = {a, a};
      continue;
    }
    for (int tr = 0; tr < 2; ++tr) {
      Algo a;
      if (!build_algo(n, a)) { fprintf(stderr, "unknown algorithm %s\n", n.c_str()); return 1; }
      if (tr == 1) split_exchanges(a);
      std::string e = validate(a, tr == 1);
      int nDirect, nFifo;
      count_transfers(a, nDirect, nFifo);
      if (e.empty())
        fprintf(stderr, "[validate] %-10s transport %d: OK (all ranks hold all 8 contributions, no double counting); "
                        "transfers: %d direct, %d via FIFO\n", n.c_str(), tr, nDirect, nFifo);
      else
        fprintf(stderr, "[validate] %-10s transport %d: %s\n", n.c_str(), tr, e.c_str());
      if (!e.empty()) return 1;
      algos[n][tr] = a;
    }
  }
  if (opt["validate-only"] == "1") return 0;

  auto sizes = parse_list(opt["sizes"]);
  maxF = (size_t)(*std::max_element(sizes.begin(), sizes.end()) / 4) + (4u << 20);

  std::vector<Cfg> grid;
  const int C = std::stoi(opt["C"]);
  if (C < 1 || C > CMAX) { fprintf(stderr, "bad --C\n"); return 1; }
  for (long SL : parse_list(opt["SL"])) for (long K : parse_list(opt["K"]))
    for (long L : parse_list(opt["L"])) for (long NT : parse_list(opt["NT"])) for (long Tr : parse_list(opt["transport"])) {
      if (K > KMAX || SL > SLMAX || SL % 4 || NT > NTMAX || NT % 32 || Tr < 0 || Tr > 1) {
        fprintf(stderr, "bad cfg\n");
        return 1;
      }
      grid.push_back({(int)C, (int)NT, (int)SL, (int)K, (int)L, (int)Tr});
      fifoF = std::max(fifoF, (size_t)NR * C * K * SL);
    }
  setup();
  const int iters = std::stoi(opt["iters"]), warm = std::stoi(opt["warmup"]), tuneIt = std::stoi(opt["tune-iters"]);

  FILE* out = opt["out"].empty() ? stdout : fopen(opt["out"].c_str(), "w");
  fprintf(out, "algorithm,req_bytes,used_bytes,delay_ms,iter,exposed_ms,algbw_GBps,entered_at_arrival,bad_elems,C,NT,SL,K,Lmul,P,transport\n");
  fflush(out);
  unsigned long long totalBad = 0;

  for (long bytes : sizes) {
    const size_t sizeF = bytes / 4;
    // Ungated NCCL warm-up at this size.
    double tar = time_prework(sizeF, true), trs = time_prework(sizeF / 7 * 7, false);
    for (int it = 0; it < 2; ++it) {
      NK(ncclGroupStart());
      for (int r = 0; r < NR; ++r) NK(ncclAllReduce(R[r].D, R[r].D, sizeF, ncclFloat, ncclSum, comm[r], R[r].s));
      NK(ncclGroupEnd());
      wait_all(60, "nccl warmup");
    }
    double delay;
    if (opt["delay"] == "ideal" || opt["delay"] == "ideal-rs") {
      // ideal: hides every algorithm's pre-work. ideal-rs: hides only LEAP's ReduceScatter, so a longer AllReduce
      // pre-work (direct, direct_sag) is partly exposed.
      delay = std::max(0.5, 1.5 * (opt["delay"] == "ideal" ? std::max(tar, trs) : trs) + 0.2);
      fprintf(stderr, "\n== %ld bytes: 7-rank AR %.3f ms, 7-rank RS %.3f ms -> %s delay %.3f ms\n", bytes, tar, trs, opt["delay"].c_str(), delay);
    } else {
      delay = std::stod(opt["delay"]);
      fprintf(stderr, "\n== %ld bytes: delay %.3f ms\n", bytes, delay);
    }

    for (const auto& n : algNames) {
      const Algo* A = n == "nccl" ? nullptr : &algos[n][0];  // layout/prework are the same for both transports
      auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
      Cfg best = grid[0]; Layout bestL;
      if (A) {
        auto measure = [&](const Cfg& c, const Layout& L, int reps) {
          upload_prog(algos[n][c.Tr], c.NT);
          std::vector<float> t;
          for (int it = 0; it < reps + 1; ++it) {
            IterRes r = run_iter(A, L, c, sizeF, delay, true);
            totalBad += r.bad;
            if (it) t.push_back(r.ms);
          }
          return median(t);
        };
        struct Trial { float ms; Cfg c; Layout L; };
        std::vector<Trial> trials;
        std::set<std::tuple<int, int, int, int, int, int>> seen;
        for (const Cfg& c : grid) {
          if (n == "null" && !trials.empty()) break;
          Layout L;
          if (!make_layout(A, sizeF, c, L)) continue;
          if (!seen.insert({c.C, c.NT, c.SL, c.K, L.P, c.Tr}).second) continue;  // same layout as a tried config
          const float m = measure(c, L, tuneIt);
          fprintf(stderr, "  [tune] %-10s C=%2d SL=%6d K=%d L=%2d P=%4d T=%d : %.4f ms\n", n.c_str(), c.C, c.SL, c.K,
                  c.Lmul, L.P, c.Tr, m);
          trials.push_back({m, c, L});
        }
        if (trials.empty()) { fprintf(stderr, "  no valid config for %s\n", n.c_str()); continue; }
        // Re-measure the three best with more iterations.
        std::sort(trials.begin(), trials.end(), [](const Trial& x, const Trial& y) { return x.ms < y.ms; });
        if (trials.size() > 3) trials.resize(3);
        for (Trial& tr : trials) {
          tr.ms = measure(tr.c, tr.L, 3 * tuneIt);
          fprintf(stderr, "  [retune] %-10s C=%2d SL=%6d K=%d L=%2d P=%4d T=%d : %.4f ms\n", n.c_str(), tr.c.C, tr.c.SL,
                  tr.c.K, tr.c.Lmul, tr.L.P, tr.c.Tr, tr.ms);
        }
        const Trial& b = *std::min_element(trials.begin(), trials.end(),
                                           [](const Trial& x, const Trial& y) { return x.ms < y.ms; });
        best = b.c; bestL = b.L;
        upload_prog(algos[n][best.Tr], best.NT);
      } else {
        make_layout(nullptr, sizeF, best, bestL);
      }
      std::vector<float> t;
      int enteredMin = NR, badHere = 0;
      for (int it = 0; it < warm + iters; ++it) {
        IterRes r = run_iter(A, bestL, best, sizeF, delay, true);
        totalBad += r.bad; badHere += r.bad > 0;
        if (it < warm) continue;
        t.push_back(r.ms);
        enteredMin = std::min(enteredMin, r.entered);
        fprintf(out, "%s,%ld,%zu,%.3f,%d,%.5f,%.3f,%d,%llu,%d,%d,%d,%d,%d,%d,%d\n", n.c_str(), bytes, bestL.usedF * 4, delay,
                it - warm, r.ms, bytes / (r.ms * 1e-3) / 1e9, r.entered, r.bad,
                best.C, A ? best.NT : 0, A ? best.SL : 0, A ? best.K : 0, A ? best.Lmul : 0, A ? bestL.P : 0,
                A ? best.Tr : 0);
      }
      fflush(out);
      fprintf(stderr, "  %-10s median %.4f ms  (%.1f GB/s)  entered@arrival(min)=%d  iters-with-errors=%d\n", n.c_str(),
              median(t), bytes / (median(t) * 1e-3) / 1e9, enteredMin, badHere);
    }
  }
  fprintf(stderr, "\nTOTAL wrong elements across all iterations: %llu\n", totalBad);
  if (out != stdout) fclose(out);
  return totalBad ? 3 : 0;
}
