// CPU control plane (Sec. 6.2): one decider thread per node.
// The control block is a shared-memory segment that every process maps and registers with the CUDA driver as host-mapped
// memory. Each GPU's kernel writes its arrival (call id) into ready[me]; the decider, in rank 0's process, polls the ready
// words and publishes (call_id << 8 | straggler) into decision[call % CP_SLOTS], which every kernel polls.
// Ring/rhd calls do not use the control plane.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>

namespace stragglar {

static constexpr int CP_MAX_RANKS = 8;
static constexpr int32_t DECISION_DEFAULT = CP_MAX_RANKS - 1;
static constexpr int CP_SLOTS = 64;

struct alignas(64) Padded {
  std::atomic<uint64_t> v;
  char pad[64 - sizeof(std::atomic<uint64_t>)];
};

enum DecideHow { DECIDE_WITNESSED = 0, DECIDE_ALL_READY = 1, DECIDE_TIMEOUT = 2,
                 DECIDE_PUBLISHED = 3 };

struct ControlBlock {
  // Written by GPU r (device alias), read by the decider; one cache line each.
  Padded ready[CP_MAX_RANKS];
  // Written by the decider, polled by the GPUs: decision[call % CP_SLOTS] = (call_id << 8) | straggler.
  alignas(64) uint64_t decision[CP_SLOTS];
  // Introspection / timing (host only).
  alignas(64) uint64_t progress;              // highest call decided
  alignas(64) uint64_t stats[4 + CP_MAX_RANKS]; // how[4], decided-by-straggler-id[8]
  alignas(64) uint64_t how[CP_SLOTS];
  alignas(64) uint64_t seen_ns[CP_SLOTS];     // host ns when n-1 ready was first seen (0 = never)
  alignas(64) uint64_t pub_ns[CP_SLOTS];      // host ns at publish
  alignas(64) uint64_t arr_ns[CP_SLOTS][CP_MAX_RANKS];  // host ns when the decider first saw rank r ready for this call
};

inline uint64_t cp_now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline int cp_slot(uint64_t call_id) { return (int)(call_id % CP_SLOTS); }

// Decision for call_id if it is (still) in the ring, else -1.
inline int32_t cp_decision(const ControlBlock* cb, uint64_t call_id) {
  const uint64_t v = __atomic_load_n(&cb->decision[cp_slot(call_id)], __ATOMIC_ACQUIRE);
  return (v >> 8) == call_id ? (int32_t)(v & 0xFF) : -1;
}

// One decider iteration: returns the call it decided, or 0.
struct DeciderState {
  uint64_t decided = 0;      // highest call published
  uint64_t waiting = 0;      // call currently being waited on (0 = none)
  uint64_t wait_start_ns = 0;
  uint64_t seen_rank[CP_MAX_RANKS] = {};   // first-sighting ns per rank for `waiting`
  uint64_t seen_n1 = 0;
};

inline uint64_t decider_step(ControlBlock* cb, int nranks, DeciderState& st,
                             uint64_t timeout_ns = 20ull * 1000 * 1000 * 1000) {
  uint64_t ready[CP_MAX_RANKS];
  uint64_t mx = 0;
  for (int r = 0; r < nranks; ++r) {
    ready[r] = cb->ready[r].v.load(std::memory_order_acquire);
    if (ready[r] > mx) mx = ready[r];
  }
  if (mx <= st.decided) return 0;
  // The highest announced call id is the pending one.
  const uint64_t now = cp_now_ns();
  if (st.waiting != mx) {
    st.waiting = mx; st.wait_start_ns = now; st.seen_n1 = 0;
    for (int r = 0; r < nranks; ++r) st.seen_rank[r] = 0;
  }
  int nready = 0, missing = -1;
  for (int r = 0; r < nranks; ++r) {
    if (ready[r] >= mx) { ++nready; if (!st.seen_rank[r]) st.seen_rank[r] = now; }
    else missing = r;
  }
  int32_t value; int how;
  if (nready == nranks - 1) {
    if (!st.seen_n1) st.seen_n1 = now;
    value = missing; how = DECIDE_WITNESSED;
  } else if (nready == nranks) {
    value = DECISION_DEFAULT; how = DECIDE_ALL_READY;   // all arrived between two polls
  } else if (now - st.wait_start_ns > timeout_ns) {
    value = DECISION_DEFAULT; how = DECIDE_TIMEOUT;
  } else {
    return 0;   // fewer than n-1 present
  }
  const int slot = cp_slot(mx);
  for (int r = 0; r < nranks; ++r) cb->arr_ns[slot][r] = st.seen_rank[r];
  cb->seen_ns[slot] = st.seen_n1;
  cb->how[slot] = (uint64_t)how;
  cb->pub_ns[slot] = cp_now_ns();
  cb->stats[how] += 1;
  cb->stats[4 + value] += 1;
  // Publish with one release store.
  __atomic_store_n(&cb->decision[slot], (mx << 8) | (uint64_t)(uint8_t)value, __ATOMIC_RELEASE);
  __atomic_store_n(&cb->progress, mx, __ATOMIC_RELEASE);
  st.decided = mx; st.waiting = 0;
  return mx;
}

}  // namespace stragglar
