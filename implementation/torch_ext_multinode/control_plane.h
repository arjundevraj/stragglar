// CPU control plane, multi-node (Sec. 6.2). With one node it behaves exactly like torch_ext/control_plane.h.
// Each node keeps the same shared control block. Its thread is an agent: it forwards local arrivals to the root node's
// thread over TCP and writes the root's decision into the local block. The root applies the n-1 rule and sends
// (call, s) to every agent (one host-network round trip per call).
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>

namespace stragglar {

static constexpr int CP_MAX_RANKS = 8;
static constexpr int32_t DECISION_DEFAULT = CP_MAX_RANKS - 1;
static constexpr int CP_SLOTS = 64;
static constexpr int CP_MAX_DIMS = 4;    // collective dimensions the root keeps state for

struct alignas(64) Padded {
  std::atomic<uint64_t> v;
  char pad[64 - sizeof(std::atomic<uint64_t>)];
};

enum DecideHow { DECIDE_WITNESSED = 0, DECIDE_ALL_READY = 1, DECIDE_TIMEOUT = 2,
                 DECIDE_PUBLISHED = 3 };

struct ControlBlock {
  Padded ready[CP_MAX_RANKS];                 // written by GPU r (device alias), read by the node's agent
  alignas(64) uint64_t decision[CP_SLOTS];    // (call_id << 8) | straggler; written by the agent, polled by the local GPUs
  alignas(64) uint64_t progress;              // highest call published on this node
  alignas(64) uint64_t stats[4 + CP_MAX_RANKS]; // how[4], decided-by-straggler-id[8] (per node: each decision counted once)
  alignas(64) uint64_t how[CP_SLOTS];
  alignas(64) uint64_t seen_ns[CP_SLOTS];     // root clock: first n-1 sighting (0 = never)
  alignas(64) uint64_t pub_ns[CP_SLOTS];      // this node's clock: decision written into this block
  alignas(64) uint64_t arr_ns[CP_SLOTS][CP_MAX_RANKS];  // this node's clock: agent first saw local rank r ready for this call
};

inline uint64_t cp_now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline int cp_slot(uint64_t call_id) { return (int)(call_id % CP_SLOTS); }

inline int32_t cp_decision(const ControlBlock* cb, uint64_t call_id) {
  const uint64_t v = __atomic_load_n(&cb->decision[cp_slot(call_id)], __ATOMIC_ACQUIRE);
  return (v >> 8) == call_id ? (int32_t)(v & 0xFF) : -1;
}

// Host-network message between a node agent and the root (fixed size).
struct CpMsg {
  uint32_t type;     // 1 = ARRIVAL (rank, call), 2 = DECISION (call, value, how, t_ns = root's n-1 sighting)
  uint32_t dim;      // collective dimension id
  uint32_t rank;     // global rank (ARRIVAL)
  uint32_t how;      // DecideHow (DECISION)
  uint64_t call;
  uint64_t value;    // straggler id (DECISION)
  uint64_t t_ns;
};
static constexpr uint32_t CP_MSG_ARRIVAL = 1, CP_MSG_DECISION = 2;

// Decision rule over an n-entry array of the highest call announced by each rank. Returns the decided call, or 0.
struct DeciderState {
  uint64_t decided = 0;      // highest call decided
  uint64_t waiting = 0;      // call currently being waited on (0 = none)
  uint64_t wait_start_ns = 0;
  uint64_t seen_n1 = 0;
};

inline uint64_t decide_from(const uint64_t* ready, int nranks, DeciderState& st,
                            int32_t* value, int* how, uint64_t* seen_ns,
                            uint64_t timeout_ns = 20ull * 1000 * 1000 * 1000) {
  uint64_t mx = 0;
  for (int r = 0; r < nranks; ++r) if (ready[r] > mx) mx = ready[r];
  if (mx <= st.decided) return 0;
  // The highest announced call id is the pending one.
  const uint64_t now = cp_now_ns();
  if (st.waiting != mx) { st.waiting = mx; st.wait_start_ns = now; st.seen_n1 = 0; }
  int nready = 0, missing = -1;
  for (int r = 0; r < nranks; ++r) { if (ready[r] >= mx) ++nready; else missing = r; }
  if (nready == nranks - 1) {
    if (!st.seen_n1) st.seen_n1 = now;
    *value = missing; *how = DECIDE_WITNESSED;
  } else if (nready == nranks) {
    *value = DECISION_DEFAULT; *how = DECIDE_ALL_READY;   // all arrived between two polls
  } else if (now - st.wait_start_ns > timeout_ns) {
    *value = DECISION_DEFAULT; *how = DECIDE_TIMEOUT;
  } else {
    return 0;   // fewer than n-1 present
  }
  *seen_ns = st.seen_n1;
  st.decided = mx; st.waiting = 0;
  return mx;
}

// Write a decision into a node's block (the agent side; also the root for its own node).
inline void cp_publish(ControlBlock* cb, uint64_t call, int32_t value, int how, uint64_t seen_ns) {
  const int slot = cp_slot(call);
  cb->seen_ns[slot] = seen_ns;
  cb->how[slot] = (uint64_t)how;
  cb->pub_ns[slot] = cp_now_ns();
  cb->stats[how] += 1;
  cb->stats[4 + value] += 1;
  __atomic_store_n(&cb->decision[slot], (call << 8) | (uint64_t)(uint8_t)value, __ATOMIC_RELEASE);
  __atomic_store_n(&cb->progress, call, __ATOMIC_RELEASE);
}

}  // namespace stragglar
