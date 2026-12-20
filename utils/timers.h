#pragma once

#include <array>
#include <atomic>
#include <string_view>
#include <chrono>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

enum TimerIdx {
  ENTERING = 0,
  JOIN,
  LEAVING,
  FLOW,
  TREE,
  POTENTIAL,
  INIT,
  FEASIBLE,
  SHIFT,
  INITIAL_PIVOTS,
  COST,
  TIMER_COUNT,
};

#ifdef FASTEST_OT_ENABLE_PROFILING

struct AggTimer {
  TimerIdx idx;
  std::chrono::high_resolution_clock::time_point start;

  AggTimer(TimerIdx i) : idx(i) {
    start = std::chrono::high_resolution_clock::now();
  }

  ~AggTimer() {
    auto end = std::chrono::high_resolution_clock::now();
    auto diff =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    get_local_stats()[idx].fetch_add(diff, std::memory_order_relaxed);
  }

  // Each thread gets its own heap-allocated array (via shared_ptr).
  // The array outlives the thread because the global registry holds a second
  // reference, so dump() can safely read/write it after the thread exits.
  using ThreadStats = std::array<std::atomic<long long>, TIMER_COUNT>;

  static std::atomic<long long>* get_local_stats() {
    thread_local std::shared_ptr<ThreadStats>
        local_stats = []() {
          auto ptr = std::make_shared<ThreadStats>();
          std::lock_guard<std::mutex> lock(get_registry_mutex());
          get_all_threads_stats().push_back(ptr);
          return ptr;
        }();
    return local_stats->data();
  }

  // Central tracking structures for the dump/aggregation phase
  static std::mutex& get_registry_mutex() {
    static std::mutex mtx;
    return mtx;
  }

  static std::vector<std::shared_ptr<ThreadStats>>&
  get_all_threads_stats() {
    static std::vector<std::shared_ptr<ThreadStats>>
        all_stats;
    return all_stats;
  }

  static void dump() {
    const char* names[] = {"EnteringArc",   "JoinNode",   "LeavingArc",
                           "ChangeFlow",    "UpdateTree", "UpdatePotential",
                           "Init",          "Feasible",   "Shift",
                           "InitialPivots", "Cost"};

    long long global_stats[TIMER_COUNT] = {0};

    // Aggregate data from all threads under a lock.
    // All arrays are heap-allocated so the pointers are always valid.
    {
      std::lock_guard<std::mutex> lock(get_registry_mutex());
      for (auto& arr : get_all_threads_stats()) {
        for (int i = 0; i < TIMER_COUNT; ++i) {
          global_stats[i] += (*arr)[i].exchange(0, std::memory_order_relaxed);
        }
      }
    }

    std::cerr << "\n--- SIMPLEX AGGREGATE TIMES ---\n";
    for (int i = 0; i < TIMER_COUNT; ++i) {
      std::cerr << names[i] << ": " << global_stats[i] / 1e6 << " ms\n";
    }
  }
};

class Timer {
 public:
  Timer(const std::string& name = "Task") : m_name(name), m_active(true) {
    start(name);
  }

  // New reset function: stops previous task and starts a new one
  void reset(const std::string& newName) {
    stop();
    start(newName);
  }

  // Explicitly stop and print
  void stop() {
    if (!m_active) return;

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> ms = end - m_start;

    // Use std::cerr to ensure it bypasses most Python stdout buffering
    std::cerr << "[TIMER] " << m_name << ": " << ms.count() << " ms"
              << std::endl;
    m_active = false;
  }

  // Destructor ensures output if stop() wasn't called
  ~Timer() { stop(); }

 private:
  void start(const std::string& name) {
    m_name = name;
    m_active = true;
    m_start = std::chrono::high_resolution_clock::now();
  }

  std::string m_name;
  bool m_active;
  std::chrono::time_point<std::chrono::high_resolution_clock> m_start;
};

#else

struct AggTimer {
  explicit constexpr AggTimer(TimerIdx) noexcept {}
  static constexpr void dump() noexcept {}
};

class Timer {
 public:
  explicit constexpr Timer(std::string_view = {}) noexcept {}
  constexpr void reset(std::string_view) noexcept {}
  constexpr void stop() noexcept {}
};

#endif
