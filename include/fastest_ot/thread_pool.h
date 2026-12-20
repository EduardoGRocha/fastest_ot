#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// Portable architecture-specific spin loop hint
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
inline void cpu_relax() { _mm_pause(); }
#elif defined(_MSC_VER) && (defined(_M_ARM) || defined(_M_ARM64))
#include <intrin.h>
inline void cpu_relax() { __yield(); }
#elif defined(__ARM_ARCH) || defined(__aarch64__)
inline void cpu_relax() { asm volatile("yield" ::: "memory"); }
#else
inline void cpu_relax() { std::this_thread::yield(); }
#endif

namespace fastest_ot {

// One caller submits a batch at a time. Fixed jobs use the shared chunk
// counter, while dynamic jobs pass through a single-producer ring.
class CostThreadPool {
  struct alignas(8) DynamicJob {
    std::byte data[16]{};
  };
  struct DynamicSlot {
    std::atomic<uint64_t> sequence{0};
    DynamicJob job;
  };
  enum class BatchKind { Fixed, Dynamic };

  // The generation and admission counts change together. A delayed worker
  // cannot claim a permit in a later batch using an earlier generation.
  static constexpr uint64_t kGenerationStep = uint64_t{1} << 32;
  static constexpr uint64_t kPermit = uint64_t{1} << 16;
  static constexpr uint64_t kActiveMask = kPermit - 1;
  static constexpr uint64_t kPermitMask = kActiveMask << 16;
  static constexpr uint32_t kProducerDone = 1;

 public:
  explicit CostThreadPool(
      uint32_t numThreads = std::thread::hardware_concurrency())
      : numThreads_(numThreads == 0 ? 1 : numThreads),
        queueCapacity_(std::bit_ceil(size_t{2} * numThreads_)),
        queue_(std::make_unique<DynamicSlot[]>(queueCapacity_)) {
    for (size_t i = 0; i < queueCapacity_; ++i) {
      queue_[i].sequence.store(i, std::memory_order_relaxed);
    }
    workers_.reserve(numThreads_);
    for (uint32_t i = 0; i < numThreads_; ++i) {
      workers_.emplace_back([this] { _workerLoop(); });
    }
  }

  ~CostThreadPool() {
    shutdown_.store(true, std::memory_order_relaxed);
    batchState_.fetch_add(kGenerationStep, std::memory_order_release);
    batchState_.notify_all();
    for (auto& worker : workers_) worker.join();
  }

  CostThreadPool(const CostThreadPool&) = delete;
  CostThreadPool& operator=(const CostThreadPool&) = delete;

  template <typename Fn>
  void dispatch(uint64_t totalJobs, Fn fn) {
    if (totalJobs == 0) return;

    fnCtx_ = &fn;
    fnPtr_ = [](void* ctx, uint64_t job) {
      (*static_cast<Fn*>(ctx))(job);
    };
    totalJobs_ = totalJobs;
    chunkSize_ = std::max<uint64_t>(1, totalJobs / (numThreads_ * uint64_t{8}));
    nextJob_.store(0, std::memory_order_relaxed);
    _openBatch(BatchKind::Fixed, numThreads_);
    _drainFixed();
    _retireBatch();
    if (batchError_) std::rethrow_exception(batchError_);
  }

  template <typename Job, typename Producer, typename Fn>
  void dispatchDynamic(Producer&& producer, Fn&& fn) {
    dispatchDynamic<Job>(numThreads_, std::forward<Producer>(producer),
                         std::forward<Fn>(fn));
  }

  template <typename Job, typename Producer, typename Fn>
  void dispatchDynamic(uint32_t maxWorkers, Producer&& producer, Fn&& fn) {
    static_assert(std::is_trivially_copyable_v<Job>);
    static_assert(std::is_default_constructible_v<Job>);
    static_assert(sizeof(Job) <= sizeof(DynamicJob));
    static_assert(alignof(Job) <= alignof(DynamicJob));

    // The callable is constructed once. Its reference stays valid until all
    // consumers retire, including when either callback throws.
    dynamicFn_ = [&fn](const DynamicJob& queued) {
      Job job;
      std::memcpy(&job, queued.data, sizeof(Job));
      fn(job);
    };
    workEpoch_.store(0, std::memory_order_relaxed);
    _openBatch(BatchKind::Dynamic, std::min(maxWorkers, numThreads_));

    std::exception_ptr producerError;
    try {
      producer([this](const Job& job) { _publish(job); });
    } catch (...) {
      producerError = std::current_exception();
    }
    workEpoch_.fetch_or(kProducerDone, std::memory_order_release);
    workEpoch_.notify_all();

    _drainDynamic();
    _retireBatch();
    dynamicFn_ = nullptr;
    if (producerError) std::rethrow_exception(producerError);
    if (batchError_) std::rethrow_exception(batchError_);
  }

  [[nodiscard]] uint32_t numThreads() const noexcept { return numThreads_; }

 private:
  static uint64_t _generation(uint64_t state) { return state >> 32; }

  void _openBatch(BatchKind kind, uint32_t maxWorkers) {
    kind_ = kind;
    batchError_ = nullptr;
    const auto permits = std::min<uint64_t>(maxWorkers, kActiveMask);
    // The preceding batch has no permits and no active workers.
    batchState_.fetch_add(kGenerationStep | (permits * kPermit),
                          std::memory_order_release);
    if (kind == BatchKind::Fixed) {
      batchState_.notify_all();
    } else {
      for (uint64_t i = 0; i < permits; ++i) batchState_.notify_one();
    }
  }

  void _retireBatch() {
    // All work has been claimed. Close admission before checking for workers
    // still using the batch descriptor or executing a claimed job.
    auto state = batchState_.fetch_and(~kPermitMask, std::memory_order_acq_rel) &
                 ~kPermitMask;
    while ((state & kActiveMask) != 0) {
      batchState_.wait(state, std::memory_order_acquire);
      state = batchState_.load(std::memory_order_acquire);
    }
  }

  void _workerLoop() {
    uint64_t seen = 0;
    while (true) {
      auto state = batchState_.load(std::memory_order_acquire);
      if (_generation(state) == seen) {
        for (int spin = 0; spin < 1000; ++spin) {
          state = batchState_.load(std::memory_order_acquire);
          if (_generation(state) != seen) break;
          cpu_relax();
        }
        if (_generation(state) == seen) {
          batchState_.wait(state, std::memory_order_acquire);
          continue;
        }
      }
      if (shutdown_.load(std::memory_order_relaxed)) return;

      seen = _generation(state);
      while (_generation(state) == seen && (state & kPermitMask) != 0) {
        if (batchState_.compare_exchange_weak(state, state - kPermit + 1,
                                             std::memory_order_acquire,
                                             std::memory_order_relaxed)) {
          if (kind_ == BatchKind::Dynamic) {
            _drainDynamic();
          } else {
            _drainFixed();
          }
          const auto prior = batchState_.fetch_sub(1, std::memory_order_acq_rel);
          if ((prior & kActiveMask) == 1) batchState_.notify_all();
          break;
        }
      }
    }
  }

  void _recordError() {
    std::lock_guard lock(errorMutex_);
    if (!batchError_) batchError_ = std::current_exception();
  }

  void _drainFixed() {
    while (true) {
      const auto begin = nextJob_.fetch_add(chunkSize_, std::memory_order_relaxed);
      if (begin >= totalJobs_) break;
      const auto end = std::min(begin + chunkSize_, totalJobs_);
      for (auto job = begin; job < end; ++job) {
        try {
          fnPtr_(fnCtx_, job);
        } catch (...) {
          _recordError();
        }
      }
    }
  }

  bool _tryPop(DynamicJob& job) {
    auto head = queueHead_.load(std::memory_order_relaxed);
    while (true) {
      auto& slot = queue_[head & (queueCapacity_ - 1)];
      if (slot.sequence.load(std::memory_order_acquire) != head + 1) {
        const auto nextHead = queueHead_.load(std::memory_order_relaxed);
        if (nextHead == head) return false;
        head = nextHead;
        continue;
      }
      if (queueHead_.compare_exchange_weak(head, head + 1,
                                           std::memory_order_relaxed)) {
        job = slot.job;
        slot.sequence.store(head + queueCapacity_, std::memory_order_release);
        return true;
      }
    }
  }

  void _runDynamic(const DynamicJob& job) {
    try {
      dynamicFn_(job);
    } catch (...) {
      _recordError();
    }
  }

  template <typename Job>
  void _publish(const Job& job) {
    auto& slot = queue_[queueTail_ & (queueCapacity_ - 1)];
    while (slot.sequence.load(std::memory_order_acquire) != queueTail_) {
      DynamicJob ready;
      if (_tryPop(ready)) {
        _runDynamic(ready);
      } else {
        cpu_relax();
      }
    }
    std::memcpy(slot.job.data, &job, sizeof(Job));
    slot.sequence.store(++queueTail_, std::memory_order_release);
    // Leave the low bit available for closing the batch.
    workEpoch_.fetch_add(2, std::memory_order_release);
    workEpoch_.notify_one();
  }

  void _drainDynamic() {
    DynamicJob job;
    while (true) {
      const auto epoch = workEpoch_.load(std::memory_order_acquire);
      if (_tryPop(job)) {
        _runDynamic(job);
      } else if ((epoch & kProducerDone) != 0) {
        // The acquired close event makes every publication visible.
        return;
      } else {
        workEpoch_.wait(epoch, std::memory_order_acquire);
      }
    }
  }

  const uint32_t numThreads_;
  std::vector<std::thread> workers_;

  alignas(64) std::atomic<uint64_t> batchState_{0};
  std::atomic<bool> shutdown_{false};
  BatchKind kind_{BatchKind::Fixed};

  alignas(64) void* fnCtx_{nullptr};
  void (*fnPtr_)(void*, uint64_t){nullptr};
  uint64_t totalJobs_{0};
  uint64_t chunkSize_{1};
  alignas(64) std::atomic<uint64_t> nextJob_{0};

  const size_t queueCapacity_;
  std::unique_ptr<DynamicSlot[]> queue_;
  alignas(64) uint64_t queueTail_{0};  // Only the producer writes this.
  alignas(64) std::atomic<uint64_t> queueHead_{0};
  alignas(64) std::atomic<uint32_t> workEpoch_{0};
  std::function<void(const DynamicJob&)> dynamicFn_;
  std::exception_ptr batchError_;
  std::mutex errorMutex_;
};

}  // namespace fastest_ot
