#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "fastest_ot/thread_pool.h"

TEST(CostThreadPoolTest, DynamicJobsRunBeforeProducerFinishes) {
  fastest_ot::CostThreadPool pool(2);
  std::atomic<uint64_t> completed{0};

  pool.dispatchDynamic<uint64_t>(
      [&](auto publish) {
        publish(1);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (completed.load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::yield();
        }
        EXPECT_GT(completed.load(std::memory_order_acquire), 0);
        for (uint64_t job = 2; job <= 1000; ++job) publish(job);
      },
      [&](uint64_t) { completed.fetch_add(1, std::memory_order_release); });

  EXPECT_EQ(completed.load(), 1000);
}

TEST(CostThreadPoolTest, DynamicBatchLimitsActiveWorkers) {
  fastest_ot::CostThreadPool pool(4);
  std::mutex threadIdsMutex;
  std::set<std::thread::id> threadIds;
  pool.dispatchDynamic<uint64_t>(
      1,
      [](auto publish) {
        for (uint64_t job = 0; job < 1024; ++job) publish(job);
      },
      [&](uint64_t) {
        std::lock_guard lock(threadIdsMutex);
        threadIds.insert(std::this_thread::get_id());
      });

  EXPECT_LE(threadIds.size(), 2);
}

TEST(CostThreadPoolTest, DynamicAndFixedBatchesCanBeReused) {
  fastest_ot::CostThreadPool pool(3);
  std::atomic<uint64_t> sum{0};
  for (uint64_t batch = 0; batch < 4; ++batch) {
    pool.dispatchDynamic<uint64_t>(
        [batch](auto publish) {
          for (uint64_t job = 0; job < 257; ++job) {
            publish(batch * 257 + job);
          }
        },
        [&](uint64_t job) { sum.fetch_add(job, std::memory_order_relaxed); });
    pool.dispatch(7, [&](uint64_t job) {
      sum.fetch_add(job, std::memory_order_relaxed);
    });
  }

  uint64_t expected = 4 * 7 * 6 / 2;
  for (uint64_t batch = 0; batch < 4; ++batch) {
    for (uint64_t job = 0; job < 257; ++job) expected += batch * 257 + job;
  }
  EXPECT_EQ(sum.load(), expected);
}

TEST(CostThreadPoolTest, DynamicWorkerExceptionsDoNotStrandBatch) {
  fastest_ot::CostThreadPool pool(2);
  EXPECT_THROW(
      pool.dispatchDynamic<uint64_t>(
          [](auto publish) {
            for (uint64_t job = 0; job < 20; ++job) publish(job);
          },
          [](uint64_t job) {
            if (job == 3) throw std::runtime_error("expected");
          }),
      std::runtime_error);

  std::atomic<uint64_t> completed{0};
  pool.dispatchDynamic<uint64_t>(
      [&](auto publish) { publish(1); },
      [&](uint64_t) { completed.fetch_add(1, std::memory_order_relaxed); });
  EXPECT_EQ(completed.load(), 1);
}

TEST(CostThreadPoolTest, DynamicRingWrapsWithCallerOnlyAndWithHelpers) {
  constexpr uint64_t jobCount = 1024;
  fastest_ot::CostThreadPool pool(2);
  for (uint32_t helperLimit : {0, 2}) {
    std::array<std::atomic<int>, jobCount> visits{};
    pool.dispatchDynamic<uint64_t>(
        helperLimit,
        [](auto publish) {
          for (uint64_t job = 0; job < jobCount; ++job) publish(job);
        },
        [&](uint64_t job) { visits.at(job).fetch_add(1, std::memory_order_relaxed); });
    for (const auto& count : visits) EXPECT_EQ(count.load(), 1);
  }
}

TEST(CostThreadPoolTest, ProducerExceptionRetiresPublishedJobs) {
  fastest_ot::CostThreadPool pool(2);
  std::atomic<int> completed{0};
  EXPECT_THROW(
      pool.dispatchDynamic<uint64_t>(
          [](auto publish) {
            for (uint64_t job = 0; job < 10; ++job) publish(job);
            throw std::runtime_error("producer failed");
          },
          [&](uint64_t) { completed.fetch_add(1, std::memory_order_relaxed); }),
      std::runtime_error);
  EXPECT_EQ(completed.load(), 10);
  pool.dispatch(5, [&](uint64_t) {
    completed.fetch_add(1, std::memory_order_relaxed);
  });
  EXPECT_EQ(completed.load(), 15);
}
