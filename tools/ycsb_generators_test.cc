// Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

#include "tools/ycsb_generators.h"

namespace ROCKSDB_NAMESPACE {

TEST(YCSBGeneratorsTest, ReservationsAreNotVisibleBeforeAcknowledgment) {
  YCSBAcknowledgedCounter counter(100);
  ASSERT_EQ(99, counter.Last());
  ASSERT_EQ(100, counter.Next());
  ASSERT_EQ(101, counter.Next());
  ASSERT_EQ(102, counter.Next());
  ASSERT_EQ(99, counter.Last());

  // An insert completing ahead of an earlier insert must not expose the gap.
  counter.Acknowledge(102);
  ASSERT_EQ(99, counter.Last());
  counter.Acknowledge(100);
  ASSERT_EQ(100, counter.Last());
  counter.Acknowledge(102);
  ASSERT_EQ(100, counter.Last());
  counter.Acknowledge(101);
  ASSERT_EQ(102, counter.Last());
  counter.Acknowledge(100);
  ASSERT_EQ(102, counter.Last());
}

TEST(YCSBGeneratorsTest, EmptyAcknowledgedCounterStartsBeforeKeyZero) {
  YCSBAcknowledgedCounter counter(0);
  ASSERT_EQ(-1, counter.Last());
  ASSERT_EQ(0, counter.Next());
  ASSERT_EQ(-1, counter.Last());
  counter.Acknowledge(0);
  ASSERT_EQ(0, counter.Last());
}

TEST(YCSBGeneratorsTest, ConcurrentAcknowledgmentsDoNotCrossAnInsertGap) {
  constexpr int64_t kInitialRecords = 100;
  constexpr int kThreads = 8;
  constexpr int kInsertsPerThread = 1000;
  constexpr int kTotalInserts = kThreads * kInsertsPerThread;
  YCSBAcknowledgedCounter counter(kInitialRecords);
  const int64_t delayed_insert = counter.Next();
  std::vector<std::atomic<int>> reservations(kTotalInserts);
  for (auto& reservation : reservations) {
    reservation.store(0);
  }
  std::atomic<bool> invalid_reservation{false};
  std::atomic<bool> crossed_gap{false};
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&] {
      for (int i = 0; i < kInsertsPerThread; ++i) {
        const int64_t key = counter.Next();
        const int64_t index = key - delayed_insert - 1;
        if (index < 0 || index >= kTotalInserts) {
          invalid_reservation.store(true);
          continue;
        }
        reservations[static_cast<size_t>(index)].fetch_add(1);
        if ((i % 7) == 0) {
          std::this_thread::yield();
        }
        counter.Acknowledge(key);
        if (counter.Last() != kInitialRecords - 1) {
          crossed_gap.store(true);
        }
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }

  ASSERT_FALSE(invalid_reservation.load());
  ASSERT_FALSE(crossed_gap.load());
  for (const auto& reservation : reservations) {
    ASSERT_EQ(1, reservation.load());
  }
  ASSERT_EQ(kInitialRecords - 1, counter.Last());
  counter.Acknowledge(delayed_insert);
  ASSERT_EQ(kInitialRecords + kTotalInserts, counter.Last());
}

TEST(YCSBGeneratorsTest, LatestHandlesSmallAndLargeKeyspaces) {
  for (const int64_t itemcount : {int64_t{1}, int64_t{2}, int64_t{32},
                                 int64_t{10000000000}}) {
    YCSBSkewedLatestGenerator generator;
    Random64 random(301);
    for (int i = 0; i < 10000; ++i) {
      const int64_t key = generator.nextValue(itemcount, &random);
      ASSERT_GE(key, 0);
      ASSERT_LT(key, itemcount);
    }
  }
}

TEST(YCSBGeneratorsTest, LatestExtendsZetaInsteadOfRecomputingIt) {
  YCSBSkewedLatestGenerator generator;
  Random64 random(301);
  generator.nextValue(100000, &random);
  ASSERT_EQ(100000U, generator.ExactZetaTermsForTesting());

  // One insertion must add one term, not recalculate all 100001 terms.
  generator.nextValue(100001, &random);
  ASSERT_EQ(100001U, generator.ExactZetaTermsForTesting());
  for (int i = 0; i < 100; ++i) {
    generator.nextValue(100001, &random);
  }
  ASSERT_EQ(100001U, generator.ExactZetaTermsForTesting());

  for (int64_t count = 100002; count <= 101000; ++count) {
    const int64_t key = generator.nextValue(count, &random);
    ASSERT_GE(key, 0);
    ASSERT_LT(key, count);
  }
  ASSERT_EQ(101000U, generator.ExactZetaTermsForTesting());
}

TEST(YCSBGeneratorsTest, LatestPreservesZipfianProbabilityOfNewestKey) {
  constexpr int64_t kRecords = 128;
  constexpr int kSamples = 20000;
  YCSBSkewedLatestGenerator generator;
  Random64 random(301);
  int newest = 0;
  for (int i = 0; i < kSamples; ++i) {
    newest += generator.nextValue(kRecords, &random) == kRecords - 1;
  }
  double zeta = 0.0;
  for (int64_t rank = 1; rank <= kRecords; ++rank) {
    zeta += std::pow(static_cast<double>(rank), -0.99);
  }
  ASSERT_NEAR(static_cast<double>(newest) / kSamples, 1.0 / zeta, 0.015);
}

TEST(YCSBGeneratorsTest, LatestLargeKeyspaceDoesNotSumEveryRecord) {
  YCSBSkewedLatestGenerator generator;
  Random64 random(301);
  generator.nextValue(10000000000, &random);
  ASSERT_EQ(0U, generator.ExactZetaTermsForTesting());
  generator.nextValue(10000000001, &random);
  ASSERT_LE(generator.ExactZetaTermsForTesting(), 1U);
}

TEST(YCSBGeneratorsTest, WorkerLocalLatestStreamsMatchSerialExecution) {
  constexpr int kThreads = 4;
  constexpr int kSamples = 1000;
  std::vector<std::vector<int64_t>> expected(
      kThreads, std::vector<int64_t>(kSamples));
  std::vector<std::vector<int64_t>> observed(
      kThreads, std::vector<int64_t>(kSamples));
  for (int t = 0; t < kThreads; ++t) {
    YCSBSkewedLatestGenerator generator;
    Random64 random(301 + t);
    for (int i = 0; i < kSamples; ++i) {
      expected[t][i] = generator.nextValue(1000 + i * 3, &random);
    }
  }
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t] {
      YCSBSkewedLatestGenerator generator;
      Random64 random(301 + t);
      for (int i = 0; i < kSamples; ++i) {
        observed[t][i] = generator.nextValue(1000 + i * 3, &random);
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  ASSERT_EQ(expected, observed);
}

TEST(YCSBGeneratorsTest, ExponentialOffsetsScaleWithAbsoluteKeyspaceRange) {
  YCSBExponentialGenerator small(95.0, 20.0);
  YCSBExponentialGenerator large(95.0, 2000.0);
  Random64 small_random(301);
  Random64 large_random(301);
  for (int i = 0; i < 1000; ++i) {
    const double small_offset = small.nextValue(&small_random);
    const double large_offset = large.nextValue(&large_random);
    ASSERT_NEAR(large_offset, 100.0 * small_offset,
                1e-10 * (1.0 + large_offset));
  }
}

TEST(YCSBGeneratorsTest, ExponentialRejectsOutOfRangeOffsetsWithoutClamping) {
  YCSBExponentialGenerator generator(95.0, 64.0);
  Random64 random(301);
  ASSERT_EQ(0, generator.NextOffset(0, &random));
  constexpr int kSamples = 10000;
  int upper_endpoint = 0;
  for (int i = 0; i < kSamples; ++i) {
    const int64_t offset = generator.NextOffset(16, &random);
    ASSERT_GE(offset, 0);
    ASSERT_LE(offset, 16);
    upper_endpoint += offset == 16;
  }
  // Clamping a draw outside the keyspace would put roughly 45% at offset 16;
  // the conditional exponential distribution assigns it only about 4%.
  ASSERT_GT(upper_endpoint, 100);
  ASSERT_LT(upper_endpoint, 1000);
}

TEST(YCSBGeneratorsTest, InsertForecastAccountsForAllWorkersAndRoundsUp) {
  ASSERT_EQ(251000,
            YCSBInitialKeyspaceEnd(1000, 1000000, 1, 0.125));
  ASSERT_EQ(4001000,
            YCSBInitialKeyspaceEnd(1000, 1000000, 16, 0.125));
  ASSERT_EQ(1002, YCSBInitialKeyspaceEnd(1000, 3, 1, 0.25));
  ASSERT_EQ(1000, YCSBInitialKeyspaceEnd(1000, 1000000, 16, 0.0));
}

TEST(YCSBGeneratorsTest, InsertForecastAndDurationGrowthSaturateSafely) {
  const int64_t max = std::numeric_limits<int64_t>::max();
  ASSERT_EQ(max, YCSBInitialKeyspaceEnd(max - 5, 10, 1, 1.0));
  ASSERT_EQ(max, YCSBInitialKeyspaceEnd(1000, max, 64, 0.125));

  ASSERT_EQ(1000, YCSBExpandKeyspaceEnd(1000, 999));
  ASSERT_EQ(2000, YCSBExpandKeyspaceEnd(1000, 1000));
  ASSERT_EQ(32000, YCSBExpandKeyspaceEnd(1000, 16384));
  ASSERT_EQ(max, YCSBExpandKeyspaceEnd(max / 2 + 1, max - 1));
}

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
