// Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <set>

#include "rocksdb/rocksdb_namespace.h"
#include "util/random.h"

namespace ROCKSDB_NAMESPACE {

// Reservation is separate from publication: a reader may select a key only
// after its Put, and all earlier reserved Puts, have completed successfully.
// Readers need only an acquire load; the mutex is used only by insert writers.
class YCSBAcknowledgedCounter {
 public:
  explicit YCSBAcknowledgedCounter(int64_t start)
      : next_(start), acknowledged_(start - 1) {}

  int64_t Next() { return next_.fetch_add(1, std::memory_order_relaxed); }

  int64_t Last() const {
    return acknowledged_.load(std::memory_order_acquire);
  }

  void Acknowledge(int64_t value) {
    std::lock_guard<std::mutex> lock(mutex_);
    int64_t frontier = acknowledged_.load(std::memory_order_relaxed);
    if (value <= frontier) {
      return;
    }
    if (value != frontier + 1) {
      pending_.insert(value);
      return;
    }
    frontier = value;
    while (!pending_.empty() && *pending_.begin() == frontier + 1) {
      frontier = *pending_.begin();
      pending_.erase(pending_.begin());
    }
    acknowledged_.store(frontier, std::memory_order_release);
  }

 private:
  std::atomic<int64_t> next_;
  std::atomic<int64_t> acknowledged_;
  std::mutex mutex_;
  std::set<int64_t> pending_;
};

// db_bench's operation limit is per worker, unlike YCSB's total operationcount.
// Forecast the entire run and leave YCSB's usual 2x headroom for random inserts.
inline int64_t YCSBInitialKeyspaceEnd(int64_t records,
                                    int64_t operations_per_thread, int threads,
                                    double insert_probability) {
  const long double inserts =
      std::ceil(static_cast<long double>(operations_per_thread) * threads *
                insert_probability * 2.0L);
  const long double end = static_cast<long double>(records) + inserts;
  const int64_t max = std::numeric_limits<int64_t>::max();
  return end >= static_cast<long double>(max) ? max
                                            : static_cast<int64_t>(end);
}

// Duration-limited runs can outlive any operation-count forecast. Grow the
// exclusive end geometrically so newly acknowledged keys remain selectable.
inline int64_t YCSBExpandKeyspaceEnd(int64_t current_end,
                                   int64_t last_visible) {
  const int64_t max = std::numeric_limits<int64_t>::max();
  if (current_end < 1) {
    current_end = 1;
  }
  while (current_end <= last_visible && current_end < max) {
    current_end = current_end > max / 2 ? max : current_end * 2;
  }
  return current_end;
}

// Each worker owns its latest generator. Only the acknowledged key count is
// shared; cached distribution parameters are never concurrently mutated.
class YCSBSkewedLatestGenerator {
 public:
  int64_t nextValue(int64_t itemcount, Random64* rand) {
    if (itemcount <= 0) {
      return 0;
    }
    if (itemcount != last_itemcount_) {
      UpdateZeta(itemcount);
      eta_ = (1.0 - std::pow(2.0 / itemcount, 1.0 - theta_)) /
             (1.0 - zeta2theta_ / zetan_);
      last_itemcount_ = itemcount;
    }
    const double u =
        static_cast<double>(rand->Next()) / 18446744073709551616.0;
    const double uz = u * zetan_;
    int64_t zipf;
    if (uz < 1.0) {
      zipf = 0;
    } else if (uz < 1.0 + std::pow(0.5, theta_)) {
      zipf = 1;
    } else {
      zipf = static_cast<int64_t>(
          itemcount * std::pow(eta_ * u - eta_ + 1.0, alpha_));
    }
    if (zipf >= itemcount) {
      zipf = itemcount - 1;
    }
    return itemcount - zipf - 1;
  }

  // A deterministic regression check for the formerly quadratic growth path;
  // this counts exact summation work, not wall time or sampled operations.
  uint64_t ExactZetaTermsForTesting() const { return exact_zeta_terms_; }

 private:
  void UpdateZeta(int64_t itemcount) {
    if (itemcount > kMaxExactItems) {
      // Large initial datasets and jumps across the cutoff stay O(1).
      zetan_ = ApproximateZeta(itemcount);
      return;
    }
    int64_t start = last_itemcount_;
    if (start > itemcount || start > kMaxExactItems) {
      start = 0;
      zetan_ = 0.0;
    }
    for (int64_t i = start; i < itemcount; ++i) {
      zetan_ += 1.0 / std::pow(i + 1, theta_);
    }
    exact_zeta_terms_ += static_cast<uint64_t>(itemcount - start);
  }

  static double ApproximateZeta(int64_t n) {
    const double nd = static_cast<double>(n);
    const double one_minus_theta = 1.0 - theta_;
    const double integral =
        (std::pow(nd, one_minus_theta) - 1.0) / one_minus_theta;
    const double endpoint = 0.5 * (1.0 + std::pow(nd, -theta_));
    const double correction =
        (theta_ / 12.0) * (1.0 - std::pow(nd, -(theta_ + 1.0)));
    return integral + endpoint + correction;
  }

  int64_t last_itemcount_ = 0;
  double zetan_ = 0.0;
  double eta_ = 0.0;
  uint64_t exact_zeta_terms_ = 0;
  static constexpr int64_t kMaxExactItems = 1000000;
  static constexpr double theta_ = 0.99;
  static constexpr double zeta2theta_ = 1.5025000000000002;
  static constexpr double alpha_ = 1.0 / (1.0 - theta_);
};

class YCSBExponentialGenerator {
 public:
  YCSBExponentialGenerator(double percentile, double range)
      : gamma_(-std::log(1.0 - percentile / 100.0) / range) {}

  double nextValue(Random64* rand) const {
    double u = static_cast<double>(rand->Next()) / 18446744073709551616.0;
    if (u >= 1.0) {
      u = 0.9999999999999999;
    }
    return -std::log(1.0 - u) / gamma_;
  }

  int64_t NextOffset(int64_t last_inserted, Random64* rand) const {
    if (last_inserted <= 0) {
      return 0;
    }
    // Reject before conversion to avoid overflow for the unbounded tail.
    // Clamping that tail to the oldest key creates an artificial hot key.
    const double limit = static_cast<double>(last_inserted) + 1.0;
    double offset;
    do {
      offset = nextValue(rand);
    } while (offset >= limit);
    return static_cast<int64_t>(offset);
  }

 private:
  double gamma_;
};

}  // namespace ROCKSDB_NAMESPACE
