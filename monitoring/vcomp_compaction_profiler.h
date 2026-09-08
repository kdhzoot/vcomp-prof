// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
#pragma once

#include <atomic>
#include <cstdint>
#include <utility>

#include "rocksdb/system_clock.h"

namespace ROCKSDB_NAMESPACE {

struct VCompCompactionProfileCounters {
  SystemClock* clock = nullptr;
  std::atomic<uint64_t>* read_nanos = nullptr;
  std::atomic<uint64_t>* write_nanos = nullptr;
  std::atomic<uint64_t>* sort_nanos = nullptr;
  std::atomic<uint64_t>* merge_nanos = nullptr;
  std::atomic<uint64_t>* compress_nanos = nullptr;
  std::atomic<uint64_t>* decompress_nanos = nullptr;
  std::atomic<uint64_t>* sst_build_nanos = nullptr;
};

inline thread_local VCompCompactionProfileCounters*
    vcomp_compaction_profile_counters = nullptr;

class VCompCompactionProfileScope {
 public:
  explicit VCompCompactionProfileScope(
      VCompCompactionProfileCounters* counters)
      : previous_(vcomp_compaction_profile_counters) {
    vcomp_compaction_profile_counters = counters;
  }

  ~VCompCompactionProfileScope() {
    vcomp_compaction_profile_counters = previous_;
  }

  VCompCompactionProfileScope(const VCompCompactionProfileScope&) = delete;
  VCompCompactionProfileScope& operator=(const VCompCompactionProfileScope&) =
      delete;

 private:
  VCompCompactionProfileCounters* previous_;
};

inline bool VCompCompactionProfileActive() {
  return vcomp_compaction_profile_counters != nullptr;
}

inline SystemClock* VCompCompactionProfileClock() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->clock;
}

inline void VCompCompactionProfileAddNanos(std::atomic<uint64_t>* counter,
                                           uint64_t nanos) {
  if (counter != nullptr && nanos > 0) {
    counter->fetch_add(nanos, std::memory_order_relaxed);
  }
}

inline std::atomic<uint64_t>* VCompCompactionProfileReadCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->read_nanos;
}

inline std::atomic<uint64_t>* VCompCompactionProfileWriteCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->write_nanos;
}

inline std::atomic<uint64_t>* VCompCompactionProfileSortCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->sort_nanos;
}

inline std::atomic<uint64_t>* VCompCompactionProfileMergeCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->merge_nanos;
}

inline std::atomic<uint64_t>* VCompCompactionProfileCompressCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->compress_nanos;
}

inline std::atomic<uint64_t>* VCompCompactionProfileDecompressCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->decompress_nanos;
}

inline std::atomic<uint64_t>* VCompCompactionProfileSstBuildCounter() {
  return vcomp_compaction_profile_counters == nullptr
             ? nullptr
             : vcomp_compaction_profile_counters->sst_build_nanos;
}

inline uint64_t VCompCompactionProfileLoadCounter(
    const std::atomic<uint64_t>* counter) {
  return counter == nullptr ? 0 : counter->load(std::memory_order_relaxed);
}

template <typename Fn>
inline void VCompCompactionProfileMeasureExclusiveCounter(
    std::atomic<uint64_t>* target_counter, SystemClock* clock, Fn&& fn) {
  VCompCompactionProfileCounters* counters =
      vcomp_compaction_profile_counters;
  if (clock == nullptr || counters == nullptr || target_counter == nullptr) {
    fn();
    return;
  }

  const uint64_t read_before =
      VCompCompactionProfileLoadCounter(counters->read_nanos);
  const uint64_t write_before =
      VCompCompactionProfileLoadCounter(counters->write_nanos);
  const uint64_t sort_before =
      VCompCompactionProfileLoadCounter(counters->sort_nanos);
  const uint64_t merge_before =
      VCompCompactionProfileLoadCounter(counters->merge_nanos);
  const uint64_t compress_before =
      VCompCompactionProfileLoadCounter(counters->compress_nanos);
  const uint64_t decompress_before =
      VCompCompactionProfileLoadCounter(counters->decompress_nanos);
  const uint64_t sst_build_before =
      VCompCompactionProfileLoadCounter(counters->sst_build_nanos);
  const uint64_t start_nanos = clock->NowNanos();

  fn();

  const uint64_t end_nanos = clock->NowNanos();
  const uint64_t elapsed_nanos =
      end_nanos >= start_nanos ? end_nanos - start_nanos : 0;
  const uint64_t nested_nanos =
      (VCompCompactionProfileLoadCounter(counters->read_nanos) -
       read_before) +
      (VCompCompactionProfileLoadCounter(counters->write_nanos) -
       write_before) +
      (VCompCompactionProfileLoadCounter(counters->sort_nanos) - sort_before) +
      (VCompCompactionProfileLoadCounter(counters->merge_nanos) -
       merge_before) +
      (VCompCompactionProfileLoadCounter(counters->compress_nanos) -
       compress_before) +
      (VCompCompactionProfileLoadCounter(counters->decompress_nanos) -
       decompress_before) +
      (VCompCompactionProfileLoadCounter(counters->sst_build_nanos) -
       sst_build_before);

  VCompCompactionProfileAddNanos(
      target_counter,
      elapsed_nanos > nested_nanos ? elapsed_nanos - nested_nanos : 0);
}

template <typename Fn>
inline void VCompCompactionProfileMeasureExclusiveMerge(SystemClock* clock,
                                                        Fn&& fn) {
  VCompCompactionProfileMeasureExclusiveCounter(
      VCompCompactionProfileMergeCounter(), clock, std::forward<Fn>(fn));
}

template <typename Fn>
inline void VCompCompactionProfileMeasureExclusiveSstBuild(SystemClock* clock,
                                                           Fn&& fn) {
  VCompCompactionProfileMeasureExclusiveCounter(
      VCompCompactionProfileSstBuildCounter(), clock, std::forward<Fn>(fn));
}

class VCompCompactionProfileTimer {
 public:
  VCompCompactionProfileTimer(std::atomic<uint64_t>* counter,
                              SystemClock* clock)
      : counter_(counter), clock_(counter == nullptr ? nullptr : clock),
        start_nanos_(clock_ == nullptr ? 0 : clock_->NowNanos()) {}

  ~VCompCompactionProfileTimer() {
    if (counter_ != nullptr && clock_ != nullptr) {
      const uint64_t now_nanos = clock_->NowNanos();
      VCompCompactionProfileAddNanos(
          counter_, now_nanos >= start_nanos_ ? now_nanos - start_nanos_ : 0);
    }
  }

  VCompCompactionProfileTimer(const VCompCompactionProfileTimer&) = delete;
  VCompCompactionProfileTimer& operator=(
      const VCompCompactionProfileTimer&) = delete;

 private:
  std::atomic<uint64_t>* counter_;
  SystemClock* clock_;
  uint64_t start_nanos_;
};

}  // namespace ROCKSDB_NAMESPACE
