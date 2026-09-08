# YCSB correctness fixes and validation

Validated on 2026-09-08, starting from `ad345abd4e2e48aed3505789a65c999cd0fe40a4`.
The implementation and tests are tracked by the commit containing this report.
These are small correctness checks, not performance-comparison experiments.
No existing research databases or historical experiment results were modified.

## Scope

- Each worker owns its mutable latest-generator parameters. Exponential
  selection no longer writes an unused shared member.
- Insert ID reservation is separate from publication. Only the contiguous
  prefix of successfully completed Puts is readable; an out-of-order completion
  cannot expose a pending earlier insertion. Read-side publication checks use
  an atomic load; a mutex protects acknowledgment by insert writers only.
- Latest extends its exact zeta sum by newly added terms for up to one million
  records. Larger initial datasets and threshold crossings use the existing
  constant-time approximation.
- Fixed-operation Zipfian forecasts include all workers and normalized insert
  probability. Timed runs ignore `--reads` when forecasting, start at the loaded
  range, and grow geometrically as acknowledged inserts exhaust the range.
- Exponential range is proportional to record count. Offsets beyond the readable
  range are resampled, not clamped to the oldest key.
- All YCSB key encoding uses the initial record count as its prefix parameter,
  matching loading and keeping inserted keys' encodings stable as the DB grows.
- Scan logs distinguish actual visited rows from requested rows, and iterator
  errors fail the process. The existing Stats merger retains one worker's text
  message: `scanned`, average lengths, and the text Get counters are per-worker,
  not run-wide totals. The smoke harness verifies all workers' Gets using engine
  counters instead.

Inserting with multiple independent DBs or with a fixed `--use_existing_keys`
list is explicitly rejected: neither mode can use this single insertion frontier.

Deliberately unchanged: numeric/binary key encoding rather than YCSB's hashed
string keys; the existing FNV scrambling convention; whole-value updates and
RMW; scan result materialization; `std::string` Get/value-copy behavior; workload
mixes and the existing latest distribution constants/large-N approximation.
This remains a KV adaptation, not the full official field-oriented YCSB binding.

## Reproduce

Run from the `vcomp-prof` repository root:

```bash
bash make.sh
CC=gcc-11 CXX=g++-11 make DEBUG_LEVEL=0 ycsb_generators_test -j 8
./ycsb_generators_test --gtest_repeat=5
python3 tools/ycsb_smoke_test.py --db-bench ./db_bench
```

`make.sh` builds `static_lib db_bench` with GCC/G++ 11 in Release mode
(`DEBUG_LEVEL=0`, `-O2`, `-DNDEBUG`). The helper test has a standalone Make target
and a CMake test target; it does not require debug-only RocksDB DB test hooks.
The original combined `db_bench_tool_test` target could not be built against the
Release library because its existing DB test utilities reference debug-only
methods. No changes to those unrelated utilities were needed.

The smoke script runs each case sequentially. It creates a unique temporary
directory, records exact commands, outputs, binary SHA-256, and `summary.json`,
and retains those artifacts. Its checksum-error case intentionally changes one
byte in an SST created by that case; it never targets an existing DB.

ThreadSanitizer helper validation (separate from the Release benchmark binary):

```bash
ycsb_tsan_dir=$(mktemp -d /tmp/ycsb-tsan.XXXXXX)
g++-11 -std=c++17 -O1 -g -fsanitize=thread -pthread \
  -I. -Iinclude -isystem third-party/gtest-1.8.1/fused-src \
  tools/ycsb_generators_test.cc \
  third-party/gtest-1.8.1/fused-src/gtest/gtest-all.cc \
  -o "$ycsb_tsan_dir/ycsb_generators_tsan_test"
"$ycsb_tsan_dir/ycsb_generators_tsan_test" --gtest_repeat=5
```

This sanitizes the helper tests, not the full RocksDB engine or db_bench process.

## Observed results

- Release helper tests: 12 tests, repeated 5 times, all passed.
- ThreadSanitizer helper tests: the same 12 tests repeated 5 times, all passed,
  with no race report.
- Independent CMake Debug helper target and CTest registration: all 12 passed.
- Release smoke: all 13 cases passed, including expected scan-error failure.
- All Get attempts in the successful smoke cases were found, verified using
  `rocksdb.number.keys.read` against the sum of memtable/L0/L1/L2-and-up hits.

| Smoke case | Records initially loaded | Workers | Operations | Result |
| --- | ---: | ---: | ---: | --- |
| A, B, C, D, E, F, each separately | 10,000 | 4 | 8,000 each | Passed |
| Uniform C with prefix | 10,000 | 8 | 16,000 | All 16,000 Gets found |
| Latest D with prefix | 10,000 | 8 | 16,000 | All 15,174 Gets found |
| Latest D, small-DB regression | 100,000 | 8 | 32,000 | All 30,402 Gets found |
| Exponential C | 10,000 | 8 | 16,000 | All 16,000 Gets found |
| Short scan | 1 | 1 | 100 | 100 rows visited, 10,000 requested |
| Scan checksum error | 1 | 1 | Fails on first scan | Exit 1 with scan error |
| Timed Zipfian read/insert, huge reads sentinel | 100 | 4 | 388,998 in about 1 s | All 194,676 Gets found; range grew |

Common smoke configuration: 16-byte keys + 1008-byte values, no compression,
16 MiB block cache, 1 MiB write buffer, 2 background jobs, open-files limit 128,
statistics enabled at level 3, perf level 1, seed 87654321. Prefix cases use a
4-byte prefix and 10 keys per prefix. Timed growth uses equal read/insert weights
and `--reads=9223372036854775807`; its initial keyspace was 100, not a huge
forecast, and the reported worker's final exclusive end was 204800.

Environment: Linux 5.4.0-216-generic x86_64, G++ 11.4.0, 48 logical CPUs.
Raw validation directory on the original server:
`/tmp/vcomp-prof-ycsb-validation.jILTmW/`.
Smoke manifest:
`/tmp/vcomp-prof-ycsb-validation.jILTmW/ycsb-smoke-4rhuf9m2/summary.json`.
These local temporary paths are provenance only; rerunning creates new paths.

Tested Release `db_bench` SHA-256:
`20d67c38612cee9a34d9ef7114c81bc8366b2d4cf99c598b642e63f21ab74266`.
Tested production-source SHA-256:

- `tools/db_bench_tool.cc`: `622879d4fae9ecb76436f5286eaddc4cfa4dc72f5fddd0867056ff0ae2b7ab92`
- `tools/ycsb_generators.h`: `fff43418b71a9486df6d96686b4d7736fa9f8bfba84428b39334695999652935`

The large-N tests exercise generators at 10 billion records without creating a
large DB. Forecast saturation tests cover the forecast helper, not exhaustion of
the signed 64-bit insertion ID space. No 1 TB workload or throughput comparison
was run as part of this validation.
