#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Licensed under the GPLv2 and Apache 2.0 licenses in the repository root.
"""Small, sequential regression runs for the db_bench YCSB KV adapter.

Only newly created databases below a unique temporary directory are modified.
The scan-error case deliberately corrupts one of those disposable SSTs.
Artifacts are retained; this is a correctness check, not a throughput study.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def ticker(output, name):
    match = re.search(r"^" + re.escape(name) + r" COUNT : (\d+)$", output, re.M)
    require(match is not None, f"Missing ticker {name}")
    return int(match.group(1))


def check_all_gets_found(output):
    # Stats::Merge retains only one worker's text message. Check global engine
    # counters instead, so failed Gets in any worker cannot be hidden.
    attempts = ticker(output, "rocksdb.number.keys.read")
    found = sum(ticker(output, name) for name in (
        "rocksdb.memtable.hit", "rocksdb.l0.hit", "rocksdb.l1.hit",
        "rocksdb.l2andup.hit"))
    require(attempts > 0, "The case did not execute any Gets")
    require(attempts == found, f"Some Gets missed: {found}/{attempts}")
    return attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-bench", type=Path, default=Path("./db_bench"))
    parser.add_argument("--artifact-parent", type=Path)
    args = parser.parse_args()
    binary = args.db_bench.resolve(strict=True)
    root = Path(tempfile.mkdtemp(prefix="ycsb-smoke-", dir=args.artifact_parent))
    report = {"binary": str(binary), "artifact_root": str(root), "cases": []}
    with binary.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    report["binary_sha256"] = digest.hexdigest()
    print(f"Artifacts: {root}", flush=True)

    def save_report():
        (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    def execute(name, command, expected_error=None):
        started = time.monotonic()
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        (root / f"{name}.stdout.txt").write_text(result.stdout)
        (root / f"{name}.stderr.txt").write_text(result.stderr)
        row = {"name": name, "command": command, "returncode": result.returncode,
               "wall_seconds": time.monotonic() - started}
        report["cases"].append(row)
        save_report()
        if expected_error:
            require(result.returncode != 0, f"{name}: expected failure")
            require(expected_error in result.stderr,
                    f"{name}: unexpected failure: {result.stderr[-1000:]}")
        else:
            require(result.returncode == 0,
                    f"{name}: exit {result.returncode}: {result.stderr[-1000:]}")
            require("Get error:" not in result.stderr, f"{name}: Get error")
            require("Optimization is disabled" not in result.stdout,
                    "Use an optimized release db_bench")
            require("Assertions are enabled" not in result.stdout,
                    "Use a release db_bench built with make.sh")
        return result.stdout, row

    def base_options(db, records, prefix=False):
        return [str(binary), f"--db={db}", f"--num={records}", "--key_size=16",
                "--value_size=1008", "--compression_type=none",
                "--cache_size=16777216", "--write_buffer_size=1048576",
                "--max_background_jobs=2", "--open_files=128",
                "--statistics=1", "--stats_level=3", "--perf_level=1",
                "--progress_reports=0", "--seed=87654321",
                f"--prefix_size={4 if prefix else 0}",
                f"--keys_per_prefix={10 if prefix else 0}"]

    def run_case(name, workload, records=10000, reads=2000, threads=4,
                 extra=(), prefix=False, duration=0, corrupt=False):
        db = root / name / "db"
        db.parent.mkdir()
        options = base_options(db, records, prefix)
        execute(name + "_load", options + ["--benchmarks=fillseq,flush",
                "--threads=1", "--use_existing_db=0"])
        if corrupt:
            ssts = sorted(db.glob("*.sst"))
            require(len(ssts) == 1, "Expected a single disposable SST")
            # Alter only a data-block byte; the footer remains valid so Open
            # succeeds and the iterator itself must report checksum failure.
            with ssts[0].open("r+b") as stream:
                first = stream.read(1)
                require(bool(first), "Empty SST")
                stream.seek(0)
                stream.write(bytes([first[0] ^ 0xFF]))
        output, row = execute(name, options + [f"--benchmarks={workload}",
                "--use_existing_db=1", f"--reads={reads}",
                f"--threads={threads}", f"--duration={duration}",
                "--ops_between_duration_checks=1"] + list(extra),
                expected_error="YCSB scan error:" if corrupt else None)
        if not corrupt:
            match = re.search(r"^" + workload + r"\s*:.*? (\d+) operations;",
                              output, re.M)
            require(match is not None, f"{name}: no benchmark summary")
            row["operations"] = int(match.group(1))
            if not duration:
                require(row["operations"] == threads * reads,
                        f"{name}: incorrect per-worker operation count")
        return output, row

    try:
        for letter in "abcdef":
            name = f"workload{letter}_4threads"
            output, row = run_case(name, f"workload{letter}")
            if letter != "e":
                row["successful_gets"] = check_all_gets_found(output)
            row["passed"] = True
            print(f"PASS {name}", flush=True)

        for workload in ("workloadc", "workloadd"):
            name = workload + "_prefix_8threads"
            extra = ("--ycsb_requestdistribution=uniform",) if workload == "workloadc" else ()
            output, row = run_case(name, workload, threads=8, prefix=True, extra=extra)
            row["successful_gets"] = check_all_gets_found(output)
            row["passed"] = True
            print(f"PASS {name}", flush=True)

        output, row = run_case("latest_100k_8threads", "workloadd",
                               records=100000, threads=8, reads=4000)
        row["successful_gets"] = check_all_gets_found(output)
        row["passed"] = True
        print("PASS latest_100k_8threads", flush=True)

        output, row = run_case("exponential_8threads", "workloadc", threads=8,
                               extra=("--ycsb_requestdistribution=exponential",))
        row["successful_gets"] = check_all_gets_found(output)
        row["passed"] = True
        print("PASS exponential_8threads", flush=True)

        scans = ("--ycsb_insertproportion=0", "--ycsb_requestdistribution=uniform",
                 "--ycsb_minscanlength=100", "--ycsb_maxscanlength=100")
        output, row = run_case("short_scan", "workloade", records=1,
                               reads=100, threads=1, extra=scans)
        require("1.0 scan, 100.0 requested scan; scanned:100 " in output,
                "Scan count must reflect 100 actual rows, not 10000 requested")
        row["passed"] = True
        print("PASS short_scan", flush=True)

        _, row = run_case("scan_checksum_error", "workloade", records=1,
                           reads=1, threads=1, extra=scans, corrupt=True)
        row["passed"] = True
        print("PASS scan_checksum_error (expected failure detected)", flush=True)

        # A huge --reads sentinel is irrelevant in duration mode. It must not
        # produce a huge rejection-sampling range; committed inserts grow it.
        output, row = run_case("duration_keyspace_growth", "workloadd",
                               records=100, reads=9223372036854775807,
                               threads=4, duration=1,
                               extra=("--ycsb_requestdistribution=zipfian",
                                      "--ycsb_readproportion=0.5",
                                      "--ycsb_insertproportion=0.5"))
        row["successful_gets"] = check_all_gets_found(output)
        require("keyspace_end=100 distribution=zipfian" in output,
                "Duration must ignore the operation-count forecast")
        end = re.search(r"keyspace_end:(\d+)", output)
        require(end is not None and int(end.group(1)) > 100,
                "Duration run did not expand the initial Zipfian keyspace")
        row["final_worker_keyspace_end"] = int(end.group(1))
        row["passed"] = True
        print("PASS duration_keyspace_growth", flush=True)
        report["passed"] = True
    finally:
        save_report()
    print("All 13 smoke cases passed. No pre-existing databases were used.", flush=True)


if __name__ == "__main__":
    main()
