"""Check both complete A5 result directories. A clean report still needs human path evidence."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from cases import matrix


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latency(rec, kind):
    samples = rec[kind]["us"]
    assert len(samples) == 3 and all(len(r) == 100 for r in samples)
    assert all(math.isfinite(x) and x > 0 for r in samples for x in r)
    p = [statistics.median(r) for r in samples]
    t = statistics.median(p)
    return t, statistics.median(sorted(r)[94] for r in samples), (max(p) - min(p)) / t


def valid(c, rec):
    assert rec["case"] == c.tag and rec["status"] == "pass" and rec["replay"] is True
    assert len(rec["hashes"]) == len(rec["errors"]) == (2 if c.kind == "merge" else 1)
    assert all(
        isinstance(v, str) and len(v) == 64 and len(bytes.fromhex(v)) == 32
        for v in rec["hashes"]
    ), "invalid input digest"
    assert all(
        len(x) == (3 if c.stats else 1) and all(math.isfinite(v) for v in x)
        for x in rec["errors"]
    )
    if c.kind == "merge":
        assert math.isfinite(rec["merge_abs"])
    assert rec["peak_allocated_bytes"] > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error("assertions required")
    e0, e1 = [read(p / "env.json") for p in (args.old, args.new)]
    assert (e0["engine"], e1["engine"]) == ("old", "new")
    assert e0["arch"] == e1["arch"] == 3510
    assert all(e0[k] == e1[k] for k in ("device", "torch", "torch_npu", "visible"))
    assert "sparse_mode" in e1["schema"] and "sparse_mode" not in e0["schema"]
    issues = []
    with args.output.open("x", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "expected_precompute",
                "observed_precompute",
                "evidence",
                "peak_bytes",
                "max_abs_out",
                "max_abs_max",
                "max_abs_sum",
                "merge_abs",
                "execution",
                "new_p50_us",
                "new_p95_us",
                "old_p50_us",
                "old_p95_us",
                "delta_p50_pct",
                "delta_p95_pct",
                "result",
            ]
        )
        for c in matrix():
            try:
                new = read(args.new / (c.tag + ".json"))
                valid(c, new)
                assert new["expected_precompute"] == c.precompute
                old = read(args.old / (c.tag + ".json"))
                if c.old:
                    valid(c, old)
                    assert new["hashes"] == old["hashes"], "input digest mismatch"
                else:
                    assert old["case"] == c.tag and old["status"] == "not-applicable"
                errors = [max(v) for v in zip(*new["errors"])]
                prefix = [
                    c.tag,
                    c.precompute,
                    "",
                    "",
                    new["peak_allocated_bytes"],
                    *errors,
                    *([""] * (3 - len(errors))),
                    new.get("merge_abs", ""),
                ]
                if not c.perf:
                    w.writerow(prefix + ["accuracy"] + [""] * 6 + ["OK"])
                else:
                    for kind in ("eager", "graph"):
                        t, p, j = latency(new, kind)
                        state = "REPEAT" if j > 0.05 else "OK"
                        previous = [""] * 4
                        if c.old:
                            a, b, s = latency(old, kind)
                            previous = [a, b, 100 * (t / a - 1), 100 * (p / b - 1)]
                            if s > 0.05:
                                state = "REPEAT"
                            elif state == "OK" and (t > a * 1.03 or p > b * 1.05):
                                state = "REGRESSION"
                        elif state == "OK":
                            state = "NO_BASELINE"
                        if state in ("REGRESSION", "REPEAT"):
                            issues.append((c.tag, kind, state))
                        w.writerow(prefix + [kind, t, p, *previous, state])
            except (OSError, KeyError, ValueError, AssertionError, TypeError) as exc:
                reason = str(exc) or "invalid result record"
                issues.append((c.tag, "INCOMPLETE", reason))
                w.writerow(
                    [c.tag, c.precompute, "", reason] + [""] * 12 + ["INCOMPLETE"]
                )
    for row in issues:
        print(*row)
    print(
        "Review device path evidence and all rows without an old baseline separately."
    )
    if issues:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
