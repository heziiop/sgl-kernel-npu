"""Manual single-operator acceptance tool. It never schedules jobs or reserves devices."""

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

from cases import digest, make, matrix, merge, positions, reference


def check(out, ref, stats, strict=True):
    assert isinstance(out, tuple) and len(out) == 3
    errors = []
    for i, (y, x) in enumerate(zip(out, ref)):
        assert y.dtype == (torch.float32 if i else torch.bfloat16)
        if i and not stats:
            assert y.numel() == 0
            continue
        assert y.shape == x.shape and torch.isfinite(y).all()
        torch.testing.assert_close(y.float(), x, atol=0.02, rtol=0.02 if i else 0.03)
        if strict:
            mask = ref[2][0] == 0
            blank = y[0][mask] if i else y[mask]
            assert blank.count_nonzero() == 0, "nonzero empty row"
        errors.append(float((y.float() - x).abs().max()))
    return errors


def timed(fn):
    trials = []
    for _ in range(3):
        for _ in range(20):
            fn()
        torch.npu.synchronize()
        ev = [
            (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
            for _ in range(100)
        ]
        for a, b in ev:
            a.record()
            fn()
            b.record()
        torch.npu.synchronize()
        trials.append([a.elapsed_time(b) * 1000 for a, b in ev])
    p = [statistics.median(t) for t in trials]
    assert all(math.isfinite(x) and x > 0 for t in trials for x in t)
    return {
        "us": trials,
        "p50": statistics.median(p),
        "p95": statistics.median(sorted(t)[94] for t in trials),
        "spread": (max(p) - min(p)) / statistics.median(p),
    }


def setup(args):
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not (visible.isdigit() and args.idle_checked == visible):
        raise SystemExit(
            "Check the card, set ASCEND_RT_VISIBLE_DEVICES to one ID and supply --idle-checked ID"
        )
    import torch_npu

    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected one visible device")
    try:
        import acl

        arch, rc = acl.rt.get_device_info(0, 601)
    except (ImportError, AttributeError):
        arch, rc = None, 1
    if rc and torch_npu._C._npu_get_soc_version() // 10 == 26:
        arch, rc = 3510, 0
    if rc or arch != 3510:
        raise RuntimeError(f"Expected arch35 (3510), got {arch=} {rc=}")
    env = {
        "device": torch.npu.get_device_name(0),
        "arch": arch,
        "torch": str(torch.__version__),
        "torch_npu": torch_npu.__version__,
        "python": sys.version,
        "visible": visible,
        "opp": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
        "started": time.time(),
    }
    if args.engine == "builtin":
        return torch_npu.npu_kv_quant_sparse_flash_attention, env
    import sgl_kernel_npu
    from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention

    env["package"] = str(Path(sgl_kernel_npu.__file__).resolve())
    assert args.package and Path(env["package"]).is_relative_to(
        args.package.resolve()
    ), env
    schema = torch.ops.npu.kv_quant_sparse_flash_attention.default._schema
    env["schema"] = str(schema)
    assert ("sparse_mode" in str(schema)) == (args.engine == "new"), schema
    if args.engine == "new":
        assert schema.arguments[-1].default_value == 0
        assert not hasattr(torch.ops.npu, "_sgl_causal_kv_quant_sparse_flash_attention")
    return kv_quant_sparse_flash_attention, env


def run(c, args, fn):
    parts = [make(c, i) for i in range(2 if c.kind == "merge" else 1)]
    rec = {
        "case": c.tag,
        "hashes": [digest(d) for d in parts],
        "expected_precompute": c.precompute,
        "observed_precompute": None,
        "errors": [],
    }
    outputs = []
    for rank, d in enumerate(parts):
        ref = reference([d], c.mode)
        if args.engine == "cpu":
            out = (ref[0].bfloat16(), ref[1], ref[2])
            if not c.stats:
                out = (out[0], torch.empty(0), torch.empty(0))
            rec["errors"].append(check(out, ref, c.stats))
            outputs.append(out)
            continue
        kw = {k: (v.npu() if torch.is_tensor(v) else v) for k, v in d.items()}
        if c.dtype == "fp8":
            raw = kw["packed_kv"]
            kw["packed_kv"] = raw.view(torch.float8_e4m3fn).view(torch.uint8)
            assert raw.data_ptr() == kw["packed_kv"].data_ptr()
        if args.engine == "old" and c.mode == 3:
            _, _, valid = positions(d, 3)
            kw["sparse_indices"] = (
                d["sparse_indices"].masked_fill(~valid[:, None], -1).npu()
            )
        if args.engine == "builtin":
            q = kw.pop("query")
            qr = kw.pop("query_rope")
            kv = kw.pop("packed_kv")
            if c.dtype == "fp8":
                kv = kv.view(torch.float8_e4m3fn)

            def op(q=q, qr=qr, kv=kv, kw=kw):
                return (
                    fn(
                        query=torch.cat((q, qr), -1),
                        key=kv,
                        value=kv,
                        key_quant_mode=2,
                        value_quant_mode=2,
                        layout_query="TND",
                        layout_kv="PA_BSND",
                        sparse_mode=c.mode,
                        attention_mode=2,
                        quant_scale_repo_mode=1,
                        tile_size=128,
                        rope_head_dim=c.rope,
                        **kw,
                    ),
                )
        else:
            opts = {"impl": "ascendc", "return_softmax_lse": c.stats}
            if args.engine == "new":
                opts["sparse_mode"] = c.mode

            def op(kw=kw, opts=opts):
                return fn(**kw, **opts)

        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()

        def cpu(z):
            assert all(x.device.type == "npu" for x in z)
            return tuple(x.cpu() for x in z) + (
                (torch.empty(0), torch.empty(0)) if args.engine == "builtin" else ()
            )

        out = cpu(op())
        rec["errors"].append(check(out, ref, c.stats, args.engine == "new"))
        outputs.append(out)
        rec["peak_allocated_bytes"] = int(torch.npu.max_memory_allocated())
        if args.engine == "new" and c.mode == 0 and rank == 0 and not c.perf:
            default = cpu(fn(**kw, return_softmax_lse=c.stats))
            for a, b in zip(default, out):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        if c.perf and args.time:
            rec["eager"] = timed(op)
        if args.graph:
            op()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = op()
            graph.replay()
            torch.npu.synchronize()
            for a, b in zip(cpu(captured), out):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            if c.perf and args.time:
                rec["graph"] = timed(graph.replay)
            # Change the actual indices at fixed addresses. Never mutate a saved CPU fixture.
            idx = kw["sparse_indices"]
            save = idx.clone()
            row = int((ref[2][0, :, 0] > 0).nonzero()[0, 0])
            idx[row].fill_(-1)
            graph.replay()
            torch.npu.synchronize()
            replay = cpu(captured)
            changed = cpu(op())
            for a, b in zip(replay, changed):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            if args.engine == "new":
                assert not replay[0][row].count_nonzero()
                if c.stats:
                    assert all(not x[0, row].count_nonzero() for x in replay[1:])
            idx.copy_(save)
            graph.replay()
            torch.npu.synchronize()
            for a, b in zip(cpu(captured), out):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            rec["replay"] = True
            del captured, graph
    if c.kind == "merge":
        got = merge(outputs)
        want = reference(parts, 0)[0]
        assert torch.isfinite(got).all() and not got[-1].count_nonzero()
        torch.testing.assert_close(got, want, rtol=0.03, atol=0.02)
        rec["merge_abs"] = float((got - want).abs().max())
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["list", "cpu", "old", "new", "builtin"])
    parser.add_argument(
        "--suite", choices=["smoke", "accuracy", "perf", "all"], default="smoke"
    )
    parser.add_argument("--case", help="one exact case tag, overrides suite")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--idle-checked")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("do not disable assertions")
    torch.set_num_threads(4)
    cases = [
        c
        for c in matrix()
        if (
            c.tag == args.case
            if args.case
            else (
                args.suite == "all"
                or (args.suite == "accuracy" and not c.perf)
                or (args.suite == "perf" and c.perf)
                or (
                    args.suite == "smoke"
                    and (
                        c.kind == "edge"
                        and c.name == "edge"
                        or c.kind == "merge"
                        and c.heads == 64
                    )
                )
            )
        )
    ]
    if not cases:
        parser.error("no matching case")
    if args.engine == "list":
        for c in cases:
            print(c.tag, "precompute", c.precompute, "old", c.old, "perf", c.perf)
        return
    if not args.out:
        parser.error("--out required")
    args.out.mkdir(parents=True, exist_ok=False)
    fn, env = (None, {}) if args.engine == "cpu" else setup(args)
    env.update(engine=args.engine, suite=args.suite, cases=[c.tag for c in cases])
    (args.out / "env.json").write_text(json.dumps(env, indent=2))
    for c in cases:
        target = args.out / (c.tag + ".json")
        print(c.tag, flush=True)
        if (args.engine == "old" and not c.old) or (
            args.engine == "builtin" and c.stats
        ):
            target.write_text(json.dumps({"case": c.tag, "status": "not-applicable"}))
            continue
        try:
            rec = run(c, args, fn)
            rec["status"] = "pass"
            if args.engine != "cpu":
                env["loaded"] = [
                    l.strip().split()[-1]
                    for l in Path("/proc/self/maps").read_text().splitlines()
                    if "sgl" in l and ".so" in l
                ]
                env["loaded"] = sorted(set(env["loaded"]))
                (args.out / "env.json").write_text(json.dumps(env, indent=2))
            target.write_text(json.dumps(rec, indent=2))
        except Exception:
            target.write_text(
                json.dumps(
                    {"case": c.tag, "status": "fail", "reason": traceback.format_exc()}
                )
            )
            raise
    print("Completed", len(cases), "entries including any explicitly inapplicable rows")


if __name__ == "__main__":
    main()
