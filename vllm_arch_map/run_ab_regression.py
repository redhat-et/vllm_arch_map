#!/usr/bin/env python3
"""A/B Regression Pipeline: nsys → classify → profile → enrich → NCU → report.

Steps:
  1. A/B benchmark metrics       (ab_bench.py → TTFT, TPOT, throughput)
  2. A/B nsys profiling          (ab_nsys.py)
  3. Classify regressions        (ab_regression.py)
  4. Profile B for dispatch      (profile_serve.py + profiler_to_diagram.py → model_execution.json)
  5. Enrich report               (match kernels, extract dispatch chains, propagate strides)
  6. NCU on regression kernels   (ncu_profile.py, requires sudo)

Usage:
  python run_ab_regression.py --config ab_config.json -o traces/ab/

  python run_ab_regression.py \
      --model nvidia/Qwen3-30B-A3B-NVFP4 \
      --config-a "cutlass: --linear-backend cutlass" \
      --config-b "b12x: --linear-backend flashinfer_b12x --moe-backend flashinfer_b12x --enforce-eager" \
      --common-flags "--trust-remote-code --gpu-memory-utilization 0.8" \
      --workload "prefill:1024,1,50" "decode:16,256,50" \
      --ncu \
      -o traces/ab/
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


NCU_METRICS = {
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "compute_throughput_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "memory_throughput_pct",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "memory_throughput_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occupancy_pct",
    "gpu__time_duration.sum": "duration_ns",
    "l1tex__throughput.avg.pct_of_peak_sustained_active": "l1_throughput_pct",
}

def ncu_rep_to_json(ncu_rep_path, output_path, ncu_bin="ncu",
                    device_name="NVIDIA L40", preset="full"):
    """Convert .ncu-rep to optimizer-compatible normalized-profile.json.

    Uses ``ncu --import --csv --page details`` which outputs friendly
    metric names (Metric Name, Metric Unit, Metric Value) directly.
    """
    import io as _io

    version_proc = subprocess.run(
        [ncu_bin, "--version"], capture_output=True, text=True, check=False)
    profiler_version = version_proc.stdout.strip() if version_proc.returncode == 0 else ""

    csv_proc = subprocess.run(
        [ncu_bin, "--import", ncu_rep_path, "--csv", "--page", "details"],
        capture_output=True, text=True, check=False)
    if csv_proc.returncode != 0:
        print(f"  WARNING: ncu --csv --page details failed: {csv_proc.stderr}")
        return 0

    lines = csv_proc.stdout.splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines)
         if '"Kernel Name"' in line or "Kernel Name," in line), None)
    if header_idx is None:
        print("  WARNING: could not find CSV header in ncu details output")
        return 0

    reader = csv.DictReader(_io.StringIO("\n".join(lines[header_idx:])))
    metrics = []
    kernel_names = set()
    for row in reader:
        raw_val = row.get("Metric Value", "").replace(",", "").strip()
        if not raw_val:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            val = raw_val
        kname = row.get("Kernel Name", "")
        kernel_names.add(kname)
        metrics.append({
            "name": row.get("Metric Name", ""),
            "value": val,
            "unit": row.get("Metric Unit", ""),
            "source": "ncu",
            "kernel": kname,
        })

    profile = {
        "vendor": "nvidia",
        "product": device_name,
        "profiler": "ncu",
        "profiler_version": profiler_version,
        "preset": preset,
        "metrics": metrics,
        "warnings": [],
    }
    with open(output_path, "w") as f:
        json.dump(profile, f, indent=2)
    return len(kernel_names)

VIEW_OPS = {"aten::transpose", "aten::t", "aten::permute", "aten::as_strided"}
COPY_OPS = {"aten::contiguous", "aten::copy_", "aten::clone"}
CAST_OPS = {"aten::to", "aten::_to_copy"}

ACTION_TARGET = {
    "optimize": "optimizer",
    "fuse": "kernel_gen",
    "change_signature": "kernel_gen",
    "fix_dispatch": "integration",
}


def parse_ncu_csv(csv_path):
    """Extract key metrics per kernel from NCU raw CSV (columnar format)."""
    kernels = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        col_map = {}
        for col in reader.fieldnames:
            for metric_key, metric_name in NCU_METRICS.items():
                if metric_key in col:
                    col_map[col] = metric_name
                    break
        for row in reader:
            kname = row.get("Kernel Name", "")
            if not kname:
                continue
            if kname not in kernels:
                kernels[kname] = {}
            for col, name in col_map.items():
                try:
                    kernels[kname][name] = round(float(row[col]), 2)
                except (ValueError, TypeError):
                    pass

    for metrics in kernels.values():
        compute = metrics.get("compute_throughput_pct", 0)
        memory = metrics.get("memory_throughput_pct", 0)
        if max(compute, memory) < 30:
            metrics["bottleneck"] = "latency"
        elif memory > compute:
            metrics["bottleneck"] = "memory"
        else:
            metrics["bottleneck"] = "compute"
    return kernels


def _ncu_base(name):
    """Strip void prefix, template args, and CuTe-DSL shape suffixes."""
    s = re.sub(r'^void\s+', '', name)
    idx = s.find('<')
    if idx > 0:
        s = s[:idx]
    idx = s.find('(')
    if idx > 0:
        s = s[:idx]
    idx = s.find('_object_at__')
    if idx > 0:
        s = s[:idx]
    return s.strip()


# ── Stride propagation ───────────────────────────────────────────

def _propagate_stride(shape, stride, op_name, op_dims=None):
    """Compute new (shape, stride) after a layout op.

    Returns (new_shape, new_stride) or None if op semantics unknown.
    """
    if op_name in ("aten::t",):
        if len(shape) == 2:
            return [shape[1], shape[0]], [stride[1], stride[0]]
    elif op_name in ("aten::transpose",):
        if op_dims and len(op_dims) >= 2 and len(shape) >= 2:
            d0, d1 = op_dims[0], op_dims[1]
            if isinstance(d0, list):
                d0 = d0[0] if d0 else 0
            if isinstance(d1, list):
                d1 = d1[0] if d1 else 1
            if isinstance(d0, int) and isinstance(d1, int):
                new_shape = list(shape)
                new_stride = list(stride)
                new_shape[d0], new_shape[d1] = new_shape[d1], new_shape[d0]
                new_stride[d0], new_stride[d1] = new_stride[d1], new_stride[d0]
                return new_shape, new_stride
        if len(shape) == 2:
            return [shape[1], shape[0]], [stride[1], stride[0]]
    elif op_name in ("aten::permute",):
        if op_dims and len(op_dims) >= 1:
            perm = op_dims[0] if isinstance(op_dims[0], list) else op_dims
            if isinstance(perm, list) and len(perm) == len(shape):
                new_shape = [shape[p] for p in perm]
                new_stride = [stride[p] for p in perm]
                return new_shape, new_stride
    elif op_name in ("aten::contiguous", "aten::clone"):
        s = 1
        new_stride = []
        for dim in reversed(shape):
            new_stride.insert(0, s)
            s *= dim
        return list(shape), new_stride
    elif op_name in ("aten::copy_",):
        return list(shape), list(stride)
    return None


def _is_contiguous(shape, stride):
    if not shape or not stride or len(shape) != len(stride):
        return True
    expected = []
    s = 1
    for dim in reversed(shape):
        expected.insert(0, s)
        s *= dim
    return stride == expected


def _extract_op_dims(op_entry):
    """Extract dimension arguments from an op's args/dims field."""
    args = op_entry.get("args", [])
    if isinstance(args, list):
        dims = []
        for a in args:
            if isinstance(a, dict) and "shape" in a:
                dims.append(a["shape"])
            elif isinstance(a, (int, float)):
                dims.append(a)
        return dims if dims else None
    return None


def build_signature_analysis(dispatch_chain, input_strides, input_shapes):
    """Analyze dispatch chain for layout ops and build stride flow.

    Returns (flow, eliminates, recommendation) or (None, None, None).
    """
    if not dispatch_chain or not input_strides or not input_shapes:
        return None, None, None

    shape = list(input_shapes[0]) if isinstance(input_shapes[0], list) else list(input_shapes)
    stride = list(input_strides[0]) if isinstance(input_strides[0], list) else list(input_strides)

    if not shape or not stride or len(shape) != len(stride):
        return None, None, None

    flow = [{"note": "input arrives", "shape": list(shape), "stride": list(stride)}]
    eliminates = []
    has_layout_ops = False

    for step in dispatch_chain:
        op = step.get("op", "")
        if op not in VIEW_OPS and op not in COPY_OPS:
            continue

        has_layout_ops = True
        op_dims = None
        step_args = step.get("args", step.get("shapes"))
        if isinstance(step_args, list) and len(step_args) >= 2:
            dims_candidates = [a for a in step_args if isinstance(a, (int, list))]
            if dims_candidates:
                op_dims = dims_candidates

        result = _propagate_stride(shape, stride, op, op_dims)
        if result:
            shape, stride = result

        entry = {"op": op, "shape": list(shape), "stride": list(stride), "dur_us": step.get("dur_us", 0)}
        if op in VIEW_OPS:
            entry["cut"] = True
            eliminates.append(op)
        elif op in COPY_OPS:
            entry["cut"] = "if_kernel_handles_non_contiguous"
            eliminates.append(op)
        flow.append(entry)

    if not has_layout_ops:
        return None, None, None

    flow.append({"note": "kernel gets", "shape": list(shape), "stride": list(stride)})

    input_shape = flow[0]["shape"]
    input_stride = flow[0]["stride"]
    recommendation = (
        f"Change kernel to accept shape {input_shape} stride {tuple(input_stride)}. "
        f"Eliminates {', '.join(eliminates)}."
    )

    return flow, eliminates, recommendation


# ── Model execution enrichment ───────────────────────────────────

def _walk_ops(node, path=""):
    """Walk module_tree and yield (module_path, op) for ops with GPU kernels."""
    cls = node.get("class", "")
    inst = node.get("instance", 0)
    if path:
        node_path = f"{path}.{cls}" if inst == 0 else f"{path}.{cls}_{inst}"
    else:
        node_path = cls

    for op in node.get("ops", []):
        if op.get("gpu") or op.get("gpu_full"):
            yield node_path, op
        for sub in op.get("sub_ops", []):
            if sub.get("gpu_display") or sub.get("gpu_full"):
                yield node_path, sub

    for child in node.get("children", []):
        if child.get("layers"):
            for layer in child["layers"]:
                yield from _walk_ops(layer, node_path)
        else:
            yield from _walk_ops(child, node_path)


def build_kernel_lookup(model_exec_path):
    """Build GPU kernel base name → {module, parent_op, dispatch_chain} from model_execution.json."""
    if not model_exec_path or not Path(model_exec_path).exists():
        return {}

    with open(model_exec_path) as f:
        data = json.load(f)

    tree = data.get("module_tree") or data.get("merged_tree")
    if not tree:
        return {}

    lookup = {}
    for mod_path, op in _walk_ops(tree):
        gpu_name = op.get("gpu_full", op.get("gpu", op.get("gpu_display", "")))
        if not gpu_name:
            continue
        base = _ncu_base(gpu_name)
        if base in lookup:
            continue

        entry = {
            "module": mod_path,
            "parent_op": op.get("op", ""),
            "gpu_kernel": gpu_name,
        }

        # Extract shapes from op args
        if op.get("args"):
            entry["shapes"] = [a.get("shape") for a in op["args"] if isinstance(a, dict) and "shape" in a]
            entry["dtypes"] = [a.get("dtype", "") for a in op["args"] if isinstance(a, dict)]

        # Build dispatch chain from sub_ops
        if op.get("sub_ops"):
            chain = []
            for sub in op["sub_ops"]:
                step = {"op": sub.get("op", ""), "dur_us": sub.get("dur_us", 0)}
                if sub.get("dims"):
                    step["dims"] = sub["dims"]
                chain.append(step)
            entry["dispatch_chain"] = chain

        lookup[base] = entry
    return lookup


def enrich_report(report, model_exec_path, recorder_path=None):
    """Enrich regression report with data from model_execution.json."""
    lookup = build_kernel_lookup(model_exec_path)
    if not lookup:
        return 0

    # Load recorder strides if available
    recorder_strides = {}
    if recorder_path and Path(recorder_path).exists():
        with open(recorder_path) as f:
            recorder = json.load(f)
        for inv in (recorder if isinstance(recorder, list) else recorder.get("events", recorder.get("invocations", []))):
            mod = inv.get("module", "")
            inputs = inv.get("inputs", [])
            if isinstance(inputs, dict):
                inputs = [inputs]
            strides = []
            shapes = []
            for inp in (inputs if isinstance(inputs, list) else []):
                if isinstance(inp, dict) and "stride" in inp:
                    strides.append(inp["stride"])
                    shapes.append(inp.get("shape", []))
                elif isinstance(inp, list):
                    for sub in inp:
                        if isinstance(sub, dict) and "stride" in sub:
                            strides.append(sub["stride"])
                            shapes.append(sub.get("shape", []))
            if strides:
                recorder_strides[mod] = {"strides": strides, "shapes": shapes}

    matched = 0
    for wdata in report.get("workloads", {}).values():
        for reg in wdata.get("regressions", []):
            kfull = reg.get("kernel_full", "")
            kbase = _ncu_base(kfull)

            # Find in lookup by exact match or prefix match
            info = lookup.get(kbase)
            if not info:
                for lbase, linfo in lookup.items():
                    if kbase.startswith(lbase) or lbase.startswith(kbase):
                        info = linfo
                        break
            if not info:
                continue

            matched += 1
            if info.get("parent_op"):
                reg["parent_op_b"] = info["parent_op"]
            if info.get("module"):
                reg["module"] = info["module"]
            if info.get("dispatch_chain"):
                reg["dispatch"] = info["dispatch_chain"]
            if info.get("shapes"):
                reg["shapes"] = info["shapes"]
            if info.get("dtypes"):
                reg["dtypes"] = info["dtypes"]

            # Detect layout ops in dispatch chain → change_signature
            if info.get("dispatch_chain"):
                layout_ops = [s["op"] for s in info["dispatch_chain"]
                              if s.get("op") in VIEW_OPS | COPY_OPS]
                if layout_ops:
                    reg["layout_ops"] = sorted(set(layout_ops))
                    reg["layout_cost_us"] = round(sum(
                        s.get("dur_us", 0) for s in info["dispatch_chain"]
                        if s.get("op") in VIEW_OPS | COPY_OPS
                    ), 1)
                    reg["action"] = "change_signature"

            # TODO: recorder.json has full stride/shape data for every module,
            # but uses PyTorch paths (model.layers.0.mlp) while model_execution.json
            # uses class paths (Qwen3MoeForCausalLM...MoERunner).
            # Just need a module name bridge to connect them → enables stride_flow.
            mod = info.get("module", "")
            rec = recorder_strides.get(mod)
            if rec and info.get("dispatch_chain"):
                reg["strides"] = rec["strides"]
                reg["contiguous"] = [_is_contiguous(s, st)
                                     for s, st in zip(rec["shapes"], rec["strides"])]

                flow, eliminates, recommendation = build_signature_analysis(
                    info["dispatch_chain"], rec["strides"], rec["shapes"])
                if flow:
                    reg["stride_flow"] = flow
                    reg["layout_ops_to_eliminate"] = eliminates
                    reg["recommendation"] = recommendation

    return matched


def _ncu_recommendation(metrics):
    """Generate specific optimization recommendation from NCU metrics."""
    bn = metrics.get("bottleneck", "")
    compute = metrics.get("compute_throughput_pct", 0)
    memory = metrics.get("memory_throughput_pct", 0)
    occupancy = metrics.get("achieved_occupancy_pct", 0)
    l1 = metrics.get("l1_throughput_pct", 0)
    dur_ns = metrics.get("duration_ns", 0)

    lines = []

    if bn == "latency":
        lines.append(f"Latency-bound: compute={compute}%, memory={memory}%, occupancy={occupancy}%.")
        if dur_ns < 10_000:
            lines.append("Tiny kernel — fuse with neighboring ops.")
        else:
            lines.append("Kernel not saturating GPU — batch more work or fuse.")

    elif bn == "memory":
        lines.append(f"Memory-bound at {memory}% DRAM throughput.")
        if memory > 70:
            lines.append("Near peak bandwidth — reduce memory traffic (algorithmic change).")
        elif memory < 30:
            lines.append("Low bandwidth utilization — check coalescing and alignment.")

        if l1 > 50:
            lines.append(f"L1 at {l1}% — data is L1-cached, optimize for cache reuse.")
        elif l1 < 10:
            lines.append(f"L1 at {l1}% — poor cache hit rate, improve spatial locality or use shared memory.")

        if occupancy < 25:
            lines.append(f"Occupancy {occupancy}% — register pressure or small block size limits memory latency hiding.")

    elif bn == "compute":
        lines.append(f"Compute-bound at {compute}% throughput.")
        if compute > 70:
            lines.append("Near peak compute — needs algorithmic change to reduce ops.")
        elif compute < 50:
            lines.append("Not fully utilizing compute — check warp divergence or instruction mix.")

        if occupancy < 25:
            lines.append(f"Occupancy {occupancy}% — reduce register usage or increase block size.")

    return " ".join(lines)


ACTION_SUGGESTION = {
    "optimize": "Optimize kernel using NCU roofline — see recommendation.",
    "fuse": "Fuse with neighboring ops to amortize launch overhead.",
    "change_signature": "Accept original input layout to eliminate dispatch ops.",
    "fix_dispatch": "Simplify dispatch chain — remove unnecessary copies/casts.",
    "pending": "Run NCU to determine bottleneck.",
    "skip_ncu": "Shared regression — not an NCU target.",
}


def assign_targets(report):
    """Add target agent and suggestion to each regression entry."""
    report["targets"] = {
        "optimizer": "Roofline analysis, memory/compute optimization, occupancy tuning.",
        "kernel_gen": "Generate optimized kernel: fused ops, changed signature, custom CUDA.",
        "integration": "Fix dispatch chain: routing, casting, unnecessary copies.",
    }
    for wdata in report.get("workloads", {}).values():
        for reg in wdata.get("regressions", []):
            action = reg.get("action", "")
            target = ACTION_TARGET.get(action)
            if target:
                reg["target"] = target
            suggestion = ACTION_SUGGESTION.get(action)
            if suggestion:
                reg["suggestion"] = suggestion


def _short(name, n=55):
    return name if len(name) <= n else name[:n - 3] + "..."


def _ms(v):
    if v is None or v == 0:
        return "—"
    if v >= 1000:
        return f"{v/1000:.2f}s"
    if v >= 1:
        return f"{v:.1f}ms"
    return f"{v*1000:.0f}µs"


def print_summary(report):
    label_a = report.get("label_a", "A")
    label_b = report.get("label_b", "B")
    hw = report.get("hardware", {})

    print(f"\n{'='*80}")
    print(f"  A/B Regression Summary")
    print(f"  {label_a} vs {label_b}")
    if hw:
        print(f"  {hw.get('gpu', '')}  SM {hw.get('compute_cap', '')}  {hw.get('sm_count', '')} SMs")
    print(f"{'='*80}")

    for wname, wdata in report.get("workloads", {}).items():
        total_a = wdata.get("total_ms_a", 0)
        total_b = wdata.get("total_ms_b", 0)
        delta = ((total_b - total_a) / total_a * 100) if total_a > 0 else 0
        regs = wdata.get("regressions", [])

        sign = "+" if delta >= 0 else ""
        print(f"\n  ── {wname} ──  {_ms(total_a)} ({label_a}) → {_ms(total_b)} ({label_b})  [{sign}{delta:.1f}%]")
        print(f"  {len(regs)} regressions\n")

        if not regs:
            continue

        # Table header
        la = label_a[:8]
        lb = label_b[:8]
        print(f"  {'Kernel':<50}  {la:>8}  {lb:>8}  {'Δ':>8}  {'Action':<18}  {'Bottleneck'}")
        print(f"  {'─'*50}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*18}  {'─'*20}")

        for r in regs:
            name = _short(r.get("kernel", ""), 50)
            ms_a = _ms(r.get("ms_a", 0))
            ms_b = _ms(r.get("ms_b", 0))
            d = f"+{_ms(r.get('delta_ms', 0))}"
            action = r.get("action", "")
            ncu = r.get("ncu", {})
            bn = ncu.get("bottleneck", "")
            if bn:
                comp = ncu.get("compute_throughput_pct", 0)
                mem = ncu.get("memory_throughput_pct", 0)
                occ = ncu.get("achieved_occupancy_pct", 0)
                bn_str = f"{bn} c={comp:.0f}% m={mem:.0f}% o={occ:.0f}%"
            else:
                bn_str = ""
            print(f"  {name:<50}  {ms_a:>8}  {ms_b:>8}  {d:>8}  {action:<18}  {bn_str}")

            # Show module + recommendation on next line if present
            module = r.get("module", "")
            rec = r.get("recommendation", "")
            if module:
                print(f"  {'':>50}  └ {module}")
            if rec:
                print(f"  {'':>50}    {rec[:90]}")

    # Action + target totals
    actions = {}
    targets = {}
    for wdata in report.get("workloads", {}).values():
        for r in wdata.get("regressions", []):
            a = r.get("action", "")
            t = r.get("target", "")
            if a:
                actions[a] = actions.get(a, 0) + 1
            if t:
                targets[t] = targets.get(t, 0) + 1

    if actions:
        print(f"\n  Actions:  {', '.join(f'{v} {k}' for k, v in sorted(actions.items(), key=lambda x: -x[1]))}")
    if targets:
        print(f"  Targets:  {', '.join(f'{v} {k}' for k, v in sorted(targets.items(), key=lambda x: -x[1]))}")
    print()
    print("  Bottleneck classification (threshold=30%):")
    print("    latency  — both compute and memory < 30%. Kernel too small, fuse with neighbors.")
    print("    memory   — memory ≥ 30% and memory > compute. Optimize coalescing, reduce traffic.")
    print("    compute  — compute ≥ 30% and compute ≥ memory. Reduce FLOPs, algorithmic changes.")


def run(cmd, desc):
    print(f"\n{'='*60}\n  {desc}\n{'='*60}")
    print(f"  $ {' '.join(cmd[:8])}{'...' if len(cmd) > 8 else ''}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"  FAILED (rc={result.returncode})")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--config-a", type=str, default=None)
    parser.add_argument("--config-b", type=str, default=None)
    parser.add_argument("--common-flags", type=str, default="")
    parser.add_argument("--workload", type=str, nargs="+", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--ncu", action="store_true", help="Run NCU on regression kernels")
    parser.add_argument("-o", "--output-dir", type=str, default="traces/ab")
    args = parser.parse_args()

    py = sys.executable
    script_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    user_tmp = Path.home() / "tmp"
    user_tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(user_tmp)

    # Build shared flags for ab_bench / ab_nsys (same args)
    shared_cmd = ["-o", str(output_dir), "--port", str(args.port)]
    if args.config:
        shared_cmd += ["--config", args.config]
    else:
        shared_cmd += ["--model", args.model, "--config-a", args.config_a,
                       "--config-b", args.config_b]
        if args.common_flags:
            shared_cmd += ["--common-flags", args.common_flags]
        if args.workload:
            shared_cmd += ["--workload"] + args.workload

    # Step 1: A/B benchmark (clean metrics, no profiling overhead)
    bench_cmd = [py, str(script_dir / "ab_bench.py")] + shared_cmd
    if not run(bench_cmd, "Step 1: A/B benchmark metrics (TTFT, TPOT, throughput)"):
        sys.exit(1)

    # Step 2: A/B nsys
    nsys_cmd = [py, str(script_dir / "ab_nsys.py")] + shared_cmd
    if not run(nsys_cmd, "Step 2: A/B nsys profiling"):
        sys.exit(1)

    # Read labels and config from ab_nsys output
    nsys_dir = output_dir / "nsys"
    ab_nsys_path = output_dir / "ab_nsys.json"
    if ab_nsys_path.exists():
        with open(ab_nsys_path) as f:
            ab_meta = json.load(f)
        label_a = ab_meta.get("label_a", "A")
        label_b = ab_meta.get("label_b", "B")
    else:
        ab_meta = {}
        label_a, label_b = "A", "B"

    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        model = cfg["model"]
        configs = cfg["configs"]
        config_b_name = list(configs.keys())[1]
        config_b_flags = configs[config_b_name]
        common_flags_dict = cfg.get("common_flags", {})
    else:
        model = args.model
        config_b_flags = {}
        common_flags_dict = {}

    # Build backend B flags (used by profile and NCU steps)
    b_flags = []
    if args.config:
        for k, v in {**common_flags_dict, **config_b_flags}.items():
            flag = f"--{k}" if not k.startswith("--") else k
            if isinstance(v, bool) and v:
                b_flags.append(flag)
            elif not isinstance(v, bool):
                b_flags.extend([flag, str(v)])
    elif args.config_b:
        import shlex
        parts = args.config_b.split(":", 1)
        if len(parts) == 2:
            b_flags = shlex.split(parts[1].strip())
        if args.common_flags:
            b_flags += shlex.split(args.common_flags)

    # Step 3: Classify regressions
    kdiff_path = nsys_dir / "kernel_diff_all.json"
    report_path = output_dir / "ab_regression_report.json"
    if kdiff_path.exists():
        classify_cmd = [py, str(script_dir / "ab_regression.py"),
             "--kernel-diff", str(kdiff_path),
             "--label-a", label_a, "--label-b", label_b,
             "--top", str(args.top),
             "-o", str(report_path)]
        run(classify_cmd, "Step 3: Classify regressions")

    # Step 4: Profile backend B → model_execution.json
    profile_b_dir = output_dir / "profile_b"
    model_exec_path = profile_b_dir / "model_execution.json"

    profile_cmd = [py, str(script_dir / "profile_serve.py"),
                   model, "--profile-dir", str(profile_b_dir),
                   "--num-prompts", "1",
                   "--input-len", "1024", "--output-len", "1"]
    if args.config:
        for k, v in {**common_flags_dict, **config_b_flags}.items():
            flag = f"--{k}" if not k.startswith("--") else k
            if isinstance(v, bool) and v:
                profile_cmd.append(flag)
            elif not isinstance(v, bool):
                profile_cmd.extend([flag, str(v)])
    elif args.config_b:
        import shlex
        parts = args.config_b.split(":", 1)
        if len(parts) == 2:
            profile_cmd += shlex.split(parts[1].strip())
        if args.common_flags:
            profile_cmd += shlex.split(args.common_flags)

    run(profile_cmd, "Step 4: Profile B (torch.profiler + walk_model)")

    if not model_exec_path.exists():
        req_traces = sorted(profile_b_dir.glob("request_[0-9]*.json"),
                            key=lambda p: p.stat().st_size, reverse=True)
        if not req_traces:
            req_traces = sorted(profile_b_dir.glob("request_[0-9]*.json.gz"),
                                key=lambda p: p.stat().st_size, reverse=True)
        if req_traces:
            run([py, str(script_dir / "profiler_to_diagram.py"),
                 "--trace-file", str(req_traces[0]),
                 "--out_dir", str(profile_b_dir)],
                "Step 4b: Build model_execution.json from trace")

    # Step 5: Enrich report with dispatch chains + stride analysis
    if report_path.exists() and model_exec_path.exists():
        with open(report_path) as f:
            report = json.load(f)

        # Look for recorder data (walk_model output)
        recorder_path = None
        for candidate in [
            profile_b_dir / "recorder.json",
            profile_b_dir / "walk_model.json",
            profile_b_dir / "invocations.json",
        ]:
            if candidate.exists():
                recorder_path = str(candidate)
                break

        matched = enrich_report(report, str(model_exec_path), recorder_path)
        report_path.write_text(json.dumps(report, indent=2))
        total_regressions = sum(len(w.get("regressions", [])) for w in report.get("workloads", {}).values())
        print(f"\n  Enriched {matched}/{total_regressions} regressions from model_execution.json")

        # Print enrichment summary
        for wdata in report.get("workloads", {}).values():
            for reg in wdata.get("regressions", []):
                if reg.get("stride_flow"):
                    kshort = reg.get("kernel", "")[:50]
                    elim = reg.get("layout_ops_to_eliminate", [])
                    print(f"    {kshort}")
                    print(f"      eliminates: {', '.join(elim)}")
                    flow = reg["stride_flow"]
                    if len(flow) >= 2:
                        print(f"      input:  shape={flow[0]['shape']} stride={flow[0]['stride']}")
                        print(f"      kernel: shape={flow[-1]['shape']} stride={flow[-1]['stride']}")

    # Step 6: NCU on regression kernels
    if args.ncu and report_path.exists():
        with open(report_path) as f:
            report = json.load(f)

        ncu_targets = report.get("ncu_kernels", [])
        if ncu_targets:
            # TODO: targeted regex doesn't match FlashInfer JIT kernels
            # in NCU (name mismatch). Using .* catches them but also profiles
            # ~16 setup kernels. Consider --launch-skip to skip setup, or
            # discover the NCU-side JIT name and add it to the regex.
            kernel_regex = ".*"

            model = ab_meta.get("model", args.model)

            if args.config:
                with open(args.config) as f:
                    cfg = json.load(f)
                workloads = cfg.get("workloads", {})
            elif args.workload:
                sys.path.insert(0, str(script_dir))
                from utils import parse_workload_arg
                workloads = {}
                for w in args.workload:
                    wname, wl = parse_workload_arg(w)
                    workloads[wname] = wl
            else:
                workloads = {"prefill": {"input-len": 1024, "output-len": 1}}

            import shutil
            ncu_path = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
            venv = os.environ.get("VIRTUAL_ENV", "")
            venv_python = f"{venv}/bin/python" if venv else py

            # Always use 'all' — vLLM V1 (v0.6+/v0.35+) runs GPU kernels
            # in a child process. Safe on single-process too.
            ncu_target_procs = "all"

            print(f"\n  NCU targets: {len(ncu_targets)} regression kernels")
            print(f"  Kernel regex: {kernel_regex}")
            print(f"  NCU --target-processes: {ncu_target_procs}")
            print(f"  VIRTUAL_ENV: {venv}")
            print(f"  Python: {venv_python}")

            ncu_profile_script = str(script_dir / "ncu_profile.py")

            ncu_t0 = time.time()
            for wname, wl in workloads.items():
                ncu_out = output_dir / f"ncu_{label_b}_{wname}"
                ncu_rep = Path(f"{ncu_out}.ncu-rep")
                if ncu_rep.exists():
                    print(f"\n  Skipping {wname} — {ncu_rep} already exists")
                    continue

                wl_t0 = time.time()
                input_len = wl.get("input-len", 1024)
                output_len = wl.get("output-len", 1)

                ncu_cmd = [
                    "env",
                    f"HOME={str(Path.home())}",
                    f"PATH={venv}/bin:{os.environ.get('PATH', '')}",
                    f"VIRTUAL_ENV={venv}",
                    f"HF_HOME={os.environ.get('HF_HOME', str(Path.home() / '.cache/huggingface'))}",
                    f"TMPDIR={os.environ.get('TMPDIR', '/tmp')}",
                    f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}",
                    ncu_path,
                    "--profile-from-start", "0",
                    "--target-processes", ncu_target_procs,
                    "--kernel-name", f"regex:{kernel_regex}",
                    "--launch-skip", "20",
                    "--launch-count", "40",
                    "--set", "full",
                    "-o", str(ncu_out),
                    venv_python, ncu_profile_script, model,
                    "--input-len", str(input_len),
                    "--output-len", str(output_len),
                ] + b_flags

                print(f"\n{'='*60}")
                print(f"  Step 6: NCU {label_b}/{wname} (input={input_len}, output={output_len})")
                print(f"{'='*60}")
                result = subprocess.run(ncu_cmd)
                if result.returncode != 0:
                    print(f"  WARNING: NCU {wname} failed (rc={result.returncode})")

                wl_elapsed = time.time() - wl_t0
                if ncu_rep.exists():
                    csv_path = output_dir / f"ncu_{label_b}_{wname}.csv"
                    subprocess.run([ncu_path, "--import", str(ncu_rep),
                                    "--csv", "--page", "raw"],
                                   stdout=open(csv_path, "w"))
                    print(f"  NCU CSV → {csv_path}")
                    json_path = output_dir / f"ncu_{label_b}_{wname}.json"
                    n_kernels = ncu_rep_to_json(str(ncu_rep), str(json_path), ncu_bin=ncu_path)
                    print(f"  NCU JSON → {json_path} ({n_kernels} kernels)")
                else:
                    print(f"  WARNING: {ncu_rep} not found")
                print(f"  NCU {wname} took {wl_elapsed/60:.1f} min")
            ncu_total = time.time() - ncu_t0
            print(f"\n  NCU total: {ncu_total/60:.1f} min")

            # Attach NCU metrics to report
            ncu_data = {}
            for wname in workloads:
                csv_path = output_dir / f"ncu_{label_b}_{wname}.csv"
                if csv_path.exists():
                    ncu_data[wname] = parse_ncu_csv(str(csv_path))
                    report.setdefault("ncu_csv", {})[wname] = str(csv_path)

            if ncu_data:
                ncu_summary = {}
                for wname, metrics_by_kernel in ncu_data.items():
                    for kname, metrics in metrics_by_kernel.items():
                        ncu_summary[f"{wname}/{kname[:80]}"] = metrics
                report["ncu_metrics"] = ncu_summary
                print(f"\n  NCU metrics added to report ({len(ncu_summary)} kernel profiles)")
                for key, m in ncu_summary.items():
                    comp = m.get("compute_throughput_pct", "?")
                    mem = m.get("memory_throughput_pct", "?")
                    occ = m.get("achieved_occupancy_pct", "?")
                    bn = m.get("bottleneck", "?")
                    short = key.split("/", 1)[-1][:50]
                    wl = key.split("/", 1)[0]
                    print(f"    {wl:>8}/{short:<50}  compute={comp}%  mem={mem}%  occ={occ}%  → {bn}")

                # Build full-name and base-name indexes for NCU matching
                ncu_by_full = {}
                ncu_by_base = {}
                for key, metrics in ncu_summary.items():
                    wl, kname = key.split("/", 1)
                    ncu_by_full.setdefault(wl, {})[kname] = metrics
                    base = _ncu_base(kname)
                    ncu_by_base.setdefault(wl, {}).setdefault(base, metrics)

                def _find_ncu(wname, kernel_full):
                    # Try full name substring match first
                    wl_full = ncu_by_full.get(wname, {})
                    for ncu_name, m in wl_full.items():
                        if kernel_full in ncu_name or ncu_name in kernel_full:
                            return m
                    # Fall back to exact base-name match only
                    kbase = _ncu_base(kernel_full)
                    wl_bases = ncu_by_base.get(wname, {})
                    if kbase in wl_bases:
                        return wl_bases[kbase]
                    return None

                # Add action recommendations based on NCU bottleneck
                for wname, wdata in report.get("workloads", {}).items():
                    for reg in wdata.get("regressions", []):
                        kfull = reg.get("kernel_full", "")
                        metrics = _find_ncu(wname, kfull)
                        if metrics:
                            reg["ncu"] = metrics
                            # Don't overwrite change_signature if stride analysis found it
                            if reg.get("action") == "change_signature":
                                continue
                            bn = metrics.get("bottleneck", "")
                            if bn == "latency":
                                reg["action"] = "fuse"
                            elif bn in ("memory", "compute"):
                                reg["action"] = "optimize"
                            reg["recommendation"] = _ncu_recommendation(metrics)
                        elif reg.get("action", "pending") == "pending":
                            reg["action"] = "pending"

                report_path.write_text(json.dumps(report, indent=2))

                # Print action summary
                actions = {}
                for wdata in report.get("workloads", {}).values():
                    for reg in wdata.get("regressions", []):
                        a = reg.get("action", "unknown")
                        actions[a] = actions.get(a, 0) + 1
                print(f"\n  Actions: {', '.join(f'{v} {k}' for k, v in sorted(actions.items()))}")
        else:
            print("\n  No regression kernels found — skipping NCU")

    # Assign target agents based on final actions
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        assign_targets(report)
        report_path.write_text(json.dumps(report, indent=2))
        targets = {}
        for wdata in report.get("workloads", {}).values():
            for reg in wdata.get("regressions", []):
                t = reg.get("target", "")
                if t:
                    targets[t] = targets.get(t, 0) + 1
        if targets:
            print(f"\n  Targets: {', '.join(f'{v} {k}' for k, v in sorted(targets.items()))}")

    # Print readable summary
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        print_summary(report)

    print(f"\n  Report → {report_path}")


if __name__ == "__main__":
    main()
