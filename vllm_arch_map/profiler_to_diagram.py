#!/usr/bin/env python3
"""Build model_execution.json from raw Chrome trace via DFS.

Replaces capture.py + build_graph.py with one simple script.
Reads: profiles/*.json + model_tree.json
Writes: model_execution.json (same format model_viz.html expects)

Per-request mode (--per-request-dir):
  Reads: request_001_*.json, request_002_*.json, ...
  Writes: per_request_profiles.json (array of per-request module trees)
"""
import copy
import json
import gzip
import statistics
import subprocess
import argparse
from pathlib import Path


def _demangle(name):
    """Demangle C++ kernel names (e.g. _ZN7cutlass... → void cutlass::...)."""
    if not name.startswith('_Z'):
        return name
    try:
        r = subprocess.run(['c++filt', name], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return name


GPU_DTYPES = {"c10::BFloat16", "c10::Half", "c10::Float", "c10::Double",
              "c10::Float8_e4m3fn", "c10::Float8_e5m2"}


def find_trace(traces_dir):
    profiles_dir = Path(traces_dir) / "profiles"
    for f in sorted(profiles_dir.glob("rank0*.json"), key=lambda p: p.stat().st_size, reverse=True):
        if f.stat().st_size > 500_000:
            return f
    for f in sorted(profiles_dir.glob("rank0*.json.gz"), key=lambda p: p.stat().st_size, reverse=True):
        if f.stat().st_size > 500_000:
            decompressed_path = f.with_suffix("")  # Removes the '.gz' extension
            if not decompressed_path.exists():
                print(f"Extracting {f.name} -> {decompressed_path.name}...")
                with gzip.open(f, "rb") as f_in:
                    with open(decompressed_path, "wb") as f_out:
                        f_out.write(f_in.read())
            return decompressed_path


def load_events(path):
    print(f"Loading {path} ({path.stat().st_size / 1e6:.1f} MB)...")
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt") as f:
        raw = json.load(f)
    return raw.get("traceEvents", raw)


def categorize(events):
    cats = {}
    for e in events:
        cats.setdefault(e.get("cat", ""), []).append(e)
    return cats


def find_main_thread(cpu_ops):
    counts = {}
    for e in cpu_ops:
        k = (e["pid"], e["tid"])
        counts[k] = counts.get(k, 0) + 1
    return max(counts, key=counts.get)


def build_correlation_map(cats):
    """External id → kernel via cuda_runtime correlation, with timestamp fallback."""
    corr_to_gpu = {}
    for e in cats.get("kernel", []) + cats.get("gpu_memcpy", []):
        c = (e.get("args") or {}).get("correlation")
        if c is not None:
            corr_to_gpu[c] = e
    ext_to_corrs = {}
    for e in cats.get("cuda_runtime", []):
        a = e.get("args") or {}
        ext, corr = a.get("External id"), a.get("correlation")
        if ext is not None and corr is not None:
            ext_to_corrs.setdefault(ext, []).append(corr)

    # Build sorted kernel list for timestamp fallback
    all_kernels = sorted(
        [e for e in cats.get("kernel", []) if e.get("dur", 0) > 0],
        key=lambda e: e["ts"]
    )
    # Build sorted cuda_runtime list for multi-kernel discovery.
    # cuda_runtime events (cudaLaunchKernel etc.) have CPU timestamps,
    # so they fall within the CPU op's time window even though the GPU
    # kernels they launch execute asynchronously later.
    all_runtime = sorted(
        [e for e in cats.get("cuda_runtime", [])
         if (e.get("args") or {}).get("correlation") is not None],
        key=lambda e: e["ts"]
    )
    _used_kernels = set()

    def find_kernel(ext_id, cpu_ts=None, cpu_dur=None):
        # Primary: correlation-based
        for c in ext_to_corrs.get(ext_id, []):
            if c in corr_to_gpu:
                return corr_to_gpu[c]
        # Fallback: find longest kernel launched during this CPU op's window
        if cpu_ts is not None and cpu_dur is not None and cpu_dur > 1:
            cpu_end = cpu_ts + cpu_dur
            best = None
            for k in all_kernels:
                if k["ts"] > cpu_end:
                    break
                if k["ts"] >= cpu_ts and id(k) not in _used_kernels:
                    if best is None or k.get("dur", 0) > best.get("dur", 0):
                        best = k
            if best:
                _used_kernels.add(id(best))
                return best
        return None

    def find_all_kernels(ext_id, cpu_ts=None, cpu_dur=None):
        """Return ALL GPU kernels for a CPU op via cuda_runtime correlation.
        Scans cuda_runtime events (CPU timestamps) within the CPU op's window
        and follows their correlations to GPU kernels. This captures kernels
        from nested C++ dispatch that have different External IDs."""
        results = []
        seen_corr = set()
        # 1. Direct correlation matches for this ext_id
        for c in ext_to_corrs.get(ext_id, []):
            if c in corr_to_gpu:
                results.append(corr_to_gpu[c])
                seen_corr.add(c)
        # 2. Scan cuda_runtime events in the CPU time window
        if cpu_ts is not None and cpu_dur is not None and cpu_dur > 1:
            cpu_end = cpu_ts + cpu_dur
            for rt in all_runtime:
                if rt["ts"] > cpu_end:
                    break
                if rt["ts"] >= cpu_ts:
                    corr = (rt.get("args") or {}).get("correlation")
                    if corr and corr not in seen_corr and corr in corr_to_gpu:
                        results.append(corr_to_gpu[corr])
                        seen_corr.add(corr)
        return results

    return find_kernel, find_all_kernels


def has_gpu_input(args):
    for t in (args.get("Input type") or []):
        if t in GPU_DTYPES:
            return True
    return False


def gpu_label(op_name, args, kernel):
    if kernel:
        name = kernel["name"]
        dur = round(kernel.get("dur", 0), 1)
        short = name[:80] + "..." if len(name) > 80 else name
        return short, dur
    if has_gpu_input(args):
        return None, None  # GPU tensor metadata, no kernel
    return None, None


def build_dfs_tree(modules, cpu_ops, find_kernel, main_pid, main_tid):
    """DFS: sort by (ts, -dur), nest by time containment."""
    on_main = lambda e: e["pid"] == main_pid and e["tid"] == main_tid
    tree_input = sorted(
        [e for e in modules + cpu_ops
         if e.get("ph") == "X" and e.get("dur", 0) > 0 and on_main(e)],
        key=lambda e: (e["ts"], -e["dur"]),
    )

    roots = []
    stack = []
    for e in tree_input:
        end = e["ts"] + e["dur"]
        while stack and e["ts"] >= stack[-1]["_end"]:
            stack.pop()

        node = {"_e": e, "_end": end, "_children": []}
        if stack:
            stack[-1]["_children"].append(node)
        else:
            roots.append(node)
        stack.append(node)
    return roots


def raw_to_module_tree(raw_nodes, find_kernel, seq_start=0, find_all_kernels=None):
    """Convert DFS raw nodes → module_tree format for model_viz.html."""
    children = []
    ops = []
    seq = seq_start

    for rn in raw_nodes:
        e = rn["_e"]
        is_mod = (e["cat"] == "python_function" and e["name"].startswith("nn.Module:")) or \
                 (e["cat"] in ("user_annotation", "cuda_annotation") and e["name"].startswith("Module:"))
        if is_mod:
            if e["name"].startswith("nn.Module:"):
                cls_inst = e["name"][11:].strip()
            else:
                rest = e["name"][7:].strip()
                # "ClassName:path" or legacy "path"
                colon = rest.find(":")
                if colon > 0 and "." not in rest[:colon]:
                    cls_inst = rest[:colon]
                else:
                    cls_inst = rest.rsplit(".", 1)[-1]
            parts = cls_inst.rsplit("_", 1)
            cls = parts[0] if len(parts) == 2 and parts[1].isdigit() else cls_inst
            inst = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0

            sub = raw_to_module_tree(rn["_children"], find_kernel,
                                     find_all_kernels=find_all_kernels)
            mod = {
                "class": cls,
                "instance": inst,
                "dur_us": round(e["dur"], 1),
                "children": sub["children"],
                "ops": sub["ops"],
                "seq": seq,
            }
            children.append(mod)
        elif e["cat"] == "cpu_op":
            args = e.get("args") or {}
            ext = args.get("External id")

            all_kerns = []
            if ext is not None and find_all_kernels:
                all_kerns = find_all_kernels(ext, e.get("ts"), e.get("dur"))
            elif ext is not None:
                k = find_kernel(ext, e.get("ts"), e.get("dur"))
                if k:
                    all_kerns = [k]
            kernel = max(all_kerns, key=lambda k: k.get("dur", 0)) if all_kerns else None
            if e.get("dur", 0) > 500 and len(rn["_children"]) > 3:
                print(f"    {e['name']}: dur={e['dur']:.0f}us, find_all={len(all_kerns)}, sub_children={len(rn['_children'])}")

            op = {
                "op": e["name"],
                "dur_us": round(e["dur"], 1),
                "seq": seq,
            }
            # Dims
            dims = args.get("Input Dims")
            if dims:
                op["dims"] = " → ".join(f"[{','.join(str(x) for x in d)}]" for d in dims)
                op["args"] = [
                    {"name": f"in{i}", "shape": d, "dtype": ((args.get("Input type") or [None]*99)[i] or "").replace("c10::", "")}
                    for i, d in enumerate(dims)
                ]
            # GPU
            if kernel:
                kname = _demangle(kernel["name"])
                short = kname[:80] + "..." if len(kname) > 80 else kname
                op["gpu"] = short
                op["gpu_full"] = kname
                op["gpu_dur_us"] = round(kernel.get("dur", 0), 1)
                ka = kernel.get("args") or {}
                op["gpu_role"] = _guess_role(e["name"], kname)
                if len(all_kerns) > 1:
                    op["gpu_full_list"] = [_demangle(k["name"]) for k in all_kerns]
            elif has_gpu_input(args):
                op["gpu_note"] = "GPU tensor metadata (no kernel)"
            else:
                op["gpu_note"] = "CPU-only"

            # Sub-ops from children
            sub_ops, sub_kernels = _build_sub_ops(rn["_children"], find_kernel)
            if sub_ops:
                op["sub_ops"] = sub_ops
            # Merge sub_op kernels into gpu_full_list
            if sub_kernels:
                seen_names = {k["name"] for k in all_kerns}
                for sk in sub_kernels:
                    if sk["name"] not in seen_names:
                        all_kerns.append(sk)
                        seen_names.add(sk["name"])
                if len(all_kerns) > 1 and "gpu_full_list" not in op:
                    if not kernel:
                        kernel = max(all_kerns, key=lambda k: k.get("dur", 0))
                        kname = _demangle(kernel["name"])
                        short = kname[:80] + "..." if len(kname) > 80 else kname
                        op["gpu"] = short
                        op["gpu_full"] = kname
                        op["gpu_dur_us"] = round(kernel.get("dur", 0), 1)
                        op["gpu_role"] = _guess_role(e["name"], kname)
                    op["gpu_full_list"] = [_demangle(k["name"]) for k in all_kerns]

            ops.append(op)
        seq += 1

    return {"children": children, "ops": ops}


def _build_sub_ops(raw_children, find_kernel):
    result = []
    kernels_found = []
    for rn in raw_children:
        e = rn["_e"]
        if e["cat"] != "cpu_op":
            continue
        args = e.get("args") or {}
        ext = args.get("External id")
        kernel = find_kernel(ext, e.get("ts"), e.get("dur")) if ext is not None else None
        sub = {"op": e["name"], "dur_us": round(e["dur"], 1)}
        dims = args.get("Input Dims")
        if dims:
            sub["dims"] = " → ".join(f"[{','.join(str(x) for x in d)}]" for d in dims)
        if kernel:
            kname = kernel["name"]
            sub["gpu_display"] = kname[:80] + ("..." if len(kname) > 80 else "")
            sub["gpu_dur_us"] = round(kernel.get("dur", 0), 1)
            kernels_found.append(kernel)
        elif has_gpu_input(args):
            sub["gpu_note"] = "GPU tensor metadata (no kernel)"
        else:
            sub["gpu_note"] = "CPU-only"
        child_subs, child_kernels = _build_sub_ops(rn["_children"], find_kernel)
        if child_subs:
            sub["sub_ops"] = child_subs
        kernels_found.extend(child_kernels)
        result.append(sub)
    return result, kernels_found


def _guess_role(cpu_name, kernel_name):
    kl = kernel_name.lower()
    if "reshape_and_cache" in kl:
        return "kv_cache"
    if "flash" in kl or "fmha" in kl or ("attention" in kl and "index" not in kl):
        return "flash_attention"
    if "gemm" in kl or "gemv" in kl or "mma" in kl or "splitkreduce" in kl:
        return "gemm"
    if "rms_norm" in kl or "layer_norm" in kl:
        return "rms_norm"
    if "silu" in kl or "gelu" in kl or "act_and_mul" in kl:
        return "silu_and_mul"
    if "rotary" in kl or "rope" in kl:
        return "rotary_embedding"
    if "cache" in kl:
        return "kv_cache"
    if "elementwise" in kl or "vectorized" in kl:
        return "elementwise"
    if "embedding" in kl:
        return "embedding"
    if "topk" in kl or "sample" in kl or "softmax" in kl:
        return "sampling"
    return "other"


def collapse_layers(module):
    """Detect consecutive children with same class → collapse to template ×N."""
    children = module.get("children", [])
    if len(children) < 2:
        return

    # Recursively collapse children first
    for ch in children:
        collapse_layers(ch)

    # Find runs of same class
    groups = []
    i = 0
    while i < len(children):
        cls = children[i]["class"]
        run = [children[i]]
        j = i + 1
        while j < len(children) and children[j]["class"] == cls:
            run.append(children[j])
            j += 1
        groups.append(run)
        i = j

    new_children = []
    for run in groups:
        if len(run) < 3:
            new_children.extend(run)
            continue
        # Collapse: deep-copy all layers before modifying template (avoids circular ref)
        all_layers_copy = copy.deepcopy(run)
        template = run[0]
        template["repeat"] = len(run)
        durs = [r["dur_us"] for r in run]
        template["per_layer_dur"] = [round(d, 1) for d in durs]
        template["dur_us"] = round(sum(durs), 1)
        template["avg_dur_us"] = round(statistics.mean(durs), 1)
        template["min_dur_us"] = round(min(durs), 1)
        template["max_dur_us"] = round(max(durs), 1)
        template["all_layer_durs"] = template["per_layer_dur"]
        # Keep all individual layers for drill-down (from copy, no circular ref)
        template["layers"] = all_layers_copy
        # Per-op and per-child stats across layers
        _add_cross_layer_stats(template, run)
        new_children.append(template)

    module["children"] = new_children


def _add_cross_layer_stats(template, all_layers):
    """Add avg/min/max across layers for ops and children."""
    # Ops stats
    for oi, op in enumerate(template.get("ops", [])):
        durs = []
        for layer in all_layers:
            layer_ops = layer.get("ops", [])
            if oi < len(layer_ops):
                durs.append(layer_ops[oi]["dur_us"])
        if len(durs) > 1:
            op["dur_us"] = round(sum(durs), 1)
            op["avg_us"] = round(statistics.mean(durs), 1)
            op["min_us"] = round(min(durs), 1)
            op["max_us"] = round(max(durs), 1)
            op["all_layer_durs"] = [round(d, 1) for d in durs]

    # Children stats
    for ci, ch in enumerate(template.get("children", [])):
        durs = []
        for layer in all_layers:
            layer_ch = layer.get("children", [])
            if ci < len(layer_ch):
                durs.append(layer_ch[ci]["dur_us"])
        if len(durs) > 1:
            ch["dur_us"] = round(sum(durs), 1)
            ch["avg_dur_us"] = round(statistics.mean(durs), 1)
            ch["min_dur_us"] = round(min(durs), 1)
            ch["max_dur_us"] = round(max(durs), 1)
            ch["all_layer_durs"] = [round(d, 1) for d in durs]
            # Recurse: stats for grandchildren ops
            _add_cross_layer_stats(ch, [
                layer.get("children", [])[ci]
                for layer in all_layers
                if ci < len(layer.get("children", []))
            ])


def build_kernel_summary(cats):
    summary = {}
    for e in cats.get("kernel", []):
        name = e["name"]
        dur = e.get("dur", 0)
        if name not in summary:
            summary[name] = {"count": 0, "total_dur_us": 0, "role": _guess_role("", name)}
        summary[name]["count"] += 1
        summary[name]["total_dur_us"] = round(summary[name]["total_dur_us"] + dur, 1)
    return dict(sorted(summary.items(), key=lambda x: -x[1]["total_dur_us"])[:30])


def _cudagraph_kernel_role(name):
    nl = name.lower()
    if "embedding" in nl:
        return "embedding"
    if ("rotary" in nl or "rope" in nl) and "norm" in nl:
        return "norm_rope"
    if "rotary" in nl or "rope" in nl:
        return "rope"
    if "rms_norm" in nl or "layer_norm" in nl or "layernorm" in nl:
        return "norm"
    if "flash" in nl or "fmha" in nl:
        return "attention"
    if "reshape_and_cache" in nl:
        return "kv_cache"
    if "silu" in nl or "gelu" in nl:
        return "activation"
    if "splitk" in nl:
        return "gemm_reduce"
    if "gemm" in nl or "gemv" in nl or "mma" in nl or "cutlass" in nl:
        return "gemm"
    if "memcpy" in nl or "memset" in nl:
        return "memcpy"
    return "other"


def _find_layer_period(kernels):
    """Detect repeating kernel period in a CUDA graph trace.

    Returns (offset, period, count) or None.
    """
    roles = [_cudagraph_kernel_role(k["name"]) for k in kernels]
    n = len(roles)
    best = None
    for period in range(8, 30):
        for offset in range(min(period + 25, n - period * 3)):
            template = roles[offset:offset + period]
            count = 0
            pos = offset
            while pos + period <= n:
                if roles[pos:pos + period] == template:
                    count += 1
                    pos += period
                else:
                    break
            if count >= 3 and (best is None or count > best[2] or
                               (count == best[2] and period < best[1])):
                best = (offset, period, count)
    return best


def _kernel_to_op(k):
    kname = _demangle(k["name"])
    short = kname[:80] + "..." if len(kname) > 80 else kname
    return {
        "op": short,
        "dur_us": round(k.get("dur", 0), 1),
        "gpu": short,
        "gpu_full": kname,
        "gpu_dur_us": round(k.get("dur", 0), 1),
        "gpu_role": _guess_role("", kname),
        "seq": 0,
    }


def _assign_layer_kernels(layer_kernels):
    """Split a layer's kernels into attention-block, mlp-block, and norms.

    Returns dict with keys: attn_children, mlp_children, pre_norm, mid_norm, post_norm.
    """
    result = {
        "attn_ops": [], "mlp_ops": [],
        "pre_norm": [], "mid_norm": [], "post_norm": [],
    }
    roles = [_cudagraph_kernel_role(k["name"]) for k in layer_kernels]

    # Find the boundary between attention and MLP:
    # After the attention block (kv_cache + attention + o_proj gemm),
    # we hit a norm, then MLP starts.
    saw_attention = False
    phase = "attn"
    for i, (k, role) in enumerate(zip(layer_kernels, roles)):
        if role == "attention":
            saw_attention = True
        if phase == "attn":
            if saw_attention and role == "norm" and i > 0:
                # Check: is there a gemm before this norm (o_proj)?
                # And is there more work after (MLP)?
                remaining_gemms = sum(1 for r in roles[i + 1:] if r == "gemm")
                if remaining_gemms > 0:
                    result["mid_norm"].append(k)
                    phase = "mlp"
                    continue
            result["attn_ops"].append(k)
        elif phase == "mlp":
            if role == "norm" and all(r in ("norm", "other", "memcpy")
                                     for r in roles[i:]):
                result["post_norm"].append(k)
            else:
                result["mlp_ops"].append(k)
    return result


def _ref_layer_children(ref_tree):
    """Extract layer child class names from reference tree."""
    if not ref_tree:
        return {}
    for ch in ref_tree.get("children", []):
        if ch.get("repeat", 1) > 1 or "Layer" in ch.get("class", ""):
            children = ch.get("children", [])
            names = {}
            for c in children:
                cls = c.get("class", "")
                cl = cls.lower()
                if "attention" in cl or "attn" in cl:
                    names["attn"] = cls
                    names["attn_children"] = [
                        gc.get("class", "") for gc in c.get("children", [])
                    ]
                elif "mlp" in cl or "feedforward" in cl or "gate" in cl:
                    names["mlp"] = cls
                    names["mlp_children"] = [
                        gc.get("class", "") for gc in c.get("children", [])
                    ]
                elif "norm" in cl:
                    names.setdefault("norm", cls)
            names["layer"] = ch.get("class", "DecoderLayer")
            return names
    return {}


def _build_submodule_ops(kernels, cls_name, instance=0):
    """Build a module_tree node from a list of kernels."""
    dur = sum(k.get("dur", 0) for k in kernels)
    ops = [_kernel_to_op(k) for k in kernels]
    for i, op in enumerate(ops):
        op["seq"] = i
    return {
        "class": cls_name,
        "instance": instance,
        "dur_us": round(dur, 1),
        "children": [],
        "ops": ops,
        "seq": 0,
    }


def _get_kernel_annotation(kernel_event):
    """Extract Module: annotation from a kernel's args.name (CUDA graph annotations API).

    Supports two formats:
      "Module:ClassName:path"  → returns (path, ClassName)
      "Module:path"            → returns (path, None)
    Returns None if not annotated.
    """
    args = kernel_event.get("args") or {}
    name = args.get("name", "")
    if not isinstance(name, str) or not name.startswith("Module:"):
        return None
    rest = name[7:]
    # New format: "ClassName:dotted.path"
    # Class names never contain dots; paths always do (or are "__root__")
    colon = rest.find(":")
    if colon > 0 and "." not in rest[:colon] and rest[:colon] != "__root__":
        return (rest[colon + 1:], rest[:colon])
    return (rest, None)


def _detect_replay_count(modules_seen):
    """Detect number of CUDA graph replays from kernel repetition patterns."""
    from collections import Counter
    ratios = []
    for path, kerns in modules_seen.items():
        unique = len(set(k["name"] for k in kerns))
        if unique > 0:
            ratio = round(len(kerns) / unique)
            if ratio < 50:
                ratios.append(ratio)
    if not ratios:
        return 1
    return Counter(ratios).most_common(1)[0][0]


def _build_path_trie(modules_seen, path_to_class=None):
    """Build a trie from dotted module paths → kernel lists + class names."""
    root = {"_children": {}, "_kernels": [], "_cls": None}
    for path, kerns in modules_seen.items():
        parts = path.split(".")
        node = root
        for part in parts:
            if part not in node["_children"]:
                node["_children"][part] = {"_children": {}, "_kernels": [], "_cls": None}
            node = node["_children"][part]
        node["_kernels"].extend(kerns)
        if path_to_class and path in path_to_class:
            node["_cls"] = path_to_class[path]
    return root


def _dedup_kernel_ops(kernels):
    """Deduplicate kernel ops: group by name, average durations."""
    if not kernels:
        return []
    groups = {}
    order = []
    for k in kernels:
        kn = k["name"]
        if kn not in groups:
            groups[kn] = []
            order.append(kn)
        groups[kn].append(k)
    ops = []
    for i, kn in enumerate(order):
        kgroup = groups[kn]
        avg_dur = sum(k.get("dur", 0) for k in kgroup) / len(kgroup)
        display = _demangle(kn)
        short = display[:80] + "..." if len(display) > 80 else display
        op = {
            "op": short,
            "dur_us": round(avg_dur, 1),
            "gpu": short,
            "gpu_full": display,
            "gpu_dur_us": round(avg_dur, 1),
            "gpu_role": _guess_role("", display),
            "seq": i,
        }
        if len(kgroup) > 1:
            op["count"] = len(kgroup)
        ops.append(op)
    return ops


def _trie_node_to_module(name, node_data, num_replays):
    """Convert one trie node to a module_tree node."""
    children_dict = node_data["_children"]
    direct_kernels = node_data["_kernels"]
    cls_from_ann = node_data.get("_cls")
    child_names = list(children_dict.keys())
    children = []

    all_numeric = (len(child_names) > 1 and
                   all(n.isdigit() for n in child_names))
    if all_numeric:
        # Layer instances: use first child's class name or derive from parent
        first_cls = children_dict[child_names[0]].get("_cls")
        common_cls = first_cls or (name.rstrip("s") if name.endswith("s") and len(name) > 1 else name)
        for n in sorted(child_names, key=int):
            child = _trie_node_to_module(common_cls, children_dict[n], num_replays)
            child["instance"] = int(n)
            children.append(child)
    else:
        for cname in child_names:
            child_data = children_dict[cname]
            child_child_names = list(child_data["_children"].keys())
            # Flatten ModuleList-like containers: no own kernels, only numeric children
            is_container = (not child_data["_kernels"] and
                            len(child_child_names) > 1 and
                            all(n.isdigit() for n in child_child_names))
            if is_container:
                first_cls = child_data["_children"][child_child_names[0]].get("_cls")
                common_cls = first_cls or (cname.rstrip("s") if cname.endswith("s") and len(cname) > 1 else cname)
                for n in sorted(child_child_names, key=int):
                    grandchild = _trie_node_to_module(common_cls, child_data["_children"][n], num_replays)
                    grandchild["instance"] = int(n)
                    children.append(grandchild)
            else:
                children.append(_trie_node_to_module(cname, child_data, num_replays))

    ops = _dedup_kernel_ops(direct_kernels)
    own_dur = sum(k.get("dur", 0) for k in direct_kernels) / max(num_replays, 1)
    children_dur = sum(c["dur_us"] for c in children)

    display_name = cls_from_ann or name

    return {
        "class": display_name,
        "instance": 0,
        "dur_us": round(own_dur + children_dur, 1),
        "children": children,
        "ops": ops,
        "seq": 0,
    }


def _align_collapsible_children(node):
    """Ensure children that will be collapsed have matching internal structure."""
    children = node.get("children", [])
    for ch in children:
        _align_collapsible_children(ch)

    if len(children) < 3:
        return
    i = 0
    while i < len(children):
        cls = children[i]["class"]
        run = [children[i]]
        j = i + 1
        while j < len(children) and children[j]["class"] == cls:
            run.append(children[j])
            j += 1
        if len(run) >= 3:
            _align_run_children(run)
        i = j


def _align_run_children(siblings):
    """Align children across a run of same-class siblings, recursively."""
    all_classes = []
    seen = set()
    for sib in siblings:
        for ch in sib.get("children", []):
            if ch["class"] not in seen:
                all_classes.append(ch["class"])
                seen.add(ch["class"])
    if not all_classes:
        return
    for sib in siblings:
        existing = {ch["class"]: ch for ch in sib.get("children", [])}
        sib["children"] = [
            existing[cls] if cls in existing else {
                "class": cls, "instance": 0, "dur_us": 0,
                "children": [], "ops": [], "seq": 0,
            }
            for cls in all_classes
        ]
    for ci in range(len(all_classes)):
        sub = [sib["children"][ci] for sib in siblings]
        if any(s.get("children") for s in sub):
            _align_run_children(sub)


def process_annotated_cudagraph_trace(trace_path):
    """Process a CUDA graph trace that has kernel-level annotations.

    When kernels carry args.name = "Module:..." from mark_kernels(),
    builds the module tree directly from those annotations via a trie.
    """
    events = load_events(trace_path)
    cats = categorize(events)
    kernels = sorted(
        [e for e in cats.get("kernel", []) if e.get("dur", 0) > 0],
        key=lambda e: e["ts"],
    )

    modules_seen = {}
    path_to_class = {}
    for k in kernels:
        ann = _get_kernel_annotation(k)
        if ann is not None:
            path, cls_name = ann
            modules_seen.setdefault(path, []).append(k)
            if cls_name:
                path_to_class[path] = cls_name
    if not modules_seen:
        return None

    num_replays = _detect_replay_count(modules_seen)
    print(f"  {sum(len(v) for v in modules_seen.values())} annotated kernels, "
          f"{len(modules_seen)} modules, {num_replays} replay(s)")

    trie = _build_path_trie(modules_seen, path_to_class)

    trie_children = trie["_children"]
    if len(trie_children) == 1:
        root_name = list(trie_children.keys())[0]
        module_tree = _trie_node_to_module(root_name, trie_children[root_name], num_replays)
    else:
        child_nodes = [_trie_node_to_module(n, trie_children[n], num_replays)
                       for n in trie_children]
        module_tree = {
            "class": "Model", "instance": 0,
            "dur_us": round(sum(c["dur_us"] for c in child_nodes), 1),
            "children": child_nodes, "ops": [], "seq": 0,
        }

    _align_collapsible_children(module_tree)
    collapse_layers(module_tree)

    kernel_summary = build_kernel_summary(cats)

    num_layers = 0
    def _find(node):
        nonlocal num_layers
        if node.get("repeat"):
            num_layers = node["repeat"]
            return
        for ch in node.get("children", []):
            _find(ch)
    _find(module_tree)

    ann_times = [k["ts"] for k in kernels if _get_kernel_annotation(k) is not None]
    model_start = min(ann_times) if ann_times else 0
    model_end = max(ann_times) if ann_times else 0

    unannotated = [k for k in kernels if _get_kernel_annotation(k) is None]
    pre_ops = [_kernel_to_op(k) for k in unannotated if k["ts"] < model_start]
    post_ops = [_kernel_to_op(k) for k in unannotated if k["ts"] >= model_end]
    infra = [_kernel_to_op(k) for k in unannotated
             if model_start <= k["ts"] < model_end]
    pre_ops.extend(infra)

    stats = {
        "total_cpu_ops": len(cats.get("cpu_op", [])),
        "total_kernels": len(kernels),
        "total_nn_module_events": 0,
        "num_layers": num_layers,
        "root_class": module_tree["class"],
        "cuda_graph": True,
        "annotated": True,
        "num_replays": num_replays,
    }

    return module_tree, kernel_summary, pre_ops, post_ops, stats


def process_cudagraph_trace(trace_path, reference_path=None):
    """Process a CUDA graph Chrome trace → module_tree + kernel_summary + stats.

    First tries annotated kernels (from mark_kernels API). Falls back to
    detecting the repeating layer kernel pattern and mapping by role.

    Returns same tuple as process_trace():
        (module_tree, kernel_summary, pre_ops, post_ops, stats) or None.
    """
    # Try annotated path first
    result = process_annotated_cudagraph_trace(trace_path)
    if result is not None:
        return result

    events = load_events(trace_path)
    cats = categorize(events)
    kernels = sorted(
        [e for e in cats.get("kernel", []) if e.get("dur", 0) > 0],
        key=lambda e: e["ts"],
    )
    if not kernels:
        print("  No GPU kernels in trace")
        return None

    ref_tree = None
    ref_names = {}
    if reference_path:
        ref = json.loads(Path(reference_path).read_text())
        ref_tree = ref.get("module_tree")
        ref_names = _ref_layer_children(ref_tree)

    layer_cls = ref_names.get("layer", "DecoderLayer")
    attn_cls = ref_names.get("attn", "Attention")
    mlp_cls = ref_names.get("mlp", "MLP")
    norm_cls = ref_names.get("norm", "RMSNorm")
    root_cls = ref_tree["class"] if ref_tree else "Model"

    # Detect repeating layer pattern
    result = _find_layer_period(kernels)
    if not result:
        print("  Could not detect repeating layer pattern in CUDA graph kernels")
        return None

    offset, period, num_layers = result

    # Find ALL iterations: scan for every contiguous run of the same pattern
    roles = [_cudagraph_kernel_role(k["name"]) for k in kernels]
    layer_role_template = roles[offset:offset + period]
    iterations = []
    scan_pos = 0
    while scan_pos < len(kernels) - period * 3:
        # Look for start of layer pattern
        for try_off in range(scan_pos, min(scan_pos + offset + period + 10, len(kernels) - period)):
            if roles[try_off:try_off + period] == layer_role_template:
                count = 0
                p = try_off
                while p + period <= len(kernels):
                    if roles[p:p + period] == layer_role_template:
                        count += 1
                        p += period
                    else:
                        break
                if count >= 3:
                    iterations.append((try_off, count))
                    scan_pos = p
                    break
        else:
            break

    if iterations:
        # Use the LAST iteration (warmest GPU timing)
        last_offset, last_count = iterations[-1]
        # Find pre-kernels: look backwards from last_offset for pre-layer ops
        pre_start = last_offset
        # Walk back to find the start of this iteration's pre-layer kernels
        # (look for the gap or beginning of non-layer kernels)
        if len(iterations) > 1:
            prev_end = iterations[-2][0] + iterations[-2][1] * period
            pre_start = prev_end
            # Skip post-model ops from previous iteration
            for i in range(prev_end, last_offset):
                if roles[i] == "embedding" or i >= last_offset - offset:
                    pre_start = i
                    break
        else:
            pre_start = 0

        offset = last_offset
        num_layers = last_count
        pre_kernels = kernels[pre_start:offset]
        n_iter = len(iterations)
    else:
        pre_kernels = kernels[:offset]
        n_iter = 1

    print(f"  CUDA graph: {num_layers} layers x {period} kernels/layer, "
          f"{n_iter} iteration(s), using last iteration")

    layer_groups = [
        kernels[offset + i * period: offset + (i + 1) * period]
        for i in range(num_layers)
    ]
    post_start = offset + num_layers * period
    all_post = kernels[post_start:]
    # Trim post-model ops: only keep kernels up to the next iteration boundary.
    # Next iteration starts with an embedding kernel preceded by pre-layer setup.
    post_kernels = all_post
    for i, k in enumerate(all_post):
        if _cudagraph_kernel_role(k["name"]) == "embedding" and i > 0:
            # Walk back past pre-layer setup kernels (prepare, gather, etc.)
            trim_at = i
            for j in range(i - 1, 0, -1):
                name = all_post[j]["name"].lower()
                if any(m in name for m in ("prepare", "gather", "compute_slot",
                                           "combine_sampled", "arange", "fill")):
                    trim_at = j
                else:
                    break
            post_kernels = all_post[:trim_at]
            break

    # Build per-layer module trees
    layer_children = []
    for i, lk in enumerate(layer_groups):
        assigned = _assign_layer_kernels(lk)
        layer_dur = sum(k.get("dur", 0) for k in lk)

        attn_node = _build_submodule_ops(assigned["attn_ops"], attn_cls, 0)
        mlp_node = _build_submodule_ops(assigned["mlp_ops"], mlp_cls, 0)

        children = [attn_node, mlp_node]
        ops = []
        for nk in assigned["mid_norm"]:
            ops.append(_kernel_to_op(nk))
        for nk in assigned["post_norm"]:
            ops.append(_kernel_to_op(nk))

        layer_children.append({
            "class": layer_cls,
            "instance": i,
            "dur_us": round(layer_dur, 1),
            "children": children,
            "ops": ops,
            "seq": i,
        })

    # Pre/post model ops
    pre_ops = [_kernel_to_op(k) for k in pre_kernels]
    post_ops = [_kernel_to_op(k) for k in post_kernels]

    # Embedding (first pre-kernel with embedding role, or first layer kernel)
    emb_children = []
    if pre_kernels:
        emb_kernels = [k for k in pre_kernels
                       if _cudagraph_kernel_role(k["name"]) == "embedding"]
        if emb_kernels:
            emb_dur = sum(k.get("dur", 0) for k in emb_kernels)
            emb_children.append({
                "class": "VocabParallelEmbedding",
                "instance": 0,
                "dur_us": round(emb_dur, 1),
                "children": [],
                "ops": [_kernel_to_op(k) for k in emb_kernels],
                "seq": 0,
            })

    # Final norm from post-layer kernels
    final_norm_children = []
    if post_kernels:
        norm_kernels = [k for k in post_kernels
                        if _cudagraph_kernel_role(k["name"]) == "norm"]
        if norm_kernels:
            norm_dur = sum(k.get("dur", 0) for k in norm_kernels)
            final_norm_children.append({
                "class": norm_cls,
                "instance": num_layers,
                "dur_us": round(norm_dur, 1),
                "children": [],
                "ops": [_kernel_to_op(k) for k in norm_kernels],
                "seq": 0,
            })

    iter_kernels = pre_kernels + [k for lg in layer_groups for k in lg] + post_kernels
    total_dur = sum(k.get("dur", 0) for k in iter_kernels)
    module_tree = {
        "class": root_cls,
        "instance": 0,
        "dur_us": round(total_dur, 1),
        "children": emb_children + layer_children + final_norm_children,
        "ops": [],
    }

    collapse_layers(module_tree)

    kernel_summary = build_kernel_summary(cats)
    stats = {
        "total_cpu_ops": len(cats.get("cpu_op", [])),
        "total_kernels": len(kernels),
        "total_nn_module_events": 0,
        "num_layers": num_layers,
        "root_class": root_cls,
        "cuda_graph": True,
        "kernels_per_layer": period,
    }

    return module_tree, kernel_summary, pre_ops, post_ops, stats


def process_trace(trace_path, reference_path=None):
    """Process a single Chrome trace → module_tree + kernel_summary + stats.

    For CUDA graph traces (cudaGraphLaunch present, no module markers), falls
    back to process_cudagraph_trace() which builds the module tree from the
    repeating kernel pattern.

    Returns (module_tree, kernel_summary, pre_ops, post_ops, stats) or None on error.
    """
    events = load_events(trace_path)
    cats = categorize(events)
    cpu_op_events = cats.get("cpu_op", [])
    if not cpu_op_events:
        print(f"  No cpu_op events in {trace_path.name}")
        return None

    main_pid, main_tid = find_main_thread(cpu_op_events)
    find_kernel, find_all_kernels = build_correlation_map(cats)

    # Module markers: prefer nn.Module: (has class names, collapses properly)
    # Module: from install_recorder used as fallback only if no nn.Module: markers
    modules = [e for e in cats.get("python_function", [])
               if (e.get("name") or "").startswith("nn.Module:")
               and e["pid"] == main_pid and e["tid"] == main_tid]
    if not modules:
        modules = [e for e in cats.get("user_annotation", [])
                   if (e.get("name") or "").startswith("Module:")
                   and e["pid"] == main_pid and e["tid"] == main_tid]
    if not modules:
        modules = [e for e in cats.get("cuda_annotation", [])
                   if (e.get("name") or "").startswith("Module:")
                   and e["pid"] == main_pid and e["tid"] == main_tid]
    cpu_ops = [e for e in cpu_op_events
               if e["pid"] == main_pid and e["tid"] == main_tid]

    n_rt = len(cats.get("cuda_runtime", []))
    n_kern = len(cats.get("kernel", []))
    print(f"  {len(events)} events | {len(modules)} modules | {len(cpu_ops)} cpu_ops | {n_kern} kernels | {n_rt} cuda_runtime")

    # CUDA graph fallback: no module markers but has cudaGraphLaunch
    if not modules:
        graph_launches = [e for e in cats.get("cuda_runtime", [])
                          if e.get("name") == "cudaGraphLaunch"]
        if graph_launches:
            print(f"  CUDA graph trace detected ({len(graph_launches)} launches, 0 module markers)")
            print(f"  Falling back to kernel-pattern-based module tree")
            return process_cudagraph_trace(trace_path, reference_path=reference_path)

    raw_roots = build_dfs_tree(modules, cpu_ops, find_kernel, main_pid, main_tid)

    model_root = None
    pre_ops = []
    post_ops = []
    found = False
    for rn in raw_roots:
        e = rn["_e"]
        if not found and e["cat"] == "python_function" and e["name"].startswith("nn.Module:"):
            model_root = rn
            found = True
        elif not found:
            if e["cat"] == "cpu_op":
                args = e.get("args") or {}
                ext = args.get("External id")
                kernel = find_kernel(ext, e.get("ts"), e.get("dur")) if ext is not None else None
                op = {"op": e["name"], "dur_us": round(e["dur"], 1)}
                if kernel:
                    op["gpu"] = kernel["name"][:80]
                    op["gpu_dur_us"] = round(kernel.get("dur", 0), 1)
                elif has_gpu_input(args):
                    op["gpu_note"] = "GPU tensor metadata (no kernel)"
                else:
                    op["gpu_note"] = "CPU-only"
                pre_ops.append(op)
        else:
            if e["cat"] == "cpu_op":
                args = e.get("args") or {}
                ext = args.get("External id")
                kernel = find_kernel(ext, e.get("ts"), e.get("dur")) if ext is not None else None
                dims = args.get("Input Dims")
                op = {"op": e["name"], "dur_us": round(e["dur"], 1)}
                if dims:
                    op["dims"] = " → ".join(f"[{','.join(str(x) for x in d)}]" for d in dims)
                if kernel:
                    op["gpu"] = kernel["name"][:80]
                    op["gpu_dur_us"] = round(kernel.get("dur", 0), 1)
                elif has_gpu_input(args):
                    op["gpu_note"] = "GPU tensor metadata (no kernel)"
                else:
                    op["gpu_note"] = "CPU-only"
                post_ops.append(op)

    if not model_root:
        print(f"  No nn.Module root in {trace_path.name}")
        return None

    e = model_root["_e"]
    cls_inst = e["name"][11:].strip()
    parts = cls_inst.rsplit("_", 1)
    root_cls = parts[0] if len(parts) == 2 and parts[1].isdigit() else cls_inst

    sub = raw_to_module_tree(model_root["_children"], find_kernel,
                             find_all_kernels=find_all_kernels)
    module_tree = {
        "class": root_cls,
        "instance": 0,
        "dur_us": round(e["dur"], 1),
        "children": sub["children"],
        "ops": sub["ops"],
    }

    collapse_layers(module_tree)

    num_layers = 0
    for ch in module_tree.get("children", []):
        if ch.get("repeat"):
            num_layers = ch["repeat"]
            break

    kernel_summary = build_kernel_summary(cats)

    stats = {
        "total_cpu_ops": len(cpu_ops),
        "total_kernels": len(cats.get("kernel", [])),
        "total_nn_module_events": len(modules),
        "num_layers": num_layers,
        "root_class": root_cls,
    }

    return module_tree, kernel_summary, pre_ops, post_ops, stats


def _merge_module_node(template, all_versions):
    """Recursively merge per-request timing into one tree node."""
    template["per_request_dur_us"] = [round(v.get("dur_us", 0), 1) for v in all_versions]

    if template.get("repeat"):
        prl = []
        for v in all_versions:
            prl.append(v.get("per_layer_dur", v.get("all_layer_durs", [])))
        template["per_request_per_layer_dur"] = prl

        # Children inside collapsed layer also get per-request cross-layer data
        for ci, child in enumerate(template.get("children", [])):
            if child.get("all_layer_durs"):
                child_cross = []
                for v in all_versions:
                    vc = v.get("children", [])
                    if ci < len(vc):
                        child_cross.append(vc[ci].get("all_layer_durs", []))
                    else:
                        child_cross.append([])
                child["per_request_all_layer_durs"] = child_cross

        # Merge per-request timing into individual layers for drill-down
        if template.get("layers"):
            n_layers = len(template["layers"])
            for li in range(n_layers):
                layer = template["layers"][li]
                layer_durs = []
                for v in all_versions:
                    v_layers = v.get("layers", [])
                    if li < len(v_layers):
                        layer_durs.append(round(v_layers[li].get("dur_us", 0), 1))
                    else:
                        layer_durs.append(0)
                layer["per_request_dur_us"] = layer_durs
                # Merge children and ops timing within each layer
                for ci2, lch in enumerate(layer.get("children", [])):
                    ch_durs = []
                    for v in all_versions:
                        v_layers = v.get("layers", [])
                        if li < len(v_layers):
                            vc = v_layers[li].get("children", [])
                            ch_durs.append(round(vc[ci2].get("dur_us", 0), 1) if ci2 < len(vc) else 0)
                        else:
                            ch_durs.append(0)
                    lch["per_request_dur_us"] = ch_durs
                for oi2, lop in enumerate(layer.get("ops", [])):
                    op_durs = []
                    for v in all_versions:
                        v_layers = v.get("layers", [])
                        if li < len(v_layers):
                            vo = v_layers[li].get("ops", [])
                            op_durs.append(round(vo[oi2].get("dur_us", 0), 1) if oi2 < len(vo) else 0)
                        else:
                            op_durs.append(0)
                    lop["per_request_dur_us"] = op_durs

    for ci, child in enumerate(template.get("children", [])):
        child_versions = []
        for v in all_versions:
            vc = v.get("children", [])
            if ci < len(vc):
                child_versions.append(vc[ci])
            else:
                child_versions.append({"dur_us": 0, "children": [], "ops": []})
        _merge_module_node(child, child_versions)

    for oi, op in enumerate(template.get("ops", [])):
        op_durs = []
        gpu_durs = []
        has_gpu = False
        for v in all_versions:
            vo = v.get("ops", [])
            if oi < len(vo):
                op_durs.append(round(vo[oi].get("dur_us", 0), 1))
                gd = vo[oi].get("gpu_dur_us", 0)
                gpu_durs.append(round(gd, 1))
                if gd:
                    has_gpu = True
            else:
                op_durs.append(0)
                gpu_durs.append(0)
        op["per_request_dur_us"] = op_durs
        if has_gpu:
            op["per_request_gpu_dur_us"] = gpu_durs

        if op.get("sub_ops"):
            for si, sub in enumerate(op["sub_ops"]):
                sub_durs = []
                sub_gpu = []
                sub_has_gpu = False
                for v in all_versions:
                    vo = v.get("ops", [])
                    if oi < len(vo):
                        vs = vo[oi].get("sub_ops", [])
                        if si < len(vs):
                            sub_durs.append(round(vs[si].get("dur_us", 0), 1))
                            sgd = vs[si].get("gpu_dur_us", 0)
                            sub_gpu.append(round(sgd, 1))
                            if sgd:
                                sub_has_gpu = True
                            continue
                    sub_durs.append(0)
                    sub_gpu.append(0)
                sub["per_request_dur_us"] = sub_durs
                if sub_has_gpu:
                    sub["per_request_gpu_dur_us"] = sub_gpu


def merge_request_trees(trees, labels):
    """Merge N per-request module trees into one tree with per-request timing arrays.

    The tree structure is identical across requests (same model). Each node gets
    per_request_dur_us arrays so one tree can show timing for all requests.
    """
    import copy
    if not trees:
        return None
    merged = copy.deepcopy(trees[0])
    _merge_module_node(merged, trees)
    merged["request_labels"] = labels
    return merged


def process_per_request_traces(per_request_dir, out_dir):
    """Process all per-request Chrome traces → per_request_profiles.json.

    Merges all per-request trees into ONE tree with per-request timing arrays.
    """
    req_dir = Path(per_request_dir)
    out_path = Path(out_dir) / "per_request_profiles.json"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    traces = sorted(req_dir.glob("request_[0-9]*.json")) + sorted(req_dir.glob("request_[0-9]*.json.gz"))
    traces.sort(key=lambda p: p.name)
    if not traces:
        print(f"No request_*.json[.gz] files in {req_dir}")
        raise SystemExit(1)

    # Read metadata from request_metadata.json if present
    meta_path = req_dir / "request_metadata.json"
    custom_labels = None
    profile_mode = "eager"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        custom_labels = [r["label"] for r in meta.get("requests", [])]
        profile_mode = meta.get("mode", "eager")
        print(f"Using custom labels from {meta_path.name} (mode: {profile_mode})")

    print(f"Processing {len(traces)} per-request traces from {req_dir}...")

    trees = []
    labels = []
    request_ids = []
    kernel_summaries = []

    for i, trace_path in enumerate(traces):
        label = custom_labels[i] if custom_labels and i < len(custom_labels) else f"Req-{i + 1:03d}"
        print(f"\n[{label}] {trace_path.name}")

        result = process_trace(trace_path)
        if result is None:
            print(f"  Skipping {trace_path.name} (no module tree)")
            continue

        module_tree, kernel_summary, pre_ops, post_ops, stats = result

        req_id = trace_path.stem
        parts = req_id.split("_", 2)
        if len(parts) >= 3:
            req_id = parts[2]

        trees.append(module_tree)
        labels.append(label)
        request_ids.append(req_id)
        kernel_summaries.append(kernel_summary)

    if not trees:
        print("No valid traces processed")
        raise SystemExit(1)

    merged_tree = merge_request_trees(trees, labels)

    output = {
        "type": "per_request_profiles",
        "mode": profile_mode,
        "count": len(trees),
        "request_labels": labels,
        "request_ids": request_ids,
        "merged_tree": merged_tree,
        "per_request_kernel_summaries": [
            {"label": labels[i], "kernels": kernel_summaries[i]}
            for i in range(len(trees))
        ],
    }

    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  {len(trees)} requests merged into one tree")


def main(out_dir="samples", traces_dir="samples/traces", per_request_dir=None,
         trace_file=None, reference=None):
    if per_request_dir:
        process_per_request_traces(per_request_dir, out_dir)
        return

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    out = out_dir_path / "model_execution.json"
    trace_path = Path(trace_file) if trace_file else find_trace(traces_dir)
    if not trace_path:
        print("No trace file found in profiles/")
        raise SystemExit(1)

    mt_path = out_dir_path / "model_tree.json"
    config = {}
    model_name = "?"
    device = "cuda"
    dtype = "bfloat16"
    engine = {}
    if mt_path.exists():
        mt = json.loads(mt_path.read_text())
        config = mt.get("config", {})
        model_name = mt.get("model", "?")
    else:
        print("Warning: model_tree.json not found, using defaults")

    print(f"Processing {trace_path.name}...")
    result = process_trace(trace_path, reference_path=reference)
    if result is None:
        print("Error: could not process trace")
        raise SystemExit(1)

    module_tree, kernel_summary, pre_ops, post_ops, stats = result

    mode = "cuda_graph" if stats.get("cuda_graph") else "prefill"
    output = {
        "model": model_name,
        "device": device,
        "dtype": dtype,
        "engine": engine,
        "config": config,
        "mode": mode,
        "iterations": 1,
        "layers": stats["num_layers"],
        "ops_per_layer": 0,
        "layer_template": [],
        "per_layer": [],
        "pre_layers": [],
        "post_layers": [],
        "kernel_summary": kernel_summary,
        "module_tree": module_tree,
        "pre_model_ops": pre_ops,
        "post_model_ops": post_ops,
        "stats": stats,
    }

    out.write_text(json.dumps(output, indent=2))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"  module_tree: {stats['root_class']} | {stats['num_layers']} layers | {len(kernel_summary)} kernel types")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="samples", help="Target output directory")
    parser.add_argument("--traces-dir", default="samples/traces", help="Traces directory (profiles/ subdir)")
    parser.add_argument("--per-request-dir", default=None,
                        help="Directory of per-request Chrome traces from profile_serve.py")
    parser.add_argument("--trace-file", default=None,
                        help="Direct path to a Chrome trace JSON file")
    parser.add_argument("--reference", default=None,
                        help="Reference model_execution.json from eager profiling "
                             "(provides module class names for CUDA graph traces)")
    args = parser.parse_args()

    main(out_dir=args.out_dir, traces_dir=args.traces_dir,
         per_request_dir=args.per_request_dir, trace_file=args.trace_file,
         reference=args.reference)
