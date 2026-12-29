#!/usr/bin/env python3
"""Build the per-operator AME v0.6 package: iterations/ evidence + publish/ (sinkhorn_kernel layout).

Runs inside WSL from the AKO venv (needs nothing beyond the stdlib). Paths are fixed by
convention:

    R=/home/sun/RuYi_AI_RISCV
    runs:   $R/work/ame-v06/ako-runs/<task>/<run_id>/          (AKO4ALL archives)
    out:    $R/AME_V0.6算子库/<op>/iterations/iter-XXXXXX/     (per-eval evidence)
            $R/AME_V0.6算子库/<op>/publish/                   (GitHub package)

Usage:
    publish_op.py collect  --op Conv1dFwdOp --workload conv1d --task T
    publish_op.py package  --op Conv1dFwdOp --workload conv1d --task T \
                           --baseline <run_id> --best <run_id> [--accepted]
    publish_op.py manifest --op Conv1dFwdOp          # (re)write publish/MANIFEST.json

Every iteration folder gets isa_audit.json (mnemonic histogram of the kernel function in
kernel.dis checked against the target allow list) and hardware_audit.json (target pack +
gem5 config hash + Ztt v0.6 spec hash) as required by the project AGENTS.md.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

R = Path("/home/sun/RuYi_AI_RISCV")
AKO = R / "AKO4ALL"
RUNS = R / "work/ame-v06/ako-runs"
LIB = R / "AME_V0.6算子库"
TILEOPS = R / "work/TileOPs_f34b03f4"
TOOLCHAIN = {
    "buddy": R / "toolchains/buddy-0.1.7",
    "llvm": R / "toolchains/llvm-24.0.0git-v0.1.7",
    "gem5": R / "AME_gen5",
}
SPEC_PDF = R / "outputs/AME_Dialect_Ztt_v0.6/02_ISA规范/Ztt-v0.6.pdf"


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_dirs(task):
    return sorted(p for p in (RUNS / task).iterdir() if p.is_dir() and p.name[:8].isdigit())


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def isa_audit(run: Path, kernel_symbol: str, allow, deny):
    """Mnemonic histogram of the kernel function in kernel.dis vs the target regex lists."""
    dis = run / "kernel.dis"
    out = {"kernel_symbol": kernel_symbol, "source": "kernel.dis", "pass": False}
    if not dis.exists():
        out["reason"] = "kernel.dis missing"
        return out
    lines = dis.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip().endswith(f"<{kernel_symbol}>:"))
    except StopIteration:
        out["reason"] = "kernel symbol not found"
        return out
    inst = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]+)\s+(\S+)")
    hist, bad, n = {}, [], 0
    for l in lines[start + 1 :]:
        if re.match(r"^[0-9a-f]+ <.*>:$", l):
            break
        m = inst.match(l)
        if not m:
            continue
        n += 1
        op = m.group(3)
        hist[op] = hist.get(op, 0) + 1
        allowed = any(re.fullmatch(p, op) for p in allow)
        denied = any(re.fullmatch(p, op) for p in deny)
        if (not allowed or denied) and op not in bad:
            bad.append(op)
    out.update(static_instructions=n, mnemonics=dict(sorted(hist.items(), key=lambda kv: -kv[1])),
               disallowed=bad, pass_=not bad)
    out["pass"] = not bad
    out.pop("pass_")
    out["ame_matrix_instructions"] = sum(v for k, v in hist.items() if k.startswith(("m", "ame.")) and k not in ("mul", "mulh", "mulhu", "mulhsu", "mv", "min", "max", "minu", "maxu"))
    return out


def hardware_audit(run: Path):
    target = read(run / "target.json") if (run / "target.json").exists() else {}
    hw = target.get("hardware_spec", {})
    gem5_cfg = R / "AME_gen5/example/ame_config.py"
    exe = target.get("toolchain", {}).get("simulators", {}).get("gem5", {})
    return {
        "contract": "gem5 / Ztt-v0.6 / AKO-Sim ame_current (NOT the BDLv1-mini cmodel contract)",
        "target_id": target.get("target_id"),
        "extensions": target.get("isa_manifest", {}).get("extensions"),
        "clock_hz": hw.get("clock_hz"),
        "memory": hw.get("memory_hierarchy", {}),
        "microarch_constraints": hw.get("microarch_constraints", {}).get("verified_from_config", {}),
        "gem5": {
            "commit": git_head(TOOLCHAIN["gem5"]),
            "config_path": "AME_gen5/example/ame_config.py",
            "config_sha256": sha(gem5_cfg) if gem5_cfg.exists() else None,
            "executable": exe.get("executable"),
        },
        "toolchain": {
            "buddy_release_sha256": (TOOLCHAIN["buddy"] / ".ame-release-sha256").read_text().strip() if (TOOLCHAIN["buddy"] / ".ame-release-sha256").exists() else None,
            "llvm_release_sha256": (TOOLCHAIN["llvm"] / ".ame-release-sha256").read_text().strip() if (TOOLCHAIN["llvm"] / ".ame-release-sha256").exists() else None,
        },
        "spec": {
            "Ztt-v0.6.pdf": sha(SPEC_PDF) if SPEC_PDF.exists() else None,
            "ame_isa.md": sha(AKO / "targets/ame_current/docs/ame_isa.md"),
        },
    }


def git_head(repo: Path):
    head = repo / ".git/HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            p = repo / ".git" / ref.split(" ", 1)[1]
            return p.read_text().strip()
        return ref
    except OSError:
        return None


def collect(op, workload, task):
    return collect_runs(op, workload, [Path(p) for p in run_dirs(task)])


def collect_runs(op, workload, runs):
    """Collect an explicit, ordered list of run directories (possibly spanning several task names,
    e.g. the pre-fix task and its -r2/-r3 successors) into iterations/iter-000001... in that order.
    Nothing is deleted; an existing iter dir at the same index is overwritten file by file."""
    out_root = LIB / op / "iterations"
    out_root.mkdir(parents=True, exist_ok=True)
    made = []
    for i, run in enumerate(runs, 1):
        summary = read(run / "summary.json") if (run / "summary.json").exists() else {}
        it = out_root / f"iter-{i:06d}"
        if (it / "summary.json").exists() and read(it / "summary.json").get("run_id") == summary.get("run_id"):
            made.append(it)
            continue
        it.mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "hypothesis.json", "metrics.json", "asm.json", "suite.json",
                     "target.json", "workload_spec.json", "precheck.json", "capabilities.json",
                     "kernel.dis", "compile.log", "codegen_cache.json"):
            if (run / name).exists():
                shutil.copyfile(run / name, it / name)
        if (run / "source").is_dir():
            shutil.copytree(run / "source", it / "source", dirs_exist_ok=True)
        for sub in ("functional", "challenge", "perf"):
            if (run / sub / "roi.json").exists():
                shutil.copyfile(run / sub / "roi.json", it / f"{sub}.roi.json")
            if (run / sub / "gem5.log").exists():
                keep = [l for l in (run / sub / "gem5.log").read_text(errors="replace").splitlines() if "AME_ROI" in l or "ROI_TICK" in l]
                (it / f"{sub}.roi.txt").write_text("\n".join(keep) + "\n")
        # AGENTS.md audits
        target = read(run / "target.json") if (run / "target.json").exists() else {}
        isa = target.get("isa_manifest", {})
        kernel = isa.get("kernel_symbol", "ame_" + workload)
        dump(it / "isa_audit.json", isa_audit(run, kernel, isa.get("allow", []), isa.get("deny", [])))
        dump(it / "hardware_audit.json", hardware_audit(run))
        decision = {
            "run_id": summary.get("run_id"),
            "status": summary.get("status"),
            "attempt_kind": summary.get("attempt_kind"),
            "failed_stage": summary.get("failed_stage"),
            "reason": summary.get("reason"),
            "roi_cycles": (summary.get("performance") or {}).get("roi_cycles"),
            "parent_run_id": summary.get("parent_run_id"),
            "vs_direct_parent": summary.get("vs_direct_parent"),
            "decision_hint": summary.get("decision_hint"),
            "budget_status": summary.get("budget_status"),
        }
        dump(it / "decision.json", decision)
        (it / "artifacts.txt").write_text(
            f"source run: {run}\nkept: summary/metrics/asm/suite/target/spec/precheck/kernel.dis/compile.log + audits\n"
            f"not kept locally: build/ ELF, perf gem5.log, stats.txt, input/output.bin (hashes in summary.json/suite.json)\n",
            encoding="utf-8")
        made.append(it)
        print(f"iter-{i:06d} <- {run.name} [{summary.get('status')}] {(summary.get('performance') or {}).get('roi_cycles')}")
    return made


def clear_previous_package(pub):
    """Remove the previous publish/ tree ONE FILE AT A TIME, only the files listed in its own
    MANIFEST.json (never a recursive delete: the user forbids batch deletion). Anything not
    in the manifest is left untouched and reported; empty directories go with os.rmdir."""
    manifest = pub / "MANIFEST.json"
    if not manifest.exists():
        raise SystemExit(f"{pub} exists without MANIFEST.json; refusing to overwrite it — "
                         "remove the files one by one (single `rm <path>` each) and retry")
    entries = read(manifest)["files"]
    kept = []
    for e in sorted(entries, key=lambda e: e["path"], reverse=True):
        p = pub / e["path"]
        if p.is_file() and pub in p.resolve().parents:
            os.remove(p)
            print(f"  rm {p}")
    for e in entries:
        p = pub / e["path"]
        if p.exists():
            kept.append(e["path"])
    for d in sorted((p for p in pub.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            os.rmdir(d)
            print(f"  rmdir {d}")
    os.remove(manifest)
    if any(pub.iterdir()):
        raise SystemExit(f"{pub} still contains files not in the manifest (kept): {kept}")


def package(op, workload, task, baseline, best, accepted):
    pub = LIB / op / "publish"
    if pub.exists():
        clear_previous_package(pub)
    pub.mkdir(parents=True, exist_ok=True)
    runs = {p.name: p for p in run_dirs(task)}
    b, s = runs[baseline], runs[best]
    sb, ss = read(b / "summary.json"), read(s / "summary.json")
    ver = f"{workload}_v0" if best == baseline else f"{workload}_best"
    # versions/
    for name, run in {f"{workload}_baseline": b, ver: s}.items():
        vd = pub / "versions" / name
        vd.mkdir(parents=True)
        for f in (run / "source").glob("*.mlir"):
            shutil.copyfile(f, vd / f.name)
        for src, dst in (("summary.json", "summary.json"), ("metrics.json", "metrics.json"), ("asm.json", "asm.json"),
                         ("kernel.dis", "kernel.dis"), ("compile.log", "compile.log")):
            if (run / src).exists():
                shutil.copyfile(run / src, vd / dst)
        (vd / "hypothesis.txt").write_text((run / "hypothesis.json").read_text(), encoding="utf-8")
        dump(vd / "验证范围.json", {
            "functional": ("AME_ROI" in (run / "functional/gem5.log").read_text(errors="replace")) if (run / "functional/gem5.log").exists() else None,
            "correctness_pass": (read(run / "summary.json").get("correctness") or {}).get("pass"),
            "roi": read(run / "perf/roi.json") if (run / "perf/roi.json").exists() else None,
            "suite_cases": [c["id"] for c in read(run / "suite.json")["cases"]] if (run / "suite.json").exists() else None,
            "accepted": accepted if run == s else None,
        })
        (vd / ".flags.json").write_text(json.dumps({
            "llc": "-mtriple=riscv64 -mattr=+m,+a,+f,+d,+c,+xame,+xame-gem5 -align-all-functions=6 -align-loops=16 -target-abi=lp64d -code-model=medium -verify-machineinstrs",
            "clang": "--target=riscv64-unknown-elf -march=rv64imafdc -mabi=lp64d -O2 -ffunction-sections -fdata-sections -ffreestanding -fno-builtin -fno-stack-protector -fno-pic -fno-pie -mcmodel=medany -fno-vectorize -fno-slp-vectorize",
            "gem5": "RiscvMinorCPU 1GHz, no L1/L2, 128MiB, AME issueLat/opLat=16, VLEN=256 (ame_config.py sha256 in toolchain/)",
            "buddy_opt": "--lower-ame --convert-scf-to-cf --convert-cf-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts",
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # evidence/
    for name, run in ((f"{workload}_baseline", b), (ver, s)):
        ev = pub / "evidence/measurements" / name
        ev.mkdir(parents=True)
        shutil.copyfile(run / "perf/roi.json", ev / "roi.json")
        for sub in ("functional", "challenge"):
            gl = run / sub / "gem5.log"
            if gl.exists():
                (ev / f"{sub}.roi.txt").write_text("\n".join(l for l in gl.read_text(errors="replace").splitlines() if "AME_ROI" in l) + "\n", encoding="utf-8")
        if (run / "perf/stats.txt").exists():
            keep = [l for l in (run / "perf/stats.txt").read_text(errors="replace").splitlines()
                    if re.search(r"simInsts|simTicks|ROI|roi|numCycles|committedInstType::total|committedInstType::(Matrix|Float|Int|MemRead|MemWrite)", l)]
            (ev / "stats-roi.txt").write_text("\n".join(keep) + "\n")
    asm_dir = pub / "evidence/assembly" / ver
    asm_dir.mkdir(parents=True)
    shutil.copyfile(s / "kernel.dis", asm_dir / "kernel.dis")
    if (s / "compile.log").exists():
        shutil.copyfile(s / "compile.log", asm_dir / "compile.log")
    im = pub / "evidence/input_metadata"
    im.mkdir(parents=True)
    suite = read(s / "suite.json")
    dump(im / f"{workload}_suite.json", suite)
    # harness/ (everything needed to re-run the workload on the patched AKO4ALL)
    hd = pub / "harness"
    hd.mkdir()
    wl = AKO / "evaluation/workloads" / workload
    for f in wl.iterdir():
        if f.is_file():
            shutil.copyfile(f, hd / f.name)
    for g in (AKO / "evaluation/workloads").glob("*_torch.py"):
        # exact "<workload>_torch.py" only; the old startswith(workload.split("_")[0]) test also pulled in
        # sibling ops that share the first token (conv1d -> conv1d_bias_torch.py, gated_deltanet_fwd -> ..._bwd)
        if g.name == workload + "_torch.py":
            shutil.copyfile(g, hd / g.name)
    tools = LIB / "_tools"
    for f in ("ame_env.sh", "pin_regression.py", "ako.sh", "publish_op.py"):
        if (tools / f).exists():
            shutil.copyfile(tools / f, hd / f)
    # framework patch (so the package is reproducible on upstream AKO4ALL fb31332)
    patch = R / "work/ame-v06-setup/ako4all-ame-v06-onboarding.patch"
    if not patch.exists():
        os.system(f"cd {AKO} && git format-patch -1 HEAD --stdout > {patch}")
    if patch.exists():
        shutil.copyfile(patch, hd / "ako4all-ame-v06-onboarding.patch")
    # reference/ (original TileOps op + kernel sources and the manifest row)
    rd = pub / "reference"
    rd.mkdir()
    shutil.copyfile(TILEOPS / "LICENSE", rd / "LICENSE.TileOps")
    spec = read(wl / "workload_spec.json")
    (rd / "PROVENANCE.txt").write_text(
        f"TileOPs commit f34b03f4fbf80ec311a65544bc71dd320899d244 (2026-08-09), the snapshot the operator list was built against.\n"
        f"operator: {op}\nworkload: {workload}\nsource_ref: {json.dumps(read_yaml_source_ref(wl / 'suite.yaml'), ensure_ascii=False)}\n",
        encoding="utf-8")
    for rel in re.findall(r"TileOPs/([\w/\.]+\.py)", read_yaml_source_ref(wl / "suite.yaml").get("path", "")):
        src = TILEOPS / rel
        if src.exists():
            shutil.copyfile(src, rd / Path(rel).name)
    # toolchain/
    td = pub / "toolchain"
    td.mkdir()
    dump(td / "versions.json", hardware_audit(s))
    for f in (AKO / "backends/gem5/special.sh", AKO / "backends/gem5/aligned.ld", AKO / "backends/gem5/ako_config.py",
              AKO / "targets/ame_current/isa_manifest.yaml", AKO / "targets/ame_current/toolchain.yaml",
              AKO / "targets/ame_current/hardware_spec.yaml"):
        shutil.copyfile(f, td / f.name)
    shutil.copyfile(R / "AME_gen5/example/ame_config.py", td / "ame_config.upstream.py")
    # performance.json + README + summaries
    pb, ps = sb["performance"], ss["performance"]
    table = []
    for p in run_dirs(task):
        m = read(p / "summary.json")
        hyp = (p / "hypothesis.json").read_text(encoding="utf-8").strip() if (p / "hypothesis.json").exists() else ""
        table.append({"run_id": p.name, "status": m.get("status"), "attempt_kind": m.get("attempt_kind"),
                      "parent_run_id": m.get("parent_run_id"),
                      "roi_cycles": (m.get("performance") or {}).get("roi_cycles"),
                      "instructions": (m.get("performance") or {}).get("instructions"),
                      "failed_stage": m.get("failed_stage"), "reason": m.get("reason"), "hypothesis": hyp,
                      "vs_direct_parent": m.get("vs_direct_parent"), "decision_hint": m.get("decision_hint")})
    perf = {
        "operator": op, "workload": workload, "task": task,
        "backend": "gem5 MinorCPU 1GHz no-cache 128MiB, Ztt-v0.6 xame-gem5 (AKO-Sim ame_current)",
        "roi": workload, "shapes": spec["shapes"], "params": spec.get("params"),
        "baseline": {"run_id": baseline, "roi_cycles": pb["roi_cycles"], "instructions": pb["instructions"]},
        "best": {"run_id": best, "roi_cycles": ps["roi_cycles"], "instructions": ps["instructions"]},
        "speedup": pb["roi_cycles"] / ps["roi_cycles"],
        "cycle_reduction": 1 - ps["roi_cycles"] / pb["roi_cycles"],
        "accepted_independent_holdout": accepted,
        "effective_evals": ss.get("budget_status", {}),
        "runs": table,
        "note": "Simulated cycles, not silicon measurements. Correctness: PyTorch CPU reference on the same FP32 inputs, atol=rtol=1e-4.",
    }
    dump(pub / "performance.json", perf)
    (pub / "README.md").write_text(f"""# {op}

TileOps `{op}` 在 AME_gem5（Ztt v0.6，AKO-Sim `ame_current` 目标）上的 AME 方言实现与优化记录。评测 workload：`{workload}`。

| 版本 | ROI cycles | 指令数 | 相对基线 |
|---|---:|---:|---:|
| baseline（直译） | {pb['roi_cycles']:,} | {pb['instructions']:,} | 1.000× |
| best | {ps['roi_cycles']:,} | {ps['instructions']:,} | **{pb['roi_cycles']/ps['roi_cycles']:.3f}×**（周期减少 {100*(1-ps['roi_cycles']/pb['roi_cycles']):.2f}%） |

- 独立留出验收（`--accept-best`，保护构建 + MemoryAccess 追踪）：{'已通过' if accepted else '未完成/见 性能与版本总结.md'}
- 评测形状、来源行与缩放说明：[harness/suite.yaml](harness/suite.yaml)、[harness/workload_spec.json](harness/workload_spec.json)
- 每版源码、编译参数、验证范围：[versions/](versions/)；逐轮证据：[evidence/](evidence/)；结构与复现：[复现说明.md](复现说明.md)、[性能与版本总结.md](性能与版本总结.md)
- 这是**模拟结果**，不是真实芯片实测；与 cmodel 成绩不混算。

[性能数据](performance.json) · [文件清单](MANIFEST.json) · [原始 TileOps 源码](reference/)
""", encoding="utf-8")
    (pub / "复现说明.md").write_text(f"""# 复现与材料说明

## 环境

| 组件 | 版本/配置 |
|---|---|
| Buddy / LLVM | buddy-0.1.7 / llvm-24.0.0git-v0.1.7（release/v0.1.7，SHA256 见 toolchain/versions.json） |
| AME_gem5 | {git_head(TOOLCHAIN['gem5'])}，`build/RISCV/gem5.opt`，配置 `example/ame_config.py`（MinorCPU 1 GHz、无缓存、128 MiB、AME lat 16） |
| AKO-Sim | jiaxinou2022/AKO4ALL fb31332 + 本包 harness/ako4all-ame-v06-onboarding.patch |
| 算子来源 | TileOPs f34b03f4（reference/） |

## 复现

```bash
source harness/ame_env.sh                       # 工具链 + AKO venv（按本机路径调整 R）
cd $R/AKO4ALL
python3 -m interfaces.cli eval --task repro-{workload} --workload {workload} --src <{workload}.mlir> --hypothesis baseline
python3 -m evaluation.trace_analyzer --task repro-{workload} --accept-best
```

harness/ 下的 main.c、golden 模块、suite.yaml、workload_spec.json 放回 AKO4ALL/evaluation/workloads/{workload}/ 即可重建同一 suite（输入 sha256 在 evidence/input_metadata）。
""", encoding="utf-8")
    lines = [f"# {op} 性能与版本总结", "", f"评测：`{workload}`，ROI = `{workload}`，形状 {spec['shapes']}，参数 {spec.get('params')}。", "",
             "| run | 状态 | 周期 | vs parent | 假设 |", "|---|---|---:|---:|---|"]
    for r in table:
        vp = r.get("vs_direct_parent") or {}
        lines.append(f"| {r['run_id']} | {r['status']} | {r['roi_cycles'] or ''} | {vp.get('pct_change', '')} | {(r['hypothesis'] or r['reason'] or '')[:160]} |")
    lines += ["", f"基线 {pb['roi_cycles']:,} → 最佳 {ps['roi_cycles']:,} 周期，加速比 {pb['roi_cycles']/ps['roi_cycles']:.3f}×。独立验收：{'通过' if accepted else '未完成'}。"]
    (pub / "性能与版本总结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest(op)
    print("package ->", pub)


def read_yaml_source_ref(p: Path):
    """Tiny YAML reader for the suite's source_ref block (no PyYAML dependency here)."""
    try:
        text = p.read_text(encoding="utf-8")
        m = re.search(r"^source_ref:\n((?:[ \t]+.*\n?)+)", text, re.M)
        d = {}
        for line in (m.group(1) if m else "").splitlines():
            mm = re.match(r"\s+(\w+):\s*(.*)$", line)
            if mm:
                d[mm.group(1)] = mm.group(2).strip().strip('"')
        return d
    except OSError:
        return {}


def manifest(op):
    pub = LIB / op / "publish"
    if not pub.exists():
        sys.exit(f"no publish dir for {op}")
    files = []
    for p in sorted(pub.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            files.append({"path": str(p.relative_to(pub)).replace(os.sep, "/"), "bytes": p.stat().st_size, "sha256": sha(p)})
    dump(pub / "MANIFEST.json", {"format": 1, "excludes": "MANIFEST.json itself", "operator": op,
                                 "tilelang2riscv_layout": "sinkhorn_kernel", "files": files})
    print(f"MANIFEST.json: {len(files)} files")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--op", required=True); c.add_argument("--workload", required=True); c.add_argument("--task", required=True)
    cr = sub.add_parser("collect-runs"); cr.add_argument("--op", required=True); cr.add_argument("--workload", required=True)
    cr.add_argument("--runs", required=True, help="comma-separated run_ids in display order; each searched under every ako-runs task dir")
    p = sub.add_parser("package"); p.add_argument("--op", required=True); p.add_argument("--workload", required=True); p.add_argument("--task", required=True)
    p.add_argument("--baseline", required=True); p.add_argument("--best", required=True); p.add_argument("--accepted", action="store_true")
    m = sub.add_parser("manifest"); m.add_argument("--op", required=True)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.op, a.workload, a.task)
    elif a.cmd == "collect-runs":
        found = []
        for rid in a.runs.split(","):
            hits = sorted(RUNS.glob(f"*/{rid}*"))
            if len(hits) != 1:
                raise SystemExit(f"run id {rid}: {len(hits)} matches, expected 1")
            found.append(hits[0])
        collect_runs(a.op, a.workload, found)
    elif a.cmd == "package":
        package(a.op, a.workload, a.task, a.baseline, a.best, a.accepted)
    else:
        manifest(a.op)


if __name__ == "__main__":
    main()
