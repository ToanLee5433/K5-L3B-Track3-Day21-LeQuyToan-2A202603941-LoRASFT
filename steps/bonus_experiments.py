#!/usr/bin/env python3
"""Optional Bonus Experiments for Lab 21 (+10 max):
1. Micro-sweep rank x lr (r=4/16/64, lr=5e-5/2e-4/5e-4, changing one variable at a time)
2. q_proj,v_proj vs all-linear at matched trainable parameter budget
3. Train both contracts (tool + sql) and measure tool + sql performance
4. Round-trip GGUF Q4_K_M inference with --no-template-kwargs (without overwriting results/export.json)

All outputs are saved as results/bonus-*.json and results/bonus_summary.{json,md}
so verify.py's core results/compare.json, results/base-*.json, results/adapted-*.json,
and results/export.json remain untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
from pathlib import Path

from _common import ROOT, banner
from labkit import data, evaluate, export
from labkit.generate import HFBackend, ServerBackend
from labkit.train import Config, train


def _cleanup() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _save_bonus(res: dict, name: str) -> Path:
    out = ROOT / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def _eval_adapter(adapter: str, contract: str, mode: str, tasks: list[dict], k: int, batch: int, out_name: str,
                  extra: dict | None = None, resume: bool = True) -> dict:
    p = ROOT / "results" / f"{out_name}.json"
    if resume and p.exists():
        print(f"  [resume] using existing {p.relative_to(ROOT)}")
        return json.loads(p.read_text(encoding="utf-8"))
    be = HFBackend(adapter=str(ROOT / adapter))
    res = evaluate.run(be, tasks, contract, mode=mode, k=k, batch_size=batch, label="live")
    res["name"] = out_name
    res["adapter"] = adapter
    if extra:
        res.update(extra)
    _save_bonus(res, out_name)
    del be
    _cleanup()
    return res


def _pick_matched_qv_rank(model_id: str, target_params: int) -> tuple[int, int]:
    """Find integer rank r for q_proj,v_proj whose trainable params best match all-linear r=16."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    candidates = [32, 40, 48, 52, 56, 60, 64, 72, 80, 96]
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    best_r, best_params, best_diff = 64, 0, float("inf")
    for r in candidates:
        m = get_peft_model(base, LoraConfig(r=r, lora_alpha=2 * r, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        diff = abs(n - target_params)
        if diff < best_diff:
            best_r, best_params, best_diff = r, n, diff
        base = m.unload()
    del base
    _cleanup()
    return best_r, best_params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, help="Optional limit on dev tasks for sweep/attn/both (default: all 60)")
    ap.add_argument("--export-limit", type=int, default=30, help="Dev slice size matching Step 4 export.json")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    resume = not a.no_resume

    dev = [t for t in data.load_tasks() if t["split"] == "dev"]
    dev_tool = [t for t in dev if t["contract"] == "tool"][: a.limit]
    dev_sql = [t for t in dev if t["contract"] == "sql"][: a.limit]

    # Reference baseline (r=16, lr=2e-4, all-linear) from CP2/CP3
    base_ad_path = ROOT / "results" / "adapted-tool-zero.json"
    base_meta_path = ROOT / "adapters" / "n21-lora" / "train_meta.json"
    if not base_ad_path.exists() or not base_meta_path.exists():
        raise SystemExit("Run Steps 2 & 3 first so adapters/n21-lora and results/adapted-tool-zero.json exist.")
    base_ad = json.loads(base_ad_path.read_text(encoding="utf-8"))
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))

    # 1. Micro-sweep rank x lr
    banner("Bonus 1 · Micro-sweep rank x lr")
    sweep_specs = [
        ("r4-lr2e-4", 4, 8, 2e-4),
        ("r64-lr2e-4", 64, 128, 2e-4),
        ("r16-lr5e-5", 16, 32, 5e-5),
        ("r16-lr5e-4", 16, 32, 5e-4),
    ]
    sweep_rows = [{
        "tag": "r16-lr2e-4 (baseline)", "r": 16, "alpha": 32, "lr": 2e-4,
        "trainable_params": base_meta["trainable_params"], "train_min": round(base_meta["wall_s"] / 60, 2),
        "pass1": base_ad["pass1"], "pass_k": base_ad["pass_k"], "tokens_per_solved": base_ad["tokens_per_solved"],
        "format": base_ad["format"],
    }]
    for tag, r, alpha, lr in sweep_specs:
        out_dir = f"adapters/bonus-{tag}"
        meta_file = ROOT / out_dir / "train_meta.json"
        if resume and meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        else:
            banner(f"train sweep {tag}")
            meta = train(Config(r=r, alpha=alpha, lr=lr, out=out_dir))
            _cleanup()
        ev = _eval_adapter(out_dir, "tool", "zero", dev_tool, a.k, a.batch, f"bonus-sweep-{tag}",
                           extra={"r": r, "alpha": alpha, "lr": lr, "trainable_params": meta["trainable_params"]},
                           resume=resume)
        sweep_rows.append({
            "tag": tag, "r": r, "alpha": alpha, "lr": lr,
            "trainable_params": meta["trainable_params"], "train_min": round(meta["wall_s"] / 60, 2),
            "pass1": ev["pass1"], "pass_k": ev["pass_k"], "tokens_per_solved": ev["tokens_per_solved"],
            "format": ev["format"],
        })

    # 2. q_proj,v_proj vs all-linear at matched parameter count
    banner("Bonus 2 · q_proj,v_proj vs all-linear (matched params)")
    qv_dir = "adapters/bonus-qv"
    qv_meta_file = ROOT / qv_dir / "train_meta.json"
    if resume and qv_meta_file.exists():
        qv_meta = json.loads(qv_meta_file.read_text(encoding="utf-8"))
        r_qv = qv_meta["config"]["r"]
    else:
        r_qv, est_p = _pick_matched_qv_rank("Qwen/Qwen3-0.6B", base_meta["trainable_params"])
        print(f"  matched q_proj,v_proj rank r={r_qv} (~{est_p:,} params vs all-linear {base_meta['trainable_params']:,})")
        qv_meta = train(Config(r=r_qv, alpha=2 * r_qv, target_modules=["q_proj", "v_proj"], out=qv_dir))
        _cleanup()
    qv_ev = _eval_adapter(qv_dir, "tool", "zero", dev_tool, a.k, a.batch, "bonus-qv-tool-zero",
                          extra={"target_modules": ["q_proj", "v_proj"], "r": r_qv,
                                 "trainable_params": qv_meta["trainable_params"]}, resume=resume)

    # 3. Train both contracts (tool + sql)
    banner("Bonus 3 · Train both contracts (tool + sql)")
    both_dir = "adapters/bonus-both"
    both_meta_file = ROOT / both_dir / "train_meta.json"
    if resume and both_meta_file.exists():
        both_meta = json.loads(both_meta_file.read_text(encoding="utf-8"))
    else:
        both_meta = train(Config(contracts=("tool", "sql"), out=both_dir))
        _cleanup()
    both_tool = _eval_adapter(both_dir, "tool", "zero", dev_tool, a.k, a.batch, "bonus-both-tool-zero", resume=resume)
    both_sql_zero = _eval_adapter(both_dir, "sql", "zero", dev_sql, a.k, a.batch, "bonus-both-sql-zero", resume=resume)
    both_sql_few = _eval_adapter(both_dir, "sql", "few", dev_sql, a.k, a.batch, "bonus-both-sql-few", resume=resume)

    # 4. Export Q4_K_M without --no-template-kwargs (enable_thinking default vs disabled)
    banner("Bonus 4 · GGUF Q4_K_M with --no-template-kwargs")
    nothink_file = ROOT / "results" / "bonus-export-nothink.json"
    q4_path = ROOT / "out" / "n21-Q4_K_M.gguf"
    if resume and nothink_file.exists():
        nothink_res = json.loads(nothink_file.read_text(encoding="utf-8"))
    elif q4_path.exists():
        import labkit.prompts as P
        orig_chat_kwargs = P.chat_kwargs
        P.chat_kwargs = lambda: {}
        try:
            tools = export.llama_tools()
            if not tools["server"]:
                tools.update(export.fetch_binaries())
            gpu = 99 if platform.system() == "Darwin" or os.environ.get("N21_GPU_LAYERS") else 0
            slice_dev = dev_tool[: a.export_limit]
            with export.Server(tools["server"], q4_path, port=a.port, gpu_layers=int(os.environ.get("N21_GPU_LAYERS", gpu))) as srv:
                be = ServerBackend(srv.url, label=f"{q4_path.name} (no-template-kwargs)")
                nothink_res = evaluate.run(be, slice_dev, "tool", mode="zero", k=a.k, label="live")
            nothink_res["name"] = "n21-Q4_K_M.gguf (no-template-kwargs)"
            nothink_res["template_kwargs_sent"] = False
            _save_bonus(nothink_res, "bonus-export-nothink")
        finally:
            P.chat_kwargs = orig_chat_kwargs
    else:
        nothink_res = {"skipped": True, "reason": "out/n21-Q4_K_M.gguf not found; run step 4 first"}

    summary = {
        "micro_sweep": sweep_rows,
        "qv_vs_all_linear": {
            "all_linear": {"r": 16, "trainable_params": base_meta["trainable_params"],
                           "pass1": base_ad["pass1"], "pass_k": base_ad["pass_k"],
                           "tokens_per_solved": base_ad["tokens_per_solved"]},
            "qv_only": {"r": r_qv, "trainable_params": qv_meta["trainable_params"],
                        "pass1": qv_ev["pass1"], "pass_k": qv_ev["pass_k"],
                        "tokens_per_solved": qv_ev["tokens_per_solved"]},
        },
        "both_contracts": {
            "train_rows": both_meta["dataset"]["rows"],
            "tool_zero": {"pass1": both_tool["pass1"], "pass_k": both_tool["pass_k"],
                          "tokens_per_solved": both_tool["tokens_per_solved"]},
            "sql_zero": {"pass1": both_sql_zero["pass1"], "pass_k": both_sql_zero["pass_k"],
                         "tokens_per_solved": both_sql_zero["tokens_per_solved"]},
            "sql_few": {"pass1": both_sql_few["pass1"], "pass_k": both_sql_few["pass_k"],
                        "tokens_per_solved": both_sql_few["tokens_per_solved"]},
        },
        "export_no_template_kwargs": {
            k: nothink_res.get(k) for k in ("name", "pass1", "pass_k", "format", "tokens_per_solved", "prompt_tokens_per_call")
        },
    }
    (ROOT / "results" / "bonus_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Bonus Summary",
        "",
        "## 1. Micro-sweep (rank x lr)",
        "| config | r | lr | params | train min | pass^1 | pass^k | tok/solved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sweep_rows:
        md.append(f"| {row['tag']} | {row['r']} | {row['lr']:.0e} | {row['trainable_params']:,} | "
                  f"{row['train_min']} | {row['pass1']:.2f} | {row['pass_k']:.2f} | {row['tokens_per_solved'] or '—'} |")
    md += [
        "",
        "## 2. q_proj,v_proj vs all-linear",
        f"- all-linear (r=16, {base_meta['trainable_params']:,} params): pass^1={base_ad['pass1']:.2f}, pass^k={base_ad['pass_k']:.2f}",
        f"- q_proj,v_proj (r={r_qv}, {qv_meta['trainable_params']:,} params): pass^1={qv_ev['pass1']:.2f}, pass^k={qv_ev['pass_k']:.2f}",
        "",
        "## 3. Train both contracts (tool + sql)",
        f"- rows={both_meta['dataset']['rows']} · tool_zero pass^k={both_tool['pass_k']:.2f} · "
        f"sql_zero pass^k={both_sql_zero['pass_k']:.2f} · sql_few pass^k={both_sql_few['pass_k']:.2f}",
        "",
        "## 4. Export Q4_K_M (--no-template-kwargs)",
        f"- {summary['export_no_template_kwargs']}",
    ]
    (ROOT / "results" / "bonus_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
