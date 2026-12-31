#!/usr/bin/env python3
"""
Export Unified LLMOps Telemetry JSON (`results/llmops_dashboard_payload.json`).

Aggregates Phase 1 (Baseline SLMs), Phase 2 (QLoRA Fine-Tuning & Perplexity),
and Phase 3 (Post-FT Leaderboard + 5 Ablation Studies) into a single clean JSON
contract ready to be consumed directly by the team's FastAPI backend & React
LLMOps Monitoring Dashboard.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def read_csv_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: List[Dict[str, Any]] = []
    for r in rows:
        parsed: Dict[str, Any] = {}
        for k, v in r.items():
            if v is None:
                parsed[k] = None
                continue
            try:
                if "." in v or "e" in v.lower():
                    parsed[k] = float(v)
                else:
                    parsed[k] = int(v)
            except ValueError:
                parsed[k] = v
        out.append(parsed)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res_dir = repo_root / "results"
    p1 = res_dir / "01_first_benchmark"
    p2 = res_dir / "02_qlora_finetuning"
    p3 = res_dir / "03_post_ft_and_ablations"

    payload = {
        "project": "Forge — Efficient SLMs for Software Engineering, Testing & DevOps",
        "production_model": {
            "name": "Forge-Qwen2.5-Coder-3B",
            "base_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "peft_method": "4-bit NF4 Double-Quant QLoRA (r=16, alpha=32, Step 200 Best)",
            "local_runtime": "Ollama (GGUF Q8_0, 3.06 GB)",
            "forge_6_task_score_pct": 50.31,
            "relative_improvement_over_base_pct": 40.85,
            "output_token_reduction_pct": 55.28,
            "latency_reduction_pct": 56.52,
            "energy_reduction_pct": 56.42,
            "hallucination_reduction_pct": 69.22,
            "multi_agent_fix_pass_at_1_pct": 66.67,
        },
        "phase1_baseline_benchmark": {
            "manifest": json.loads((p1 / "metadata" / "experiment_manifest.json").read_text(encoding="utf-8")),
            "leaderboard": read_csv_records(p1 / "tables" / "01_overall_benchmark_leaderboard.csv"),
            "per_task_matrix": read_csv_records(p1 / "tables" / "02_per_task_score_matrix.csv"),
            "hardware_efficiency": read_csv_records(p1 / "tables" / "05_hardware_efficiency_and_cost.csv"),
        },
        "phase2_qlora_finetuning": {
            "manifest": json.loads((p2 / "metadata" / "finetuning_manifest.json").read_text(encoding="utf-8")),
            "validation_checkpoints": read_csv_records(p2 / "tables" / "02_validation_checkpoints.csv"),
            "per_task_perplexity": read_csv_records(p2 / "tables" / "03_per_task_perplexity_before_vs_after.csv"),
            "peft_summary": read_csv_records(p2 / "tables" / "04_peft_efficiency_and_hardware_summary.csv"),
        },
        "phase3_post_ft_and_ablations": {
            "manifest": json.loads((p3 / "metadata" / "phase3_manifest.json").read_text(encoding="utf-8")),
            "base_vs_finetuned_leaderboard": read_csv_records(p3 / "tables" / "01_base_vs_finetuned_leaderboard.csv"),
            "per_task_base_vs_finetuned": read_csv_records(p3 / "tables" / "02_per_task_base_vs_finetuned.csv"),
            "ablation_quantization": read_csv_records(p3 / "tables" / "03_ablation_quantization_fp16_int8_int4.csv"),
            "ablation_prompt_optimization": read_csv_records(p3 / "tables" / "04_ablation_prompt_optimization.csv"),
            "ablation_context_compression": read_csv_records(p3 / "tables" / "05_ablation_context_compression.csv"),
            "ablation_systems_kv_batching": read_csv_records(p3 / "tables" / "06_ablation_kv_cache_attention_batching.csv"),
            "ablation_single_vs_multi_agent": read_csv_records(p3 / "tables" / "07_ablation_single_vs_multi_agent.csv"),
        },
    }

    out_path = res_dir / "llmops_dashboard_payload.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Exported unified LLMOps dashboard JSON: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
