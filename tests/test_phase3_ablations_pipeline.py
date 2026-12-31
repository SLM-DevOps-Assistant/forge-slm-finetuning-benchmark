"""
Automated Unit & End-to-End Aggregation Simulation Tests for Phase 3
Post-Fine-Tuning Evaluation & 5-Axis Ablation Studies.
"""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.validate_notebook import validate_notebook
from src.optimization.token_optimizer import compress_code_context, get_prompt_variant


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPhase3AblationsPipeline(unittest.TestCase):
    def test_01_token_optimizer_and_context_compressor(self) -> None:
        raw_code = (
            "# Copyright 2024 Example Corp. Licensed under the Apache License 2.0\n"
            "# Extra decorative comment line 1\n"
            "# Extra decorative comment line 2\n\n\n\n"
            + ("def compute_metric(x: int) -> int:\n    # inner comment\n    return x * 2\n" * 25)
        )
        compressed, stats = compress_code_context(raw_code, "documentation", max_chars=900)
        self.assertNotIn("Copyright", compressed)
        self.assertIn("def compute_metric", compressed)
        self.assertGreater(stats["char_reduction_pct"], 25.0)

        p_std = get_prompt_variant("devops", "orig", "standard_verbose")
        p_opt = get_prompt_variant("devops", "orig", "token_optimized_compact")
        self.assertGreater(len(p_std), len(p_opt))

    def test_02_phase3_bundle_zip_completeness(self) -> None:
        zip_p = REPO_ROOT / "data" / "kaggle_upload" / "se_slm_phase3_eval_bundle.zip"
        self.assertTrue(zip_p.exists())
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = set(zf.namelist())

        required = {
            "se_benchmark_v1.jsonl",
            "se_executable_eval_v1.jsonl",
            "se_composite_agentic_eval_v1.jsonl",
            "lora_adapter/adapter_config.json",
            "lora_adapter/adapter_model.safetensors",
            "phase1_baseline/01_overall_benchmark_leaderboard.csv",
            "phase1_baseline/03_per_task_detailed_metrics.csv",
        }
        self.assertTrue(required.issubset(names), f"Missing files in Phase 3 zip: {required - names}")

    def test_03_phase3_notebook_ast_and_structure(self) -> None:
        nb_p = REPO_ROOT / "notebooks" / "03_post_ft_ablations_and_quantization.ipynb"
        validate_notebook(nb_p)

    def test_04_simulate_phase3_all_7_tables_and_evaluators(self) -> None:
        """
        Execute Cell 3 (evaluators + optimizer + composite splitter) and Cell 8
        (all 7 ablation tables CSV + Markdown generation) in an isolated temp dir
        using real Phase 1 CSVs and benchmark JSONLs to prove zero runtime bugs.
        """
        nb_p = REPO_ROOT / "notebooks" / "03_post_ft_ablations_and_quantization.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        code_cells = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

        forge_samples = [
            json.loads(l)
            for l in (REPO_ROOT / "data" / "benchmark" / "se_benchmark_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        exec_samples = [
            json.loads(l)
            for l in (REPO_ROOT / "data" / "benchmark" / "se_executable_eval_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        comp_samples = [
            json.loads(l)
            for l in (REPO_ROOT / "data" / "benchmark" / "se_composite_agentic_eval_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tables_dir = tmp_dir / "tables"
            tables_dir.mkdir(parents=True, exist_ok=True)

            ns = {
                "__name__": "__p3_sim__",
                "ast": __import__("ast"),
                "collections": __import__("collections"),
                "math": __import__("math"),
                "re": __import__("re"),
                "subprocess": __import__("subprocess"),
                "sys": __import__("sys"),
                "tempfile": tempfile,
                "textwrap": __import__("textwrap"),
                "Path": Path,
                "Any": object,
                "Dict": dict,
                "List": list,
                "Optional": object,
                "Tuple": tuple,
                "np": np,
                "pd": pd,
                "TASKS_ORDER": ["code-analysis", "code-review", "debugging", "devops", "documentation", "test-generation"],
                "TABLES_DIR": tables_dir,
                "ASSETS": {
                    "p1_overall_csv": REPO_ROOT / "results" / "01_first_benchmark" / "tables" / "01_overall_benchmark_leaderboard.csv",
                    "p1_per_task_csv": REPO_ROOT / "results" / "01_first_benchmark" / "tables" / "03_per_task_detailed_metrics.csv",
                },
            }

            exec(compile(code_cells["03-evaluators-and-optimizer"], "<p3_cell03>", "exec"), ns)

            # Test composite scenario verifier on comp_001
            sc0 = comp_samples[0]
            mono_resp = (
                "Bug: SQL injection.\n```python\nimport re\ndef sanitize_column_name(col: str) -> str:\n"
                "    c = col.strip()\n"
                "    if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]{0,63}$', c):\n"
                "        raise ValueError('bad')\n"
                "    return c\n```\n"
                "```python\ndef test_valid():\n    assert sanitize_column_name(' user_id ') == 'user_id'\n```"
            )
            sol_c, tst_c = ns["split_monolithic_solution_and_tests"](mono_resp)
            v_res = ns["verify_composite_scenario"](sol_c, tst_c, sc0)
            self.assertEqual(v_res["fix_pass_at_1"], 1)
            self.assertEqual(v_res["gen_tests_pass_rate"], 1.0)

            # Build mock Study 1..5 results & execute Cell 8 (all 7 tables)
            ft_forge = []
            for s in forge_samples:
                q = ns["evaluate_forge_sample"](s["task"], s["reference_response"], s["reference_response"], s["user_prompt"], s.get("metadata"))
                ft_forge.append({
                    "benchmark_id": s["benchmark_id"],
                    "task": s["task"],
                    "input_tokens": 310,
                    "output_tokens": 85,
                    "latency_s": 4.1,
                    "ttft_ms": 180.0,
                    "tokens_per_sec": 22.0,
                    "peak_vram_mb": 6350.0,
                    "energy_joules": 250.0,
                    "cost_usd": 0.0004,
                    **q,
                })
            ft_exec = [
                {
                    "exec_id": e["exec_id"],
                    "mode": e["mode"],
                    "input_tokens": 140,
                    "output_tokens": 90,
                    "latency_s": 3.8,
                    "ttft_ms": 95.0,
                    "tokens_per_sec": 23.5,
                    "peak_vram_mb": 6200.0,
                    "energy_joules": 210.0,
                    "cost_usd": 0.00037,
                    "compilation_success": 1,
                    "execution_success": 1,
                    "pass_at_1": 1,
                    "unit_test_pass_rate": 1.0,
                    "line_coverage_pct": 88.0,
                    "maintainability_index": 79.0,
                    "security_safe": 1,
                }
                for e in exec_samples
            ]

            ns["FT_FP16_FORGE"] = ft_forge
            ns["FT_FP16_EXEC"] = ft_exec
            ns["FT_FP16_INFO"] = {
                "weights_vram_mb": 5886.0,
                "systems_microbench": {
                    "sdpa_kv_off": {"mean_tps": 6.2, "mean_ttft_ms": 190.0, "mean_latency_s": 14.5, "peak_vram_mb": 6100.0},
                    "eager_kv_on": {"mean_tps": 18.4, "mean_ttft_ms": 210.0, "mean_latency_s": 5.1, "peak_vram_mb": 6450.0},
                    "sdpa_kv_on": {"mean_tps": 22.1, "mean_ttft_ms": 175.0, "mean_latency_s": 4.3, "peak_vram_mb": 6200.0},
                    "batch_scaling": {
                        "1": {"system_throughput_tok_s": 22.1, "wall_time_s": 65.0, "peak_vram_mb": 6200.0},
                        "4": {"system_throughput_tok_s": 68.5, "wall_time_s": 21.0, "peak_vram_mb": 6900.0},
                        "8": {"system_throughput_tok_s": 112.4, "wall_time_s": 12.8, "peak_vram_mb": 7850.0},
                    },
                },
            }
            sub60 = []
            for t_name in ns["TASKS_ORDER"]:
                sub60.extend([r for r in ft_forge if r["task"] == t_name][:10])
            ns["QUANT_RESULTS"] = {
                "FP16": {"weights_vram_mb": 5886.0, "backend": "FP16 (sdpa)", "forge_rows": sub60, "exec_rows": ft_exec},
                "INT8": {"weights_vram_mb": 3320.0, "backend": "INT8", "forge_rows": sub60, "exec_rows": ft_exec},
                "INT4": {"weights_vram_mb": 2140.0, "backend": "INT4 NF4", "forge_rows": sub60, "exec_rows": ft_exec},
            }
            ns["PROMPT_ABLATION"] = {
                "standard_verbose": sub60,
                "forge_domain_aligned": sub60,
                "token_optimized_compact": sub60,
            }
            ns["FULL_CTX_ROWS"] = sub60
            ns["REDUCED_CTX_ROWS"] = sub60
            mock_ag = [{
                "comp_id": "comp_001",
                "composite_workflow_score": 0.9,
                "fix_pass_at_1": 1,
                "fix_assertion_rate": 1.0,
                "gen_tests_pass_rate": 1.0,
                "line_coverage_pct": 85.0,
                "total_input_tokens": 250,
                "total_output_tokens": 180,
                "total_latency_s": 6.5,
                "total_energy_j": 350.0,
            }]
            ns["AGENTIC_STUDY"] = {"single_agent": mock_ag, "multi_agent": mock_ag}

            exec(compile(code_cells["08-aggregate-tables"], "<p3_cell08>", "exec"), ns)

            csv_files = list(tables_dir.glob("*.csv"))
            md_files = list(tables_dir.glob("*.md"))
            self.assertEqual(len(csv_files), 7)
            self.assertEqual(len(md_files), 7)


if __name__ == "__main__":
    unittest.main()
