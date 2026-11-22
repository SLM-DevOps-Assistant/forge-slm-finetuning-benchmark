"""
Automated Verification Suite for Phase 2 QLoRA Fine-Tuning Pipeline.

Verifies:
  1. `se_train_v3_balanced.jsonl` & `se_val_v3_stratified.jsonl` integrity and 50/50 PrimeVul balance.
  2. Cryptographic 0% prompt leakage between train-v3, val-v3, and Phase 1 `se_benchmark_v1.jsonl`.
  3. Completeness of `se_slm_finetuning_v3_bundle.zip`.
  4. Full AST & cross-cell compilation of `notebooks/02_qlora_finetuning_qwen3b.ipynb`.
  5. Ollama `Modelfile` structure & stop tokens.
"""

from __future__ import annotations

import json
import unittest
import zipfile
from pathlib import Path

from scripts.build_finetuning_dataset import prompt_fingerprint
from scripts.validate_notebook import validate_notebook


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPhase2FinetuningPipeline(unittest.TestCase):
    def test_01_train_and_val_v3_integrity_and_balance(self) -> None:
        tr_p = REPO_ROOT / "data" / "finetuning" / "se_train_v3_balanced.jsonl"
        val_p = REPO_ROOT / "data" / "finetuning" / "se_val_v3_stratified.jsonl"
        man_p = REPO_ROOT / "data" / "finetuning" / "finetuning_manifest.json"

        self.assertTrue(tr_p.exists())
        self.assertTrue(val_p.exists())
        self.assertTrue(man_p.exists())

        tr_rows = [json.loads(l) for l in tr_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()]

        self.assertEqual(len(tr_rows), 14728)
        self.assertEqual(len(val_rows), 240)

        ca_tr = [r for r in tr_rows if r["task"] == "code-analysis"]
        self.assertEqual(len(ca_tr), 2540)
        ca_vuln = sum(1 for r in ca_tr if r["label"] == 1)
        self.assertEqual(ca_vuln, 1270, "code-analysis training split must be 50/50 balanced (1270/1270)")

    def test_02_zero_leakage_against_phase1_benchmark(self) -> None:
        bench_p = REPO_ROOT / "data" / "benchmark" / "se_benchmark_v1.jsonl"
        tr_p = REPO_ROOT / "data" / "finetuning" / "se_train_v3_balanced.jsonl"
        val_p = REPO_ROOT / "data" / "finetuning" / "se_val_v3_stratified.jsonl"

        bench_fps = {
            prompt_fingerprint(json.loads(l)["user_prompt"])
            for l in bench_p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        tr_fps = {
            prompt_fingerprint(json.loads(l)["messages"][1]["content"])
            for l in tr_p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        val_fps = {
            prompt_fingerprint(json.loads(l)["messages"][1]["content"])
            for l in val_p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }

        self.assertEqual(len(bench_fps & tr_fps), 0, "Train split leaked into Phase 1 benchmark!")
        self.assertEqual(len(bench_fps & val_fps), 0, "Validation split leaked into Phase 1 benchmark!")
        self.assertEqual(len(tr_fps & val_fps), 0, "Train split leaked into Validation split!")

    def test_03_kaggle_finetuning_zip_bundle(self) -> None:
        zip_p = REPO_ROOT / "data" / "kaggle_upload" / "se_slm_finetuning_v3_bundle.zip"
        self.assertTrue(zip_p.exists())
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = set(zf.namelist())
        self.assertEqual(
            names,
            {"se_train_v3_balanced.jsonl", "se_val_v3_stratified.jsonl", "finetuning_manifest.json"},
        )

    def test_04_phase2_notebook_ast_validation(self) -> None:
        nb_p = REPO_ROOT / "notebooks" / "02_qlora_finetuning_qwen3b.ipynb"
        validate_notebook(nb_p)

    def test_05_ollama_modelfile_validity(self) -> None:
        mf = (REPO_ROOT / "deployment" / "Modelfile").read_text(encoding="utf-8")
        self.assertIn("FROM ./forge-qwen2.5-coder-3b", mf)
        self.assertIn("<|im_start|>", mf)
        self.assertIn("<|im_end|>", mf)


if __name__ == "__main__":
    unittest.main()
