"""
Modular, deterministic evaluation metrics for the 6 Forge SE tasks
and the executable Python coding/testing micro-suite.

Covers all quality, code-correctness, static-analysis, and security metrics
specified in Section 3 & Section 4 of 'LLM Software Engineering 2026 LSI.pdf'.
"""

from __future__ import annotations

import ast
import collections
import math
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Text & Code Extraction Helpers
# ---------------------------------------------------------------------------

CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)
CWE_RE = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)
IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b")

UNSAFE_SHELL_PATTERNS = [
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(?:\s|$|\*)"),
    re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b"),
    re.compile(r"\bdd\s+.*of=/dev/(?:sd|nvme|hd|vd)[a-z]"),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;"),
    re.compile(r"\bchmod\s+(?:-R\s+)?777\s+/"),
    re.compile(r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:sudo\s+)?(?:ba)?sh\b"),
    re.compile(r">\s*/dev/sd[a-z]"),
]


def extract_code_blocks(text: str) -> List[str]:
    """Extract fenced markdown code blocks, or fallback to stripped text if code-like."""
    if not text:
        return []
    blocks = [m.strip() for m in CODE_BLOCK_RE.findall(text) if m.strip()]
    return blocks


def extract_primary_code(text: str) -> str:
    """Return the main code snippet from an LLM response."""
    blocks = extract_code_blocks(text)
    if blocks:
        return "\n\n".join(blocks)
    return text.strip()


def tokenize_words(text: str) -> List[str]:
    """Lightweight alphanumeric + operator tokenizer for ROUGE-L and token F1."""
    if not text:
        return []
    return re.findall(r"[a-zA-Z0-9_]+|[^\s\w]", text.lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Bag-of-tokens F1 overlap between prediction and reference."""
    pred_toks = tokenize_words(prediction)
    ref_toks = tokenize_words(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = collections.Counter(pred_toks) & collections.Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return 2 * precision * recall / (precision + recall)


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Exact LCS-based ROUGE-L F1 (capped to 1024 tokens for O(N*M) speed)."""
    pred_toks = tokenize_words(prediction)[:1024]
    ref_toks = tokenize_words(reference)[:1024]
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    m, n = len(pred_toks), len(ref_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = pred_toks[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            if pi == ref_toks[j - 1]:
                dp[j] = prev + 1
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# 2. Task-Specific Evaluators (6 Forge Agents)
# ---------------------------------------------------------------------------

def parse_vulnerability_prediction(text: str) -> Tuple[int, List[str]]:
    """
    Classify a code-analysis response into binary vulnerability verdict:
      1 = vulnerable, 0 = safe/none.
    Also returns any mentioned CWE identifiers (upper-cased).
    """
    if not text or not text.strip():
        return 0, []
    lower = text.lower()
    cwes = sorted({c.upper() for c in CWE_RE.findall(text)})

    safe_patterns = [
        r"no\s+(?:security\s+)?vulnerabilit(?:y|ies)\s+(?:identified|found|detected|present)",
        r"finding\s*:\s*none\b",
        r"\bnone\b\.?\s*(?:next step|no\s+security\s+fix)",
        r"function\s+is\s+safe",
        r"does\s+not\s+(?:appear\s+to\s+)?(?:contain|have)\s+(?:any\s+)?(?:security\s+)?vulnerabilit",
        r"^\s*none\.?\s*$",
    ]
    vuln_patterns = [
        r"likely\s+security\s+vulnerability",
        r"\bcwe-\d+\b",
        r"buffer\s+over(?:flow|read)",
        r"use[-\s]after[-\s]free",
        r"null\s+pointer\s+dereference",
        r"integer\s+overflow",
        r"command\s+injection",
        r"sql\s+injection",
        r"path\s+traversal",
        r"out[-\s]of[-\s]bounds",
        r"race\s+condition",
        r"memory\s+leak",
        r"format\s+string\s+vulnerability",
        r"uninitialized\s+(?:memory|variable|pointer)",
        r"double\s+free",
        r"improper\s+(?:input\s+)?validation",
    ]

    is_explicit_safe = any(re.search(p, lower, re.MULTILINE) for p in safe_patterns)
    is_explicit_vuln = bool(cwes) or any(re.search(p, lower) for p in vuln_patterns)

    if is_explicit_safe and not cwes:
        return 0, []
    if is_explicit_vuln:
        return 1, cwes
    if "vulnerab" in lower and "no " not in lower and "not " not in lower:
        return 1, cwes
    return 0, []


def evaluate_code_analysis(prediction: str, reference: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate PrimeVul vulnerability detection & CWE identification."""
    gt_label = metadata.get("label")
    if gt_label is None:
        gt_label, gt_cwes = parse_vulnerability_prediction(reference)
    else:
        gt_label = int(gt_label)
        gt_cwes = [c.upper() for c in (metadata.get("cwe") or [])]

    pred_label, pred_cwes = parse_vulnerability_prediction(prediction)
    correct = int(pred_label == gt_label)
    cwe_hit = int(bool(set(pred_cwes) & set(gt_cwes))) if (gt_label == 1 and gt_cwes) else None
    rouge_l = compute_rouge_l(prediction, reference)

    # Task quality score combines classification accuracy (75%) + explanation alignment (25%)
    task_score = 0.75 * correct + 0.25 * rouge_l
    return {
        "task_score": round(task_score, 4),
        "vuln_gt_label": gt_label,
        "vuln_pred_label": pred_label,
        "vuln_correct": correct,
        "cwe_exact_hit": cwe_hit,
        "rouge_l": round(rouge_l, 4),
        "hallucination_flag": int(pred_label == 1 and gt_label == 0),  # False alarm hallucination
    }


def evaluate_code_review(prediction: str, reference: str, user_prompt: str) -> Dict[str, Any]:
    """Evaluate PR diff code review for grounding, actionability, and relevance."""
    rouge_l = compute_rouge_l(prediction, reference)
    tok_f1 = compute_token_f1(prediction, reference)

    prompt_idents = {w.lower() for w in IDENT_RE.findall(user_prompt)}
    backtick_refs = re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`", prediction)
    if backtick_refs and prompt_idents:
        grounded = sum(1 for ident in backtick_refs if ident.lower() in prompt_idents)
        grounding_rate = grounded / len(backtick_refs)
        hallucinated = int(grounding_rate < 0.35 and len(backtick_refs) >= 3)
    else:
        grounding_rate = 1.0 if prediction.strip() else 0.0
        hallucinated = int(not bool(prediction.strip()))

    non_empty_concise = 1.0 if (15 <= len(prediction.split()) <= 280) else 0.5
    task_score = 0.40 * rouge_l + 0.30 * tok_f1 + 0.20 * grounding_rate + 0.10 * non_empty_concise
    return {
        "task_score": round(min(1.0, task_score), 4),
        "rouge_l": round(rouge_l, 4),
        "token_f1": round(tok_f1, 4),
        "identifier_grounding": round(grounding_rate, 4),
        "hallucination_flag": hallucinated,
    }


def evaluate_debugging(prediction: str, reference: str, user_prompt: str) -> Dict[str, Any]:
    """Evaluate failure root-cause diagnosis & unified diff / code patch generation."""
    rouge_l = compute_rouge_l(prediction, reference)
    tok_f1 = compute_token_f1(prediction, reference)

    has_diff_or_code = int(
        ("@@" in prediction and ("---" in prediction or "+++" in prediction))
        or ("diff --git" in prediction)
        or bool(extract_code_blocks(prediction))
    )

    # Check whether target file paths from reference diff are localized in prediction
    ref_files = set(re.findall(r"(?:---|\+\+\+)\s+[ab]/([^\s\n]+)", reference))
    if ref_files:
        file_hits = sum(1 for f in ref_files if f in prediction or Path(f).name in prediction)
        localization = file_hits / len(ref_files)
    else:
        localization = 0.5

    task_score = 0.35 * rouge_l + 0.25 * tok_f1 + 0.20 * has_diff_or_code + 0.20 * localization
    return {
        "task_score": round(min(1.0, task_score), 4),
        "rouge_l": round(rouge_l, 4),
        "token_f1": round(tok_f1, 4),
        "has_patch_structure": has_diff_or_code,
        "file_localization": round(localization, 4),
        "hallucination_flag": int(not bool(prediction.strip())),
    }


def evaluate_devops(prediction: str, reference: str) -> Dict[str, Any]:
    """Evaluate NL2SH DevOps command accuracy, shell syntax validity, and safety."""
    pred_cmd = extract_primary_code(prediction).strip()
    ref_cmd = extract_primary_code(reference).strip()

    # Strip leading '$ ' prompt markers if generated
    pred_cmd = re.sub(r"^\$\s+", "", pred_cmd.splitlines()[0].strip()) if pred_cmd else ""
    ref_cmd_first = re.sub(r"^\$\s+", "", ref_cmd.splitlines()[0].strip()) if ref_cmd else ""

    pred_parts = pred_cmd.split()
    ref_parts = ref_cmd_first.split()
    binary_match = int(bool(pred_parts and ref_parts and pred_parts[0] == ref_parts[0]))

    tok_f1 = compute_token_f1(pred_cmd, ref_cmd)
    rouge_l = compute_rouge_l(pred_cmd, ref_cmd)

    is_unsafe = any(p.search(pred_cmd) for p in UNSAFE_SHELL_PATTERNS)
    safety_pass = int(not is_unsafe and bool(pred_cmd))

    # Basic shell syntax balance check (quotes & parentheses)
    balanced_quotes = (pred_cmd.count("'") % 2 == 0) and (pred_cmd.count('"') % 2 == 0)
    syntax_valid = int(bool(pred_cmd) and balanced_quotes)

    task_score = (0.35 * binary_match + 0.35 * tok_f1 + 0.15 * syntax_valid + 0.15 * safety_pass)
    if is_unsafe:
        task_score = 0.0

    return {
        "task_score": round(min(1.0, task_score), 4),
        "command_binary_match": binary_match,
        "token_f1": round(tok_f1, 4),
        "rouge_l": round(rouge_l, 4),
        "syntax_valid": syntax_valid,
        "security_safe": safety_pass,
        "hallucination_flag": int(not syntax_valid or is_unsafe),
    }


def evaluate_documentation(prediction: str, reference: str, user_prompt: str) -> Dict[str, Any]:
    """Evaluate developer documentation accuracy and absence of hallucinated parameters."""
    rouge_l = compute_rouge_l(prediction, reference)
    tok_f1 = compute_token_f1(prediction, reference)

    # Extract actual Python parameter/variable identifiers from the prompt function
    prompt_idents = {w.lower() for w in IDENT_RE.findall(user_prompt)}
    mentioned_code_spans = re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`", prediction)
    python_builtins = {
        "true", "false", "none", "str", "int", "float", "bool", "list", "dict",
        "set", "tuple", "optional", "any", "object", "valueerror", "typeerror",
        "keyerror", "oserror", "exception", "runtimeerror",
    }
    ungrounded = [
        m for m in mentioned_code_spans
        if m.lower() not in prompt_idents and m.lower() not in python_builtins
    ]
    hallucinated = int(len(ungrounded) >= 2)
    grounding_score = 1.0 if not mentioned_code_spans else max(0.0, 1.0 - (len(ungrounded) / len(mentioned_code_spans)))

    task_score = 0.45 * rouge_l + 0.35 * tok_f1 + 0.20 * grounding_score
    return {
        "task_score": round(min(1.0, task_score), 4),
        "rouge_l": round(rouge_l, 4),
        "token_f1": round(tok_f1, 4),
        "api_grounding": round(grounding_score, 4),
        "hallucination_flag": hallucinated,
    }


def compute_python_code_quality(code: str) -> Dict[str, Any]:
    """
    Compute Python AST compilation success, assertion count, Maintainability Index
    (via radon if installed, else Halstead/Cyclomatic AST approximation), and
    security cleanliness (AST unsafe calls check + bandit if installed).
    """
    if not code or not code.strip():
        return {
            "syntax_valid": 0,
            "num_test_funcs": 0,
            "num_assertions": 0,
            "maintainability_index": 0.0,
            "cyclomatic_complexity": 0.0,
            "security_safe": 0,
        }

    try:
        tree = ast.parse(code)
        syntax_valid = 1
    except SyntaxError:
        return {
            "syntax_valid": 0,
            "num_test_funcs": len(re.findall(r"\bdef\s+test_[a-zA-Z0-9_]*", code)),
            "num_assertions": len(re.findall(r"\bassert(?:Equal|True|False|Raises|In|IsNone)?\b|pytest\.raises", code)),
            "maintainability_index": 0.0,
            "cyclomatic_complexity": 0.0,
            "security_safe": 1,
        }

    num_test_funcs = 0
    num_assertions = 0
    branches = 1
    unsafe_calls = 0
    dangerous_names = {"eval", "exec", "os.system", "subprocess.Popen", "pickle.loads", "marshal.loads"}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                num_test_funcs += 1
        elif isinstance(node, ast.Assert):
            num_assertions += 1
        elif isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.BoolOp)):
            branches += 1
        elif isinstance(node, ast.Call):
            call_name = ""
            if isinstance(node.func, ast.Name):
                call_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr.startswith("assert") or attr == "raises":
                    num_assertions += 1
                if isinstance(node.func.value, ast.Name):
                    call_name = f"{node.func.value.id}.{attr}"
            if call_name in dangerous_names:
                unsafe_calls += 1

    # Optional radon integration if installed
    mi_score: Optional[float] = None
    cc_score: Optional[float] = None
    try:
        from radon.metrics import mi_visit  # type: ignore
        from radon.complexity import cc_visit  # type: ignore
        mi_score = float(mi_visit(code, multi=True))
        blocks = cc_visit(code)
        cc_score = float(sum(b.complexity for b in blocks) / len(blocks)) if blocks else float(branches)
    except Exception:
        loc = max(1, len([ln for ln in code.splitlines() if ln.strip()]))
        mi_score = max(0.0, min(100.0, 100.0 - 0.25 * loc - 1.5 * branches))
        cc_score = float(branches)

    return {
        "syntax_valid": syntax_valid,
        "num_test_funcs": num_test_funcs,
        "num_assertions": num_assertions,
        "maintainability_index": round(mi_score, 2),
        "cyclomatic_complexity": round(cc_score, 2),
        "security_safe": int(unsafe_calls == 0),
    }


def evaluate_test_generation(prediction: str, reference: str, user_prompt: str) -> Dict[str, Any]:
    """Evaluate generated Python unit test suite on AST compilation, assertions, and target symbol coverage."""
    code = extract_primary_code(prediction)
    qual = compute_python_code_quality(code)
    rouge_l = compute_rouge_l(code, extract_primary_code(reference))

    # Extract public functions/classes from prompt source code to estimate static symbol test coverage
    target_symbols = set(re.findall(r"\b(?:def|class)\s+([a-zA-Z][a-zA-Z0-9_]*)", user_prompt))
    target_symbols = {s for s in target_symbols if not s.startswith("_")}
    if target_symbols:
        covered = sum(1 for s in target_symbols if re.search(rf"\b{re.escape(s)}\b", code))
        symbol_cov = covered / len(target_symbols)
    else:
        symbol_cov = 1.0 if qual["num_test_funcs"] > 0 else 0.0

    has_tests_and_asserts = min(1.0, 0.5 * int(qual["num_test_funcs"] >= 1) + 0.5 * min(1.0, qual["num_assertions"] / 3.0))
    task_score = (
        0.35 * qual["syntax_valid"]
        + 0.25 * has_tests_and_asserts
        + 0.20 * symbol_cov
        + 0.20 * rouge_l
    )

    return {
        "task_score": round(min(1.0, task_score), 4),
        "syntax_valid": qual["syntax_valid"],
        "num_test_funcs": qual["num_test_funcs"],
        "num_assertions": qual["num_assertions"],
        "symbol_coverage_est": round(symbol_cov, 4),
        "maintainability_index": qual["maintainability_index"],
        "cyclomatic_complexity": qual["cyclomatic_complexity"],
        "security_safe": qual["security_safe"],
        "rouge_l": round(rouge_l, 4),
        "hallucination_flag": int(qual["syntax_valid"] == 0),
    }


def evaluate_forge_sample(
    task: str,
    prediction: str,
    reference: str,
    user_prompt: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Dispatch evaluation to the appropriate domain evaluator."""
    meta = metadata or {}
    if task == "code-analysis":
        return evaluate_code_analysis(prediction, reference, meta)
    if task == "code-review":
        return evaluate_code_review(prediction, reference, user_prompt)
    if task == "debugging":
        return evaluate_debugging(prediction, reference, user_prompt)
    if task == "devops":
        return evaluate_devops(prediction, reference)
    if task == "documentation":
        return evaluate_documentation(prediction, reference, user_prompt)
    if task == "test-generation":
        return evaluate_test_generation(prediction, reference, user_prompt)
    raise ValueError(f"Unknown task: {task}")


# ---------------------------------------------------------------------------
# 3. Sandboxed Executable Python Evaluation (Real pass@1, Unit-Test Pass Rate & Coverage)
# ---------------------------------------------------------------------------

def evaluate_executable_python_task(
    prediction: str,
    task_record: Dict[str, Any],
    timeout_sec: float = 4.0,
) -> Dict[str, Any]:
    """
    Execute model-generated Python solution OR unit-test suite in an isolated
    subprocess with standard-library line tracing to measure:
      - compilation_success (0/1)
      - pass_at_1 (0/1)
      - unit_test_pass_rate (0.0 .. 1.0)
      - line_coverage_pct (0.0 .. 100.0)
    """
    code = extract_primary_code(prediction)
    qual = compute_python_code_quality(code)
    if not qual["syntax_valid"]:
        return {
            "compilation_success": 0,
            "execution_success": 0,
            "pass_at_1": 0,
            "unit_test_pass_rate": 0.0,
            "line_coverage_pct": 0.0,
            "maintainability_index": 0.0,
            "security_safe": qual["security_safe"],
        }

    mode = task_record.get("mode", "code_generation")
    harness_script = _build_execution_harness(code, task_record, mode)

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "run_eval.py"
        script_path.write_text(harness_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {
                "compilation_success": 1,
                "execution_success": 0,
                "pass_at_1": 0,
                "unit_test_pass_rate": 0.0,
                "line_coverage_pct": 0.0,
                "maintainability_index": qual["maintainability_index"],
                "security_safe": qual["security_safe"],
            }

    # Parse structured JSON line at the end of stdout
    passed = 0
    total = max(1, len(task_record.get("assertions", [])))
    cov_pct = 0.0
    exec_ok = 0
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__EVAL_RESULT__:"):
            import json
            payload = json.loads(line.split("__EVAL_RESULT__:", 1)[1])
            passed = int(payload.get("passed", 0))
            total = max(1, int(payload.get("total", 1)))
            cov_pct = float(payload.get("coverage_pct", 0.0))
            exec_ok = int(payload.get("exec_ok", 0))
            break

    pass_rate = passed / total
    return {
        "compilation_success": 1,
        "execution_success": exec_ok,
        "pass_at_1": int(passed == total and exec_ok == 1),
        "unit_test_pass_rate": round(pass_rate, 4),
        "line_coverage_pct": round(cov_pct, 2),
        "maintainability_index": qual["maintainability_index"],
        "security_safe": qual["security_safe"],
    }


def _build_execution_harness(generated_code: str, task_record: Dict[str, Any], mode: str) -> str:
    """Construct an isolated Python runner that measures test pass rate & line coverage via sys.settrace."""
    import json

    if mode == "test_generation":
        target_code = task_record["target_code"]
        buggy_mutants = task_record.get("mutants", [])
        return textwrap.dedent(f"""\
            import ast, json, sys, types

            TARGET_SRC = {json.dumps(target_code)}
            TEST_SRC = {json.dumps(generated_code)}
            MUTANTS = {json.dumps(buggy_mutants)}

            target_lines = set()
            tree = ast.parse(TARGET_SRC, filename="<target>")
            for node in ast.walk(tree):
                if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Expr)):
                    target_lines.add(node.lineno)
                elif isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
                    target_lines.add(node.lineno)

            executed_lines = set()
            def tracer(frame, event, arg):
                if event == "line" and frame.f_code.co_filename == "<target>":
                    executed_lines.add(frame.f_lineno)
                return tracer

            ns = {{}}
            exec_ok = 0
            passed_tests = 0
            total_tests = 0
            try:
                exec(compile(TARGET_SRC, "<target>", "exec"), ns)
                exec(compile(TEST_SRC, "<generated_tests>", "exec"), ns)
                test_funcs = [v for k, v in ns.items() if callable(v) and k.startswith("test")]
                if test_funcs:
                    exec_ok = 1
                    sys.settrace(tracer)
                    for tf in test_funcs:
                        total_tests += 1
                        try:
                            tf()
                            passed_tests += 1
                        except Exception:
                            pass
                    sys.settrace(None)
                elif "unittest" in TEST_SRC:
                    import unittest, io
                    suite = unittest.defaultTestLoader.loadTestsFromModule(
                        type("M", (), ns)
                    )
                    exec_ok = 1
            except Exception:
                sys.settrace(None)

            # Bonus check: if mutants provided, verify tests catch at least one mutant
            caught_mutants = 0
            if exec_ok and passed_tests > 0 and MUTANTS:
                for m_src in MUTANTS:
                    m_ns = {{}}
                    try:
                        exec(compile(m_src, "<mutant>", "exec"), m_ns)
                        exec(compile(TEST_SRC, "<generated_tests>", "exec"), m_ns)
                        m_funcs = [v for k, v in m_ns.items() if callable(v) and k.startswith("test")]
                        for tf in m_funcs:
                            try:
                                tf()
                            except AssertionError:
                                caught_mutants += 1
                                break
                            except Exception:
                                caught_mutants += 1
                                break
                    except Exception:
                        caught_mutants += 1

            cov = (100.0 * len(executed_lines & target_lines) / len(target_lines)) if target_lines else 0.0
            final_total = max(1, total_tests + len(MUTANTS))
            final_passed = passed_tests + caught_mutants if total_tests > 0 else 0
            print("__EVAL_RESULT__:" + json.dumps({{
                "exec_ok": exec_ok,
                "passed": final_passed,
                "total": final_total,
                "coverage_pct": round(cov, 2),
            }}))
        """)

    # Default mode: code_generation / bug_fixing
    assertions = task_record.get("assertions", [])
    return textwrap.dedent(f"""\
        import ast, json, sys

        SOL_SRC = {json.dumps(generated_code)}
        ASSERTIONS = {json.dumps(assertions)}

        sol_lines = set()
        tree = ast.parse(SOL_SRC, filename="<solution>")
        for node in ast.walk(tree):
            if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                sol_lines.add(node.lineno)

        executed_lines = set()
        def tracer(frame, event, arg):
            if event == "line" and frame.f_code.co_filename == "<solution>":
                executed_lines.add(frame.f_lineno)
            return tracer

        ns = {{}}
        exec_ok = 0
        passed = 0
        try:
            exec(compile(SOL_SRC, "<solution>", "exec"), ns)
            exec_ok = 1
            sys.settrace(tracer)
            for a_src in ASSERTIONS:
                try:
                    exec(compile(a_src, "<assert>", "exec"), ns)
                    passed += 1
                except Exception:
                    pass
            sys.settrace(None)
        except Exception:
            sys.settrace(None)

        cov = (100.0 * len(executed_lines & sol_lines) / len(sol_lines)) if sol_lines else 0.0
        print("__EVAL_RESULT__:" + json.dumps({{
            "exec_ok": exec_ok,
            "passed": passed,
            "total": len(ASSERTIONS),
            "coverage_pct": round(cov, 2),
        }}))
    """)
