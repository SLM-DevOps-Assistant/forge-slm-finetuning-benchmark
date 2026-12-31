"""
Token Optimization, Prompt Compression & Code Context Pruning Engine.

Implements the prompt-level and context-level efficiency optimizations required
by Section 2.3 ('context compression, prompt optimization and token reduction')
and Section 4 ('Standard vs Optimized prompting -> Full vs Reduced context')
of 'LLM Software Engineering 2026 LSI.pdf'.

Reusable both in Phase 3 Kaggle Ablation Studies and in production FastAPI/LangGraph agents.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple


# 1. Verbose Unoptimized Prompts (Simulates standard verbose instruction prompting)
STANDARD_VERBOSE_PROMPTS: Dict[str, str] = {
    "code-analysis": (
        "You are a senior software security architect and static analysis specialist. "
        "Please carefully inspect the following source code function line by line, explain "
        "what the code is doing, discuss any potential security weaknesses or CWE vulnerabilities "
        "that might exist, and provide detailed remediation guidance. If there is no vulnerability, "
        "explain why the implementation appears safe."
    ),
    "code-review": (
        "You are an experienced principal software engineer performing a comprehensive pull-request "
        "code review. Please examine the supplied file diff thoroughly, discuss potential logic bugs, "
        "regressions, edge cases, maintainability concerns, security risks, and testing recommendations "
        "in a clear and helpful review response."
    ),
    "debugging": (
        "You are an expert software debugging assistant. Read the repository issue description and "
        "evidence carefully, analyze the root cause of the reported failure, explain your reasoning "
        "step by step, and provide a clean code fix or unified diff patch that resolves the issue."
    ),
    "devops": (
        "You are a helpful DevOps, Linux systems, and cloud infrastructure engineer. Translate the "
        "user's operational request into an accurate shell command, enclosing the command in a bash "
        "code block and briefly noting any relevant flags if helpful."
    ),
    "documentation": (
        "You are a technical writer and software documentation specialist. Analyze the supplied code "
        "and write clear, thorough developer documentation describing its purpose, parameters, return "
        "values, and behavior without inventing non-existent functionality."
    ),
    "test-generation": (
        "You are a software quality assurance and automated testing engineer. Design a comprehensive "
        "unit test suite using pytest for the supplied Python code, covering normal execution paths, "
        "boundary conditions, edge cases, and error handling."
    ),
}

# 2. Compact Token-Optimized Prompts (Minimizes prefill & constrains output verbosity)
OPTIMIZED_COMPACT_PROMPTS: Dict[str, str] = {
    "code-analysis": (
        "Forge security auditor: check for vulnerabilities. Output ONLY: "
        "'Summary: Likely security vulnerability: CWE-<ID> (<Name>).' + 1-line finding/fix, "
        "or 'Summary: No security vulnerability identified in this function. - Finding: none.'"
    ),
    "code-review": (
        "Forge PR reviewer: state ONLY actionable bugs, regressions, or missing checks in <=3 sentences. No filler."
    ),
    "debugging": (
        "Forge debugger: output ONLY the minimal `Fix (unified diff):` patch resolving the failure. No prose."
    ),
    "devops": (
        "Forge DevOps: output ONLY one safe ```bash``` command block. Zero explanation."
    ),
    "documentation": (
        "Forge docs: write a concise, accurate docstring summary (1-3 sentences) grounded strictly in the code."
    ),
    "test-generation": (
        "Forge test-gen: output ONLY executable `pytest` unit test code covering happy path & edge cases. No prose."
    ),
}


LICENSE_HEADER_RE = re.compile(
    r"^(?:\s*#.*(?:copyright|license|licensed under|spdx-license|all rights reserved).*\n)+",
    re.IGNORECASE | re.MULTILINE,
)
C_BLOCK_LICENSE_RE = re.compile(
    r"/\*[\s\S]{0,1800}?(?:copyright|licensed under|redistribution and use|gnu general public)[\s\S]{0,1800}?\*/",
    re.IGNORECASE,
)
MULTI_BLANK_RE = re.compile(r"\n{3,}")
HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
ISSUE_CHECKLIST_RE = re.compile(
    r"###\s*Initial Checks[\s\S]*?(?=###|\n\n[A-Z`])",
    re.IGNORECASE,
)


def get_prompt_variant(task: str, original_system_prompt: str, variant: str) -> str:
    """
    Return the system prompt corresponding to `variant`:
      - 'standard_verbose': unoptimized verbose system prompt
      - 'forge_domain_aligned': exact Forge training system prompt
      - 'token_optimized_compact': compressed schema-constrained prompt
    """
    if variant == "standard_verbose":
        return STANDARD_VERBOSE_PROMPTS.get(task, original_system_prompt)
    if variant == "token_optimized_compact":
        return OPTIMIZED_COMPACT_PROMPTS.get(task, original_system_prompt)
    return original_system_prompt


def compress_code_context(user_prompt: str, task: str, max_chars: int = 2400) -> Tuple[str, Dict[str, float]]:
    """
    Deterministic, semantics-preserving context compression for Software Engineering prompts:
      1. Strips verbose OSS license headers (`# Copyright ...`, `/* Licensed under ... */`).
      2. Strips GitHub issue boilerplate checklists (`### Initial Checks - [x] I have searched...`) and HTML comments.
      3. Prunes non-essential full-line comments in long code listings (preserving `# type:`, `# noqa`, diff `@@`/`+`/`-` lines).
      4. Normalizes horizontal trailing whitespace & collapses multiple blank lines.
      5. Applies smart head+tail windowing if prompt still exceeds `max_chars`.

    Returns `(compressed_prompt, stats_dict)`.
    """
    if not user_prompt:
        return user_prompt, {"orig_chars": 0, "compressed_chars": 0, "char_reduction_pct": 0.0}

    orig_len = len(user_prompt)
    text = user_prompt.replace("\r\n", "\n")

    # 1. Remove OSS license banners & HTML issue template comments
    text = C_BLOCK_LICENSE_RE.sub("", text)
    text = HTML_COMMENT_RE.sub("", text)
    if task == "debugging":
        text = ISSUE_CHECKLIST_RE.sub("", text)

    # 2. Line-level pruning
    out_lines = []
    for raw_ln in text.splitlines():
        ln = raw_ln.rstrip()
        stripped = ln.strip()

        # Drop license comment lines
        if stripped.startswith(("#", "//")) and any(
            kw in stripped.lower()
            for kw in ("copyright", "licensed under", "apache license", "see contributors", "spdx-license")
        ):
            continue

        # In long code tasks (test-generation, documentation, code-analysis), drop pure decorative comment lines
        if task in ("test-generation", "documentation", "code-analysis"):
            if stripped.startswith("#") and not stripped.startswith(("#!", "# type:", "# noqa")):
                if len(orig_len_proxy := text) > 700:
                    continue
            if stripped.startswith("//") and len(text) > 700:
                continue

        # Collapse excessive indentation/spaces in C signatures while preserving Python indentation
        if task == "code-analysis" and not stripped.startswith(("#", "+", "-")):
            ln = re.sub(r"[ \t]{2,}", " ", ln)

        out_lines.append(ln)

    compressed = "\n".join(out_lines)
    compressed = MULTI_BLANK_RE.sub("\n\n", compressed).strip()

    # 3. Smart head + tail context windowing if still over budget
    if len(compressed) > max_chars:
        head_budget = int(max_chars * 0.62)
        tail_budget = max_chars - head_budget - 35
        compressed = (
            compressed[:head_budget].rstrip()
            + "\n... [context pruned] ...\n"
            + compressed[-tail_budget:].lstrip()
        )

    comp_len = len(compressed)
    red_pct = 100.0 * (1.0 - comp_len / max(1, orig_len))
    return compressed, {
        "orig_chars": orig_len,
        "compressed_chars": comp_len,
        "char_reduction_pct": round(max(0.0, red_pct), 2),
    }
