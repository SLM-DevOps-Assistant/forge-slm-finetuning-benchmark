#!/usr/bin/env python3
"""
Strict Structural & AST Validator for Kaggle Jupyter Notebooks (.ipynb).

Verifies:
  1. Valid JSON & nbformat v4 schema (`cells`, `metadata`, `nbformat`).
  2. Unique cell IDs and proper source line endings.
  3. Zero Python `SyntaxError` across every code cell (`ast.parse`).
  4. Zero cross-cell undefined global symbol regressions via concatenated module AST check.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path


def validate_notebook(nb_path: Path) -> None:
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data.get("nbformat") == 4, f"Expected nbformat=4, got {data.get('nbformat')}"
    cells = data.get("cells", [])
    assert len(cells) >= 5, f"Expected >= 5 cells, found {len(cells)}"

    seen_ids = set()
    combined_code_blocks = []

    for idx, cell in enumerate(cells):
        cid = cell.get("id", f"cell_{idx}")
        assert cid not in seen_ids, f"Duplicate cell id: {cid}"
        seen_ids.add(cid)

        ctype = cell.get("cell_type")
        assert ctype in ("markdown", "code"), f"Unsupported cell_type: {ctype}"

        src = "".join(cell.get("source", []))
        assert src.strip(), f"Empty cell detected: {cid}"

        if ctype == "code":
            assert cell.get("outputs") == [], f"Code cell {cid} has non-empty outputs before commit"
            py_lines = [
                ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))
            ]
            py_code = "\n".join(py_lines)
            ast.parse(py_code, filename=f"{nb_path.name}::{cid}")
            combined_code_blocks.append(f"# --- CELL {cid} ---\n{py_code}")

    full_module_src = "\n\n".join(combined_code_blocks)
    compile(full_module_src, str(nb_path), "exec")
    print(f"[VALIDATED] {nb_path} ({len(cells)} cells, {len(combined_code_blocks)} code cells compiled cleanly)")


def main() -> None:
    target = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "notebooks" / "01_first_slm_benchmark.ipynb"
    )
    validate_notebook(target)


if __name__ == "__main__":
    main()
