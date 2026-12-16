"""Structure checks for the five Treasury case-study notebooks.

The notebooks need the full FRED file in data/local/, which CI does not have,
so CI cannot re-run them. Instead these tests check that each committed
notebook is complete: valid Python, run top to bottom with saved outputs and
no errors, the nine case-study sections, the project kernel, and no
machine-specific paths.
"""

import ast
import re
from pathlib import Path

import nbformat
import pytest

PROJECT_ROOT = Path(__file__).parents[1]
PROJECT_NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").glob("0[1-5]-*.ipynb"))
SECTIONS = [f"## {number}." for number in range(1, 10)]
MACHINE_PATH = re.compile(r"/Users/|/home/|[A-Za-z]:\\\\")


def code_cells(notebook):
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


def test_all_five_project_notebooks_exist() -> None:
    assert len(PROJECT_NOTEBOOKS) == 5


@pytest.mark.parametrize("path", PROJECT_NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_has_all_nine_sections_in_order(path: Path) -> None:
    notebook = nbformat.read(path, as_version=4)
    headings = [
        line
        for cell in notebook.cells
        if cell.cell_type == "markdown"
        for line in cell.source.splitlines()
        if line.startswith("## ")
    ]
    starts = [
        next(i for i, heading in enumerate(headings) if heading.startswith(s))
        for s in SECTIONS
    ]
    assert starts == sorted(starts)


@pytest.mark.parametrize("path", PROJECT_NOTEBOOKS, ids=lambda path: path.name)
def test_code_cells_are_valid_python(path: Path) -> None:
    for cell in code_cells(nbformat.read(path, as_version=4)):
        ast.parse(cell.source)


@pytest.mark.parametrize("path", PROJECT_NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_was_run_in_order_without_errors(path: Path) -> None:
    cells = code_cells(nbformat.read(path, as_version=4))
    counts = [cell.execution_count for cell in cells]
    assert all(count is not None for count in counts), "every code cell has been run"
    assert counts == sorted(counts), "cells were run top to bottom"
    for cell in cells:
        assert all(output.get("output_type") != "error" for output in cell.outputs)


@pytest.mark.parametrize("path", PROJECT_NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_uses_project_kernel_and_no_machine_paths(path: Path) -> None:
    notebook = nbformat.read(path, as_version=4)
    assert notebook.metadata["kernelspec"]["name"] == "dsm-project"
    assert not MACHINE_PATH.search(path.read_text(encoding="utf-8"))
