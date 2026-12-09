"""The evaluation grader (scripts/run_eval.py) must accept any winner of a tied "which X has the most ..." question.

ORDER BY ... LIMIT 1 returns one of the tied labels arbitrarily, both in the reference query and in the model's SQL,
so a single reference label marks a correct answer wrong about (n-1)/n of the time. The energy dataset has four
building types with exactly 26,280 rows each.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location("run_eval",
                                              Path(__file__).resolve().parents[1] / "scripts" / "run_eval.py")
run_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_eval)

TIED = ["Factory", "Hospital", "Office", "Retail"]


def answer(*rows: tuple) -> SimpleNamespace:
    return SimpleNamespace(status="ok", rows=[list(r) for r in rows])


def test_every_tied_label_is_a_reference_answer():
    counts = pd.DataFrame({"k": ["Office", "Retail", "Hospital", "Factory"], "n": [26280] * 4})
    assert run_eval.top_labels(counts, "n") == TIED
    totals = pd.DataFrame({"k": ["North", "South"], "v": [10.5, 7.25]})
    assert run_eval.top_labels(totals, "v") == ["North"]


@pytest.mark.parametrize("label", TIED)
def test_any_tied_winner_is_graded_correct(label):
    case = {"q": "Which building type has the most records?", "kind": "label", "expect": TIED}
    assert run_eval.grade(case, answer((label, 26280)))


def test_a_label_outside_the_tie_and_a_failed_query_are_wrong():
    case = {"q": "Which region has the highest total revenue?", "kind": "label", "expect": ["North"]}
    assert not run_eval.grade(case, answer(("South", 7.25)))
    assert not run_eval.grade(case, SimpleNamespace(status="error", rows=[]))
    assert run_eval.grade({"kind": "label", "expect": "North"}, answer(("North", 10.5)))  # older single-label form
