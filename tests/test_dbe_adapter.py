from pathlib import Path

import pytest

from secsa.datasets.dbe_kt22 import (
    DBEKT22Adapter,
    DEFAULT_DBE_DATA_DIR,
    parse_elapsed_seconds,
    parse_true_correct,
)


def test_dbe_parsers_normalize_core_fields():
    assert parse_true_correct("true") == 1
    assert parse_true_correct("FALSE") == 0
    assert parse_true_correct("") is None
    assert parse_elapsed_seconds("01:02") == 62.0
    assert parse_elapsed_seconds("1:02:03") == 3723.0


def test_dbe_adapter_loads_question_level_builder_problems():
    if not Path(DEFAULT_DBE_DATA_DIR).exists():
        pytest.skip("DBE-KT22 CSV files are not available")

    adapter = DBEKT22Adapter.from_env()
    problems = adapter.load_builder_problems()

    assert len(problems) == 212
    assert adapter.load_stats["builder_problem_count"] == 212

    first = next(problem for problem in problems if problem.problem_id == "q_2")
    assert first.n_attempts == 1063
    assert first.n_correct == 862
    assert "Set" in first.concept_labels
    assert first.wrong_evidence
