from pathlib import Path

import pytest

from secsa.datasets.dbe_kt22 import DEFAULT_DBE_DATA_DIR
from secsa.datasets.episodes import build_dbe_episodes


def test_build_dbe_episodes_exports_harness_contracts():
    if not Path(DEFAULT_DBE_DATA_DIR).exists():
        pytest.skip("DBE-KT22 CSV files are not available")

    episodes = build_dbe_episodes(max_episodes=5)

    assert len(episodes) == 5
    first = episodes[0]
    assert first.episode_id
    assert first.split in {"train", "validation", "test"}
    assert first.student_profile.student_id
    assert first.problem_context.problem_id.startswith("q_")
    assert first.problem_context.choices
    assert "true_correct" in first.ground_truth

