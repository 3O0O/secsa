"""Shared helpers for harness experiment runners."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from secsa.core.harness import Episode


def fallback_train_eval_split(episodes: Sequence[Episode]) -> Tuple[List[Episode], List[Episode]]:
    if not episodes:
        return [], []
    cutoff = max(1, int(len(episodes) * 0.8))
    if cutoff >= len(episodes):
        cutoff = max(1, len(episodes) - 1)
    return list(episodes[:cutoff]), list(episodes[cutoff:])


def select_train_eval(
    episodes: Sequence[Episode],
    *,
    eval_split: str = "test",
) -> Tuple[List[Episode], List[Episode]]:
    train = [episode for episode in episodes if episode.split == "train"]
    eval_episodes = [episode for episode in episodes if episode.split == eval_split]
    if not train or not eval_episodes:
        return fallback_train_eval_split(episodes)
    return train, eval_episodes
