"""Majority baselines for learner-response simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional

from secsa.core.harness import AgentRunConfig, AgentRunResult, Episode


def _mode(counter: Counter) -> Optional[Any]:
    if not counter:
        return None
    max_count = max(counter.values())
    candidates = [value for value, count in counter.items() if count == max_count]
    return sorted(candidates, key=lambda value: str(value))[0]


class MajorityQuestionBaseline:
    """Predict the most common correctness and choice for each question."""

    name = "majority_per_question"

    def __init__(
        self,
        question_stats: Dict[str, Dict[str, Counter]],
        *,
        global_correct: Optional[bool] = None,
        global_correct_probability: Optional[float] = None,
        global_choice: str = "",
    ) -> None:
        self.question_stats = question_stats
        self.global_correct = global_correct
        self.global_correct_probability = global_correct_probability
        self.global_choice = global_choice

    @classmethod
    def fit(cls, episodes: Iterable[Episode]) -> "MajorityQuestionBaseline":
        question_stats: Dict[str, Dict[str, Counter]] = defaultdict(
            lambda: {"correct": Counter(), "choice": Counter()}
        )
        global_correct_counter: Counter = Counter()
        global_choice_counter: Counter = Counter()

        for episode in episodes:
            problem_id = episode.problem_context.problem_id
            true_correct = bool(episode.ground_truth.get("true_correct", False))
            selected_choice = str(episode.ground_truth.get("selected_choice_text", "")).strip()

            question_stats[problem_id]["correct"][true_correct] += 1
            global_correct_counter[true_correct] += 1
            if selected_choice:
                question_stats[problem_id]["choice"][selected_choice] += 1
                global_choice_counter[selected_choice] += 1

        return cls(
            dict(question_stats),
            global_correct=_mode(global_correct_counter),
            global_correct_probability=_correct_probability(global_correct_counter),
            global_choice=_mode(global_choice_counter) or "",
        )

    def run_episode(self, episode: Episode, config: AgentRunConfig) -> AgentRunResult:
        stats = self.question_stats.get(episode.problem_context.problem_id, {})
        predicted_correct = _mode(stats.get("correct", Counter()))
        predicted_choice = _mode(stats.get("choice", Counter()))
        predicted_correct_probability = _correct_probability(stats.get("correct", Counter()))

        if predicted_correct is None:
            predicted_correct = self.global_correct
        if predicted_correct_probability is None:
            predicted_correct_probability = self.global_correct_probability
        if not predicted_choice:
            predicted_choice = self.global_choice

        return AgentRunResult(
            episode_id=episode.episode_id,
            agent_name=config.agent_name or self.name,
            predicted_correct=predicted_correct,
            predicted_choice=predicted_choice or "",
            final_answer=predicted_choice or "",
            trace={
                "baseline": self.name,
                "source": "question_majority"
                if episode.problem_context.problem_id in self.question_stats
                else "global_majority",
            },
            metadata={"predicted_correct_probability": predicted_correct_probability},
        )


def _episode_kc_labels(episode: Episode) -> List[str]:
    labels = episode.problem_context.kc_names or episode.problem_context.kc_ids
    return [str(label) for label in labels] if labels else ["unknown"]


class MajorityKCBaseline:
    """Predict from the most common correctness and choice for each KC."""

    name = "majority_per_kc"

    def __init__(
        self,
        kc_stats: Dict[str, Dict[str, Counter]],
        *,
        global_correct: Optional[bool] = None,
        global_correct_probability: Optional[float] = None,
        global_choice: str = "",
    ) -> None:
        self.kc_stats = kc_stats
        self.global_correct = global_correct
        self.global_correct_probability = global_correct_probability
        self.global_choice = global_choice

    @classmethod
    def fit(cls, episodes: Iterable[Episode]) -> "MajorityKCBaseline":
        kc_stats: Dict[str, Dict[str, Counter]] = defaultdict(
            lambda: {"correct": Counter(), "choice": Counter()}
        )
        global_correct_counter: Counter = Counter()
        global_choice_counter: Counter = Counter()

        for episode in episodes:
            true_correct = bool(episode.ground_truth.get("true_correct", False))
            selected_choice = str(episode.ground_truth.get("selected_choice_text", "")).strip()

            global_correct_counter[true_correct] += 1
            if selected_choice:
                global_choice_counter[selected_choice] += 1

            for label in _episode_kc_labels(episode):
                kc_stats[label]["correct"][true_correct] += 1
                if selected_choice:
                    kc_stats[label]["choice"][selected_choice] += 1

        return cls(
            dict(kc_stats),
            global_correct=_mode(global_correct_counter),
            global_correct_probability=_correct_probability(global_correct_counter),
            global_choice=_mode(global_choice_counter) or "",
        )

    def _merged_stats(self, episode: Episode) -> Dict[str, Counter]:
        merged = {"correct": Counter(), "choice": Counter()}
        for label in _episode_kc_labels(episode):
            stats = self.kc_stats.get(label)
            if not stats:
                continue
            merged["correct"].update(stats.get("correct", Counter()))
            merged["choice"].update(stats.get("choice", Counter()))
        return merged

    def run_episode(self, episode: Episode, config: AgentRunConfig) -> AgentRunResult:
        stats = self._merged_stats(episode)
        predicted_correct = _mode(stats["correct"])
        predicted_choice = _mode(stats["choice"])
        predicted_correct_probability = _correct_probability(stats["correct"])

        if predicted_correct is None:
            predicted_correct = self.global_correct
        if predicted_correct_probability is None:
            predicted_correct_probability = self.global_correct_probability
        if not predicted_choice:
            predicted_choice = self.global_choice

        known_labels = [
            label
            for label in _episode_kc_labels(episode)
            if label in self.kc_stats
        ]
        return AgentRunResult(
            episode_id=episode.episode_id,
            agent_name=config.agent_name or self.name,
            predicted_correct=predicted_correct,
            predicted_choice=predicted_choice or "",
            final_answer=predicted_choice or "",
            trace={
                "baseline": self.name,
                "source": "kc_majority" if known_labels else "global_majority",
                "kc_labels": _episode_kc_labels(episode),
                "known_kc_labels": known_labels,
            },
            metadata={"predicted_correct_probability": predicted_correct_probability},
        )


def _correct_probability(counter: Counter) -> Optional[float]:
    total = sum(counter.values())
    if total <= 0:
        return None
    return counter[True] / total
