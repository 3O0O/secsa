"""Episode builders for learner-response simulation harness runs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from secsa.core.builder_types import BuilderProblem
from secsa.core.harness import Episode, ProblemContext, StudentProfile
from secsa.datasets.base import CanonicalRecord, StudentSession
from secsa.datasets.dbe_kt22 import DBEKT22Adapter


def _accuracy_summary(records: Iterable[CanonicalRecord]) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for record in records:
        labels = record.kc_names or record.kc_list or ["unknown"]
        for label in labels:
            buckets[str(label)].append(record.true_correct)

    summary: Dict[str, Dict[str, Any]] = {}
    for label, values in buckets.items():
        summary[label] = {
            "attempts": len(values),
            "correct": int(sum(values)),
            "accuracy": sum(values) / len(values) if values else 0.0,
        }
    return summary


def _question_summary(records: Iterable[CanonicalRecord]) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for record in records:
        buckets[str(record.exercise_id)].append(record.true_correct)

    summary: Dict[str, Dict[str, Any]] = {}
    for question_id, values in buckets.items():
        summary[question_id] = {
            "attempts": len(values),
            "correct": int(sum(values)),
            "accuracy": sum(values) / len(values) if values else 0.0,
        }
    return summary


def build_student_profile(
    session: StudentSession,
    history_records: Sequence[CanonicalRecord],
) -> StudentProfile:
    history = [
        {
            "interaction_id": record.interaction_id,
            "problem_id": f"q_{record.exercise_id}",
            "exercise_id": record.exercise_id,
            "elapsed_seconds": record.elapsed_seconds,
            "true_correct": record.true_correct,
            "kc_names": record.kc_names,
            "selected_choice_text": record.raw.get("choice_text", ""),
        }
        for record in history_records
    ]
    return StudentProfile(
        student_id=session.student_id,
        history=history,
        kc_summary=_accuracy_summary(history_records),
        question_summary=_question_summary(history_records),
    )


def _choices_from_problem(problem: BuilderProblem) -> List[Dict[str, Any]]:
    choices = []
    correct_texts = set(problem.metadata.get("correct_choice_texts", []))
    for index, choice_text in enumerate(problem.metadata.get("choice_texts", [])):
        label = chr(ord("A") + index) if index < 26 else f"Choice {index + 1}"
        choices.append(
            {
                "id": label,
                "text": choice_text,
                "is_correct": choice_text in correct_texts,
            }
        )
    return choices


def problem_context_from_builder_problem(problem: BuilderProblem) -> ProblemContext:
    return ProblemContext(
        problem_id=problem.problem_id,
        problem_text=problem.text,
        choices=_choices_from_problem(problem),
        kc_ids=[str(item) for item in problem.metadata.get("kc_ids", [])],
        kc_names=[str(item) for item in problem.metadata.get("kc_names", problem.concept_labels)],
        difficulty=problem.metadata.get("difficulty"),
        metadata={
            "question_id": problem.metadata.get("question_id"),
            "question_title": problem.metadata.get("question_title", ""),
            "explanation": problem.metadata.get("explanation", ""),
            "hint_text": problem.metadata.get("hint_text", ""),
        },
    )


def chronological_split(index: int, total: int, ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2)) -> str:
    if total <= 0:
        return "test"
    train_ratio, validation_ratio, _ = ratios
    position = index / total
    if position < train_ratio:
        return "train"
    if position < train_ratio + validation_ratio:
        return "validation"
    return "test"


def build_dbe_episodes(
    adapter: Optional[DBEKT22Adapter] = None,
    *,
    max_episodes: Optional[int] = None,
    min_history: int = 0,
    split_ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2),
) -> List[Episode]:
    """Build chronological DBE-KT22 episodes for harness-based experiments."""

    adapter = adapter or DBEKT22Adapter.from_env()
    builder_problems = {
        problem.problem_id: problem
        for problem in adapter.load_builder_problems()
    }
    sessions = adapter.load()

    episodes: List[Episode] = []
    for session in sessions:
        total = len(session.records)
        for index, record in enumerate(session.records):
            if index < min_history:
                continue
            problem_id = f"q_{record.exercise_id}"
            problem = builder_problems.get(problem_id)
            if problem is None:
                continue

            history_records = session.records[:index]
            episode = Episode(
                episode_id=f"{session.student_id}:{record.interaction_id}:{problem_id}",
                student_profile=build_student_profile(session, history_records),
                problem_context=problem_context_from_builder_problem(problem),
                split=chronological_split(index, total, ratios=split_ratios),
                ground_truth={
                    "true_correct": bool(record.true_correct),
                    "selected_choice_id": record.raw.get("transaction", {}).get("answer_choice_id", ""),
                    "selected_choice_text": record.raw.get("choice_text", ""),
                    "answer_text": record.raw.get("answer_text", ""),
                },
                random_seed=42,
                metadata={
                    "dataset": "dbe_kt22",
                    "interaction_id": record.interaction_id,
                    "elapsed_seconds": record.elapsed_seconds,
                },
            )
            episodes.append(episode)
            if max_episodes is not None and len(episodes) >= max_episodes:
                return episodes

    return episodes

