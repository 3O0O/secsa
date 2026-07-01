"""Rasch-style IRT baseline for learner-response simulation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional

from secsa.core.harness import AgentRunConfig, AgentRunResult, Episode


EPSILON = 1e-4


def _mode(counter: Counter) -> Optional[Any]:
    if not counter:
        return None
    max_count = max(counter.values())
    candidates = [value for value, count in counter.items() if count == max_count]
    return sorted(candidates, key=lambda value: str(value))[0]


def _normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _clamp_probability(value: float) -> float:
    return min(1.0 - EPSILON, max(EPSILON, value))


def _logit(probability: float) -> float:
    probability = _clamp_probability(probability)
    return math.log(probability / (1.0 - probability))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _smoothed_rate(counter: Counter, *, prior_rate: float, prior_weight: float) -> float:
    total = sum(counter.values())
    correct = counter[True]
    return _clamp_probability(
        (correct + prior_rate * prior_weight) / (total + prior_weight)
        if total + prior_weight > 0
        else prior_rate
    )


def _episode_kc_labels(episode: Episode) -> List[str]:
    labels = episode.problem_context.kc_names or episode.problem_context.kc_ids
    return [str(label) for label in labels] if labels else ["unknown"]


def _selected_choice(episode: Episode) -> str:
    return str(
        episode.ground_truth.get("selected_choice_text")
        or episode.ground_truth.get("selected_choice_id")
        or ""
    ).strip()


def _visible_choice_map(episode: Episode) -> Dict[str, str]:
    choices: Dict[str, str] = {}
    for choice in episode.problem_context.choices:
        choice_id = str(choice.get("id", "")).strip()
        choice_text = str(choice.get("text", "")).strip()
        if choice_text:
            choices[_normalize(choice_text)] = choice_text
        if choice_id:
            choices[_normalize(choice_id)] = choice_text or choice_id
    return choices


def _add_outcome(counter_map: Dict[str, Counter], key: str, correct: bool) -> None:
    counter_map[key][correct] += 1


def _add_choice(
    choice_map: Dict[str, Counter],
    key: str,
    choice: str,
) -> None:
    if choice:
        choice_map[key][choice] += 1


class RaschIRTBaseline:
    """Predict correctness with a smoothed Rasch model and choices from history.

    The baseline estimates item/KC difficulty from training episodes. Student
    ability is estimated from the visible history prefix when available, falling
    back to training split observations for the same student. Choice prediction
    uses train-time selected-choice distributions and the visible option texts;
    it does not read the current option's hidden ``is_correct`` flag.
    """

    name = "rasch_irt"

    def __init__(
        self,
        *,
        student_stats: Dict[str, Counter],
        question_stats: Dict[str, Counter],
        kc_stats: Dict[str, Counter],
        correct_choice_by_question: Dict[str, Counter],
        wrong_choice_by_question: Dict[str, Counter],
        all_choice_by_question: Dict[str, Counter],
        correct_choice_by_kc: Dict[str, Counter],
        wrong_choice_by_kc: Dict[str, Counter],
        all_choice_by_kc: Dict[str, Counter],
        global_stats: Counter,
        global_correct_choices: Counter,
        global_wrong_choices: Counter,
        global_choices: Counter,
        prior_weight: float = 3.0,
    ) -> None:
        self.student_stats = student_stats
        self.question_stats = question_stats
        self.kc_stats = kc_stats
        self.correct_choice_by_question = correct_choice_by_question
        self.wrong_choice_by_question = wrong_choice_by_question
        self.all_choice_by_question = all_choice_by_question
        self.correct_choice_by_kc = correct_choice_by_kc
        self.wrong_choice_by_kc = wrong_choice_by_kc
        self.all_choice_by_kc = all_choice_by_kc
        self.global_stats = global_stats
        self.global_correct_choices = global_correct_choices
        self.global_wrong_choices = global_wrong_choices
        self.global_choices = global_choices
        self.prior_weight = prior_weight
        self.global_correct_rate = _smoothed_rate(
            global_stats,
            prior_rate=0.5,
            prior_weight=prior_weight,
        )

    @classmethod
    def fit(
        cls,
        episodes: Iterable[Episode],
        *,
        prior_weight: float = 3.0,
    ) -> "RaschIRTBaseline":
        student_stats: Dict[str, Counter] = defaultdict(Counter)
        question_stats: Dict[str, Counter] = defaultdict(Counter)
        kc_stats: Dict[str, Counter] = defaultdict(Counter)
        correct_choice_by_question: Dict[str, Counter] = defaultdict(Counter)
        wrong_choice_by_question: Dict[str, Counter] = defaultdict(Counter)
        all_choice_by_question: Dict[str, Counter] = defaultdict(Counter)
        correct_choice_by_kc: Dict[str, Counter] = defaultdict(Counter)
        wrong_choice_by_kc: Dict[str, Counter] = defaultdict(Counter)
        all_choice_by_kc: Dict[str, Counter] = defaultdict(Counter)
        global_stats: Counter = Counter()
        global_correct_choices: Counter = Counter()
        global_wrong_choices: Counter = Counter()
        global_choices: Counter = Counter()

        for episode in episodes:
            correct = bool(episode.ground_truth.get("true_correct", False))
            question_id = episode.problem_context.problem_id
            student_id = episode.student_profile.student_id
            choice = _selected_choice(episode)

            _add_outcome(student_stats, student_id, correct)
            _add_outcome(question_stats, question_id, correct)
            global_stats[correct] += 1

            _add_choice(all_choice_by_question, question_id, choice)
            if choice:
                global_choices[choice] += 1
            if correct:
                _add_choice(correct_choice_by_question, question_id, choice)
                if choice:
                    global_correct_choices[choice] += 1
            else:
                _add_choice(wrong_choice_by_question, question_id, choice)
                if choice:
                    global_wrong_choices[choice] += 1

            for label in _episode_kc_labels(episode):
                _add_outcome(kc_stats, label, correct)
                _add_choice(all_choice_by_kc, label, choice)
                if correct:
                    _add_choice(correct_choice_by_kc, label, choice)
                else:
                    _add_choice(wrong_choice_by_kc, label, choice)

        return cls(
            student_stats=dict(student_stats),
            question_stats=dict(question_stats),
            kc_stats=dict(kc_stats),
            correct_choice_by_question=dict(correct_choice_by_question),
            wrong_choice_by_question=dict(wrong_choice_by_question),
            all_choice_by_question=dict(all_choice_by_question),
            correct_choice_by_kc=dict(correct_choice_by_kc),
            wrong_choice_by_kc=dict(wrong_choice_by_kc),
            all_choice_by_kc=dict(all_choice_by_kc),
            global_stats=global_stats,
            global_correct_choices=global_correct_choices,
            global_wrong_choices=global_wrong_choices,
            global_choices=global_choices,
            prior_weight=prior_weight,
        )

    def _ability(self, episode: Episode) -> tuple[float, str, float]:
        history_counter: Counter = Counter()
        for item in episode.student_profile.history:
            if "true_correct" in item:
                history_counter[bool(item.get("true_correct"))] += 1
        if history_counter:
            rate = _smoothed_rate(
                history_counter,
                prior_rate=self.global_correct_rate,
                prior_weight=self.prior_weight,
            )
            return _logit(rate), "visible_history", rate

        student_id = episode.student_profile.student_id
        if student_id in self.student_stats:
            rate = _smoothed_rate(
                self.student_stats[student_id],
                prior_rate=self.global_correct_rate,
                prior_weight=self.prior_weight,
            )
            return _logit(rate), "train_student", rate

        return _logit(self.global_correct_rate), "global", self.global_correct_rate

    def _difficulty(self, episode: Episode) -> tuple[float, str, float]:
        question_id = episode.problem_context.problem_id
        if question_id in self.question_stats:
            rate = _smoothed_rate(
                self.question_stats[question_id],
                prior_rate=self.global_correct_rate,
                prior_weight=self.prior_weight,
            )
            return -_logit(rate), "question", rate

        merged: Counter = Counter()
        for label in _episode_kc_labels(episode):
            if label in self.kc_stats:
                merged.update(self.kc_stats[label])
        if merged:
            rate = _smoothed_rate(
                merged,
                prior_rate=self.global_correct_rate,
                prior_weight=self.prior_weight,
            )
            return -_logit(rate), "kc", rate

        return -_logit(self.global_correct_rate), "global", self.global_correct_rate

    def _merged_kc_choices(self, maps: Dict[str, Counter], episode: Episode) -> Counter:
        merged: Counter = Counter()
        for label in _episode_kc_labels(episode):
            merged.update(maps.get(label, Counter()))
        return merged

    def _choice_from_counter(self, counter: Counter, episode: Episode) -> str:
        visible = _visible_choice_map(episode)
        for choice, _ in sorted(counter.items(), key=lambda item: (-item[1], str(item[0]))):
            match = visible.get(_normalize(choice))
            if match:
                return match
        return ""

    def _fallback_visible_choice(self, episode: Episode) -> str:
        for choice in episode.problem_context.choices:
            text = str(choice.get("text", "")).strip()
            if text:
                return text
            choice_id = str(choice.get("id", "")).strip()
            if choice_id:
                return choice_id
        return ""

    def _predict_choice(self, episode: Episode, predicted_correct: bool) -> tuple[str, str]:
        question_id = episode.problem_context.problem_id
        if predicted_correct:
            sources = [
                ("question_correct_choice", self.correct_choice_by_question.get(question_id, Counter())),
                ("kc_correct_choice", self._merged_kc_choices(self.correct_choice_by_kc, episode)),
                ("global_correct_choice", self.global_correct_choices),
            ]
        else:
            sources = [
                ("question_wrong_choice", self.wrong_choice_by_question.get(question_id, Counter())),
                ("kc_wrong_choice", self._merged_kc_choices(self.wrong_choice_by_kc, episode)),
                ("global_wrong_choice", self.global_wrong_choices),
            ]

        sources.extend(
            [
                ("question_all_choice", self.all_choice_by_question.get(question_id, Counter())),
                ("kc_all_choice", self._merged_kc_choices(self.all_choice_by_kc, episode)),
                ("global_all_choice", self.global_choices),
            ]
        )
        for source, counter in sources:
            choice = self._choice_from_counter(counter, episode)
            if choice:
                return choice, source
        return self._fallback_visible_choice(episode), "visible_first_choice"

    def run_episode(self, episode: Episode, config: AgentRunConfig) -> AgentRunResult:
        ability, ability_source, ability_rate = self._ability(episode)
        difficulty, difficulty_source, difficulty_rate = self._difficulty(episode)
        probability = _sigmoid(ability - difficulty)
        predicted_correct = probability >= 0.5
        predicted_choice, choice_source = self._predict_choice(episode, predicted_correct)

        return AgentRunResult(
            episode_id=episode.episode_id,
            agent_name=config.agent_name or self.name,
            predicted_correct=predicted_correct,
            predicted_choice=predicted_choice,
            final_answer=predicted_choice,
            trace={
                "baseline": self.name,
                "ability_source": ability_source,
                "difficulty_source": difficulty_source,
                "choice_source": choice_source,
                "kc_labels": _episode_kc_labels(episode),
            },
            metadata={
                "predicted_correct_probability": probability,
                "student_ability": ability,
                "item_difficulty": difficulty,
                "ability_rate": ability_rate,
                "difficulty_rate": difficulty_rate,
                "prior_weight": self.prior_weight,
            },
        )
