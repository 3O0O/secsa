"""Bayesian Knowledge Tracing baseline for learner-response simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List

from secsa.core.harness import AgentRunConfig, AgentRunResult, Episode


EPSILON = 1e-4


def _clamp(value: float, low: float = EPSILON, high: float = 1.0 - EPSILON) -> float:
    return min(high, max(low, value))


def _episode_kc_labels(episode: Episode) -> List[str]:
    labels = episode.problem_context.kc_names or episode.problem_context.kc_ids
    return [str(label) for label in labels] if labels else ["unknown"]


def _history_kc_labels(item: dict) -> list[str]:
    labels = item.get("kc_names") or item.get("kc_ids") or []
    return [str(label) for label in labels] if labels else []


def _selected_choice(episode: Episode) -> str:
    return str(
        episode.ground_truth.get("selected_choice_text")
        or episode.ground_truth.get("selected_choice_id")
        or ""
    ).strip()


def _normalize(value) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _visible_choice_map(episode: Episode) -> dict[str, str]:
    choices = {}
    for choice in episode.problem_context.choices:
        choice_id = str(choice.get("id", "")).strip()
        choice_text = str(choice.get("text", "")).strip()
        if choice_text:
            choices[_normalize(choice_text)] = choice_text
        if choice_id:
            choices[_normalize(choice_id)] = choice_text or choice_id
    return choices


def _correct_rate(counter: Counter, prior_rate: float, prior_weight: float) -> float:
    total = sum(counter.values())
    if total + prior_weight <= 0:
        return _clamp(prior_rate)
    return _clamp((counter[True] + prior_rate * prior_weight) / (total + prior_weight))


@dataclass(frozen=True)
class BKTParams:
    p_init: float
    p_learn: float
    p_guess: float
    p_slip: float


class BKTBaseline:
    """Classic KT baseline using KC-level BKT updates from visible history."""

    name = "bkt"

    def __init__(
        self,
        *,
        kc_params: Dict[str, BKTParams],
        correct_choice_by_kc: Dict[str, Counter],
        wrong_choice_by_kc: Dict[str, Counter],
        all_choice_by_kc: Dict[str, Counter],
        global_stats: Counter,
        global_correct_choices: Counter,
        global_wrong_choices: Counter,
        global_choices: Counter,
        prior_weight: float = 3.0,
        p_learn: float = 0.12,
        p_guess: float = 0.2,
        p_slip: float = 0.1,
    ) -> None:
        self.kc_params = kc_params
        self.correct_choice_by_kc = correct_choice_by_kc
        self.wrong_choice_by_kc = wrong_choice_by_kc
        self.all_choice_by_kc = all_choice_by_kc
        self.global_stats = global_stats
        self.global_correct_choices = global_correct_choices
        self.global_wrong_choices = global_wrong_choices
        self.global_choices = global_choices
        self.prior_weight = prior_weight
        self.p_learn = p_learn
        self.p_guess = p_guess
        self.p_slip = p_slip
        self.global_correct_rate = _correct_rate(global_stats, 0.5, prior_weight)

    @classmethod
    def fit(
        cls,
        episodes: Iterable[Episode],
        *,
        prior_weight: float = 3.0,
        p_learn: float = 0.12,
        p_guess: float = 0.2,
        p_slip: float = 0.1,
    ) -> "BKTBaseline":
        kc_stats: Dict[str, Counter] = defaultdict(Counter)
        correct_choice_by_kc: Dict[str, Counter] = defaultdict(Counter)
        wrong_choice_by_kc: Dict[str, Counter] = defaultdict(Counter)
        all_choice_by_kc: Dict[str, Counter] = defaultdict(Counter)
        global_stats: Counter = Counter()
        global_correct_choices: Counter = Counter()
        global_wrong_choices: Counter = Counter()
        global_choices: Counter = Counter()

        for episode in episodes:
            correct = bool(episode.ground_truth.get("true_correct", False))
            choice = _selected_choice(episode)
            global_stats[correct] += 1
            if choice:
                global_choices[choice] += 1
                if correct:
                    global_correct_choices[choice] += 1
                else:
                    global_wrong_choices[choice] += 1

            for label in _episode_kc_labels(episode):
                kc_stats[label][correct] += 1
                if choice:
                    all_choice_by_kc[label][choice] += 1
                    if correct:
                        correct_choice_by_kc[label][choice] += 1
                    else:
                        wrong_choice_by_kc[label][choice] += 1

        global_rate = _correct_rate(global_stats, 0.5, prior_weight)
        kc_params = {
            label: BKTParams(
                p_init=_correct_rate(counter, global_rate, prior_weight),
                p_learn=_clamp(p_learn),
                p_guess=_clamp(p_guess),
                p_slip=_clamp(p_slip),
            )
            for label, counter in kc_stats.items()
        }
        return cls(
            kc_params=kc_params,
            correct_choice_by_kc=dict(correct_choice_by_kc),
            wrong_choice_by_kc=dict(wrong_choice_by_kc),
            all_choice_by_kc=dict(all_choice_by_kc),
            global_stats=global_stats,
            global_correct_choices=global_correct_choices,
            global_wrong_choices=global_wrong_choices,
            global_choices=global_choices,
            prior_weight=prior_weight,
            p_learn=p_learn,
            p_guess=p_guess,
            p_slip=p_slip,
        )

    def _default_params(self) -> BKTParams:
        return BKTParams(
            p_init=self.global_correct_rate,
            p_learn=_clamp(self.p_learn),
            p_guess=_clamp(self.p_guess),
            p_slip=_clamp(self.p_slip),
        )

    def _update_mastery(self, mastery: float, correct: bool, params: BKTParams) -> float:
        if correct:
            likelihood = mastery * (1.0 - params.p_slip) + (1.0 - mastery) * params.p_guess
            posterior = mastery * (1.0 - params.p_slip) / max(likelihood, EPSILON)
        else:
            likelihood = mastery * params.p_slip + (1.0 - mastery) * (1.0 - params.p_guess)
            posterior = mastery * params.p_slip / max(likelihood, EPSILON)
        return _clamp(posterior + (1.0 - posterior) * params.p_learn)

    def _mastery_for_kc(self, label: str, episode: Episode) -> tuple[float, int]:
        params = self.kc_params.get(label, self._default_params())
        mastery = params.p_init
        updates = 0
        for item in episode.student_profile.history:
            history_labels = _history_kc_labels(item)
            if history_labels and label not in history_labels:
                continue
            if "true_correct" not in item:
                continue
            mastery = self._update_mastery(mastery, bool(item.get("true_correct")), params)
            updates += 1
        return mastery, updates

    def _probability_for_kc(self, label: str, episode: Episode) -> tuple[float, float, int]:
        params = self.kc_params.get(label, self._default_params())
        mastery, updates = self._mastery_for_kc(label, episode)
        probability = mastery * (1.0 - params.p_slip) + (1.0 - mastery) * params.p_guess
        return _clamp(probability), mastery, updates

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
        if predicted_correct:
            sources = [
                ("kc_correct_choice", self._merged_kc_choices(self.correct_choice_by_kc, episode)),
                ("global_correct_choice", self.global_correct_choices),
            ]
        else:
            sources = [
                ("kc_wrong_choice", self._merged_kc_choices(self.wrong_choice_by_kc, episode)),
                ("global_wrong_choice", self.global_wrong_choices),
            ]
        sources.extend(
            [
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
        labels = _episode_kc_labels(episode)
        estimates = [self._probability_for_kc(label, episode) for label in labels]
        probability = sum(item[0] for item in estimates) / len(estimates)
        mastery = sum(item[1] for item in estimates) / len(estimates)
        history_updates = sum(item[2] for item in estimates)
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
                "kc_labels": labels,
                "choice_source": choice_source,
                "history_updates": history_updates,
            },
            metadata={
                "predicted_correct_probability": probability,
                "mastery": mastery,
                "prior_weight": self.prior_weight,
                "p_learn": self.p_learn,
                "p_guess": self.p_guess,
                "p_slip": self.p_slip,
            },
        )
