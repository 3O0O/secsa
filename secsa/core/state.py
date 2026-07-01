"""Cognitive-state helpers shared by SECSA builder, reasoner, and evolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


MASTERY_MIN = 0.05
MASTERY_MAX = 0.95


def clamp(value: float, lower: float = MASTERY_MIN, upper: float = MASTERY_MAX) -> float:
    return max(lower, min(upper, float(value)))


def normalize_ratio(value: Any, default: float = 0.5) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, ratio))


def confidence_from_support(support_size: int) -> float:
    support = max(0, int(support_size))
    return min(1.0, support / (support + 5.0)) if support > 0 else 0.0


@dataclass(frozen=True)
class CognitiveState:
    """Evidence-grounded cognitive state stored on graph nodes.

    `mastery` always means competence or misconception resistance:
    - positive/neutral nodes: mastery of a concept, strategy, or skill.
    - negative nodes: resistance to the misconception encoded by that node.

    This matches the reasoner rule for negative strategies:
    attraction = trigger_score * (1.2 - mastery).
    """

    cohort_accuracy: float
    support_size: int
    confidence: float
    prior_strength: float
    success_prior: float
    misconception_prior: float
    mastery: float
    mastery_semantics: str
    cognitive_polarity: str

    def to_node_attrs(self) -> Dict[str, Any]:
        attrs = asdict(self)
        for key, value in list(attrs.items()):
            if isinstance(value, float):
                attrs[key] = round(value, 6)
        return attrs


def estimate_mastery(
    cohort_accuracy: float,
    support_size: int,
    *,
    prior_focus: str = "neutral",
) -> CognitiveState:
    """Map cohort evidence into the unified SECSA mastery field.

    Low-confidence evidence shrinks mastery toward 0.5. For negative nodes,
    mastery is still a resistance value, so low cohort accuracy creates low
    resistance and high misconception prior.
    """

    support = max(0, int(support_size))
    accuracy = normalize_ratio(cohort_accuracy)
    confidence = confidence_from_support(support)
    success_prior = confidence * accuracy
    misconception_prior = confidence * (1.0 - accuracy)

    normalized_focus = (prior_focus or "neutral").strip().lower()
    if normalized_focus == "negative":
        prior_strength = misconception_prior
        mastery_semantics = "misconception_resistance"
        cognitive_polarity = "negative"
    elif normalized_focus == "positive":
        prior_strength = success_prior
        mastery_semantics = "competence"
        cognitive_polarity = "positive"
    else:
        prior_strength = confidence
        mastery_semantics = "competence"
        cognitive_polarity = "neutral"

    mastery = clamp(0.5 * (1.0 - confidence) + accuracy * confidence)

    return CognitiveState(
        cohort_accuracy=accuracy,
        support_size=support,
        confidence=confidence,
        prior_strength=prior_strength,
        success_prior=success_prior,
        misconception_prior=misconception_prior,
        mastery=mastery,
        mastery_semantics=mastery_semantics,
        cognitive_polarity=cognitive_polarity,
    )

