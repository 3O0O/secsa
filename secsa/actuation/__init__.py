"""Answer actuation and visible-choice selection helpers."""

from secsa.actuation.choice_selection import (
    ChoiceSelection,
    match_choice_from_answer,
    normalize_choice_text,
    select_choice_from_answer,
    select_choice_from_trace,
)
from secsa.actuation.domain_rules import structural_deletion_choice

__all__ = [
    "ChoiceSelection",
    "match_choice_from_answer",
    "normalize_choice_text",
    "select_choice_from_answer",
    "select_choice_from_trace",
    "structural_deletion_choice",
]
