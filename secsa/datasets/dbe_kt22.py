"""DBE-KT22 dataset adapter for the generic SECSA core."""

from __future__ import annotations

import csv
import logging
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from secsa.core.builder_types import BuilderProblem
from secsa.datasets.base import CanonicalRecord, DatasetAdapter, ReasonerProblem, StudentSession
from secsa.paths import DEFAULT_DBE_RAW_DIR

logger = logging.getLogger("secsa.datasets.dbe_kt22")

DEFAULT_DBE_DATA_DIR = DEFAULT_DBE_RAW_DIR


def _env(*keys: str, default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default


def _safe_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _mixed_id_sort_key(raw_value: Any) -> Tuple[int, Any]:
    raw = str(raw_value).strip()
    if raw.isdigit():
        return (0, int(raw))
    return (1, raw)


def _strip_html(raw_text: Any) -> str:
    text = str(raw_text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_elapsed_seconds(raw_ts: Any) -> Optional[float]:
    """Parse relative clock strings or fallback absolute timestamps."""
    if raw_ts is None:
        return None
    raw = str(raw_ts).strip()
    if not raw:
        return None

    try:
        return float(raw)
    except ValueError:
        pass

    mm_ss = re.match(r"^(\d+):(\d+\.?\d*)$", raw)
    if mm_ss:
        return int(mm_ss.group(1)) * 60.0 + float(mm_ss.group(2))

    hh_mm_ss = re.match(r"^(\d+):(\d+):(\d+\.?\d*)$", raw)
    if hh_mm_ss:
        return (
            int(hh_mm_ss.group(1)) * 3600.0
            + int(hh_mm_ss.group(2)) * 60.0
            + float(hh_mm_ss.group(3))
        )

    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f %z",
        "%Y-%m-%d %H:%M:%S %z",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(raw, fmt).timestamp()
        except ValueError:
            continue

    logger.warning("[parse_elapsed] unsupported time format: %r", raw)
    return None


def parse_true_correct(raw: Any) -> Optional[int]:
    """Normalize DBE answer_state to {0,1}."""
    if raw is None:
        return None
    value = str(raw).strip().upper()
    if value in ("", "NULL", "NONE", "NAN"):
        return None
    if value in ("TRUE", "1", "YES", "CORRECT"):
        return 1
    if value in ("FALSE", "0", "NO", "INCORRECT"):
        return 0
    logger.warning("[parse_true_correct] unknown answer_state=%r", raw)
    return None


@dataclass
class DBEKT22Config:
    """Paths and field knobs for DBE-KT22 multi-table CSV ingestion."""

    transaction_path: str
    question_kc_path: str
    kcs_path: str
    questions_path: Optional[str] = None
    question_choices_path: Optional[str] = None
    timestamp_field: str = "start_time"

    @classmethod
    def from_env(cls) -> "DBEKT22Config":
        base_dir = _env("SECSA_DBE_DATA_DIR", "KT_DBE_DATA_DIR", default=DEFAULT_DBE_DATA_DIR)
        return cls(
            transaction_path=_env(
                "SECSA_TRANSACTION_PATH",
                "KT_TRANSACTION_PATH",
                default=os.path.join(base_dir, "Transaction.csv"),
            ),
            question_kc_path=_env(
                "SECSA_QUESTION_KC_PATH",
                "KT_QUESTION_KC_PATH",
                default=os.path.join(base_dir, "Question_KC_Relationships.csv"),
            ),
            kcs_path=_env(
                "SECSA_KCS_PATH",
                "KT_KCS_PATH",
                default=os.path.join(base_dir, "KCs.csv"),
            ),
            questions_path=_env(
                "SECSA_QUESTIONS_PATH",
                "KT_QUESTIONS_PATH",
                default=os.path.join(base_dir, "Questions.csv"),
            ),
            question_choices_path=_env(
                "SECSA_QUESTION_CHOICES_PATH",
                "KT_QUESTION_CHOICES_PATH",
                default=os.path.join(base_dir, "Question_Choices.csv"),
            ),
            timestamp_field=_env("SECSA_TIMESTAMP_FIELD", "KT_TIMESTAMP_FIELD", default="start_time") or "start_time",
        )

    def __post_init__(self) -> None:
        for name in ("transaction_path", "question_kc_path", "kcs_path"):
            if not getattr(self, name):
                raise ValueError(f"DBEKT22Config.{name} 不能为空")
        if not self.timestamp_field:
            raise ValueError("DBEKT22Config.timestamp_field 不能为空")


@dataclass
class KCInfo:
    id: str
    name: str
    description: str = ""


class DBEKT22Adapter(DatasetAdapter):
    """DBE-KT22 multi-table join adapter."""

    name = "dbe_kt22"
    domain = "database systems"

    def __init__(self, config: Optional[DBEKT22Config] = None) -> None:
        super().__init__()
        self.config = config or DBEKT22Config.from_env()
        self.kc_registry: Dict[str, KCInfo] = {}
        self.qid_to_kcs: Dict[str, List[str]] = {}
        self.choice_registry: Dict[str, Dict[str, Any]] = {}
        self.question_registry: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def from_env(cls) -> "DBEKT22Adapter":
        return cls(DBEKT22Config.from_env())

    def load(self) -> List[StudentSession]:
        self.kc_registry.clear()
        self.qid_to_kcs.clear()
        self.choice_registry.clear()
        self.question_registry.clear()
        self.load_stats = {}

        self._load_kcs()
        self._load_question_kc_relationships()
        self._load_question_choices()
        return self._load_transactions()

    def _load_kcs(self) -> None:
        path = Path(self.config.kcs_path)
        if not path.exists():
            logger.warning("[KCs] missing file: %s", path)
            return

        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                kc_id = str(
                    row.get("id") or row.get("kc_id") or row.get("knowledgecomponent_id", "")
                ).strip()
                if not kc_id:
                    continue
                self.kc_registry[kc_id] = KCInfo(
                    id=kc_id,
                    name=str(row.get("name", kc_id)).strip() or kc_id,
                    description=str(row.get("description", "")).strip(),
                )
        logger.info("[KCs] loaded %s KC rows", len(self.kc_registry))

    def _load_question_kc_relationships(self) -> None:
        path = Path(self.config.question_kc_path)
        if not path.exists():
            logger.warning("[Question_KC] missing file: %s", path)
            return

        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                question_id = str(
                    row.get("question_id") or row.get("qid") or row.get("id") or ""
                ).strip()
                kc_id = str(
                    row.get("knowledgecomponent_id")
                    or row.get("kc_id")
                    or row.get("kc")
                    or row.get("id")
                    or ""
                ).strip()
                if not question_id or not kc_id:
                    continue
                self.qid_to_kcs.setdefault(question_id, []).append(kc_id)

        for question_id, kc_ids in self.qid_to_kcs.items():
            self.qid_to_kcs[question_id] = list(dict.fromkeys(kc_ids))
        logger.info("[Question_KC] loaded mappings for %s questions", len(self.qid_to_kcs))

    def _load_question_choices(self) -> None:
        raw_path = self.config.question_choices_path
        if not raw_path:
            logger.info("[Choices] no file configured, skipped")
            return
        path = Path(raw_path)
        if not path.exists():
            logger.info("[Choices] file missing, skipped: %s", path)
            return

        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                choice_id = str(
                    row.get("id") or row.get("answer_choice_id") or row.get("choice_id") or ""
                ).strip()
                if not choice_id:
                    continue
                self.choice_registry[choice_id] = {
                    "choice_text": str(row.get("choice_text", row.get("text", ""))).strip(),
                    "is_correct_choice": parse_true_correct(
                        row.get("is_correct") or row.get("is_correct_choice")
                    ),
                    "question_id": str(row.get("question_id", "")).strip(),
                }
        logger.info("[Choices] loaded %s choice rows", len(self.choice_registry))

    def _load_questions(self) -> None:
        raw_path = self.config.questions_path
        if not raw_path:
            logger.info("[Questions] no file configured, skipped")
            return

        path = Path(raw_path)
        if not path.exists():
            logger.info("[Questions] file missing, skipped: %s", path)
            return

        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                question_id = str(row.get("id") or row.get("question_id") or "").strip()
                if not question_id:
                    continue
                question_text = _strip_html(
                    row.get("question_text") or row.get("question_rich_text") or ""
                )
                self.question_registry[question_id] = {
                    "question_id": question_id,
                    "title": _strip_html(row.get("question_title", "")),
                    "question_text": question_text,
                    "question_rich_text": row.get("question_rich_text", ""),
                    "explanation": _strip_html(row.get("explanation", "")),
                    "hint_text": _strip_html(row.get("hint_text", "")),
                    "difficulty": _safe_float(row.get("difficulty")),
                    "raw": dict(row),
                }
        logger.info("[Questions] loaded %s question rows", len(self.question_registry))

    def _resolve_kcs(self, question_id: str) -> Tuple[List[str], List[str]]:
        kc_ids = self.qid_to_kcs.get(question_id, [])
        kc_names: List[str] = []
        for kc_id in kc_ids:
            info = self.kc_registry.get(kc_id)
            kc_names.append(info.name if info else kc_id)
        return kc_ids, kc_names

    def _choices_by_question(self) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for choice_id, choice in self.choice_registry.items():
            question_id = str(choice.get("question_id", "")).strip()
            if not question_id:
                continue
            grouped[question_id].append({"id": choice_id, **choice})

        for question_id, choices in grouped.items():
            grouped[question_id] = sorted(
                choices,
                key=lambda choice: _mixed_id_sort_key(choice.get("id", "")),
            )
        return dict(grouped)

    def _format_builder_text(
        self,
        question_data: Dict[str, Any],
        question_choices: List[Dict[str, Any]],
    ) -> str:
        parts: List[str] = []
        title = str(question_data.get("title", "")).strip()
        if title:
            parts.append(f"Title: {title}")

        question_text = str(question_data.get("question_text", "")).strip()
        if question_text:
            parts.append(question_text)

        if question_choices:
            choice_lines = []
            for index, choice in enumerate(question_choices):
                label = chr(ord("A") + index) if index < 26 else f"Choice {index + 1}"
                choice_text = str(choice.get("choice_text", "")).strip()
                if choice_text:
                    choice_lines.append(f"{label}. {choice_text}")
            if choice_lines:
                parts.append("Choices:\n" + "\n".join(choice_lines))

        hint_text = str(question_data.get("hint_text", "")).strip()
        if hint_text:
            parts.append(f"Hint: {hint_text}")

        return "\n\n".join(part for part in parts if part.strip())

    def _build_question_level_problems(self) -> List[BuilderProblem]:
        path = Path(self.config.transaction_path)
        if not path.exists():
            raise FileNotFoundError(f"Transaction.csv 不存在: {path}")

        choice_map = self._choices_by_question()
        aggregates: Dict[str, Dict[str, Any]] = {}
        skipped_hidden = 0
        skipped_missing_question = 0
        skipped_null_label = 0

        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                question_id = str(row.get("question_id", "")).strip()
                if not question_id:
                    skipped_missing_question += 1
                    continue

                is_hidden = str(row.get("is_hidden", "")).strip().lower()
                if is_hidden in ("true", "1", "yes"):
                    skipped_hidden += 1
                    continue

                aggregate = aggregates.setdefault(
                    question_id,
                    {
                        "attempts": 0,
                        "labeled_attempts": 0,
                        "correct_attempts": 0,
                        "wrong_choices": Counter(),
                        "wrong_answers": Counter(),
                    },
                )
                aggregate["attempts"] += 1

                label = parse_true_correct(row.get("answer_state"))
                if label is None:
                    skipped_null_label += 1
                    continue

                aggregate["labeled_attempts"] += 1
                aggregate["correct_attempts"] += label

                if label == 0:
                    choice_id = str(row.get("answer_choice_id", "")).strip()
                    choice_text = self.choice_registry.get(choice_id, {}).get("choice_text", "")
                    if choice_text:
                        aggregate["wrong_choices"][str(choice_text).strip()] += 1
                    else:
                        answer_text = _strip_html(row.get("answer_text", ""))
                        if answer_text:
                            aggregate["wrong_answers"][answer_text] += 1

        problems: List[BuilderProblem] = []
        missing_kc_questions = 0
        for question_id in sorted(aggregates, key=_mixed_id_sort_key):
            aggregate = aggregates[question_id]
            question_data = self.question_registry.get(
                question_id,
                {
                    "question_id": question_id,
                    "title": "",
                    "question_text": "",
                    "explanation": "",
                    "hint_text": "",
                    "difficulty": None,
                    "raw": {},
                },
            )
            question_choices = choice_map.get(question_id, [])
            text = self._format_builder_text(question_data, question_choices)
            if not text:
                text = f"Question {question_id}"

            correct_choices = [
                str(choice.get("choice_text", "")).strip()
                for choice in question_choices
                if choice.get("is_correct_choice") == 1 and str(choice.get("choice_text", "")).strip()
            ]
            solution_parts = []
            if correct_choices:
                solution_parts.append("Correct choice: " + " | ".join(correct_choices))
            explanation = str(question_data.get("explanation", "")).strip()
            if explanation:
                solution_parts.append(explanation)
            solution = "\n\n".join(solution_parts)

            wrong_evidence = [
                text
                for text, _ in aggregate["wrong_choices"].most_common(3)
            ]
            wrong_evidence.extend(
                text
                for text, _ in aggregate["wrong_answers"].most_common(2)
                if text not in wrong_evidence
            )

            kc_list, kc_names = self._resolve_kcs(question_id)
            if not kc_list:
                missing_kc_questions += 1

            labeled_attempts = aggregate["labeled_attempts"]
            score = (
                aggregate["correct_attempts"] / labeled_attempts
                if labeled_attempts
                else 0.5
            )

            problems.append(
                BuilderProblem(
                    problem_id=f"q_{question_id}",
                    text=text,
                    solution=solution,
                    score=score,
                    wrong_evidence=wrong_evidence,
                    concept_labels=kc_names,
                    metadata={
                        "dataset": self.name,
                        "question_id": question_id,
                        "question_title": question_data.get("title", ""),
                        "difficulty": question_data.get("difficulty"),
                        "hint_text": question_data.get("hint_text", ""),
                        "explanation": explanation,
                        "choice_texts": [
                            str(choice.get("choice_text", "")).strip()
                            for choice in question_choices
                            if str(choice.get("choice_text", "")).strip()
                        ],
                        "correct_choice_texts": correct_choices,
                        "kc_ids": kc_list,
                        "kc_names": kc_names,
                        "attempts": aggregate["attempts"],
                        "labeled_attempts": labeled_attempts,
                        "correct_attempts": aggregate["correct_attempts"],
                        "raw_question": question_data.get("raw", {}),
                    },
                )
            )

        self.load_stats.update(
            {
                "builder_problem_count": len(problems),
                "builder_skipped_hidden_transactions": skipped_hidden,
                "builder_skipped_missing_question": skipped_missing_question,
                "builder_skipped_null_label_transactions": skipped_null_label,
                "builder_missing_kc_questions": missing_kc_questions,
            }
        )
        return problems

    def load_builder_problems(self) -> List[BuilderProblem]:
        self.kc_registry.clear()
        self.qid_to_kcs.clear()
        self.choice_registry.clear()
        self.question_registry.clear()
        self.load_stats = {}

        self._load_kcs()
        self._load_question_kc_relationships()
        self._load_question_choices()
        self._load_questions()
        return self._build_question_level_problems()

    def load_reasoner_problems(self) -> List[ReasonerProblem]:
        builder_problems = self.load_builder_problems()
        problems = [
            ReasonerProblem(
                problem_id=problem.problem_id,
                problem_text=problem.text,
                metadata={
                    "dataset": self.name,
                    "question_id": problem.metadata.get("question_id"),
                    "question_title": problem.metadata.get("question_title", ""),
                    "difficulty": problem.metadata.get("difficulty"),
                    "kc_names": problem.metadata.get("kc_names", []),
                },
            )
            for problem in builder_problems
        ]
        self.load_stats["reasoner_problem_count"] = len(problems)
        return problems

    def _load_transactions(self) -> List[StudentSession]:
        path = Path(self.config.transaction_path)
        if not path.exists():
            raise FileNotFoundError(f"Transaction.csv 不存在: {path}")

        groups: Dict[str, List[CanonicalRecord]] = {}
        total = 0
        skipped = 0
        skipped_hidden = 0
        skipped_null_label = 0
        skipped_missing_core = 0
        missing_kc_records = 0
        missing_kc_questions = set()

        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                total += 1

                is_hidden = str(row.get("is_hidden", "")).strip().lower()
                if is_hidden in ("true", "1", "yes"):
                    skipped += 1
                    skipped_hidden += 1
                    continue

                true_correct = parse_true_correct(row.get("answer_state"))
                if true_correct is None:
                    skipped += 1
                    skipped_null_label += 1
                    continue

                elapsed = parse_elapsed_seconds(row.get(self.config.timestamp_field, ""))
                if elapsed is None:
                    elapsed = parse_elapsed_seconds(row.get("end_time", ""))
                if elapsed is None:
                    elapsed = 0.0

                student_id = str(row.get("student_id", "")).strip()
                question_id = str(row.get("question_id", "")).strip()
                interaction_id = str(row.get("id", "")).strip() or str(total)
                if not student_id or not question_id:
                    skipped += 1
                    skipped_missing_core += 1
                    continue

                kc_list, kc_names = self._resolve_kcs(question_id)
                if not kc_list:
                    missing_kc_records += 1
                    missing_kc_questions.add(question_id)

                choice_id = str(row.get("answer_choice_id", "")).strip()
                choice_info = self.choice_registry.get(choice_id, {})

                record = CanonicalRecord(
                    student_id=student_id,
                    exercise_id=question_id,
                    interaction_id=interaction_id,
                    elapsed_seconds=elapsed,
                    true_correct=true_correct,
                    kc_list=kc_list,
                    kc_names=kc_names,
                    raw={
                        "transaction": dict(row),
                        "choice_metadata": choice_info,
                        "choice_text": choice_info.get("choice_text", ""),
                        "is_correct_choice": choice_info.get("is_correct_choice"),
                        "answer_text": row.get("answer_text", ""),
                        "hint_used": row.get("hint_used", ""),
                        "difficulty_feedback": _safe_float(row.get("difficulty_feedback")),
                        "trust_feedback": _safe_float(row.get("trust_feedback")),
                        "selection_change": row.get("selection_change", ""),
                        "answer_state_raw": row.get("answer_state", ""),
                        "start_time_raw": row.get(self.config.timestamp_field, ""),
                    },
                )
                groups.setdefault(student_id, []).append(record)

        sessions: List[StudentSession] = []
        for student_id in sorted(groups, key=_mixed_id_sort_key):
            records = groups[student_id]
            if records:
                min_elapsed = min(record.elapsed_seconds for record in records)
                if min_elapsed > 1e8:
                    for record in records:
                        record.elapsed_seconds = round(record.elapsed_seconds - min_elapsed, 3)
            records.sort(
                key=lambda record: (
                    record.elapsed_seconds,
                    _mixed_id_sort_key(record.interaction_id),
                )
            )
            sessions.append(StudentSession(student_id=student_id, records=records))

        self.load_stats = {
            "total_rows": total,
            "valid_rows": total - skipped,
            "skipped_rows": skipped,
            "skipped_hidden": skipped_hidden,
            "skipped_null_label": skipped_null_label,
            "skipped_missing_core": skipped_missing_core,
            "missing_kc_records": missing_kc_records,
            "missing_kc_questions": len(missing_kc_questions),
            "missing_kc_question_ids": sorted(missing_kc_questions, key=_mixed_id_sort_key),
            "n_students": len(sessions),
        }
        logger.info(
            "[Transaction] total=%s valid=%s skipped=%s students=%s",
            total,
            total - skipped,
            skipped,
            len(sessions),
        )
        logger.info(
            "[Transaction] skipped_hidden=%s skipped_null_label=%s "
            "skipped_missing_core=%s missing_kc_records=%s missing_kc_questions=%s",
            skipped_hidden,
            skipped_null_label,
            skipped_missing_core,
            missing_kc_records,
            len(missing_kc_questions),
        )
        return sessions


DBEConfig = DBEKT22Config
DBESchemaConverter = DBEKT22Adapter

__all__ = [
    "DBEConfig",
    "DBEKT22Config",
    "DBESchemaConverter",
    "DBEKT22Adapter",
    "CanonicalRecord",
    "ReasonerProblem",
    "StudentSession",
    "parse_elapsed_seconds",
    "parse_true_correct",
]
