"""Agent4Edu export/import helpers for SECSA harness episodes."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from secsa.core.artifacts import write_json, write_jsonl
from secsa.core.harness import AgentRunResult, Episode


AGENT4EDU_CASES_FILE = "secsa_eval_cases.jsonl"
AGENT4EDU_TRUTH_FILE = "secsa_eval_truth.jsonl"
AGENT4EDU_OFFICIAL_EVAL_DIR = "official_eval"


def _choice_lines(episode: Episode) -> List[str]:
    lines = []
    for choice in episode.problem_context.choices:
        choice_id = str(choice.get("id", "")).strip()
        choice_text = str(choice.get("text", "")).strip()
        if choice_id and choice_text:
            lines.append(f"{choice_id}. {choice_text}")
        elif choice_text:
            lines.append(choice_text)
    return lines


def _primary_kc_name(episode: Episode) -> str:
    names = episode.problem_context.kc_names or episode.problem_context.kc_ids
    return str(names[0]) if names else "unknown"


def _concept_index(episodes: Iterable[Episode]) -> Dict[str, int]:
    concepts = sorted(
        {
            str(label)
            for episode in episodes
            for label in (episode.problem_context.kc_names or episode.problem_context.kc_ids or ["unknown"])
        }
    )
    return {
        concept: index
        for index, concept in enumerate(concepts)
    }


def agent4edu_log_from_episode(
    episode: Episode,
    concept_to_id: Mapping[str, int],
    *,
    include_response: bool,
) -> Dict[str, Any]:
    kc_name = _primary_kc_name(episode)
    analysis = episode.problem_context.metadata.get("explanation", "") if include_response else ""
    log = {
        "user_id": episode.student_profile.student_id,
        "exer_id": episode.problem_context.problem_id,
        "interaction_id": episode.metadata.get("interaction_id", episode.episode_id),
        "knowledge_code": concept_to_id.get(kc_name, 0),
        "know_name": kc_name,
        "exer_content": episode.problem_context.problem_text,
        "exer_option": "\n".join(_choice_lines(episode)),
        "exer_analysis": analysis,
        "metadata": {
            "episode_id": episode.episode_id,
            "split": episode.split,
            "kc_names": episode.problem_context.kc_names,
            "kc_ids": episode.problem_context.kc_ids,
        },
    }
    if include_response:
        log.update(
            {
                "score": 1 if bool(episode.ground_truth.get("true_correct", False)) else 0,
                "student_answer": episode.ground_truth.get("selected_choice_text", ""),
                "answer_choice_id": episode.ground_truth.get("selected_choice_id", ""),
                "exer_answer": episode.ground_truth.get("answer_text")
                or episode.ground_truth.get("selected_choice_text", ""),
            }
        )
    return log


def _student_logs(train_episodes: Sequence[Episode], concept_to_id: Mapping[str, int]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for episode in train_episodes:
        grouped[episode.student_profile.student_id].append(
            agent4edu_log_from_episode(episode, concept_to_id, include_response=True)
        )
    return [
        {
            "user_id": student_id,
            "logs": logs,
        }
        for student_id, logs in sorted(grouped.items())
    ]


def _profile_rows_from_grouped_episodes(grouped: Dict[str, List[Episode]]) -> Dict[str, str]:
    max_activity = max((len(episodes) for episodes in grouped.values()), default=1)
    max_diversity = max(
        (
            len({_primary_kc_name(episode) for episode in episodes})
            for episodes in grouped.values()
        ),
        default=1,
    )
    profiles: Dict[str, str] = {}
    for student_id, episodes in sorted(grouped.items()):
        n = len(episodes)
        correct = sum(1 for episode in episodes if episode.ground_truth.get("true_correct"))
        concepts = [
            _primary_kc_name(episode)
            for episode in episodes
        ]
        concept_counts: Dict[str, int] = defaultdict(int)
        for concept in concepts:
            concept_counts[concept] += 1
        profiles[str(student_id)] = _profile_row(
            student_id=str(student_id),
            activity_count=n,
            max_activity=max_activity,
            diversity_count=len(set(concepts)),
            max_diversity=max_diversity,
            preference=max(concept_counts, key=concept_counts.get) if concept_counts else "unknown",
            success_rate=correct / n if n else 0.0,
        )
    return profiles


def _profile_rows(train_episodes: Sequence[Episode]) -> Dict[str, str]:
    grouped: Dict[str, List[Episode]] = defaultdict(list)
    for episode in train_episodes:
        grouped[episode.student_profile.student_id].append(episode)
    return _profile_rows_from_grouped_episodes(grouped)


def _profile_row(
    *,
    student_id: str,
    activity_count: int,
    max_activity: int,
    diversity_count: int,
    max_diversity: int,
    preference: str,
    success_rate: float,
) -> str:
    activity_ratio = activity_count / max_activity if max_activity else 0.0
    diversity_ratio = diversity_count / max_diversity if max_diversity else 0.0
    return "\t".join(
        [
            str(student_id),
            f"{activity_ratio:.6f}",
            f"{diversity_ratio:.6f}",
            preference,
            f"{success_rate:.6f}",
            "0.000000",
        ]
    )


def _official_target_log(episode: Episode, concept_to_id: Mapping[str, int]) -> Dict[str, Any]:
    log = agent4edu_log_from_episode(episode, concept_to_id, include_response=False)
    log.update(
        {
            "exer_id": episode.episode_id,
            "score": 1 if bool(episode.ground_truth.get("true_correct", False)) else 0,
            "student_answer": "",
            "answer_choice_id": "",
            "exer_answer": "",
            "exer_analysis": "",
        }
    )
    log["metadata"] = {
        **log.get("metadata", {}),
        "agent4edu_eval_target": True,
        "original_problem_id": episode.problem_context.problem_id,
    }
    return log


def _official_eval_rows(
    train_episodes: Sequence[Episode],
    eval_episodes: Sequence[Episode],
    concept_to_id: Mapping[str, int],
) -> tuple[List[Dict[str, Any]], Dict[str, str], List[Dict[str, Any]]]:
    train_logs_by_student: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for episode in train_episodes:
        train_logs_by_student[episode.student_profile.student_id].append(
            agent4edu_log_from_episode(episode, concept_to_id, include_response=True)
        )

    profiles: Dict[str, str] = {}
    rows: List[Dict[str, Any]] = []
    index: List[Dict[str, Any]] = []
    profile_specs: List[Dict[str, Any]] = []
    max_activity = max(
        (len(train_logs_by_student.get(episode.student_profile.student_id, [])) + 1 for episode in eval_episodes),
        default=1,
    )
    max_diversity = 1

    for synthetic_id, episode in enumerate(eval_episodes):
        history_logs = deepcopy(train_logs_by_student.get(episode.student_profile.student_id, []))
        target_log = _official_target_log(episode, concept_to_id)
        logs = history_logs + [target_log]
        concepts = [str(log.get("know_name", "unknown")) for log in logs]
        max_diversity = max(max_diversity, len(set(concepts)))
        correct_history = [
            int(log.get("score", 0))
            for log in history_logs
            if "score" in log
        ]
        preference_counts: Dict[str, int] = defaultdict(int)
        for concept in concepts:
            preference_counts[concept] += 1
        profile_specs.append(
            {
                "student_id": str(synthetic_id),
                "activity_count": len(logs),
                "diversity_count": len(set(concepts)),
                "preference": max(preference_counts, key=preference_counts.get) if preference_counts else "unknown",
                "success_rate": sum(correct_history) / len(correct_history) if correct_history else 0.0,
            }
        )
        rows.append(
            {
                "user_id": str(synthetic_id),
                "logs": logs,
            }
        )
        index.append(
            {
                "synthetic_user_id": str(synthetic_id),
                "row_index": synthetic_id,
                "original_student_id": episode.student_profile.student_id,
                "target_episode_id": episode.episode_id,
                "target_log_index": len(logs) - 1,
            }
        )

    profiles = {
        spec["student_id"]: _profile_row(
            student_id=spec["student_id"],
            activity_count=spec["activity_count"],
            max_activity=max_activity,
            diversity_count=spec["diversity_count"],
            max_diversity=max_diversity,
            preference=spec["preference"],
            success_rate=spec["success_rate"],
        )
        for spec in profile_specs
    }
    return rows, profiles, index


def _course_map(concept_to_id: Mapping[str, int], course_name: str) -> Dict[str, str]:
    return {
        concept: course_name
        for concept in concept_to_id
    }


def _write_official_eval_dir(
    output_path: Path,
    train_episodes: Sequence[Episode],
    eval_episodes: Sequence[Episode],
    concept_to_id: Mapping[str, int],
    *,
    course_name: str,
) -> Dict[str, Path]:
    official_dir = output_path / AGENT4EDU_OFFICIAL_EVAL_DIR
    official_dir.mkdir(parents=True, exist_ok=True)
    rows, profiles, index = _official_eval_rows(train_episodes, eval_episodes, concept_to_id)
    return {
        "official_eval_dir": official_dir,
        "official_stu_logs": write_json(official_dir / "stu_logs.json", rows),
        "official_profile": write_json(official_dir / "profile.json", profiles),
        "official_know_name_list": write_json(official_dir / "know_name_list.json", concept_to_id),
        "official_know_course_list": write_json(
            official_dir / "know_course_list.json",
            _course_map(concept_to_id, course_name),
        ),
        "official_kcg": write_json(official_dir / "kcg.json", []),
        "official_eval_index": write_jsonl(official_dir / "secsa_eval_index.jsonl", index),
    }


def _artifact_files(paths: Mapping[str, Path], base_path: Path) -> Dict[str, str]:
    artifact_files: Dict[str, str] = {}
    for key, path in paths.items():
        try:
            artifact_files[key] = str(path.relative_to(base_path))
        except ValueError:
            artifact_files[key] = str(path)
    return artifact_files


def export_agent4edu_dataset(
    train_episodes: Sequence[Episode],
    eval_episodes: Sequence[Episode],
    output_dir: str | Path,
    *,
    course_name: str = "database systems",
) -> Dict[str, Path]:
    """Export generic harness episodes built from DBE-KT22 into Agent4Edu artifacts."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    all_episodes = list(train_episodes) + list(eval_episodes)
    concept_to_id = _concept_index(all_episodes)

    paths = {
        "stu_logs": write_json(output_path / "stu_logs.json", _student_logs(train_episodes, concept_to_id)),
        "profile": write_json(output_path / "profile.json", _profile_rows(train_episodes)),
        "know_name_list": write_json(output_path / "know_name_list.json", concept_to_id),
        "know_course_list": write_json(
            output_path / "know_course_list.json",
            _course_map(concept_to_id, course_name),
        ),
        "kcg": write_json(output_path / "kcg.json", []),
        "cases": write_jsonl(
            output_path / AGENT4EDU_CASES_FILE,
            [
                {
                    "episode_id": episode.episode_id,
                    "user_id": episode.student_profile.student_id,
                    "target": agent4edu_log_from_episode(episode, concept_to_id, include_response=False),
                }
                for episode in eval_episodes
            ],
        ),
        "truth": write_jsonl(
            output_path / AGENT4EDU_TRUTH_FILE,
            [
                {
                    "episode_id": episode.episode_id,
                    "ground_truth": episode.ground_truth,
                }
                for episode in eval_episodes
            ],
        ),
    }
    paths.update(
        _write_official_eval_dir(
            output_path,
            train_episodes,
            eval_episodes,
            concept_to_id,
            course_name=course_name,
        )
    )
    paths["manifest"] = write_json(
        output_path / "manifest.json",
        {
            "schema_version": "secsa.agent4edu_export.v1",
            "dataset": "dbe_kt22",
            "course_name": course_name,
            "n_train": len(train_episodes),
            "n_eval": len(eval_episodes),
            "artifact_files": _artifact_files(paths, output_path),
        },
    )
    return paths


def _as_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "correct", "yes", "1", "right"}:
        return True
    if normalized in {"false", "incorrect", "no", "0", "wrong"}:
        return False
    return None


def _load_records(path: str | Path) -> List[Dict[str, Any]]:
    input_path = Path(path)
    if input_path.is_dir():
        records: List[Dict[str, Any]] = []
        action_files = sorted(input_path.glob("student_*/actions.json"))
        if (input_path / "actions.json").exists():
            action_files.append(input_path / "actions.json")
        for action_file in action_files:
            records.extend(_load_records(action_file))
        return records

    with open(input_path, "r", encoding="utf-8") as handle:
        if str(input_path).endswith(".jsonl"):
            return [
                json.loads(line)
                for line in handle
                if line.strip()
            ]
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("records", "results", "actions", "predictions"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def agent4edu_record_to_run_result(record: Dict[str, Any]) -> AgentRunResult:
    parsed = record.get("parsed_response") if isinstance(record.get("parsed_response"), dict) else {}
    episode_id = str(
        record.get("episode_id")
        or record.get("task_id")
        or record.get("exercise_id")
        or ""
    )
    if "predicted_correct" in record:
        predicted_correct_raw = record.get("predicted_correct")
    elif "correct" in record:
        predicted_correct_raw = record.get("correct")
    elif parsed:
        predicted_correct_raw = parsed.get("task4")
    else:
        predicted_correct_raw = record.get("score")
    predicted_correct = _as_bool(predicted_correct_raw)

    predicted_choice = str(
        record.get("predicted_choice")
        or record.get("selected_choice")
        or record.get("student_answer")
        or record.get("answer")
        or (parsed.get("task3") if parsed else "")
        or ""
    ).strip()
    final_answer = str(
        record.get("final_answer")
        or record.get("response")
        or record.get("reasoning")
        or (parsed.get("task3") if parsed else "")
        or ""
    ).strip()
    if not final_answer:
        final_answer = predicted_choice
    return AgentRunResult(
        episode_id=episode_id,
        agent_name="agent4edu",
        predicted_correct=predicted_correct,
        predicted_choice=predicted_choice,
        final_answer=final_answer,
        trace={"agent4edu_record": record},
        runtime={"status": "imported"},
    )


def import_agent4edu_results(path: str | Path) -> List[AgentRunResult]:
    return [
        agent4edu_record_to_run_result(record)
        for record in _load_records(path)
    ]
