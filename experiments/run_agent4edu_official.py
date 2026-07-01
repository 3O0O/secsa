"""Export DBE data, run official Agent4Edu, and import evaluation packets."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from experiments.export_agent4edu_dbe import export_agent4edu_dbe
from experiments.import_agent4edu_results import evaluate_agent4edu_results
from experiments.quality_gates import (
    build_match_coverage_check,
    build_prediction_coverage_checks,
    enforce_quality_checks,
)
from secsa.core.artifacts import write_json, write_jsonl, write_run_bundle
from secsa.core.llm_backends import LLMBackendConfig


def build_agent4edu_command(
    *,
    agent4edu_root: str | Path,
    data_dir: str | Path,
    result_dir: str | Path,
    students: str,
    max_steps: int,
    llm_provider: str,
    python_executable: str = sys.executable,
) -> list[str]:
    main_py = Path(agent4edu_root) / "Code" / "main.py"
    command = [
        python_executable,
        str(main_py),
        "--data-dir",
        str(Path(data_dir).resolve()),
        "--result-dir",
        str(Path(result_dir).resolve()),
        "--students",
        students,
        "--max-steps",
        str(max_steps),
    ]
    if llm_provider:
        command.extend(["--llm-provider", llm_provider])
    return command


def build_agent4edu_subprocess_env(
    *,
    llm_provider: str = "mock",
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key_envs: str | list[str] | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], str, dict]:
    """Map SECSA's unified LLM config onto official Agent4Edu's env contract."""

    env = dict(base_env or os.environ)
    requested_provider = str(
        llm_provider
        or env.get("AGENT4EDU_LLM_PROVIDER")
        or env.get("SECSA_LLM_PROVIDER")
        or "mock"
    ).strip().lower()

    if requested_provider in {"", "mock"}:
        env["AGENT4EDU_LLM_PROVIDER"] = "mock"
        return env, "mock", {
            "provider": "mock",
            "model": "",
            "base_url": "",
            "temperature": None,
            "reasoning_effort": "",
            "thinking": "",
            "timeout_seconds": None,
            "max_retries": 0,
            "api_key_configured": False,
            "api_key_envs": [],
        }

    config = LLMBackendConfig.from_env(
        provider=requested_provider,
        model=llm_model,
        base_url=llm_base_url,
        api_key_envs=llm_api_key_envs,
        temperature=llm_temperature,
        reasoning_effort=llm_reasoning_effort,
        thinking=llm_thinking,
        timeout_seconds=llm_timeout_seconds,
        max_retries=llm_max_retries,
    )
    env["AGENT4EDU_LLM_PROVIDER"] = config.provider
    env["AGENT4EDU_LLM_MODEL"] = config.model
    env["AGENT4EDU_OPENAI_MODEL"] = config.model
    env["AGENT4EDU_LLM_TEMPERATURE"] = str(config.temperature)
    env["AGENT4EDU_LLM_REASONING_EFFORT"] = config.reasoning_effort
    env["AGENT4EDU_LLM_THINKING"] = config.thinking
    env["AGENT4EDU_LLM_TIMEOUT_SECONDS"] = str(config.timeout_seconds)
    env["AGENT4EDU_LLM_MAX_RETRIES"] = str(config.max_retries)
    env["OPENAI_API_KEY"] = config.api_key
    env["OPENAI_BASE_URL"] = config.base_url
    return env, config.provider, config.public_metadata()


def _student_batches(students: str, *, n_eval: int, batch_size: int) -> list[str]:
    normalized = str(students or "").strip()
    if normalized.lower() == "all":
        selected = [str(index) for index in range(max(0, int(n_eval)))]
    else:
        selected = [item.strip() for item in normalized.split(",") if item.strip()]

    if not selected:
        raise ValueError("No Agent4Edu students selected. Use a comma list or 'all'.")

    size = max(1, int(batch_size))
    return [
        ",".join(selected[index:index + size])
        for index in range(0, len(selected), size)
    ]


def run_agent4edu_official(
    *,
    agent4edu_root: str | Path,
    export_dir: str | Path,
    result_dir: str | Path,
    max_episodes: int | None = 1000,
    min_history: int = 0,
    eval_split: str = "test",
    students: str = "0",
    student_batch_size: int = 100,
    max_steps: int = 0,
    llm_provider: str = "mock",
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    llm_api_key_envs: str | list[str] | None = None,
    llm_temperature: float | str | None = None,
    llm_reasoning_effort: str | None = None,
    llm_thinking: str | None = None,
    llm_timeout_seconds: float | str | None = None,
    llm_max_retries: int | str | None = None,
    include_groups: bool = False,
    run_dir: str | Path | None = None,
    python_executable: str = sys.executable,
    save_packets: bool = True,
    min_match_rate: float | None = None,
    min_choice_prediction_rate: float | None = None,
    min_correctness_prediction_rate: float | None = None,
) -> dict:
    official_main = Path(agent4edu_root) / "Code" / "main.py"
    if not official_main.exists():
        raise FileNotFoundError(f"Agent4Edu official entrypoint not found: {official_main}")

    export_summary = export_agent4edu_dbe(
        output_dir=export_dir,
        max_episodes=max_episodes,
        min_history=min_history,
        eval_split=eval_split,
    )
    data_dir = Path(export_dir) / "official_eval"
    agent_env, official_llm_provider, llm_metadata = build_agent4edu_subprocess_env(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key_envs=llm_api_key_envs,
        llm_temperature=llm_temperature,
        llm_reasoning_effort=llm_reasoning_effort,
        llm_thinking=llm_thinking,
        llm_timeout_seconds=llm_timeout_seconds,
        llm_max_retries=llm_max_retries,
    )
    commands = []
    completed_runs = []
    for batch_index, student_batch in enumerate(
        _student_batches(
            students,
            n_eval=int(export_summary.get("n_eval", 0)),
            batch_size=student_batch_size,
        )
    ):
        command = build_agent4edu_command(
            agent4edu_root=agent4edu_root,
            data_dir=data_dir,
            result_dir=result_dir,
            students=student_batch,
            max_steps=max_steps,
            llm_provider=official_llm_provider,
            python_executable=python_executable,
        )
        commands.append(command)
        completed = subprocess.run(
            command,
            cwd=str(Path(agent4edu_root) / "Code"),
            text=True,
            capture_output=True,
            check=False,
            env=agent_env,
        )
        completed_runs.append(completed)
        if completed.returncode != 0:
            raise RuntimeError(
                "Agent4Edu official run failed with exit code "
                f"{completed.returncode} for batch {batch_index} "
                f"students={student_batch[:200]}\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )

    imported = evaluate_agent4edu_results(
        results_path=result_dir,
        max_episodes=max_episodes,
        min_history=min_history,
        eval_split=eval_split,
        include_groups=include_groups,
    )
    imported["summary"].update(
        {
            "agent4edu_root": str(agent4edu_root),
            "export_dir": str(export_dir),
            "official_result_dir": str(result_dir),
            "students": students,
            "student_batch_size": student_batch_size,
            "n_official_batches": len(commands),
            "llm_provider": official_llm_provider,
            "llm": llm_metadata,
            "official_command": commands[0] if commands else [],
            "official_commands": commands,
            "official_stdout_preview": "\n".join(item.stdout for item in completed_runs)[-2000:],
            "official_stderr_preview": "\n".join(item.stderr for item in completed_runs)[-2000:],
            "export_summary": export_summary,
        }
    )
    quality_gates = []
    quality_gates.extend(
        build_match_coverage_check(
            imported["summary"],
            run_label="agent4edu",
            min_match_rate=min_match_rate,
        )
    )
    quality_gates.extend(
        build_prediction_coverage_checks(
            imported["summary"],
            run_label="agent4edu",
            min_choice_prediction_rate=min_choice_prediction_rate,
            min_correctness_prediction_rate=min_correctness_prediction_rate,
        )
    )
    if quality_gates:
        imported["summary"]["quality_gates"] = quality_gates
        enforce_quality_checks(quality_gates)
    if run_dir:
        write_run_bundle(
            Path(run_dir),
            summary=imported["summary"],
            packets=imported["packets"],
            config={
                "agent4edu_root": str(agent4edu_root),
                "export_dir": str(export_dir),
                "result_dir": str(result_dir),
                "max_episodes": max_episodes,
                "min_history": min_history,
                "eval_split": eval_split,
                "students": students,
                "student_batch_size": student_batch_size,
                "max_steps": max_steps,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_base_url": llm_base_url,
                "llm_api_key_envs": llm_api_key_envs,
                "llm_temperature": llm_temperature,
                "llm_reasoning_effort": llm_reasoning_effort,
                "llm_thinking": llm_thinking,
                "llm_timeout_seconds": llm_timeout_seconds,
                "llm_max_retries": llm_max_retries,
                "save_packets": save_packets,
                "min_match_rate": min_match_rate,
                "min_choice_prediction_rate": min_choice_prediction_rate,
                "min_correctness_prediction_rate": min_correctness_prediction_rate,
            },
            write_packets=save_packets,
        )
    return imported


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent4edu-root", required=True)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--max-episodes", type=int, default=1000)
    parser.add_argument("--min-history", type=int, default=0)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--students", default="0")
    parser.add_argument("--student-batch-size", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--llm-provider", default="mock")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-api-key-envs", default="")
    parser.add_argument("--llm-temperature", default="")
    parser.add_argument("--llm-reasoning-effort", default="")
    parser.add_argument("--llm-thinking", choices=("", "enabled", "disabled"), default="")
    parser.add_argument("--llm-timeout-seconds", default="")
    parser.add_argument("--llm-max-retries", default="")
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--include-groups", action="store_true")
    parser.add_argument("--no-save-packets", action="store_true")
    parser.add_argument("--min-match-rate", type=float, default=0.0)
    parser.add_argument("--min-choice-prediction-rate", type=float, default=0.0)
    parser.add_argument("--min-correctness-prediction-rate", type=float, default=0.0)
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--packets-output", default="")
    parser.add_argument("--run-dir", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_agent4edu_official(
        agent4edu_root=args.agent4edu_root,
        export_dir=args.export_dir,
        result_dir=args.result_dir,
        max_episodes=args.max_episodes,
        min_history=args.min_history,
        eval_split=args.eval_split,
        students=args.students,
        student_batch_size=args.student_batch_size,
        max_steps=args.max_steps,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model or None,
        llm_base_url=args.llm_base_url or None,
        llm_api_key_envs=args.llm_api_key_envs or None,
        llm_temperature=args.llm_temperature or None,
        llm_reasoning_effort=args.llm_reasoning_effort or None,
        llm_thinking=args.llm_thinking or None,
        llm_timeout_seconds=args.llm_timeout_seconds or None,
        llm_max_retries=args.llm_max_retries or None,
        python_executable=args.python_executable,
        include_groups=args.include_groups,
        run_dir=args.run_dir or None,
        save_packets=not args.no_save_packets,
        min_match_rate=args.min_match_rate,
        min_choice_prediction_rate=args.min_choice_prediction_rate,
        min_correctness_prediction_rate=args.min_correctness_prediction_rate,
    )

    if args.summary_output:
        write_json(Path(args.summary_output), result["summary"])

    if args.packets_output:
        write_jsonl(Path(args.packets_output), result["packets"])

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
