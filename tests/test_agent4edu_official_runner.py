import json
import textwrap
from pathlib import Path

import pytest

from experiments.run_agent4edu_official import (
    build_agent4edu_command,
    build_agent4edu_subprocess_env,
    run_agent4edu_official,
)


def _write_fake_agent4edu(root: Path):
    code_dir = root / "Code"
    code_dir.mkdir(parents=True)
    (code_dir / "main.py").write_text(
        textwrap.dedent(
            """
            import argparse
            import json
            import os
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--data-dir", required=True)
            parser.add_argument("--result-dir", required=True)
            parser.add_argument("--students", default="0")
            parser.add_argument("--max-steps", default="0")
            parser.add_argument("--llm-provider", default="mock")
            args = parser.parse_args()

            rows = json.loads((Path(args.data_dir) / "stu_logs.json").read_text(encoding="utf-8"))
            selected = [int(item) for item in args.students.split(",") if item]
            for row_index in selected:
                row = rows[row_index]
                student_dir = Path(args.result_dir) / f"student_{row['user_id']}"
                student_dir.mkdir(parents=True, exist_ok=True)
                target = row["logs"][-1]
                actions = [
                    {"exercise_id": "history_only", "parsed_response": {"task3": "history", "task4": "Yes"}},
                    {
                        "exercise_id": target["exer_id"],
                        "parsed_response": {
                            "task3": "User security clearance and Data classification",
                            "task4": "Yes",
                        },
                    },
                ]
                (student_dir / "actions.json").write_text(json.dumps(actions), encoding="utf-8")
            (Path(args.result_dir) / "env_probe.json").write_text(json.dumps({
                "llm_provider_arg": args.llm_provider,
                "agent4edu_provider": os.environ.get("AGENT4EDU_LLM_PROVIDER", ""),
                "agent4edu_model": os.environ.get("AGENT4EDU_LLM_MODEL", ""),
                "agent4edu_timeout": os.environ.get("AGENT4EDU_LLM_TIMEOUT_SECONDS", ""),
                "agent4edu_retries": os.environ.get("AGENT4EDU_LLM_MAX_RETRIES", ""),
                "openai_base_url": os.environ.get("OPENAI_BASE_URL", ""),
                "openai_api_key_set": bool(os.environ.get("OPENAI_API_KEY", "")),
            }), encoding="utf-8")
            print("fake agent4edu complete")
            """
        ).strip(),
        encoding="utf-8",
    )


def test_build_agent4edu_command_uses_official_main():
    command = build_agent4edu_command(
        agent4edu_root="/repo/Agent4Edu",
        data_dir="/data",
        result_dir="/results",
        students="0",
        max_steps=0,
        llm_provider="mock",
        python_executable="python",
    )

    assert command[:2] == ["python", "/repo/Agent4Edu/Code/main.py"]
    assert "--data-dir" in command
    assert "--llm-provider" in command


def test_build_agent4edu_subprocess_env_maps_deepseek_config(monkeypatch):
    monkeypatch.setenv("SECSA_LLM_API_KEY", "unit-key")

    env, provider, metadata = build_agent4edu_subprocess_env(
        llm_provider="deepseek",
        llm_model="deepseek-v4-flash",
        llm_base_url="https://api.deepseek.com",
        llm_thinking="disabled",
        llm_timeout_seconds="45",
        llm_max_retries="2",
        base_env={},
    )

    assert provider == "deepseek"
    assert env["AGENT4EDU_LLM_PROVIDER"] == "deepseek"
    assert env["AGENT4EDU_LLM_MODEL"] == "deepseek-v4-flash"
    assert env["AGENT4EDU_LLM_TIMEOUT_SECONDS"] == "45.0"
    assert env["AGENT4EDU_LLM_MAX_RETRIES"] == "2"
    assert env["OPENAI_BASE_URL"] == "https://api.deepseek.com"
    assert env["OPENAI_API_KEY"] == "unit-key"
    assert metadata["api_key_configured"] is True
    assert "unit-key" not in str(metadata)


def test_run_agent4edu_official_with_fake_repo(tmp_path):
    fake_root = tmp_path / "Agent4Edu"
    export_dir = tmp_path / "export"
    result_dir = tmp_path / "results"
    run_dir = tmp_path / "run"
    _write_fake_agent4edu(fake_root)

    result = run_agent4edu_official(
        agent4edu_root=fake_root,
        export_dir=export_dir,
        result_dir=result_dir,
        max_episodes=50,
        students="0",
        run_dir=run_dir,
    )

    assert result["summary"]["baseline"] == "agent4edu"
    assert result["summary"]["n_imported_results"] == 2
    assert result["summary"]["n_matched"] == 1
    assert result["packets"][0]["run_result"]["predicted_choice"] == "C"
    assert (run_dir / "manifest.json").exists()


def test_run_agent4edu_official_expands_all_students_in_batches(tmp_path):
    fake_root = tmp_path / "Agent4Edu"
    export_dir = tmp_path / "export"
    result_dir = tmp_path / "results"
    run_dir = tmp_path / "run"
    _write_fake_agent4edu(fake_root)

    result = run_agent4edu_official(
        agent4edu_root=fake_root,
        export_dir=export_dir,
        result_dir=result_dir,
        max_episodes=50,
        students="all",
        student_batch_size=2,
        llm_provider="deepseek",
        run_dir=run_dir,
    )

    assert result["summary"]["n_eval"] == 5
    assert result["summary"]["n_matched"] == 5
    assert result["summary"]["n_official_batches"] == 3
    assert result["summary"]["llm_provider"] == "deepseek"


def test_run_agent4edu_official_passes_resolved_llm_env(tmp_path, monkeypatch):
    fake_root = tmp_path / "Agent4Edu"
    export_dir = tmp_path / "export"
    result_dir = tmp_path / "results"
    _write_fake_agent4edu(fake_root)
    monkeypatch.setenv("SECSA_LLM_API_KEY", "unit-key")

    result = run_agent4edu_official(
        agent4edu_root=fake_root,
        export_dir=export_dir,
        result_dir=result_dir,
        max_episodes=50,
        students="0",
        llm_provider="deepseek",
        llm_model="deepseek-v4-flash",
        llm_base_url="https://api.deepseek.com",
        llm_timeout_seconds="45",
        llm_max_retries="2",
    )

    probe = json.loads((result_dir / "env_probe.json").read_text(encoding="utf-8"))
    assert probe["llm_provider_arg"] == "deepseek"
    assert probe["agent4edu_provider"] == "deepseek"
    assert probe["agent4edu_model"] == "deepseek-v4-flash"
    assert probe["agent4edu_timeout"] == "45.0"
    assert probe["agent4edu_retries"] == "2"
    assert probe["openai_base_url"] == "https://api.deepseek.com"
    assert probe["openai_api_key_set"] is True
    assert result["summary"]["llm"]["api_key_configured"] is True


def test_run_agent4edu_official_enforces_match_coverage_gate(tmp_path):
    fake_root = tmp_path / "Agent4Edu"
    export_dir = tmp_path / "export"
    result_dir = tmp_path / "results"
    _write_fake_agent4edu(fake_root)

    with pytest.raises(RuntimeError, match="match_coverage"):
        run_agent4edu_official(
            agent4edu_root=fake_root,
            export_dir=export_dir,
            result_dir=result_dir,
            max_episodes=50,
            students="0",
            min_match_rate=0.95,
        )
