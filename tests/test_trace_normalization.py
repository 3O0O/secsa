from dataclasses import dataclass

from secsa.core.traces import normalize_trace_dict


@dataclass
class FakeStepOutput:
    intermediate_result: str
    extracted_variables: dict
    thought: str = ""


def test_normalize_trace_dict_expands_legacy_step_output():
    trace = {
        "execution_steps": [
            {
                "skill_id": "L3_1",
                "skill_name": "Apply definition",
                "output": FakeStepOutput(
                    intermediate_result="answer = Set",
                    extracted_variables={"answer": "Set"},
                ),
            }
        ]
    }

    normalized = normalize_trace_dict(trace)

    step = normalized["execution_steps"][0]
    assert step["result"] == "answer = Set"
    assert step["variables"] == {"answer": "Set"}
    assert step["output"]["intermediate_result"] == "answer = Set"
