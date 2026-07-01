"""Student-context formatting for harnessed learner-response simulation."""

from __future__ import annotations

from secsa.core.harness import Episode


def format_student_context_for_reasoner(episode: Episode) -> str:
    """Summarize prior student evidence without exposing the current label."""

    profile = episode.student_profile
    context_lines = [
        "Student context from previous attempts only.",
        f"Student id: {profile.student_id}",
    ]

    current_kcs = [
        str(label).strip()
        for label in (episode.problem_context.kc_names or [])
        if str(label).strip()
    ]
    if current_kcs:
        context_lines.append("Current knowledge components: " + ", ".join(current_kcs))

    related_kc_aliases = {
        "intersection": {"set", "equality", "difference", "relational algebra"},
        "difference": {"set", "equality", "intersection", "relational algebra"},
        "query": {"select", "dml", "group by", "relational data model"},
        "select": {"query", "dml", "group by"},
        "join": {"relational algebra", "relation", "tuple", "dml"},
        "delete": {"dml", "relation", "tuple"},
    }

    def is_related_kc(label_text: str) -> bool:
        normalized_label = label_text.lower()
        for current in normalized_current:
            aliases = related_kc_aliases.get(current, set())
            if normalized_label in aliases:
                return True
            if any(alias in normalized_label or normalized_label in alias for alias in aliases):
                return True
        return False

    if profile.kc_summary:
        relevant = []
        related = []
        normalized_current = {label.lower() for label in current_kcs}
        for label, stats in profile.kc_summary.items():
            label_text = str(label).strip()
            if not label_text:
                continue
            is_relevant = (
                label_text.lower() in normalized_current
                or any(label_text.lower() in kc or kc in label_text.lower() for kc in normalized_current)
            )
            if is_relevant:
                relevant.append((label_text, stats))
            elif is_related_kc(label_text):
                related.append((label_text, stats))

        if relevant:
            context_lines.append("KC mastery evidence for current knowledge components:")
            for label, stats in relevant[:8]:
                attempts = stats.get("attempts", 0) if isinstance(stats, dict) else 0
                correct = stats.get("correct", 0) if isinstance(stats, dict) else 0
                accuracy = stats.get("accuracy", "") if isinstance(stats, dict) else ""
                accuracy_text = f"{float(accuracy):.2f}" if isinstance(accuracy, (int, float)) else "unknown"
                context_lines.append(f"- {label}: {correct}/{attempts} correct, accuracy={accuracy_text}")
            if related:
                context_lines.append("Related KC evidence:")
                for label, stats in related[:6]:
                    attempts = stats.get("attempts", 0) if isinstance(stats, dict) else 0
                    correct = stats.get("correct", 0) if isinstance(stats, dict) else 0
                    accuracy = stats.get("accuracy", "") if isinstance(stats, dict) else ""
                    accuracy_text = f"{float(accuracy):.2f}" if isinstance(accuracy, (int, float)) else "unknown"
                    context_lines.append(f"- {label}: {correct}/{attempts} correct, accuracy={accuracy_text}")
        else:
            total_attempts = 0
            total_correct = 0
            for stats in profile.kc_summary.values():
                if not isinstance(stats, dict):
                    continue
                total_attempts += int(stats.get("attempts", 0) or 0)
                total_correct += int(stats.get("correct", 0) or 0)
            accuracy_text = (
                f"{(total_correct / total_attempts):.2f}"
                if total_attempts
                else "unknown"
            )
            context_lines.append(
                "No prior KC record directly matches the current knowledge components; "
                f"overall prior accuracy={accuracy_text}. Treat unrelated history as weak evidence."
            )
            if related:
                context_lines.append("Related KC evidence:")
                for label, stats in related[:6]:
                    attempts = stats.get("attempts", 0) if isinstance(stats, dict) else 0
                    correct = stats.get("correct", 0) if isinstance(stats, dict) else 0
                    accuracy = stats.get("accuracy", "") if isinstance(stats, dict) else ""
                    accuracy_text = f"{float(accuracy):.2f}" if isinstance(accuracy, (int, float)) else "unknown"
                    context_lines.append(f"- {label}: {correct}/{attempts} correct, accuracy={accuracy_text}")

    history = list(profile.history or [])
    normalized_current = {label.lower() for label in current_kcs}
    relevant_history = []
    if normalized_current:
        for item in history:
            labels = [str(kc).strip().lower() for kc in item.get("kc_names", [])]
            if any(label in normalized_current for label in labels):
                relevant_history.append(item)
    recent_history = (relevant_history or history)[-4:]
    if recent_history:
        context_lines.append("Recent previous attempts:")
        for item in recent_history:
            kc_names = ", ".join(str(kc) for kc in item.get("kc_names", []) if str(kc).strip())
            selected = str(item.get("selected_choice_text", "")).strip()
            correctness = "correct" if bool(item.get("true_correct", False)) else "incorrect"
            problem_id = str(item.get("problem_id") or item.get("exercise_id") or "").strip()
            line = f"- {problem_id or 'previous'}"
            if kc_names:
                line += f" [{kc_names}]"
            line += f": {correctness}"
            if selected:
                line += f", selected {selected[:120]}"
            context_lines.append(line)

    context_lines.append(
        "Use this evidence to simulate the student's likely next selected choice, "
        "including stable misconceptions; do not reveal or use the current ground truth."
    )
    return "\n".join(context_lines)

