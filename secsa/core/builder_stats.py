"""Builder statistics for SECSA graph construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class BuilderStats:
    input_problems: int = 0
    skipped_input_problems: int = 0
    n_l0: int = 0
    n_l1: int = 0
    n_l2_positive: int = 0
    n_l2_negative: int = 0
    n_l3_positive: int = 0
    n_l3_negative: int = 0
    n_traps: int = 0
    n_reused_l3: int = 0
    n_new_l3: int = 0
    n_reused_traps: int = 0
    n_new_traps: int = 0
    n_context_links: int = 0
    n_evidence_links: int = 0
    warnings: List[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
