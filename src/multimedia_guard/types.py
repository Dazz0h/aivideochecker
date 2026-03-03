from dataclasses import dataclass, field
from typing import Any, Dict, Optional

@dataclass
class ModalityResult:
    """Standard container for a single modality's analysis (e.g., vision, audio)."""
    score: float
    label: str
    details: Dict[str, Any] = field(default_factory=dict)
