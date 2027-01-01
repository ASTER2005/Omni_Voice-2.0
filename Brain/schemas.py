"""
Brain/schemas.py
Shared typed data contracts across all Omni_Voice Brain modules.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid


class ComplexityLevel(str, Enum):
    SIMPLE = "simple"
    COMPLEX = "complex"
    VISION = "vision"


class RiskLevel(str, Enum):
    READ_ONLY = "read_only"
    SYSTEM_CONTROL = "system_control"
    NETWORK_EXTERNAL = "network_external"
    DESTRUCTIVE = "destructive"


@dataclass
class BrainRequest:
    speaker_id: str
    raw_text: str
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    image_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntentResult:
    intent: str
    entities: Dict[str, Any] = field(default_factory=dict)
    complexity: ComplexityLevel = ComplexityLevel.SIMPLE
    requires_action: bool = False
    requires_vision: bool = False
    confidence: float = 1.0


@dataclass
class PlanStep:
    step_id: int
    description: str
    action_name: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    target_device: str = "local_pc"
    depends_on: List[int] = field(default_factory=list)


@dataclass
class TaskPlan:
    goal: str
    steps: List[PlanStep] = field(default_factory=list)


@dataclass
class ActionProposal:
    action_name: str
    params: Dict[str, Any] = field(default_factory=dict)
    risk_level: RiskLevel = RiskLevel.READ_ONLY
    target_device: str = "local_pc"
    confidence: float = 1.0
    reason: str = ""


@dataclass
class SecurityVerdict:
    allowed: bool
    reason: str
    requires_confirmation: bool = False
    audit_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    speaker_id: str = ""
    action_name: str = ""
    risk_level: RiskLevel = RiskLevel.READ_ONLY


@dataclass
class ActionResult:
    success: bool
    action_name: str
    output: Any = None
    error: Optional[str] = None
    target_device: str = "local_pc"


@dataclass
class BrainResponse:
    speech_text: str
    actions_taken: List[ActionResult] = field(default_factory=list)
    success: bool = True
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
