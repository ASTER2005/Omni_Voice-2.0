"""
Brain/Decision_Engine/decision.py
Evaluates PlanSteps and selects optimal ActionProposals using a weighted matrix.
"""

from typing import Dict

from Brain.schemas import ActionProposal, PlanStep, RiskLevel


ACTION_RISK_MAP: Dict[str, RiskLevel] = {
    "get_time": RiskLevel.READ_ONLY,
    "get_date": RiskLevel.READ_ONLY,
    "system_status": RiskLevel.READ_ONLY,
    "identity_query": RiskLevel.READ_ONLY,
    "vision_analyze": RiskLevel.READ_ONLY,
    "general_query": RiskLevel.READ_ONLY,
    "remember_fact": RiskLevel.SYSTEM_CONTROL,
    "open_app": RiskLevel.SYSTEM_CONTROL,
    "delete_file": RiskLevel.DESTRUCTIVE,
}


class DecisionEngine:
    """
    Converts PlanSteps into scored ActionProposals with assigned RiskLevels.
    """

    def __init__(self):
        self.risk_weights: Dict[RiskLevel, float] = {
            RiskLevel.READ_ONLY: 0.0,
            RiskLevel.SYSTEM_CONTROL: 0.15,
            RiskLevel.NETWORK_EXTERNAL: 0.25,
            RiskLevel.DESTRUCTIVE: 0.5,
        }

    def propose(self, step: PlanStep, base_confidence: float = 0.9) -> ActionProposal:
        action_name = step.action_name or "general_query"
        risk = ACTION_RISK_MAP.get(action_name, RiskLevel.SYSTEM_CONTROL)
        penalty = self.risk_weights.get(risk, 0.2)
        score = max(0.0, round(base_confidence - penalty, 3))

        return ActionProposal(
            action_name=action_name,
            params=dict(step.params),
            risk_level=risk,
            target_device=step.target_device,
            confidence=score,
            reason=f"Selected '{action_name}' (score={score}, risk={risk.value})",
        )
