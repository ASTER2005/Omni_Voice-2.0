"""
Brain/Security_Layer/security.py
Risk-tiered RBAC policy enforcement and append-only audit logging.
Must validate every action before Execution_Engine runs it.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import yaml

from Brain.schemas import ActionProposal, RiskLevel, SecurityVerdict


DEFAULT_CONFIG_PATH = "c:/AI_Automation/Brain/config.yaml"


class SecurityLayer:
    """
    Handles permission gating, risk-tier validation, confirmation checks,
    and audit logging for Omni_Voice Brain.
    """

    def __init__(self, cfg_path: str = DEFAULT_CONFIG_PATH):
        self.cfg_path = cfg_path
        cfg = self._load_cfg(cfg_path)
        sec_cfg = cfg.get("security", {})

        self.audit_log_path = Path(
            sec_cfg.get("audit_log_path", "c:/AI_Automation/Brain/Security_Layer/audit.log")
        )
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.confirm_risk_levels = {
            RiskLevel(r) for r in sec_cfg.get("confirm_risk_levels", ["destructive"])
        }

        self.roles: Dict[str, Dict[str, Any]] = sec_cfg.get(
            "roles",
            {
                "Ankan": {
                    "role": "Admin",
                    "allowed_risks": [r.value for r in RiskLevel],
                },
                "Guest": {
                    "role": "Guest",
                    "allowed_risks": [RiskLevel.READ_ONLY.value],
                },
            },
        )

    @staticmethod
    def _load_cfg(cfg_path: str) -> Dict[str, Any]:
        path = Path(cfg_path)
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def validate_proposal(
        self, speaker_id: str, proposal: ActionProposal
    ) -> SecurityVerdict:
        """
        Validates an ActionProposal against the speaker's RBAC policy
        and writes an entry to the audit log.
        """
        audit_id = str(uuid.uuid4())[:12]
        user_policy = self.roles.get(speaker_id)

        if not user_policy:
            verdict = SecurityVerdict(
                allowed=False,
                reason=f"Unknown speaker '{speaker_id}'. Access denied.",
                requires_confirmation=False,
                audit_id=audit_id,
                speaker_id=speaker_id,
                action_name=proposal.action_name,
                risk_level=proposal.risk_level,
            )
            self._write_audit(verdict, proposal.target_device)
            return verdict

        allowed_risks = set(user_policy.get("allowed_risks", []))
        if proposal.risk_level.value not in allowed_risks:
            verdict = SecurityVerdict(
                allowed=False,
                reason=(
                    f"Role '{user_policy.get('role', 'Unknown')}' is not authorized "
                    f"for risk level '{proposal.risk_level.value}'."
                ),
                requires_confirmation=False,
                audit_id=audit_id,
                speaker_id=speaker_id,
                action_name=proposal.action_name,
                risk_level=proposal.risk_level,
            )
            self._write_audit(verdict, proposal.target_device)
            return verdict

        needs_confirm = proposal.risk_level in self.confirm_risk_levels
        verdict = SecurityVerdict(
            allowed=True,
            reason="Authorized by RBAC policy.",
            requires_confirmation=needs_confirm,
            audit_id=audit_id,
            speaker_id=speaker_id,
            action_name=proposal.action_name,
            risk_level=proposal.risk_level,
        )
        self._write_audit(verdict, proposal.target_device)
        return verdict

    def validate_action(
        self,
        speaker_id: str,
        action_name: str,
        risk_level: RiskLevel = RiskLevel.READ_ONLY,
    ) -> bool:
        """Convenience wrapper returning True if the action is allowed."""
        proposal = ActionProposal(action_name=action_name, risk_level=risk_level)
        return self.validate_proposal(speaker_id, proposal).allowed

    def get_authorized_scope(self, speaker_id: str) -> List[str]:
        user_policy = self.roles.get(speaker_id, {})
        return list(user_policy.get("allowed_risks", []))

    def _write_audit(self, verdict: SecurityVerdict, target_device: str) -> None:
        ts = datetime.now().isoformat()
        status = "ALLOW" if verdict.allowed else "DENY"
        line = (
            f"{ts} | {verdict.audit_id} | {status} | speaker={verdict.speaker_id} "
            f"| action={verdict.action_name} | risk={verdict.risk_level.value} "
            f"| device={target_device} | confirm={verdict.requires_confirmation} "
            f"| reason={verdict.reason}\n"
        )
        with open(self.audit_log_path, "a", encoding="utf-8") as f:
            f.write(line)
