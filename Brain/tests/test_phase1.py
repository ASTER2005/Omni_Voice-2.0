import sys
from pathlib import Path

sys.path.insert(0, "c:/AI_Automation")

from Brain.schemas import (
    ActionProposal,
    BrainRequest,
    ComplexityLevel,
    RiskLevel,
)
from Brain.Model_Manager import ModelManager
from Brain.Security_Layer import SecurityLayer


def test_model_manager_selection_and_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    mm = ModelManager()

    assert mm.select_model("gemini", ComplexityLevel.SIMPLE) == "gemini-2.5-flash"
    assert mm.select_model("gemini", ComplexityLevel.COMPLEX) == "gemini-2.5-pro"
    assert mm.select_model("gemini", ComplexityLevel.VISION) == "gemini-2.5-flash"

    # Force fallback chain to local_stub to guarantee deterministic offline test
    mm.fallback_chain = ["local_stub"]
    res = mm.generate("Hello Jarvis", complexity=ComplexityLevel.SIMPLE)
    assert res["provider"] == "local_stub"
    assert "Offline Stub" in res["text"]


def test_security_layer_rbac_and_confirmation(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    audit_file = tmp_path / "audit.log"
    cfg_file.write_text(
        f"""
security:
  audit_log_path: "{audit_file.as_posix()}"
  confirm_risk_levels: ["destructive"]
  roles:
    Ankan:
      role: "Admin"
      allowed_risks: ["read_only", "system_control", "network_external", "destructive"]
    Guest:
      role: "Guest"
      allowed_risks: ["read_only"]
""",
        encoding="utf-8",
    )

    sec = SecurityLayer(cfg_path=str(cfg_file))

    # Admin read_only -> allowed, no confirmation
    v1 = sec.validate_proposal(
        "Ankan", ActionProposal(action_name="get_time", risk_level=RiskLevel.READ_ONLY)
    )
    assert v1.allowed is True
    assert v1.requires_confirmation is False

    # Admin destructive -> allowed, requires confirmation
    v2 = sec.validate_proposal(
        "Ankan", ActionProposal(action_name="delete_logs", risk_level=RiskLevel.DESTRUCTIVE)
    )
    assert v2.allowed is True
    assert v2.requires_confirmation is True

    # Guest system_control -> denied
    v3 = sec.validate_proposal(
        "Guest", ActionProposal(action_name="open_app", risk_level=RiskLevel.SYSTEM_CONTROL)
    )
    assert v3.allowed is False

    # Unknown speaker -> denied
    v4 = sec.validate_proposal(
        "Intruder", ActionProposal(action_name="get_time", risk_level=RiskLevel.READ_ONLY)
    )
    assert v4.allowed is False

    assert audit_file.exists()
    log_lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 4


def test_brain_request_defaults():
    req = BrainRequest(speaker_id="Ankan", raw_text="What is on my screen?")
    assert req.speaker_id == "Ankan"
    assert len(req.session_id) == 8
