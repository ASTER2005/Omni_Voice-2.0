import sys

sys.path.insert(0, "c:/AI_Automation")

from Brain import (
    DecisionEngine,
    DeviceManager,
    ExecutionEngine,
    IntelligenceCore,
    KnowledgeEngine,
    MemorySystem,
    ModelManager,
    SecurityLayer,
    TaskPlanner,
)
from Brain.schemas import ActionProposal, BrainRequest, RiskLevel, SecurityVerdict


def test_task_planner_and_procedural_memory(tmp_path):
    mem = MemorySystem(storage_path=str(tmp_path))
    mem.save_procedure(
        "morning briefing",
        "morning briefing",
        [{"action": "get_time"}, {"action": "get_date"}],
    )
    planner = TaskPlanner(memory=mem)

    # Procedural memory hit
    p1 = planner.plan("morning briefing")
    assert len(p1.steps) == 2
    assert p1.steps[0].action_name == "get_time"
    assert p1.steps[1].action_name == "get_date"

    # Multi-step clause splitting
    p2 = planner.plan("Check my system status and then open notepad")
    assert len(p2.steps) == 2
    assert p2.steps[0].action_name == "system_status"
    assert p2.steps[1].action_name == "open_app"


def test_execution_engine_security_gate(tmp_path):
    mem = MemorySystem(storage_path=str(tmp_path))
    exe = ExecutionEngine(memory=mem, dry_run=True)

    proposal = ActionProposal(
        action_name="open_app",
        params={"target": "notepad"},
        risk_level=RiskLevel.SYSTEM_CONTROL,
    )
    denied = SecurityVerdict(allowed=False, reason="Guest denied", audit_id="abc123")
    res_denied = exe.execute(proposal, denied)
    assert res_denied.success is False
    assert "Security gate blocked" in res_denied.error

    allowed = SecurityVerdict(allowed=True, reason="OK", audit_id="abc124")
    res_ok = exe.execute(proposal, allowed)
    assert res_ok.success is True
    assert "notepad.exe" in res_ok.output


def test_intelligence_core_end_to_end(tmp_path):
    mem = MemorySystem(storage_path=str(tmp_path))
    kb = KnowledgeEngine(store_path=str(tmp_path / "kb.json"))
    kb.add_document("d1", "Project Omni_Voice runs on Python 3.10.", source="docs")

    mm = ModelManager()
    mm.fallback_chain = ["local_stub"]

    exe = ExecutionEngine(memory=mem, dry_run=True)
    core = IntelligenceCore(
        memory=mem,
        knowledge=kb,
        model_manager=mm,
        executor=exe,
    )

    # 1. Multi-step authorized command for Ankan
    r1 = core.handle_request(
        BrainRequest(speaker_id="Ankan", raw_text="Check my system status and then open notepad")
    )
    assert r1.success is True
    assert len(r1.actions_taken) == 2
    assert "All Brain systems are online" in r1.speech_text
    assert "notepad.exe" in r1.speech_text

    # 2. Guest blocked from system_control action
    r2 = core.handle_request(
        BrainRequest(speaker_id="Guest", raw_text="open notepad")
    )
    assert r2.success is False
    assert "Blocked" in r2.speech_text

    # 3. Remember fact -> stored in Semantic Memory
    r3 = core.handle_request(
        BrainRequest(speaker_id="Ankan", raw_text="Remember that I prefer concise replies")
    )
    assert r3.success is True
    assert "I prefer concise replies" in r3.speech_text
    assert len(mem.list_facts()) == 1
