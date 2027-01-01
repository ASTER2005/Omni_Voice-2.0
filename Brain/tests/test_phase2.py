import sys
from pathlib import Path

sys.path.insert(0, "c:/AI_Automation")

from Brain.Memory_System import MemorySystem
from Brain.NLU_Engine import NLUEngine
from Brain.Knowledge_Engine import KnowledgeEngine
from Brain.Vision_Engine import VisionEngine
from Brain.Model_Manager import ModelManager
from Brain.schemas import ComplexityLevel


def test_4tier_memory(tmp_path):
    mem = MemorySystem(storage_path=str(tmp_path), max_working_memory=2)

    mem.add_interaction("Ankan", "hi", "hello", intent="greeting")
    mem.add_interaction("Ankan", "time?", "10:00", intent="get_time")
    mem.add_interaction("Ankan", "status?", "online", intent="system_status")

    # Working memory capped at 2
    assert len(mem.working_memory) == 2
    # Episodic memory persisted all 3 in SQLite
    episodes = mem.query_episodes("Ankan")
    assert len(episodes) == 3

    # Semantic memory (facts + preferences)
    mem.store_fact("project", "Omni_Voice Brain")
    assert mem.get_fact("project") == "Omni_Voice Brain"
    mem.update_preference("tone", "concise")
    assert mem.get_preference("tone") == "concise"

    # Procedural memory
    mem.save_procedure("morning_routine", "good morning", [{"action": "get_time"}])
    proc = mem.get_procedure("morning_routine")
    assert proc is not None
    assert proc["steps"][0]["action"] == "get_time"


def test_nlu_engine_fast_paths():
    nlu = NLUEngine()

    r_vis = nlu.parse("What is on my screen right now?")
    assert r_vis.intent == "vision_analyze"
    assert r_vis.requires_vision is True
    assert r_vis.complexity == ComplexityLevel.VISION

    r_open = nlu.parse("open notepad")
    assert r_open.intent == "open_app"
    assert r_open.entities["target"] == "notepad"
    assert r_open.requires_action is True

    r_rem = nlu.parse("Remember that my favorite color is blue")
    assert r_rem.intent == "remember_fact"
    assert "favorite color is blue" in r_rem.entities["fact"]

    r_complex = nlu.parse("Check my system status and then open notepad")
    assert r_complex.intent == "complex_goal"
    assert r_complex.complexity == ComplexityLevel.COMPLEX


def test_knowledge_engine_rag(tmp_path):
    kb = KnowledgeEngine(store_path=str(tmp_path / "kb.json"))
    kb.add_document("doc1", "Omni_Voice uses Silero VAD and ECAPA-TDNN for speaker verification.", source="docs")
    kb.add_document("doc2", "The Security Layer enforces RBAC before Execution Engine runs.", source="arch")

    hits = kb.search("How does speaker verification work?", top_k=1)
    assert len(hits) == 1
    assert hits[0]["id"] == "doc1"

    ctx = kb.format_context("RBAC security", top_k=1)
    assert "Security Layer" in ctx


def test_vision_engine_image_analysis(tmp_path):
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake_png_data")

    mm = ModelManager()
    mm.fallback_chain = ["local_stub"]
    ve = VisionEngine(model_manager=mm)

    out = ve.analyze("Describe this image", image_path=str(img_path))
    assert "Offline Stub" in out
    assert "vision" in out
