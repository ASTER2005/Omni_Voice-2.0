import json
import sys

sys.path.insert(0, "c:/AI_Automation")

from Brain import FeedbackLoop, LLMDatasetBuilder, MemorySystem, NLUTrainer
from Brain.run_brain import build_brain


def test_nlu_trainer(tmp_path):
    dataset = tmp_path / "nlu.jsonl"
    model = tmp_path / "nlu.pkl"
    trainer = NLUTrainer(dataset_path=str(dataset), model_path=str(model))
    metrics = trainer.train()

    assert metrics["samples"] >= 10
    assert metrics["train_accuracy"] >= 0.8
    assert model.exists()

    label, conf = trainer.predict("what time is it right now")
    assert label == "get_time"
    assert conf > 0.1


def test_llm_dataset_builder_and_feedback(tmp_path):
    mem = MemorySystem(storage_path=str(tmp_path))
    mem.add_interaction("Ankan", "What time is it?", "The current time is 10:00 AM.", intent="get_time", outcome="ok")
    mem.add_interaction("Guest", "open notepad", "Blocked", intent="open_app", outcome="partial_or_denied")

    export_file = tmp_path / "finetune.jsonl"
    builder = LLMDatasetBuilder(memory=mem, export_path=str(export_file))
    exported = builder.export_jsonl(only_ok=True)
    assert exported == 1

    lines = export_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["messages"][2]["content"] == "The current time is 10:00 AM."

    fb_log = tmp_path / "feedback.jsonl"
    fb = FeedbackLoop(memory=mem, log_path=str(fb_log))
    fb.record_feedback("Ankan", "What time is it?", "10:00 AM", reward=1)
    fb.promote_routine("check_time", "check time", [{"action": "get_time"}])

    assert fb_log.exists()
    assert mem.get_procedure("check_time") is not None


def test_run_brain_builder():
    core = build_brain()
    reply = core.process_command("Ankan", "Who are you?")
    assert "Omni_Voice Intelligence Core" in reply
