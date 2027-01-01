"""
Brain/Training_Engine/train_llm.py
Exports curated Episodic Memory interactions into JSONL datasets
ready for LoRA/QLoRA or Gemini fine-tuning.
"""

import json
from pathlib import Path
from typing import Optional

from Brain.Memory_System import MemorySystem


DEFAULT_EXPORT_PATH = "c:/AI_Automation/Brain/Training_Engine/datasets/llm_finetune.jsonl"


class LLMDatasetBuilder:
    """
    Converts Brain Episodic Memory into supervised instruction-tuning JSONL.
    """

    def __init__(
        self,
        memory: Optional[MemorySystem] = None,
        export_path: str = DEFAULT_EXPORT_PATH,
    ):
        self.memory = memory or MemorySystem()
        self.export_path = Path(export_path)
        self.export_path.parent.mkdir(parents=True, exist_ok=True)

    def export_jsonl(
        self, speaker_id: Optional[str] = None, only_ok: bool = True, limit: int = 500
    ) -> int:
        episodes = self.memory.query_episodes(speaker_id=speaker_id, limit=limit)
        count = 0
        with open(self.export_path, "w", encoding="utf-8") as f:
            for ep in episodes:
                if only_ok and ep.get("outcome") != "ok":
                    continue
                record = {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are Omni_Voice, a concise JARVIS-style assistant.",
                        },
                        {
                            "role": "user",
                            "content": f"[{ep['speaker_id']}] {ep['input']}",
                        },
                        {
                            "role": "assistant",
                            "content": ep["output"],
                        },
                    ],
                    "intent": ep.get("intent", "unknown"),
                }
                f.write(json.dumps(record) + "\n")
                count += 1
        return count
