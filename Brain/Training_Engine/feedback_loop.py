"""
Brain/Training_Engine/feedback_loop.py
Continual learning from user corrections and successful multi-step workflows.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from Brain.Memory_System import MemorySystem


DEFAULT_FEEDBACK_LOG = "c:/AI_Automation/Brain/Training_Engine/datasets/feedback_log.jsonl"


class FeedbackLoop:
    """
    Captures user feedback/corrections and promotes successful routines
    into Procedural Memory.
    """

    def __init__(
        self,
        memory: Optional[MemorySystem] = None,
        log_path: str = DEFAULT_FEEDBACK_LOG,
    ):
        self.memory = memory or MemorySystem()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_feedback(
        self,
        speaker_id: str,
        user_input: str,
        brain_output: str,
        reward: int,
        correction: Optional[str] = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now().isoformat(),
            "speaker_id": speaker_id,
            "input": user_input,
            "output": brain_output,
            "reward": reward,
            "correction": correction,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def promote_routine(
        self, name: str, trigger_phrase: str, steps: List[Dict[str, Any]]
    ) -> None:
        """Saves a validated workflow into Procedural Memory."""
        self.memory.save_procedure(name=name, trigger_phrase=trigger_phrase, steps=steps)
