"""
Brain/NLU_Engine/nlu.py
Natural Language Understanding: fast-path rule matching + optional LLM fallback.
"""

import json
import re
from typing import Optional

from Brain.Model_Manager import ModelManager
from Brain.schemas import ComplexityLevel, IntentResult


class NLUEngine:
    """
    Extracts structured IntentResult from raw user utterances.
    Uses fast deterministic rules first for sub-millisecond latency,
    falling back to ModelManager for ambiguous or multi-step requests.
    """

    def __init__(self, model_manager: Optional[ModelManager] = None):
        self.model_manager = model_manager

    def parse(self, text: str, has_image: bool = False) -> IntentResult:
        cleaned = text.strip()
        lower = cleaned.lower()

        # 1. Multi-step / Complex goal detection (check before single-intent keywords)
        if any(sep in lower for sep in [" and then ", " after that ", ", then "]) or len(cleaned.split()) > 18:
            return IntentResult(
                intent="complex_goal",
                entities={"goal": cleaned},
                complexity=ComplexityLevel.COMPLEX,
                requires_action=True,
                requires_vision=has_image,
                confidence=0.85,
            )

        # 2. Vision intents
        if has_image or any(
            kw in lower
            for kw in ["on my screen", "screenshot", "look at this", "what do you see", "capture screen"]
        ):
            return IntentResult(
                intent="vision_analyze",
                entities={"query": cleaned},
                complexity=ComplexityLevel.VISION,
                requires_action=False,
                requires_vision=True,
                confidence=0.95,
            )

        # 2. System status / identity
        if any(kw in lower for kw in ["status", "diagnostics", "health check"]):
            return IntentResult(
                intent="system_status",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=False,
                confidence=0.95,
            )

        if any(kw in lower for kw in ["who are you", "your name"]):
            return IntentResult(
                intent="identity_query",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=False,
                confidence=0.95,
            )

        # 2b. Conversational fast-paths (greeting, thanks, help)
        if re.fullmatch(r"(?:hi|hello|hey|good morning|good afternoon|good evening)[!. ]*", lower):
            return IntentResult(
                intent="greeting",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=False,
                confidence=0.95,
            )

        if any(kw in lower for kw in ["thank you", "thanks"]):
            return IntentResult(
                intent="thanks",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=False,
                confidence=0.95,
            )

        if lower in {"help", "what can you do", "commands"}:
            return IntentResult(
                intent="help",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=False,
                confidence=0.95,
            )

        # 3. Time / Date
        if any(kw in lower for kw in ["what time", "time is it", "current time"]):
            return IntentResult(
                intent="get_time",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=True,
                confidence=0.95,
            )

        if any(kw in lower for kw in ["what day", "today's date", "current date"]):
            return IntentResult(
                intent="get_date",
                complexity=ComplexityLevel.SIMPLE,
                requires_action=True,
                confidence=0.95,
            )

        # 4. Memory store / recall
        remember_match = re.match(r"^remember(?:\s+that)?\s+(.+)$", lower)
        if remember_match:
            return IntentResult(
                intent="remember_fact",
                entities={"fact": cleaned[remember_match.start(1):]},
                complexity=ComplexityLevel.SIMPLE,
                requires_action=True,
                confidence=0.9,
            )

        # 5. App / Action execution
        open_match = re.match(r"^(?:open|launch|start)\s+(.+)$", lower)
        if open_match:
            return IntentResult(
                intent="open_app",
                entities={"target": open_match.group(1).strip()},
                complexity=ComplexityLevel.SIMPLE,
                requires_action=True,
                confidence=0.9,
            )

        # 7. Optional LLM classification fallback for ambiguous queries
        if self.model_manager is not None:
            llm_intent = self._classify_with_llm(cleaned)
            if llm_intent is not None:
                return llm_intent

        # 8. Default general Q&A
        return IntentResult(
            intent="general_query",
            entities={"query": cleaned},
            complexity=ComplexityLevel.SIMPLE,
            requires_action=False,
            confidence=0.7,
        )

    def _classify_with_llm(self, text: str) -> Optional[IntentResult]:
        prompt = (
            "Classify the user utterance into JSON with keys: "
            "intent (string), requires_action (bool), complexity (simple|complex). "
            f"Utterance: {text}"
        )
        res = self.model_manager.generate(prompt, complexity=ComplexityLevel.SIMPLE)
        if res.get("provider") == "local_stub":
            return None
        try:
            data = json.loads(res["text"])
            comp = ComplexityLevel(data.get("complexity", "simple"))
            return IntentResult(
                intent=data.get("intent", "general_query"),
                entities={"query": text},
                complexity=comp,
                requires_action=bool(data.get("requires_action", False)),
                confidence=0.85,
            )
        except Exception:
            return None
