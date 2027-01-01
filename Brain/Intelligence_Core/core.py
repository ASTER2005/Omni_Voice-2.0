"""
Brain/Intelligence_Core/core.py
Central Processing & Reasoning Hub for Omni_Voice Brain.
Synthesizes Perception & Retrieval inputs (NLU, Vision, Knowledge, Memory)
before generating grounded answers or executing security-gated plans.
"""

import time
from typing import List, Optional

from Brain.Decision_Engine import DecisionEngine
from Brain.Device_Manager import DeviceManager
from Brain.Execution_Engine import ExecutionEngine
from Brain.Knowledge_Engine import KnowledgeEngine
from Brain.Memory_System import MemorySystem
from Brain.Model_Manager import ModelManager
from Brain.NLU_Engine import NLUEngine
from Brain.Security_Layer import SecurityLayer
from Brain.Task_Planner import TaskPlanner
from Brain.Vision_Engine import VisionEngine
from Brain.schemas import (
    ActionResult,
    BrainRequest,
    BrainResponse,
    ComplexityLevel,
)


class IntelligenceCore:
    """
    Central reasoning hub that coordinates all Brain engines.
    """

    def __init__(
        self,
        memory: Optional[MemorySystem] = None,
        security: Optional[SecurityLayer] = None,
        model_manager: Optional[ModelManager] = None,
        nlu: Optional[NLUEngine] = None,
        knowledge: Optional[KnowledgeEngine] = None,
        vision: Optional[VisionEngine] = None,
        planner: Optional[TaskPlanner] = None,
        decision: Optional[DecisionEngine] = None,
        device_manager: Optional[DeviceManager] = None,
        executor: Optional[ExecutionEngine] = None,
    ):
        self.memory = memory or MemorySystem()
        self.security = security or SecurityLayer()
        self.model_manager = model_manager or ModelManager()
        self.nlu = nlu or NLUEngine(self.model_manager)
        self.knowledge = knowledge or KnowledgeEngine()
        self.vision = vision or VisionEngine(self.model_manager)
        self.planner = planner or TaskPlanner(self.nlu, self.memory, self.model_manager)
        self.decision = decision or DecisionEngine()
        self.device_manager = device_manager or DeviceManager()
        self.executor = executor or ExecutionEngine(self.memory, self.device_manager)

        self.system_prompt = (
            "You are Omni_Voice, a highly intelligent and helpful AI assistant, "
            "similar to JARVIS. Be concise, accurate, and grounded in the provided context."
        )

    def handle_request(self, request: BrainRequest) -> BrainResponse:
        t0 = time.perf_counter()
        actions_taken: List[ActionResult] = []

        # ── 1. Perception & Retrieval Layer ──────────────────────────────────
        intent = self.nlu.parse(request.raw_text, has_image=bool(request.image_path))
        mem_ctx = self.memory.get_context()
        kb_ctx = self.knowledge.format_context(request.raw_text, top_k=3)
        vision_ctx = ""
        if intent.requires_vision:
            vision_ctx = self.vision.analyze(
                request.raw_text,
                image_path=request.image_path,
                capture_screen=request.image_path is None,
            )

        # ── 2. Processing & Reasoning Layer ──────────────────────────────────
        if intent.intent == "identity_query":
            reply = (
                f"I am the Omni_Voice Intelligence Core, {request.speaker_id}. "
                "I coordinate your memory, knowledge, vision, and system actions."
            )
        elif intent.intent == "greeting":
            reply = f"Hello {request.speaker_id}. All systems are ready—how can I assist you?"
        elif intent.intent == "thanks":
            reply = f"You're welcome, {request.speaker_id}."
        elif intent.intent == "help":
            reply = (
                "You can ask me for the time, date, system status, to open apps like notepad or "
                "calculator, to remember facts, to analyze your screen, or any general question "
                "(set GEMINI_API_KEY or run Ollama for full AI reasoning)."
            )
        elif intent.requires_vision and not intent.requires_action:
            reply = self._synthesize_answer(
                request, mem_ctx, kb_ctx, vision_ctx, intent.complexity
            )
        elif intent.requires_action or intent.intent == "system_status":
            plan = self.planner.plan(request.raw_text, intent)
            step_outputs: List[str] = []

            for step in plan.steps:
                proposal = self.decision.propose(step, base_confidence=intent.confidence)
                verdict = self.security.validate_proposal(request.speaker_id, proposal)

                if not verdict.allowed:
                    step_outputs.append(f"Blocked ({step.action_name}): {verdict.reason}")
                    actions_taken.append(
                        ActionResult(
                            success=False,
                            action_name=proposal.action_name,
                            error=verdict.reason,
                            target_device=proposal.target_device,
                        )
                    )
                    continue

                if verdict.requires_confirmation:
                    step_outputs.append(
                        f"Confirmation required for '{proposal.action_name}' "
                        f"(risk={proposal.risk_level.value}, audit={verdict.audit_id})."
                    )
                    continue

                res = self.executor.execute(proposal, verdict)
                actions_taken.append(res)
                if res.success and res.output:
                    step_outputs.append(str(res.output))
                elif res.error:
                    step_outputs.append(f"Error in {res.action_name}: {res.error}")

            reply = " ".join(step_outputs) if step_outputs else "No actions executed."
        else:
            reply = self._synthesize_answer(
                request, mem_ctx, kb_ctx, vision_ctx, intent.complexity
            )

        # ── 3. Memory Persistence ────────────────────────────────────────────
        outcome = "ok" if all(a.success for a in actions_taken) else "partial_or_denied"
        self.memory.add_interaction(
            request.speaker_id,
            request.raw_text,
            reply,
            intent=intent.intent,
            outcome=outcome,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return BrainResponse(
            speech_text=reply,
            actions_taken=actions_taken,
            success=(outcome == "ok"),
            latency_ms=latency_ms,
            metadata={"intent": intent.intent},
        )

    def process_command(self, speaker_id: str, command: str) -> str:
        """
        Backward-compatible & Omni_Voice on_command(speaker_id, text) entrypoint.
        """
        req = BrainRequest(speaker_id=speaker_id, raw_text=command)
        return self.handle_request(req).speech_text

    def _synthesize_answer(
        self,
        request: BrainRequest,
        mem_ctx: str,
        kb_ctx: str,
        vision_ctx: str,
        complexity: ComplexityLevel,
    ) -> str:
        sections = [mem_ctx.strip()]
        if kb_ctx:
            sections.append(kb_ctx.strip())
        if vision_ctx:
            sections.append(f"Visual Context:\n{vision_ctx.strip()}")
        sections.append(f"User ({request.speaker_id}): {request.raw_text}")

        prompt = "\n\n".join(s for s in sections if s)
        res = self.model_manager.generate(
            prompt=prompt,
            complexity=complexity,
            system_prompt=self.system_prompt,
        )
        if res.get("provider") == "local_stub":
            if kb_ctx:
                return f"Based on local knowledge: {kb_ctx.strip()}"
            return (
                f"I'm currently running in offline mode (no GEMINI_API_KEY or local Ollama detected), "
                f"{request.speaker_id}. I can still handle time, date, system status, memory, and app commands."
            )
        return res.get("text", f"Acknowledged, {request.speaker_id}.")
