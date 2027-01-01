"""
Brain/Task_Planner/planner.py
Hierarchical Task Network (HTN) goal decomposer.
Breaks complex or multi-step goals into ordered PlanSteps.
"""

import re
from typing import Optional

from Brain.Memory_System import MemorySystem
from Brain.Model_Manager import ModelManager
from Brain.NLU_Engine import NLUEngine
from Brain.schemas import IntentResult, PlanStep, TaskPlan


class TaskPlanner:
    """
    Decomposes a goal or IntentResult into an ordered TaskPlan.
    Checks Procedural Memory for learned routines before splitting/planning.
    """

    def __init__(
        self,
        nlu: Optional[NLUEngine] = None,
        memory: Optional[MemorySystem] = None,
        model_manager: Optional[ModelManager] = None,
    ):
        self.nlu = nlu or NLUEngine()
        self.memory = memory
        self.model_manager = model_manager

    def plan(self, goal_text: str, intent_result: Optional[IntentResult] = None) -> TaskPlan:
        # 1. Check Procedural Memory for a matching learned routine
        if self.memory is not None:
            proc = self.memory.get_procedure(goal_text.strip().lower())
            if proc:
                steps = [
                    PlanStep(
                        step_id=idx + 1,
                        description=s.get("description", s.get("action", "step")),
                        action_name=s.get("action"),
                        params=s.get("params", {}),
                        target_device=s.get("target_device", "local_pc"),
                        depends_on=[idx] if idx > 0 else [],
                    )
                    for idx, s in enumerate(proc["steps"])
                ]
                return TaskPlan(goal=goal_text, steps=steps)

        # 2. Split compound clauses ("and then", "after that", ", then")
        clauses = [
            c.strip()
            for c in re.split(r"\b(?:and then|after that)\b|,\s*then\b", goal_text, flags=re.IGNORECASE)
            if c.strip()
        ]

        if len(clauses) <= 1 and intent_result is not None:
            return TaskPlan(
                goal=goal_text,
                steps=[
                    PlanStep(
                        step_id=1,
                        description=goal_text,
                        action_name=intent_result.intent,
                        params=dict(intent_result.entities),
                    )
                ],
            )

        steps = []
        for idx, clause in enumerate(clauses):
            sub_intent = self.nlu.parse(clause)
            steps.append(
                PlanStep(
                    step_id=idx + 1,
                    description=clause,
                    action_name=sub_intent.intent,
                    params=dict(sub_intent.entities),
                    depends_on=[idx] if idx > 0 else [],
                )
            )
        return TaskPlan(goal=goal_text, steps=steps)
