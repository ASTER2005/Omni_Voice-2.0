"""
Brain/Execution_Engine/executor.py
Authorized action execution with hard SecurityVerdict enforcement.
"""

from datetime import datetime
import subprocess
from typing import Any, Callable, Dict, Optional

from Brain.Device_Manager import DeviceManager
from Brain.Memory_System import MemorySystem
from Brain.schemas import ActionProposal, ActionResult, SecurityVerdict


SAFE_APPS: Dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "vs code": "code",
    "vscode": "code",
    "code": "code",
}


class ExecutionEngine:
    """
    Executes authorized ActionProposals.
    Refuses execution unless SecurityVerdict.allowed is True and audit_id is set.
    """

    def __init__(
        self,
        memory: Optional[MemorySystem] = None,
        device_manager: Optional[DeviceManager] = None,
        dry_run: bool = False,
    ):
        self.memory = memory
        self.device_manager = device_manager or DeviceManager()
        self.dry_run = dry_run
        self._tools: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "get_time": self._tool_get_time,
            "get_date": self._tool_get_date,
            "system_status": self._tool_system_status,
            "remember_fact": self._tool_remember_fact,
            "open_app": self._tool_open_app,
        }

    def register_tool(self, name: str, fn: Callable[[Dict[str, Any]], Any]) -> None:
        self._tools[name] = fn

    def execute(
        self, proposal: ActionProposal, verdict: SecurityVerdict
    ) -> ActionResult:
        # Hard security gate
        if not verdict.allowed or not verdict.audit_id:
            return ActionResult(
                success=False,
                action_name=proposal.action_name,
                error=f"Security gate blocked action: {verdict.reason}",
                target_device=proposal.target_device,
            )

        if not self.device_manager.is_available(proposal.target_device):
            return ActionResult(
                success=False,
                action_name=proposal.action_name,
                error=f"Target device '{proposal.target_device}' is offline or unknown.",
                target_device=proposal.target_device,
            )

        tool = self._tools.get(proposal.action_name)
        if tool is None:
            return ActionResult(
                success=False,
                action_name=proposal.action_name,
                error=f"No tool registered for action '{proposal.action_name}'.",
                target_device=proposal.target_device,
            )

        try:
            output = tool(proposal.params)
            return ActionResult(
                success=True,
                action_name=proposal.action_name,
                output=output,
                target_device=proposal.target_device,
            )
        except Exception as exc:
            return ActionResult(
                success=False,
                action_name=proposal.action_name,
                error=str(exc),
                target_device=proposal.target_device,
            )

    @staticmethod
    def _tool_get_time(_: Dict[str, Any]) -> str:
        return f"The current time is {datetime.now().strftime('%I:%M %p')}."

    @staticmethod
    def _tool_get_date(_: Dict[str, Any]) -> str:
        return f"Today is {datetime.now().strftime('%A, %B %d, %Y')}."

    def _tool_system_status(self, _: Dict[str, Any]) -> str:
        online = ", ".join(self.device_manager.list_online_devices())
        return f"All Brain systems are online. Active devices: {online}."

    def _tool_remember_fact(self, params: Dict[str, Any]) -> str:
        fact = params.get("fact", "").strip()
        if not fact:
            return "No fact provided to remember."
        if self.memory is not None:
            key = f"fact_{len(self.memory.list_facts()) + 1}"
            self.memory.store_fact(key, fact)
        return f"Got it, I will remember: {fact}"

    def _tool_open_app(self, params: Dict[str, Any]) -> str:
        target = params.get("target", "").strip().lower()
        exe = SAFE_APPS.get(target)
        if not exe:
            raise ValueError(f"Application '{target}' is not in the safe allowlist.")
        if self.dry_run:
            return f"[Dry-Run] Would launch {exe}."
        subprocess.Popen([exe], shell=False)
        return f"Launched {target}."
