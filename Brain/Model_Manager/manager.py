"""
Brain/Model_Manager/manager.py
Unified LLM routing and fallback across Gemini, local Ollama, and offline stub.
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from Brain.schemas import ComplexityLevel


DEFAULT_CONFIG_PATH = "c:/AI_Automation/Brain/config.yaml"


def _load_models_cfg(cfg_path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    path = Path(cfg_path)
    if not path.exists():
        return {
            "primary_provider": "local_stub",
            "fallback_chain": ["local_stub"],
        }
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("models", {})


class ModelManager:
    """
    Routes prompts to the optimal model based on task complexity
    (simple, complex, vision) with automatic provider fallback.
    """

    def __init__(self, cfg_path: str = DEFAULT_CONFIG_PATH):
        self.cfg_path = cfg_path
        self.cfg = _load_models_cfg(cfg_path)
        self.fallback_chain: List[str] = self.cfg.get(
            "fallback_chain", ["gemini", "ollama", "local_stub"]
        )

    def select_model(self, provider: str, complexity: ComplexityLevel) -> str:
        provider_cfg = self.cfg.get(provider, {})
        if complexity == ComplexityLevel.COMPLEX:
            return provider_cfg.get("reasoning_model", "default")
        if complexity == ComplexityLevel.VISION:
            return provider_cfg.get("vision_model", "default")
        return provider_cfg.get("fast_model", "default")

    def generate(
        self,
        prompt: str,
        complexity: ComplexityLevel = ComplexityLevel.SIMPLE,
        system_prompt: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """
        Generate a response using the configured fallback chain.

        Returns:
            {"text": str, "provider": str, "model": str}
        """
        errors: List[str] = []

        for provider in self.fallback_chain:
            model_name = self.select_model(provider, complexity)
            try:
                if provider == "gemini":
                    text = self._call_gemini(prompt, model_name, system_prompt, image_bytes)
                    return {"text": text, "provider": "gemini", "model": model_name}
                if provider == "ollama":
                    text = self._call_ollama(prompt, model_name, system_prompt)
                    return {"text": text, "provider": "ollama", "model": model_name}
                if provider == "local_stub":
                    text = self._call_stub(prompt, complexity)
                    return {"text": text, "provider": "local_stub", "model": "stub-v1"}
            except Exception as exc:
                errors.append(f"{provider}({model_name}): {exc}")

        return {
            "text": "All model providers failed. Please check Model Manager configuration.",
            "provider": "none",
            "model": "none",
            "errors": errors,
        }

    def _call_gemini(
        self,
        prompt: str,
        model_name: str,
        system_prompt: Optional[str],
        image_bytes: Optional[bytes],
    ) -> str:
        gemini_cfg = self.cfg.get("gemini", {})
        api_key_env = gemini_cfg.get("api_key_env", "GEMINI_API_KEY")
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing environment variable: {api_key_env}")

        timeout_s = gemini_cfg.get("timeout_s", 20)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )

        parts: List[Dict[str, Any]] = []
        if system_prompt:
            parts.append({"text": f"System Instruction:\n{system_prompt}\n\n"})
        parts.append({"text": prompt})

        if image_bytes is not None:
            import base64

            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                }
            )

        payload = json.dumps({"contents": [{"parts": parts}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned no candidates")
        text_parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in text_parts).strip()

    def _call_ollama(
        self,
        prompt: str,
        model_name: str,
        system_prompt: Optional[str],
    ) -> str:
        ollama_cfg = self.cfg.get("ollama", {})
        base_url = ollama_cfg.get("base_url", "http://localhost:11434").rstrip("/")
        timeout_s = ollama_cfg.get("timeout_s", 30)

        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        payload = json.dumps(
            {"model": model_name, "prompt": full_prompt, "stream": False}
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()

    @staticmethod
    def _call_stub(prompt: str, complexity: ComplexityLevel) -> str:
        return f"[Offline Stub | {complexity.value}] Processed prompt ({len(prompt)} chars)."
