"""
Brain/Memory_System/memory.py
4-Tier Memory System backed by SQLite:
  1. Working Memory:    Recent conversation turns & active task state
  2. Episodic Memory:   Timestamped past interactions and outcomes
  3. Semantic Memory:   Long-term facts and user preferences
  4. Procedural Memory: Learned multi-step routines / macros
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_STORAGE_DIR = "c:/AI_Automation/Brain/Memory_System/storage"


class MemorySystem:
    """
    4-tier memory manager with SQLite persistence.
    """

    def __init__(
        self,
        storage_path: str = DEFAULT_STORAGE_DIR,
        max_working_memory: int = 10,
    ):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_path / "brain_memory.db"

        self.working_memory: List[Dict[str, Any]] = []
        self.active_state: Dict[str, Any] = {}
        self.max_working_memory = max_working_memory

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    speaker_id TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    output_text TEXT NOT NULL,
                    intent TEXT DEFAULT 'unknown',
                    outcome TEXT DEFAULT 'ok'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_kv (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS procedures (
                    name TEXT PRIMARY KEY,
                    trigger_phrase TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    success_count INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )

    # ── Tier 1 & 2: Working + Episodic Memory ────────────────────────────────
    def add_interaction(
        self,
        speaker_id: str,
        input_text: str,
        output_text: str,
        intent: str = "unknown",
        outcome: str = "ok",
    ) -> None:
        ts = datetime.now().isoformat()
        entry = {
            "timestamp": ts,
            "speaker_id": speaker_id,
            "input": input_text,
            "output": output_text,
            "intent": intent,
            "outcome": outcome,
        }

        self.working_memory.append(entry)
        if len(self.working_memory) > self.max_working_memory:
            self.working_memory.pop(0)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (timestamp, speaker_id, input_text, output_text, intent, outcome)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, speaker_id, input_text, output_text, intent, outcome),
            )

    def get_context(self) -> str:
        """Returns a formatted string of recent working memory for LLM context."""
        if not self.working_memory:
            return "Recent Interactions: (none)\n"
        lines = ["Recent Interactions:"]
        for entry in self.working_memory:
            lines.append(f"- {entry['speaker_id']}: {entry['input']} -> {entry['output']}")
        return "\n".join(lines) + "\n"

    def query_episodes(
        self, speaker_id: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if speaker_id:
                rows = conn.execute(
                    """
                    SELECT timestamp, speaker_id, input_text, output_text, intent, outcome
                    FROM episodes WHERE speaker_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (speaker_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT timestamp, speaker_id, input_text, output_text, intent, outcome
                    FROM episodes ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            {
                "timestamp": r[0],
                "speaker_id": r[1],
                "input": r[2],
                "output": r[3],
                "intent": r[4],
                "outcome": r[5],
            }
            for r in reversed(rows)
        ]

    # ── Tier 3: Semantic Memory (Facts & Preferences) ────────────────────────
    def update_preference(self, key: str, value: Any) -> None:
        self._set_kv("preferences", key, value)

    def get_preference(self, key: str, default: Any = None) -> Any:
        return self._get_kv("preferences", key, default)

    def store_fact(self, key: str, value: Any) -> None:
        self._set_kv("facts", key, value)

    def get_fact(self, key: str, default: Any = None) -> Any:
        return self._get_kv("facts", key, default)

    def list_facts(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value_json FROM semantic_kv WHERE namespace = 'facts'"
            ).fetchall()
        return {k: json.loads(v) for k, v in rows}

    def _set_kv(self, namespace: str, key: str, value: Any) -> None:
        ts = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_kv (namespace, key, value_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(namespace, key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (namespace, key, json.dumps(value), ts),
            )

    def _get_kv(self, namespace: str, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM semantic_kv WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
        return json.loads(row[0]) if row else default

    # ── Tier 4: Procedural Memory (Routines / Macros) ────────────────────────
    def save_procedure(
        self, name: str, trigger_phrase: str, steps: List[Dict[str, Any]]
    ) -> None:
        ts = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO procedures (name, trigger_phrase, steps_json, success_count, updated_at)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(name) DO UPDATE SET
                    trigger_phrase = excluded.trigger_phrase,
                    steps_json = excluded.steps_json,
                    success_count = procedures.success_count + 1,
                    updated_at = excluded.updated_at
                """,
                (name, trigger_phrase.lower(), json.dumps(steps), ts),
            )

    def get_procedure(self, name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT name, trigger_phrase, steps_json, success_count FROM procedures WHERE name = ?",
                (name,),
            ).fetchone()
        if not row:
            return None
        return {
            "name": row[0],
            "trigger_phrase": row[1],
            "steps": json.loads(row[2]),
            "success_count": row[3],
        }
