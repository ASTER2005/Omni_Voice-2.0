"""
Brain/Knowledge_Engine/knowledge.py
Local Retrieval-Augmented Generation (RAG) store using persistent JSON +
TF-IDF / token-overlap scoring (no external vector DB server required).
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_KB_PATH = "c:/AI_Automation/Brain/Knowledge_Engine/kb_store.json"


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class KnowledgeEngine:
    """
    Indexes local documents, notes, and facts so the Processing Layer
    can retrieve grounded context before answering.
    """

    def __init__(self, store_path: str = DEFAULT_KB_PATH):
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.documents: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if self.store_path.exists():
            with open(self.store_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save(self) -> None:
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, indent=2)

    def add_document(
        self, doc_id: str, text: str, source: str = "manual", metadata: Dict[str, Any] = None
    ) -> None:
        self.documents = [d for d in self.documents if d.get("id") != doc_id]
        self.documents.append(
            {
                "id": doc_id,
                "text": text,
                "source": source,
                "metadata": metadata or {},
            }
        )
        self._save()

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant documents using TF-IDF cosine similarity.
        """
        if not self.documents or not query.strip():
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        n_docs = len(self.documents)
        doc_tokens_list = [_tokenize(d["text"]) for d in self.documents]

        df: Counter = Counter()
        for tokens in doc_tokens_list:
            df.update(set(tokens))

        def tfidf_vec(tokens: List[str]) -> Dict[str, float]:
            tf = Counter(tokens)
            total = len(tokens) or 1
            return {
                tok: (count / total) * (math.log((n_docs + 1) / (df[tok] + 1)) + 1.0)
                for tok, count in tf.items()
            }

        q_vec = tfidf_vec(query_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1e-9

        scored = []
        for doc, d_tokens in zip(self.documents, doc_tokens_list):
            d_vec = tfidf_vec(d_tokens)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1e-9
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            score = dot / (q_norm * d_norm)
            if score > 0.0:
                scored.append({**doc, "score": round(score, 4)})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def format_context(self, query: str, top_k: int = 3) -> str:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["Retrieved Knowledge:"]
        for h in hits:
            lines.append(f"- [{h['source']}] {h['text']}")
        return "\n".join(lines) + "\n"
