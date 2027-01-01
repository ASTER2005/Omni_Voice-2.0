"""
Brain/Training_Engine/train_nlu.py
Trains a fast, offline NLU intent classifier on custom JSONL datasets.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_DATASET_PATH = "c:/AI_Automation/Brain/Training_Engine/datasets/nlu_intents.jsonl"
DEFAULT_MODEL_PATH = "c:/AI_Automation/Brain/Training_Engine/checkpoints/nlu_classifier.pkl"

SEED_SAMPLES: List[Dict[str, str]] = [
    {"text": "what time is it", "intent": "get_time"},
    {"text": "tell me the current time", "intent": "get_time"},
    {"text": "what is today's date", "intent": "get_date"},
    {"text": "what day is it today", "intent": "get_date"},
    {"text": "check system status", "intent": "system_status"},
    {"text": "run diagnostics", "intent": "system_status"},
    {"text": "open notepad", "intent": "open_app"},
    {"text": "launch calculator", "intent": "open_app"},
    {"text": "what is on my screen", "intent": "vision_analyze"},
    {"text": "take a screenshot and explain", "intent": "vision_analyze"},
    {"text": "remember that my meeting is at 5", "intent": "remember_fact"},
    {"text": "who are you", "intent": "identity_query"},
]


class NLUTrainer:
    """
    Trains and evaluates a local TF-IDF + LogisticRegression intent classifier.
    """

    def __init__(
        self,
        dataset_path: str = DEFAULT_DATASET_PATH,
        model_path: str = DEFAULT_MODEL_PATH,
    ):
        self.dataset_path = Path(dataset_path)
        self.model_path = Path(model_path)
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.pipeline = None

    def ensure_seed_dataset(self) -> None:
        if not self.dataset_path.exists():
            with open(self.dataset_path, "w", encoding="utf-8") as f:
                for row in SEED_SAMPLES:
                    f.write(json.dumps(row) + "\n")

    def load_dataset(self) -> Tuple[List[str], List[str]]:
        self.ensure_seed_dataset()
        texts, labels = [], []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                texts.append(item["text"])
                labels.append(item["intent"])
        return texts, labels

    def train(self) -> Dict[str, float]:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        texts, labels = self.load_dataset()
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        )
        pipe.fit(texts, labels)
        train_acc = float(pipe.score(texts, labels))

        with open(self.model_path, "wb") as f:
            pickle.dump(pipe, f)

        self.pipeline = pipe
        return {"samples": len(texts), "train_accuracy": round(train_acc, 4)}

    def load(self) -> None:
        with open(self.model_path, "rb") as f:
            self.pipeline = pickle.load(f)

    def predict(self, text: str) -> Tuple[str, float]:
        if self.pipeline is None:
            self.load()
        probs = self.pipeline.predict_proba([text])[0]
        idx = int(probs.argmax())
        label = str(self.pipeline.classes_[idx])
        return label, round(float(probs[idx]), 4)


if __name__ == "__main__":
    trainer = NLUTrainer()
    metrics = trainer.train()
    print(f"[NLUTrainer] Training complete: {metrics}")
