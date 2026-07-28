"""ML 意图分类器 — TF-IDF(char 1-3gram) + LinearSVC，训练样本来自 intent_train.json。

优先级：ML 模型（置信度 >= 阈值）> 关键词规则 > 默认 chitchat
"""

from __future__ import annotations

import json
import logging
import pickle
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_TRAIN_FILE = Path("app/data/intent_train.json")
_MODEL_CACHE = Path("models/intent_classifier.pkl")
_CONFIDENCE_THRESHOLD = 0.55


def _load_train_data() -> tuple[list[str], list[str]]:
    with _TRAIN_FILE.open(encoding="utf-8") as f:
        data = json.load(f)
    texts = [d["text"] for d in data]
    labels = [d["label"] for d in data]
    return texts, labels


def _train() -> tuple:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import Pipeline
    from sklearn.calibration import CalibratedClassifierCV

    texts, labels = _load_train_data()

    # char 1-3gram 对中文无需分词，效果好
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            max_features=8000,
            sublinear_tf=True,
        )),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000), cv=3)),
    ])
    pipeline.fit(texts, labels)
    logger.info("[INTENT][ML] 训练完成 | 样本=%d | 类别=%s", len(texts), list(set(labels)))
    return pipeline


class MLIntentClassifier:
    """TF-IDF + LinearSVC 意图分类器，支持置信度估计。"""

    def __init__(self):
        self._pipeline = None
        self._ready = False
        self._lock = threading.Lock()
        self._classes: list[str] = []

    def load(self) -> None:
        t0 = time.time()
        try:
            _MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)

            train_mtime = _TRAIN_FILE.stat().st_mtime if _TRAIN_FILE.exists() else 0
            cache_mtime = _MODEL_CACHE.stat().st_mtime if _MODEL_CACHE.exists() else 0

            if _MODEL_CACHE.exists() and cache_mtime >= train_mtime:
                with _MODEL_CACHE.open("rb") as f:
                    self._pipeline = pickle.load(f)
                logger.info("[INTENT][ML] 加载缓存模型 | %.0fms", (time.time() - t0) * 1000)
            else:
                self._pipeline = _train()
                with _MODEL_CACHE.open("wb") as f:
                    pickle.dump(self._pipeline, f)
                logger.info("[INTENT][ML] 训练并缓存 | %.0fms", (time.time() - t0) * 1000)

            self._classes = list(self._pipeline.classes_)
            self._ready = True
        except Exception as exc:
            logger.warning("[INTENT][ML] 加载失败（降级关键词）: %s", exc)
            self._ready = False

    def predict(self, text: str) -> tuple[str, float]:
        """返回 (label, confidence)，confidence 来自概率估计。"""
        if not self._ready or not text.strip():
            return "chitchat", 0.0
        proba = self._pipeline.predict_proba([text])[0]
        best_idx = int(proba.argmax())
        label = self._classes[best_idx]
        confidence = float(proba[best_idx])
        return label, confidence

    @property
    def is_ready(self) -> bool:
        return self._ready


ml_classifier = MLIntentClassifier()
