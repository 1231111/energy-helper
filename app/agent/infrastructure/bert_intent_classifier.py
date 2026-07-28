"""BERT 意图分类器 — ONNX Runtime 推理 + 质心距离 OOD 检测。

推理流程：
  input_text → tokenizer → ONNX model → logits + cls_embedding
                                            ↓              ↓
                                       softmax 意图    余弦距离 → 最近质心
                                            ↓              ↓
                                     距离 < 阈值?  ──→  返回意图
                                     距离 > 阈值?  ──→  OOD 拒识

RK3588 部署：使用 model_int8.onnx，推理 ~8-15ms。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_DIR = Path("models/intent_bert")
_OOD_THRESHOLD = 0.55  # 余弦相似度低于此值判定为 OOD


class BertIntentClassifier:
    """ONNX + 质心距离的意图分类器。"""

    def __init__(self):
        self._session = None
        self._tokenizer = None
        self._centroids: np.ndarray | None = None
        self._id_to_label: dict[int, str] = {}
        self._label_to_id: dict[str, int] = {}
        self._ready = False
        self._max_len = 64

    def load(self) -> bool:
        t0 = time.time()
        try:
            # 优先加载 INT8 量化模型
            model_path = _MODEL_DIR / "model_int8.onnx"
            if not model_path.exists():
                model_path = _MODEL_DIR / "model.onnx"
            if not model_path.exists():
                logger.info("[INTENT][BERT] 模型文件不存在: %s，跳过", model_path)
                return False

            import onnxruntime as ort
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 2
            self._session = ort.InferenceSession(str(model_path), sess_options)

            # 加载 tokenizer
            tokenizer_dir = _MODEL_DIR / "tokenizer"
            if not tokenizer_dir.exists():
                logger.warning("[INTENT][BERT] tokenizer 目录不存在")
                return False
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))

            # 加载质心
            centroid_path = _MODEL_DIR / "centroids.npy"
            if centroid_path.exists():
                self._centroids = np.load(str(centroid_path))
                logger.info("[INTENT][BERT] 质心已加载 | shape=%s", self._centroids.shape)
            else:
                logger.warning("[INTENT][BERT] 质心文件不存在，OOD 检测降级为 softmax")

            # 加载标签映射
            label_path = _MODEL_DIR / "label_map.json"
            if label_path.exists():
                data = json.loads(label_path.read_text(encoding="utf-8"))
                self._id_to_label = {int(k): v for k, v in data["id_to_label"].items()}
                self._label_to_id = data["label_to_id"]

            self._ready = True
            elapsed = (time.time() - t0) * 1000
            logger.info(
                "[INTENT][BERT] 加载完成 | model=%s | labels=%d | %.1fms",
                model_path.name, len(self._id_to_label), elapsed,
            )
            return True

        except Exception as exc:
            logger.warning("[INTENT][BERT] 加载失败: %s", exc)
            self._ready = False
            return False

    def predict(self, text: str) -> tuple[str, float, bool]:
        """返回 (label, confidence, is_ood)。

        confidence: 质心余弦相似度（越高越匹配）
        is_ood: True 表示超出能力范围
        """
        if not self._ready or not text.strip():
            return "chitchat", 0.0, False

        t0 = time.time()

        # Tokenize
        inputs = self._tokenizer(
            text, truncation=True, padding="max_length",
            max_length=self._max_len, return_tensors="np",
        )

        # ONNX 推理
        outputs = self._session.run(
            ["logits", "cls_embedding"],
            {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            },
        )
        logits = outputs[0][0]  # (num_labels,)
        cls_emb = outputs[1][0]  # (hidden_size,)

        elapsed = (time.time() - t0) * 1000

        # Softmax
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        pred_id = int(probs.argmax())
        pred_label = self._id_to_label.get(pred_id, "chitchat")
        softmax_conf = float(probs[pred_id])

        # 质心距离 OOD 检测
        is_ood = False
        centroid_sim = softmax_conf  # fallback

        if self._centroids is not None:
            # L2 归一化
            emb_norm = cls_emb / (np.linalg.norm(cls_emb) + 1e-8)
            # 计算与各类别质心的余弦相似度
            similarities = self._centroids @ emb_norm  # (num_labels,)
            best_sim_idx = int(similarities.argmax())
            centroid_sim = float(similarities[best_sim_idx])
            centroid_label = self._id_to_label.get(best_sim_idx, "ood")

            # OOD 判定
            if centroid_sim < _OOD_THRESHOLD:
                is_ood = True
                pred_label = "ood"
            elif centroid_label == "ood":
                is_ood = True
                pred_label = "ood"
            else:
                pred_label = centroid_label

        logger.debug(
            "[INTENT][BERT] text=%r | label=%s | softmax=%.3f | centroid_sim=%.3f | ood=%s | %.1fms",
            text[:30], pred_label, softmax_conf, centroid_sim, is_ood, elapsed,
        )
        return pred_label, centroid_sim, is_ood

    @property
    def is_ready(self) -> bool:
        return self._ready


bert_intent_classifier = BertIntentClassifier()
