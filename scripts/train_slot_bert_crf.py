"""槽位提取 BERT+CRF 训练脚本 — 意图+槽位联合建模。

训练数据格式（BIO 标注）：
  "查 下 3 号 电 池 的 S O C"
  "O O B-DEVICE_ID I-DEVICE_ID B-DEVICE_TYPE I-DEVICE_TYPE O B-METRIC I-METRIC I-METRIC"

用法:
  pip install transformers torch torchcrf
  python scripts/train_slot_bert_crf.py

输出:
  models/slot_bert_crf/
  ├── model.onnx
  ├── tokenizer/
  ├── slot_label_map.json
  └── training_report.json
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_NAME = "hfl/rbt6"
MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS = 20
LR = 3e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = Path("models/slot_bert_crf")

# BIO 标签
SLOT_LABELS = [
    "O",
    "B-DEVICE_ID", "I-DEVICE_ID",
    "B-DEVICE_TYPE", "I-DEVICE_TYPE",
    "B-METRIC", "I-METRIC",
    "B-ALARM_TYPE", "I-ALARM_TYPE",
    "B-TIME_RANGE", "I-TIME_RANGE",
    "[PAD]",
]


def generate_training_data() -> list[dict]:
    """生成 BIO 标注训练数据。"""
    templates = [
        # (模板, 槽位定义)
        ("{id}{dev}的{metric}是多少", ["DEVICE_ID", "DEVICE_TYPE", None, "METRIC"]),
        ("查一下{id}{dev}的{metric}", ["DEVICE_ID", "DEVICE_TYPE", None, "METRIC"]),
        ("{id}{dev}{alarm}告警", ["DEVICE_ID", "DEVICE_TYPE", "ALARM_TYPE"]),
        ("查看{id}{dev}的{metric}数据", ["DEVICE_ID", "DEVICE_TYPE", None, "METRIC"]),
        ("{time}{metric}趋势", ["TIME_RANGE", "METRIC"]),
        ("{id}{dev}{metric}正常吗", ["DEVICE_ID", "DEVICE_TYPE", "METRIC"]),
        ("播报{id}{dev}的{metric}", ["DEVICE_ID", "DEVICE_TYPE", None, "METRIC"]),
        ("{dev}有{alarm}吗", ["DEVICE_TYPE", None, "ALARM_TYPE"]),
    ]

    fills = {
        "id": ["1号", "2号", "3号", "A", "B", "#1", "#2"],
        "dev": ["电池", "PCS", "BMS", "变压器", "储能柜", "电池组"],
        "metric": ["SOC", "SOH", "电压", "电流", "温度", "功率", "容量"],
        "alarm": ["过压", "过温", "过流", "通信异常", "过充", "欠压"],
        "time": ["今天", "本周", "昨天", "最近1小时"],
    }

    random.seed(42)
    data = []

    for _ in range(300):
        tmpl_idx = random.randint(0, len(templates) - 1)
        tmpl, slot_defs = templates[tmpl_idx]

        chosen = {
            "id": random.choice(fills["id"]),
            "dev": random.choice(fills["dev"]),
            "metric": random.choice(fills["metric"]),
            "alarm": random.choice(fills["alarm"]),
            "time": random.choice(fills["time"]),
        }

        text = tmpl.format(**chosen)
        chars = list(text)

        # BIO 标注
        bio = ["O"] * len(chars)
        pos = 0
        for key in ["id", "dev", "metric", "alarm", "time"]:
            placeholder = f"{{{key}}}"
            if placeholder not in tmpl:
                continue
            val = chosen[key]
            idx = text.find(val, pos)
            if idx == -1:
                continue
            slot_name = {
                "id": "DEVICE_ID", "dev": "DEVICE_TYPE",
                "metric": "METRIC", "alarm": "ALARM_TYPE", "time": "TIME_RANGE",
            }[key]
            bio[idx] = f"B-{slot_name}"
            for j in range(idx + 1, idx + len(val)):
                bio[j] = f"I-{slot_name}"
            pos = idx + len(val)

        data.append({"chars": chars, "labels": bio})

    return data


class SlotDataset(Dataset):
    def __init__(self, data: list[dict], tokenizer, label_map: dict, max_len: int = MAX_LEN):
        self.data = data
        self.tokenizer = tokenizer
        self.label_map = label_map
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        chars = item["chars"]
        labels = item["labels"]

        encoding = self.tokenizer(
            chars, is_split_into_words=True, truncation=True,
            padding="max_length", max_length=self.max_len, return_tensors="pt",
        )

        label_ids = [self.label_map["[PAD]"]]  # [CLS]
        word_ids = encoding.word_ids()
        prev_word_id = None
        for word_id in word_ids[1:]:
            if word_id is None:
                label_ids.append(self.label_map["[PAD]"])
            elif word_id != prev_word_id:
                label_ids.append(self.label_map.get(labels[word_id], 0))
            else:
                label_ids.append(self.label_map["[PAD]"])
            prev_word_id = word_id

        while len(label_ids) < self.max_len:
            label_ids.append(self.label_map["[PAD]"])
        label_ids = label_ids[:self.max_len]

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }


class BertCRFSlotModel(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)
        self.num_labels = num_labels

        try:
            from torchcrf import CRF
            self.crf = CRF(num_labels, batch_first=True)
            self._use_crf = True
            logger.info("使用 CRF 层")
        except ImportError:
            self.crf = None
            self._use_crf = False
            logger.info("torchcrf 未安装，使用 CrossEntropy 替代")

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence = outputs.last_hidden_state
        emissions = self.classifier(self.dropout(sequence))

        loss = None
        if labels is not None:
            if self._use_crf:
                mask = attention_mask.bool()
                loss = -self.crf(emissions, labels, mask=mask, reduction="mean")
            else:
                loss = nn.CrossEntropyLoss(ignore_index=-100)(
                    emissions.view(-1, self.num_labels), labels.view(-1),
                )

        return {"loss": loss, "emissions": emissions}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    label_map = {label: i for i, label in enumerate(SLOT_LABELS)}
    id_to_label = {i: label for label, i in label_map.items()}

    logger.info("=== 槽位 BERT+CRF 训练 ===")
    logger.info("模型: %s | 标签: %s | 设备: %s", MODEL_NAME, SLOT_LABELS, DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data = generate_training_data()
    logger.info("训练数据: %d 条", len(data))

    ds = SlotDataset(data, tokenizer, label_map)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model = BertCRFSlotModel(MODEL_NAME, num_labels=len(SLOT_LABELS)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            out = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
                batch["labels"].to(DEVICE),
            )
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        logger.info("Epoch %d/%d | loss=%.4f", epoch + 1, EPOCHS, total_loss / len(loader))

    # 导出 ONNX
    model.eval()
    model.to("cpu")
    dummy = tokenizer("测试", return_tensors="pt", max_length=MAX_LEN,
                       padding="max_length", truncation=True)

    class SlotOnnxWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            out = self.model(input_ids, attention_mask)
            return out["emissions"]

    torch.onnx.export(
        SlotOnnxWrapper(model),
        (dummy["input_ids"], dummy["attention_mask"]),
        str(OUTPUT_DIR / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["emissions"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "emissions": {0: "batch", 1: "seq"},
        },
        opset_version=14,
    )

    tokenizer.save_pretrained(str(OUTPUT_DIR / "tokenizer"))

    (OUTPUT_DIR / "slot_label_map.json").write_text(
        json.dumps({"label_to_id": label_map, "id_to_label": id_to_label},
                    ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info("=== 槽位训练完成 ===")
    logger.info("输出: %s", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
