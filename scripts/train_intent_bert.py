"""意图分类 BERT 微调脚本 — 离线训练，导出 ONNX + 质心向量。

模型选择：hfl/rbt6 (RoBERTa-6层裁剪版, ~60M参数)
  - 中文效果好，参数量适中
  - ONNX Runtime 下推理 ~10ms (RK3588)

训练策略：
  1. 合成数据预训练分类头（4000条）
  2. 真实数据微调最后2层+分类头（73条）
  3. 计算各意图质心向量用于 OOD 检测
  4. 导出 ONNX + INT8 动态量化

用法:
  pip install transformers torch onnx onnxruntime numpy
  python scripts/train_intent_bert.py

输出:
  models/intent_bert/
  ├── model.onnx           # ONNX 模型（动态量化后）
  ├── tokenizer/           # tokenizer 文件
  ├── centroids.npy        # 各类别质心向量
  ├── label_map.json       # label <-> id 映射
  └── training_report.json # 训练报告
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── 配置 ──
MODEL_NAME = "hfl/rbt6"  # RoBERTa 6层, ~60M 参数
MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS_PRETRAIN = 8   # 合成数据预训练
EPOCHS_FINETUNE = 15  # 真实数据微调
LR_PRETRAIN = 2e-5
LR_FINETUNE = 5e-6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = Path("models/intent_bert")
REAL_DATA = Path("app/data/intent_train.json")
SYNTH_DATA = Path("app/data/intent_train_synth.json")  # 可选：合成增强数据

# 意图标签（含 OOD）
LABELS = ["data_query", "alarm_check", "knowledge_qa", "metric_broadcast", "chitchat", "ood"]


# ── 数据集 ──

class IntentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = MAX_LEN):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length",
                                    max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ── 模型 ──

class IntentClassifier(nn.Module):
    """BERT + 分类头，同时输出 [CLS] 句向量用于质心计算。"""

    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS]
        logits = self.classifier(self.dropout(cls_output))

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return {"loss": loss, "logits": logits, "cls_embedding": cls_output}


# ── 数据加载 ──

def load_real_data() -> tuple[list[str], list[str]]:
    with REAL_DATA.open(encoding="utf-8") as f:
        data = json.load(f)
    texts, labels = [], []
    for d in data:
        label = d["label"]
        if label == "device_control":
            continue  # 设备控制在安全检查层处理，不进意图分类
        texts.append(d["text"])
        labels.append(label)
    return texts, labels


def generate_ood_samples() -> list[str]:
    """生成 OOD（非领域）样本。"""
    return [
        "今天天气怎么样", "北京天气预报", "明天会下雨吗",
        "帮我订个外卖", "推荐一部电影", "最近有什么新闻",
        "股票行情怎么样", "帮我导航去机场", "今天星期几",
        "讲个笑话", "唱首歌", "你会下棋吗",
        "帮我翻译一下英文", "计算123乘456", "几点了",
        "帮我设个闹钟", "附近有什么餐厅", "我想听音乐",
        "怎么做红烧肉", "推荐一本好书", "世界杯谁赢了",
        "帮我查快递", "打车去火车站", "酒店怎么预订",
        "我的快递到哪了", "飞机票多少钱", "高铁时刻表",
        "帮我写个作文", "这道数学题怎么解", "英语怎么学",
        "我让你查询", "帮我查一下", "查询一下",
        "我的任务是什么", "你能帮我做什么", "有什么功能",
        "今天是什么日子", "放假安排", "节日快乐",
        "你觉得人工智能会取代人类吗", "宇宙有多大", "地球到月球多远",
    ]


def generate_synth_data(label_map: dict[str, int]) -> tuple[list[str], list[int]]:
    """用模板生成合成训练数据。"""
    templates = {
        "data_query": [
            "{device}的{metric}是多少", "查一下{metric}", "当前{metric}数值",
            "{metric}现在多少", "看看{device}的{metric}", "{metric}数据",
            "查看{metric}变化", "最新的{metric}", "{device}{metric}正常吗",
            "今天的{metric}统计", "{metric}趋势怎样", "实时{metric}",
        ],
        "knowledge_qa": [
            "{concept}是什么", "什么是{concept}", "{concept}什么意思",
            "{concept}的原理", "{concept}怎么工作", "解释一下{concept}",
            "{concept}有什么用", "{concept}和{concept2}的区别",
            "{concept}怎么维护", "{concept}故障怎么处理",
        ],
        "metric_broadcast": [
            "播报{metric}", "读一下{metric}数据", "语音报告{metric}",
            "报一下当前{metric}", "念一下{metric}值", "播报设备状态",
            "汇报一下{metric}", "语音播报{metric}信息",
        ],
        "chitchat": [
            "你好啊", "嗨", "在不在", "你叫什么", "谢谢你",
            "太棒了", "好厉害", "辛苦了", "下班了", "加油",
            "晚安", "早安", "中午好", "你怎么样", "最近好吗",
        ],
        "alarm_check": [
            "有没有告警", "最近有{alarm_type}吗", "告警记录",
            "查看故障信息", "{alarm_type}告警怎么处理", "报警记录查询",
            "有异常吗", "设备有故障吗", "检查告警状态",
        ],
    }

    fills = {
        "device": ["1号电池", "2号PCS", "3号变压器", "储能柜A", "设备", "电池组", "电池"],
        "metric": ["电压", "电流", "SOC", "SOH", "温度", "功率", "发电量", "频率", "容量"],
        "concept": ["BMS", "PCS", "EMS", "SOC", "SOH", "储能系统", "电池均衡", "热管理", "并网", "逆变器"],
        "concept2": ["PCS", "BMS", "EMS", "逆变器"],
        "alarm_type": ["过压", "过温", "通信", "过流", "欠压", "绝缘"],
    }

    import random
    random.seed(42)
    texts, labels = [], []

    for label, tmpls in templates.items():
        label_id = label_map[label]
        for _ in range(80):  # 每类 80 条
            tmpl = random.choice(tmpls)
            filled = tmpl
            for key, vals in fills.items():
                while f"{{{key}}}" in filled:
                    filled = filled.replace(f"{{{key}}}", random.choice(vals), 1)
            texts.append(filled)
            labels.append(label_id)

    return texts, labels


# ── 训练 ──

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch in loader:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids, attention_mask, labels=labels)
        loss = out["loss"]
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        preds = out["logits"].argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids, attention_mask)
            preds = out["logits"].argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


# ── 质心计算 ──

def compute_centroids(model, texts: list[str], labels: list[int],
                      tokenizer, device, label_count: int) -> np.ndarray:
    """计算各类别的 [CLS] 句向量质心。"""
    model.eval()
    ds = IntentDataset(texts, labels, tokenizer)
    loader = DataLoader(ds, batch_size=32)

    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            out = model(input_ids, attention_mask)
            emb = out["cls_embedding"].cpu().numpy()
            lab = batch["labels"].numpy()
            all_embeddings.append(emb)
            all_labels.append(lab)

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)

    # L2 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-8)

    centroids = np.zeros((label_count, embeddings.shape[1]), dtype=np.float32)
    for i in range(label_count):
        mask = labels_arr == i
        if mask.any():
            centroids[i] = embeddings[mask].mean(axis=0)

    # 归一化质心
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / (norms + 1e-8)

    return centroids


# ── ONNX 导出 ──

def export_onnx(model, tokenizer, output_path: Path):
    model.eval()
    model.to("cpu")

    dummy = tokenizer("测试输入", return_tensors="pt", max_length=MAX_LEN,
                       padding="max_length", truncation=True)

    class OnnxWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            out = self.model(input_ids, attention_mask)
            return out["logits"], out["cls_embedding"]

    wrapper = OnnxWrapper(model)

    torch.onnx.export(
        wrapper,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(output_path / "model.onnx"),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits", "cls_embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
            "cls_embedding": {0: "batch"},
        },
        opset_version=14,
    )
    logger.info("ONNX 导出完成: %s", output_path / "model.onnx")

    # INT8 动态量化
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            str(output_path / "model.onnx"),
            str(output_path / "model_int8.onnx"),
            weight_type=QuantType.QInt8,
        )
        logger.info("INT8 动态量化完成: %s", output_path / "model_int8.onnx")
    except ImportError:
        logger.warning("onnxruntime.quantization 未安装，跳过量化")


# ── 主流程 ──

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    label_map = {label: i for i, label in enumerate(LABELS)}
    id_to_label = {i: label for label, i in label_map.items()}

    logger.info("=== 意图分类 BERT 训练 ===")
    logger.info("模型: %s | 标签: %s | 设备: %s", MODEL_NAME, LABELS, DEVICE)

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ── 阶段 1: 合成数据预训练 ──
    logger.info("--- 阶段 1: 合成数据预训练 ---")
    synth_texts, synth_labels = generate_synth_data(label_map)

    # 加入 OOD 样本
    ood_samples = generate_ood_samples()
    ood_label = label_map["ood"]
    synth_texts.extend(ood_samples)
    synth_labels.extend([ood_label] * len(ood_samples))

    logger.info("合成数据: %d 条 (含 OOD %d 条)", len(synth_texts), len(ood_samples))

    model = IntentClassifier(MODEL_NAME, num_labels=len(LABELS)).to(DEVICE)
    synth_ds = IntentDataset(synth_texts, synth_labels, tokenizer)
    synth_loader = DataLoader(synth_ds, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=0.01)

    for epoch in range(EPOCHS_PRETRAIN):
        loss, acc = train_epoch(model, synth_loader, optimizer, DEVICE)
        logger.info("Pretrain epoch %d/%d | loss=%.4f acc=%.3f", epoch + 1, EPOCHS_PRETRAIN, loss, acc)

    # ── 阶段 2: 真实数据微调（冻结前4层，只微调后2层+分类头）──
    logger.info("--- 阶段 2: 真实数据微调 ---")
    real_texts, real_labels_str = load_real_data()
    real_labels = [label_map.get(l, label_map["chitchat"]) for l in real_labels_str]
    logger.info("真实数据: %d 条", len(real_texts))

    # 冻结 BERT 前4层
    for name, param in model.bert.named_parameters():
        if "encoder.layer" in name:
            layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_num < 4:
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("可训练参数: %d / %d (%.1f%%)", trainable, total, trainable / total * 100)

    real_ds = IntentDataset(real_texts, real_labels, tokenizer)
    real_loader = DataLoader(real_ds, batch_size=8, shuffle=True)

    optimizer_ft = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_FINETUNE, weight_decay=0.01,
    )

    best_acc = 0.0
    for epoch in range(EPOCHS_FINETUNE):
        loss, acc = train_epoch(model, real_loader, optimizer_ft, DEVICE)
        if acc > best_acc:
            best_acc = acc
        logger.info("Finetune epoch %d/%d | loss=%.4f acc=%.3f (best=%.3f)",
                     epoch + 1, EPOCHS_FINETUNE, loss, acc, best_acc)

    # ── 阶段 3: 质心计算 ──
    logger.info("--- 阶段 3: 质心向量计算 ---")
    all_texts = real_texts + synth_texts
    all_labels_int = real_labels + synth_labels
    centroids = compute_centroids(model, all_texts, all_labels_int, tokenizer, DEVICE, len(LABELS))
    np.save(str(OUTPUT_DIR / "centroids.npy"), centroids)
    logger.info("质心向量已保存: %s | shape=%s", OUTPUT_DIR / "centroids.npy", centroids.shape)

    # ── 阶段 4: 导出 ──
    logger.info("--- 阶段 4: ONNX 导出 + 量化 ---")
    export_onnx(model, tokenizer, OUTPUT_DIR)
    tokenizer.save_pretrained(str(OUTPUT_DIR / "tokenizer"))

    # 保存标签映射
    (OUTPUT_DIR / "label_map.json").write_text(
        json.dumps({"label_to_id": label_map, "id_to_label": id_to_label},
                    ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 训练报告
    report = {
        "model": MODEL_NAME,
        "labels": LABELS,
        "synth_samples": len(synth_texts),
        "real_samples": len(real_texts),
        "ood_samples": len(ood_samples),
        "best_accuracy": best_acc,
        "centroid_shape": list(centroids.shape),
        "output_files": [
            "model.onnx", "model_int8.onnx", "tokenizer/",
            "centroids.npy", "label_map.json",
        ],
    }
    (OUTPUT_DIR / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    logger.info("=== 训练完成 ===")
    logger.info("输出目录: %s", OUTPUT_DIR.resolve())
    logger.info("报告: %s", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
