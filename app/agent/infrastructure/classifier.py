"""意图路由 — 三层架构：

第1层: BERT/MiniLM + 质心距离 OOD 检测（语义理解，~10ms）
       若 BERT 不可用，降级为 TF-IDF+SVM
第2层: 关键词硬规则（确定性指令 100% 准确）
第3层: 领域守卫 + OOD 拒识
"""

from __future__ import annotations

import logging
import re

from app.agent.domain.intent import IntentResult, IntentType
from app.core.config import get_settings

logger = logging.getLogger(__name__)

# ── 第2层：关键词硬规则（精确匹配场景，绕过模型） ──
_KEYWORD_RULES: list[tuple[IntentType, list[str]]] = [
    (IntentType.METRIC_BROADCAST, ["播报", "读一下", "报一下", "语音播报"]),
    (IntentType.ALARM_CHECK, ["告警", "报警"]),
]

# ── 第3层：领域守卫 ──
_DOMAIN_ANCHORS = re.compile(
    r"(电压|电流|功率|温度|电池|电芯|电量|充电|放电|充放电|储能|变流|逆变|"
    r"SOC|SOH|BMS|PCS|EMS|ESS|HVAC|"
    r"告警|报警|故障|巡检|运维|均衡|过充|过放|容量|倍率|"
    r"并网|离网|电网|负载|削峰填谷|调频|调压|备电|"
    r"设备|参数|指标|状态|数据|运行|监控)",
    re.IGNORECASE,
)

_OFF_TOPIC_RE = re.compile(
    r"(天气|新闻|股票|基金|体育|足球|篮球|电影|音乐|歌曲|美食|菜谱|"
    r"星座|运势|游戏|笑话|故事|旅游|酒店|航班|快递|外卖|打车|地图|导航)",
)

_LABEL_TO_INTENT: dict[str, IntentType] = {
    "data_query": IntentType.DATA_QUERY,
    "alarm_check": IntentType.ALARM_CHECK,
    "knowledge_qa": IntentType.KNOWLEDGE_QA,
    "metric_broadcast": IntentType.METRIC_BROADCAST,
    "chitchat": IntentType.CHITCHAT,
    "ood": IntentType.OFF_TOPIC,
}


def _keyword_predict(text: str) -> IntentResult | None:
    text_lower = text.lower()
    for intent, keywords in _KEYWORD_RULES:
        for kw in keywords:
            if kw in text or kw.lower() in text_lower:
                return IntentResult(intent=intent, confidence=0.95, raw_text=text)
    return None


class HybridIntentRouter:
    """三层意图路由器。"""

    def __init__(self):
        self._bert = None    # 第1层：BERT（优先）
        self._tfidf = None   # 第1层：TF-IDF（BERT 不可用时降级）
        self._ready = False

    def load(self) -> None:
        # 尝试加载 BERT 分类器
        try:
            from app.agent.infrastructure.bert_intent_classifier import bert_intent_classifier
            if bert_intent_classifier.load():
                self._bert = bert_intent_classifier
                logger.info("意图路由已加载（BERT + 质心OOD + 关键词 + 领域守卫）")
            else:
                logger.info("[INTENT] BERT 模型不可用，尝试 TF-IDF 降级")
        except Exception as exc:
            logger.info("[INTENT] BERT 加载异常: %s，降级 TF-IDF", exc)

        # BERT 不可用时降级 TF-IDF+SVM
        if self._bert is None:
            try:
                from app.agent.infrastructure.bert_classifier import ml_classifier
                ml_classifier.load()
                if ml_classifier.is_ready:
                    self._tfidf = ml_classifier
                    logger.info("意图路由已加载（TF-IDF降级 + 关键词 + 领域守卫）")
                else:
                    logger.warning("[INTENT] TF-IDF 也加载失败，仅关键词模式")
            except Exception as exc:
                logger.warning("[INTENT] TF-IDF 初始化异常: %s，仅关键词模式", exc)

        self._ready = True

    def predict(self, text: str) -> IntentResult:
        text = text.strip()
        if not text:
            return IntentResult(intent=IntentType.CHITCHAT, confidence=1.0, raw_text=text)

        # ── 第3层前置：明确的非领域话题直接拒绝 ──
        if _OFF_TOPIC_RE.search(text):
            logger.info("[INTENT] 非领域话题 -> OFF_TOPIC | text=%r", text[:40])
            return IntentResult(intent=IntentType.OFF_TOPIC, confidence=0.95, raw_text=text)

        # ── 第2层：关键词硬规则（确定性指令） ──
        kw_result = _keyword_predict(text)
        if kw_result:
            logger.info("[INTENT] 关键词硬规则 -> %s | text=%r", kw_result.intent.value, text[:40])
            return kw_result

        # ── 第1层：BERT / TF-IDF 语义分类 ──
        if self._bert is not None:
            return self._predict_bert(text)
        elif self._tfidf is not None:
            return self._predict_tfidf(text)

        # 都不可用，走领域锚定词简单匹配
        return self._fallback_domain_match(text)

    def _predict_bert(self, text: str) -> IntentResult:
        """第1层：BERT + 质心距离 OOD。"""
        label, confidence, is_ood = self._bert.predict(text)

        if is_ood or label == "ood":
            # OOD → 检查是否有领域锚定词（可能是模型没见过的领域问题）
            if _DOMAIN_ANCHORS.search(text):
                logger.info(
                    "[INTENT] BERT=ood 但有领域词，降级关键词兜底 | conf=%.2f | text=%r",
                    confidence, text[:40],
                )
                return self._fallback_domain_match(text)
            logger.info("[INTENT] BERT -> OFF_TOPIC | conf=%.2f | text=%r", confidence, text[:40])
            return IntentResult(intent=IntentType.OFF_TOPIC, confidence=confidence, raw_text=text)

        intent_type = _LABEL_TO_INTENT.get(label, IntentType.CHITCHAT)

        # 领域守卫：非 chitchat 意图必须含领域锚定词
        if intent_type not in (IntentType.CHITCHAT, IntentType.OFF_TOPIC) and not _DOMAIN_ANCHORS.search(text):
            logger.info(
                "[INTENT] BERT=%s conf=%.2f 但无领域词 -> chitchat | text=%r",
                label, confidence, text[:40],
            )
            return IntentResult(intent=IntentType.CHITCHAT, confidence=0.6, raw_text=text)

        logger.info("[INTENT] BERT -> %s | conf=%.2f | text=%r", label, confidence, text[:40])
        return IntentResult(intent=intent_type, confidence=confidence, raw_text=text)

    def _predict_tfidf(self, text: str) -> IntentResult:
        """第1层降级：TF-IDF + SVM。"""
        settings = get_settings()
        threshold = settings.intent_ml_threshold

        label, confidence = self._tfidf.predict(text)

        if confidence >= threshold:
            intent_type = _LABEL_TO_INTENT.get(label, IntentType.CHITCHAT)
            if intent_type not in (IntentType.CHITCHAT, IntentType.OFF_TOPIC) and not _DOMAIN_ANCHORS.search(text):
                logger.info("[INTENT] TF-IDF=%s 无领域词 -> chitchat | text=%r", label, text[:40])
                return IntentResult(intent=IntentType.CHITCHAT, confidence=0.6, raw_text=text)
            logger.info("[INTENT] TF-IDF -> %s | conf=%.2f", label, confidence)
            return IntentResult(intent=intent_type, confidence=confidence, raw_text=text)

        logger.info("[INTENT] TF-IDF conf=%.2f < %.2f，领域兜底", confidence, threshold)
        return self._fallback_domain_match(text)

    @staticmethod
    def _fallback_domain_match(text: str) -> IntentResult:
        """最终兜底：按领域锚定词做粗粒度匹配。"""
        text_lower = text.lower()

        # 知识问答
        if any(kw in text for kw in ("是什么", "什么是", "什么意思", "原理", "怎么维护")):
            if _DOMAIN_ANCHORS.search(text):
                return IntentResult(intent=IntentType.KNOWLEDGE_QA, confidence=0.7, raw_text=text)

        # 数据查询
        if any(kw in text_lower for kw in ("电压", "电流", "soc", "soh", "温度", "功率", "多少")):
            return IntentResult(intent=IntentType.DATA_QUERY, confidence=0.7, raw_text=text)

        # 告警
        if any(kw in text for kw in ("故障", "异常")):
            return IntentResult(intent=IntentType.ALARM_CHECK, confidence=0.7, raw_text=text)

        logger.info("[INTENT] 全部未命中 -> chitchat | text=%r", text[:40])
        return IntentResult(intent=IntentType.CHITCHAT, confidence=0.5, raw_text=text)

    @property
    def is_ready(self) -> bool:
        return self._ready


IntentClassifier = HybridIntentRouter
KeywordIntentRouter = HybridIntentRouter
classifier = HybridIntentRouter()
