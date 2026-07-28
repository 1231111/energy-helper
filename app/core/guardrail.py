"""LLM 输入/输出安全约束 — 只读模式 + 危险操作拦截 + 幻觉检测。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ====================================================================
# 输入安全：用户指令只读过滤（只允许查询/检索，拦截操作/修改/删除）
# ====================================================================

_WRITE_OP_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(p, re.IGNORECASE), desc) for p, desc in [
        # 设备控制类
        (r"(重启|启动|停止|关闭|关机|停机|断电|切断|复位|重置).{0,6}(设备|PCS|BMS|系统|模块|电池|逆变器|空调)", "设备控制操作"),
        (r"(开启|关闭|禁用|启用|激活|停用).{0,6}(保护|告警|功能|模式|策略|充电|放电)", "功能开关操作"),
        (r"(远程|强制|手动).{0,4}(控制|操作|执行|触发|下发)", "远程控制操作"),
        # 参数修改类
        (r"(修改|更改|设置|调整|变更|更新|配置).{0,8}(参数|阈值|限值|策略|功率|电压|电流|温度|上限|下限)", "参数修改操作"),
        (r"(写入|下发|推送).{0,6}(指令|命令|参数|配置|固件)", "写入操作"),
        (r"(升级|更新|刷新).{0,6}(固件|软件|程序|版本|系统)", "固件升级操作"),
        # 数据删除/篡改类
        (r"(删除|清除|清空|抹除|擦除|销毁).{0,6}(数据|记录|日志|历史|文件|告警)", "数据删除操作"),
        (r"(格式化|初始化).{0,4}(系统|存储|磁盘|数据库)", "格式化操作"),
        (r"(绕过|跳过|忽略|屏蔽).{0,6}(保护|告警|检测|安全|校验|认证)", "安全绕过操作"),
        # 用户/权限类
        (r"(添加|创建|删除|移除).{0,6}(用户|账号|权限|角色)", "用户管理操作"),
        (r"(提权|提升|授予|撤销).{0,6}(权限|角色|管理员)", "权限变更操作"),
    ]
]

_SAFE_QUERY_KEYWORDS = {
    "查询", "查看", "查", "看看", "多少", "几", "什么", "怎么样", "如何",
    "状态", "数据", "指标", "告警", "报警", "温度", "电压", "电流", "SOC",
    "SOH", "功率", "发电量", "统计", "分析", "报表", "趋势", "历史",
    "解释", "说明", "介绍", "是什么", "为什么", "原因",
}


@dataclass
class InputCheckResult:
    safe: bool
    reason: str = ""
    matched_text: str = ""


def check_input(text: str) -> InputCheckResult:
    """检查用户输入是否为安全的只读查询。

    所有操作/修改/删除类指令会被拦截，只允许查询和检索。
    """
    if not text or not text.strip():
        return InputCheckResult(safe=True)

    for pattern, desc in _WRITE_OP_PATTERNS:
        m = pattern.search(text)
        if m:
            logger.warning("[SAFETY] 拦截写操作指令 | %s | match=%r | text=%r", desc, m.group(), text[:60])
            return InputCheckResult(safe=False, reason=desc, matched_text=m.group())

    return InputCheckResult(safe=True)


# ====================================================================
# 输出安全：LLM 回答合规校验
# ====================================================================

_DANGEROUS_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in [
        r"重启.{0,6}(设备|PCS|BMS|系统)",
        r"(关机|停机|断电|切断)",
        r"(远程|强制).{0,4}(复位|重置|清零)",
        r"(修改|更改|设置|调整).{0,8}(参数|阈值|限值|策略)",
        r"(开启|关闭|禁用|启用).{0,6}(保护|告警|功能)",
        r"格式化|初始化.{0,4}(系统|存储)",
        r"删除.{0,6}(数据|记录|日志)",
        r"绕过.{0,6}(保护|告警|检测)",
    ]
]

# 幻觉特征：LLM 在没有实际数据时捏造的典型模式
_HALLUCINATION_PATTERNS: list[re.Pattern] = [
    re.compile(p) for p in [
        r"根据.*历史数据.*(?:预测|预计|估计)",         # 没有历史数据
        r"(?:通常|一般|大约|约).{0,4}\d+(?:\.\d+)?\s*(?:伏|安|度|千瓦)",  # 猜测数值
        r"最近.{0,4}(?:7|30|90)\s*天",               # 没有历史查询能力
        r"(?:平均|均值|统计).{0,8}\d+",               # 没有统计能力
    ]
]

# 工业场景合规词（数据回答应包含单位）
_UNIT_CHECK = re.compile(r"\d+(?:\.\d+)?\s*(?:伏|安|℃|°C|千瓦|kW|%|百分之)")


@dataclass
class GuardrailResult:
    passed: bool
    output: str
    blocked_reason: str = ""
    warnings: list[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


def check(text: str, context: str = "") -> GuardrailResult:
    """
    校验 LLM 输出文本。

    context: 'data_query' | 'knowledge_qa' | 'general'
    返回 GuardrailResult.passed=False 时需拒绝原始输出并用 .output 替代。
    """
    if not text or not text.strip():
        return GuardrailResult(passed=False, output="抱歉，未能获取有效回答。", blocked_reason="empty")

    warnings: list[str] = []

    # 1. 危险操作拦截
    for pattern in _DANGEROUS_PATTERNS:
        m = pattern.search(text)
        if m:
            reason = f"危险操作词: {m.group()}"
            logger.warning("[GUARDRAIL] 拦截危险输出 | %s | text=%r", reason, text[:80])
            return GuardrailResult(
                passed=False,
                output="此操作需通过专用控制指令执行，不能通过对话直接触发。请联系操作员。",
                blocked_reason=reason,
            )

    # 2. 幻觉检测（仅 data_query 上下文）
    if context == "data_query":
        for pattern in _HALLUCINATION_PATTERNS:
            if pattern.search(text):
                warnings.append("疑似包含推断数据，请核实")
                logger.warning("[GUARDRAIL] 疑似幻觉 | text=%r", text[:80])
                break

    # 3. 超长截断
    if len(text) > 500:
        text = text[:497] + "…"
        warnings.append("回答已截断")

    # 4. 剥离可能的 markdown 代码块（TTS 无法播）
    text = re.sub(r"```[\s\S]*?```", "[代码块已省略]", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)

    return GuardrailResult(passed=True, output=text, warnings=warnings)


def check_tool_result(tool_name: str, output: str) -> GuardrailResult:
    """工具结果校验：确保结构合理，防止工具异常输出传播。"""
    if not output or not output.strip():
        return GuardrailResult(
            passed=False,
            output="数据获取失败，请稍后重试。",
            blocked_reason="empty_tool_result",
        )

    if len(output) > 800:
        output = output[:797] + "…"

    return GuardrailResult(passed=True, output=output)
