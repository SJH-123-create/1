from __future__ import annotations

import copy
import json
import math
import re
from datetime import date
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any


REPORT_STRUCTURE_MODE = "autonomous"
REPORT_QUALITY_RULES = {
    "data_accuracy": "销售数字只来自当前绑定数据集的销售分析工具结果；不得补全缺失的成本、库存、利润或币种。",
    "analysis_rigor": "区分数据事实、分析判断、待验证原因和运营建议；不把相关性写成确定因果，不把 ROAS 等同于利润。",
    "readability": "按问题复杂度组织 Markdown 内容；标题具体，结论优先，避免重复和套路化章节。",
    "internal_information": "用户报告不得包含工具名、调用参数、内部路径、dataset_id、检索实现、模型或运行统计信息。",
}
_PROHIBITED_USER_REPORT_CONTENT = (
    "Agent 工具名称",
    "工具调用参数或调用过程",
    "内部 dataset_id",
    "内部文件路径",
    "Chroma/Embedding/向量检索实现细节",
    "内部知识库检索记录",
    "模型调用信息",
    "内部运行 ID",
    "Token 和耗时统计",
    "原始工具返回 JSON",
    "开发调试说明",
)

_REPORT_STYLE_BY_TASK = {
    "经营概览": "先给最重要的经营结论，再补充支撑指标；不必为完整性加入无关章节。",
    "商品分析": "围绕商品差异、异常变化和行动优先级组织内容，可用排名或对比表突出差异。",
    "渠道分析": "突出渠道间可比的指标差异，再说明有依据的结论和需要验证的方向。",
    "趋势分析": "按时间变化和关键拐点组织内容，明确趋势口径，不把走势直接写成因果。",
    "异常分析": "先写发生什么变化，再列证据，最后把可能原因标为待验证假设。",
    "流量与投放分析": "结合曝光、点击、转化、广告支出和 ROAS 解释差异，不把 ROAS 当成利润。",
    "商品知识": "直接回答商品知识问题；只有经营问题需要时才把背景知识与销售事实结合。",
    "经营优化": "建议应落到具体商品、渠道和指标；只保留有必要的优化建议和风险边界。",
    "综合分析": "先回应用户真正关心的问题，只保留与该问题有关的分析和章节。",
}

_ANALYSIS_TASK_RULES = (
    (
        "经营概览",
        ("整体", "总体", "概况", "经营情况", "业绩", "gmv", "销售额合计"),
        ("get_sales_overview", "compare_sales_periods"),
    ),
    (
        "商品分析",
        ("商品", "产品", "sku", "单品", "排名", "最差", "最好", "表现"),
        ("get_product_ranking", "compare_sales_periods", "get_sales_overview"),
    ),
    (
        "渠道分析",
        ("渠道", "平台", "天猫", "京东", "抖音", "小程序"),
        ("compare_sales_periods",),
    ),
    (
        "趋势分析",
        ("趋势", "走势", "逐日", "每周", "周度", "月度", "环比", "同比", "时间变化"),
        ("analyze_sales_trend", "compare_sales_periods"),
    ),
    (
        "异常分析",
        ("异常", "骤降", "暴跌", "暴涨", "骤增", "下降最明显", "突然下降", "消失", "波动"),
        ("detect_sales_anomalies", "compare_sales_periods"),
    ),
    (
        "流量与投放分析",
        ("曝光", "点击", "ctr", "cvr", "转化率", "广告", "投放", "roas"),
        ("get_product_ranking", "compare_sales_periods"),
    ),
    (
        "商品知识",
        ("知识", "卖点", "消费场景", "适用人群", "成分", "规格", "市场趋势", "行业趋势", "faq", "定位"),
        ("search_product_knowledge",),
    ),
    (
        "经营优化",
        ("优化", "建议", "策略", "调整", "提升", "改善", "怎么办", "如何", "方案"),
        ("get_sales_overview", "get_product_ranking", "compare_sales_periods", "search_product_knowledge"),
    ),
)

_TOOL_PRIORITY = (
    "get_sales_overview",
    "get_product_ranking",
    "compare_sales_periods",
    "analyze_sales_trend",
    "detect_sales_anomalies",
    "search_product_knowledge",
)

_TOOL_NAMES = (
    "get_sales_overview",
    "get_product_ranking",
    "compare_sales_periods",
    "analyze_sales_trend",
    "detect_sales_anomalies",
    "search_product_knowledge",
)

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_INTERNAL_PATH_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/]|\\\\[\w.-]+\\|(?:^|[\s(（])(?:data|services|docs|prompts|knowledge_base|tests|scripts)[\\/]|(?:^|[\s(（])[\w.-]+\.(?:csv|xlsx|jsonl?|py|db))"
)
_PROHIBITED_HEADING_RE = re.compile(
    r"数据依据|工具(?:调用|名称|参数|结果|轨迹)|检索(?:过程|记录|日志)|内部(?:运行|数据|信息)|模型(?:调用|信息)|调用(?:过程|记录)|技术(?:信息|依据|细节)|调试"
)
_METRIC_CONTEXT_RE = re.compile(
    r"(?i)gmv|销售额|销量|订单量?|下单量|曝光量?|点击量?|广告支出|ctr|cvr|aov|roas|转化率|客单价|环比|同比|变化率|排名|第\s*\d+\s*名|相差|差额|增长|下降|高于|低于|高|低|多出|少于|领先|落后|倍"
)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*(?:%|％|万|亿|千|元|件|单|次))?"
)
_DATE_RE = re.compile(r"\d{4}[-/.年]\d{1,2}(?:[-/.月]\d{1,2}日?)?")
_DURATION_RE = re.compile(r"(?:最近|未来|过去|近)?\s*\d+\s*(?:天|日|周|个月|月|年)")
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+[.、)]\s*")
_ORDERED_LIST_LINE_RE = re.compile(
    r"^(?P<indent>\s*)(?P<number>\d+)(?P<separator>[.、)])(?P<spacing>\s*)(?P<body>.*)$"
)
_ABSOLUTE_CAUSE_RE = re.compile(
    r"(?:完全|主要|基本)由.{0,24}(?:驱动|导致|带动|造成)|必然导致|必定导致|"
    r"一定是.{0,24}(?:因为|导致)|根本原因(?:是|就是)|"
    r"已证实.{0,16}(?:因为|由.{0,12}导致)|增长(?:基本|主要)来自.{0,18}(?:驱动|带动)"
)
_ROAS_AS_PROFIT_RE = re.compile(
    r"(?i)roas[^。；\n]{0,18}(?<!不)(?<!非)(?:等于|就是|代表|可视为)[^。；\n]{0,12}(?:利润|净收益)"
)
_LIMITATION_RE = re.compile(r"缺少|未提供|没有提供|不包含|未包含|无法|不能|不足|暂无|不可判断|无法确认|未声明")


def _normalized(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _matches_task(question: str, task: str, keywords: tuple[str, ...]) -> bool:
    if not any(keyword in question for keyword in keywords):
        return False
    if task == "趋势分析":
        # “市场趋势/行业趋势”属于商品知识问题，不应仅凭“趋势”触发销售趋势工具。
        market_knowledge_only = any(
            phrase in question for phrase in ("市场趋势", "行业趋势", "品类趋势")
        )
        sales_trend_terms = any(
            phrase in question
            for phrase in ("销售趋势", "业绩趋势", "走势", "逐日", "每周", "周度", "月度", "环比", "同比")
        )
        return not market_knowledge_only or sales_trend_terms
    return True


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _extract_date_tokens(question: str) -> list[str]:
    values: list[str] = []
    for raw in re.findall(r"\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?", question):
        normalized = raw.replace("年", "-").replace("月", "-").replace("日", "")
        normalized = normalized.replace("/", "-").replace(".", "-")
        parts = normalized.split("-")
        if len(parts) != 3:
            continue
        try:
            values.append(date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat())
        except ValueError:
            continue
    return values


def _default_scope(dataset_context: Mapping[str, Any] | None) -> dict[str, Any]:
    context = dict(dataset_context or {})
    scope = context.get("default_filter_scope") or {}
    latest = context.get("latest_30_days") or {}
    products = list(scope.get("product_names") or context.get("products") or [])
    channels = list(scope.get("channels") or context.get("channels") or [])
    return {
        "products": products,
        "channels": channels,
        "current_start": scope.get("start_date") or latest.get("current_start"),
        "current_end": scope.get("end_date") or latest.get("current_end"),
        "previous_start": scope.get("previous_start_date") or latest.get("previous_start"),
        "previous_end": scope.get("previous_end_date") or latest.get("previous_end"),
    }


def _extract_explicit_scope(question: str, dataset_context: Mapping[str, Any] | None) -> dict[str, Any]:
    context = dict(dataset_context or {})
    available_products = [str(item) for item in context.get("products") or []]
    available_channels = [str(item) for item in context.get("channels") or []]
    normalized_question = _clean_text(question)
    products = [
        product
        for product in sorted(available_products, key=len, reverse=True)
        if _clean_text(product) and _clean_text(product) in normalized_question
    ]
    channels = [
        channel
        for channel in sorted(available_channels, key=len, reverse=True)
        if _clean_text(channel) and _clean_text(channel) in normalized_question
    ]
    date_tokens = _extract_date_tokens(question)
    current_start = current_end = previous_start = previous_end = None
    time_explicit = False
    latest = context.get("latest_30_days") or {}
    scope = _default_scope(context)
    if len(date_tokens) >= 2:
        time_explicit = True
        current_start, current_end = date_tokens[0], date_tokens[1]
        if len(date_tokens) >= 4:
            previous_start, previous_end = date_tokens[2], date_tokens[3]
    elif any(term in normalized_question for term in ("最近30天", "最近一个月", "近30天", "近一个月")):
        time_explicit = True
        current_start = latest.get("current_start")
        current_end = latest.get("current_end")
        previous_start = latest.get("previous_start")
        previous_end = latest.get("previous_end")
    elif any(term in normalized_question for term in ("当前筛选范围", "当前选择", "当前筛选")):
        time_explicit = True
        current_start = scope.get("current_start")
        current_end = scope.get("current_end")
        previous_start = scope.get("previous_start")
        previous_end = scope.get("previous_end")
    return {
        "products": list(dict.fromkeys(products)),
        "channels": list(dict.fromkeys(channels)),
        "current_start": current_start,
        "current_end": current_end,
        "previous_start": previous_start,
        "previous_end": previous_end,
        "product_explicit": bool(products),
        "channel_explicit": bool(channels),
        "time_explicit": time_explicit,
    }


def _extract_metrics(question: str) -> list[str]:
    normalized = _clean_text(question)
    metric_terms = {
        "gmv": ("gmv", "销售额"),
        "units_sold": ("销量",),
        "orders": ("订单量", "订单数"),
        "ctr": ("ctr", "点击率"),
        "cvr": ("cvr", "转化率"),
        "aov": ("aov", "客单价"),
        "roas": ("roas", "投入产出比"),
    }
    return [metric for metric, terms in metric_terms.items() if any(term in normalized for term in terms)]


def _previous_user_question(conversation_history: Sequence[Mapping[str, Any]] | None) -> str | None:
    for message in reversed(list(conversation_history or [])):
        if str(message.get("role")) != "user":
            continue
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, Mapping) and parsed.get("user_question"):
            return str(parsed["user_question"])
        return content
    return None


def _scope_from_previous(
    previous_question: str | None,
    conversation_history: Sequence[Mapping[str, Any]] | None,
    dataset_context: Mapping[str, Any] | None,
    previous_tool_calls: Sequence[Any] | None,
) -> dict[str, Any]:
    defaults = _default_scope(dataset_context)
    context = dict(dataset_context or {})
    base = {
        **defaults,
        "products": list(context.get("products") or defaults.get("products") or []),
        "channels": list(context.get("channels") or defaults.get("channels") or []),
        "product_explicit": False,
        "channel_explicit": False,
        "time_explicit": False,
    }
    if previous_question:
        explicit = _extract_explicit_scope(previous_question, dataset_context)
        if explicit["product_explicit"]:
            base["products"] = explicit["products"]
            base["product_explicit"] = True
        if explicit["channel_explicit"]:
            base["channels"] = explicit["channels"]
            base["channel_explicit"] = True
        if explicit["time_explicit"]:
            for key in ("current_start", "current_end", "previous_start", "previous_end"):
                base[key] = explicit[key]
            base["time_explicit"] = True
    else:
        # History may have been truncated; recover the effective filters from the last calls.
        history = _bounded_history_for_plan(conversation_history)
        if not history:
            for call in reversed(list(previous_tool_calls or [])):
                arguments = _call_arguments(call)
                products = arguments.get("product_names") or ([arguments.get("product_name")] if arguments.get("product_name") else None)
                channels = arguments.get("channels")
                if products and not base.get("_from_tools_products"):
                    base["products"] = [str(item) for item in products if item]
                    base["_from_tools_products"] = True
                if channels and not base.get("_from_tools_channels"):
                    base["channels"] = [str(item) for item in channels if item]
                    base["_from_tools_channels"] = True
                current_start = arguments.get("current_start") or arguments.get("start_date")
                current_end = arguments.get("current_end") or arguments.get("end_date")
                if current_start and current_end and not base.get("_from_tools_time"):
                    base["current_start"] = current_start
                    base["current_end"] = current_end
                    base["previous_start"] = arguments.get("previous_start")
                    base["previous_end"] = arguments.get("previous_end")
                    base["_from_tools_time"] = True
                if all(base.get(key) for key in ("_from_tools_products", "_from_tools_channels", "_from_tools_time")):
                    break
        for key in list(base):
            if key.startswith("_from_tools_"):
                base.pop(key, None)
    for call in reversed(list(previous_tool_calls or [])):
        result = _call_result(call)
        rows = result.get("rows")
        if _call_name(call) == "detect_sales_anomalies" and isinstance(rows, list) and rows:
            product_name = str(rows[0].get("product_name") or "").strip()
            if product_name:
                base["products"] = [product_name]
                base["product_explicit"] = True
                break
    return base


def _bounded_history_for_plan(history: Sequence[Mapping[str, Any]] | None) -> list[dict[str, str]]:
    return [
        {"role": str(item.get("role") or ""), "content": str(item.get("content") or "")}
        for item in list(history or [])[-8:]
        if str(item.get("role") or "") in {"user", "assistant"}
    ]


def _call_arguments(call: Any) -> dict[str, Any]:
    if isinstance(call, Mapping):
        value = call.get("arguments")
    else:
        value = getattr(call, "arguments", None)
    return dict(value) if isinstance(value, Mapping) else {}


def _contains_any(text: str, terms: Sequence[str]) -> bool:
    normalized = _clean_text(text)
    return any(_clean_text(term) in normalized for term in terms)


def _planning_step(
    step_id: str,
    title: str,
    tools: Sequence[str],
    *,
    kind: str = "analysis",
    metric: str | None = None,
    dimension: str | None = None,
    depends_on_anomaly: bool = False,
    required: bool = True,
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "title": title,
        "kind": kind,
        "tools": list(dict.fromkeys(tools)),
        "metric": metric,
        "dimension": dimension,
        "depends_on_anomaly": depends_on_anomaly,
        "required": required,
        "status": "pending",
    }


def _build_task_steps(
    question: str,
    planning_text: str,
    *,
    simple: bool,
    knowledge_needed: bool,
    scope: dict[str, Any],
    contradiction_reasons: Sequence[str],
) -> list[dict[str, Any]]:
    if contradiction_reasons:
        return []
    normalized = _clean_text(planning_text)
    core = normalized
    for scope_phrase in ("全部商品", "所有商品", "全部渠道", "所有渠道"):
        core = core.replace(scope_phrase, "")
    metrics = set(_extract_metrics(planning_text))
    knowledge_only = knowledge_needed and not any(
        term in normalized
        for term in ("gmv", "销售额", "销量", "订单", "ctr", "cvr", "aov", "roas", "表现", "趋势", "渠道", "周期", "异常")
    )
    if simple:
        if knowledge_only:
            return [_planning_step("answer_knowledge", "检索并回答商品背景知识", ["search_product_knowledge"])]
        if "渠道" in core or "平台" in core:
            return [_planning_step("channel_snapshot", "汇总渠道经营差异", ["compare_sales_periods"], dimension="channel", metric="gmv")]
        if "销量" in core:
            return [_planning_step("product_units_rank", "计算商品销量排名", ["get_product_ranking"], metric="units_sold")]
        if "gmv" in core or "销售额" in core:
            return [_planning_step("product_gmv_rank", "计算商品 GMV 排名", ["get_product_ranking"], metric="gmv")]
        return [_planning_step("overview", "查询当前范围经营总览", ["get_sales_overview"])]

    if knowledge_only:
        return [_planning_step("knowledge", "检索与问题相关的商品背景知识", ["search_product_knowledge"])]

    steps: list[dict[str, Any]] = []
    asks_overview = any(
        term in normalized
        for term in ("经营情况", "经营表现", "整体", "总体", "概况", "综合经营", "表现如何", "销售表现")
    )
    if asks_overview or (
        knowledge_needed and scope.get("product_filter_explicit") and scope.get("products")
    ):
        steps.append(_planning_step("overview", "取得当前范围内核心经营指标", ["get_sales_overview"]))

    wants_gmv_rank = bool(
        re.search(
            r"(?:商品.{0,10}(?:gmv|销售额).{0,8}(?:最高|前三|排名|排行)|"
            r"(?:gmv|销售额).{0,10}(?:最高|前三|排名|排行).{0,10}商品|"
            r"(?:哪款|哪个|哪件)商品.{0,8}(?:gmv|销售额).{0,5}最高)",
            core,
        )
    )
    wants_units_rank = bool(
        re.search(
            r"(?:商品.{0,10}销量.{0,8}(?:最高|前三|排名|排行)|"
            r"销量.{0,10}(?:最高|前三|排名|排行).{0,10}商品|"
            r"(?:哪款|哪个|哪件)商品.{0,5}销量最高)",
            core,
        )
    )
    if wants_gmv_rank and wants_units_rank:
        steps.append(_planning_step("product_gmv_rank", "计算商品 GMV 排名", ["get_product_ranking"], metric="gmv"))
        steps.append(_planning_step("product_units_rank", "计算商品销量排名", ["get_product_ranking"], metric="units_sold"))
    elif wants_gmv_rank:
        steps.append(_planning_step("product_gmv_rank", "计算商品 GMV 排名", ["get_product_ranking"], metric="gmv"))
    elif wants_units_rank:
        steps.append(_planning_step("product_units_rank", "计算商品销量排名", ["get_product_ranking"], metric="units_sold"))
    elif any(term in core for term in ("ctr", "cvr", "roas", "转化", "流量")) and any(
        term in core for term in ("各商品", "不同商品", "商品对比", "各款商品")
    ):
        metric = "ctr" if "ctr" in metrics else ("cvr" if "cvr" in metrics else ("roas" if "roas" in metrics else "units_sold"))
        steps.append(_planning_step("product_traffic", "比较商品流量与转化指标", ["get_product_ranking"], metric=metric))
    elif any(term in core for term in ("排行", "排名")) and not any(
        step["tools"] == ["get_product_ranking"] for step in steps
    ):
        steps.append(
            _planning_step(
                "product_ranking",
                "获取商品排行",
                ["get_product_ranking"],
                metric=next((item for item in metrics if item in {"gmv", "units_sold", "orders", "ctr", "cvr", "aov", "roas"}), "units_sold"),
            )
        )
    elif scope.get("product_filter_explicit") and len(scope.get("products") or []) > 1 and "比较" in core and not any(
        step["tools"] == ["get_product_ranking"] for step in steps
    ):
        steps.append(
            _planning_step(
                "product_comparison",
                "比较多个商品的经营指标",
                ["get_product_ranking"],
                metric="gmv" if "gmv" in core or "销售额" in core else "units_sold",
            )
        )

    anomaly_requested = any(term in normalized for term in ("异常", "骤降", "暴跌", "骤增", "消失"))
    comparison_requested = any(
        term in core for term in ("环比", "同比", "周期", "下降", "变化", "两期")
    ) or (
        len(_extract_date_tokens(question)) >= 4
        and any(term in core for term in ("本期", "上期"))
    )
    platform_mentions = sum(
        1 for term in ("天猫", "京东", "抖音", "小程序") if term in core
    )
    channel_requested = (
        "渠道" in core
        or "平台" in core
        or "各渠道" in core
        or platform_mentions >= 2
    )
    if anomaly_requested:
        steps.append(_planning_step("anomaly", "检测周期异常商品", ["detect_sales_anomalies"]))
    elif comparison_requested:
        metric = (
            "gmv"
            if "gmv" in core or "销售额" in core
            else (next(iter(metrics)) if metrics else "gmv")
        )
        product_period_requested = "商品" in core or "产品" in core
        if product_period_requested:
            steps.append(
                _planning_step(
                    "period_compare_product",
                    "比较商品经营周期变化",
                    ["compare_sales_periods"],
                    dimension="product",
                    metric=metric,
                )
            )
        if channel_requested:
            steps.append(
                _planning_step(
                    "period_compare_channel",
                    "比较渠道经营周期变化",
                    ["compare_sales_periods"],
                    dimension="channel",
                    metric=metric,
                )
            )
        if not product_period_requested and not channel_requested:
            steps.append(
                _planning_step(
                    "period_compare",
                    "比较指定经营周期",
                    ["compare_sales_periods"],
                    dimension="overall",
                    metric=metric,
                )
            )

    single_product_scope = bool(
        scope.get("product_filter_explicit")
        and len(scope.get("products") or []) == 1
    )
    single_product_performance_requested = single_product_scope and any(
        term in normalized
        for term in (
            "经营表现",
            "销售表现",
            "经营情况",
            "优化方向",
            "优化建议",
            "给出建议",
        )
    )
    if single_product_performance_requested and not any(
        step.get("tools") == ["compare_sales_periods"]
        and step.get("dimension") in {"product", "overall"}
        for step in steps
    ):
        metric = (
            "gmv"
            if "gmv" in core or "销售额" in core
            else (next(iter(metrics)) if metrics else "gmv")
        )
        steps.append(
            _planning_step(
                "single_product_period_compare",
                "比较单商品本期与上一等长周期表现",
                ["compare_sales_periods"],
                dimension="product",
                metric=metric,
                required=False,
            )
        )

    if channel_requested and not any(step.get("dimension") == "channel" for step in steps):
        steps.append(
            _planning_step(
                "channel_followup" if anomaly_requested else "channel_compare",
                "比较各渠道经营差异",
                ["compare_sales_periods"],
                dimension="channel",
                metric="gmv",
                depends_on_anomaly=anomaly_requested and not scope.get("product_explicit"),
            )
        )

    if any(term in normalized for term in ("趋势", "走势", "逐日", "每周", "周度", "月度")):
        steps.append(_planning_step("trend", "分析指定期间变化趋势", ["analyze_sales_trend"], metric=next(iter(metrics), "gmv")))

    if any(
        step.get("step_id") == "period_compare" and step.get("dimension") == "overall"
        for step in steps
    ):
        steps = [step for step in steps if step.get("step_id") != "overview"]

    if knowledge_needed and not any(step["tools"] == ["search_product_knowledge"] for step in steps):
        steps.append(_planning_step("knowledge", "检索与问题相关的商品背景知识", ["search_product_knowledge"]))

    if not steps:
        steps.append(_planning_step("overview", "查询当前范围经营总览", ["get_sales_overview"]))

    # Optional steps broaden the model's autonomy without blocking completion.
    if not any(step["tools"] == ["get_sales_overview"] for step in steps):
        steps.append(
            _planning_step(
                "optional_overview",
                "可选：补充经营总览",
                ["get_sales_overview"],
                required=False,
            )
        )
    if (
        not knowledge_only
        and not single_product_scope
        and any(term in normalized for term in ("商品", "产品"))
        and not any(step["tools"] == ["get_product_ranking"] for step in steps)
    ):
        steps.append(
            _planning_step(
                "optional_product_ranking",
                "可选：补充商品排名",
                ["get_product_ranking"],
                metric="units_sold",
                required=False,
            )
        )

    if any(term in normalized for term in ("优化", "建议", "方案", "策略", "怎么办", "如何提升", "如何改善")):
        steps.append(_planning_step("synthesis", "综合数据与知识形成优化建议", [], kind="synthesis", required=False))
    return steps


def build_task_plan(
    question: str,
    *,
    detected_tasks: Sequence[str],
    dataset_context: Mapping[str, Any] | None = None,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
    previous_tool_calls: Sequence[Any] | None = None,
    simple: bool,
) -> dict[str, Any]:
    current_explicit = _extract_explicit_scope(question, dataset_context)
    previous_question = _previous_user_question(conversation_history)
    follow_up = bool(previous_question) and _contains_any(
        question,
        ("上一题", "刚才", "继续", "那它", "这个商品", "上述", "改成", "改为", "换成", "只看"),
    )
    if not follow_up and previous_question and not any(
        (
            current_explicit["product_explicit"],
            current_explicit["channel_explicit"],
            current_explicit["time_explicit"],
        )
    ):
        follow_up = len(_clean_text(question)) <= 36 and _contains_any(
            question, ("它", "这个", "那个", "同样", "优先级", "先做", "为什么")
        )
    previous_scope = _scope_from_previous(
        previous_question,
        conversation_history,
        dataset_context,
        previous_tool_calls,
    )
    current_scope = _default_scope(dataset_context)
    if follow_up:
        effective = dict(previous_scope)
    else:
        effective = {**current_scope, "product_explicit": False, "channel_explicit": False, "time_explicit": False}
        if current_explicit["product_explicit"]:
            effective["products"] = current_explicit["products"]
        if current_explicit["channel_explicit"]:
            effective["channels"] = current_explicit["channels"]
        if current_explicit["time_explicit"]:
            for key in ("current_start", "current_end", "previous_start", "previous_end"):
                effective[key] = current_explicit[key]
    condition_changes: list[str] = []
    if follow_up:
        for field, flag, label in (
            ("products", "product_explicit", "商品"),
            ("channels", "channel_explicit", "渠道"),
            ("current_start", "time_explicit", "时间范围"),
        ):
            if not current_explicit[flag]:
                continue
            if field == "current_start":
                changed = any(
                    current_explicit.get(key) != previous_scope.get(key)
                    for key in ("current_start", "current_end", "previous_start", "previous_end")
                )
            else:
                changed = set(current_explicit[field]) != set(previous_scope.get(field) or [])
            if changed:
                condition_changes.append(label)
                if field == "products":
                    effective["products"] = current_explicit["products"]
                elif field == "channels":
                    effective["channels"] = current_explicit["channels"]
                else:
                    for key in ("current_start", "current_end", "previous_start", "previous_end"):
                        effective[key] = current_explicit[key]
    previous_period_explicit = bool(
        (current_explicit["time_explicit"] and current_explicit.get("previous_start"))
        or (
            follow_up
            and previous_scope.get("time_explicit")
            and previous_scope.get("previous_start")
            and previous_scope.get("previous_end")
        )
    )
    product_filter_explicit = bool(
        current_explicit["product_explicit"]
        or (follow_up and previous_scope.get("product_explicit"))
    )
    channel_filter_explicit = bool(
        current_explicit["channel_explicit"]
        or (follow_up and previous_scope.get("channel_explicit"))
    )
    effective["product_explicit"] = bool(current_explicit["product_explicit"])
    effective["channel_explicit"] = bool(current_explicit["channel_explicit"])
    effective["time_explicit"] = bool(current_explicit["time_explicit"])
    effective["product_filter_explicit"] = product_filter_explicit
    effective["channel_filter_explicit"] = channel_filter_explicit
    effective["product_filter_inherited"] = bool(
        follow_up and previous_scope.get("product_filter_explicit")
    )
    effective["channel_filter_inherited"] = bool(
        follow_up and previous_scope.get("channel_filter_explicit")
    )

    metrics = _extract_metrics(question)
    constraints: list[str] = []
    for label, terms in (
        ("成本", ("成本", "采购成本")),
        ("库存", ("库存",)),
        ("利润", ("利润", "毛利", "净收益")),
        ("币种", ("币种", "人民币")),
    ):
        if any(term in question for term in terms):
            constraints.append(f"当前可用销售字段缺少{label}，只能说明分析边界，不得推断")
    available = dict((dataset_context or {}).get("available_date_range") or {})
    available_start = available.get("start_date")
    available_end = available.get("end_date")
    contradiction_reasons: list[str] = []
    if (
        effective.get("current_start")
        and effective.get("current_end")
        and available_start
        and available_end
        and (effective["current_start"] > available_end or effective["current_end"] < available_start)
    ):
        contradiction_reasons.append(
            f"请求期间 {effective['current_start']} 至 {effective['current_end']} 超出数据可用范围 {available_start} 至 {available_end}"
        )
    if effective.get("current_start") and effective.get("current_end") and effective["current_start"] > effective["current_end"]:
        contradiction_reasons.append("请求开始日期晚于结束日期")
    if "排除" in question:
        for channel in current_explicit.get("channels") or []:
            if f"排除{channel}" in question and any(
                phrase in question for phrase in (f"只看{channel}", f"仅看{channel}", f"只分析{channel}")
            ):
                contradiction_reasons.append(f"条件冲突：同时要求只看并排除{channel}")

    previous_text = previous_question if follow_up and previous_question and not condition_changes else ""
    planning_text = f"{previous_text}\n{question}".strip()
    knowledge_needed = _contains_any(
        planning_text,
        ("商品知识", "背景知识", "卖点", "消费场景", "适用人群", "成分", "配方", "规格", "市场趋势", "行业趋势", "faq", "商品定位"),
    )
    if not knowledge_needed:
        scope_has_products = bool(effective.get("products"))
        if scope_has_products:
            knowledge_needed = _contains_any(
                question, ("推广", "运营优化", "详情页", "投放", "内容", "卖点")
            )
    steps = _build_task_steps(
        question,
        planning_text,
        simple=simple,
        knowledge_needed=knowledge_needed,
        scope=effective,
        contradiction_reasons=contradiction_reasons,
    )
    if contradiction_reasons:
        steps = [
            _planning_step(
                "clarify_contradiction",
                "说明无法执行的条件冲突或缺失信息",
                [],
                kind="clarification",
                required=False,
            )
        ]
    allowed_tools = [tool for tool in _TOOL_PRIORITY if any(tool in step["tools"] for step in steps)]
    reusable = bool(follow_up and previous_tool_calls and not condition_changes)
    required_report_elements = []
    if not simple:
        required_report_elements = [
            "核心经营指标",
            "经营表现分析",
            "主要问题",
            "问题原因及证据",
            "优化建议",
            "待验证事项",
        ]
    task_context = {
        "products": list(effective.get("products") or []),
        "channels": list(effective.get("channels") or []),
        "product_filter_explicit": product_filter_explicit,
        "channel_filter_explicit": channel_filter_explicit,
        "current_start": effective.get("current_start"),
        "current_end": effective.get("current_end"),
        "previous_start": effective.get("previous_start"),
        "previous_end": effective.get("previous_end"),
        "previous_period_explicit": previous_period_explicit,
        "metrics": metrics if metrics else list(_extract_metrics(previous_text)) if follow_up else [],
        "constraints": constraints,
        "contradiction_reasons": contradiction_reasons,
        "follow_up": follow_up,
        "inherited_from_previous": bool(follow_up),
        "condition_changes": condition_changes,
        "reuse_previous_results": reusable,
        "knowledge_needed": knowledge_needed,
    }
    return {
        "mode": "clarification" if contradiction_reasons else ("lightweight" if simple and len(steps) <= 1 else "planned"),
        "objective": str(detected_tasks[0] if detected_tasks else "综合分析"),
        "detected_tasks": list(detected_tasks),
        "task_context": task_context,
        "steps": steps,
        "allowed_tools": allowed_tools,
        "max_knowledge_calls": 1 if knowledge_needed else 0,
        "max_tool_calls": 3 if simple else (6 if knowledge_needed else None),
        "required_report_elements": required_report_elements,
        "completion_rule": "所有 required 分析步骤成功或复用后即可生成最终回答；synthesis/clarification 步骤不要求额外工具。",
    }


def _call_name(call: Any) -> str:
    if isinstance(call, Mapping):
        return str(call.get("name") or call.get("tool_name") or "")
    return str(getattr(call, "name", "") or "")


def _call_result(call: Any) -> Mapping[str, Any]:
    if isinstance(call, Mapping):
        result = call.get("result")
        if isinstance(result, Mapping):
            return result
        result_json = call.get("result_json")
        if isinstance(result_json, str):
            try:
                parsed = json.loads(result_json)
                if isinstance(parsed, Mapping):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {}
    result = getattr(call, "result", None)
    return result if isinstance(result, Mapping) else {}


def _call_execution_status(call: Any) -> str:
    if isinstance(call, Mapping):
        explicit = call.get("execution_status")
        if explicit:
            return str(explicit)
        meta = _call_result(call).get("_agent_orchestration")
        if isinstance(meta, Mapping) and meta.get("execution_status"):
            return str(meta["execution_status"])
        return "executed"
    return str(getattr(call, "execution_status", "executed") or "executed")


def _step_matches_call(step: Mapping[str, Any], call: Any) -> bool:
    name = _call_name(call)
    if name not in set(step.get("tools") or []):
        return False
    if _call_execution_status(call) in {"skipped", "denied"}:
        return False
    result = _call_result(call)
    if str(result.get("status") or "") in {"error", "skipped", "denied"}:
        return False
    arguments = _call_arguments(call)
    required_metric = step.get("metric")
    if required_metric:
        actual_metric = str(result.get("metric") or arguments.get("metric") or "")
        if actual_metric != str(required_metric):
            return False
    required_dimension = step.get("dimension")
    if required_dimension:
        actual_dimension = str(result.get("dimension") or arguments.get("dimension") or "")
        if actual_dimension != str(required_dimension):
            return False
    return True


def update_task_plan(
    task_plan: Mapping[str, Any],
    tool_calls: Sequence[Any] | None,
) -> dict[str, Any]:
    updated = copy.deepcopy(dict(task_plan))
    calls = list(tool_calls or [])
    resolved_product: str | None = None
    anomaly_index = -1
    for index in range(len(calls) - 1, -1, -1):
        call = calls[index]
        if _call_name(call) != "detect_sales_anomalies":
            continue
        if _call_execution_status(call) in {"skipped", "denied"}:
            continue
        result = _call_result(call)
        rows = result.get("rows")
        if isinstance(rows, list) and rows:
            product_name = str(rows[0].get("product_name") or "").strip()
            if product_name:
                resolved_product = product_name
                anomaly_index = index
                context = updated.setdefault("task_context", {})
                context["products"] = [product_name]
                context["product_filter_explicit"] = True
                context["resolved_from_anomaly"] = product_name
                break

    def call_uses_resolved_product(call: Any, product_name: str) -> bool:
        arguments = _call_arguments(call)
        names = arguments.get("product_names")
        if isinstance(names, list) and product_name in [str(item) for item in names]:
            return True
        if str(arguments.get("product_name") or "") == product_name:
            return True
        filters = _call_result(call).get("filters")
        if isinstance(filters, Mapping):
            names = filters.get("product_names")
            if isinstance(names, list) and product_name in [str(item) for item in names]:
                return True
        return False

    for step in updated.get("steps") or []:
        if step.get("kind") in {"synthesis", "clarification"}:
            step["status"] = "ready"
            continue
        matched_index = -1
        matched = None
        for index in range(len(calls) - 1, -1, -1):
            call = calls[index]
            if not _step_matches_call(step, call):
                continue
            if step.get("depends_on_anomaly"):
                if (
                    not resolved_product
                    or index <= anomaly_index
                    or not call_uses_resolved_product(call, resolved_product)
                ):
                    continue
            matched_index = index
            matched = call
            break
        step["status"] = "completed" if matched is not None else "pending"
        if matched is not None:
            step["completed_by"] = _call_name(matched)
            step["reuse_status"] = _call_execution_status(matched)
            step["matched_call_index"] = matched_index

    required_steps = [step for step in updated.get("steps") or [] if step.get("required", True)]
    pending_steps = [step["step_id"] for step in required_steps if step.get("status") != "completed"]
    return {
        "task_plan": updated,
        "state": {
            "completed": not pending_steps,
            "pending_steps": pending_steps,
            "completed_steps": [
                step["step_id"] for step in required_steps if step.get("status") == "completed"
            ],
            "task_context": updated.get("task_context") or {},
            "allowed_tools": updated.get("allowed_tools") or [],
        },
    }


def _ranking_tie_check(answer: str, tool_calls: Sequence[Any] | None) -> dict[str, Any]:
    tie_required = False
    details: list[str] = []
    for call in tool_calls or ():
        if _call_name(call) != "get_product_ranking" or _call_execution_status(call) in {"skipped", "denied"}:
            continue
        result = _call_result(call)
        rows = result.get("rows")
        metric = str(result.get("metric") or _call_arguments(call).get("metric") or "")
        if not isinstance(rows, list) or not metric:
            continue
        buckets: dict[float, list[str]] = {}
        for row in rows:
            value = row.get(metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            buckets.setdefault(round(float(value), 8), []).append(str(row.get("product_name") or ""))
        for value, products in buckets.items():
            if len(products) > 1:
                tie_required = True
                details.append(f"{metric}={value}: {', '.join(products)}")
    passed = not tie_required or any(term in answer for term in ("并列", "持平", "相同", "同为"))
    return {
        "passed": passed,
        "tie_required": tie_required,
        "details": details,
    }


def _internal_pattern_hits(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?<![a-z0-9_])(?:get_sales_overview|get_product_ranking|compare_sales_periods|"
            r"analyze_sales_trend|detect_sales_anomalies|search_product_knowledge)(?![a-z0-9_])|"
            r"\bdataset[_-](?:id|[0-9a-f]{6,})\b|\b(?:chroma|embedding|document_id|source_name|"
            r"verification_status|run_id|knowledge_document_id|similarity|query_guard)\b|"
            r"向量检索|嵌入模型|内部知识库|商品知识库|验证状态|检索状态|工具调用|模型调用|运行ID|输入Token|输出Token|耗时统计",
            text,
        )
    )


def _renumber_ordered_lists(text: str) -> str:
    """Keep remaining Markdown ordered-list items contiguous after filtered lines."""
    lines = str(text or "").splitlines()
    counters: dict[int, int] = {}
    output: list[str] = []
    for line in lines:
        match = _ORDERED_LIST_LINE_RE.match(line)
        if match is None:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" ")) if stripped else 0
            if not stripped:
                counters.clear()
            elif indent == 0 and not line.lstrip().startswith(("-", "*", "+")):
                counters.clear()
            output.append(line)
            continue
        indent = len(match.group("indent").expandtabs(4))
        for level in list(counters):
            if level > indent:
                del counters[level]
        next_number = counters.get(indent, 0) + 1
        counters[indent] = next_number
        output.append(
            f"{match.group('indent')}{next_number}{match.group('separator')}"
            f"{match.group('spacing')}{match.group('body')}"
        )
    return "\n".join(output)


def sanitize_report_answer(answer: str) -> str:
    """Remove internal markers and soften obvious unsupported causal phrases."""
    text = str(answer or "")
    tool_names = "|".join(_TOOL_NAMES)
    text = re.sub(
        rf"(?i)(?:根据|通过|使用|调用)?\s*(?:{tool_names})\s*[，,:：]?",
        "",
        text,
    )
    text = re.sub(r"(?i)\bdataset[_-](?:id|[0-9a-f]{6,})\b", "", text)
    text = re.sub(r"商品知识库(?:显示|表明|指出)[^。；\n]*[。；;]?", "", text)
    text = re.sub(
        r"(?:(?:完全|主要|基本)由[^，。；\n]{1,28}?(?:驱动|导致|带动|造成))",
        "相关因素与结果同时出现，具体因果关系仍需验证",
        text,
    )
    text = re.sub(
        r"增长(?:基本|主要)来自[^，。；\n]{1,28}?(?:驱动|带动)",
        "相关指标同期变化，是否构成因果仍需验证",
        text,
    )
    lines: list[str] = []
    for raw_line in text.splitlines():
        if _internal_pattern_hits(raw_line) or _PROHIBITED_HEADING_RE.search(raw_line):
            if raw_line.lstrip().startswith("#"):
                continue
            sentences = re.split(r"(?<=[。；;])", raw_line)
            kept = [sentence for sentence in sentences if sentence and not _internal_pattern_hits(sentence)]
            cleaned = "".join(kept).strip()
            if cleaned:
                lines.append(cleaned)
            continue
        lines.append(raw_line)
    sanitized = "\n".join(lines)
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized).strip()
    return _renumber_ordered_lists(sanitized)


def remove_untraceable_numeric_claims(
    answer: str,
    *,
    tool_calls: Sequence[Any] | None,
    question: str = "",
) -> str:
    numeric = _numeric_traceability(answer, tool_calls, question)
    unmatched = {str(token) for token in numeric.get("unmatched_tokens") or []}
    if not unmatched:
        return answer
    kept_lines: list[str] = []
    for raw_line in str(answer or "").splitlines():
        line_tokens = set(_metric_number_tokens(raw_line))
        if line_tokens.intersection(unmatched):
            if raw_line.strip().startswith(("|", "#")):
                continue
            sentences = re.split(r"(?<=[。；;])", raw_line)
            kept_sentences = [
                sentence
                for sentence in sentences
                if sentence and not set(_metric_number_tokens(sentence)).intersection(unmatched)
            ]
            cleaned = "".join(kept_sentences).strip()
            if cleaned:
                kept_lines.append(cleaned)
            continue
        kept_lines.append(raw_line)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return _renumber_ordered_lists(cleaned)


def _is_simple_question(detected: list[str], normalized: str) -> bool:
    if not detected or len(normalized) > 90:
        return False
    if any(term in normalized for term in ("分析", "原因", "优化", "建议", "策略", "方案", "异常", "趋势", "对比", "比较", "结合", "判断", "成本", "库存", "利润", "边界", "补充", "不能证明")):
        return False
    return any(term in normalized for term in ("排名", "最高", "最低", "多少", "是什么", "有没有", "哪个", "哪款"))


def build_analysis_plan(
    question: str,
    *,
    dataset_context: Mapping[str, Any] | None = None,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
    previous_tool_calls: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Return deterministic, non-factual planning and orchestration hints."""
    normalized = _normalized(question)
    analysis_normalized = normalized
    for scope_phrase in ("全部商品", "所有商品", "全部渠道", "所有渠道"):
        analysis_normalized = analysis_normalized.replace(scope_phrase, "")
    detected: list[str] = []
    recommended: set[str] = set()
    for task, keywords, tools in _ANALYSIS_TASK_RULES:
        if _matches_task(analysis_normalized, task, keywords):
            detected.append(task)
            recommended.update(tools)

    if not detected:
        detected = ["综合分析"]
        recommended.update(("get_sales_overview", "get_product_ranking", "search_product_knowledge"))

    ordered_tools = [tool for tool in _TOOL_PRIORITY if tool in recommended]
    task_plan = build_task_plan(
        question,
        detected_tasks=detected,
        dataset_context=dataset_context,
        conversation_history=conversation_history,
        previous_tool_calls=previous_tool_calls,
        simple=_is_simple_question(detected, analysis_normalized),
    )
    simple = task_plan.get("mode") == "lightweight"
    style_hints = list(dict.fromkeys(_REPORT_STYLE_BY_TASK[task] for task in detected))
    report_guidance = {
        "mode": "concise" if simple else "adaptive",
        "principle": (
            "报告结构和篇幅由模型根据原问题、工具结果和分析目标决定，不强制固定章节。"
        ),
        "complexity_hint": (
            "该问题可由规则识别为侧重直接回答的简洁问题；优先直接给出答案，不添加无关章节。"
            if simple
            else "根据实际分析结果决定是否需要标题、分节、原因分析、建议或风险边界；复杂分析应覆盖任务书要求的核心指标、表现、问题、证据、建议和待验证事项。"
        ),
        "task_hints": style_hints,
        "required_elements": list(task_plan.get("required_report_elements") or []),
    }
    return {
        "detected_tasks": detected,
        "primary_task": detected[0],
        "recommended_tools": ordered_tools,
        "recommended_tool_note": "仅作为工具编排提示，不是经营事实；是否调用及参数由模型结合问题决定。",
        "report_structure_mode": REPORT_STRUCTURE_MODE,
        "report_guidance": report_guidance,
        "task_plan": task_plan,
        "planning_note": "task_plan 是单 Agent 的非事实执行计划；模型按实际结果选择步骤，编排器负责去重、复用、预算与完成判断。",
        "report_quality_rules": dict(REPORT_QUALITY_RULES),
        "prohibited_user_report_content": list(_PROHIBITED_USER_REPORT_CONTENT),
        "fact_source_rule": "经营数值只来自当前绑定销售数据的工具结果，商品知识只来自知识检索结果。",
    }


def _markdown_headings(answer: str) -> list[dict[str, Any]]:
    headings: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(answer.splitlines(), start=1):
        match = _HEADING_RE.match(raw_line)
        if not match:
            continue
        headings.append(
            {
                "line": line_no,
                "level": len(match.group(1)),
                "text": match.group(2).strip(),
            }
        )
    return headings


def _internal_information_findings(answer: str, headings: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    tool_pattern = re.compile(r"(?i)(?<![a-z0-9_])(?:" + "|".join(_TOOL_NAMES) + r")(?![a-z0-9_])")
    tool_match = tool_pattern.search(answer)
    if tool_match:
        findings.append({"category": "tool_information", "detail": f"出现内部工具名称：{tool_match.group(0)}"})

    dataset_match = re.search(r"(?i)\bdataset[_-](?:id|[0-9a-f]{6,})\b", answer)
    if dataset_match:
        findings.append({"category": "internal_id", "detail": f"出现内部数据集标识：{dataset_match.group(0)}"})

    technical_match = re.search(
        r"(?i)\b(?:chroma|embedding|document_id|chunk_id|source_name|verification_status|run_id|knowledge_document_id|similarity(?:_score)?|n_results|min_similarity|query_guard|row_count|current_value|previous_value|change_rate|comparison_status|current_metrics|previous_metrics|ad_spend|units_sold|product_names?|start_date|end_date|current_start|previous_end|top_n|metric|dimension|metadata)\b|status\s*[=:]\s*(?:ok|no_data|no_results|error)|out_of_domain|unavailable_business_fact|向量检索|嵌入模型|内部知识库检索|商品知识库|验证状态|检索状态",
        answer,
    )
    if technical_match:
        findings.append({"category": "implementation_detail", "detail": f"出现内部实现或检索元数据：{technical_match.group(0)}"})

    debug_match = re.search(
        r"工具调用(?:参数|过程|记录|轨迹)|工具名称|工具参数|工具结果|原始工具(?:返回)?\s*JSON|tool_use|tool_result|模型调用(?:信息|记录|过程)|模型名称|模型\s*[:：]|运行\s*ID\s*[:：]|内部运行\s*ID|(?:输入|输出|总)?\s*Token\s*(?:\d|[:：=]|统计|消耗)|(?:总|API|调用)?耗时\s*(?:\d|[:：=]|统计)|调用耗时|调试说明|(?:我|先|通过|使用)[^。；\n]{0,12}工具|调用[^。；\n]{0,8}工具|检索(?:返回|结果|参数|过程|记录)|返回\s*\d+\s*条",
        answer,
        flags=re.IGNORECASE,
    )
    if debug_match:
        findings.append({"category": "debug_information", "detail": f"出现调用或调试信息：{debug_match.group(0)}"})

    path_match = _INTERNAL_PATH_RE.search(answer)
    if path_match:
        findings.append({"category": "internal_path", "detail": f"出现内部文件路径：{path_match.group(0).strip()}"})

    raw_json_match = re.search(
        r'"(?:tool_name|dataset_id|result_json|input_tokens|output_tokens|run_id)"\s*:',
        answer,
        flags=re.IGNORECASE,
    )
    if raw_json_match:
        findings.append({"category": "raw_json", "detail": "出现原始工具或运行 JSON 字段"})

    for heading in headings:
        cleaned = re.sub(r"^(?:第?[0-9一二三四五六七八九十]+[章节.、:：)）]\s*)", "", str(heading["text"]))
        cleaned = cleaned.strip("* ：:")
        if _PROHIBITED_HEADING_RE.search(cleaned):
            findings.append(
                {
                    "category": "prohibited_heading",
                    "detail": f"出现不应面向用户的内部信息标题：{cleaned}",
                }
            )
    return findings


def _tool_result_payloads(tool_calls: Sequence[Any] | None) -> list[Any]:
    payloads: list[Any] = []
    for call in tool_calls or ():
        if isinstance(call, Mapping):
            name = str(call.get("name") or call.get("tool_name") or "")
            payload = call.get("result")
            if payload is None and "result_json" in call:
                payload = call.get("result_json")
            if payload is None and name != "search_product_knowledge":
                payload = call
        else:
            name = str(getattr(call, "name", "") or "")
            payload = getattr(call, "result", None)
            if payload is None:
                payload = call
        if name == "search_product_knowledge":
            continue
        payloads.append(payload)
    return payloads


def _collect_numbers(value: Any, output: list[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, Real):
        number = float(value)
        if math.isfinite(number):
            output.append(number)
        return
    if isinstance(value, str):
        return
    if isinstance(value, Mapping):
        for item in value.values():
            _collect_numbers(item, output)
        return
    if isinstance(value, Sequence):
        for item in value:
            _collect_numbers(item, output)


def _metric_number_tokens(answer: str) -> list[str]:
    tokens: list[str] = []
    lines = answer.splitlines()
    in_metric_table = False
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        is_table_line = "|" in stripped
        if is_table_line:
            next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
            is_separator_next = bool(
                re.fullmatch(r"\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?", next_line)
            )
            if is_separator_next or in_metric_table:
                if is_separator_next:
                    in_metric_table = bool(_METRIC_CONTEXT_RE.search(stripped))
                selected_line = in_metric_table
            else:
                selected_line = bool(_METRIC_CONTEXT_RE.search(stripped))
        else:
            in_metric_table = False
            selected_line = bool(_METRIC_CONTEXT_RE.search(stripped))
        if not selected_line:
            continue
        sanitized = _DATE_RE.sub(" ", stripped)
        sanitized = _DURATION_RE.sub(" ", sanitized)
        sanitized = _LIST_PREFIX_RE.sub(" ", sanitized)
        sanitized = re.sub(
            r"\d+(?:\.\d+)?\s*(?:ml|mL|ML|L|l|kg|KG|g|G)(?![A-Za-z])",
            " ",
            sanitized,
        )
        tokens.extend(match.group(0).strip() for match in _NUMBER_TOKEN_RE.finditer(sanitized))
    return list(dict.fromkeys(tokens))


def _answer_number_candidates(token: str) -> list[float]:
    compact = re.sub(r"\s+", "", token).replace(",", "")
    multiplier = 1.0
    if compact.endswith("亿"):
        multiplier = 100_000_000.0
        compact = compact[:-1]
    elif compact.endswith("万"):
        multiplier = 10_000.0
        compact = compact[:-1]
    elif compact.endswith("千"):
        multiplier = 1_000.0
        compact = compact[:-1]
    is_percent = compact.endswith(("%", "％"))
    if is_percent:
        compact = compact[:-1]
    for unit in ("元", "件", "单", "次"):
        if compact.endswith(unit):
            compact = compact[:-1]
    try:
        value = float(compact) * multiplier
    except ValueError:
        return []
    if is_percent:
        return [value, value / 100.0]
    return [value]


def _number_exists(candidate: float, tool_values: Sequence[float]) -> bool:
    for value in tool_values:
        tolerance = max(1e-4, abs(value) * 5e-4)
        if abs(candidate - value) <= tolerance:
            return True
        # “下降 50%”常以正数加方向词表达工具中的 -0.5；这里只核对
        # 数值是否能回溯，方向与语义仍保留给人工复核。
        if candidate >= 0 and abs(candidate - abs(value)) <= tolerance:
            return True
    return False


def _question_context_numbers(question: str) -> list[float]:
    text = _DATE_RE.sub(" ", str(question or ""))
    text = _DURATION_RE.sub(" ", text)
    text = re.sub(
        r"\d+(?:\.\d+)?\s*(?:ml|mL|ML|L|l|kg|KG|g|G)(?![A-Za-z])",
        " ",
        text,
    )
    values: list[float] = []
    for match in _NUMBER_TOKEN_RE.finditer(text):
        for candidate in _answer_number_candidates(match.group(0).strip()):
            values.append(candidate)
    return values


def _numeric_traceability(
    answer: str,
    tool_calls: Sequence[Any] | None,
    question: str = "",
) -> dict[str, Any]:
    tokens = _metric_number_tokens(answer)
    if not tokens:
        return {
            "status": "not_applicable",
            "token_count": 0,
            "matched_count": 0,
            "unmatched_tokens": [],
            "detail": "回答中未识别到需要核对的经营数字。",
        }

    tool_values: list[float] = []
    for payload in _tool_result_payloads(tool_calls):
        _collect_numbers(payload, tool_values)
    if not tool_values:
        return {
            "status": "manual_review",
            "token_count": len(tokens),
            "matched_count": 0,
            "unmatched_tokens": tokens,
            "detail": "回答含经营数字，但未收到可用于核对的销售工具数值，需要人工复核。",
        }

    allowed_values = [*tool_values, *_question_context_numbers(question)]
    unmatched: list[str] = []
    matched_count = 0
    for token in tokens:
        candidates = _answer_number_candidates(token)
        if any(_number_exists(candidate, allowed_values) for candidate in candidates):
            matched_count += 1
        else:
            unmatched.append(token)
    return {
        "status": "passed" if not unmatched else "manual_review",
        "token_count": len(tokens),
        "matched_count": matched_count,
        "unmatched_tokens": unmatched,
        "detail": (
            "识别到的经营数字均可在销售工具结果中找到对应值。"
            if not unmatched
            else "部分经营数字未能直接匹配销售工具结果，需人工确认是否为工具未直接给出的派生值或格式差异。"
        ),
    }


def _sentence_contains_domain_limit(answer: str, domain_terms: tuple[str, ...]) -> bool:
    segments = [part.strip() for part in re.split(r"[\n。；;]+", answer) if part.strip()]
    for segment in segments:
        if any(term in segment for term in domain_terms) and _LIMITATION_RE.search(segment):
            return True
    return False


def _boundary_and_causality(answer: str, question: str) -> dict[str, Any]:
    combined_question = str(question or "")
    issues: list[str] = []
    checks: list[str] = []

    required_domains = (
        ("成本", ("采购成本", "成本")),
        ("库存", ("库存",)),
        ("利润", ("利润", "毛利", "净收益")),
        ("币种", ("币种", "人民币")),
    )
    for label, terms in required_domains:
        if not any(term in combined_question for term in terms):
            continue
        if _sentence_contains_domain_limit(answer, terms):
            checks.append(f"已说明{label}数据或判断边界")
        else:
            issues.append(f"问题涉及{label}，但回答未在同一句中明确说明数据缺失或无法证明")

    absolute_match = _ABSOLUTE_CAUSE_RE.search(answer)
    if absolute_match:
        issues.append(f"出现缺乏证据的绝对化因果表述：{absolute_match.group(0)}")

    roas_profit_match = _ROAS_AS_PROFIT_RE.search(answer)
    if roas_profit_match:
        issues.append("出现把 ROAS 直接等同于利润或净收益的表述")

    return {
        "status": "failed" if issues else "passed",
        "issues": issues,
        "checks": checks,
    }


def validate_report_structure(
    answer: str,
    *,
    tool_calls: Sequence[Any] | None = None,
    question: str = "",
) -> dict[str, Any]:
    """Check report quality without enforcing a fixed section template.

    Deterministic checks cover non-empty output, Markdown hierarchy, internal
    information leakage, numeric traceability assistance, and explicit missing
    data/causality constraints. Relevance, template fit, and nuanced semantics
    are marked for human review rather than decided by fragile string rules.
    """
    text = str(answer or "").strip()
    headings = _markdown_headings(text)
    skipped_level = any(
        previous["level"] + 1 < current["level"]
        for previous, current in zip(headings, headings[1:])
    )
    nonempty = bool(text)
    markdown_structure_passed = nonempty and not skipped_level
    internal_findings = _internal_information_findings(text, headings)
    numeric = _numeric_traceability(text, tool_calls, question)
    tie_check = _ranking_tie_check(text, tool_calls)
    boundary = _boundary_and_causality(text, question)

    issues: list[str] = []
    if not nonempty:
        issues.append("最终回答为空")
    if skipped_level:
        issues.append("Markdown 标题层级存在跳级")
    issues.extend(item["detail"] for item in internal_findings)
    if not tie_check["passed"]:
        issues.append("排名结果存在并列，但回答未明确标注并列")
    issues.extend(boundary["issues"])

    manual_review_items = ["回答内容与用户问题的相关性及章节必要性"]
    if any(term in f"{question}\n{text}" for term in ("原因", "下降", "上升", "异常", "导致", "驱动")):
        manual_review_items.append("原因假设、相关性与因果措辞")
    if "roas" in text.lower() and "利润" in text:
        manual_review_items.append("ROAS 与利润语义边界")
    if numeric["status"] == "manual_review":
        manual_review_items.append("未能自动匹配的经营数字")
    if numeric["status"] == "passed":
        manual_review_items.append("数字与具体指标语境的语义对应")

    deterministic_passed = (
        nonempty
        and markdown_structure_passed
        and not internal_findings
        and tie_check["passed"]
        and boundary["status"] != "failed"
    )
    return {
        "mode": REPORT_STRUCTURE_MODE,
        "deterministic_checks_passed": deterministic_passed,
        # Compatibility alias used by existing internal callers; it now means
        # deterministic quality checks passed, not six-section completeness.
        "complete": deterministic_passed,
        "requires_human_review": True,
        "manual_review_items": list(dict.fromkeys(manual_review_items)),
        "issues": issues,
        "headings": {
            "count": len(headings),
            "max_level": max((item["level"] for item in headings), default=0),
            "hierarchy_valid": not skipped_level,
        },
        "checks": {
            "nonempty": {"passed": nonempty},
            "markdown_structure": {
                "passed": markdown_structure_passed,
                "heading_count": len(headings),
                "hierarchy_valid": not skipped_level,
            },
            "internal_information": {
                "passed": not internal_findings,
                "findings": internal_findings,
            },
            "numeric_traceability": numeric,
            "ranking_tie_annotation": tie_check,
            "missing_data_and_causality": boundary,
            "relevance_and_template_fit": {
                "status": "manual_review",
                "detail": "问题相关性和是否存在模板化凑章节无法由字符串规则可靠判断。",
            },
        },
    }
