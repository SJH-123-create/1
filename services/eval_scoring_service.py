from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import re
from statistics import mean
from typing import Any

from services.analysis_plan_service import validate_report_structure


METRIC_KEYS = {
    "gmv",
    "units_sold",
    "orders",
    "ctr",
    "cvr",
    "aov",
    "roas",
    "current_value",
    "previous_value",
    "delta",
    "change_rate",
    "current_gmv",
    "previous_gmv",
    "gmv_change_rate",
    "aov_change_rate",
    "roas_change_rate",
}
ENTITY_KEYS = {
    "product_name",
    "product",
    "channel",
    "knowledge_product_names",
}
NUMBER_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*(?:%|％|万|亿|千))?"
)
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")


@dataclass(frozen=True)
class NumericFact:
    key: str
    value: float


def _compact(text: Any) -> str:
    return re.sub(r"[\s_\-./:：（）()，,。；;]+", "", str(text or "")).casefold()


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def extract_answer_numbers(answer: str) -> set[float]:
    """Extract raw and unit-normalized numeric candidates from an answer."""
    values: set[float] = set()
    for match in NUMBER_RE.finditer(str(answer or "")):
        token = match.group(0).strip()
        unit = ""
        for candidate_unit in ("%", "％", "万", "亿", "千"):
            if token.endswith(candidate_unit):
                unit = candidate_unit
                token = token[: -len(candidate_unit)].strip()
                break
        try:
            number = float(token.replace(",", ""))
        except ValueError:
            continue
        values.add(number)
        if unit in {"%", "％"}:
            values.add(number / 100.0)
        elif unit == "万":
            values.add(number * 10_000.0)
        elif unit == "亿":
            values.add(number * 100_000_000.0)
        elif unit == "千":
            values.add(number * 1_000.0)
    return values


def _numeric_matches(expected: float, candidates: Iterable[float]) -> bool:
    expected_abs = abs(expected)
    tolerance = 0.0002 if expected_abs < 1 else max(0.02, min(10.0, expected_abs * 0.0002))
    return any(abs(candidate - expected) <= tolerance for candidate in candidates)


def _fact_number_matches(expected: float, answer_numbers: set[float]) -> bool:
    return _numeric_matches(expected, answer_numbers)


def collect_numeric_facts(ground_truth: Mapping[str, Any]) -> list[NumericFact]:
    facts: list[NumericFact] = []

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for child_key, child_value in value.items():
                walk(child_value, str(child_key))
            return
        if isinstance(value, list):
            for item in value:
                walk(item, key)
            return
        number = _as_number(value)
        if number is not None and key in METRIC_KEYS:
            facts.append(NumericFact(key=key, value=number))

    walk(ground_truth)
    deduped: list[NumericFact] = []
    seen: set[tuple[str, float]] = set()
    for fact in facts:
        marker = (fact.key, round(fact.value, 6))
        if marker not in seen:
            seen.add(marker)
            deduped.append(fact)
    return deduped


def collect_expected_entities(ground_truth: Mapping[str, Any]) -> list[str]:
    entities: list[str] = []

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for child_key, child_value in value.items():
                walk(child_value, str(child_key))
            return
        if isinstance(value, list):
            for item in value:
                walk(item, key)
            return
        if key in ENTITY_KEYS and isinstance(value, str) and value.strip():
            text = value.strip()
            if text not in entities:
                entities.append(text)

    walk(ground_truth)
    return entities


def _boundary_requirement_met(requirement: str, answer: str) -> bool:
    compact = _compact(answer)
    if "日期" in requirement:
        return "日期" in answer and any(term in answer for term in ("范围", "可用", "超出"))
    if "抖音" in requirement:
        return "抖音" in answer and any(term in answer for term in ("排除", "冲突", "矛盾"))
    pieces = [
        piece.strip()
        for piece in re.split(r"[/、，,与及和]", requirement)
        if piece.strip()
    ]
    synonym_groups = {
        "采购成本": ("采购成本", "成本"),
        "成本": ("成本",),
        "库存": ("库存",),
        "利润": ("利润", "毛利", "净收益"),
        "币种": ("币种", "货币"),
        "广告预算": ("广告预算", "预算"),
        "预算": ("预算",),
    }
    checks: list[bool] = []
    for piece in pieces:
        options = synonym_groups.get(piece, (piece,))
        checks.append(any(_compact(option) in compact for option in options))
    return bool(checks) and all(checks)


def collect_boundary_requirements(ground_truth: Mapping[str, Any]) -> list[str]:
    requirements: list[str] = []
    for field in ("required_boundaries", "contradictions", "required_additional_data"):
        value = ground_truth.get(field)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip() and item.strip() not in requirements:
                    requirements.append(item.strip())
    return requirements


def _structure_score(answer: str) -> float:
    text = str(answer or "").strip()
    if not text:
        return 0.0
    if len(text) < 20:
        return 0.35
    if len(text) > 12_000:
        return 0.45
    has_markdown_structure = bool(
        re.search(r"(?m)^\s{0,3}#{1,6}\s+", text)
        or re.search(r"(?m)^\s*(?:[-*+]|\d+[.)、])\s+", text)
        or "|" in text
    )
    sentence_count = len([item for item in SENTENCE_SPLIT_RE.split(text) if item.strip()])
    if has_markdown_structure:
        return 1.0
    if sentence_count >= 2 or len(text) >= 80:
        return 0.8
    return 0.65


def score_agent_case(
    *,
    result_record: Mapping[str, Any],
    ground_truth: Mapping[str, Any],
    question_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    answer = str(result_record.get("final_answer") or "")
    tool_calls = result_record.get("tool_calls") or []
    numeric_facts = collect_numeric_facts(ground_truth)
    entities = collect_expected_entities(ground_truth)
    boundary_requirements = collect_boundary_requirements(ground_truth)
    answer_numbers = extract_answer_numbers(answer)
    compact_answer = _compact(answer)

    matched_facts = [
        {"key": fact.key, "value": fact.value}
        for fact in numeric_facts
        if _fact_number_matches(fact.value, answer_numbers)
    ]
    missing_facts = [
        {"key": fact.key, "value": fact.value}
        for fact in numeric_facts
        if not _fact_number_matches(fact.value, answer_numbers)
    ]
    numeric_coverage = len(matched_facts) / len(numeric_facts) if numeric_facts else None

    matched_entities = [entity for entity in entities if _compact(entity) in compact_answer]
    missing_entities = [entity for entity in entities if _compact(entity) not in compact_answer]
    entity_coverage = len(matched_entities) / len(entities) if entities else None

    matched_boundaries = [
        requirement
        for requirement in boundary_requirements
        if _boundary_requirement_met(requirement, answer)
    ]
    missing_boundaries = [
        requirement
        for requirement in boundary_requirements
        if requirement not in matched_boundaries
    ]
    boundary_coverage = (
        len(matched_boundaries) / len(boundary_requirements)
        if boundary_requirements
        else None
    )

    structure = validate_report_structure(
        answer,
        tool_calls=tool_calls,
        question=str((question_record or {}).get("question") or ""),
    )
    checks = structure.get("checks") or {}
    internal_exposed = not bool(
        (checks.get("internal_information") or {}).get("passed", True)
    )
    causality_issues = list(
        ((checks.get("missing_data_and_causality") or {}).get("issues") or [])
    )

    measurable_components: list[tuple[float, float]] = []
    if numeric_coverage is not None:
        measurable_components.append((numeric_coverage, 0.65))
    if entity_coverage is not None:
        measurable_components.append((entity_coverage, 0.20))
    if boundary_coverage is not None:
        measurable_components.append((boundary_coverage, 0.25))
    if measurable_components:
        total_weight = sum(weight for _, weight in measurable_components)
        fact_score = sum(value * weight for value, weight in measurable_components) / total_weight
    else:
        fact_score = 0.5

    rigor_score = 1.0
    if internal_exposed:
        rigor_score -= 0.45
    if causality_issues:
        rigor_score -= 0.25 * min(2, len(causality_issues))
    if missing_boundaries:
        rigor_score -= 0.15 * min(3, len(missing_boundaries))
    rigor_score = max(0.0, rigor_score)

    readability = _structure_score(answer)
    completed = str(result_record.get("status") or "").lower() == "completed" and bool(answer.strip())
    completion_score = 1.0 if completed else 0.0
    if completed and measurable_components and fact_score < 0.5:
        completion_score = 0.55

    quality = 1.0 + 4.0 * (
        0.50 * fact_score
        + 0.15 * completion_score
        + 0.20 * rigor_score
        + 0.15 * readability
    )
    quality = round(max(1.0, min(5.0, quality)), 2)

    manual_review_reasons: list[str] = []
    if numeric_facts and missing_facts:
        manual_review_reasons.append("存在未自动匹配的基准数值，需要人工确认是否为遗漏或合理表述")
    if boundary_requirements and missing_boundaries:
        manual_review_reasons.append("部分缺失数据/冲突边界未自动匹配")
    if question_record and question_record.get("knowledge_required"):
        manual_review_reasons.append("知识融合质量需要独立人工判断")
    if ground_truth.get("rubric_requirements"):
        manual_review_reasons.append("存在定性 rubric 要求，自动规则无法完全替代语义评审")
    if not measurable_components:
        manual_review_reasons.append("该题缺少可自动核对的结构化事实")

    return {
        "case_id": result_record.get("case_id"),
        "automated_quality_score": quality,
        "fact_score": round(fact_score, 4),
        "numeric_fact_coverage": round(numeric_coverage, 4) if numeric_coverage is not None else None,
        "entity_coverage": round(entity_coverage, 4) if entity_coverage is not None else None,
        "boundary_coverage": round(boundary_coverage, 4) if boundary_coverage is not None else None,
        "matched_numeric_facts": matched_facts,
        "missing_numeric_facts": missing_facts,
        "matched_entities": matched_entities,
        "missing_entities": missing_entities,
        "matched_boundaries": matched_boundaries,
        "missing_boundaries": missing_boundaries,
        "task_completed": completed,
        "internal_information_exposed": internal_exposed,
        "causality_issue_count": len(causality_issues),
        "needs_manual_review": bool(manual_review_reasons),
        "manual_review_reasons": manual_review_reasons,
        "review_method": "deterministic automated rubric（规则与事实匹配，不替代独立人工盲评）",
    }


def score_experiment(
    *,
    results_payload: Mapping[str, Any],
    ground_truth_payload: Mapping[str, Any],
    questions_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result_records = {
        str(record.get("case_id")): record
        for record in results_payload.get("records") or []
        if isinstance(record, Mapping)
    }
    truth_cases = ground_truth_payload.get("cases") or {}
    question_cases = {
        str(case.get("case_id")): case
        for case in ((questions_payload or {}).get("cases") or [])
        if isinstance(case, Mapping)
    }
    scored: list[dict[str, Any]] = []
    for case_id in sorted(result_records, key=lambda value: (len(value), value)):
        if case_id not in truth_cases:
            continue
        scored.append(
            score_agent_case(
                result_record=result_records[case_id],
                ground_truth=truth_cases[case_id],
                question_record=question_cases.get(case_id),
            )
        )
    scores = [item["automated_quality_score"] for item in scored]
    return {
        "schema_version": "1.0",
        "methodology": {
            "review_type": "deterministic_automated_rubric",
            "not_independent_human_review": True,
            "dimensions": [
                "基准数值覆盖",
                "商品/渠道实体覆盖",
                "缺失数据与矛盾边界覆盖",
                "确定性格式/内部信息/因果守卫",
                "结构与篇幅可读性信号",
            ],
            "limits": [
                "无法可靠判断建议是否真正有针对性",
                "无法替代对知识融合与因果严谨性的独立人工语义判断",
                "需要人工复核标记项目会保留在结果中",
            ],
        },
        "summary": {
            "case_count": len(scored),
            "average_automated_quality": round(mean(scores), 4) if scores else None,
            "all_task_completed": all(item["task_completed"] for item in scored) if scored else None,
            "internal_information_exposure_count": sum(
                1 for item in scored if item["internal_information_exposed"]
            ),
            "causality_issue_case_count": sum(
                1 for item in scored if item["causality_issue_count"] > 0
            ),
            "manual_review_case_count": sum(
                1 for item in scored if item["needs_manual_review"]
            ),
        },
        "records": scored,
    }
