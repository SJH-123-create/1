from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def _call_value(call: Any, key: str, default: Any = None) -> Any:
    if isinstance(call, Mapping):
        return call.get(key, default)
    return getattr(call, key, default)


def _parse_json_mapping(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _call_result(call: Any) -> dict[str, Any]:
    """Resolve a live AgentToolCall result or a persisted tool-call row."""
    live_result = _call_value(call, "result", None)
    if isinstance(live_result, Mapping):
        return dict(live_result)

    summary = _call_value(call, "result_summary", None)
    summary_dict = dict(summary) if isinstance(summary, Mapping) else {}
    persisted_result = _parse_json_mapping(_call_value(call, "result_json", None))
    if persisted_result and not persisted_result.get("truncated"):
        return persisted_result
    if summary_dict:
        return summary_dict
    return persisted_result or {}


def _compact_period(period: Any) -> dict[str, Any] | None:
    if not isinstance(period, Mapping):
        return None
    keys = (
        "start_date",
        "end_date",
        "requested_start_date",
        "requested_end_date",
    )
    result = {key: period.get(key) for key in keys if period.get(key) is not None}
    return result or None


def _knowledge_entry(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "document_id": str(item.get("document_id") or ""),
        "product_id": str(item.get("product_id") or ""),
        "title": str(item.get("title") or ""),
        "product_name": str(item.get("product_name") or ""),
        "brand": str(item.get("brand") or ""),
        "product_category": str(item.get("product_category") or ""),
        "knowledge_type": str(item.get("knowledge_type") or ""),
        "source_name": str(item.get("source_name") or ""),
        "source_url": item.get("source_url") or None,
        "verification_status": str(item.get("verification_status") or ""),
        "similarity": item.get("similarity"),
        "retrieval_score": item.get("retrieval_score"),
    }


def _sales_entry(call: Any, result: Mapping[str, Any], tool_name: str) -> dict[str, Any]:
    period = _compact_period(result.get("period"))
    previous_period = _compact_period(result.get("previous_period"))
    filters = result.get("filters") if isinstance(result.get("filters"), Mapping) else None
    metrics = result.get("metrics") if isinstance(result.get("metrics"), Mapping) else None
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else None
    return {
        "round_index": _call_value(call, "round_index"),
        "tool_name": tool_name,
        "status": str(result.get("status") or _call_value(call, "status", "unknown")),
        "period": period,
        "previous_period": previous_period,
        "filters": dict(filters) if filters else None,
        "metrics": dict(metrics) if metrics else None,
        "summary": dict(summary) if summary else None,
        "row_count": result.get("row_count"),
        "total_products": result.get("total_products"),
        "total_rows": result.get("total_rows"),
        "total_anomalies": result.get("total_anomalies"),
        "warnings": list(result.get("warnings") or []),
        "error": result.get("error"),
    }


def build_evidence_pack(
    tool_calls: Sequence[Any] | None = None,
    knowledge_items: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, source-traceable summary for a current or persisted run."""
    sales_evidence: list[dict[str, Any]] = []
    knowledge_by_id: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for call in tool_calls or []:
        tool_name = str(_call_value(call, "tool_name", "") or _call_value(call, "name", ""))
        if not tool_name:
            continue
        result = _call_result(call)
        status = str(result.get("status") or _call_value(call, "status", "unknown"))
        for warning in result.get("warnings") or []:
            if warning and str(warning) not in warnings:
                warnings.append(str(warning))
        if result.get("error"):
            error_text = str(result["error"])
            if error_text not in warnings:
                warnings.append(error_text)

        if tool_name == "search_product_knowledge":
            items = result.get("items")
            if not isinstance(items, list):
                items = result.get("items_preview")
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, Mapping):
                        continue
                    entry = _knowledge_entry(item)
                    key = entry["document_id"] or f"knowledge-{len(knowledge_by_id) + 1}"
                    knowledge_by_id.setdefault(key, entry)
            continue

        sales_evidence.append(_sales_entry(call, result, tool_name))

    for item in knowledge_items or []:
        if not isinstance(item, Mapping):
            continue
        entry = _knowledge_entry(item)
        key = entry["document_id"] or f"knowledge-{len(knowledge_by_id) + 1}"
        knowledge_by_id.setdefault(key, entry)

    return {
        "sales_evidence": sales_evidence,
        "knowledge_evidence": list(knowledge_by_id.values()),
        "warnings": warnings,
    }
