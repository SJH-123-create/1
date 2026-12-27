from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import pandas as pd

from services.data_service import (
    calculate_metrics,
    dataset_currency,
    previous_period_bounds,
    validate_sales_data,
)
from services.product_knowledge_service import (
    ALLOWED_KNOWLEDGE_TYPES,
    GUARD_WARNINGS,
    SUPPORTED_PRODUCT_NAMES,
    knowledge_query_guard,
    normalize_knowledge_context,
    search_product_knowledge,
)


METRIC_NAMES = (
    "gmv",
    "units_sold",
    "orders",
    "impressions",
    "clicks",
    "ad_spend",
    "ctr",
    "cvr",
    "aov",
    "roas",
)
GRANULARITIES = {"day": "D", "week": "W", "month": "M"}
DIMENSION_COLUMNS = {
    "product": ("sku_id", "product_name"),
    "channel": ("channel",),
}
DEFAULT_ANOMALY_LOOKBACK_DAYS = 30


class AnalyticsToolError(ValueError):
    """Raised when an analytics tool receives invalid arguments."""


def _iso_date(value: Any, field_name: str) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    try:
        timestamp = pd.Timestamp(value).normalize()
    except (TypeError, ValueError) as exc:
        raise AnalyticsToolError(f"{field_name} 不是有效日期：{value!r}") from exc
    if pd.isna(timestamp):
        raise AnalyticsToolError(f"{field_name} 不是有效日期：{value!r}")
    return timestamp


def _normalize_string_list(value: Any, field_name: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise AnalyticsToolError(f"{field_name} 必须是字符串列表")
    values = [str(item).strip() for item in value if str(item).strip()]
    return values


def _validate_date_range(start: pd.Timestamp | None, end: pd.Timestamp | None) -> None:
    if start is not None and end is not None and start > end:
        raise AnalyticsToolError("开始日期不能晚于结束日期")


def _apply_filters(
    frame: pd.DataFrame,
    *,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
    product_names: list[str] | None,
    channels: list[str] | None,
) -> pd.DataFrame:
    filtered = frame
    if start_date is not None:
        filtered = filtered.loc[filtered["date"] >= start_date]
    if end_date is not None:
        filtered = filtered.loc[filtered["date"] <= end_date]
    if product_names is not None:
        filtered = filtered.loc[filtered["product_name"].isin(product_names)]
    if channels is not None:
        filtered = filtered.loc[filtered["channel"].isin(channels)]
    return filtered.copy()


def _period_payload(
    filtered: pd.DataFrame,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> dict[str, Any]:
    actual_start = filtered["date"].min() if not filtered.empty else None
    actual_end = filtered["date"].max() if not filtered.empty else None
    effective_start = actual_start if actual_start is not None else start_date
    effective_end = actual_end if actual_end is not None else end_date
    return {
        "start_date": effective_start.date().isoformat() if effective_start is not None else None,
        "end_date": effective_end.date().isoformat() if effective_end is not None else None,
        "requested_start_date": start_date.date().isoformat() if start_date is not None else None,
        "requested_end_date": end_date.date().isoformat() if end_date is not None else None,
    }


def _filters_payload(
    product_names: list[str] | None, channels: list[str] | None
) -> dict[str, Any]:
    return {
        "product_names": product_names,
        "channels": channels,
    }


def _prepare_filtered(
    sales_data: pd.DataFrame,
    *,
    start_date: Any = None,
    end_date: Any = None,
    product_names: Any = None,
    channels: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], list[str]]:
    frame = validate_sales_data(sales_data, allow_empty=True)
    start = _iso_date(start_date, "start_date")
    end = _iso_date(end_date, "end_date")
    _validate_date_range(start, end)
    products = _normalize_string_list(product_names, "product_names")
    channel_list = _normalize_string_list(channels, "channels")
    filtered = _apply_filters(
        frame,
        start_date=start,
        end_date=end,
        product_names=products,
        channels=channel_list,
    )
    warnings = [] if not filtered.empty else ["筛选范围内没有销售数据"]
    return (
        filtered,
        _period_payload(filtered, start, end),
        _filters_payload(products, channel_list),
        warnings,
    )


def _base_result(
    tool_name: str,
    filtered: pd.DataFrame,
    period: dict[str, Any],
    filters: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    return {
        "tool_name": tool_name,
        "status": "ok" if not filtered.empty else "no_data",
        "period": period,
        "filters": filters,
        "row_count": int(len(filtered)),
        "currency": dataset_currency(filtered),
        "warnings": warnings,
    }


def _validate_metric(metric: str) -> str:
    if metric not in METRIC_NAMES:
        raise AnalyticsToolError(
            f"metric 必须是以下之一：{', '.join(METRIC_NAMES)}"
        )
    return metric


def _validate_top_n(top_n: int | None) -> int | None:
    if top_n is None:
        return None
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        raise AnalyticsToolError("top_n 必须是正整数或 null")
    return top_n


def _round_optional(value: Any, digits: int = 6) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def get_sales_overview(
    sales_data: pd.DataFrame,
    *,
    start_date: str | date | pd.Timestamp | None = None,
    end_date: str | date | pd.Timestamp | None = None,
    product_names: list[str] | None = None,
    channels: list[str] | None = None,
) -> dict[str, Any]:
    """Return current-dataset operating metrics for the requested filter scope."""
    filtered, period, filters, warnings = _prepare_filtered(
        sales_data,
        start_date=start_date,
        end_date=end_date,
        product_names=product_names,
        channels=channels,
    )
    result = _base_result("get_sales_overview", filtered, period, filters, warnings)
    result["metrics"] = calculate_metrics(filtered)
    return result


def _dimension_metric_rows(
    filtered: pd.DataFrame, dimension: str, metric: str
) -> dict[tuple[str, ...], dict[str, Any]]:
    columns = DIMENSION_COLUMNS[dimension]
    rows: dict[tuple[str, ...], dict[str, Any]] = {}
    if filtered.empty:
        return rows
    for key, group in filtered.groupby(list(columns), sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        key_tuple = tuple(str(value) for value in key_values)
        metrics = calculate_metrics(group)
        rows[key_tuple] = {
            **dict(zip(columns, key_tuple, strict=True)),
            "value": metrics[metric],
            **metrics,
        }
    return rows


def get_product_ranking(
    sales_data: pd.DataFrame,
    *,
    metric: str = "units_sold",
    start_date: str | date | pd.Timestamp | None = None,
    end_date: str | date | pd.Timestamp | None = None,
    product_names: list[str] | None = None,
    channels: list[str] | None = None,
    top_n: int | None = 10,
    ascending: bool = False,
) -> dict[str, Any]:
    """Rank products/SKUs by one Python-computed metric."""
    _validate_metric(metric)
    top_n = _validate_top_n(top_n)
    filtered, period, filters, warnings = _prepare_filtered(
        sales_data,
        start_date=start_date,
        end_date=end_date,
        product_names=product_names,
        channels=channels,
    )
    metric_rows = _dimension_metric_rows(filtered, "product", metric)
    rows = list(metric_rows.values())
    rows.sort(
        key=lambda row: (
            row[metric] is None,
            -(row[metric] or 0.0) if not ascending else (row[metric] or 0.0),
            row["sku_id"],
            row["product_name"],
        )
    )
    if top_n is not None:
        rows = rows[:top_n]
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    result = _base_result("get_product_ranking", filtered, period, filters, warnings)
    result.update(
        {
            "metric": metric,
            "order": "ascending" if ascending else "descending",
            "total_products": len(metric_rows),
            "rows": rows,
        }
    )
    return result


def _resolve_comparison_period(
    *,
    current_start: pd.Timestamp,
    current_end: pd.Timestamp,
    previous_start: pd.Timestamp | None,
    previous_end: pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    _validate_date_range(current_start, current_end)
    if (previous_start is None) != (previous_end is None):
        raise AnalyticsToolError("previous_start 和 previous_end 必须同时提供或同时省略")
    if previous_start is None and previous_end is None:
        return previous_period_bounds(current_start, current_end)
    assert previous_start is not None and previous_end is not None
    _validate_date_range(previous_start, previous_end)
    return previous_start, previous_end


def _comparison_rows(
    current_filtered: pd.DataFrame,
    previous_filtered: pd.DataFrame,
    *,
    dimension: str,
    metric: str,
) -> list[dict[str, Any]]:
    if dimension == "overall":
        current_metrics = calculate_metrics(current_filtered)
        previous_metrics = calculate_metrics(previous_filtered)
        rows = {
            ("overall",): {
                "entity": "整体",
                "value": current_metrics[metric],
                **current_metrics,
            }
        }
        previous_rows = {
            ("overall",): {
                "value": previous_metrics[metric],
                **previous_metrics,
            }
        }
        columns = ("entity",)
    else:
        columns = DIMENSION_COLUMNS[dimension]
        rows = _dimension_metric_rows(current_filtered, dimension, metric)
        previous_rows = _dimension_metric_rows(previous_filtered, dimension, metric)

    output: list[dict[str, Any]] = []
    for key in sorted(set(rows) | set(previous_rows)):
        current = rows.get(key)
        previous = previous_rows.get(key)
        current_value = current.get("value") if current else None
        previous_value = previous.get("value") if previous else None
        delta = (
            current_value - previous_value
            if current_value is not None and previous_value is not None
            else None
        )
        change_rate = (
            delta / previous_value
            if delta is not None and previous_value not in (None, 0)
            else None
        )
        if previous is None:
            comparison_status = "no_previous_data"
        elif current is None:
            comparison_status = "no_current_data"
        elif previous_value in (None, 0):
            comparison_status = "no_previous_base"
        else:
            comparison_status = "compared"

        identifier: dict[str, Any]
        if dimension == "overall":
            identifier = {"entity": "整体"}
        else:
            identifier = dict(zip(columns, key, strict=True))

        output.append(
            {
                **identifier,
                "metric": metric,
                "current_value": _round_optional(current_value),
                "previous_value": _round_optional(previous_value),
                "delta": _round_optional(delta),
                "change_rate": _round_optional(change_rate),
                "comparison_status": comparison_status,
                "current_metrics": (
                    {name: current.get(name) for name in METRIC_NAMES}
                    if current is not None
                    else None
                ),
                "previous_metrics": (
                    {name: previous.get(name) for name in METRIC_NAMES}
                    if previous is not None
                    else None
                ),
            }
        )
    output.sort(
        key=lambda row: (
            row["change_rate"] is None,
            row["change_rate"] if row["change_rate"] is not None else 0.0,
            row.get("sku_id", ""),
            row.get("product_name", ""),
            row.get("channel", ""),
        )
    )
    return output


def compare_sales_periods(
    sales_data: pd.DataFrame,
    *,
    current_start: str | date | pd.Timestamp,
    current_end: str | date | pd.Timestamp,
    previous_start: str | date | pd.Timestamp | None = None,
    previous_end: str | date | pd.Timestamp | None = None,
    dimension: str = "product",
    metric: str = "units_sold",
    product_names: list[str] | None = None,
    channels: list[str] | None = None,
    top_n: int | None = 10,
) -> dict[str, Any]:
    """Compare current and previous periods by overall, product, or channel."""
    _validate_metric(metric)
    if dimension not in {"overall", "product", "channel"}:
        raise AnalyticsToolError("dimension 必须是 overall、product 或 channel")
    top_n = _validate_top_n(top_n)
    current_start_ts = _iso_date(current_start, "current_start")
    current_end_ts = _iso_date(current_end, "current_end")
    if current_start_ts is None or current_end_ts is None:
        raise AnalyticsToolError("current_start 和 current_end 为必填日期")
    previous_start_ts = _iso_date(previous_start, "previous_start")
    previous_end_ts = _iso_date(previous_end, "previous_end")
    resolved_previous_start, resolved_previous_end = _resolve_comparison_period(
        current_start=current_start_ts,
        current_end=current_end_ts,
        previous_start=previous_start_ts,
        previous_end=previous_end_ts,
    )

    current_filtered, current_period, filters, current_warnings = _prepare_filtered(
        sales_data,
        start_date=current_start_ts,
        end_date=current_end_ts,
        product_names=product_names,
        channels=channels,
    )
    previous_filtered, previous_period, _, previous_warnings = _prepare_filtered(
        sales_data,
        start_date=resolved_previous_start,
        end_date=resolved_previous_end,
        product_names=product_names,
        channels=channels,
    )
    rows = _comparison_rows(
        current_filtered,
        previous_filtered,
        dimension=dimension,
        metric=metric,
    )
    total_rows = len(rows)
    if top_n is not None:
        rows = rows[:top_n]
    warnings = current_warnings + previous_warnings
    result = _base_result(
        "compare_sales_periods",
        current_filtered,
        current_period,
        filters,
        warnings,
    )
    result.update(
        {
            "previous_period": previous_period,
            "dimension": dimension,
            "metric": metric,
            "order": "change_rate_ascending",
            "total_rows": total_rows,
            "rows": rows,
            "previous_row_count": int(len(previous_filtered)),
        }
    )
    if not rows:
        result["status"] = "no_data"
    return result


def analyze_sales_trend(
    sales_data: pd.DataFrame,
    *,
    start_date: str | date | pd.Timestamp | None = None,
    end_date: str | date | pd.Timestamp | None = None,
    granularity: str = "day",
    metric: str = "gmv",
    product_names: list[str] | None = None,
    channels: list[str] | None = None,
) -> dict[str, Any]:
    """Return a structured day/week/month trend for one metric."""
    _validate_metric(metric)
    if granularity not in GRANULARITIES:
        raise AnalyticsToolError("granularity 必须是 day、week 或 month")
    filtered, period, filters, warnings = _prepare_filtered(
        sales_data,
        start_date=start_date,
        end_date=end_date,
        product_names=product_names,
        channels=channels,
    )
    points: list[dict[str, Any]] = []
    if not filtered.empty:
        period_code = GRANULARITIES[granularity]
        periods = filtered["date"].dt.to_period(period_code)
        filtered = filtered.assign(_trend_period=periods)
        previous_value: float | None = None
        for trend_period, group in filtered.groupby("_trend_period", sort=True):
            metrics = calculate_metrics(group)
            value = metrics[metric]
            change_rate = (
                (value - previous_value) / previous_value
                if value is not None and previous_value not in (None, 0)
                else None
            )
            points.append(
                {
                    "period_start": trend_period.start_time.date().isoformat(),
                    "period_end": trend_period.end_time.date().isoformat(),
                    "value": value,
                    "change_rate": _round_optional(change_rate),
                    **metrics,
                }
            )
            previous_value = value

    values = [point["value"] for point in points if point["value"] is not None]
    if len(values) < 2:
        direction = "insufficient_data"
    elif values[-1] > values[0]:
        direction = "up"
    elif values[-1] < values[0]:
        direction = "down"
    else:
        direction = "flat"
    result = _base_result("analyze_sales_trend", filtered, period, filters, warnings)
    result.update(
        {
            "granularity": granularity,
            "metric": metric,
            "summary": {
                "point_count": len(points),
                "start_value": values[0] if values else None,
                "end_value": values[-1] if values else None,
                "min_value": min(values) if values else None,
                "max_value": max(values) if values else None,
                "direction": direction,
            },
            "points": points,
        }
    )
    return result


def detect_sales_anomalies(
    sales_data: pd.DataFrame,
    *,
    current_start: str | date | pd.Timestamp | None = None,
    current_end: str | date | pd.Timestamp | None = None,
    previous_start: str | date | pd.Timestamp | None = None,
    previous_end: str | date | pd.Timestamp | None = None,
    metric: str = "units_sold",
    min_previous_value: float = 1.0,
    decline_threshold: float = 0.3,
    increase_threshold: float = 0.5,
    product_names: list[str] | None = None,
    channels: list[str] | None = None,
    top_n: int | None = 10,
) -> dict[str, Any]:
    """Flag product-level sharp period-over-period changes using explicit thresholds."""
    _validate_metric(metric)
    top_n = _validate_top_n(top_n)
    if min_previous_value < 0:
        raise AnalyticsToolError("min_previous_value 不能为负数")
    if decline_threshold < 0 or increase_threshold < 0:
        raise AnalyticsToolError("decline_threshold 和 increase_threshold 不能为负数")

    frame = validate_sales_data(sales_data, allow_empty=True)
    current_start_ts = _iso_date(current_start, "current_start")
    current_end_ts = _iso_date(current_end, "current_end")
    if current_start_ts is None and current_end_ts is None and frame.empty:
        return {
            "tool_name": "detect_sales_anomalies",
            "status": "no_data",
            "period": _period_payload(frame, None, None),
            "previous_period": None,
            "filters": _filters_payload(
                _normalize_string_list(product_names, "product_names"),
                _normalize_string_list(channels, "channels"),
            ),
            "row_count": 0,
            "currency": dataset_currency(frame),
            "warnings": ["销售数据为空，无法检测异常"],
            "metric": metric,
            "method": "period_over_period_threshold",
            "thresholds": {
                "min_previous_value": min_previous_value,
                "decline_threshold": decline_threshold,
                "increase_threshold": increase_threshold,
            },
            "total_anomalies": 0,
            "rows": [],
        }
    if current_start_ts is None and current_end_ts is None and not frame.empty:
        current_end_ts = frame["date"].max().normalize()
        current_start_ts = current_end_ts - pd.Timedelta(
            days=DEFAULT_ANOMALY_LOOKBACK_DAYS - 1
        )
    elif current_start_ts is None or current_end_ts is None:
        raise AnalyticsToolError("current_start 和 current_end 必须同时提供或同时省略")

    comparison = compare_sales_periods(
        sales_data,
        current_start=current_start_ts,
        current_end=current_end_ts,
        previous_start=previous_start,
        previous_end=previous_end,
        dimension="product",
        metric=metric,
        product_names=product_names,
        channels=channels,
        top_n=None,
    )
    anomalies: list[dict[str, Any]] = []
    for row in comparison["rows"]:
        change_rate = row["change_rate"]
        previous_value = row["previous_value"]
        current_value = row["current_value"]
        if previous_value is None or previous_value < min_previous_value:
            continue
        if row["comparison_status"] == "no_current_data":
            anomaly_type = "disappeared"
        elif change_rate is not None and change_rate <= -decline_threshold:
            anomaly_type = "sharp_decline"
        elif change_rate is not None and change_rate >= increase_threshold:
            anomaly_type = "sharp_increase"
        else:
            continue
        anomalies.append(
            {
                **row,
                "anomaly_type": anomaly_type,
                "threshold": (
                    decline_threshold if anomaly_type != "sharp_increase" else increase_threshold
                ),
            }
        )

    priority = {"disappeared": 0, "sharp_decline": 1, "sharp_increase": 2}
    anomalies.sort(
        key=lambda row: (
            priority[row["anomaly_type"]],
            row["change_rate"] if row["change_rate"] is not None else 0.0,
            row["sku_id"],
        )
    )
    total_anomalies = len(anomalies)
    if top_n is not None:
        anomalies = anomalies[:top_n]

    result = {
        "tool_name": "detect_sales_anomalies",
        "status": "ok" if not frame.empty else "no_data",
        "period": comparison["period"],
        "previous_period": comparison["previous_period"],
        "filters": comparison["filters"],
        "row_count": int(len(frame)),
        "currency": dataset_currency(frame),
        "warnings": comparison["warnings"],
        "metric": metric,
        "method": "period_over_period_threshold",
        "thresholds": {
            "min_previous_value": min_previous_value,
            "decline_threshold": decline_threshold,
            "increase_threshold": increase_threshold,
        },
        "total_anomalies": total_anomalies,
        "rows": anomalies,
    }
    if not anomalies and frame.empty:
        result["status"] = "no_data"
    return result


def search_product_knowledge_tool(
    sales_data: pd.DataFrame | None = None,
    *,
    query: str,
    product_id: str | None = None,
    product_name: str | None = None,
    product_names: Sequence[str] | None = None,
    brand: str | None = None,
    product_category: str | None = None,
    knowledge_type: str | None = None,
    n_results: int = 5,
    min_similarity: float = 0.48,
) -> dict[str, Any]:
    """Agent-ready wrapper with metadata filters, query guards and explainable reranking."""
    cleaned_query = query.strip() if isinstance(query, str) else ""
    if not cleaned_query:
        raise AnalyticsToolError("query 不能为空")
    if not isinstance(n_results, int) or n_results <= 0:
        raise AnalyticsToolError("n_results 必须是正整数")
    if knowledge_type is not None and knowledge_type not in ALLOWED_KNOWLEDGE_TYPES:
        raise AnalyticsToolError(
            "knowledge_type 必须是以下完整值之一："
            + "、".join(ALLOWED_KNOWLEDGE_TYPES)
        )

    normalized_product_names: list[str] | None = None
    if product_names is not None:
        if isinstance(product_names, str):
            normalized_product_names = [product_names.strip()] if product_names.strip() else None
        elif isinstance(product_names, Sequence) and not isinstance(product_names, (bytes, bytearray)):
            normalized_product_names = [
                str(item).strip() for item in product_names if str(item).strip()
            ] or None
        else:
            raise AnalyticsToolError("product_names 必须是字符串列表")

    guard_reason = knowledge_query_guard(
        cleaned_query,
        product_name=product_name,
        product_names=normalized_product_names,
        brand=brand,
        product_category=product_category,
    )
    filters = {
        "product_id": product_id,
        "product_name": product_name,
        "product_names": normalized_product_names,
        "brand": brand,
        "product_category": product_category,
        "knowledge_type": knowledge_type,
    }
    strategy = {
        "semantic_search": True,
        "metadata_filtered": any(value is not None for value in filters.values()),
        "reranked": True,
        "min_similarity": min_similarity,
        "query_guard": guard_reason,
    }
    if guard_reason is not None:
        return {
            "tool_name": "search_product_knowledge",
            "status": "no_results",
            "query": cleaned_query,
            "filters": filters,
            "row_count": 0,
            "items": [],
            "warnings": [GUARD_WARNINGS[guard_reason]],
            "retrieval_strategy": strategy,
            "supported_product_scope": list(SUPPORTED_PRODUCT_NAMES),
        }

    matches = search_product_knowledge(
        cleaned_query,
        product_id=product_id,
        product_name=product_name,
        product_names=normalized_product_names,
        brand=brand,
        product_category=product_category,
        knowledge_type=knowledge_type,
        n_results=n_results,
    )
    items = normalize_knowledge_context(
        matches,
        max_items=n_results,
        min_similarity=min_similarity,
    )
    result = {
        "tool_name": "search_product_knowledge",
        "status": "ok" if items else "no_results",
        "query": cleaned_query,
        "filters": filters,
        "row_count": len(items),
        "items": items,
        "warnings": [] if items else ["未检索到达到相关度阈值的商品背景知识"],
        "retrieval_strategy": strategy,
    }
    if not items:
        result["supported_product_scope"] = list(SUPPORTED_PRODUCT_NAMES)
    return result


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_sales_overview",
        "description": "获取当前销售数据在指定日期、商品和渠道范围内的整体经营指标。",
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": ["string", "null"]},
                "end_date": {"type": ["string", "null"]},
                "product_names": {"type": ["array", "null"], "items": {"type": "string"}},
                "channels": {"type": ["array", "null"], "items": {"type": "string"}},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_product_ranking",
        "description": "按销量、GMV、订单量、曝光量、点击量、广告支出、AOV、ROAS、CTR 或 CVR 获取商品排行。",
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {"enum": list(METRIC_NAMES)},
                "start_date": {"type": ["string", "null"]},
                "end_date": {"type": ["string", "null"]},
                "product_names": {"type": ["array", "null"], "items": {"type": "string"}},
                "channels": {"type": ["array", "null"], "items": {"type": "string"}},
                "top_n": {"type": ["integer", "null"], "minimum": 1},
                "ascending": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_sales_periods",
        "description": "比较当前周期与上一个等长周期（或指定比较周期）的整体、商品或渠道指标。",
        "input_schema": {
            "type": "object",
            "properties": {
                "current_start": {"type": "string"},
                "current_end": {"type": "string"},
                "previous_start": {"type": ["string", "null"]},
                "previous_end": {"type": ["string", "null"]},
                "dimension": {"enum": ["overall", "product", "channel"]},
                "metric": {"enum": list(METRIC_NAMES)},
                "product_names": {"type": ["array", "null"], "items": {"type": "string"}},
                "channels": {"type": ["array", "null"], "items": {"type": "string"}},
                "top_n": {"type": ["integer", "null"], "minimum": 1},
            },
            "required": ["current_start", "current_end"],
            "additionalProperties": False,
        },
    },
    {
        "name": "analyze_sales_trend",
        "description": "按日、周或月分析当前销售数据中某个经营指标的趋势。",
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": ["string", "null"]},
                "end_date": {"type": ["string", "null"]},
                "granularity": {"enum": ["day", "week", "month"]},
                "metric": {"enum": list(METRIC_NAMES)},
                "product_names": {"type": ["array", "null"], "items": {"type": "string"}},
                "channels": {"type": ["array", "null"], "items": {"type": "string"}},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "detect_sales_anomalies",
        "description": "用可解释的周期变化阈值识别商品销量等指标的明显下降、明显上升或消失。",
        "input_schema": {
            "type": "object",
            "properties": {
                "current_start": {"type": ["string", "null"]},
                "current_end": {"type": ["string", "null"]},
                "previous_start": {"type": ["string", "null"]},
                "previous_end": {"type": ["string", "null"]},
                "metric": {"enum": list(METRIC_NAMES)},
                "min_previous_value": {"type": "number", "minimum": 0},
                "decline_threshold": {"type": "number", "minimum": 0},
                "increase_threshold": {"type": "number", "minimum": 0},
                "product_names": {"type": ["array", "null"], "items": {"type": "string"}},
                "channels": {"type": ["array", "null"], "items": {"type": "string"}},
                "top_n": {"type": ["integer", "null"], "minimum": 1},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_product_knowledge",
        "description": "检索商品背景知识、消费场景、行业趋势和运营建议；只返回背景知识和来源，不返回经营统计。优先使用 product_name（单商品）、product_names（多商品）、brand/product_category 限定范围；knowledge_type 只能使用枚举中的完整值；成本、利润、库存等业务字段不会从知识库推断。",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "product_id": {"type": ["string", "null"]},
                "product_name": {"type": ["string", "null"]},
                "product_names": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                },
                "brand": {"type": ["string", "null"]},
                "product_category": {"type": ["string", "null"]},
                "knowledge_type": {
                    "type": ["string", "null"],
                    "enum": [
                        "商品基础知识",
                        "商品卖点与消费场景",
                        "市场趋势",
                        "运营策略",
                        "商品FAQ",
                        None,
                    ],
                },
                "n_results": {"type": "integer", "minimum": 1},
                "min_similarity": {"type": "number"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]

TOOL_FUNCTIONS = {
    "get_sales_overview": get_sales_overview,
    "get_product_ranking": get_product_ranking,
    "compare_sales_periods": compare_sales_periods,
    "analyze_sales_trend": analyze_sales_trend,
    "detect_sales_anomalies": detect_sales_anomalies,
    "search_product_knowledge": search_product_knowledge_tool,
}


def execute_sales_tool(
    tool_name: str,
    sales_data: pd.DataFrame | None,
    arguments: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch one registered tool call; this is not an autonomous Agent loop."""
    function = TOOL_FUNCTIONS.get(tool_name)
    if function is None:
        raise AnalyticsToolError(f"未知工具：{tool_name}")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        raise AnalyticsToolError("arguments 必须是对象")
    if tool_name == "search_product_knowledge":
        return function(sales_data, **dict(arguments))
    if sales_data is None:
        raise AnalyticsToolError(f"工具 {tool_name} 需要当前销售数据")
    return function(sales_data, **dict(arguments))