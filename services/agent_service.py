from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config import AGENT_PROMPT_PATH
from services.analysis_plan_service import (
    build_analysis_plan,
    remove_untraceable_numeric_claims,
    sanitize_report_answer,
    update_task_plan,
    validate_report_structure,
)
from services.data_service import dataset_currency, previous_period_bounds, validate_sales_data
from services.llm_service import LLMMessageTurn, LLMService
from services.sales_analytics_tools import TOOL_DEFINITIONS, execute_sales_tool


DEFAULT_MAX_TOOL_ROUNDS = 4
DEFAULT_MAX_TOOL_CALLS = 8
DEFAULT_AGENT_MAX_TOKENS = 4096
MAX_PARALLEL_TOOL_CALLS = 4
TRANSIENT_TOOL_ERROR_TYPES = {"TimeoutError", "ConnectionError", "TemporaryError", "ServiceUnavailable"}
TOOL_STATUS_MESSAGES = {
    "get_sales_overview": "正在汇总经营指标",
    "get_product_ranking": "正在计算商品排名",
    "compare_sales_periods": "正在比较经营周期",
    "analyze_sales_trend": "正在分析销售趋势",
    "detect_sales_anomalies": "正在识别销售异常",
    "search_product_knowledge": "正在检索商品背景知识",
}


class AgentError(RuntimeError):
    """Raised when the bounded single-agent loop cannot produce an answer."""


@dataclass(frozen=True)
class AgentToolCall:
    round_index: int
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    execution_status: str = "executed"
    cache_key: str | None = None
    retry_count: int = 0


@dataclass(frozen=True)
class AgentRunResult:
    answer: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    elapsed_seconds: float
    api_elapsed_seconds: float
    llm_turns: int
    stop_reason: str | None
    dataset_id: str
    tool_calls: tuple[AgentToolCall, ...]
    knowledge_items: tuple[dict[str, Any], ...]
    analysis_plan: dict[str, Any] = field(default_factory=dict)
    report_structure: dict[str, Any] = field(default_factory=dict)
    tool_orchestration: dict[str, Any] = field(default_factory=dict)


def _iso_date(value: Any) -> str | None:
    if value is None or value == "":
        return None
    timestamp = pd.Timestamp(value).normalize()
    if pd.isna(timestamp):
        return None
    return timestamp.date().isoformat()


def build_dataset_id(sales_data: pd.DataFrame) -> str:
    """Create a deterministic in-memory identifier for the current dataset."""
    frame = validate_sales_data(sales_data, allow_empty=True)
    hash_bytes = pd.util.hash_pandas_object(frame, index=False).values.tobytes()
    column_bytes = "|".join(frame.columns).encode("utf-8")
    digest = hashlib.sha256(hash_bytes + column_bytes).hexdigest()[:12]
    return f"dataset-{digest}"


def build_dataset_context(
    sales_data: pd.DataFrame,
    *,
    dataset_id: str,
    source_label: str,
    default_products: Sequence[str] | None = None,
    default_channels: Sequence[str] | None = None,
    default_start_date: Any = None,
    default_end_date: Any = None,
    previous_start_date: Any = None,
    previous_end_date: Any = None,
) -> dict[str, Any]:
    """Build non-sensitive metadata exposed to the agent, never raw sales rows."""
    frame = validate_sales_data(sales_data, allow_empty=True)
    if frame.empty:
        date_min = date_max = None
        products: list[str] = []
        channels: list[str] = []
        latest_30_days = None
    else:
        date_min_ts = frame["date"].min().normalize()
        date_max_ts = frame["date"].max().normalize()
        date_min = date_min_ts.date().isoformat()
        date_max = date_max_ts.date().isoformat()
        products = sorted(str(value) for value in frame["product_name"].unique())
        channels = sorted(str(value) for value in frame["channel"].unique())
        latest_start = date_max_ts - pd.Timedelta(days=29)
        previous_start_ts, previous_end_ts = previous_period_bounds(
            latest_start, date_max_ts
        )
        latest_30_days = {
            "current_start": latest_start.date().isoformat(),
            "current_end": date_max,
            "previous_start": previous_start_ts.date().isoformat(),
            "previous_end": previous_end_ts.date().isoformat(),
        }

    default_start = _iso_date(default_start_date)
    default_end = _iso_date(default_end_date)
    previous_start = _iso_date(previous_start_date)
    previous_end = _iso_date(previous_end_date)
    if previous_start is None and previous_end is None and default_start and default_end:
        computed_previous_start, computed_previous_end = previous_period_bounds(
            default_start, default_end
        )
        previous_start = computed_previous_start.date().isoformat()
        previous_end = computed_previous_end.date().isoformat()

    return {
        "dataset_id": dataset_id,
        "source_label": source_label,
        "row_count": int(len(frame)),
        "available_date_range": {"start_date": date_min, "end_date": date_max},
        "products": products,
        "channels": channels,
        "default_filter_scope": {
            "product_names": list(default_products) if default_products is not None else products,
            "channels": list(default_channels) if default_channels is not None else channels,
            "start_date": default_start,
            "end_date": default_end,
            "previous_start_date": previous_start,
            "previous_end_date": previous_end,
        },
        "latest_30_days": latest_30_days,
        "currency": dataset_currency(frame),
    }


def _compact_analysis_plan_for_model(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Keep model-facing planning fields while omitting rules duplicated in the system prompt."""
    task_plan = dict(plan.get("task_plan") or {})
    step_keys = (
        "step_id",
        "title",
        "kind",
        "tools",
        "metric",
        "dimension",
        "depends_on_anomaly",
        "required",
        "status",
        "completed_by",
        "reuse_status",
    )
    compact_steps = [
        {key: step.get(key) for key in step_keys if key in step}
        for step in task_plan.get("steps") or []
        if isinstance(step, Mapping)
    ]
    compact_task_plan = {
        key: task_plan.get(key)
        for key in (
            "mode",
            "objective",
            "detected_tasks",
            "task_context",
            "allowed_tools",
            "max_knowledge_calls",
            "max_tool_calls",
            "required_report_elements",
            "completion_rule",
        )
        if key in task_plan
    }
    compact_task_plan["steps"] = compact_steps
    return {
        key: plan.get(key)
        for key in (
            "detected_tasks",
            "primary_task",
            "recommended_tools",
            "report_structure_mode",
            "report_guidance",
        )
        if key in plan
    } | {"task_plan": compact_task_plan}


def load_agent_prompt(path: Path = AGENT_PROMPT_PATH) -> str:
    prompt_path = Path(path)
    try:
        prompt = prompt_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise AgentError(f"无法读取 Agent 提示词文件：{prompt_path}") from exc
    if not prompt:
        raise AgentError(f"Agent 提示词文件为空：{prompt_path}")
    return prompt


def _block_value(block: Any, name: str) -> Any:
    if isinstance(block, Mapping):
        return block.get(name)
    return getattr(block, name, None)


def _serialize_content_block(block: Any) -> dict[str, Any] | None:
    if hasattr(block, "model_dump"):
        try:
            dumped = block.model_dump(mode="json", exclude_none=True)
        except TypeError:
            dumped = block.model_dump(exclude_none=True)
        if isinstance(dumped, Mapping):
            return dict(dumped)
    if isinstance(block, Mapping):
        return dict(block)
    if isinstance(block, str):
        return {"type": "text", "text": block}

    block_type = _block_value(block, "type")
    if block_type in (None, "text"):
        text = _block_value(block, "text")
        if isinstance(text, str):
            return {"type": "text", "text": text}
    if block_type == "tool_use":
        tool_input = _block_value(block, "input")
        return {
            "type": "tool_use",
            "id": str(_block_value(block, "id")),
            "name": str(_block_value(block, "name")),
            "input": dict(tool_input) if isinstance(tool_input, Mapping) else {},
        }
    return None


def _serialize_assistant_content(content: Sequence[Any]) -> list[dict[str, Any]]:
    serialized = [
        block for block in (_serialize_content_block(item) for item in content) if block
    ]
    if not serialized:
        return [{"type": "text", "text": ""}]
    return serialized


def _extract_tool_uses(content: Sequence[Any]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for block in content:
        if _block_value(block, "type") != "tool_use":
            continue
        tool_input = _block_value(block, "input")
        requests.append(
            {
                "id": str(_block_value(block, "id")),
                "name": str(_block_value(block, "name") or ""),
                "arguments": dict(tool_input) if isinstance(tool_input, Mapping) else {},
                "input_valid": isinstance(tool_input, Mapping),
            }
        )
    return requests


def _extract_text(content: Sequence[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        block_type = _block_value(block, "type")
        text = _block_value(block, "text")
        if block_type in (None, "text") and isinstance(text, str):
            parts.append(text)
    answer = "\n".join(part.strip() for part in parts if part.strip()).strip()
    if not answer:
        raise AgentError("模型响应中没有可显示的文本内容。")
    return answer


def _bounded_history(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    max_messages: int = 8,
    max_chars_per_message: int = 2000,
) -> list[dict[str, str]]:
    if not history:
        return []
    result: list[dict[str, str]] = []
    for message in list(history)[-max_messages:]:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message].rstrip() + "…（历史内容已截断）"
        result.append({"role": role, "content": content})
    return result


def _sum_optional(values: Sequence[int | None]) -> int | None:
    if not values or any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _cache_key(tool_name: str, arguments: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        dict(arguments), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"{tool_name}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:20]}"


def _normalize_tool_arguments(
    tool_name: str,
    arguments: Mapping[str, Any],
    task_context: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(arguments))
    current_start = task_context.get("current_start")
    current_end = task_context.get("current_end")
    previous_start = task_context.get("previous_start")
    previous_end = task_context.get("previous_end")
    products = list(task_context.get("products") or [])
    channels = list(task_context.get("channels") or [])

    if tool_name in {"get_sales_overview", "get_product_ranking", "analyze_sales_trend"}:
        if normalized.get("start_date") is None and current_start:
            normalized["start_date"] = current_start
        if normalized.get("end_date") is None and current_end:
            normalized["end_date"] = current_end
    if tool_name in {"compare_sales_periods", "detect_sales_anomalies"}:
        if normalized.get("current_start") is None and current_start:
            normalized["current_start"] = current_start
        if normalized.get("current_end") is None and current_end:
            normalized["current_end"] = current_end
        current_scope_matches = (
            normalized.get("current_start") in {None, current_start}
            and normalized.get("current_end") in {None, current_end}
        )
        if (
            task_context.get("previous_period_explicit")
            and current_scope_matches
            and normalized.get("previous_start") is None
            and normalized.get("previous_end") is None
            and previous_start
            and previous_end
        ):
            normalized["previous_start"] = previous_start
            normalized["previous_end"] = previous_end

    if task_context.get("product_filter_explicit"):
        if tool_name == "search_product_knowledge":
            if not normalized.get("product_name") and not normalized.get("product_names") and len(products) == 1:
                normalized["product_name"] = products[0]
            elif not normalized.get("product_name") and not normalized.get("product_names") and products:
                normalized["product_names"] = products
        elif tool_name in {
            "get_sales_overview",
            "get_product_ranking",
            "compare_sales_periods",
            "analyze_sales_trend",
            "detect_sales_anomalies",
        } and not normalized.get("product_names") and products:
            normalized["product_names"] = products
    sales_tools = {
        "get_sales_overview",
        "get_product_ranking",
        "compare_sales_periods",
        "analyze_sales_trend",
        "detect_sales_anomalies",
    }
    if task_context.get("channel_filter_explicit") and channels and tool_name in sales_tools and not normalized.get("channels"):
        normalized["channels"] = channels
    if tool_name in sales_tools:
        if (
            not task_context.get("channel_filter_explicit")
            and normalized.get("channels") == channels
        ):
            normalized.pop("channels", None)
        if (
            not task_context.get("product_filter_explicit")
            and normalized.get("product_names") == products
        ):
            normalized.pop("product_names", None)
    return normalized


def _previous_call_payload(call: Any) -> dict[str, Any] | None:
    if isinstance(call, Mapping):
        tool_name = str(call.get("name") or call.get("tool_name") or "")
        arguments = call.get("arguments")
        result: Any = call.get("result")
        if result is None:
            raw = call.get("result_json")
            if isinstance(raw, str):
                try:
                    result = json.loads(raw)
                except json.JSONDecodeError:
                    result = None
        execution_status = str(call.get("execution_status") or "executed")
    else:
        tool_name = str(getattr(call, "name", "") or "")
        arguments = getattr(call, "arguments", None)
        result = getattr(call, "result", None)
        execution_status = str(getattr(call, "execution_status", "executed") or "executed")
    if not tool_name or not isinstance(arguments, Mapping) or not isinstance(result, Mapping):
        return None
    status = str(result.get("status") or "")
    if status not in {"ok", "no_data", "no_results"}:
        return None
    if execution_status in {"skipped", "denied"}:
        return None
    return {
        "name": tool_name,
        "arguments": dict(arguments),
        "result": copy.deepcopy(dict(result)),
        "execution_status": execution_status,
        "status": status,
    }


class AgentService:
    """Bounded single-agent tool loop bound to one in-memory sales dataset."""

    def __init__(
        self,
        sales_data: pd.DataFrame,
        *,
        dataset_id: str,
        dataset_context: Mapping[str, Any] | None = None,
        llm_service: LLMService | Any | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        previous_tool_calls: Sequence[Any] | None = None,
        prompt_path: Path = AGENT_PROMPT_PATH,
    ) -> None:
        if not dataset_id or not str(dataset_id).strip():
            raise AgentError("dataset_id 不能为空")
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds <= 0:
            raise AgentError("max_tool_rounds 必须是正整数")
        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or max_tool_calls <= 0:
            raise AgentError("max_tool_calls 必须是正整数")

        self.sales_data = validate_sales_data(sales_data, allow_empty=True).copy()
        self.dataset_id = str(dataset_id).strip()
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls
        self._previous_tool_calls = list(previous_tool_calls or [])
        self._tool_cache: dict[str, dict[str, Any]] = {}
        self._llm = llm_service or LLMService()
        self._system_prompt = load_agent_prompt(prompt_path)
        if dataset_context is None:
            self.dataset_context = build_dataset_context(
                self.sales_data,
                dataset_id=self.dataset_id,
                source_label="current_dataset",
            )
        else:
            if dataset_context.get("dataset_id") != self.dataset_id:
                raise AgentError("dataset_context.dataset_id 与当前绑定数据集不一致")
            self.dataset_context = dict(dataset_context)

    @staticmethod
    def _serialize_result(result: dict[str, Any]) -> str:
        return json.dumps(result, ensure_ascii=False, allow_nan=False)

    def _run_tool_once(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            return execute_sales_tool(tool_name, self.sales_data, arguments)
        except Exception as exc:
            return {
                "tool_name": tool_name,
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    def _execute_tool(
        self,
        request: dict[str, Any],
        round_index: int,
        *,
        normalized_arguments: dict[str, Any] | None = None,
    ) -> tuple[AgentToolCall, str, bool]:
        tool_name = str(request.get("name") or "")
        arguments = dict(normalized_arguments or request.get("arguments") or {})
        if not request.get("input_valid", True):
            result: dict[str, Any] = {
                "tool_name": tool_name,
                "status": "error",
                "error_type": "InvalidToolInput",
                "error": "工具参数必须是 JSON 对象",
            }
            retry_count = 0
        else:
            retry_count = 0
            result = self._run_tool_once(tool_name, arguments)
            error_type = str(result.get("error_type") or "")
            if result.get("status") == "error" and error_type in TRANSIENT_TOOL_ERROR_TYPES:
                retry_count = 1
                result = self._run_tool_once(tool_name, arguments)
        try:
            result_json = self._serialize_result(result)
        except Exception as exc:
            result = {
                "tool_name": tool_name,
                "status": "error",
                "error_type": "ToolResultSerializationError",
                "error": str(exc),
            }
            result_json = self._serialize_result(result)
        call = AgentToolCall(
            round_index=round_index,
            name=tool_name,
            arguments=arguments,
            result=result,
            execution_status="executed",
            cache_key=_cache_key(tool_name, arguments),
            retry_count=retry_count,
        )
        return call, result_json, result.get("status") == "error"

    def _skipped_result(self, tool_name: str, reason: str) -> dict[str, Any]:
        return {
            "tool_name": tool_name,
            "status": "skipped",
            "reason": reason,
            "warnings": [reason],
        }

    def _execute_tool_batch(
        self,
        tool_requests: Sequence[dict[str, Any]],
        round_index: int,
        *,
        task_plan: Mapping[str, Any],
        orchestration: dict[str, Any],
    ) -> list[tuple[str, AgentToolCall, str, bool]]:
        task_context = task_plan.get("task_context") or {}
        allowed_tools = set(task_plan.get("allowed_tools") or [])
        max_knowledge_calls = int(task_plan.get("max_knowledge_calls") or 0)
        orchestration["requested_calls"] += len(tool_requests)

        prepared: list[dict[str, Any] | None] = [None] * len(tool_requests)
        pending_by_key: dict[str, int] = {}
        pending: list[dict[str, Any]] = []
        for index, request in enumerate(tool_requests):
            tool_name = str(request.get("name") or "")
            original_arguments = request.get("arguments")
            arguments = dict(original_arguments) if isinstance(original_arguments, Mapping) else {}
            normalized = _normalize_tool_arguments(tool_name, arguments, task_context)
            request_id = str(request.get("id") or f"tool-{round_index}-{index}")
            key = _cache_key(tool_name, normalized)
            entry = {
                "index": index,
                "request": request,
                "request_id": request_id,
                "tool_name": tool_name,
                "arguments": normalized,
                "cache_key": key,
            }
            prepared[index] = entry
            if allowed_tools and tool_name not in allowed_tools:
                entry["skip"] = "当前执行计划未要求该查询"
                continue
            if key in self._tool_cache:
                entry["reuse_from"] = "cache"
                continue
            if key in pending_by_key:
                entry["duplicate_of"] = pending_by_key[key]
                continue
            if tool_name == "search_product_knowledge":
                if max_knowledge_calls <= 0:
                    entry["skip"] = "当前问题不需要商品背景知识检索"
                    continue
                if int(orchestration.get("knowledge_calls_started") or 0) >= max_knowledge_calls:
                    entry["skip"] = "已达到本任务知识检索预算"
                    continue
                orchestration["knowledge_calls_started"] = int(
                    orchestration.get("knowledge_calls_started") or 0
                ) + 1
            pending_by_key[key] = index
            pending.append(entry)

        effective_tool_budget = int(task_plan.get("max_tool_calls") or self.max_tool_calls)
        orchestration["max_tool_calls"] = effective_tool_budget
        remaining_budget = max(0, effective_tool_budget - int(orchestration["executed_calls"]))
        required_pending_tools = {
            tool
            for step in task_plan.get("steps") or []
            if step.get("required", True) and step.get("status") != "completed"
            for tool in step.get("tools") or []
        }
        prioritized_pending = sorted(
            pending,
            key=lambda entry: 0 if entry["tool_name"] in required_pending_tools else 1,
        )
        allowed_pending = prioritized_pending[:remaining_budget]
        over_budget = prioritized_pending[remaining_budget:]
        if over_budget:
            orchestration["budget_exhausted"] = True
        for entry in over_budget:
            entry["skip"] = "已达到本任务工具调用预算"

        if allowed_pending:
            if len(allowed_pending) > 1:
                orchestration["parallel_batches"] += 1
                with ThreadPoolExecutor(
                    max_workers=min(MAX_PARALLEL_TOOL_CALLS, len(allowed_pending))
                ) as executor:
                    future_map = {
                        executor.submit(
                            self._execute_tool,
                            entry["request"],
                            round_index,
                            normalized_arguments=entry["arguments"],
                        ): entry
                        for entry in allowed_pending
                    }
                    for future, entry in future_map.items():
                        call, result_json, is_error = future.result()
                        entry["call"] = call
                        entry["result_json"] = result_json
                        entry["is_error"] = is_error
            else:
                entry = allowed_pending[0]
                call, result_json, is_error = self._execute_tool(
                    entry["request"],
                    round_index,
                    normalized_arguments=entry["arguments"],
                )
                entry["call"] = call
                entry["result_json"] = result_json
                entry["is_error"] = is_error
            for entry in allowed_pending:
                call = entry["call"]
                self._tool_cache[entry["cache_key"]] = copy.deepcopy(call.result)
                orchestration["executed_calls"] += 1
                orchestration["retry_count"] += call.retry_count

        results: list[tuple[str, AgentToolCall, str, bool]] = []
        primary_calls = {
            entry["index"]: entry
            for entry in prepared
            if entry is not None and "call" in entry
        }
        for entry in prepared:
            assert entry is not None
            request_id = entry["request_id"]
            tool_name = entry["tool_name"]
            if "call" in entry:
                call = entry["call"]
                result_json = entry["result_json"]
                is_error = entry["is_error"]
            elif "duplicate_of" in entry:
                primary_index = entry["duplicate_of"]
                primary = primary_calls.get(primary_index)
                if primary is not None:
                    base = primary["call"]
                    call = AgentToolCall(
                        round_index=round_index,
                        name=tool_name,
                        arguments=entry["arguments"],
                        result=copy.deepcopy(base.result),
                        execution_status="reused",
                        cache_key=entry["cache_key"],
                    )
                    result_json = self._serialize_result(call.result)
                    is_error = call.result.get("status") == "error"
                    orchestration["reused_calls"] += 1
                else:
                    reason = "同一批次重复查询，但主查询未能执行"
                    result = self._skipped_result(tool_name, reason)
                    call = AgentToolCall(
                        round_index=round_index,
                        name=tool_name,
                        arguments=entry["arguments"],
                        result=result,
                        execution_status="skipped",
                        cache_key=entry["cache_key"],
                    )
                    result_json = self._serialize_result(result)
                    is_error = False
                    orchestration["skipped_calls"] += 1
            elif "reuse_from" in entry:
                cached = copy.deepcopy(self._tool_cache[entry["cache_key"]])
                call = AgentToolCall(
                    round_index=round_index,
                    name=tool_name,
                    arguments=entry["arguments"],
                    result=cached,
                    execution_status="reused",
                    cache_key=entry["cache_key"],
                )
                result_json = self._serialize_result(cached)
                is_error = cached.get("status") == "error"
                orchestration["reused_calls"] += 1
            else:
                reason = str(entry.get("skip") or "当前工具查询被跳过")
                result = self._skipped_result(tool_name, reason)
                call = AgentToolCall(
                    round_index=round_index,
                    name=tool_name,
                    arguments=entry["arguments"],
                    result=result,
                    execution_status="skipped",
                    cache_key=entry["cache_key"],
                )
                result_json = self._serialize_result(result)
                is_error = False
                orchestration["skipped_calls"] += 1
            results.append((request_id, call, result_json, is_error))
        return results

    def _seed_cache_from_previous(
        self,
        analysis_plan: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        task_plan = analysis_plan.get("task_plan") or {}
        task_context = task_plan.get("task_context") or {}
        if not task_context.get("reuse_previous_results"):
            return []
        allowed = set(task_plan.get("allowed_tools") or [])
        reused: list[dict[str, Any]] = []
        for previous in self._previous_tool_calls:
            payload = _previous_call_payload(previous)
            if payload is None:
                continue
            if allowed and payload["name"] not in allowed:
                continue
            normalized_arguments = _normalize_tool_arguments(
                payload["name"], payload["arguments"], task_context
            )
            key = _cache_key(payload["name"], normalized_arguments)
            self._tool_cache[key] = copy.deepcopy(payload["result"])
            reused.append(
                {
                    "name": payload["name"],
                    "arguments": normalized_arguments,
                    "result": copy.deepcopy(payload["result"]),
                    "execution_status": "reused",
                    "status": payload["status"],
                }
            )
        return reused

    def _build_result(
        self,
        *,
        answer: str,
        turns: Sequence[LLMMessageTurn],
        tool_calls: Sequence[AgentToolCall],
        knowledge_items: Mapping[str, dict[str, Any]],
        analysis_plan: Mapping[str, Any],
        question: str,
        started_at: float,
        tool_orchestration: Mapping[str, Any] | None = None,
        validation_tool_calls: Sequence[Any] | None = None,
    ) -> AgentRunResult:
        final_turn = turns[-1]
        return AgentRunResult(
            answer=answer,
            model=final_turn.model,
            input_tokens=_sum_optional([turn.input_tokens for turn in turns]),
            output_tokens=_sum_optional([turn.output_tokens for turn in turns]),
            elapsed_seconds=time.perf_counter() - started_at,
            api_elapsed_seconds=sum(turn.elapsed_seconds for turn in turns),
            llm_turns=len(turns),
            stop_reason=final_turn.stop_reason,
            dataset_id=self.dataset_id,
            tool_calls=tuple(tool_calls),
            knowledge_items=tuple(knowledge_items.values()),
            analysis_plan=dict(analysis_plan),
            report_structure=validate_report_structure(
                answer,
                tool_calls=validation_tool_calls if validation_tool_calls is not None else tool_calls,
                question=question,
            ),
            tool_orchestration=dict(tool_orchestration or {}),
        )

    def _request_model(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[Mapping[str, Any]] | None,
        max_tokens: int,
        on_text_delta: Callable[[str], None] | None,
        on_status: Callable[[str], None] | None,
    ) -> LLMMessageTurn:
        stream_method = getattr(self._llm, "stream_message", None)
        if on_text_delta is not None and callable(stream_method):
            status_sent = False

            def forward_delta(delta: str) -> None:
                nonlocal status_sent
                if on_status is not None and not status_sent:
                    on_status("正在生成回答")
                    status_sent = True
                on_text_delta(delta)

            return stream_method(
                messages,
                system_prompt=system_prompt,
                tools=tools,
                max_tokens=max_tokens,
                on_text_delta=forward_delta,
            )
        return self._llm.create_message(
            messages,
            system_prompt=system_prompt,
            tools=tools,
            max_tokens=max_tokens,
        )

    def run(
        self,
        question: str,
        *,
        conversation_history: Sequence[Mapping[str, Any]] | None = None,
        on_turn: Callable[[int, LLMMessageTurn], None] | None = None,
        on_tool_call: Callable[[AgentToolCall], None] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_text_reset: Callable[[], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> AgentRunResult:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AgentError("请输入要分析的商品经营问题。")

        analysis_plan = build_analysis_plan(
            cleaned_question,
            dataset_context=self.dataset_context,
            conversation_history=conversation_history,
            previous_tool_calls=self._previous_tool_calls,
        )
        if on_status is not None:
            on_status("正在识别问题类型与分析目标")
        reused_previous_results = self._seed_cache_from_previous(analysis_plan)
        validation_history = [
            payload
            for previous in self._previous_tool_calls
            if (payload := _previous_call_payload(previous)) is not None
        ]
        initial_plan_update = update_task_plan(
            analysis_plan.get("task_plan") or {},
            reused_previous_results,
        )
        analysis_plan["task_plan"] = initial_plan_update["task_plan"]
        analysis_plan["task_context"] = initial_plan_update["state"].get("task_context") or analysis_plan.get("task_context") or {}
        plan_state = initial_plan_update["state"]
        orchestration: dict[str, Any] = {
            "plan_mode": (analysis_plan.get("task_plan") or {}).get("mode"),
            "requested_calls": 0,
            "executed_calls": 0,
            "reused_calls": 0,
            "skipped_calls": 0,
            "parallel_batches": 0,
            "retry_count": 0,
            "knowledge_calls_started": 0,
            "previous_results_reused": len(reused_previous_results),
            "budget_exhausted": False,
            "max_tool_calls": self.max_tool_calls,
            "plan_completed": bool(plan_state.get("completed")),
        }
        if plan_state.get("completed"):
            orchestration["plan_completed_by_reuse"] = True

        user_payload_data: dict[str, Any] = {
            "user_question": cleaned_question,
            "analysis_plan": _compact_analysis_plan_for_model(analysis_plan),
            "initial_plan_state": {
                "completed_steps": plan_state.get("completed_steps", []),
                "pending_steps": plan_state.get("pending_steps", []),
                "ready_steps": plan_state.get("ready_steps", []),
                "completed": plan_state.get("completed"),
                "task_context": plan_state.get("task_context"),
            },
            "dataset_context": self.dataset_context,
        }
        if reused_previous_results:
            user_payload_data["reused_query_results"] = [
                {
                    "tool": item["name"],
                    "arguments": item["arguments"],
                    "status": item["status"],
                    "result": item["result"],
                }
                for item in reused_previous_results[:6]
            ]
        user_payload = json.dumps(user_payload_data, ensure_ascii=False, indent=2)
        messages: list[dict[str, Any]] = _bounded_history(conversation_history)
        messages.append({"role": "user", "content": user_payload})
        turns: list[LLMMessageTurn] = []
        tool_calls: list[AgentToolCall] = []
        knowledge_items: dict[str, dict[str, Any]] = {}
        started_at = time.perf_counter()

        def pending_steps_without_attempt() -> list[str]:
            step_by_id = {
                str(step.get("step_id")): step
                for step in (analysis_plan.get("task_plan") or {}).get("steps", [])
            }
            missing: list[str] = []
            for step_id in plan_state.get("pending_steps") or []:
                step = step_by_id.get(str(step_id)) or {}
                step_tools = set(step.get("tools") or [])
                if not step_tools:
                    continue
                attempted = False
                for call in tool_calls:
                    if call.name not in step_tools or call.execution_status in {"skipped", "denied"}:
                        continue
                    result = call.result
                    if result.get("status") == "error":
                        attempted = True
                        break
                    required_metric = step.get("metric")
                    actual_metric = str(result.get("metric") or call.arguments.get("metric") or "")
                    if required_metric and actual_metric != str(required_metric):
                        continue
                    required_dimension = step.get("dimension")
                    actual_dimension = str(result.get("dimension") or call.arguments.get("dimension") or "")
                    if required_dimension and actual_dimension != str(required_dimension):
                        continue
                    attempted = True
                    break
                if not attempted:
                    missing.append(str(step_id))
            return missing

        def finalize_answer(final_turn: LLMMessageTurn) -> AgentRunResult:
            raw_answer = _extract_text(final_turn.content)
            answer = sanitize_report_answer(raw_answer)
            answer = remove_untraceable_numeric_claims(
                answer,
                tool_calls=[*validation_history, *tool_calls],
                question=cleaned_question,
            )
            answer = sanitize_report_answer(answer)
            if not answer:
                raise AgentError("最终回答在移除内部调试信息或不可追溯数字后为空，请重试。")
            if answer != raw_answer:
                if on_text_reset is not None:
                    on_text_reset()
                if on_text_delta is not None:
                    on_text_delta(answer)
            final_orchestration = {
                **orchestration,
                "plan_completed": bool(plan_state.get("completed")),
                "completed_steps": list(plan_state.get("completed_steps") or []),
                "pending_steps": list(plan_state.get("pending_steps") or []),
                "cache_entries": len(self._tool_cache),
            }
            return self._build_result(
                answer=answer,
                turns=turns,
                tool_calls=tool_calls,
                knowledge_items=knowledge_items,
                analysis_plan=analysis_plan,
                question=cleaned_question,
                started_at=started_at,
                tool_orchestration=final_orchestration,
                validation_tool_calls=[*validation_history, *tool_calls],
            )

        def quality_repair_reasons(candidate: str) -> list[str]:
            reasons: list[str] = []
            if re.search(r"DSML|</?(?:tool_calls?|invoke|parameter)\b", candidate, re.IGNORECASE):
                reasons.append("回答包含未渲染的工具调用 XML/DSML 标记")
            validation_calls = [*validation_history, *tool_calls]
            quality = validate_report_structure(
                candidate,
                tool_calls=validation_calls,
                question=cleaned_question,
            )
            if not quality["checks"]["internal_information"]["passed"]:
                reasons.append("回答仍包含内部工具、路径、检索或运行信息")
            numeric_check = quality["checks"]["numeric_traceability"]
            successful_sales = []
            for call in validation_calls:
                if isinstance(call, Mapping):
                    name = str(call.get("name") or call.get("tool_name") or "")
                    result = call.get("result")
                    if not isinstance(result, Mapping):
                        result = {}
                    status = str(call.get("status") or result.get("status") or "")
                    execution_status = str(call.get("execution_status") or "executed")
                else:
                    name = str(getattr(call, "name", "") or "")
                    result = call.result if isinstance(getattr(call, "result", None), Mapping) else {}
                    status = str(result.get("status") or "")
                    execution_status = str(getattr(call, "execution_status", "executed"))
                if name == "search_product_knowledge":
                    continue
                if execution_status in {"skipped", "denied"} or status not in {"ok", "no_data", "no_results"}:
                    continue
                if name != "search_product_knowledge":
                    successful_sales.append(name)
            missing_phrase = re.compile(
                r"未能取回|未能取得|无法取得|未取得|未返回|未单独返回|无法给出|未获取|"
                r"没有取到|没有包含|未形成.{0,8}可引用|没有可引用|没有按.{0,8}拆分|"
                r"未按.{0,8}拆分|未拆到"
            )
            sales_terms = re.compile(
                r"销售|经营|商品|渠道|指标|排名|周期|数据|结果|GMV|销量|订单|CTR|CVR|AOV|ROAS",
                re.IGNORECASE,
            )
            false_missing = any(
                missing_phrase.search(sentence) and sales_terms.search(sentence)
                for sentence in re.split(r"[。；;\n]", candidate)
                if sentence.strip()
            )
            if successful_sales and false_missing:
                reasons.append("已有成功工具结果，但回答错误声称销售数据或分析结果未取得")
            if successful_sales and numeric_check.get("token_count", 0) == 0:
                reasons.append("工具已返回经营数值，但回答没有引用任何可核对的经营数字")
            return reasons

        def quality_checked_final(initial_turn: LLMMessageTurn) -> AgentRunResult:
            turn = initial_turn
            for attempt in range(3):
                raw_answer = _extract_text(turn.content)
                candidate = sanitize_report_answer(raw_answer)
                candidate = remove_untraceable_numeric_claims(
                    candidate,
                    tool_calls=[*validation_history, *tool_calls],
                    question=cleaned_question,
                )
                reasons = quality_repair_reasons(candidate)
                if not reasons or attempt >= 2:
                    return finalize_answer(turn)
                if on_text_reset is not None:
                    on_text_reset()
                messages.append(
                    {
                        "role": "assistant",
                        "content": _serialize_assistant_content(turn.content),
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "final_answer_repair_required": True,
                                "issues": reasons,
                                "instruction": "请基于已经返回的工具结果重新组织最终中文回答。不得输出工具调用 XML，不得声称成功的工具结果未返回；不要调用工具，不得暴露内部执行信息。",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                turn = self._request_model(
                    messages,
                    system_prompt=(
                        self._system_prompt
                        + "\n\n最终答案修正：已有工具结果真实可用。请直接综合工具结果回答，禁止输出 XML 或调试信息。"
                    ),
                    tools=None,
                    max_tokens=DEFAULT_AGENT_MAX_TOKENS,
                    on_text_delta=on_text_delta,
                    on_status=on_status,
                )
                turns.append(turn)
                if on_turn is not None:
                    on_turn(len(turns), turn)
                if _extract_tool_uses(turn.content):
                    raise AgentError("最终答案修正轮仍请求调用工具")
                if turn.stop_reason == "max_tokens":
                    raise AgentError(
                        "模型回答达到输出 Token 上限，内容可能被截断，请重试或缩小问题范围。"
                    )
            return finalize_answer(turn)

        last_plan_update: dict[str, Any] | None = None
        for round_index in range(1, self.max_tool_rounds + 1):
            budget_remaining = self.max_tool_calls - int(orchestration["executed_calls"])
            plan_mode = (analysis_plan.get("task_plan") or {}).get("mode")
            tools_enabled = (
                not bool(plan_state.get("completed"))
                and budget_remaining > 0
                and plan_mode != "clarification"
            )
            offer_tools = plan_mode != "clarification"
            system_prompt = self._system_prompt
            if last_plan_update is not None:
                system_prompt += (
                    "\n\n最近一次执行计划更新（内部状态，不是经营事实，不要向用户复述）：\n"
                    + json.dumps(last_plan_update, ensure_ascii=False)
                )
            if not tools_enabled:
                if plan_state.get("completed"):
                    system_prompt += (
                        "\n\n执行计划已完成，已有查询结果足以回答。请直接生成最终回答，"
                        "不要请求更多工具；不得在用户正文暴露内部执行信息。"
                    )
                else:
                    system_prompt += (
                        "\n\n工具预算已用完或当前条件无法执行工具。请仅基于已有工具结果和明确的数据边界回答，"
                        "不得编造缺失数据。"
                    )
            turn = self._request_model(
                messages,
                system_prompt=system_prompt,
                tools=TOOL_DEFINITIONS if offer_tools else None,
                max_tokens=DEFAULT_AGENT_MAX_TOKENS,
                on_text_delta=on_text_delta,
                on_status=on_status,
            )
            turns.append(turn)
            if on_turn is not None:
                on_turn(len(turns), turn)
            tool_requests = _extract_tool_uses(turn.content)
            if not tool_requests:
                if turn.stop_reason == "max_tokens":
                    raise AgentError(
                        "模型回答达到输出 Token 上限，内容可能被截断，请重试或缩小问题范围。"
                    )
                missing_steps = pending_steps_without_attempt() if tools_enabled else []
                if missing_steps and round_index < self.max_tool_rounds:
                    if on_text_reset is not None:
                        on_text_reset()
                    messages.append(
                        {
                            "role": "assistant",
                            "content": _serialize_assistant_content(turn.content),
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "plan_repair_required": True,
                                    "message": "当前仍有尚未尝试的必要分析步骤，请按 task_plan.allowed_tools 调用工具补齐后再回答。",
                                    "pending_steps": missing_steps,
                                    "allowed_tools": (analysis_plan.get("task_plan") or {}).get("allowed_tools") or [],
                                    "task_context": (analysis_plan.get("task_plan") or {}).get("task_context") or {},
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue
                return quality_checked_final(turn)
            if not tools_enabled:
                orchestration["requested_calls"] += len(tool_requests)
                if on_text_reset is not None:
                    on_text_reset()
                messages.append(
                    {
                        "role": "assistant",
                        "content": _serialize_assistant_content(turn.content),
                    }
                )
                skipped_blocks: list[dict[str, Any]] = []
                for index, request in enumerate(tool_requests):
                    name = str(request.get("name") or "")
                    reason = (
                        "执行计划已完成，不需要继续调用工具"
                        if plan_state.get("completed")
                        else "工具预算已用完或当前条件不可执行工具"
                    )
                    result = self._skipped_result(name, reason)
                    call = AgentToolCall(
                        round_index=round_index,
                        name=name,
                        arguments=dict(request.get("arguments") or {}),
                        result=result,
                        execution_status="skipped",
                    )
                    tool_calls.append(call)
                    orchestration["skipped_calls"] += 1
                    if on_tool_call is not None:
                        on_tool_call(call)
                    skipped_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": str(request.get("id") or f"skipped-{index}"),
                            "content": self._serialize_result(result),
                            "is_error": False,
                        }
                    )
                last_plan_update = {
                    "tool_execution_disabled": True,
                    "message": "上述请求未执行。请直接综合之前已经成功返回的工具结果生成最终回答。",
                }
                messages.append({"role": "user", "content": skipped_blocks})
                continue

            if on_text_reset is not None:
                on_text_reset()
            messages.append(
                {
                    "role": "assistant",
                    "content": _serialize_assistant_content(turn.content),
                }
            )

            allowed_tools = set((analysis_plan.get("task_plan") or {}).get("allowed_tools") or [])
            for request in tool_requests:
                if on_status is None:
                    continue
                name = str(request.get("name") or "")
                if allowed_tools and name not in allowed_tools:
                    continue
                if name == "search_product_knowledge":
                    on_status("正在检索商品知识")
                elif name in {
                    "get_sales_overview",
                    "get_product_ranking",
                    "compare_sales_periods",
                    "analyze_sales_trend",
                    "detect_sales_anomalies",
                }:
                    on_status("正在执行销售分析")
                else:
                    on_status("正在调用分析工具")
                specific_status = TOOL_STATUS_MESSAGES.get(name)
                if specific_status is not None:
                    on_status(specific_status)

            batch_results = self._execute_tool_batch(
                tool_requests,
                round_index,
                task_plan=analysis_plan.get("task_plan") or {},
                orchestration=orchestration,
            )
            tool_result_blocks: list[dict[str, Any]] = []
            for request_id, call, result_json, is_error in batch_results:
                tool_calls.append(call)
                if on_tool_call is not None:
                    on_tool_call(call)
                if call.name == "search_product_knowledge" and call.result.get("status") == "ok":
                    for item in call.result.get("items", []):
                        document_id = str(item.get("document_id", ""))
                        if document_id:
                            knowledge_items.setdefault(document_id, item)
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": request_id,
                        "content": result_json,
                        "is_error": is_error,
                    }
                )

            plan_update = update_task_plan(
                analysis_plan.get("task_plan") or {},
                [*reused_previous_results, *tool_calls],
            )
            analysis_plan["task_plan"] = plan_update["task_plan"]
            analysis_plan["task_context"] = plan_update["state"].get("task_context") or analysis_plan.get("task_context") or {}
            plan_state = plan_update["state"]
            orchestration["plan_completed"] = bool(plan_state.get("completed"))
            last_plan_update = {
                "plan_update": plan_state,
                "orchestration_budget": {
                    "executed_calls": orchestration["executed_calls"],
                    "max_tool_calls": self.max_tool_calls,
                    "reused_calls": orchestration["reused_calls"],
                    "skipped_calls": orchestration["skipped_calls"],
                },
            }
            messages.append({"role": "user", "content": tool_result_blocks})

        final_turn = self._request_model(
            messages,
            system_prompt=(
                self._system_prompt
                + "\n\n工具调用轮次已达到上限。请只根据已有工具结果直接给出最终回答，不要请求更多工具，"
                "不得暴露内部工具或调试信息。"
            ),
            tools=None,
            max_tokens=DEFAULT_AGENT_MAX_TOKENS,
            on_text_delta=on_text_delta,
            on_status=on_status,
        )
        turns.append(final_turn)
        if on_turn is not None:
            on_turn(len(turns), final_turn)
        if _extract_tool_uses(final_turn.content):
            raise AgentError("模型在工具轮次上限后仍请求调用工具")
        if final_turn.stop_reason == "max_tokens":
            raise AgentError(
                "模型回答达到输出 Token 上限，内容可能被截断，请重试或缩小问题范围。"
            )
        return quality_checked_final(final_turn)

