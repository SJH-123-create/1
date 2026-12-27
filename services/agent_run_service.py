from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from services.agent_service import (
    DEFAULT_MAX_TOOL_CALLS,
    AgentService,
    AgentToolCall,
    build_dataset_context,
)
from services.llm_service import LLMMessageTurn
from services.logging_service import log_event, redact_sensitive_text
from services.persistence_service import AppRepository


MAX_RESULT_JSON_CHARS = 40_000
DEFAULT_SESSION_HISTORY_LIMIT = 8


@dataclass(frozen=True)
class AgentRunOutcome:
    run_id: str
    session_id: str
    dataset_id: str
    result: Any


def _redact_sensitive(text: str) -> str:
    return redact_sensitive_text(text)


def summarize_turn_content(turn: LLMMessageTurn) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for block in turn.content:
        if isinstance(block, Mapping):
            block_type = block.get("type")
            if block_type == "tool_use":
                summary.append(
                    {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                    }
                )
            elif block_type in (None, "text"):
                summary.append(
                    {"type": "text", "chars": len(str(block.get("text", "")))}
                )
            else:
                summary.append({"type": str(block_type)})
        else:
            block_type = getattr(block, "type", None)
            if block_type == "tool_use":
                summary.append(
                    {
                        "type": "tool_use",
                        "id": getattr(block, "id", None),
                        "name": getattr(block, "name", None),
                    }
                )
            elif block_type in (None, "text"):
                summary.append(
                    {"type": "text", "chars": len(str(getattr(block, "text", "")))}
                )
            else:
                summary.append({"type": str(block_type)})
    return summary


def summarize_tool_result(result: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in (
        "tool_name",
        "status",
        "row_count",
        "period",
        "previous_period",
        "filters",
        "warnings",
        "error_type",
        "error",
        "query",
        "metrics",
        "summary",
        "total_products",
        "total_rows",
        "previous_row_count",
        "total_anomalies",
        "retrieval_strategy",
        "supported_product_scope",
        "dimension",
        "metric",
        "currency",
    ):
        if key in result:
            summary[key] = result[key]
    if isinstance(result.get("rows"), list):
        summary["rows_preview"] = result["rows"][:3]
        summary["rows_count"] = len(result["rows"])
    if isinstance(result.get("items"), list):
        summary["items_preview"] = [
            {
                key: item.get(key)
                for key in (
                    "document_id",
                    "product_id",
                    "brand",
                    "title",
                    "product_name",
                    "knowledge_type",
                    "source_name",
                    "source_url",
                    "verification_status",
                    "similarity",
                    "retrieval_score",
                )
            }
            for item in result["items"][:3]
            if isinstance(item, Mapping)
        ]
        summary["items_count"] = len(result["items"])
    return summary


def serialize_tool_result_for_storage(result: Mapping[str, Any]) -> str:
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if len(text) <= MAX_RESULT_JSON_CHARS:
        return text
    return json.dumps(
        {
            "truncated": True,
            "original_chars": len(text),
            "preview": text[:MAX_RESULT_JSON_CHARS],
        },
        ensure_ascii=False,
    )


class AgentRunService:
    """Persist conversation messages and Agent tool trajectories around AgentService."""

    def __init__(
        self,
        repository: AppRepository,
        *,
        agent_factory: Any | None = None,
        max_tool_rounds: int = 4,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        history_limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
    ) -> None:
        self.repository = repository
        self.agent_factory = agent_factory
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls
        self.history_limit = history_limit

    def _load_previous_tool_calls(
        self,
        user_id: int,
        session_id: str,
        dataset_id: str,
    ) -> list[dict[str, Any]]:
        """Load valid tool results from the latest completed run in this session."""
        try:
            runs = self.repository.list_agent_runs(
                user_id, session_id=session_id, dataset_id=dataset_id, limit=4
            )
        except Exception:
            return []
        for run in runs:
            if run.get("status") != "completed" or run.get("dataset_id") != dataset_id:
                continue
            try:
                detail = self.repository.get_agent_run(user_id, run["run_id"])
            except Exception:
                continue
            previous: list[dict[str, Any]] = []
            for call in detail.get("tool_calls") or []:
                raw = call.get("result_json")
                if not isinstance(raw, str):
                    continue
                try:
                    result = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(result, dict) or result.get("status") not in {"ok", "no_data", "no_results"}:
                    continue
                previous.append(
                    {
                        "tool_name": call.get("tool_name"),
                        "arguments": call.get("arguments") or {},
                        "result": result,
                        "execution_status": "reused",
                    }
                )
            return previous
        return []

    def run_question(
        self,
        user_id: int,
        session_id: str,
        question: str,
        *,
        dataset_context: Mapping[str, Any] | None = None,
        agent_service: Any | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_text_reset: Callable[[], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> AgentRunOutcome:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("请输入要分析的商品经营问题。")
        session = self.repository.get_session(user_id, session_id)
        dataset_id = session["dataset_id"]
        dataset = self.repository.get_dataset(user_id, dataset_id)
        sales_data = self.repository.load_dataset_dataframe(user_id, dataset_id)
        context = (
            dict(dataset_context)
            if dataset_context is not None
            else build_dataset_context(
                sales_data,
                dataset_id=dataset_id,
                source_label=dataset["name"],
            )
        )
        if context.get("dataset_id") != dataset_id:
            raise ValueError("dataset_context.dataset_id 与会话绑定数据集不一致")

        history = self.repository.get_recent_messages(
            user_id, session_id, limit=self.history_limit
        )
        previous_tool_calls = self._load_previous_tool_calls(
            user_id, session_id, dataset_id
        )
        run_id = self.repository.start_agent_run(
            user_id, session_id, dataset_id, cleaned_question
        )
        log_event(
            "agent_run_started",
            trace_id=run_id,
            user_id=user_id,
            session_id=session_id,
            dataset_id=dataset_id,
            question_chars=len(cleaned_question),
        )
        if on_status is not None:
            on_status("正在理解问题")
        self.repository.add_message(user_id, session_id, "user", cleaned_question)

        def on_turn(turn_index: int, turn: LLMMessageTurn) -> None:
            self.repository.add_agent_turn(
                run_id,
                user_id,
                turn_index=turn_index,
                model=turn.model,
                input_tokens=turn.input_tokens,
                output_tokens=turn.output_tokens,
                elapsed_seconds=turn.elapsed_seconds,
                stop_reason=turn.stop_reason,
                content_summary=summarize_turn_content(turn),
            )

        def on_tool_call(call: AgentToolCall) -> None:
            status = str(call.result.get("status", "unknown"))
            error_type = call.result.get("error_type")
            error_text = call.result.get("error")
            error_message = (
                _redact_sensitive(f"{error_type}: {error_text}".strip(": "))
                if error_type or error_text
                else None
            )
            result_summary = summarize_tool_result(call.result)
            result_summary["execution_status"] = call.execution_status
            result_summary["retry_count"] = call.retry_count
            self.repository.add_agent_tool_call(
                run_id,
                user_id,
                round_index=call.round_index,
                tool_name=call.name,
                arguments=call.arguments,
                status=status,
                result_summary=result_summary,
                result_json=serialize_tool_result_for_storage(call.result),
                error_message=error_message,
            )
            log_event(
                "agent_tool_call",
                trace_id=run_id,
                tool_name=call.name,
                status=status,
                execution_status=call.execution_status,
                retry_count=call.retry_count,
                round_index=call.round_index,
            )

        try:
            factory = self.agent_factory or AgentService
            bound_agent = agent_service or factory(
                sales_data,
                dataset_id=dataset_id,
                dataset_context=context,
                max_tool_rounds=self.max_tool_rounds,
                max_tool_calls=self.max_tool_calls,
                previous_tool_calls=previous_tool_calls,
            )
            result = bound_agent.run(
                cleaned_question,
                conversation_history=history,
                on_turn=on_turn,
                on_tool_call=on_tool_call,
                on_text_delta=on_text_delta,
                on_text_reset=on_text_reset,
                on_status=on_status,
            )
        except Exception as exc:
            safe_error = _redact_sensitive(f"{type(exc).__name__}: {exc}")
            log_event(
                "agent_run_failed",
                level=logging.ERROR,
                trace_id=run_id,
                error_type=type(exc).__name__,
                error=safe_error[:500],
            )
            try:
                self.repository.finish_agent_run(
                    run_id,
                    user_id,
                    status="failed",
                    error_message=safe_error[:4000],
                )
            except Exception:
                pass
            raise

        self.repository.finish_agent_run(
            run_id, user_id, status="completed", result=result
        )
        log_event(
            "agent_run_completed",
            trace_id=run_id,
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            elapsed_seconds=round(float(result.elapsed_seconds), 3),
            llm_turns=result.llm_turns,
            tool_call_count=len(result.tool_calls),
            status="completed",
        )
        self.repository.add_message(user_id, session_id, "assistant", result.answer)
        return AgentRunOutcome(
            run_id=run_id,
            session_id=session_id,
            dataset_id=dataset_id,
            result=result,
        )