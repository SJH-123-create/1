from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anthropic import Anthropic

from config import ANALYST_PROMPT_PATH


REQUIRED_LLM_ENV_VARS = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL",
)
DEFAULT_MAX_TOKENS = 1800


class LLMError(RuntimeError):
    """Base error for model configuration and invocation failures."""


class LLMConfigurationError(LLMError):
    """Raised when required model environment variables are missing."""


class LLMServiceError(LLMError):
    """Raised when the model request or response handling fails."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    auth_token: str = field(repr=False)
    model: str

    @classmethod
    def from_env(cls) -> "LLMConfig":
        values = {
            name: os.getenv(name, "").strip()
            for name in REQUIRED_LLM_ENV_VARS
        }
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise LLMConfigurationError(
                "缺少大模型 API 配置，请在本地 .env 中设置："
                + "、".join(missing)
            )

        return cls(
            base_url=values["ANTHROPIC_BASE_URL"],
            auth_token=values["ANTHROPIC_AUTH_TOKEN"],
            model=values["ANTHROPIC_MODEL"],
        )


@dataclass(frozen=True)
class LLMCallResult:
    answer: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    elapsed_seconds: float


@dataclass(frozen=True)
class LLMMessageTurn:
    content: tuple[Any, ...]
    stop_reason: str | None
    model: str
    input_tokens: int | None
    output_tokens: int | None
    elapsed_seconds: float


def _redact_secret(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


def _get_value(source: Any, name: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(name)
    return getattr(source, name, None)


def _token_count(usage: Any, name: str) -> int | None:
    value = _get_value(usage, name)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_stream_text_delta(event: Any) -> str | None:
    """Return only visible text deltas; tool JSON and thinking deltas are ignored."""
    if _get_value(event, "type") != "content_block_delta":
        return None
    delta = _get_value(event, "delta")
    if _get_value(delta, "type") != "text_delta":
        return None
    text = _get_value(delta, "text")
    return text if isinstance(text, str) and text else None


def _message_turn_from_response(
    response: Any,
    *,
    elapsed_seconds: float,
    fallback_model: str,
) -> LLMMessageTurn:
    raw_content = _get_value(response, "content")
    if raw_content is None:
        content_blocks: tuple[Any, ...] = ()
    elif isinstance(raw_content, (list, tuple)):
        content_blocks = tuple(raw_content)
    else:
        content_blocks = (raw_content,)
    usage = _get_value(response, "usage")
    response_model = _get_value(response, "model")
    stop_reason = _get_value(response, "stop_reason")
    return LLMMessageTurn(
        content=content_blocks,
        stop_reason=str(stop_reason) if stop_reason is not None else None,
        model=str(response_model or fallback_model),
        input_tokens=_token_count(usage, "input_tokens"),
        output_tokens=_token_count(usage, "output_tokens"),
        elapsed_seconds=elapsed_seconds,
    )


def _extract_answer(content: Any) -> str:
    blocks = content if isinstance(content, (list, tuple)) else [content]
    text_parts: list[str] = []

    for block in blocks:
        if isinstance(block, str):
            text_parts.append(block)
            continue

        block_type = _get_value(block, "type")
        text = _get_value(block, "text")
        if block_type in (None, "text") and isinstance(text, str):
            text_parts.append(text)

    answer = "\n".join(part.strip() for part in text_parts if part.strip()).strip()
    if not answer:
        raise LLMServiceError("模型响应中没有可显示的文本内容。")
    return answer


def load_analyst_prompt(path: Path = ANALYST_PROMPT_PATH) -> str:
    prompt_path = Path(path)
    try:
        prompt = prompt_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise LLMServiceError(f"无法读取分析提示词文件：{prompt_path}") from exc

    if not prompt:
        raise LLMServiceError(f"分析提示词文件为空：{prompt_path}")
    return prompt


class LLMService:
    def __init__(
        self,
        config: LLMConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        if client is not None:
            self._client = client
            return

        try:
            self._client = Anthropic(
                api_key=self.config.auth_token,
                base_url=self.config.base_url,
            )
        except Exception as exc:
            detail = _redact_secret(str(exc), self.config.auth_token)
            raise LLMServiceError(
                "初始化 Anthropic 客户端失败"
                f"（异常类型：{type(exc).__name__}）：{detail}"
            ) from exc

    def create_message(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMMessageTurn:
        request_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [dict(message) for message in messages],
        }
        if tools is not None:
            request_kwargs["tools"] = [dict(tool) for tool in tools]

        started_at = time.perf_counter()
        try:
            response = self._client.messages.create(**request_kwargs)
        except Exception as exc:
            elapsed_seconds = time.perf_counter() - started_at
            status_code = getattr(exc, "status_code", None)
            status_text = f"HTTP {status_code}；" if status_code is not None else ""
            detail = _redact_secret(str(exc), self.config.auth_token)
            raise LLMServiceError(
                "大模型 API 调用失败"
                f"（{status_text}异常类型：{type(exc).__name__}，"
                f"耗时：{elapsed_seconds:.2f} 秒）：{detail}"
            ) from exc

        elapsed_seconds = time.perf_counter() - started_at
        raw_content = _get_value(response, "content")
        if raw_content is None:
            content_blocks: tuple[Any, ...] = ()
        elif isinstance(raw_content, (list, tuple)):
            content_blocks = tuple(raw_content)
        else:
            content_blocks = (raw_content,)
        usage = _get_value(response, "usage")
        response_model = _get_value(response, "model")
        stop_reason = _get_value(response, "stop_reason")
        return LLMMessageTurn(
            content=content_blocks,
            stop_reason=str(stop_reason) if stop_reason is not None else None,
            model=str(response_model or self.config.model),
            input_tokens=_token_count(usage, "input_tokens"),
            output_tokens=_token_count(usage, "output_tokens"),
            elapsed_seconds=elapsed_seconds,
        )

    def stream_message(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMMessageTurn:
        """Stream one model turn while retaining the non-streaming create_message API.

        Only visible text deltas are forwarded. tool_use/input_json_delta and thinking
        blocks are consumed by the SDK stream and returned in the final turn without
        being rendered as answer text by callers.
        """
        request_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [dict(message) for message in messages],
        }
        if tools is not None:
            request_kwargs["tools"] = [dict(tool) for tool in tools]

        started_at = time.perf_counter()
        try:
            stream_manager = self._client.messages.stream(**request_kwargs)
            with stream_manager as event_stream:
                for event in event_stream:
                    text_delta = _extract_stream_text_delta(event)
                    if text_delta is not None and on_text_delta is not None:
                        on_text_delta(text_delta)
                if not hasattr(event_stream, "get_final_message"):
                    raise LLMServiceError("流式响应未提供最终消息对象。")
                response = event_stream.get_final_message()
        except Exception as exc:
            elapsed_seconds = time.perf_counter() - started_at
            status_code = getattr(exc, "status_code", None)
            status_text = f"HTTP {status_code}；" if status_code is not None else ""
            detail = _redact_secret(str(exc), self.config.auth_token)
            raise LLMServiceError(
                "大模型流式 API 调用失败"
                f"（{status_text}异常类型：{type(exc).__name__}，"
                f"耗时：{elapsed_seconds:.2f} 秒）：{detail}"
            ) from exc

        elapsed_seconds = time.perf_counter() - started_at
        if response is None:
            raise LLMServiceError("流式响应已结束，但未收到最终消息。")
        return _message_turn_from_response(
            response,
            elapsed_seconds=elapsed_seconds,
            fallback_model=self.config.model,
        )

    def analyze_business(
        self,
        question: str,
        statistics: Mapping[str, Any],
        knowledge_context: Sequence[Mapping[str, Any]] | None = None,
        *,
        prompt_path: Path = ANALYST_PROMPT_PATH,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMCallResult:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("请输入要分析的商品经营问题。")

        system_prompt = load_analyst_prompt(prompt_path)
        request_payload = json.dumps(
            {
                "user_question": cleaned_question,
                "business_statistics": statistics,
                "product_knowledge": [
                    dict(item) for item in (knowledge_context or [])
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        turn = self.create_message(
            [{"role": "user", "content": request_payload}],
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )
        return LLMCallResult(
            answer=_extract_answer(turn.content),
            model=turn.model,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            elapsed_seconds=turn.elapsed_seconds,
        )
