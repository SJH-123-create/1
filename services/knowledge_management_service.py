from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import json
import os
import re
from typing import Any

from jsonschema import Draft202012Validator

from services.chroma_service import (
    CHROMA_COLLECTION_NAME,
    DEFAULT_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    sync_knowledge_documents_to_chroma,
)
from services.product_knowledge_service import (
    ALLOWED_KNOWLEDGE_TYPES,
    DEFAULT_CHROMA_DB_PATH,
    DEFAULT_EMBEDDING_CACHE_DIR,
    DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_SCHEMA_PATH = (
    PROJECT_ROOT
    / "knowledge_base"
    / "product_background"
    / "schema"
    / "background_knowledge.schema.json"
)
VERIFICATION_STATUSES = (
    "verified_public_source",
    "research_supported_recommendation",
    "editorial_recommendation",
    "pending_product_verification",
    "insufficient_evidence",
)
VERIFICATION_STATUS_LABELS = {
    "verified_public_source": "已验证公开来源",
    "research_supported_recommendation": "研究支持建议",
    "editorial_recommendation": "内部运营建议",
    "pending_product_verification": "商品信息待核实",
    "insufficient_evidence": "证据不足",
}
DATE_PATTERN = re.compile(r"^[0-9]{4}(?:-[0-9]{2}-[0-9]{2})?$")
RETRIEVED_DATE_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class KnowledgeManagementError(ValueError):
    """Raised when a product-knowledge maintenance operation is invalid."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@lru_cache(maxsize=4)
def _json_schema(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_knowledge_record(
    record: dict[str, Any],
    *,
    schema_path: Path | str = DEFAULT_KNOWLEDGE_SCHEMA_PATH,
) -> dict[str, Any]:
    """Validate one knowledge document against the checked-in schema and source rules."""
    if not isinstance(record, dict):
        raise KnowledgeManagementError("知识文档必须是 JSON 对象。")

    schema = _json_schema(schema_path)
    errors = sorted(
        Draft202012Validator(schema).iter_errors(record),
        key=lambda error: list(error.absolute_path),
    )
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.absolute_path) or "根字段"
        raise KnowledgeManagementError(f"知识文档校验失败（{location}）：{first.message}")

    knowledge_type = record.get("knowledge_type")
    if knowledge_type not in ALLOWED_KNOWLEDGE_TYPES:
        raise KnowledgeManagementError(
            "knowledge_type 必须是以下完整值之一："
            + "、".join(ALLOWED_KNOWLEDGE_TYPES)
        )

    status = record.get("verification_status")
    if status not in VERIFICATION_STATUSES:
        raise KnowledgeManagementError("verification_status 不在允许的验证状态中。")

    source_name = str(record.get("source_name") or "").strip()
    source_url = record.get("source_url")
    if not source_name:
        raise KnowledgeManagementError("source_name 不能为空。")
    if status in {"verified_public_source", "research_supported_recommendation"}:
        if not isinstance(source_url, str) or not source_url.startswith("https://"):
            raise KnowledgeManagementError(
                "已验证公开来源或研究支持建议必须提供可访问的 HTTPS source_url。"
            )
    if status == "editorial_recommendation":
        if source_url is not None:
            raise KnowledgeManagementError("内部运营建议不得伪造外部来源 URL。")
        if not source_name.startswith("项目知识库"):
            raise KnowledgeManagementError(
                "内部运营建议的 source_name 应以“项目知识库”开头。"
            )

    publish_date = record.get("publish_date")
    if publish_date is not None and not DATE_PATTERN.fullmatch(str(publish_date)):
        raise KnowledgeManagementError("publish_date 必须为 YYYY 或 YYYY-MM-DD。")
    retrieved_date = record.get("retrieved_date")
    if not RETRIEVED_DATE_PATTERN.fullmatch(str(retrieved_date or "")):
        raise KnowledgeManagementError("retrieved_date 必须为 YYYY-MM-DD。")
    return record


def load_knowledge_documents(
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    *,
    validate: bool = True,
) -> list[dict[str, Any]]:
    knowledge_path = Path(path)
    if not knowledge_path.exists():
        raise KnowledgeManagementError(f"知识文档文件不存在：{knowledge_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(
        knowledge_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KnowledgeManagementError(
                f"知识文档第 {line_number} 行不是有效 JSON：{exc.msg}"
            ) from exc
        if validate:
            validate_knowledge_record(record)
        document_id = str(record.get("document_id") or "")
        if not document_id:
            raise KnowledgeManagementError(f"知识文档第 {line_number} 行缺少 document_id。")
        if document_id in seen_ids:
            raise KnowledgeManagementError(f"发现重复 document_id：{document_id}")
        seen_ids.add(document_id)
        records.append(record)
    return records


def write_knowledge_documents(
    records: Iterable[dict[str, Any]],
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    *,
    validate: bool = True,
) -> int:
    """Atomically write normalized JSONL so an interrupted save cannot truncate the source."""
    knowledge_path = Path(path)
    materialized = list(records)
    if validate:
        seen_ids: set[str] = set()
        for record in materialized:
            validate_knowledge_record(record)
            document_id = str(record.get("document_id") or "")
            if document_id in seen_ids:
                raise KnowledgeManagementError(f"发现重复 document_id：{document_id}")
            seen_ids.add(document_id)

    knowledge_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = knowledge_path.with_name(f".{knowledge_path.name}.tmp")
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in materialized
    )
    try:
        temporary_path.write_text(payload, encoding="utf-8")
        os.replace(temporary_path, knowledge_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return len(materialized)


def catalog_summary(
    records: Iterable[dict[str, Any]] | None = None,
    *,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
) -> dict[str, Any]:
    materialized = list(records) if records is not None else load_knowledge_documents(path)
    products = sorted({str(record.get("product_name") or "") for record in materialized})
    knowledge_types = Counter(record.get("knowledge_type") for record in materialized)
    verification_statuses = Counter(
        record.get("verification_status") for record in materialized
    )
    retrieved_dates = sorted(
        str(record.get("retrieved_date"))
        for record in materialized
        if record.get("retrieved_date")
    )
    return {
        "document_count": len(materialized),
        "product_count": len([name for name in products if name]),
        "products": [name for name in products if name],
        "knowledge_type_counts": dict(knowledge_types),
        "verification_status_counts": dict(verification_statuses),
        "latest_retrieved_date": retrieved_dates[-1] if retrieved_dates else None,
        "verified_or_research_count": sum(
            1
            for record in materialized
            if record.get("verification_status")
            in {"verified_public_source", "research_supported_recommendation"}
        ),
    }


def list_knowledge_documents(
    *,
    query: str | None = None,
    product_name: str | None = None,
    knowledge_type: str | None = None,
    verification_status: str | None = None,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if limit is not None and limit < 0:
        raise KnowledgeManagementError("limit 不能为负数。")
    if knowledge_type is not None and knowledge_type not in ALLOWED_KNOWLEDGE_TYPES:
        raise KnowledgeManagementError(
            "knowledge_type 必须是以下完整值之一："
            + "、".join(ALLOWED_KNOWLEDGE_TYPES)
        )
    if verification_status is not None and verification_status not in VERIFICATION_STATUSES:
        raise KnowledgeManagementError("verification_status 无效。")

    records = load_knowledge_documents(path)
    normalized_query = (query or "").strip().casefold()
    matched: list[dict[str, Any]] = []
    for record in records:
        if product_name and record.get("product_name") != product_name:
            continue
        if knowledge_type and record.get("knowledge_type") != knowledge_type:
            continue
        if verification_status and record.get("verification_status") != verification_status:
            continue
        if normalized_query:
            haystack = " ".join(
                str(record.get(field) or "")
                for field in (
                    "title",
                    "content",
                    "product_name",
                    "product_category",
                    "knowledge_type",
                    "source_name",
                )
            ).casefold()
            if normalized_query not in haystack:
                continue
        matched.append(record)
        if limit is not None and len(matched) >= limit:
            break
    return matched


def _record_version(record: dict[str, Any]) -> int:
    try:
        return max(1, int(record.get("version") or 1))
    except (TypeError, ValueError):
        return 1


def _ensure_baseline_history(repository: Any, existing: dict[str, Any]) -> None:
    if repository is None:
        return
    document_id = str(existing.get("document_id") or "")
    if not document_id or repository.get_latest_knowledge_version(document_id) > 0:
        return
    repository.add_knowledge_version(
        document_id,
        version=_record_version(existing),
        action="baseline",
        record=dict(existing),
        actor_user_id=None,
        actor_username="system-baseline",
    )


def upsert_knowledge_document(
    record: dict[str, Any],
    *,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    repository: Any | None = None,
    actor_user_id: int | None = None,
    actor_username: str | None = None,
) -> tuple[str, dict[str, Any]]:
    validate_knowledge_record(record)
    records = load_knowledge_documents(path)
    document_id = str(record.get("document_id") or "").strip()
    if not document_id:
        raise KnowledgeManagementError("document_id 不能为空。")

    updated = dict(record)
    updated["updated_at"] = _utc_now()
    existing_index = next(
        (
            index
            for index, existing in enumerate(records)
            if str(existing.get("document_id") or "") == document_id
        ),
        None,
    )
    if existing_index is None:
        updated["version"] = 1
        validate_knowledge_record(updated)
        records.append(updated)
        write_knowledge_documents(records, path)
        if repository is not None:
            repository.add_knowledge_version(
                document_id,
                version=1,
                action="create",
                record=updated,
                actor_user_id=actor_user_id,
                actor_username=actor_username,
            )
        return "created", dict(updated)

    existing = records[existing_index]
    latest_version = (
        repository.get_latest_knowledge_version(document_id)
        if repository is not None
        else 0
    )
    updated["version"] = max(_record_version(existing), int(latest_version or 0)) + 1
    validate_knowledge_record(updated)
    if repository is not None:
        _ensure_baseline_history(repository, existing)
    records[existing_index] = updated
    write_knowledge_documents(records, path)
    if repository is not None:
        repository.add_knowledge_version(
            document_id,
            version=int(updated["version"]),
            action="update",
            record=updated,
            actor_user_id=actor_user_id,
            actor_username=actor_username,
        )
    return "updated", dict(updated)


def delete_knowledge_document(
    document_id: str,
    *,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    repository: Any | None = None,
    actor_user_id: int | None = None,
    actor_username: str | None = None,
) -> dict[str, Any]:
    cleaned_id = document_id.strip()
    if not cleaned_id:
        raise KnowledgeManagementError("document_id 不能为空。")
    records = load_knowledge_documents(path)
    retained: list[dict[str, Any]] = []
    removed: dict[str, Any] | None = None
    for record in records:
        if record.get("document_id") == cleaned_id and removed is None:
            removed = record
        else:
            retained.append(record)
    if removed is None:
        raise KnowledgeManagementError(f"未找到知识文档：{cleaned_id}")

    if repository is not None:
        _ensure_baseline_history(repository, removed)
        latest_version = repository.get_latest_knowledge_version(cleaned_id)
        repository.add_knowledge_version(
            cleaned_id,
            version=max(_record_version(removed), int(latest_version or 0)) + 1,
            action="delete",
            record=None,
            actor_user_id=actor_user_id,
            actor_username=actor_username,
        )
    write_knowledge_documents(retained, path)
    return removed


def rollback_knowledge_document(
    document_id: str,
    target_version: int,
    *,
    repository: Any,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    actor_user_id: int | None = None,
    actor_username: str | None = None,
) -> dict[str, Any]:
    """Restore a previous non-deletion snapshot as a new audited version."""
    target = repository.get_knowledge_version(document_id, int(target_version))
    if target is None:
        raise KnowledgeManagementError(
            f"未找到知识文档版本：{document_id} v{target_version}"
        )
    target_record = target.get("record")
    if not isinstance(target_record, dict):
        raise KnowledgeManagementError("该版本是删除记录，不能直接回滚为正文。")

    records = load_knowledge_documents(path)
    existing_index = next(
        (
            index
            for index, record in enumerate(records)
            if record.get("document_id") == document_id
        ),
        None,
    )
    latest_history = int(repository.get_latest_knowledge_version(document_id) or 0)
    current_version = max(
        _record_version(records[existing_index]) if existing_index is not None else 0,
        latest_history,
    )
    restored = dict(target_record)
    restored["version"] = current_version + 1
    restored["updated_at"] = _utc_now()
    validate_knowledge_record(restored)
    if existing_index is None:
        records.append(restored)
    else:
        records[existing_index] = restored
    write_knowledge_documents(records, path)
    repository.add_knowledge_version(
        document_id,
        version=int(restored["version"]),
        action=f"rollback_to_v{int(target_version)}",
        record=restored,
        actor_user_id=actor_user_id,
        actor_username=actor_username,
    )
    return restored


def sync_product_knowledge_index(
    *,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
    db_path: Path | str = DEFAULT_CHROMA_DB_PATH,
    cache_dir: Path | str = DEFAULT_EMBEDDING_CACHE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Synchronize validated source documents to Chroma and refresh the manifest."""
    knowledge_path = Path(path)
    records = load_knowledge_documents(knowledge_path)
    report = sync_knowledge_documents_to_chroma(
        knowledge_path,
        db_path,
        cache_dir,
        collection_name=collection_name,
        model_name=model_name,
        batch_size=batch_size,
        prune_stale=True,
    )
    counts_by_product = Counter(record["product_name"] for record in records)
    counts_by_type = Counter(record["knowledge_type"] for record in records)
    source_counts = Counter(record["source_name"] for record in records)
    retrieved_dates = sorted({record["retrieved_date"] for record in records})
    target_manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else knowledge_path.parent / "manifest.json"
    )
    existing_manifest: dict[str, Any] = {}
    if target_manifest.exists():
        try:
            existing_manifest = json.loads(target_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_manifest = {}
    existing_manifest.update(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "knowledge_file": str(knowledge_path.resolve()),
            "document_count": len(records),
            "document_counts_by_product": dict(counts_by_product),
            "document_counts_by_type": dict(counts_by_type),
            "source_counts": dict(source_counts),
            "retrieved_dates": retrieved_dates,
            "retrieved_date": retrieved_dates[-1] if retrieved_dates else None,
            "verification_statuses": sorted(
                {record["verification_status"] for record in records}
            ),
        }
    )
    existing_manifest.setdefault(
        "scope",
        "Product background, industry context, market trends and e-commerce operations knowledge; no UCI transaction data.",
    )
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(
        json.dumps(existing_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        **report,
        "manifest_path": str(target_manifest.resolve()),
        "document_count": len(records),
    }


def _existing_document(records: list[dict[str, Any]], document_id: str) -> dict[str, Any] | None:
    return next(
        (record for record in records if str(record.get("document_id") or "") == document_id),
        None,
    )


def submit_knowledge_change_request(
    *,
    action: str,
    document_id: str | None = None,
    proposed_record: dict[str, Any] | None = None,
    target_version: int | None = None,
    repository: Any,
    submitted_by_user_id: int,
    submitted_by_username: str,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
) -> dict[str, Any]:
    """Create a pending change for a different administrator to approve."""
    action_clean = str(action or "").strip().lower()
    if action_clean not in {"upsert", "delete", "rollback"}:
        raise KnowledgeManagementError("知识变更动作必须是 upsert、delete 或 rollback。")
    records = load_knowledge_documents(path)

    if action_clean == "upsert":
        if not isinstance(proposed_record, dict):
            raise KnowledgeManagementError("新增/修改申请必须提供完整知识文档。")
        cleaned_record = dict(proposed_record)
        cleaned_document_id = str(cleaned_record.get("document_id") or "").strip()
        if not cleaned_document_id:
            raise KnowledgeManagementError("document_id 不能为空。")
        validate_knowledge_record(cleaned_record)
        return repository.create_knowledge_change_request(
            action=action_clean,
            document_id=cleaned_document_id,
            proposed_record=cleaned_record,
            submitted_by_user_id=submitted_by_user_id,
            submitted_by_username=submitted_by_username,
        )

    cleaned_document_id = str(document_id or "").strip()
    if not cleaned_document_id:
        raise KnowledgeManagementError("document_id 不能为空。")
    existing = _existing_document(records, cleaned_document_id)
    if action_clean == "delete":
        if existing is None:
            raise KnowledgeManagementError(f"未找到知识文档：{cleaned_document_id}")
        return repository.create_knowledge_change_request(
            action=action_clean,
            document_id=cleaned_document_id,
            submitted_by_user_id=submitted_by_user_id,
            submitted_by_username=submitted_by_username,
        )

    if target_version is None or int(target_version) <= 0:
        raise KnowledgeManagementError("回滚申请必须提供正整数目标版本。")
    target = repository.get_knowledge_version(cleaned_document_id, int(target_version))
    if target is None or not isinstance(target.get("record"), dict):
        raise KnowledgeManagementError("目标版本不存在或不是可恢复正文版本。")
    return repository.create_knowledge_change_request(
        action=action_clean,
        document_id=cleaned_document_id,
        target_version=int(target_version),
        submitted_by_user_id=submitted_by_user_id,
        submitted_by_username=submitted_by_username,
    )


def _assert_request_reviewer(request: dict[str, Any], reviewer_user_id: int | None) -> None:
    if reviewer_user_id is None:
        raise KnowledgeManagementError("管理员审批需要有效用户。")
    if int(request["submitted_by_user_id"]) == int(reviewer_user_id):
        raise KnowledgeManagementError("提交人与审批人不能是同一用户，需由另一名管理员审批。")


def approve_knowledge_change_request(
    request_id: str,
    *,
    repository: Any,
    reviewer_user_id: int,
    reviewer_username: str,
    review_note: str | None = None,
    path: Path | str = DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
) -> dict[str, Any]:
    request = repository.get_knowledge_change_request(request_id)
    if request is None:
        raise KnowledgeManagementError("知识变更申请不存在。")
    if request.get("status") != "pending":
        raise KnowledgeManagementError("该知识变更申请已经处理。")
    _assert_request_reviewer(request, reviewer_user_id)
    actor_label = f"{request['submitted_by_username']} / 审批：{reviewer_username}"
    action = str(request.get("action") or "")
    if action == "upsert":
        action_name, stored = upsert_knowledge_document(
            request.get("proposed_record") or {},
            path=path,
            repository=repository,
            actor_user_id=reviewer_user_id,
            actor_username=actor_label,
        )
        result = {"operation": action_name, "document": stored}
    elif action == "delete":
        removed = delete_knowledge_document(
            str(request["document_id"]),
            path=path,
            repository=repository,
            actor_user_id=reviewer_user_id,
            actor_username=actor_label,
        )
        result = {"operation": "deleted", "document": removed}
    elif action == "rollback":
        restored = rollback_knowledge_document(
            str(request["document_id"]),
            int(request["target_version"]),
            repository=repository,
            path=path,
            actor_user_id=reviewer_user_id,
            actor_username=actor_label,
        )
        result = {"operation": "rolled_back", "document": restored}
    else:
        raise KnowledgeManagementError(f"未知知识变更动作：{action}")

    reviewed = repository.review_knowledge_change_request(
        request_id,
        reviewer_user_id=reviewer_user_id,
        reviewer_username=reviewer_username,
        decision="approved",
        review_note=review_note,
    )
    return {"request": reviewed, **result}


def reject_knowledge_change_request(
    request_id: str,
    *,
    repository: Any,
    reviewer_user_id: int,
    reviewer_username: str,
    review_note: str | None = None,
) -> dict[str, Any]:
    request = repository.get_knowledge_change_request(request_id)
    if request is None:
        raise KnowledgeManagementError("知识变更申请不存在。")
    if request.get("status") != "pending":
        raise KnowledgeManagementError("该知识变更申请已经处理。")
    _assert_request_reviewer(request, reviewer_user_id)
    return repository.review_knowledge_change_request(
        request_id,
        reviewer_user_id=reviewer_user_id,
        reviewer_username=reviewer_username,
        decision="rejected",
        review_note=review_note,
    )
