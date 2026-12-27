from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import zipfile
from typing import Any

from config import BASE_DIR
from services.logging_service import redact_sensitive_text


DEFAULT_DB_PATH = BASE_DIR / "data" / "app_state" / "app.db"
DEFAULT_DATASET_ROOT = BASE_DIR / "data" / "user_datasets"
DEFAULT_BACKUP_ROOT = BASE_DIR / "backups"
DEFAULT_KNOWLEDGE_PATH = BASE_DIR / "knowledge_base" / "product_background" / "knowledge_documents.jsonl"
DEFAULT_KNOWLEDGE_SCHEMA_PATH = BASE_DIR / "knowledge_base" / "product_background" / "schema" / "background_knowledge.schema.json"
DEFAULT_KNOWLEDGE_MANIFEST_PATH = BASE_DIR / "knowledge_base" / "product_background" / "manifest.json"
DEFAULT_CURRENCY_RATES_PATH = BASE_DIR / "config" / "currency_rates.json"


class BackupError(RuntimeError):
    """Raised when an application backup or restore operation is unsafe or invalid."""


def _sqlite_quick_check(path: Path) -> str:
    connection = sqlite3.connect(path)
    try:
        return str(connection.execute("PRAGMA quick_check").fetchone()[0])
    finally:
        connection.close()


def _sqlite_backup(source_path: Path, destination_path: Path) -> None:
    source = sqlite3.connect(source_path)
    destination = sqlite3.connect(destination_path)
    try:
        source.backup(destination)
        destination.execute("PRAGMA user_version")
    finally:
        destination.close()
        source.close()


def create_app_backup(
    *,
    output_path: Path | str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    dataset_root: Path | str = DEFAULT_DATASET_ROOT,
    knowledge_path: Path | str = DEFAULT_KNOWLEDGE_PATH,
    knowledge_schema_path: Path | str = DEFAULT_KNOWLEDGE_SCHEMA_PATH,
    knowledge_manifest_path: Path | str = DEFAULT_KNOWLEDGE_MANIFEST_PATH,
    currency_rates_path: Path | str = DEFAULT_CURRENCY_RATES_PATH,
) -> dict[str, Any]:
    """Create a consistent backup archive without credentials or embedding caches."""
    source_db = Path(db_path).resolve()
    source_datasets = Path(dataset_root).resolve()
    source_knowledge = Path(knowledge_path).resolve()
    source_schema = Path(knowledge_schema_path).resolve()
    source_manifest = Path(knowledge_manifest_path).resolve()
    source_rates = Path(currency_rates_path).resolve()
    if not source_db.exists():
        raise BackupError(f"应用数据库不存在：{source_db}")
    if not source_knowledge.exists():
        raise BackupError(f"知识源文件不存在：{source_knowledge}")

    timestamp = datetime.now(timezone.utc)
    target = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_BACKUP_ROOT / f"app_state_{timestamp.strftime('%Y%m%dT%H%M%SZ')}.zip"
    )
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    dataset_files = (
        sorted(path for path in source_datasets.rglob("*") if path.is_file())
        if source_datasets.exists()
        else []
    )
    knowledge_count = len(
        [
            line
            for line in source_knowledge.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )
    manifest = {
        "schema_version": "1.0",
        "created_at_utc": timestamp.isoformat(),
        "app_database": "app_state/app.db",
        "dataset_file_count": len(dataset_files),
        "knowledge_document_count": knowledge_count,
        "includes_currency_rates": source_rates.exists(),
        "excluded": [".env", "logs/", "chroma_db/", "embedding cache", "API credentials"],
    }

    with tempfile.TemporaryDirectory() as temporary_dir:
        temporary_root = Path(temporary_dir)
        backed_up_db = temporary_root / "app.db"
        _sqlite_backup(source_db, backed_up_db)
        check = _sqlite_quick_check(backed_up_db)
        if check != "ok":
            raise BackupError(f"SQLite 备份完整性检查失败：{check}")

        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(backed_up_db, "app_state/app.db")
            for file_path in dataset_files:
                relative = file_path.relative_to(source_datasets)
                archive.write(file_path, Path("user_datasets") / relative)
            archive.write(
                source_knowledge,
                "knowledge/product_background/knowledge_documents.jsonl",
            )
            if source_schema.exists():
                archive.write(
                    source_schema,
                    "knowledge/product_background/schema/background_knowledge.schema.json",
                )
            if source_manifest.exists():
                archive.write(
                    source_manifest,
                    "knowledge/product_background/manifest.json",
                )
            if source_rates.exists():
                archive.write(source_rates, "config/currency_rates.json")
            archive.writestr(
                "backup_manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            )

    return {
        "status": "ok",
        "archive_path": str(target),
        "archive_bytes": target.stat().st_size,
        "manifest": manifest,
    }


def _safe_archive_name(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise BackupError(f"备份包包含不安全路径：{name}")
    return path


def restore_app_backup(
    archive_path: Path | str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    dataset_root: Path | str = DEFAULT_DATASET_ROOT,
    knowledge_path: Path | str = DEFAULT_KNOWLEDGE_PATH,
    knowledge_schema_path: Path | str = DEFAULT_KNOWLEDGE_SCHEMA_PATH,
    knowledge_manifest_path: Path | str = DEFAULT_KNOWLEDGE_MANIFEST_PATH,
    currency_rates_path: Path | str = DEFAULT_CURRENCY_RATES_PATH,
    confirm: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Restore a backup into explicit targets; existing data requires explicit overwrite."""
    if not confirm:
        raise BackupError("恢复会覆盖本地运行数据；请同时传入 --confirm 明确确认。")
    archive = Path(archive_path).resolve()
    if not archive.exists() or not zipfile.is_zipfile(archive):
        raise BackupError(f"备份包不存在或不是有效 ZIP：{archive}")

    target_db = Path(db_path).resolve()
    target_datasets = Path(dataset_root).resolve()
    target_knowledge = Path(knowledge_path).resolve()
    target_schema = Path(knowledge_schema_path).resolve()
    target_manifest = Path(knowledge_manifest_path).resolve()
    target_rates = Path(currency_rates_path).resolve()

    existing_targets = [
        path
        for path in (
            target_db,
            target_datasets,
            target_knowledge,
            target_schema,
            target_manifest,
            target_rates,
        )
        if path.exists()
    ]
    if existing_targets and not overwrite:
        raise BackupError("目标位置已有文件；如确认覆盖，请同时传入 --overwrite。")

    with zipfile.ZipFile(archive, "r") as zip_handle:
        members = zip_handle.infolist()
        names = {member.filename: member for member in members}
        for member in members:
            _safe_archive_name(member.filename)
        if "app_state/app.db" not in names or "backup_manifest.json" not in names:
            raise BackupError("备份包缺少 app_state/app.db 或 backup_manifest.json。")
        if sum(member.file_size for member in members) > 512 * 1024 * 1024:
            raise BackupError("备份包解压后体积超过 512MB 安全限制。")

        target_db.parent.mkdir(parents=True, exist_ok=True)
        target_datasets.mkdir(parents=True, exist_ok=True)
        target_knowledge.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temporary_dir:
            restored_db = Path(temporary_dir) / "app.db"
            restored_db.write_bytes(zip_handle.read("app_state/app.db"))
            check = _sqlite_quick_check(restored_db)
            if check != "ok":
                raise BackupError(f"备份数据库完整性检查失败：{check}")
            shutil.copy2(restored_db, target_db)

        restored_dataset_files = 0
        for member in members:
            name = member.filename
            if name.startswith("user_datasets/") and not name.endswith("/"):
                relative = Path(name).relative_to("user_datasets")
                destination = (target_datasets / relative).resolve()
                if target_datasets not in destination.parents and destination != target_datasets:
                    raise BackupError(f"数据集恢复路径越界：{name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(zip_handle.read(name))
                restored_dataset_files += 1
            elif name == "knowledge/product_background/knowledge_documents.jsonl":
                target_knowledge.write_bytes(zip_handle.read(name))
            elif name == "knowledge/product_background/schema/background_knowledge.schema.json":
                target_schema.parent.mkdir(parents=True, exist_ok=True)
                target_schema.write_bytes(zip_handle.read(name))
            elif name == "knowledge/product_background/manifest.json":
                target_manifest.write_bytes(zip_handle.read(name))
            elif name == "config/currency_rates.json":
                target_rates.parent.mkdir(parents=True, exist_ok=True)
                target_rates.write_bytes(zip_handle.read(name))

    return {
        "status": "restored",
        "archive_path": str(archive),
        "db_path": str(target_db),
        "dataset_root": str(target_datasets),
        "restored_dataset_files": restored_dataset_files,
        "knowledge_path": str(target_knowledge),
        "chroma_rebuild_required": True,
    }
