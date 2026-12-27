from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from fastembed import TextEmbedding


CHROMA_COLLECTION_NAME = "product_knowledge"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_BATCH_SIZE = 32

COLLECTION_METADATA = {
    "description": "Curated product background, industry trend and e-commerce operations knowledge",
    "embedding_model": EMBEDDING_MODEL_NAME,
    "knowledge_scope": "public_product_background_and_editorial_recommendations",
    "source_policy": "No UCI transaction data and no user-uploaded sales data",
}

DOCUMENT_METADATA_FIELDS = (
    "document_id",
    "product_id",
    "brand",
    "title",
    "product_name",
    "product_category",
    "knowledge_type",
    "source_name",
    "source_url",
    "publish_date",
    "retrieved_date",
    "verification_status",
    "version",
    "updated_at",
)
REQUIRED_DOCUMENT_FIELDS = (
    "document_id",
    "title",
    "content",
    "product_name",
    "product_category",
    "knowledge_type",
    "source_name",
    "source_url",
    "publish_date",
    "retrieved_date",
    "verification_status",
)


@register_embedding_function
class FastEmbedChineseEmbeddingFunction(EmbeddingFunction[Documents]):
    """Local Chinese-capable ONNX embedding through FastEmbed."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        cache_dir: str | Path = "chroma_db/embedding_cache",
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = str(Path(cache_dir).resolve())
        self.threads = threads
        self._model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=self.cache_dir,
            threads=self.threads,
        )

    @staticmethod
    def name() -> str:
        return "fastembed_bge_small_zh_v15"

    def __call__(self, input: Documents) -> Embeddings:
        texts = list(input)
        if not texts:
            return []
        return [
            np.asarray(vector, dtype=np.float32)
            for vector in self._model.embed(texts, batch_size=min(len(texts), 64))
        ]

    def embed_query(self, input: Documents) -> Embeddings:
        texts = list(input)
        if not texts:
            return []
        return [
            np.asarray(vector, dtype=np.float32)
            for vector in self._model.query_embed(texts)
        ]

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "cache_dir": self.cache_dir,
            "threads": self.threads,
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "FastEmbedChineseEmbeddingFunction":
        return FastEmbedChineseEmbeddingFunction(
            model_name=config["model_name"],
            cache_dir=config["cache_dir"],
            threads=config.get("threads"),
        )


def iter_knowledge_documents(path: Path | str) -> Iterator[dict[str, Any]]:
    knowledge_path = Path(path)
    with knowledge_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [field for field in REQUIRED_DOCUMENT_FIELDS if field not in record]
            if missing:
                raise ValueError(
                    f"Knowledge document at line {line_number} is missing: {', '.join(missing)}"
                )
            yield record


def document_metadata(record: dict[str, Any]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for field in DOCUMENT_METADATA_FIELDS:
        value = record.get(field)
        metadata[field] = "" if value is None else str(value)
    return metadata


def document_text(record: dict[str, Any]) -> str:
    return f"{str(record['title']).strip()}\n\n{str(record['content']).strip()}"


def create_chroma_collection(
    db_path: Path | str,
    cache_dir: Path | str,
    *,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
    embedding_function: FastEmbedChineseEmbeddingFunction | None = None,
):
    client = chromadb.PersistentClient(path=str(Path(db_path).resolve()))
    embedding = embedding_function or FastEmbedChineseEmbeddingFunction(
        model_name=model_name,
        cache_dir=cache_dir,
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={**COLLECTION_METADATA, "embedding_model": model_name},
    )
    collection.modify(metadata={**COLLECTION_METADATA, "embedding_model": model_name})
    return client, collection, embedding


def sync_knowledge_documents_to_chroma(
    knowledge_path: Path | str,
    db_path: Path | str,
    cache_dir: Path | str,
    *,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    embedding_function: FastEmbedChineseEmbeddingFunction | None = None,
    prune_stale: bool = True,
) -> dict[str, Any]:
    """Batch upsert by stable document ID and optionally remove stale IDs."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    _, collection, embedding = create_chroma_collection(
        db_path,
        cache_dir,
        collection_name=collection_name,
        model_name=model_name,
        embedding_function=embedding_function,
    )

    seen_ids: set[str] = set()
    batch_ids: list[str] = []
    batch_documents: list[str] = []
    batch_metadatas: list[dict[str, str]] = []
    input_count = 0
    updated_count = 0
    skipped_count = 0
    batch_count = 0

    def flush_batch() -> None:
        nonlocal updated_count, skipped_count, batch_count
        if not batch_ids:
            return
        batch_count += 1
        existing = collection.get(ids=batch_ids, include=["documents", "metadatas"])
        existing_map = {
            item_id: (document, metadata)
            for item_id, document, metadata in zip(
                existing.get("ids") or [],
                existing.get("documents") or [],
                existing.get("metadatas") or [],
                strict=False,
            )
        }

        changed_ids: list[str] = []
        changed_documents: list[str] = []
        changed_metadatas: list[dict[str, str]] = []
        for item_id, document, metadata in zip(
            batch_ids, batch_documents, batch_metadatas, strict=True
        ):
            if existing_map.get(item_id) == (document, metadata):
                skipped_count += 1
            else:
                changed_ids.append(item_id)
                changed_documents.append(document)
                changed_metadatas.append(metadata)

        if changed_ids:
            collection.upsert(
                ids=changed_ids,
                documents=changed_documents,
                metadatas=changed_metadatas,
            )
            updated_count += len(changed_ids)

        batch_ids.clear()
        batch_documents.clear()
        batch_metadatas.clear()

    for record in iter_knowledge_documents(knowledge_path):
        document_id = str(record["document_id"])
        if not document_id.startswith("background:"):
            raise ValueError(f"Unexpected document_id prefix: {document_id}")
        if document_id in seen_ids:
            raise ValueError(f"Duplicate document_id in knowledge file: {document_id}")
        seen_ids.add(document_id)
        input_count += 1
        batch_ids.append(document_id)
        batch_documents.append(document_text(record))
        batch_metadatas.append(document_metadata(record))
        if len(batch_ids) >= batch_size:
            flush_batch()
    flush_batch()

    deleted_stale_count = 0
    if prune_stale:
        current = collection.get(include=[])
        stale_ids = [item_id for item_id in current.get("ids", []) if item_id not in seen_ids]
        if stale_ids:
            collection.delete(ids=stale_ids)
            deleted_stale_count = len(stale_ids)

    return {
        "collection_name": collection_name,
        "db_path": str(Path(db_path).resolve()),
        "embedding_model": embedding.model_name,
        "embedding_dimension": int(embedding.embed_query(["维度探测"])[0].shape[0]),
        "input_document_count": input_count,
        "updated_document_count": updated_count,
        "skipped_unchanged_document_count": skipped_count,
        "deleted_stale_document_count": deleted_stale_count,
        "collection_document_count": int(collection.count()),
        "batch_count": batch_count,
        "batch_size": batch_size,
    }


def _metadata_filtered_vector_search(
    collection,
    query_text: str,
    where: dict[str, Any],
    n_results: int,
    embedding_function,
) -> tuple[list[str], list[str], list[dict[str, Any]], list[float]]:
    candidates = collection.get(
        where=where,
        include=["documents", "metadatas", "embeddings"],
    )
    ids = list(candidates.get("ids") or [])
    documents = list(candidates.get("documents") or [])
    metadatas = list(candidates.get("metadatas") or [])
    embeddings = candidates.get("embeddings")
    if not ids or embeddings is None:
        return [], [], [], []

    matrix = np.asarray(embeddings, dtype=np.float32)
    query_vector = np.asarray(
        embedding_function.embed_query([query_text])[0], dtype=np.float32
    )
    matrix_norms = np.linalg.norm(matrix, axis=1)
    query_norm = float(np.linalg.norm(query_vector))
    safe_matrix_norms = np.where(matrix_norms == 0, 1.0, matrix_norms)
    safe_query_norm = query_norm if query_norm else 1.0
    similarities = (matrix @ query_vector) / (safe_matrix_norms * safe_query_norm)
    distances = 1.0 - similarities
    order = np.argsort(distances, kind="stable")[:n_results]
    return (
        [ids[index] for index in order],
        [documents[index] for index in order],
        [metadatas[index] for index in order],
        [float(distances[index]) for index in order],
    )


def query_product_knowledge(
    collection,
    query_text: str,
    *,
    n_results: int = 5,
    where: dict[str, Any] | None = None,
    embedding_function=None,
) -> list[dict[str, Any]]:
    """Run semantic search with optional exact metadata filters."""
    active_embedding = embedding_function or getattr(
        collection, "_embedding_function", None
    )
    if where is not None:
        if active_embedding is None:
            raise ValueError("embedding_function is required for metadata-filtered search")
        ids, documents, metadatas, distances = _metadata_filtered_vector_search(
            collection, query_text, where, n_results, active_embedding
        )
    else:
        response = collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = (response.get("ids") or [[]])[0]
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]

    matches: list[dict[str, Any]] = []
    for rank, (item_id, document, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances, strict=True), start=1
    ):
        source_url = metadata.get("source_url") or None
        publish_date = metadata.get("publish_date") or None
        matches.append(
            {
                "rank": rank,
                "document_id": item_id,
                "product_id": metadata.get("product_id", ""),
                "brand": metadata.get("brand", ""),
                "title": metadata.get("title", ""),
                "content": document,
                "product_name": metadata.get("product_name", ""),
                "product_category": metadata.get("product_category", ""),
                "knowledge_type": metadata.get("knowledge_type", ""),
                "source_name": metadata.get("source_name", ""),
                "source_url": source_url,
                "publish_date": publish_date,
                "retrieved_date": metadata.get("retrieved_date", ""),
                "verification_status": metadata.get("verification_status", ""),
                "version": metadata.get("version", ""),
                "updated_at": metadata.get("updated_at", ""),
                "distance": round(float(distance), 6),
                "similarity": round(1.0 - float(distance), 6),
            }
        )
    return matches