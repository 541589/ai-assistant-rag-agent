import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any

from config import (
    CHROMA_PATH, CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, DOCS_FILE,
    EMBEDDING_MODEL, SIMILARITY_THRESHOLD, TOP_K,
)

logger = logging.getLogger(__name__)
_embedder: Any = None
_collection: Any = None


class RAGServiceError(RuntimeError):
    """RAG 初始化、入库或检索失败。"""


def initialize_rag() -> None:
    global _embedder, _collection
    if _embedder is not None and _collection is not None:
        return
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer

        logger.info("加载 Embedding 模型: model=%s", EMBEDDING_MODEL)
        _embedder = SentenceTransformer(EMBEDDING_MODEL,  local_files_only=True)
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as error:
        logger.error("RAG 初始化失败: error_type=%s", type(error).__name__)
        raise RAGServiceError("RAG 服务初始化失败") from error
    logger.info("RAG 初始化完成")


def read_document(path: str | Path = DOCS_FILE) -> str:
    document_path = Path(path)
    try:
        text = document_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        logger.warning("知识文档不存在: source=%s", document_path.name)
        return ""
    except OSError as error:
        logger.error("文档读取失败: error_type=%s", type(error).__name__)
        raise RAGServiceError("知识文档读取失败") from error
    if not text:
        logger.warning("知识文档为空: source=%s", document_path.name)
        return ""
    logger.info("文档读取完成: char_count=%s", len(text))
    return text


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size 必须大于 chunk_overlap")
    if not text or not text.strip():
        return []

    normalized = re.sub(r"\n[ \t]*\n+", "\n\n", text.strip())
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(
                "\n\n", start + chunk_size // 2, end
            )
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - chunk_overlap, start + 1)

    logger.info("文本切块完成: chunk_count=%s", len(chunks))
    return chunks


def build_chunk_id(source: str, chunk: str) -> str:
    return hashlib.sha256(f"{source}\n{chunk}".encode()).hexdigest()


def load_docs_to_chroma(
    path: str | Path = DOCS_FILE,
) -> dict[str, int]:
    initialize_rag()
    source = str(Path(path).resolve())
    chunks = split_text(read_document(source))
    desired: dict[str, tuple[str, dict[str, str | int]]] = {}
    for index, chunk in enumerate(chunks):
        chunk_id = build_chunk_id(source, chunk)
        desired[chunk_id] = (chunk, {
            "source": source,
            "chunk_index": index,
            "content_hash": hashlib.sha256(chunk.encode()).hexdigest(),
            "char_count": len(chunk),
        })

    try:
        existing = _collection.get(
            where={"source": source}, include=["metadatas"]
        )
        old_ids = existing.get("ids", []) or []
        old_metas = existing.get("metadatas", []) or []
        old_map = dict(zip(old_ids, old_metas))
        desired_ids = set(desired)
        existing_ids = set(old_ids)
        stale_ids = existing_ids - desired_ids
        new_ids = desired_ids - existing_ids
        updated_ids = [
            item for item in desired_ids & existing_ids
            if old_map.get(item) != desired[item][1]
        ]

        if stale_ids:
            _collection.delete(ids=sorted(stale_ids))
        if new_ids:
            ordered = sorted(new_ids)
            documents = [desired[item][0] for item in ordered]
            _collection.add(
                ids=ordered,
                documents=documents,
                embeddings=_embedder.encode(documents).tolist(),
                metadatas=[desired[item][1] for item in ordered],
            )
        if updated_ids:
            _collection.update(
                ids=updated_ids,
                metadatas=[desired[item][1] for item in updated_ids],
            )
    except Exception as error:
        logger.error("RAG 入库失败: error_type=%s", type(error).__name__)
        raise RAGServiceError("知识文档入库失败") from error

    stats = {
        "chunks": len(desired),
        "added": len(new_ids),
        "updated": len(updated_ids),
        "deleted": len(stale_ids),
        "skipped": len(desired) - len(new_ids) - len(updated_ids),
    }
    logger.info("RAG 同步完成: stats=%s", stats)
    return stats


def _first_list(result: dict[str, Any], key: str) -> list[Any]:
    values = result.get(key) or [[]]
    return values[0] if values and isinstance(values[0], list) else []


def retrieve_with_details(
    query: str,
    top_k: int = TOP_K,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    if not query or not query.strip():
        return []
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    initialize_rag()
    started_at = time.perf_counter()
    try:
        count = _collection.count()
        if count == 0:
            return []
        result = _collection.query(
            query_embeddings=_embedder.encode([query.strip()]).tolist(),
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = _first_list(result, "documents")
        metadatas = _first_list(result, "metadatas")  
        distances = _first_list(result, "distances")
    except Exception as error:
        logger.error("RAG 检索失败: error_type=%s", type(error).__name__)
        raise RAGServiceError("知识检索失败") from error

    details: list[dict[str, Any]] = []
    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        if not isinstance(document, str) or not isinstance(metadata, dict):
            continue    
        try:
            numeric_distance = float(distance)
        except (TypeError, ValueError):
            continue
        similarity = 1.0 - numeric_distance
        if similarity >= similarity_threshold:
            details.append({
                "text": document,
                "source": metadata.get("source", ""),
                "chunk_index": metadata.get("chunk_index", -1),
                "distance": numeric_distance,
                "similarity": similarity,
            })

    elapsed_ms = (time.perf_counter() - started_at) * 1000
    logger.info(
        "RAG 检索完成: candidates=%s, results=%s, elapsed_ms=%.2f",
        len(documents), len(details), elapsed_ms,
    )
    return details


def retrieve(query: str) -> list[str]:
    return [item["text"] for item in retrieve_with_details(query)]
