from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from services.chroma_service import (
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    create_chroma_collection,
    query_product_knowledge,
    sync_knowledge_documents_to_chroma,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_DOCUMENTS_PATH = (
    PROJECT_ROOT / "knowledge_base" / "product_background" / "knowledge_documents.jsonl"
)
DEFAULT_CHROMA_DB_PATH = PROJECT_ROOT / "chroma_db"
DEFAULT_EMBEDDING_CACHE_DIR = DEFAULT_CHROMA_DB_PATH / "embedding_cache"

ALLOWED_KNOWLEDGE_TYPES = (
    "商品基础知识",
    "商品卖点与消费场景",
    "市场趋势",
    "运营策略",
    "商品FAQ",
)

SUPPORTED_PRODUCT_NAMES = (
    "山茶油 500ml",
    "山茶油 1L",
    "茶油洗发水",
    "茶油护发素",
    "茶油手工皂",
    "农夫山泉 饮用天然水 550ml",
    "东鹏特饮 维生素功能饮料 250ml",
    "东鹏补水啦 电解质饮料 555ml",
    "健安适 葛根红参植物饮料 50mL",
    "汤臣倍健 金装蛋白粉 450g",
    "汤臣倍健 钙维生素E蛋白粉 520g",
    "汤臣倍健 磷虾油鱼油植物甾醇酯软胶囊 136.8g",
)

KNOWN_BRANDS = ("农夫山泉", "东鹏", "健安适", "汤臣倍健")
KNOWN_PRODUCT_CATEGORIES = (
    "食用油",
    "包装饮用水",
    "能量饮料",
    "电解质饮料",
    "植物饮料（普通食品）",
    "保健食品（蛋白质补充）",
    "保健食品（蛋白质/钙/维生素E）",
    "保健食品（血脂健康）",
    "个人清洁",
    "洗护发",
    "综合品类",
)
GENERIC_PRODUCT_NAMES = {"茶油系列", "茶油洗护品类", "山茶油（品类）"}

SPECIFIC_PRODUCT_ALIASES = (
    ("农夫山泉 550", "农夫山泉 饮用天然水 550ml"),
    ("饮用天然水", "农夫山泉 饮用天然水 550ml"),
    ("东鹏特饮", "东鹏特饮 维生素功能饮料 250ml"),
    ("东鹏补水啦", "东鹏补水啦 电解质饮料 555ml"),
    ("补水啦", "东鹏补水啦 电解质饮料 555ml"),
    ("健安适", "健安适 葛根红参植物饮料 50mL"),
    ("金装蛋白粉", "汤臣倍健 金装蛋白粉 450g"),
    ("钙维生素e蛋白粉", "汤臣倍健 钙维生素E蛋白粉 520g"),
    ("磷虾油", "汤臣倍健 磷虾油鱼油植物甾醇酯软胶囊 136.8g"),
)

BROAD_PRODUCT_ALIASES = (
    ("蛋白粉", ("汤臣倍健 金装蛋白粉 450g", "汤臣倍健 钙维生素E蛋白粉 520g")),
    ("东鹏", ("东鹏特饮 维生素功能饮料 250ml", "东鹏补水啦 电解质饮料 555ml")),
    (
        "汤臣倍健",
        (
            "汤臣倍健 金装蛋白粉 450g",
            "汤臣倍健 钙维生素E蛋白粉 520g",
            "汤臣倍健 磷虾油鱼油植物甾醇酯软胶囊 136.8g",
        ),
    ),
    ("农夫山泉", ("农夫山泉 饮用天然水 550ml",)),
    ("健安适", ("健安适 葛根红参植物饮料 50mL",)),
)

TYPE_INTENT_RULES = (
    (
        "商品FAQ",
        (
            "常见问题",
            "faq",
            "怎么用",
            "怎么吃",
            "食用方法",
            "使用方法",
            "食用量",
            "适宜人群",
            "不适宜",
            "注意事项",
            "批准文号",
            "备案号",
        ),
    ),
    (
        "商品基础知识",
        (
            "规格",
            "成分",
            "配料",
            "原料",
            "包装",
            "产品介绍",
            "是什么",
            "基础信息",
            "品牌",
            "建议零售价",
            "公开价格",
            "价格参考",
            "多少钱",
        ),
    ),
    (
        "商品卖点与消费场景",
        (
            "卖点",
            "消费场景",
            "适用场景",
            "目标人群",
            "目标消费群体",
            "商品定位",
            "适合",
        ),
    ),
    (
        "市场趋势",
        ("市场趋势", "行业趋势", "市场", "行业", "趋势", "季节", "竞争", "规模", "增长"),
    ),
    (
        "运营策略",
        ("运营策略", "运营建议", "促销", "定价", "组合销售", "详情页", "用户评价", "复购", "渠道", "优化", "策略"),
    ),
)

UNSUPPORTED_DOMAIN_TERMS = (
    "咖啡机",
    "咖啡壶",
    "滤芯",
    "手机",
    "电脑",
    "笔记本",
    "冰箱",
    "空调",
    "洗衣机",
    "汽车",
    "轮胎",
    "服装",
    "家具",
    "床垫",
    "宠物",
    "医疗器械",
)

UNAVAILABLE_BUSINESS_FACT_TERMS = (
    "采购成本",
    "进货成本",
    "商品成本",
    "单位成本",
    "成本结构",
    "成本率",
    "毛利率",
    "净利率",
    "净利润",
    "利润分析",
    "利润情况",
    "利润率",
    "利润结构",
    "最赚钱",
    "库存量",
    "库存周转",
    "缺货率",
)

GUARD_WARNINGS = {
    "out_of_domain": "当前商品知识库没有与该问题对应的商品或品类资料，不能使用其他商品文档替代。",
    "unavailable_business_fact": "知识库不提供采购成本、利润、库存或成交表现等私有经营字段，不能从向量文档推断这些数值。",
}


def _compact(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(text)).lower()


def _infer_product_names(query: str) -> list[str]:
    """Infer scoped products while avoiding cross-brand confusion for explicit products."""
    compact_query = _compact(query)
    names: list[str] = []
    for product_name in SUPPORTED_PRODUCT_NAMES:
        if _compact(product_name) in compact_query:
            names.append(product_name)
    for alias, product_name in SPECIFIC_PRODUCT_ALIASES:
        if _compact(alias) in compact_query:
            names.append(product_name)

    # Broad aliases are used only when no specific product matched. Avoid a brand-level
    # superset (for example 汤臣倍健) overriding a more specific term such as 蛋白粉.
    if not names:
        existing: set[str] = set()
        for alias, product_names in BROAD_PRODUCT_ALIASES:
            if _compact(alias) not in compact_query:
                continue
            candidate = set(product_names)
            if existing and (candidate.issubset(existing) or existing.issubset(candidate)):
                continue
            for product_name in product_names:
                if product_name not in existing:
                    names.append(product_name)
                    existing.add(product_name)

    if "山茶油" in query:
        if re.search(r"500\s*ml", query, flags=re.IGNORECASE):
            names.append("山茶油 500ml")
        if re.search(r"(?<![0-9])1\s*l", query, flags=re.IGNORECASE):
            names.append("山茶油 1L")
    return list(dict.fromkeys(names))


def _infer_knowledge_types(query: str) -> list[str]:
    compact_query = _compact(query)
    inferred: list[str] = []
    for knowledge_type, terms in TYPE_INTENT_RULES:
        if any(_compact(term) in compact_query for term in terms):
            inferred.append(knowledge_type)
    return inferred


def _is_unavailable_business_fact_query(query: str) -> bool:
    compact_query = _compact(query)
    if any(_compact(term) in compact_query for term in UNAVAILABLE_BUSINESS_FACT_TERMS):
        return True
    if "利润" in compact_query and re.search(r"(分析|多少|哪|最高|计算|赚|结构|率)", compact_query):
        return True
    if "成本" in compact_query and re.search(r"(分析|多少|哪|最高|计算|采购|进货|单位|结构|率)", compact_query):
        return True
    if "库存" in compact_query:
        return True
    return False


def _has_supported_scope(
    query: str,
    *,
    product_name: str | None = None,
    product_names: Sequence[str] | None = None,
    brand: str | None = None,
    product_category: str | None = None,
) -> bool:
    if product_name in SUPPORTED_PRODUCT_NAMES:
        return True
    if isinstance(product_names, str):
        product_names = [product_names]
    if product_names and any(name in SUPPORTED_PRODUCT_NAMES for name in product_names):
        return True
    if brand in KNOWN_BRANDS or product_category in KNOWN_PRODUCT_CATEGORIES:
        return True
    if _infer_product_names(query):
        return True
    return any(term in query for term in ("山茶油", "茶油", "农夫山泉", "东鹏", "健安适", "汤臣倍健"))


def knowledge_query_guard(
    query: str,
    *,
    product_name: str | None = None,
    product_names: Sequence[str] | None = None,
    brand: str | None = None,
    product_category: str | None = None,
) -> str | None:
    """Return a deterministic guard reason when retrieval would be misleading."""
    if _is_unavailable_business_fact_query(query):
        return "unavailable_business_fact"
    compact_query = _compact(query)
    if any(_compact(term) in compact_query for term in UNSUPPORTED_DOMAIN_TERMS) and not _has_supported_scope(
        query,
        product_name=product_name,
        product_names=product_names,
        brand=brand,
        product_category=product_category,
    ):
        return "out_of_domain"
    return None


@lru_cache(maxsize=8)
def _search_backend(db_path: str, cache_dir: str, collection_name: str, model_name: str):
    client, collection, embedding = create_chroma_collection(
        db_path,
        cache_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    # A fresh cloud checkout has no ignored chroma_db directory. Build it lazily.
    if collection.count() == 0 and DEFAULT_KNOWLEDGE_DOCUMENTS_PATH.exists():
        sync_knowledge_documents_to_chroma(
            DEFAULT_KNOWLEDGE_DOCUMENTS_PATH,
            db_path,
            cache_dir,
            collection_name=collection_name,
            model_name=model_name,
            prune_stale=True,
        )
        client, collection, embedding = create_chroma_collection(
            db_path,
            cache_dir,
            collection_name=collection_name,
            model_name=model_name,
        )
    return client, collection, embedding


def _rerank_matches(
    query: str,
    matches: list[dict[str, Any]],
    *,
    inferred_product_names: list[str],
    inferred_knowledge_types: list[str],
    explicit_product_name: str | None,
    explicit_brand: str | None,
    explicit_product_category: str | None,
) -> list[dict[str, Any]]:
    """Apply small, explainable boosts without replacing semantic similarity."""
    compact_query = _compact(query)
    query_has_generic_cue = any(term in query for term in ("相关商品", "系列", "品类", "通用"))
    boosted: list[dict[str, Any]] = []
    for original in matches:
        item = dict(original)
        base = float(item.get("similarity") or 0.0)
        adjustment = 0.0
        reasons: list[str] = []
        product_name = str(item.get("product_name") or "")
        knowledge_type = str(item.get("knowledge_type") or "")
        verification = str(item.get("verification_status") or "")

        if explicit_product_name and product_name == explicit_product_name:
            adjustment += 0.08
            reasons.append("explicit_product_match")
        elif inferred_product_names and product_name in inferred_product_names:
            adjustment += 0.06
            reasons.append("inferred_product_match")

        if explicit_brand and str(item.get("brand") or "") == explicit_brand:
            adjustment += 0.05
            reasons.append("brand_filter_match")
        if explicit_product_category and str(item.get("product_category") or "") == explicit_product_category:
            adjustment += 0.05
            reasons.append("category_filter_match")

        if inferred_knowledge_types:
            if knowledge_type == inferred_knowledge_types[0]:
                adjustment += 0.08
                reasons.append("primary_knowledge_type_intent")
            elif knowledge_type in inferred_knowledge_types:
                adjustment += 0.04
                reasons.append("secondary_knowledge_type_intent")

        if query_has_generic_cue and product_name in GENERIC_PRODUCT_NAMES:
            adjustment += 0.05
            reasons.append("generic_category_scope")

        # Facts such as spec/price should not be answered by internal editorial advice when an official source is available.
        if (
            any(t in {"商品基础知识", "商品FAQ", "市场趋势"} for t in inferred_knowledge_types)
            and verification == "editorial_recommendation"
        ):
            adjustment -= 0.08
            reasons.append("editorial_demoted_for_factual_question")

        if "运营策略" in inferred_knowledge_types and verification == "editorial_recommendation":
            adjustment += 0.03
            reasons.append("editorial_matches_operations_intent")

        item["retrieval_score"] = round(base + adjustment, 6)
        item["ranking_adjustment"] = round(adjustment, 6)
        item["ranking_reasons"] = reasons
        boosted.append(item)

    boosted.sort(
        key=lambda item: (
            -float(item.get("retrieval_score") or 0.0),
            int(item.get("rank") or 9999),
            str(item.get("document_id") or ""),
        )
    )
    return boosted


def _ensure_product_coverage(
    matches: list[dict[str, Any]],
    inferred_product_names: list[str],
    n_results: int,
) -> list[dict[str, Any]]:
    """Balance results across products explicitly mentioned in a multi-product question."""
    if len(inferred_product_names) <= 1 or n_results < len(inferred_product_names):
        return matches[:n_results]

    buckets: dict[str, list[dict[str, Any]]] = {
        product_name: [item for item in matches if item.get("product_name") == product_name]
        for product_name in inferred_product_names
    }
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    depth = 0
    while len(selected) < n_results:
        added_at_depth = False
        for product_name in inferred_product_names:
            bucket = buckets[product_name]
            if depth >= len(bucket):
                continue
            item = bucket[depth]
            item_id = str(item.get("document_id") or "")
            if item_id in seen_ids:
                continue
            selected.append(item)
            seen_ids.add(item_id)
            added_at_depth = True
            if len(selected) >= n_results:
                break
        if not added_at_depth:
            break
        depth += 1

    for item in matches:
        if len(selected) >= n_results:
            break
        item_id = str(item.get("document_id") or "")
        if item_id not in seen_ids:
            selected.append(item)
            seen_ids.add(item_id)

    selected.sort(
        key=lambda item: (
            -float(item.get("retrieval_score") or 0.0),
            int(item.get("rank") or 9999),
            str(item.get("document_id") or ""),
        )
    )
    return selected[:n_results]


def search_product_knowledge(
    query: str,
    *,
    product_id: str | None = None,
    product_name: str | None = None,
    product_names: Sequence[str] | None = None,
    brand: str | None = None,
    product_category: str | None = None,
    knowledge_type: str | None = None,
    n_results: int = 5,
    db_path: Path | str = DEFAULT_CHROMA_DB_PATH,
    cache_dir: Path | str = DEFAULT_EMBEDDING_CACHE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Semantic retrieval with strict metadata validation, guards and explainable reranking."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    if not isinstance(n_results, int) or n_results <= 0:
        raise ValueError("n_results must be a positive integer")
    if knowledge_type is not None and knowledge_type not in ALLOWED_KNOWLEDGE_TYPES:
        raise ValueError(
            "knowledge_type 必须是以下完整值之一：" + "、".join(ALLOWED_KNOWLEDGE_TYPES)
        )

    guard_reason = knowledge_query_guard(
        cleaned_query,
        product_name=product_name,
        product_names=product_names,
        brand=brand,
        product_category=product_category,
    )
    if guard_reason is not None:
        return []

    _, collection, embedding = _search_backend(
        str(Path(db_path).resolve()),
        str(Path(cache_dir).resolve()),
        collection_name,
        model_name,
    )
    explicit_product_names: list[str] = []
    if product_name:
        explicit_product_names.append(str(product_name).strip())
    if product_names:
        if isinstance(product_names, str):
            explicit_product_names.append(product_names.strip())
        else:
            explicit_product_names.extend(str(name).strip() for name in product_names)
    explicit_product_names = [name for name in dict.fromkeys(explicit_product_names) if name]

    inferred_names = (
        []
        if any((product_id, explicit_product_names, brand, product_category))
        else _infer_product_names(cleaned_query)
    )
    scoped_product_names = explicit_product_names or inferred_names
    inferred_types = [knowledge_type] if knowledge_type else _infer_knowledge_types(cleaned_query)

    filters: list[dict[str, Any]] = []
    if product_id:
        filters.append({"product_id": {"$eq": product_id}})
    if explicit_product_names:
        if len(explicit_product_names) == 1:
            filters.append({"product_name": {"$eq": explicit_product_names[0]}})
        else:
            filters.append(
                {
                    "$or": [
                        {"product_name": {"$eq": name}}
                        for name in explicit_product_names
                    ]
                }
            )
    elif not product_id:
        if len(inferred_names) == 1:
            filters.append({"product_name": {"$eq": inferred_names[0]}})
        elif len(inferred_names) > 1:
            filters.append(
                {"$or": [{"product_name": {"$eq": name}} for name in inferred_names]}
            )
    if brand:
        filters.append({"brand": {"$eq": brand}})
    if product_category:
        filters.append({"product_category": {"$eq": product_category}})
    if knowledge_type:
        filters.append({"knowledge_type": {"$eq": knowledge_type}})
    if len(filters) == 1:
        where = filters[0]
    elif len(filters) > 1:
        where = {"$and": filters}
    else:
        where = None

    candidate_count = max(n_results * 4, 12)
    candidates = query_product_knowledge(
        collection,
        cleaned_query,
        n_results=candidate_count,
        where=where,
        embedding_function=embedding,
    )
    reranked = _rerank_matches(
        cleaned_query,
        candidates,
        inferred_product_names=scoped_product_names,
        inferred_knowledge_types=inferred_types,
        explicit_product_name=product_name,
        explicit_brand=brand,
        explicit_product_category=product_category,
    )
    if len(scoped_product_names) > 1:
        reranked = _ensure_product_coverage(reranked, scoped_product_names, n_results)
    else:
        reranked = reranked[:n_results]

    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank
    return reranked


KNOWLEDGE_RETRIEVAL_TERMS = (
    "卖点",
    "消费场景",
    "适用人群",
    "成分",
    "功效",
    "规格",
    "定位",
    "市场趋势",
    "行业趋势",
    "运营策略",
    "组合销售",
    "促销",
    "定价",
    "详情页",
    "用户评价",
    "复购",
    "常见问题",
    "faq",
    "选购",
    "储存",
    "使用方法",
)
PRODUCT_CONTEXT_TERMS = (
    "山茶油",
    "茶油",
    "农夫山泉",
    "东鹏",
    "健安适",
    "汤臣倍健",
    "包装饮用水",
    "能量饮料",
    "电解质饮料",
    "植物饮料",
    "保健食品",
    "蛋白粉",
    "商品知识库",
    "产品知识库",
    "知识库",
)
DEFAULT_MIN_KNOWLEDGE_SIMILARITY = 0.48
DEFAULT_MAX_KNOWLEDGE_CHARS = 1000


def should_retrieve_product_knowledge(
    query: str, *, product_name: str | None = None
) -> bool:
    """Avoid attaching unrelated product-background documents to pure sales questions."""
    normalized = query.strip()
    if not normalized:
        return False
    if knowledge_query_guard(normalized, product_name=product_name) is not None:
        return False
    lowered = normalized.lower()
    if any(term in normalized for term in PRODUCT_CONTEXT_TERMS):
        return True
    return bool(
        product_name and any(term in lowered for term in KNOWLEDGE_RETRIEVAL_TERMS)
    )


def normalize_knowledge_context(
    matches: list[dict[str, Any]],
    *,
    max_items: int = 5,
    max_chars_per_item: int = DEFAULT_MAX_KNOWLEDGE_CHARS,
    min_similarity: float | None = None,
) -> list[dict[str, Any]]:
    """Keep only bounded, source-traceable fields for the LLM request."""
    normalized_items: list[dict[str, Any]] = []
    for match in matches:
        similarity = match.get("similarity")
        if similarity is not None:
            similarity = float(similarity)
        relevance_score = match.get("retrieval_score")
        if relevance_score is not None:
            relevance_score = float(relevance_score)
        else:
            relevance_score = similarity
        if min_similarity is not None and (
            relevance_score is None or relevance_score < min_similarity
        ):
            continue
        title = str(match.get("title", "")).strip()
        content = str(match.get("content", "")).strip()
        title_prefix = f"{title}\n\n"
        if title and content.startswith(title_prefix):
            content = content[len(title_prefix) :].strip()
        content = re.sub(r"\n{3,}", "\n\n", content)
        if len(content) > max_chars_per_item:
            content = content[:max_chars_per_item].rstrip() + "…"
        normalized_items.append(
            {
                "document_id": str(match.get("document_id", "")),
                "product_id": str(match.get("product_id", "")),
                "brand": str(match.get("brand", "")),
                "title": title,
                "content": content,
                "product_name": str(match.get("product_name", "")),
                "product_category": str(match.get("product_category", "")),
                "knowledge_type": str(match.get("knowledge_type", "")),
                "source_name": str(match.get("source_name", "")),
                "source_url": match.get("source_url") or None,
                "publish_date": match.get("publish_date") or None,
                "retrieved_date": str(match.get("retrieved_date", "")),
                "verification_status": str(match.get("verification_status", "")),
                "similarity": similarity,
                "retrieval_score": match.get("retrieval_score"),
            }
        )
        if len(normalized_items) >= max_items:
            break
    return normalized_items


def get_knowledge_context(
    query: str,
    *,
    product_id: str | None = None,
    product_name: str | None = None,
    product_names: Sequence[str] | None = None,
    brand: str | None = None,
    product_category: str | None = None,
    knowledge_type: str | None = None,
    n_results: int = 5,
    min_similarity: float = DEFAULT_MIN_KNOWLEDGE_SIMILARITY,
    max_chars_per_item: int = DEFAULT_MAX_KNOWLEDGE_CHARS,
) -> list[dict[str, Any]]:
    """Retrieve and normalize background knowledge for one question."""
    if not should_retrieve_product_knowledge(query, product_name=product_name):
        return []
    search_kwargs: dict[str, Any] = {
        "product_name": product_name,
        "n_results": n_results,
    }
    for name, value in (
        ("product_id", product_id),
        ("product_names", product_names),
        ("brand", brand),
        ("product_category", product_category),
        ("knowledge_type", knowledge_type),
    ):
        if value is not None:
            search_kwargs[name] = value
    matches = search_product_knowledge(query, **search_kwargs)
    return normalize_knowledge_context(
        matches,
        max_items=n_results,
        max_chars_per_item=max_chars_per_item,
        min_similarity=min_similarity,
    )
