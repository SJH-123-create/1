from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ONLINE_RETAIL_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
ONLINE_RETAIL_PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed" / "online_retail_ii"
)

SOURCE_INFO: dict[str, Any] = {
    "publisher": "UCI Machine Learning Repository",
    "author": "Daqing Chen",
    "dataset_name": "Online Retail II",
    "doi": "10.24432/C5CG6D",
    "license": "CC BY 4.0",
    "source_page": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
    "download_file": "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
    "historical_period_note": "历史交易数据，不代表当前电商经营情况",
}

RAW_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]

RETAIL_COLUMN_MAP = {
    "Invoice": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description_raw",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_datetime",
    "Price": "unit_price_gbp",
    "Customer ID": "customer_id",
    "Country": "country",
}

VALID_STOCK_CODE_PATTERN = r"^[0-9]{5}[A-Z0-9]*$"
MAX_VALID_SALE_QUANTITY = 10_000
MAX_VALID_UNIT_PRICE_GBP = 1_000.0

CLEANING_RULES = [
    "原始 Excel 两个工作表按原始列完全一致的记录去重，保留首次出现记录。",
    "商品编号去除首尾空格并转大写；仅保留匹配 ^[0-9]{5}[A-Z0-9]*$ 的商品编号。",
    "缺失商品名称按同一商品编号在有效记录中出现次数最多的规范化名称补齐；无法解析名称的记录不进入清洗明细。",
    "同一商品编号存在多个描述时，统一采用出现次数最多的规范化描述；原始描述保留在 description_raw。",
    "InvoiceDate 转换为日期时间，无法解析的记录不进入清洗明细。",
    "Quantity 和 Price 转为数值；非数值及 Price <= 0 的记录不进入清洗明细。",
    "C 开头发票标记为 cancellation，不纳入销售统计。",
    "非 C 发票的负数量或零数量记录标记为 adjustment，不纳入销售统计。",
    "正数量超过 10,000 的记录标记为 quantity_outlier，保留在明细中但不纳入销售统计。",
    "正单价超过 1,000 GBP 的记录标记为 price_outlier，保留在明细中但不纳入销售统计。",
    "仅 transaction_type == sale 的记录用于商品、订单、国家、日期和排行榜统计。",
    "销售金额按 Quantity * Price 计算并标记为 GBP；数据不提供 CTR、ROAS、利润、库存或采购成本。",
]


def load_online_retail_ii_excel(path: Path | str = ONLINE_RETAIL_RAW_PATH) -> pd.DataFrame:
    """Load both official workbook sheets without modifying the raw file."""
    excel_path = Path(path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Online Retail II raw workbook not found: {excel_path}")

    frames: list[pd.DataFrame] = []
    dtype = {
        "Invoice": "string",
        "StockCode": "string",
        "Description": "string",
        "Customer ID": "string",
        "Country": "string",
    }
    with pd.ExcelFile(excel_path) as workbook:
        for sheet_name in workbook.sheet_names:
            sheet = pd.read_excel(workbook, sheet_name=sheet_name, dtype=dtype)
            missing = [column for column in RAW_COLUMNS if column not in sheet.columns]
            if missing:
                raise ValueError(
                    f"Worksheet {sheet_name!r} is missing columns: {', '.join(missing)}"
                )
            sheet = sheet[RAW_COLUMNS].copy()
            sheet["source_sheet"] = sheet_name
            frames.append(sheet)

    return pd.concat(frames, ignore_index=True)


def _normalize_description(series: pd.Series) -> pd.Series:
    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return normalized.mask(normalized.eq(""), pd.NA)


def _resolve_description_map(frame: pd.DataFrame) -> tuple[pd.Series, int]:
    descriptions = frame.loc[
        frame["stock_code"].notna()
        & frame["description_norm"].notna()
        & frame["description_norm"].ne(""),
        ["stock_code", "description_norm"],
    ]
    if descriptions.empty:
        return pd.Series(dtype="string"), 0

    conflict_count = int(
        descriptions.groupby("stock_code")["description_norm"]
        .nunique()
        .gt(1)
        .sum()
    )
    counts = (
        descriptions.value_counts(["stock_code", "description_norm"])
        .rename("record_count")
        .reset_index()
        .sort_values(
            ["stock_code", "record_count", "description_norm"],
            ascending=[True, False, True],
        )
    )
    mapping = counts.drop_duplicates("stock_code").set_index("stock_code")[
        "description_norm"
    ]
    return mapping.astype("string"), conflict_count


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean Online Retail II records and retain non-sale rows as classified detail."""
    missing_columns = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing_columns:
        raise ValueError(
            "Online Retail II data is missing columns: " + ", ".join(missing_columns)
        )

    frame = raw.copy()
    if "source_sheet" not in frame.columns:
        frame["source_sheet"] = "unknown"

    report: dict[str, Any] = {
        "raw_rows": int(len(frame)),
        "raw_rows_by_sheet": {
            str(key): int(value)
            for key, value in frame.groupby("source_sheet", dropna=False).size().items()
        },
    }

    duplicate_mask = frame.duplicated(subset=RAW_COLUMNS, keep="first")
    report["duplicate_rows_removed"] = int(duplicate_mask.sum())
    frame = frame.loc[~duplicate_mask].copy()

    frame["invoice_no"] = frame["Invoice"].astype("string").str.strip().str.upper()
    frame["stock_code"] = frame["StockCode"].astype("string").str.strip().str.upper()
    frame["description_raw"] = _normalize_description(frame["Description"])
    frame["description_norm"] = frame["description_raw"].str.upper()
    frame["invoice_datetime"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["unit_price_gbp"] = pd.to_numeric(frame["Price"], errors="coerce")
    frame["customer_id"] = (
        frame["Customer ID"].astype("string").str.strip().mask(lambda s: s.eq(""), pd.NA)
    )
    frame["country"] = (
        frame["Country"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )

    report["raw_unique_stock_codes"] = int(frame["stock_code"].nunique(dropna=True))

    valid_stock = frame["stock_code"].str.match(VALID_STOCK_CODE_PATTERN, na=False)
    report["invalid_stock_code_rows_removed"] = int((~valid_stock).sum())
    frame = frame.loc[valid_stock].copy()
    report["valid_stock_code_rows_after_filter"] = int(len(frame))
    report["valid_unique_stock_codes"] = int(frame["stock_code"].nunique())

    description_map, description_conflict_count = _resolve_description_map(frame)
    frame["description"] = frame["stock_code"].map(description_map)
    unresolved_description = frame["description"].isna()
    report["unresolved_description_rows_removed"] = int(unresolved_description.sum())
    report["stock_codes_with_multiple_descriptions"] = description_conflict_count
    frame = frame.loc[~unresolved_description].copy()

    frame["description_was_imputed"] = frame["description_raw"].isna()
    frame["description_was_canonicalized"] = (
        frame["description_raw"].notna()
        & frame["description_raw"].ne(frame["description"])
    )

    invalid_invoice = frame["invoice_no"].isna() | frame["invoice_no"].eq("")
    report["invalid_invoice_rows_removed"] = int(invalid_invoice.sum())
    frame = frame.loc[~invalid_invoice].copy()

    invalid_date = frame["invoice_datetime"].isna()
    report["invalid_date_rows_removed"] = int(invalid_date.sum())
    frame = frame.loc[~invalid_date].copy()

    non_numeric_quantity = frame["quantity"].isna()
    report["non_numeric_quantity_rows_removed"] = int(non_numeric_quantity.sum())
    frame = frame.loc[~non_numeric_quantity].copy()

    non_numeric_price = frame["unit_price_gbp"].isna()
    report["non_numeric_price_rows_removed"] = int(non_numeric_price.sum())
    frame = frame.loc[~non_numeric_price].copy()

    nonpositive_price = frame["unit_price_gbp"] <= 0
    report["nonpositive_price_rows_removed"] = int(nonpositive_price.sum())
    frame = frame.loc[~nonpositive_price].copy()

    invoice_upper = frame["invoice_no"].astype("string")
    is_c_invoice = invoice_upper.str.startswith("C", na=False)
    is_a_invoice = invoice_upper.str.startswith("A", na=False)
    quantity = frame["quantity"]
    price = frame["unit_price_gbp"]

    frame["transaction_type"] = np.select(
        [
            is_c_invoice,
            is_a_invoice,
            quantity < 0,
            quantity == 0,
            quantity > MAX_VALID_SALE_QUANTITY,
            price > MAX_VALID_UNIT_PRICE_GBP,
        ],
        [
            "cancellation",
            "adjustment",
            "adjustment",
            "adjustment",
            "quantity_outlier",
            "price_outlier",
        ],
        default="sale",
    )
    frame["is_cancellation"] = frame["transaction_type"].eq("cancellation")
    frame["is_sale"] = frame["transaction_type"].eq("sale")
    frame["quantity"] = frame["quantity"].astype("int64")
    frame["unit_price_gbp"] = frame["unit_price_gbp"].astype("float64")
    frame["line_amount_gbp"] = (
        frame["quantity"] * frame["unit_price_gbp"]
    ).round(2)

    clean_columns = [
        "invoice_no",
        "stock_code",
        "description_raw",
        "description",
        "quantity",
        "invoice_datetime",
        "unit_price_gbp",
        "line_amount_gbp",
        "customer_id",
        "country",
        "source_sheet",
        "transaction_type",
        "is_cancellation",
        "is_sale",
        "description_was_imputed",
        "description_was_canonicalized",
    ]
    clean = frame[clean_columns].sort_values(
        ["invoice_datetime", "invoice_no", "stock_code"], kind="stable"
    ).reset_index(drop=True)

    report.update(
        {
            "clean_rows": int(len(clean)),
            "sale_rows": int(clean["is_sale"].sum()),
            "cancellation_rows": int(clean["is_cancellation"].sum()),
            "adjustment_rows": int(
                clean["transaction_type"].eq("adjustment").sum()
            ),
            "quantity_outlier_rows": int(
                clean["transaction_type"].eq("quantity_outlier").sum()
            ),
            "price_outlier_rows": int(
                clean["transaction_type"].eq("price_outlier").sum()
            ),
            "description_rows_imputed": int(clean["description_was_imputed"].sum()),
            "description_rows_canonicalized": int(
                clean["description_was_canonicalized"].sum()
            ),
            "clean_unique_stock_codes": int(clean["stock_code"].nunique()),
            "sale_unique_stock_codes": int(
                clean.loc[clean["is_sale"], "stock_code"].nunique()
            ),
            "missing_customer_id_rows_retained": int(
                clean["customer_id"].isna().sum()
            ),
            "missing_country_rows_retained_as_unknown": int(
                clean["country"].eq("Unknown").sum()
            ),
            "rules": CLEANING_RULES,
        }
    )

    retained_sum = (
        report["clean_rows"]
        + report["duplicate_rows_removed"]
        + report["invalid_stock_code_rows_removed"]
        + report["unresolved_description_rows_removed"]
        + report["invalid_invoice_rows_removed"]
        + report["invalid_date_rows_removed"]
        + report["non_numeric_quantity_rows_removed"]
        + report["non_numeric_price_rows_removed"]
        + report["nonpositive_price_rows_removed"]
    )
    if retained_sum != report["raw_rows"]:
        raise AssertionError(
            f"Cleaning accounting mismatch: expected {report['raw_rows']}, got {retained_sum}"
        )

    return clean, report


def build_analytics_tables(clean: pd.DataFrame) -> dict[str, Any]:
    """Build all sales aggregates using valid sale rows only."""
    sales = clean.loc[clean["is_sale"]].copy()
    if sales.empty:
        raise ValueError("No valid sale rows available for analytics")

    sales["sale_date"] = sales["invoice_datetime"].dt.normalize()
    period_start = sales["sale_date"].min().date().isoformat()
    period_end = sales["sale_date"].max().date().isoformat()

    product_base = (
        sales.groupby("stock_code", as_index=False)
        .agg(
            description=("description", "first"),
            units_sold=("quantity", "sum"),
            gmv_gbp=("line_amount_gbp", "sum"),
            order_count=("invoice_no", "nunique"),
            first_sale_datetime=("invoice_datetime", "min"),
            last_sale_datetime=("invoice_datetime", "max"),
        )
    )

    country_product = (
        sales.groupby(["stock_code", "country"], as_index=False)
        .agg(
            country_gmv_gbp=("line_amount_gbp", "sum"),
            country_units_sold=("quantity", "sum"),
        )
    )
    country_product["country_gmv_gbp"] = country_product[
        "country_gmv_gbp"
    ].round(2)
    country_product = country_product.sort_values(
        ["stock_code", "country_gmv_gbp", "country_units_sold", "country"],
        ascending=[True, False, False, True],
    )

    primary_country = (
        country_product.drop_duplicates("stock_code")[
            ["stock_code", "country", "country_gmv_gbp"]
        ]
        .rename(
            columns={
                "country": "primary_country",
                "country_gmv_gbp": "primary_country_gmv_gbp",
            }
        )
    )

    non_uk = (
        country_product.assign(
            non_uk_gmv_gbp=np.where(
                country_product["country"].eq("United Kingdom"),
                0.0,
                country_product["country_gmv_gbp"],
            )
        )
        .groupby("stock_code", as_index=False)["non_uk_gmv_gbp"]
        .sum()
    )

    top_country_rows = country_product.groupby("stock_code", sort=False).head(3)
    top_countries_map: dict[str, list[dict[str, Any]]] = {}
    for stock_code, group in top_country_rows.groupby("stock_code", sort=False):
        top_countries_map[str(stock_code)] = [
            {
                "country": str(row.country),
                "gmv_gbp": round(float(row.country_gmv_gbp), 2),
                "units_sold": int(row.country_units_sold),
            }
            for row in group.itertuples(index=False)
        ]

    product_summary = (
        product_base.merge(primary_country, on="stock_code", how="left")
        .merge(non_uk, on="stock_code", how="left")
    )
    product_summary["gmv_gbp"] = product_summary["gmv_gbp"].round(2)
    product_summary["primary_country_gmv_share"] = (
        product_summary["primary_country_gmv_gbp"]
        / product_summary["gmv_gbp"]
    ).round(6)
    product_summary["non_uk_gmv_share"] = (
        product_summary["non_uk_gmv_gbp"] / product_summary["gmv_gbp"]
    ).round(6)
    product_summary["avg_selling_price_gbp"] = (
        product_summary["gmv_gbp"] / product_summary["units_sold"]
    ).round(4)
    product_summary["first_sale_date"] = product_summary[
        "first_sale_datetime"
    ].dt.date.astype(str)
    product_summary["last_sale_date"] = product_summary[
        "last_sale_datetime"
    ].dt.date.astype(str)
    product_summary["top_countries_json"] = product_summary["stock_code"].map(
        top_countries_map
    ).map(lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    product_summary["units_rank"] = (
        product_summary["units_sold"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    product_summary["revenue_rank"] = (
        product_summary["gmv_gbp"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    product_summary["mostly_non_uk"] = product_summary["primary_country"].ne(
        "United Kingdom"
    )
    product_summary["currency"] = "GBP"
    product_summary["data_status"] = "derived_from_actual_transactions"

    product_summary = product_summary[
        [
            "stock_code",
            "description",
            "units_sold",
            "gmv_gbp",
            "order_count",
            "avg_selling_price_gbp",
            "first_sale_date",
            "last_sale_date",
            "primary_country",
            "primary_country_gmv_gbp",
            "primary_country_gmv_share",
            "non_uk_gmv_share",
            "top_countries_json",
            "units_rank",
            "revenue_rank",
            "mostly_non_uk",
            "currency",
            "data_status",
        ]
    ].sort_values(["gmv_gbp", "stock_code"], ascending=[False, True])

    daily_sales = (
        sales.groupby("sale_date", as_index=False)
        .agg(
            units_sold=("quantity", "sum"),
            order_count=("invoice_no", "nunique"),
            gmv_gbp=("line_amount_gbp", "sum"),
        )
    )
    daily_sales["gmv_gbp"] = daily_sales["gmv_gbp"].round(2)
    daily_sales["currency"] = "GBP"
    daily_sales = daily_sales.sort_values("sale_date")

    product_units_ranking = (
        product_summary.sort_values(
            ["units_sold", "gmv_gbp", "stock_code"],
            ascending=[False, False, True],
        )[
            ["stock_code", "description", "units_sold", "gmv_gbp"]
        ]
        .reset_index(drop=True)
    )
    product_units_ranking.insert(
        0, "rank", np.arange(1, len(product_units_ranking) + 1)
    )

    product_revenue_ranking = (
        product_summary.sort_values(
            ["gmv_gbp", "units_sold", "stock_code"],
            ascending=[False, False, True],
        )[
            ["stock_code", "description", "gmv_gbp", "units_sold"]
        ]
        .reset_index(drop=True)
    )
    product_revenue_ranking.insert(
        0, "rank", np.arange(1, len(product_revenue_ranking) + 1)
    )

    country_sales = (
        sales.groupby("country", as_index=False)
        .agg(
            units_sold=("quantity", "sum"),
            order_count=("invoice_no", "nunique"),
            gmv_gbp=("line_amount_gbp", "sum"),
        )
        .sort_values(["gmv_gbp", "country"], ascending=[False, True])
    )
    country_sales["gmv_gbp"] = country_sales["gmv_gbp"].round(2)
    country_sales["currency"] = "GBP"

    order_summary = (
        sales.groupby("invoice_no", as_index=False)
        .agg(
            first_sale_datetime=("invoice_datetime", "min"),
            last_sale_datetime=("invoice_datetime", "max"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
            line_count=("stock_code", "size"),
            product_count=("stock_code", "nunique"),
            units_sold=("quantity", "sum"),
            gmv_gbp=("line_amount_gbp", "sum"),
        )
        .sort_values(["first_sale_datetime", "invoice_no"])
    )
    order_summary["gmv_gbp"] = order_summary["gmv_gbp"].round(2)
    order_summary["currency"] = "GBP"

    gmv_gbp = round(float(sales["line_amount_gbp"].sum()), 2)
    units_sold = int(sales["quantity"].sum())
    order_count = int(sales["invoice_no"].nunique())
    overall_metrics = {
        "gmv_gbp": gmv_gbp,
        "units_sold": units_sold,
        "order_count": order_count,
        "aov_gbp": round(gmv_gbp / order_count, 2),
        "product_count": int(product_summary["stock_code"].nunique()),
        "country_count": int(sales["country"].nunique()),
        "period_start": period_start,
        "period_end": period_end,
        "currency": "GBP",
        "unavailable_metrics": [
            "CTR",
            "ROAS",
            "profit",
            "inventory",
            "purchase_cost",
        ],
    }

    return {
        "product_summary": product_summary,
        "daily_sales": daily_sales,
        "product_units_ranking": product_units_ranking,
        "product_revenue_ranking": product_revenue_ranking,
        "country_sales": country_sales,
        "order_summary": order_summary,
        "overall_metrics": overall_metrics,
    }


def write_processed_outputs(
    output_dir: Path | str,
    clean: pd.DataFrame,
    analytics: dict[str, Any],
    cleaning_report: dict[str, Any],
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Persist the seven processed tables and data quality report."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    files = {
        "transactions_clean": target / "transactions_clean.parquet",
        "product_summary": target / "product_summary.csv",
        "daily_sales": target / "daily_sales.csv",
        "product_units_ranking": target / "product_units_ranking.csv",
        "product_revenue_ranking": target / "product_revenue_ranking.csv",
        "country_sales": target / "country_sales.csv",
        "order_summary": target / "order_summary.csv",
        "data_quality_report": target / "data_quality_report.json",
    }

    clean.to_parquet(files["transactions_clean"], index=False)
    analytics["product_summary"].to_csv(
        files["product_summary"], index=False, encoding="utf-8"
    )
    analytics["daily_sales"].to_csv(
        files["daily_sales"], index=False, encoding="utf-8"
    )
    analytics["product_units_ranking"].to_csv(
        files["product_units_ranking"], index=False, encoding="utf-8"
    )
    analytics["product_revenue_ranking"].to_csv(
        files["product_revenue_ranking"], index=False, encoding="utf-8"
    )
    analytics["country_sales"].to_csv(
        files["country_sales"], index=False, encoding="utf-8"
    )
    analytics["order_summary"].to_csv(
        files["order_summary"], index=False, encoding="utf-8"
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": SOURCE_INFO,
        "download_metadata": source_metadata or {},
        "cleaning": cleaning_report,
        "overall_metrics": analytics["overall_metrics"],
        "output_files": {name: path.name for name, path in files.items()},
    }
    files["data_quality_report"].write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {name: str(path) for name, path in files.items()}
