from __future__ import annotations

from io import BytesIO
import json
from numbers import Integral
import os
from os import PathLike
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


DATE_COLUMN = "date"
TEXT_COLUMNS = ["sku_id", "product_name", "channel"]
NUMERIC_COLUMNS = [
    "impressions",
    "clicks",
    "orders",
    "units_sold",
    "revenue",
    "ad_spend",
]
REQUIRED_COLUMNS = [DATE_COLUMN, *TEXT_COLUMNS, *NUMERIC_COLUMNS]
CURRENCY_COLUMN = "currency"
OPTIONAL_COLUMNS = [CURRENCY_COLUMN]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURRENCY_RATES_PATH = PROJECT_ROOT / "config" / "currency_rates.json"

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "日期", "订单日期", "交易日期", "order_date", "order date"),
    "sku_id": ("sku_id", "sku", "商品编号", "商品ID", "商品id", "货号", "stock_code", "stockcode"),
    "product_name": ("product_name", "商品名称", "产品名称", "品名", "name"),
    "channel": ("channel", "销售渠道", "渠道", "平台", "platform"),
    "impressions": ("impressions", "impression", "曝光量", "曝光", "展现量", "展现"),
    "clicks": ("clicks", "click", "点击量", "点击", "点击数"),
    "orders": ("orders", "order_count", "订单量", "订单数", "成交订单数"),
    "units_sold": ("units_sold", "quantity", "销量", "销售件数", "销售数量", "件数"),
    "revenue": ("revenue", "gmv", "销售额", "销售金额", "成交金额", "金额"),
    "ad_spend": ("ad_spend", "adspend", "广告支出", "广告花费", "广告费用", "投放费用"),
}

OPTIONAL_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "currency": ("currency", "币种", "货币", "货币代码", "currency_code", "currency code"),
}

CURRENCY_ALIASES: dict[str, str] = {
    "人民币": "CNY",
    "rmb": "CNY",
    "cny": "CNY",
    "¥": "CNY",
    "￥": "CNY",
    "美元": "USD",
    "美金": "USD",
    "usd": "USD",
    "$": "USD",
    "英镑": "GBP",
    "gbp": "GBP",
    "£": "GBP",
    "欧元": "EUR",
    "eur": "EUR",
    "€": "EUR",
    "日元": "JPY",
    "jpy": "JPY",
    "円": "JPY",
    "港币": "HKD",
    "港元": "HKD",
    "hkd": "HKD",
    "韩元": "KRW",
    "krw": "KRW",
    "澳元": "AUD",
    "aud": "AUD",
    "加元": "CAD",
    "cad": "CAD",
    "新加坡元": "SGD",
    "sgd": "SGD",
}


class DataValidationError(ValueError):
    """Raised when uploaded or loaded sales data cannot be used reliably."""


def _row_numbers(mask: pd.Series, limit: int = 5) -> str:
    positions = list(mask[mask].index[:limit])
    labels: list[str] = []
    for index in positions:
        # DataFrame indices start at 0, while a CSV line starts at 1 and the header uses line 1.
        labels.append(str(int(index) + 2) if isinstance(index, Integral) else str(index))
    suffix = " 等" if int(mask.sum()) > limit else ""
    return "、".join(labels) + suffix


def _missing_mask(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return (series.isna() | text.isna() | text.eq("")).fillna(True).astype(bool)


def normalize_currency_code(value: Any) -> str | None:
    """Normalize a currency label to an uppercase ISO-like three-letter code."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.casefold()
    if lowered in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[lowered]
    upper = text.upper()
    return upper if re.fullmatch(r"[A-Z]{3}", upper) else None


def dataset_currency(data: pd.DataFrame | None) -> str | None:
    """Return the single optional dataset currency, if declared and valid."""
    if not isinstance(data, pd.DataFrame) or CURRENCY_COLUMN not in data.columns:
        return None
    values: set[str] = set()
    for value in data[CURRENCY_COLUMN].dropna().tolist():
        normalized = normalize_currency_code(value)
        if normalized:
            values.add(normalized)
    if not values:
        return None
    if len(values) > 1:
        raise DataValidationError(
            "同一数据集只能包含一种币种，检测到：" + "、".join(sorted(values))
        )
    return next(iter(values))


def load_currency_rates_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load user-supplied exchange rates; never invent a default FX rate."""
    configured = path or os.getenv("CURRENCY_RATES_FILE") or DEFAULT_CURRENCY_RATES_PATH
    rates_path = Path(configured)
    if not rates_path.is_absolute():
        rates_path = PROJECT_ROOT / rates_path
    if not rates_path.exists():
        raise DataValidationError(
            "检测到同一数据集包含多种币种，但未配置汇率文件。"
            "请通过 CURRENCY_RATES_FILE 提供显式汇率 JSON，或先按币种拆分数据。"
        )
    try:
        payload = json.loads(rates_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataValidationError("汇率文件读取或 JSON 解析失败。") from exc
    base_currency = normalize_currency_code(payload.get("base_currency"))
    raw_rates = payload.get("rates")
    if not base_currency or not isinstance(raw_rates, dict) or not raw_rates:
        raise DataValidationError(
            "汇率文件必须包含 base_currency 和 rates 对象，例如 "
            '{"base_currency":"CNY","rates":{"CNY":1,"USD":7.2}}。'
        )
    rates: dict[str, float] = {}
    for raw_code, raw_rate in raw_rates.items():
        code = normalize_currency_code(raw_code)
        try:
            rate = float(raw_rate)
        except (TypeError, ValueError):
            rate = 0.0
        if not code or rate <= 0:
            raise DataValidationError(
                "汇率文件包含无效币种或非正数汇率；汇率必须明确且大于 0。"
            )
        rates[code] = rate
    if base_currency not in rates:
        raise DataValidationError("汇率文件 rates 必须包含 base_currency。")
    return {"base_currency": base_currency, "rates": rates, "path": str(rates_path)}


def convert_mixed_currency_amounts(
    frame: pd.DataFrame,
    *,
    rates_path: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Convert revenue/ad_spend to one explicit reporting currency using user rates."""
    if CURRENCY_COLUMN not in frame.columns:
        return frame, None
    normalized_currencies: list[str | None] = [
        normalize_currency_code(value) for value in frame[CURRENCY_COLUMN].tolist()
    ]
    if any(value is None for value in normalized_currencies):
        return frame, None
    unique_currencies = sorted({str(value) for value in normalized_currencies})
    if len(unique_currencies) <= 1:
        return frame, None

    config = load_currency_rates_config(rates_path)
    rates: dict[str, float] = config["rates"]
    requested_reporting = os.getenv("REPORTING_CURRENCY") or config["base_currency"]
    reporting_currency = normalize_currency_code(requested_reporting)
    if not reporting_currency:
        raise DataValidationError("REPORTING_CURRENCY 不是有效币种代码。")
    missing_rates = sorted(
        currency
        for currency in [*unique_currencies, reporting_currency]
        if currency not in rates
    )
    if missing_rates:
        raise DataValidationError(
            "汇率文件缺少以下币种，无法完成显式换算："
            + "、".join(missing_rates)
            + "。请补充汇率或按币种拆分数据。"
        )

    reporting_rate = rates[reporting_currency]
    factors = [
        rates[str(currency)] / reporting_rate for currency in normalized_currencies
    ]
    converted = frame.copy()
    converted["source_currency"] = normalized_currencies
    converted["source_revenue"] = frame["revenue"].to_numpy()
    converted["source_ad_spend"] = frame["ad_spend"].to_numpy()
    converted["exchange_rate"] = factors
    converted["revenue"] = pd.to_numeric(frame["revenue"], errors="coerce") * pd.Series(
        factors, index=frame.index
    )
    converted["ad_spend"] = pd.to_numeric(
        frame["ad_spend"], errors="coerce"
    ) * pd.Series(factors, index=frame.index)
    converted[CURRENCY_COLUMN] = reporting_currency
    conversion = {
        "reporting_currency": reporting_currency,
        "source_currencies": unique_currencies,
        "rates_to_reporting_currency": {
            currency: round(rates[currency] / reporting_rate, 10)
            for currency in unique_currencies
        },
        "converted_columns": ["revenue", "ad_spend"],
        "preserved_original_columns": ["source_currency", "source_revenue", "source_ad_spend", "exchange_rate"],
        "rates_file": config["path"],
    }
    return converted, conversion


def validate_sales_data(
    data: pd.DataFrame, *, allow_empty: bool = False
) -> pd.DataFrame:
    """Validate sales data and return a cleaned copy without filling invalid values."""
    if not isinstance(data, pd.DataFrame):
        raise DataValidationError("销售数据必须是 Pandas DataFrame。")

    frame = data.copy()
    frame.columns = [str(column).strip() for column in frame.columns]

    duplicated_columns = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated_columns:
        raise DataValidationError(
            f"CSV 存在重复字段：{'、'.join(duplicated_columns)}。"
        )

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise DataValidationError(
            f"CSV 缺少必要字段：{'、'.join(missing_columns)}。"
        )

    if frame.empty:
        if allow_empty:
            return frame
        raise DataValidationError("CSV 中没有销售数据。")

    missing_by_column: list[str] = []
    for column in REQUIRED_COLUMNS:
        missing = _missing_mask(frame[column])
        if missing.any():
            missing_by_column.append(f"{column}（第 {_row_numbers(missing)} 行）")
    if missing_by_column:
        raise DataValidationError(
            "以下字段存在缺失值：" + "；".join(missing_by_column) + "。"
        )

    parsed_dates = pd.to_datetime(
        frame[DATE_COLUMN], errors="coerce", format="mixed"
    )
    invalid_dates = parsed_dates.isna()
    if invalid_dates.any():
        raise DataValidationError(
            f"date 字段存在无法识别的日期（第 {_row_numbers(invalid_dates)} 行），"
            "请使用如 2026-01-15 的有效日期。"
        )
    frame[DATE_COLUMN] = parsed_dates.dt.normalize()

    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype("string").str.strip()

    for column in NUMERIC_COLUMNS:
        numeric_values = pd.to_numeric(frame[column], errors="coerce")
        invalid_numbers = numeric_values.isna()
        if invalid_numbers.any():
            raise DataValidationError(
                f"{column} 字段存在非数字内容（第 {_row_numbers(invalid_numbers)} 行）。"
            )

        infinite_values = ~np.isfinite(numeric_values)
        if infinite_values.any():
            raise DataValidationError(
                f"{column} 字段存在无限值（第 {_row_numbers(infinite_values)} 行）。"
            )

        negative_values = numeric_values < 0
        if negative_values.any():
            raise DataValidationError(
                f"{column} 字段不能为负数（第 {_row_numbers(negative_values)} 行）。"
            )

        frame[column] = numeric_values.astype(float)

    if CURRENCY_COLUMN in frame.columns:
        missing_currency = _missing_mask(frame[CURRENCY_COLUMN])
        if missing_currency.any():
            raise DataValidationError(
                f"currency 字段存在缺失值（第 {_row_numbers(missing_currency)} 行）。"
            )
        normalized_currency: list[str] = []
        invalid_currency_rows: list[int] = []
        for index, value in frame[CURRENCY_COLUMN].items():
            normalized = normalize_currency_code(value)
            if normalized is None:
                invalid_currency_rows.append(int(index) + 2)
                normalized_currency.append("")
            else:
                normalized_currency.append(normalized)
        if invalid_currency_rows:
            labels = "、".join(str(item) for item in invalid_currency_rows[:5])
            suffix = " 等" if len(invalid_currency_rows) > 5 else ""
            raise DataValidationError(
                f"currency 字段存在无法识别的币种（第 {labels}{suffix} 行），"
                "请使用 CNY、USD、GBP 等三字母币种代码或常见中文币种名称。"
            )
        unique_currency = sorted(set(normalized_currency))
        if len(unique_currency) > 1:
            raise DataValidationError(
                "同一数据集只能包含一种币种，检测到："
                + "、".join(unique_currency)
                + "。请先按币种拆分数据后再上传。"
            )
        frame[CURRENCY_COLUMN] = pd.Series(normalized_currency, index=frame.index)

    return frame


def load_sales_csv(
    source: str | PathLike[str] | Any,
) -> pd.DataFrame:
    """Read a CSV from a path or file-like object and validate its contents."""
    try:
        frame = pd.read_csv(source, encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise DataValidationError(f"找不到 CSV 文件：{source}") from exc
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("CSV 文件为空。") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"CSV 格式解析失败：{exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError("CSV 编码无法识别，请使用 UTF-8 编码。") from exc
    except OSError as exc:
        raise DataValidationError(f"CSV 文件读取失败：{exc}") from exc

    return validate_sales_data(frame)


def _source_suffix(source: Any, filename: str | None) -> str:
    if filename:
        return Path(filename).suffix.lower()
    if isinstance(source, (str, PathLike)):
        return Path(source).suffix.lower()
    return ".csv"


def _read_source_bytes(source: Any) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, PathLike)):
        try:
            return Path(source).read_bytes()
        except OSError as exc:
            raise DataValidationError(f"文件读取失败：{exc}") from exc
    if hasattr(source, "getvalue"):
        try:
            return source.getvalue()
        except Exception as exc:
            raise DataValidationError(f"上传文件读取失败：{exc}") from exc
    if hasattr(source, "read"):
        try:
            return source.read()
        except Exception as exc:
            raise DataValidationError(f"上传文件读取失败：{exc}") from exc
    raise DataValidationError("不支持的数据源，请提供 CSV 或 XLSX 文件路径/字节流。")


def list_excel_sheets(source: Any, filename: str | None = None) -> list[str]:
    """Return worksheet names for XLSX files; CSV returns an empty list."""
    suffix = _source_suffix(source, filename)
    if suffix == ".csv":
        return []
    if suffix != ".xlsx":
        raise DataValidationError("当前仅支持 .csv 和 .xlsx 文件；.xls 请先另存为 .xlsx。")
    try:
        workbook = pd.ExcelFile(BytesIO(_read_source_bytes(source)), engine="openpyxl")
    except Exception as exc:
        raise DataValidationError(f"Excel 文件读取失败：{exc}") from exc
    names = [str(name) for name in workbook.sheet_names]
    workbook.close()
    if not names:
        raise DataValidationError("Excel 文件中没有工作表。")
    return names


def read_sales_upload(
    source: Any,
    *,
    filename: str | None = None,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a raw CSV/XLSX table without assuming canonical column names."""
    suffix = _source_suffix(source, filename)
    content = _read_source_bytes(source)
    if not content:
        raise DataValidationError("上传文件为空。")
    if suffix == ".csv":
        errors: list[str] = []
        frame = None
        encoding_used = None
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                frame = pd.read_csv(BytesIO(content), encoding=encoding)
                encoding_used = encoding
                break
            except UnicodeDecodeError as exc:
                errors.append(f"{encoding}: {exc}")
            except pd.errors.EmptyDataError as exc:
                raise DataValidationError("CSV 文件为空。") from exc
            except pd.errors.ParserError as exc:
                raise DataValidationError(f"CSV 格式解析失败：{exc}") from exc
        if frame is None:
            raise DataValidationError(
                "CSV 编码无法识别，无法用 UTF-8 或 GB18030 解码；请另存为 UTF-8 编码。"
            )
        frame.columns = [str(column).strip() for column in frame.columns]
        if frame.dropna(how="all").empty:
            raise DataValidationError("CSV 中没有销售数据。")
        return frame, {
            "source_format": "csv",
            "encoding": encoding_used,
            "sheet_name": None,
        }

    if suffix != ".xlsx":
        raise DataValidationError("当前仅支持 .csv 和 .xlsx 文件；.xls 请先另存为 .xlsx。")
    try:
        workbook = pd.ExcelFile(BytesIO(content), engine="openpyxl")
        selected_sheet = sheet_name or workbook.sheet_names[0]
        if selected_sheet not in workbook.sheet_names:
            raise DataValidationError(f"Excel 工作表不存在：{selected_sheet}")
        frame = pd.read_excel(workbook, sheet_name=selected_sheet, engine="openpyxl")
        workbook.close()
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"Excel 文件读取失败：{exc}") from exc
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.dropna(how="all").empty:
        raise DataValidationError(f"Excel 工作表“{selected_sheet}”中没有销售数据。")
    return frame, {
        "source_format": "xlsx",
        "encoding": None,
        "sheet_name": str(selected_sheet),
    }


def _header_key(column: Any) -> str:
    return re.sub(r"[\s_\-/\.()（）:：]+", "", str(column).strip().lower())


def detect_column_mapping(columns: Any) -> dict[str, Any]:
    """Match common Chinese/English headers to canonical upload columns."""
    original_columns = [str(column).strip() for column in columns]
    mapping: dict[str, str] = {}
    missing: list[str] = []
    ambiguous: dict[str, list[str]] = {}
    for canonical in REQUIRED_COLUMNS:
        canonical_key = _header_key(canonical)
        exact = [column for column in original_columns if _header_key(column) == canonical_key]
        if len(exact) == 1:
            mapping[canonical] = exact[0]
            continue
        if len(exact) > 1:
            ambiguous[canonical] = exact
            continue
        aliases = {_header_key(alias) for alias in COLUMN_ALIASES[canonical]}
        candidates = [column for column in original_columns if _header_key(column) in aliases]
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) == 1:
            mapping[canonical] = candidates[0]
        elif len(candidates) > 1:
            ambiguous[canonical] = candidates
        else:
            missing.append(canonical)
    for canonical in OPTIONAL_COLUMNS:
        canonical_key = _header_key(canonical)
        exact = [column for column in original_columns if _header_key(column) == canonical_key]
        if len(exact) == 1:
            mapping[canonical] = exact[0]
            continue
        if len(exact) > 1:
            ambiguous[canonical] = exact
            continue
        aliases = {_header_key(alias) for alias in OPTIONAL_COLUMN_ALIASES[canonical]}
        candidates = [column for column in original_columns if _header_key(column) in aliases]
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) == 1:
            mapping[canonical] = candidates[0]
        elif len(candidates) > 1:
            ambiguous[canonical] = candidates
    used = set(mapping.values())
    unrecognized = [column for column in original_columns if column not in used]
    return {
        "mapping": mapping,
        "missing": missing,
        "ambiguous": ambiguous,
        "unrecognized_columns": unrecognized,
    }


def normalize_sales_dataframe(
    raw_table: pd.DataFrame,
    column_mapping: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply explicit/canonical mapping, remove empty/duplicate rows and validate."""
    if not isinstance(raw_table, pd.DataFrame):
        raise DataValidationError("上传内容必须是表格。")
    frame = raw_table.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    if column_mapping is None:
        detected = detect_column_mapping(frame.columns)
        if detected["missing"] or detected["ambiguous"]:
            raise DataValidationError(
                "字段无法自动映射，请明确选择字段映射："
                f"缺少 {detected['missing']}，歧义 {detected['ambiguous']}"
            )
        mapping = dict(detected["mapping"])
    else:
        mapping = {str(key): str(value) for key, value in column_mapping.items() if value}

    missing = [column for column in REQUIRED_COLUMNS if column not in mapping]
    if missing:
        raise DataValidationError(f"字段映射后仍缺少必要字段：{'、'.join(missing)}。")
    unavailable = [column for column in mapping if mapping[column] not in frame.columns]
    if unavailable:
        raise DataValidationError(
            "字段映射引用了不存在的原始列："
            + "；".join(f"{column}→{mapping[column]}" for column in unavailable)
        )
    duplicated_sources = sorted(
        {source for source in mapping.values() if list(mapping.values()).count(source) > 1}
    )
    if duplicated_sources:
        raise DataValidationError(
            "字段映射不能把同一原始列映射到多个字段：" + "、".join(duplicated_sources)
        )

    source_rows = len(frame)
    text_frame = frame.astype("string")
    non_blank_cells = frame.notna() & text_frame.apply(
        lambda series: series.str.strip().ne("")
    )
    non_empty_mask = non_blank_cells.fillna(False).any(axis=1)
    frame = frame.loc[non_empty_mask].copy()
    removed_empty_rows = source_rows - len(frame)
    if frame.empty:
        raise DataValidationError("文件中没有有效的销售数据行。")

    mapped_sources = set(mapping.values())
    extra_columns = [
        column for column in frame.columns if column not in mapped_sources
    ]
    canonical_data = {
        canonical: frame[mapping[canonical]].to_numpy() for canonical in REQUIRED_COLUMNS
    }
    for optional in OPTIONAL_COLUMNS:
        if optional in mapping:
            canonical_data[optional] = frame[mapping[optional]].to_numpy()
    for column in extra_columns:
        canonical_data[column] = frame[column].to_numpy()
    canonical_frame = pd.DataFrame(canonical_data)
    canonical_frame, currency_conversion = convert_mixed_currency_amounts(canonical_frame)
    validated = validate_sales_data(canonical_frame)
    duplicate_mask = validated.duplicated(keep="first")
    removed_duplicate_rows = int(duplicate_mask.sum())
    cleaned = validated.loc[~duplicate_mask].copy().reset_index(drop=True)
    report = {
        "source_rows": source_rows,
        "output_rows": int(len(cleaned)),
        "removed_empty_rows": int(removed_empty_rows),
        "removed_duplicate_rows": removed_duplicate_rows,
        "column_mapping": mapping,
        "unrecognized_columns_preserved": extra_columns,
        "currency": dataset_currency(cleaned),
        "currency_conversion": currency_conversion,
    }
    return cleaned, report


def load_sales_upload(
    source: Any,
    *,
    filename: str | None = None,
    sheet_name: str | None = None,
    column_mapping: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read, map, clean and validate a user CSV/XLSX upload."""
    raw, source_info = read_sales_upload(source, filename=filename, sheet_name=sheet_name)
    mapping = column_mapping
    if mapping is None:
        detected = detect_column_mapping(raw.columns)
        if detected["missing"] or detected["ambiguous"]:
            details = []
            if detected["missing"]:
                details.append("未识别字段：" + "、".join(detected["missing"]))
            if detected["ambiguous"]:
                details.append(
                    "存在歧义字段："
                    + "、".join(f"{key}->{value}" for key, value in detected["ambiguous"].items())
                )
            raise DataValidationError("字段识别失败：" + "；".join(details))
        mapping = detected["mapping"]
    cleaned, report = normalize_sales_dataframe(raw, mapping)
    report.update(source_info)
    return cleaned, report


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def calculate_metrics(data: pd.DataFrame) -> dict[str, float | None]:
    """Calculate aggregate operating metrics for the supplied rows."""
    frame = validate_sales_data(data, allow_empty=True)

    gmv = float(frame["revenue"].sum()) if not frame.empty else 0.0
    units_sold = float(frame["units_sold"].sum()) if not frame.empty else 0.0
    orders = float(frame["orders"].sum()) if not frame.empty else 0.0
    impressions = float(frame["impressions"].sum()) if not frame.empty else 0.0
    clicks = float(frame["clicks"].sum()) if not frame.empty else 0.0
    ad_spend = float(frame["ad_spend"].sum()) if not frame.empty else 0.0

    return {
        "gmv": gmv,
        "units_sold": units_sold,
        "orders": orders,
        "impressions": impressions,
        "clicks": clicks,
        "ad_spend": ad_spend,
        "ctr": _safe_ratio(clicks, impressions),
        "cvr": _safe_ratio(orders, clicks),
        "aov": _safe_ratio(gmv, orders),
        "roas": _safe_ratio(gmv, ad_spend),
    }


def previous_period_bounds(
    start_date: Any, end_date: Any
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the inclusive dates of the equal-length period immediately before the selection."""
    try:
        start = pd.Timestamp(start_date).normalize()
        end = pd.Timestamp(end_date).normalize()
    except (TypeError, ValueError) as exc:
        raise DataValidationError("日期范围格式无效。") from exc

    if pd.isna(start) or pd.isna(end):
        raise DataValidationError("日期范围格式无效。")
    if start > end:
        raise DataValidationError("开始日期不能晚于结束日期。")

    period_days = (end - start).days + 1
    previous_end = start - pd.Timedelta(days=1)
    previous_start = previous_end - pd.Timedelta(days=period_days - 1)
    return previous_start, previous_end


def calculate_gmv_change_rate(
    current_data: pd.DataFrame, previous_data: pd.DataFrame
) -> float | None:
    """Calculate GMV period-over-period change; return None if the base is zero."""
    current_gmv = calculate_metrics(current_data)["gmv"]
    previous_gmv = calculate_metrics(previous_data)["gmv"]
    if previous_gmv is None or previous_gmv == 0:
        return None
    return float((current_gmv - previous_gmv) / previous_gmv)


def build_analysis_statistics(
    current_data: pd.DataFrame,
    previous_data: pd.DataFrame,
    *,
    period_start: Any,
    period_end: Any,
    previous_period_start: Any,
    previous_period_end: Any,
    selected_products: list[str] | None = None,
    selected_channels: list[str] | None = None,
) -> dict[str, Any]:
    """Build JSON-compatible statistics for AI analysis from Python-computed metrics."""
    current_metrics = calculate_metrics(current_data)
    previous_metrics = calculate_metrics(previous_data)

    product_rows: list[dict[str, Any]] = []
    for product_name, group in current_data.groupby("product_name", sort=True):
        product_rows.append(
            {"product_name": str(product_name), **calculate_metrics(group)}
        )

    channel_rows: list[dict[str, Any]] = []
    for channel, group in current_data.groupby("channel", sort=True):
        channel_rows.append({"channel": str(channel), **calculate_metrics(group)})

    product_rows.sort(key=lambda row: row["gmv"], reverse=True)
    channel_rows.sort(key=lambda row: row["gmv"], reverse=True)

    products = (
        list(selected_products)
        if selected_products is not None
        else sorted(current_data["product_name"].unique().tolist())
    )
    channels = (
        list(selected_channels)
        if selected_channels is not None
        else sorted(current_data["channel"].unique().tolist())
    )

    start = pd.Timestamp(period_start).normalize()
    end = pd.Timestamp(period_end).normalize()
    previous_start = pd.Timestamp(previous_period_start).normalize()
    previous_end = pd.Timestamp(previous_period_end).normalize()

    return {
        "analysis_period": {
            "start_date": start.date().isoformat(),
            "end_date": end.date().isoformat(),
            "days": (end - start).days + 1,
        },
        "comparison_period": {
            "start_date": previous_start.date().isoformat(),
            "end_date": previous_end.date().isoformat(),
            "days": (previous_end - previous_start).days + 1,
        },
        "filters": {
            "products": products,
            "channels": channels,
        },
        "currency": dataset_currency(current_data),
        "overall_metrics": current_metrics,
        "previous_period_metrics": previous_metrics,
        "gmv_change_rate": calculate_gmv_change_rate(current_data, previous_data),
        "by_product": product_rows,
        "by_channel": channel_rows,
    }
