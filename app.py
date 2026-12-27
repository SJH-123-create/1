from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta
from io import BytesIO

from dotenv import load_dotenv
import pandas as pd
import plotly.express as px
import streamlit as st

from config import APP_TITLE, BASE_DIR, SAMPLE_DATA_PATH
from services.agent_run_service import AgentRunService
from services.agent_service import AgentError, build_dataset_context
from services.data_service import (
    DataValidationError,
    calculate_gmv_change_rate,
    calculate_metrics,
    dataset_currency,
    detect_column_mapping,
    list_excel_sheets,
    normalize_sales_dataframe,
    previous_period_bounds,
    read_sales_upload,
)
from services.knowledge_management_service import (
    VERIFICATION_STATUSES,
    VERIFICATION_STATUS_LABELS,
    KnowledgeManagementError,
    approve_knowledge_change_request,
    catalog_summary,
    delete_knowledge_document,
    list_knowledge_documents,
    load_knowledge_documents,
    reject_knowledge_change_request,
    rollback_knowledge_document,
    submit_knowledge_change_request,
    sync_product_knowledge_index,
    upsert_knowledge_document,
)
from services.llm_service import (
    LLMConfigurationError,
    LLMServiceError,
)
from services.logging_service import (
    log_event,
    monitoring_summary,
    read_log_events,
    redact_sensitive_text,
)
from services.persistence_service import AppRepository, PersistenceError
from services.product_knowledge_service import ALLOWED_KNOWLEDGE_TYPES
from services.report_pdf_service import (
    PDF_MIME_TYPE,
    ReportPDFError,
    build_report_pdf_filename,
    generate_analysis_report_pdf,
)


ORIGINAL_FIVE_PRODUCT_SKU_IDS = frozenset(
    {"OIL-500", "OIL-1000", "CARE-SHAMPOO", "CARE-CONDITIONER", "SOAP-001"}
)


st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def _money(value: float, currency: str | None = None) -> str:
    return f"{value:,.2f} {currency}" if currency else f"{value:,.2f}"


def _number(value: float) -> str:
    return f"{value:,.0f}"


def _ratio(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _change_rate(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:+.2%}"


def _register_mapped_upload(
    repository: AppRepository,
    user_id: int,
    *,
    filename: str,
    raw_table: pd.DataFrame,
    column_mapping: dict[str, str],
    source_info: dict,
):
    cleaned, cleaning_report = normalize_sales_dataframe(raw_table, column_mapping)
    cleaning_report.update(source_info)
    normalized_bytes = cleaned.to_csv(index=False).encode("utf-8")
    dataset = repository.register_dataset(
        user_id,
        name=filename,
        content_bytes=normalized_bytes,
        sales_data=cleaned,
        source_filename=filename,
        source_format=str(source_info.get("source_format") or "csv"),
        column_mapping=cleaning_report.get("column_mapping"),
        cleaning_report=cleaning_report,
    )
    return dataset, cleaning_report


def _uses_original_five_products(sales_data: pd.DataFrame) -> bool:
    if sales_data.empty or "sku_id" not in sales_data.columns:
        return False
    sku_ids = frozenset(
        sales_data["sku_id"].dropna().astype(str).str.strip().tolist()
    )
    return sku_ids == ORIGINAL_FIVE_PRODUCT_SKU_IDS


def _render_knowledge_admin_panel(
    repository: AppRepository,
    user: dict,
    records: list[dict],
    *,
    can_publish: bool = True,
) -> None:
    panel_title = "知识库管理（管理员）" if can_publish else "知识变更提交（编辑者）"
    with st.expander(panel_title, expanded=False):
        st.caption(
            "管理员可直接保存、删除或回滚并同步 Chroma，编辑者的操作会提交给管理员审批。"
            "普通用户看不到本面板。"
        )
        by_id = {str(record.get("document_id")): record for record in records}
        document_ids = list(by_id)
        tabs = st.tabs(["新增/修改", "删除", "历史与回滚"])

        with tabs[0]:
            selected_edit_id = st.selectbox(
                "选择要编辑的文档",
                options=["__new__"] + document_ids,
                format_func=lambda value: (
                    "新建知识文档" if value == "__new__" else value
                ),
                key="knowledge_admin_edit_target",
            )
            existing = by_id.get(selected_edit_id, {})
            is_new = selected_edit_id == "__new__"
            defaults = {
                "document_id": "" if is_new else selected_edit_id,
                "title": existing.get("title", ""),
                "product_name": existing.get("product_name", ""),
                "product_category": existing.get("product_category", ""),
                "product_id": existing.get("product_id") or "",
                "brand": existing.get("brand") or "",
                "source_name": existing.get("source_name", ""),
                "source_url": existing.get("source_url") or "",
                "publish_date": existing.get("publish_date") or "",
                "retrieved_date": existing.get("retrieved_date") or datetime.now().date().isoformat(),
                "content": existing.get("content", ""),
                "knowledge_type": existing.get("knowledge_type", ALLOWED_KNOWLEDGE_TYPES[0]),
                "verification_status": existing.get(
                    "verification_status", VERIFICATION_STATUSES[0]
                ),
            }
            form_prefix = f"knowledge_admin_edit_{selected_edit_id}"
            with st.form(f"knowledge_admin_edit_form_{selected_edit_id}"):
                edit_columns = st.columns(2)
                document_id = edit_columns[0].text_input(
                    "document_id",
                    value=defaults["document_id"],
                    disabled=not is_new,
                    key=f"{form_prefix}_document_id",
                )
                title = edit_columns[1].text_input(
                    "标题", value=defaults["title"], key=f"{form_prefix}_title"
                )
                product_name = edit_columns[0].text_input(
                    "商品/品类名称",
                    value=defaults["product_name"],
                    key=f"{form_prefix}_product",
                )
                product_category = edit_columns[1].text_input(
                    "商品类别",
                    value=defaults["product_category"],
                    key=f"{form_prefix}_category",
                )
                product_id = edit_columns[0].text_input(
                    "product_id（可选）",
                    value=defaults["product_id"],
                    key=f"{form_prefix}_product_id",
                )
                brand = edit_columns[1].text_input(
                    "品牌（可选）",
                    value=defaults["brand"],
                    key=f"{form_prefix}_brand",
                )
                knowledge_type = edit_columns[0].selectbox(
                    "知识类型",
                    options=list(ALLOWED_KNOWLEDGE_TYPES),
                    index=list(ALLOWED_KNOWLEDGE_TYPES).index(defaults["knowledge_type"]),
                    key=f"{form_prefix}_type",
                )
                verification_status = edit_columns[1].selectbox(
                    "验证状态",
                    options=list(VERIFICATION_STATUSES),
                    index=list(VERIFICATION_STATUSES).index(defaults["verification_status"]),
                    format_func=lambda value: VERIFICATION_STATUS_LABELS.get(value, value),
                    key=f"{form_prefix}_status",
                )
                source_name = edit_columns[0].text_input(
                    "来源名称",
                    value=defaults["source_name"],
                    key=f"{form_prefix}_source_name",
                )
                source_url = edit_columns[1].text_input(
                    "来源 URL（外部来源必填 HTTPS）",
                    value=defaults["source_url"],
                    key=f"{form_prefix}_source_url",
                )
                publish_date = edit_columns[0].text_input(
                    "来源发布日期（YYYY 或 YYYY-MM-DD，可选）",
                    value=defaults["publish_date"],
                    key=f"{form_prefix}_publish_date",
                )
                retrieved_date = edit_columns[1].text_input(
                    "核对日期（YYYY-MM-DD）",
                    value=defaults["retrieved_date"],
                    key=f"{form_prefix}_retrieved_date",
                )
                content = st.text_area(
                    "知识正文",
                    value=defaults["content"],
                    height=220,
                    key=f"{form_prefix}_content",
                )
                save_submitted = st.form_submit_button(
                    "保存并同步知识索引" if can_publish else "提交新增/修改审批申请",
                    key=f"knowledge_admin_save_{selected_edit_id}",
                )
            if save_submitted:
                record = {
                    "document_id": document_id.strip(),
                    "title": title.strip(),
                    "content": content.strip(),
                    "product_name": product_name.strip(),
                    "product_category": product_category.strip(),
                    "knowledge_type": knowledge_type,
                    "source_name": source_name.strip(),
                    "source_url": source_url.strip() or None,
                    "publish_date": publish_date.strip() or None,
                    "retrieved_date": retrieved_date.strip(),
                    "verification_status": verification_status,
                }
                if product_id.strip():
                    record["product_id"] = product_id.strip()
                if brand.strip():
                    record["brand"] = brand.strip()
                if can_publish:
                    try:
                        action, stored = upsert_knowledge_document(
                            record,
                            repository=repository,
                            actor_user_id=int(user["id"]),
                            actor_username=str(user["username"]),
                        )
                    except KnowledgeManagementError as exc:
                        st.error(f"知识文档校验失败：{exc}")
                    else:
                        try:
                            sync_product_knowledge_index()
                        except Exception as exc:
                            st.warning(
                                f"知识源已{('创建' if action == 'created' else '更新')}为 v{stored.get('version')}，"
                                f"但 Chroma 同步失败：{exc}。请运行重建索引脚本。"
                            )
                        else:
                            st.success(
                                f"知识文档已{('创建' if action == 'created' else '更新')}，"
                                f"当前版本 v{stored.get('version')}，Chroma 已同步。"
                            )
                            st.rerun()
                else:
                    try:
                        request = submit_knowledge_change_request(
                            action="upsert",
                            proposed_record=record,
                            repository=repository,
                            submitted_by_user_id=int(user["id"]),
                            submitted_by_username=str(user["username"]),
                        )
                    except KnowledgeManagementError as exc:
                        st.error(f"知识变更申请校验失败：{exc}")
                    else:
                        st.success(
                            f"已提交新增/修改审批申请 {request['request_id']}，等待其他管理员审批。"
                        )

        with tabs[1]:
            delete_candidates = list(records)
            if not delete_candidates:
                st.caption("当前没有可删除的知识文档。")
            else:
                with st.form("knowledge_admin_delete_form"):
                    selected_delete_id = st.selectbox(
                        "选择要删除的文档",
                        options=[str(record["document_id"]) for record in delete_candidates],
                        key="knowledge_admin_delete_target",
                    )
                    delete_confirmed = st.checkbox(
                        "我确认删除该共享知识文档，并记录删除版本",
                        key="knowledge_admin_delete_confirm",
                    )
                    delete_submitted = st.form_submit_button(
                        "删除并同步知识索引" if can_publish else "提交删除审批申请",
                        key="knowledge_admin_delete_submit",
                    )
                if delete_submitted:
                    if not delete_confirmed:
                        st.error("请先勾选删除确认。")
                    elif can_publish:
                        try:
                            removed = delete_knowledge_document(
                                selected_delete_id,
                                repository=repository,
                                actor_user_id=int(user["id"]),
                                actor_username=str(user["username"]),
                            )
                        except KnowledgeManagementError as exc:
                            st.error(f"删除失败：{exc}")
                        else:
                            try:
                                sync_product_knowledge_index()
                            except Exception as exc:
                                st.warning(
                                    f"已删除 {removed['document_id']}，但 Chroma 同步失败：{exc}。请运行重建索引脚本。"
                                )
                            else:
                                st.success(f"已删除 {removed['document_id']}，Chroma 已同步。")
                                st.rerun()
                    else:
                        try:
                            request = submit_knowledge_change_request(
                                action="delete",
                                document_id=selected_delete_id,
                                repository=repository,
                                submitted_by_user_id=int(user["id"]),
                                submitted_by_username=str(user["username"]),
                            )
                        except KnowledgeManagementError as exc:
                            st.error(f"删除申请提交失败：{exc}")
                        else:
                            st.success(
                                f"已提交删除审批申请 {request['request_id']}，等待其他管理员审批。"
                            )

        with tabs[2]:
            history_ids = list(by_id) or document_ids
            if not history_ids:
                st.caption("当前没有知识文档版本记录。")
            else:
                selected_history_id = st.selectbox(
                    "查看历史版本",
                    options=history_ids,
                    key="knowledge_admin_history_target",
                )
                versions = repository.list_knowledge_versions(selected_history_id)
                if not versions:
                    st.caption("该文档暂无已记录版本；首次修改时会自动记录基线版本。")
                else:
                    st.dataframe(
                        [
                            {
                                "版本": item["version"],
                                "操作": item["action"],
                                "操作人": item.get("actor_username") or "—",
                                "时间": item["created_at"],
                                "可恢复正文": isinstance(item.get("record"), dict),
                            }
                            for item in versions
                        ],
                        hide_index=True,
                        width="stretch",
                    )
                    restorable = [
                        item for item in versions if isinstance(item.get("record"), dict)
                    ]
                    if restorable:
                        with st.form("knowledge_admin_rollback_form"):
                            target_version = st.selectbox(
                                "选择回滚目标版本",
                                options=[int(item["version"]) for item in restorable],
                                format_func=lambda value: f"v{value}",
                                key="knowledge_admin_rollback_target",
                            )
                            rollback_submitted = st.form_submit_button(
                                "回滚为当前版本并同步索引"
                                if can_publish
                                else "提交回滚审批申请",
                                key="knowledge_admin_rollback_submit",
                            )
                        if rollback_submitted and can_publish:
                            try:
                                restored = rollback_knowledge_document(
                                    selected_history_id,
                                    target_version,
                                    repository=repository,
                                    actor_user_id=int(user["id"]),
                                    actor_username=str(user["username"]),
                                )
                            except KnowledgeManagementError as exc:
                                st.error(f"回滚失败：{exc}")
                            else:
                                try:
                                    sync_product_knowledge_index()
                                except Exception as exc:
                                    st.warning(
                                        f"已回滚为 v{restored.get('version')}，但 Chroma 同步失败：{exc}。"
                                    )
                                else:
                                    st.success(
                                        f"已回滚并生成新版本 v{restored.get('version')}，Chroma 已同步。"
                                    )
                                    st.rerun()
                        elif rollback_submitted:
                            try:
                                request = submit_knowledge_change_request(
                                    action="rollback",
                                    document_id=selected_history_id,
                                    target_version=int(target_version),
                                    repository=repository,
                                    submitted_by_user_id=int(user["id"]),
                                    submitted_by_username=str(user["username"]),
                                )
                            except KnowledgeManagementError as exc:
                                st.error(f"回滚申请提交失败：{exc}")
                            else:
                                st.success(
                                    f"已提交回滚审批申请 {request['request_id']}，等待其他管理员审批。"
                                )


def _render_knowledge_approval_panel(repository: AppRepository, user: dict) -> None:
    notice = st.session_state.pop("knowledge_review_notice", None)
    if notice:
        st.success(notice)
    pending = repository.list_knowledge_change_requests(status="pending", limit=100)
    with st.expander("知识变更审批（管理员）", expanded=False):
        st.caption(
            "编辑者或其他管理员提交的变更在此审批；提交人与审批人不能相同。"
            "批准后执行变更、记录版本并同步 Chroma。"
        )
        if not pending:
            st.caption("当前没有待审批的知识变更申请。")
            return
        st.dataframe(
            [
                {
                    "申请编号": item["request_id"],
                    "动作": item["action"],
                    "文档": item["document_id"],
                    "提交人": item["submitted_by_username"],
                    "提交时间": item["submitted_at"],
                }
                for item in pending
            ],
            hide_index=True,
            width="stretch",
        )
        request_map = {item["request_id"]: item for item in pending}
        selected_request_id = st.selectbox(
            "选择待审批申请",
            options=list(request_map),
            format_func=lambda value: (
                f"{value} · {request_map[value]['action']} · {request_map[value]['document_id']}"
            ),
            key="knowledge_approval_target",
        )
        request = request_map[selected_request_id]
        st.markdown("**申请详情**")
        st.write(
            f"动作：`{request['action']}` ｜ 文档：`{request['document_id']}` ｜ "
            f"提交人：`{request['submitted_by_username']}`"
        )
        if request["action"] == "upsert":
            proposed = request.get("proposed_record") or {}
            st.write(f"标题：{proposed.get('title', '—')}")
            st.write(f"商品/范围：{proposed.get('product_name', '—')} · {proposed.get('product_category', '—')}")
            st.write(f"验证状态：{VERIFICATION_STATUS_LABELS.get(proposed.get('verification_status'), proposed.get('verification_status', '—'))}")
            st.text_area(
                "拟发布正文预览",
                value=str(proposed.get("content") or ""),
                height=180,
                disabled=True,
                key=f"knowledge_approval_preview_{selected_request_id}",
            )
        elif request["action"] == "rollback":
            st.write(f"目标回滚版本：v{request.get('target_version')}")
        review_note = st.text_area(
            "审批备注（可选）",
            key=f"knowledge_review_note_{selected_request_id}",
        )
        action_columns = st.columns(2)
        approve_clicked = action_columns[0].button(
            "批准并发布",
            type="primary",
            key=f"knowledge_approve_{selected_request_id}",
        )
        reject_clicked = action_columns[1].button(
            "驳回申请",
            key=f"knowledge_reject_{selected_request_id}",
        )
        if not approve_clicked and not reject_clicked:
            return
        try:
            if approve_clicked:
                result = approve_knowledge_change_request(
                    selected_request_id,
                    repository=repository,
                    reviewer_user_id=int(user["id"]),
                    reviewer_username=str(user["username"]),
                    review_note=review_note.strip() or None,
                )
            else:
                result = reject_knowledge_change_request(
                    selected_request_id,
                    repository=repository,
                    reviewer_user_id=int(user["id"]),
                    reviewer_username=str(user["username"]),
                    review_note=review_note.strip() or None,
                )
        except KnowledgeManagementError as exc:
            st.error(f"审批失败：{exc}")
            return
        if approve_clicked:
            try:
                sync_product_knowledge_index()
            except Exception as exc:
                st.warning(
                    "变更已批准并写入源文件/版本历史，但 Chroma 同步失败："
                    f"{exc}。请运行重建索引脚本。"
                )
                return
            st.session_state["knowledge_review_notice"] = (
                f"申请 {selected_request_id} 已批准并发布，Chroma 已同步。"
            )
        else:
            st.session_state["knowledge_review_notice"] = (
                f"申请 {selected_request_id} 已驳回。"
            )
        st.rerun()


def _render_runtime_monitoring_panel() -> None:
    summary = monitoring_summary()
    with st.expander("运行监控（管理员）", expanded=False):
        columns = st.columns(3)
        columns[0].metric("运行日志事件", f"{summary['runtime_event_count']} 条")
        columns[1].metric("错误日志事件", f"{summary['error_event_count']} 条")
        columns[2].metric("最近事件时间", summary["latest_timestamp"] or "—")
        filter_columns = st.columns([1.6, 1.0, 1.0])
        trace_filter = filter_columns[0].text_input(
            "按 trace ID 筛选",
            placeholder="例如：run-...",
            key="monitoring_trace_filter",
        )
        level_filter = filter_columns[1].selectbox(
            "日志级别",
            options=["全部", "INFO", "WARNING", "ERROR"],
            key="monitoring_level_filter",
        )
        limit = filter_columns[2].selectbox(
            "显示条数",
            options=[20, 50, 100],
            key="monitoring_limit",
        )
        events = read_log_events(
            limit=int(limit),
            trace_id=trace_filter.strip() or None,
            level=None if level_filter == "全部" else level_filter,
        )
        if events:
            rows = []
            for item in events:
                rows.append(
                    {
                        "时间": item.get("timestamp"),
                        "级别": item.get("level"),
                        "事件": item.get("event"),
                        "trace_id": item.get("trace_id"),
                        "工具": item.get("tool_name"),
                        "状态": item.get("status"),
                        "执行状态": item.get("execution_status"),
                        "错误类型": item.get("error_type"),
                        "错误摘要": item.get("error"),
                    }
                )
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.caption("当前筛选条件下没有本地日志事件。")
        st.caption(
            f"运行日志：`{summary['runtime_log_path']}`；"
            f"错误日志：`{summary['error_log_path']}`。日志已脱敏并按大小轮转。"
        )


def _load_runtime_environment() -> None:
    """Load local .env first, then Streamlit Community Cloud secrets as fallback."""
    load_dotenv(BASE_DIR / ".env", override=False)
    for key in (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_MODEL",
        "CURRENCY_RATES_FILE",
        "REPORTING_CURRENCY",
        "BOOTSTRAP_ADMIN_USERNAME",
        "BOOTSTRAP_ADMIN_PASSWORD_HASH",
    ):
        if os.getenv(key):
            continue
        try:
            value = st.secrets[key]
        except Exception:
            value = None
        if value is not None and str(value).strip():
            os.environ[key] = str(value).strip()


def _bootstrap_admin_user(repository: AppRepository) -> None:
    """Seed the configured cloud administrator when the database is recreated."""
    username = os.getenv("BOOTSTRAP_ADMIN_USERNAME", "").strip()
    password_hash = os.getenv("BOOTSTRAP_ADMIN_PASSWORD_HASH", "").strip()
    if not username or not password_hash:
        return
    try:
        repository.ensure_bootstrap_admin_user(username, password_hash)
    except PersistenceError:
        # Invalid optional bootstrap settings must not block normal registration/login.
        return


def _render_auth_forms(repository: AppRepository) -> None:
    login_tab, register_tab = st.tabs(["登录", "注册"])
    with login_tab:
        with st.form("login_form"):
            username = st.text_input("用户名", key="login_username")
            password = st.text_input("密码", type="password", key="login_password")
            login_submitted = st.form_submit_button("登录")
        if login_submitted:
            user = repository.authenticate_user(username, password)
            if user is None:
                st.error("用户名或密码错误")
            else:
                st.session_state["auth_user_id"] = user["id"]
                st.session_state["auth_username"] = user["username"]
                st.session_state.pop("active_session_id", None)
                st.rerun()

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("设置用户名", key="register_username")
            new_password = st.text_input(
                "设置密码（至少 8 位）", type="password", key="register_password"
            )
            confirm_password = st.text_input(
                "确认密码", type="password", key="register_password_confirm"
            )
            register_submitted = st.form_submit_button("注册")
        if register_submitted:
            if new_password != confirm_password:
                st.error("两次输入的密码不一致")
            else:
                try:
                    user = repository.register_user(new_username, new_password)
                except PersistenceError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["auth_user_id"] = user["id"]
                    st.session_state["auth_username"] = user["username"]
                    st.session_state.pop("active_session_id", None)
                    st.rerun()


st.title("📊 商品经营数据分析")
_load_runtime_environment()
repository = AppRepository()
_bootstrap_admin_user(repository)

if "auth_user_id" not in st.session_state:
    st.caption("请先登录或注册。每个用户只能访问自己的数据集、会话和 Agent 运行记录。")
    _render_auth_forms(repository)
    st.stop()

try:
    user_id = int(st.session_state["auth_user_id"])
except (TypeError, ValueError):
    st.session_state.pop("auth_user_id", None)
    st.warning("登录状态无效，请重新登录。")
    st.rerun()

user = repository.get_user(user_id)
if user is None:
    for key in ("auth_user_id", "auth_username", "active_session_id"):
        st.session_state.pop(key, None)
    st.warning("用户不存在，请重新登录。")
    st.rerun()

st.caption("上传 CSV/XLSX 销售数据，按商品、渠道和日期查看经营指标、销售趋势，并使用 Agent 进行工具化经营分析。")

uploaded_dataset = None
auto_switch_upload_dataset = None
with st.sidebar:
    st.header("账户")
    display_name = (
        f"{user['username']}（管理员账号）"
        if user.get("role") == "admin"
        else user["username"]
    )
    st.write(f"已登录：**{display_name}**")
    if st.button("退出登录", key="logout_button", width="stretch"):
        for key in ("auth_user_id", "auth_username", "active_session_id"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.header("数据源")
    uploaded_file = st.file_uploader(
        "上传商品销售数据（CSV/XLSX）", type=["csv", "xlsx"]
    )
    st.caption(
        "支持 CSV/XLSX、常见中英文字段别名；无法自动识别的字段可在下方手动映射。"
    )
    if uploaded_file is None:
        st.session_state.pop("processed_upload_dataset_id", None)
    if uploaded_file is not None:
        try:
            uploaded_bytes = uploaded_file.getvalue()
            upload_hash = hashlib.sha256(uploaded_bytes).hexdigest()[:12]
            sheet_names = list_excel_sheets(uploaded_bytes, filename=uploaded_file.name)
            selected_sheet = None
            if len(sheet_names) > 1:
                selected_sheet = st.selectbox(
                    "Excel 工作表",
                    options=sheet_names,
                    key=f"excel_sheet_{upload_hash}",
                )
            elif sheet_names:
                selected_sheet = sheet_names[0]

            upload_scope = f"{upload_hash}:{selected_sheet or ''}"
            raw_table, source_info = read_sales_upload(
                BytesIO(uploaded_bytes),
                filename=uploaded_file.name,
                sheet_name=selected_sheet,
            )
            detected = detect_column_mapping(raw_table.columns)
            manual_mapping_key = f"upload_mapping_{upload_scope}"
            selected_mapping = st.session_state.get(manual_mapping_key)
            needs_manual_mapping = bool(detected["missing"] or detected["ambiguous"])
            if selected_mapping is None and not needs_manual_mapping:
                selected_mapping = dict(detected["mapping"])
                uploaded_dataset, _ = _register_mapped_upload(
                    repository,
                    user_id,
                    filename=uploaded_file.name,
                    raw_table=raw_table,
                    column_mapping=selected_mapping,
                    source_info=source_info,
                )
            elif selected_mapping is not None:
                uploaded_dataset, _ = _register_mapped_upload(
                    repository,
                    user_id,
                    filename=uploaded_file.name,
                    raw_table=raw_table,
                    column_mapping=selected_mapping,
                    source_info=source_info,
                )
            else:
                st.warning("部分字段无法自动识别，请确认字段映射后导入。")
                if detected["missing"]:
                    st.caption("未识别字段：" + "、".join(detected["missing"]))
                if detected["ambiguous"]:
                    st.caption(
                        "存在多个候选列："
                        + "；".join(
                            f"{key} -> {', '.join(value)}"
                            for key, value in detected["ambiguous"].items()
                        )
                    )
                manual_fields = list(detected["missing"]) + list(detected["ambiguous"])
                with st.form(f"manual_mapping_form_{upload_scope}"):
                    manual_mapping = dict(detected["mapping"])
                    columns = [str(column) for column in raw_table.columns]
                    for canonical in manual_fields:
                        candidates = detected["ambiguous"].get(canonical, columns)
                        options = [candidate for candidate in candidates] + ["不映射"]
                        default_candidate = detected["mapping"].get(canonical)
                        if default_candidate in options:
                            default_index = options.index(default_candidate)
                        else:
                            default_index = 0
                        chosen = st.selectbox(
                            f"{canonical} 对应原始列",
                            options=options,
                            index=default_index,
                            key=f"mapping_{upload_scope}_{canonical}",
                        )
                        if chosen != "不映射":
                            manual_mapping[canonical] = chosen
                    submitted_mapping = st.form_submit_button("确认字段映射并导入")
                if submitted_mapping:
                    try:
                        uploaded_dataset, _ = _register_mapped_upload(
                            repository,
                            user_id,
                            filename=uploaded_file.name,
                            raw_table=raw_table,
                            column_mapping=manual_mapping,
                            source_info=source_info,
                        )
                        st.session_state[manual_mapping_key] = manual_mapping
                    except DataValidationError as exc:
                        st.error(f"字段映射或数据校验失败：{exc}")
                        uploaded_dataset = None

            if uploaded_dataset is not None and uploaded_dataset["dataset_id"] != st.session_state.get(
                "processed_upload_dataset_id"
            ):
                st.session_state["processed_upload_dataset_id"] = uploaded_dataset[
                    "dataset_id"
                ]
                auto_switch_upload_dataset = uploaded_dataset
        except (DataValidationError, PersistenceError) as exc:
            log_event(
                "upload_failed",
                level=logging.WARNING,
                error_type=type(exc).__name__,
                error=redact_sensitive_text(str(exc))[:300],
            )
            st.error(f"数据校验或注册失败：{exc}")

    st.divider()
    st.header("会话与数据集")
    try:
        datasets = repository.list_datasets(user_id)
        if not datasets:
            repository.ensure_sample_dataset(user_id)
            datasets = repository.list_datasets(user_id)
        sessions = repository.list_sessions(user_id)
    except PersistenceError as exc:
        st.error(f"读取本地数据失败：{exc}")
        st.stop()

    valid_session_ids = {session["session_id"] for session in sessions}
    active_session_id = st.session_state.get("active_session_id")
    if active_session_id not in valid_session_ids:
        if sessions:
            active_session_id = sessions[0]["session_id"]
        else:
            active_session_id = repository.create_session(
                user_id, datasets[0]["dataset_id"], title="新会话"
            )["session_id"]
        st.session_state["active_session_id"] = active_session_id

    current_session = repository.get_session(user_id, active_session_id)
    if (
        auto_switch_upload_dataset is not None
        and current_session["dataset_id"] != auto_switch_upload_dataset["dataset_id"]
    ):
        new_session = repository.create_session(
            user_id,
            auto_switch_upload_dataset["dataset_id"],
            title=auto_switch_upload_dataset["name"],
        )
        st.session_state["active_session_id"] = new_session["session_id"]
        st.rerun()

    sessions = repository.list_sessions(user_id)
    session_labels = {
        f"{session['title']} · {session['dataset_name']} · {session['message_count']} 条消息 · {session['session_id'][-6:]}": session[
            "session_id"
        ]
        for session in sessions
    }
    current_session_label = next(
        label
        for label, session_id in session_labels.items()
        if session_id == st.session_state["active_session_id"]
    )
    selected_session_label = st.selectbox(
        "历史会话",
        options=list(session_labels),
        index=list(session_labels).index(current_session_label),
        key=f"session_select_{user_id}_{active_session_id}",
    )
    selected_session_id = session_labels[selected_session_label]
    if selected_session_id != st.session_state["active_session_id"]:
        st.session_state["active_session_id"] = selected_session_id
        st.rerun()

    current_session = repository.get_session(
        user_id, st.session_state["active_session_id"]
    )
    dataset_labels = {
        f"{dataset['name']} · {str(dataset.get('source_format', 'csv')).upper()} · {dataset['row_count']} 行 · {dataset['content_hash'][:8]} · {dataset['dataset_id'][-6:]}": dataset[
            "dataset_id"
        ]
        for dataset in datasets
    }
    current_dataset_id = current_session["dataset_id"]
    current_dataset_label = next(
        label
        for label, dataset_id in dataset_labels.items()
        if dataset_id == current_dataset_id
    )
    selected_dataset_label = st.selectbox(
        "选择数据集",
        options=list(dataset_labels),
        index=list(dataset_labels).index(current_dataset_label),
        key=f"dataset_choice_{user_id}_{current_session['session_id']}",
    )
    if st.button(
        "使用所选数据集新建会话",
        key=f"new_session_{user_id}_{current_session['session_id']}",
        width="stretch",
    ):
        new_session = repository.create_session(
            user_id, dataset_labels[selected_dataset_label], title="新会话"
        )
        st.session_state["active_session_id"] = new_session["session_id"]
        st.rerun()

current_session = repository.get_session(
    user_id, st.session_state["active_session_id"]
)
dataset_record = repository.get_dataset(user_id, current_session["dataset_id"])
dataset_id = dataset_record["dataset_id"]
try:
    sales_data = repository.load_dataset_dataframe(user_id, dataset_id)
except (PersistenceError, DataValidationError) as exc:
    st.error(f"数据集文件无法加载：{exc}")
    st.stop()

mock_sku_ids = (
    not sales_data.empty
    and "sku_id" in sales_data.columns
    and sales_data["sku_id"].astype(str).str.startswith("MOCK-").all()
)
using_original_five_products = _uses_original_five_products(sales_data)
using_sample_data = (
    dataset_record["source_filename"] == SAMPLE_DATA_PATH.name
    or mock_sku_ids
    or using_original_five_products
)
source_label = f"数据集：{dataset_record['name']}"
if using_sample_data:
    source_label += ""
    if using_original_five_products:
        st.info(
            "当前展示的是项目模拟销售数据，仅用于功能演示，"
            "不代表任何真实商家或真实订单记录。"
        )
st.caption(source_label)
current_currency = dataset_currency(sales_data)
st.caption(
    f"金额币种：{current_currency or '未声明（仅按原始金额计算，不推断币种）'}"
)
currency_conversion = (dataset_record.get("cleaning_report") or {}).get(
    "currency_conversion"
)
if isinstance(currency_conversion, dict):
    source_currencies = "、".join(currency_conversion.get("source_currencies") or [])
    st.info(
        f"已按显式配置汇率将 {source_currencies} 折算为 "
        f"{currency_conversion.get('reporting_currency')}；"
        "原始币种和原始金额保留在附加列中。"
    )

st.caption(
    f"当前会话：`{current_session['title']}` · 绑定数据集 ID：`{dataset_id}`"
)

product_options = sorted(sales_data["product_name"].dropna().unique().tolist())
channel_options = sorted(sales_data["channel"].dropna().unique().tolist())
min_date = sales_data["date"].min().date()
max_date = sales_data["date"].max().date()

default_start_date = max(min_date, max_date - timedelta(days=13))

filter_columns = st.columns([1.4, 1.2, 1.6])
with filter_columns[0]:
    selected_products = st.multiselect(
        "商品筛选", options=product_options, default=product_options
    )
with filter_columns[1]:
    selected_channels = st.multiselect(
        "渠道筛选", options=channel_options, default=channel_options
    )
with filter_columns[2]:
    selected_dates = st.date_input(
        "日期范围",
        value=(default_start_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

if not selected_products or not selected_channels:
    st.warning("请至少选择一个商品和一个销售渠道。")
    st.stop()

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    st.warning("请选择完整的开始日期和结束日期。")
    st.stop()

start_date, end_date = selected_dates
if start_date > end_date:
    st.warning("开始日期不能晚于结束日期。")
    st.stop()

base_mask = sales_data["product_name"].isin(selected_products) & sales_data[
    "channel"
].isin(selected_channels)
selected_start = pd.Timestamp(start_date)
selected_end = pd.Timestamp(end_date)
current_mask = base_mask & sales_data["date"].between(selected_start, selected_end)
current_data = sales_data.loc[current_mask].copy()

if current_data.empty:
    st.warning("当前筛选条件下没有销售数据，请调整商品、渠道或日期范围。")
    st.stop()

try:
    previous_start, previous_end = previous_period_bounds(start_date, end_date)
except DataValidationError as exc:
    st.error(f"日期范围无效：{exc}")
    st.stop()

previous_mask = base_mask & sales_data["date"].between(previous_start, previous_end)
previous_data = sales_data.loc[previous_mask].copy()
current_metrics = calculate_metrics(current_data)
previous_metrics = calculate_metrics(previous_data)
gmv_change_rate = calculate_gmv_change_rate(current_data, previous_data)

st.subheader("经营核心指标")
first_row = st.columns(4)
first_row[0].metric(
    "GMV（销售额）",
    _money(current_metrics["gmv"], current_currency),
    delta=_change_rate(gmv_change_rate) if gmv_change_rate is not None else None,
    help="当前筛选周期的销售额总和；变化率为相对前一个等长周期的环比。",
)
first_row[1].metric("销量", _number(current_metrics["units_sold"]))
first_row[2].metric("订单量", _number(current_metrics["orders"]))
first_row[3].metric("点击率 CTR", _percent(current_metrics["ctr"]))

second_row = st.columns(4)
second_row[0].metric("转化率 CVR", _percent(current_metrics["cvr"]))
second_row[1].metric(
    "客单价 AOV",
    _money(current_metrics["aov"], current_currency) if current_metrics["aov"] is not None else "—",
)
second_row[2].metric("ROAS", _ratio(current_metrics["roas"]))
second_row[3].metric(
    "销售额环比",
    _change_rate(gmv_change_rate),
    help="当前筛选周期的 GMV 与前一个等长周期比较；上期为 0 或无数据时显示“—”。",
)

if gmv_change_rate is None:
    st.caption(
        f"上期（{previous_start.date()} 至 {previous_end.date()}）GMV 为 "
        f"{_money(previous_metrics['gmv'], current_currency)}，无法计算销售额环比。"
    )
else:
    st.caption(
        f"对比周期：{previous_start.date()} 至 {previous_end.date()}，"
        f"上期 GMV 为 {_money(previous_metrics['gmv'], current_currency)}。"
    )

st.subheader("销售趋势与结构")
currency_label = current_currency or "数据原始金额口径"

daily_revenue = (
    current_data.groupby("date", as_index=False)["revenue"].sum().sort_values("date")
)
trend_figure = px.line(
    daily_revenue,
    x="date",
    y="revenue",
    markers=True,
    title="每日销售额趋势",
    labels={"date": "日期", "revenue": f"销售额（{currency_label}）"},
)
trend_figure.update_layout(margin=dict(l=20, r=20, t=55, b=20))
st.plotly_chart(
    trend_figure,
    width="stretch",
    alt=f"所选周期每日销售额趋势，最高日销售额为 {daily_revenue['revenue'].max():,.2f}（{currency_label}）",
)

chart_columns = st.columns(2)
product_revenue = (
    current_data.groupby("product_name", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)
product_figure = px.bar(
    product_revenue,
    x="product_name",
    y="revenue",
    title="不同商品销售额对比",
    labels={"product_name": "商品", "revenue": f"销售额（{currency_label}）"},
)
product_figure.update_layout(margin=dict(l=20, r=20, t=55, b=20))
chart_columns[0].plotly_chart(
    product_figure,
    width="stretch",
    alt=(
        "所选周期商品销售额排名，最高为 "
        f"{product_revenue.iloc[0]['product_name']} "
        f"{product_revenue.iloc[0]['revenue']:,.2f}（{currency_label}）"
    ),
)

channel_revenue = (
    current_data.groupby("channel", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)
channel_figure = px.bar(
    channel_revenue,
    x="channel",
    y="revenue",
    title="不同渠道销售额对比",
    labels={"channel": "销售渠道", "revenue": f"销售额（{currency_label}）"},
)
channel_figure.update_layout(margin=dict(l=20, r=20, t=55, b=20))
chart_columns[1].plotly_chart(
    channel_figure,
    width="stretch",
    alt=(
        "所选周期渠道销售额排名，最高为 "
        f"{channel_revenue.iloc[0]['channel']} "
        f"{channel_revenue.iloc[0]['revenue']:,.2f}（{currency_label}）"
    ),
)

st.subheader("智能商品经营分析机器人")
st.caption(
    "经营指标由系统基于当前数据计算，并结合商品背景知识与实际问题自主组织回答："
    "简单问题直接给出结论，复杂问题按需分节分析。下载的 PDF 保留本次实际报告内容。"
)

try:
    knowledge_records = load_knowledge_documents()
    knowledge_summary = catalog_summary(knowledge_records)
except KnowledgeManagementError as exc:
    with st.expander("商品知识库（当前目录与状态）", expanded=False):
        st.error(f"商品知识库源文件校验失败：{exc}")
else:
    with st.expander("商品知识库（当前目录、来源与验证状态）", expanded=False):
        summary_columns = st.columns(4)
        summary_columns[0].metric("知识文档", f"{knowledge_summary['document_count']} 条")
        summary_columns[1].metric("覆盖商品/品类", f"{knowledge_summary['product_count']} 个")
        summary_columns[2].metric(
            "公开来源或研究支持", f"{knowledge_summary['verified_or_research_count']} 条"
        )
        summary_columns[3].metric(
            "最近核对日期", knowledge_summary["latest_retrieved_date"] or "—"
        )
        st.caption(
            "本目录来自当前 `knowledge_documents.jsonl` 与 Chroma 知识源，"
            "只包含商品背景、消费场景、市场趋势和运营知识，不包含用户销售数据；"
            "当前支持范围不代表覆盖所有市场商品。"
        )
        filter_columns = st.columns([1.5, 1.2, 1.2, 1.2])
        knowledge_query = filter_columns[0].text_input(
            "查找知识标题或内容",
            placeholder="例如：消费场景、冲泡、储存",
            key="knowledge_catalog_query",
        )
        selected_knowledge_product = filter_columns[1].selectbox(
            "知识商品/范围",
            options=["全部"] + knowledge_summary["products"],
            key="knowledge_catalog_product",
        )
        selected_knowledge_type = filter_columns[2].selectbox(
            "知识类型",
            options=["全部"] + list(ALLOWED_KNOWLEDGE_TYPES),
            key="knowledge_catalog_type",
        )
        selected_verification_status = filter_columns[3].selectbox(
            "验证状态",
            options=["全部"] + list(VERIFICATION_STATUSES),
            format_func=lambda value: (
                "全部" if value == "全部" else VERIFICATION_STATUS_LABELS.get(value, value)
            ),
            key="knowledge_catalog_status",
        )
        knowledge_matches = list_knowledge_documents(
            query=knowledge_query,
            product_name=(
                None if selected_knowledge_product == "全部" else selected_knowledge_product
            ),
            knowledge_type=(
                None if selected_knowledge_type == "全部" else selected_knowledge_type
            ),
            verification_status=(
                None
                if selected_verification_status == "全部"
                else selected_verification_status
            ),
        )
        st.caption(f"当前筛选命中 {len(knowledge_matches)} 条，显示前 10 条。")
        for record in knowledge_matches[:10]:
            st.markdown(f"#### {record['title']}")
            status_label = VERIFICATION_STATUS_LABELS.get(
                record["verification_status"], record["verification_status"]
            )
            st.caption(
                f"{record['product_name']} · {record['knowledge_type']} · "
                f"{status_label} · 来源：{record['source_name']} · "
                f"核对日期：{record['retrieved_date']} · "
                f"版本：v{record.get('version', 1)}"
            )
            st.write(record["content"])
            if record.get("source_url"):
                st.markdown(f"[查看来源]({record['source_url']})")
        st.caption(
            "如需新增、修改或删除共享知识文档，请由项目管理员使用管理员面板或本地管理脚本 "
            "`scripts/manage_product_knowledge.py`；普通登录用户保持只读。"
        )
    role = user.get("role", "user")
    if role in {"editor", "admin"}:
        _render_knowledge_admin_panel(
            repository, user, knowledge_records, can_publish=(role == "admin")
        )
    if role == "admin":
        _render_knowledge_approval_panel(repository, user)
        _render_runtime_monitoring_panel()

with st.form("ai_analysis_form"):
    analysis_question = st.text_area(
        "分析问题",
        value="分析最近一个月的商品经营情况，找出表现最差的商品，并给出优化建议。",
        height=110,
        placeholder="例如：最近一个月哪些商品销量下降最明显？应该怎么调整？",
        key="ai_analysis_question",
    )
    analyze_submitted = st.form_submit_button(
        "生成分析报告",
        type="primary",
        icon=":material/auto_awesome:",
        key="run_ai_analysis",
    )

if analyze_submitted:
    if not analysis_question.strip():
        st.warning("请输入要分析的商品经营问题。")
    else:
        dataset_context = build_dataset_context(
            sales_data,
            dataset_id=dataset_id,
            source_label=source_label,
            default_products=selected_products,
            default_channels=selected_channels,
            default_start_date=selected_start,
            default_end_date=selected_end,
            previous_start_date=previous_start,
            previous_end_date=previous_end,
        )
        _load_runtime_environment()
        status_placeholder = st.empty()
        stream_placeholder = st.empty()
        stream_state: dict[str, list[str]] = {"parts": []}

        def on_status(message: str) -> None:
            status_placeholder.info(f"⏳ {message}")

        def on_text_delta(delta: str) -> None:
            stream_state["parts"].append(delta)
            stream_placeholder.markdown("".join(stream_state["parts"]))

        def on_text_reset() -> None:
            stream_state["parts"].clear()
            stream_placeholder.empty()

        on_status("正在理解问题")
        try:
            outcome = AgentRunService(repository).run_question(
                user_id,
                current_session["session_id"],
                analysis_question,
                dataset_context=dataset_context,
                on_text_delta=on_text_delta,
                on_text_reset=on_text_reset,
                on_status=on_status,
            )
            agent_result = outcome.result
        except (
            LLMConfigurationError,
            LLMServiceError,
            AgentError,
            PersistenceError,
        ) as exc:
            status_placeholder.error("分析失败")
            if stream_state["parts"]:
                stream_placeholder.warning("流式输出中断，以下是已经收到的内容片段：")
                stream_placeholder.markdown("".join(stream_state["parts"]))
            st.error(str(exc))
        else:
            status_placeholder.success("分析完成")
            stream_placeholder.empty()
            generated_at = datetime.now().astimezone()
            try:
                report_pdf = generate_analysis_report_pdf(
                    agent_result.answer,
                    generated_at=generated_at,
                    analysis_question=analysis_question,
                )
            except ReportPDFError as exc:
                log_event(
                    "report_pdf_failed",
                    level=logging.ERROR,
                    error_type=type(exc).__name__,
                    error=redact_sensitive_text(str(exc))[:300],
                )
                report_pdf = None

            with st.container(border=True):
                if report_pdf is not None:
                    st.download_button(
                        "下载报告",
                        data=report_pdf,
                        file_name=build_report_pdf_filename(generated_at),
                        mime=PDF_MIME_TYPE,
                        key=f"download_report_{outcome.run_id}",
                        on_click="ignore",
                        icon=":material/download:",
                    )
                else:
                    st.caption("报告已生成，但 PDF 暂时无法导出。")
                st.markdown(agent_result.answer)

st.subheader("历史会话记录")
status_labels = {
    "running": "运行中",
    "completed": "已完成",
    "failed": "失败",
}
try:
    run_history = repository.list_agent_runs(
        user_id, session_id=current_session["session_id"], limit=20
    )
except PersistenceError as exc:
    run_history = []
    st.warning(f"历史记录读取失败：{exc}")

if not run_history:
    st.caption("当前会话还没有历史记录。")
else:
    run_labels = {
        run["run_id"]: (
            f"{run['created_at'][:19]} · "
            f"{status_labels.get(run['status'], '处理完成')} · "
            f"{run['user_question'][:36]}"
        )
        for run in run_history
    }
    selected_run_id = st.selectbox(
        "查看历史记录",
        options=list(run_labels),
        format_func=run_labels.__getitem__,
        key=f"run_select_{user_id}_{current_session['session_id']}",
    )
    run_detail = repository.get_agent_run(user_id, selected_run_id)
    st.caption(
        f"完成状态：{status_labels.get(run_detail['status'], '处理完成')} · "
        f"时间：{str(run_detail.get('created_at') or '')[:19]}"
    )
    st.markdown("**用户问题**")
    st.write(run_detail["user_question"])
    if run_detail.get("final_answer"):
        st.markdown("**最终回答**")
        st.markdown(run_detail["final_answer"])
    elif run_detail.get("status") == "failed":
        st.info("本次分析未成功完成，请重新生成报告。")

st.subheader("上传数据")
st.caption(f"当前筛选结果共 {len(current_data):,} 行。")
st.dataframe(
    current_data,
    width="stretch",
    hide_index=True,
    alt="当前筛选范围内的商品销售原始数据表",
)