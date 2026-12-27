# 全渠道电商商品运营 AI Agent

当前版本包含**商品经营数据分析**、**AI 商品经营分析**、**商品背景知识库**和本地 Chroma 检索接口。UCI Online Retail II 仅作为离线历史数据分析与开发测试数据保留，不再用于商品向量库。应用使用 Streamlit，经营指标全部由 Python 端计算；AI 区域通过 Anthropic 官方 Python SDK 调用 VongCloud 的 Anthropic 兼容接口。当前已实现 CSV/XLSX 上传、可选单币种与显式汇率跨币种折算、混合币种安全拒绝、常见中英文字段别名识别与手动映射、空行/重复行清洗、单 Agent 有限工具调用循环、自主任务规划、工具结果缓存复用与必要的并行执行、调用预算与终止保护、分析目标提示、自主结构的经营分析回答、统一内容质量约束、跨问题会话记忆、流式回答、经营分析报告 PDF 下载、Agent 运行/工具轨迹持久化、本地脱敏轮转日志、数据集注册与切换、本地用户认证、管理员知识版本治理和数据隔离；商品知识检索包含域外/缺失字段守卫、metadata 过滤和可解释重排，Agent 可结合当前数据集销售事实与商品背景知识生成可追溯回答。

> **数据声明**：`data/sample_sales.csv` 和 `data/sample_new_products_sales.csv` 都是人工构造的模拟销售数据，不代表宜信科创、任何真实企业、商品或经营结果。`sample_sales.csv` 使用 `data_source` 行标记；新商品测试 CSV 为严格十字段 Schema，使用 `MOCK-*` 商品编号并在同名说明文档中声明模拟属性。

## 当前功能

- 用户注册、登录和退出登录；密码使用 PBKDF2-SHA256 哈希保存。
- 每个用户拥有独立的数据集、会话和 Agent 运行记录；越权访问会在数据访问层被拒绝。
- 上传商品销售 CSV/XLSX；CSV 依次尝试 UTF-8（含 BOM）和 GB18030，XLSX 可选择工作表；首次使用自动注册内置模拟数据，已上传数据集可在重启后恢复和切换。
- 自动识别常见中英文字段别名；缺失或有多个候选列时提供手动字段映射。字段映射与清洗报告继续作为数据集元数据持久化，但页面不再展示“字段映射与清洗摘要”板块。
- 支持可选 `currency/币种` 字段，自动归一化常见中文币种和 CNY/USD/GBP 等代码。单币种直接使用；混合币种只有配置了用户显式汇率 JSON 时才将 `revenue`/`ad_spend` 折算到统一报告币种，并保留原币种、原金额和汇率列；未配置汇率、缺少币种汇率或无效币种时拒绝，不硬编码汇率。未提供币种时保持原有兼容行为，不自动推断人民币。
- 页面仅在当前数据集的 SKU 集合恰好是原始 5 个茶油商品时显示项目模拟销售数据提示；上传新商品数据集或其他数据时不显示该提示。
- 导入时移除全空行和清洗后的完全重复行，保留未识别的额外列；校验必要字段、日期、数值、缺失值、负数和无限值，错误时给出具体提示。
- 按商品、渠道和日期范围筛选。
- 计算并展示 GMV、销量、订单量、CTR、CVR、AOV、ROAS，以及与上一个等长周期相比的销售额环比。
- 展示每日销售额趋势、商品销售额对比、渠道销售额对比和筛选后的原始数据表。
- 在当前筛选范围内整理结构化经营统计 JSON，由大模型生成分析报告和优化建议。
- AI 回答使用 Anthropic SDK 流式事件增量展示；工具调用轮次完成后，最终文本实时出现在页面中，完成后保留完整 Markdown。用户端不展示模型名称、Token、运行 ID、工具过程或内部耗时。
- 模型不计算经营指标；GMV、销量、CTR、CVR、ROAS 等数值均来自 Python 端计算。
- 为现有 5 个商品建立按 `sku_id` 关联的知识库 Markdown 模板、统一 JSON 数据结构定义和导入字段约定。
- 从 UCI Online Retail II 官方数据生成离线清洗明细、汇总表和开发测试数据，金额统一为 GBP；不写入 Chroma。
- 建立 12 个商品（5 个茶油商品 + 7 个饮料/植物饮料/保健食品公开代表性商品）及品类/运营知识的 68 条背景知识，使用 BGE + Chroma 提供商品名称/商品 ID/品牌/类别/知识类型过滤、查询守卫和可解释语义检索。
- AI 分析提交时按问题检索相关商品背景知识，并将其作为背景参与当前经营分析；经营指标仍只来自当前用户数据，内部知识来源和工具轨迹继续持久化以便审计。
- 页面提供连接真实 `knowledge_documents.jsonl` 的商品知识目录，展示文档数、覆盖范围、来源、核对日期和验证状态，并支持按商品、知识类型、验证状态和关键词筛选。角色支持 `user/editor/admin`：普通用户只读；编辑者提交新增、修改、删除或回滚申请；管理员可直接维护并审批其他用户申请，提交人与审批人不能是同一用户。批准后记录版本并同步 Chroma。
- 已封装可复用的销售数据分析工具层，支持经营总览、商品排行、周期比较、趋势分析和周期异常检测。
- AI 表单已接入单 Agent 工具调用循环：模型选择工具 → Python 绑定当前数据集执行 → 工具结果回传模型 → 生成最终报告。
- Agent 会先生成非事实性的任务计划，识别商品、渠道、日期、指标和约束；简单问题轻量执行，复杂问题拆成可执行步骤，并根据工具结果动态调整。规则提示不作为经营事实。
- Agent 支持同一任务内相同工具/参数结果复用、继续追问时复用未变化条件下的上一轮结果、独立查询并行执行、最多 3/6/8 次的分级工具预算、瞬态错误重试一次和计划完成后的调用保护；单商品问题不再默认加入商品排名，改用经营总览与最多一次周期比较，模型输入计划也压缩为必要字段；不改变六个工具及销售指标口径。
- 运行日志写入 `logs/runtime/app.log` 与 `logs/errors/errors.log`，按大小轮转；Agent 以 `run_id` 作为 trace ID，日志写入前脱敏 API Key、Auth Token、Bearer Token 和密码类字段。管理员页面提供本地运行监控，可按 trace ID、级别和条数查看事件。
- 新增 `scripts/backup_app_state.py` 与 `scripts/restore_app_state.py`：在线备份 SQLite、用户数据集、知识源、Schema、manifest 和可选汇率配置；不包含 `.env`、日志、Chroma 缓存。恢复后需重建 Chroma。
- 提供可重复的自动 rubric 评分器（数值、实体、边界、确定性质量守卫和结构信号）；自动评分明确标注不是人工评审，不覆盖 V1/V2 原始 Eval。
- Agent 不再套用固定六段式模板，而是按问题复杂度和实际工具结果自主决定标题、章节与篇幅；简单排名或事实问题直接简洁回答，复杂问题按需分节。统一质量约束覆盖数据准确性、分析严谨性、可读性和内部信息隐藏，自动检查无法可靠判断的语义项时标记人工复核。成功生成后可在报告顶部下载 PDF，PDF 直接保留本次 Markdown 的实际标题、段落、列表和表格，不重新调用模型，也不添加固定章节或工具调试信息。
- 工具执行过程中显示“正在计算商品排名、正在比较经营周期、正在分析销售趋势、正在识别销售异常、正在检索商品背景知识”等具体状态。
- 支持同一会话连续提问、新建会话、切换历史会话；会话历史在应用重启后恢复，并限制为最近 8 条、每条最多 2000 字符进入模型上下文。
- 每次运行持久化问题、模型轮次、工具参数/状态/结果摘要/原始 JSON、错误、Token、耗时和最终回答；用户端下方运行记录只展示历史问题、最终回答、完成状态和时间。
- 保留 19 题阶段三、10 题新商品/流式、12 题阶段四融合和 15 题阶段六 Eval 的历史问题集与真实结果；新增 8 题阶段七报告质量补充问题集与自动化验收报告，以及 12 题“普通大语言模型 vs 商品运营 Agent”真实对照实验。第二阶段优化新增 T13-T20 八道复杂场景题，与 V1 原 T01-T12 共同完成 20 题真实 V2 评测：完成 20/20、销售准确 20/20、分析质量 4.90/5；原 12 题工具实际执行由 42 次降至 22 次，平均响应时间由 9.45 秒降至 8.21 秒。V1 文件全部保留，V2 原始结果和报告见 `docs/records/eval-reports/llm-vs-agent-optimization-*`。
- 页面删除重复的“当前会话历史”模块以及分析结果中的模型、Token、运行 ID、耗时、工具过程、销售依据摘要和知识来源独立模块；底层 SQLite 数据不删除。
- 提供 `data/sample_new_products_sales.csv`（2,520 行、7 商品、4 渠道、90 天）用于真实上传、销售工具、知识检索和 Agent 融合测试；数据为人工构造模拟数据。

## 项目结构

```text
.
├── app.py                    # Streamlit 页面入口与展示
├── config.py                 # 应用标题、环境与文件路径配置
├── services/
│   ├── __init__.py
│   ├── data_service.py       # CSV/XLSX 读取、字段映射、清洗、校验与指标计算
│   ├── llm_service.py        # Anthropic SDK 配置、调用、用量与耗时记录
│   ├── retail_data_service.py # UCI 离线数据读取、清洗和汇总
│   ├── chroma_service.py     # 本地 Embedding、Chroma 批量同步与语义检索
│   ├── product_knowledge_service.py # search_product_knowledge 统一检索接口
│   ├── knowledge_management_service.py # 知识源校验、版本、目录查询、维护与索引同步
│   ├── logging_service.py   # 脱敏 JSON 日志、轮转、trace ID 与本地日志查询
│   ├── backup_service.py    # SQLite/用户数据/知识源备份与安全恢复
│   ├── eval_scoring_service.py # 可重复的自动 rubric 评分
│   ├── sales_analytics_tools.py # 六个可复用销售/知识工具及 JSON Schema
│   ├── analysis_plan_service.py # 任务规划、上下文继承、动态步骤与质量检查
│   ├── agent_service.py      # 绑定当前数据集的单 Agent 工具循环
│   ├── agent_run_service.py  # 会话记忆、运行编排与工具轨迹持久化
│   ├── evidence_service.py   # 销售依据与商品知识依据摘要
│   ├── report_pdf_service.py # 经营分析报告 PDF 生成与中文字体嵌入
│   └── persistence_service.py # SQLite 用户、数据集、会话、消息与运行仓储
├── scripts/
│   ├── prepare_online_retail.py # UCI 离线经营分析，不写向量库
│   ├── build_product_background_chroma.py # 重建 68 条商品背景知识 Chroma
│   ├── manage_product_knowledge.py # 校验、查询、版本、维护与回滚共享知识源
│   ├── set_user_role.py     # 本地设置 user/editor/admin 角色
│   ├── backup_app_state.py  # 创建应用状态与知识源 ZIP 备份
│   ├── restore_app_state.py # 校验后恢复备份（需显式确认）
│   ├── generate_sample_new_products_sales.py # 生成新商品模拟销售 CSV
│   ├── run_real_agent_eval.py # 19 题阶段三固定真实模型 Eval（需 --live）
│   ├── run_new_product_agent_eval.py # 10 题新商品/流式真实模型 Eval（需 --live）
│   ├── run_stage4_agent_eval.py # 12 题阶段四融合真实模型 Eval（需 --live）
│   ├── run_stage6_agent_eval.py # 15 题阶段六结构化报告/数据接入 Eval（需 --live）
│   ├── prepare_agent_optimization_eval.py # 生成第二阶段 20 题固定问题集与 Ground Truth
│   ├── run_agent_optimization_eval.py # 第二阶段真实模型 V2 Eval（需 --live）
│   ├── build_agent_optimization_report.py # 生成 V2 复核结果与 A-E 评测报告
│   └── score_agent_eval.py  # 对冻结 Eval 生成可重复自动 rubric 评分
├── docs/                     # 项目需求、架构、开发规范与过程记录
│   ├── requirements/
│   ├── architecture/
│   ├── development/
│   └── records/
├── prompts/
│   ├── analyst.txt           # 商品经营分析系统提示词
│   └── agent.txt             # 单 Agent 工具调用系统提示词
├── knowledge_base/
│   ├── README.md            # 知识库说明
│   ├── DATA_SCHEMA.md       # 字段说明与 Markdown/JSON 归一化约定
│   ├── products/            # 5 个茶油商品的资料模板
│   ├── schema/              # 统一 JSON Schema
│   ├── templates/           # 空白 JSON 资料模板
│   └── product_background/  # Chroma 背景知识、Schema 和公开来源
├── data/
│   ├── sample_sales.csv      # 明确标记的模拟销售数据（带 data_source 字段）
│   ├── sample_new_products_sales.csv # 新商品模拟销售数据（严格十字段）
│   ├── sample_new_products_sales_README.md # 新商品模拟数据说明
│   ├── app_state/app.db      # 本地用户、数据集注册、会话与运行记录（已忽略）
│   ├── user_datasets/        # 按用户隔离保存的上传 CSV（已忽略）
│   ├── raw/                  # UCI 官方原始文件与本说明（原始大文件已忽略）
│   └── processed/online_retail_ii/ # 清洗结果、分析汇总和质量报告
├── chroma_db/                # 本地持久化向量库与模型缓存（已忽略）
├── tests/
│   ├── test_data_service.py  # 数据服务测试
│   ├── test_knowledge_base.py # 原有模板与结构测试
│   ├── test_background_knowledge.py # 新背景知识 Schema 与来源测试
│   ├── test_knowledge_management.py # 知识目录、维护、版本、回滚、权限与页面真实数据测试
│   ├── test_currency_support.py # 币种映射、混合币种拒绝、工具/页面联动测试
│   ├── test_logging_service.py # 日志脱敏、错误路由和轮转文件测试
│   ├── test_eval_scoring_service.py # 自动 rubric 评分测试
│   ├── test_backup_service.py # 备份、恢复、完整性与路径安全测试
│   ├── test_retail_data_service.py # UCI 清洗与聚合测试
│   ├── test_agent_service.py # Agent 工具循环 Mock 测试
│   ├── test_agent_optimization.py # 规划、编排、缓存、并行、预算与质量守卫测试
│   ├── test_persistence_service.py # 会话、数据集、运行与隔离测试
│   ├── test_auth_ui.py       # 注册/登录与上传切换 UI 测试
│   ├── test_new_product_data_and_agent.py # 新商品 CSV、工具与 Agent 集成测试
│   ├── test_stage4_retrieval_and_fusion.py # 检索守卫、重排和多商品融合测试
│   ├── test_evidence_service.py # 销售/知识依据摘要测试
│   ├── test_report_pdf_service.py # PDF 中文嵌入、分页与更新测试
│   └── test_llm_service.py   # 模型服务 Mock/流式事件测试
├── config/
│   └── currency_rates.example.json # 显式汇率配置模板（不包含虚构市场汇率）
├── requirements.txt
├── .env.example
└── .gitignore
```

## 项目管理文档入口

- [项目总需求](docs/requirements/PROJECT_REQUIREMENTS.md)
- [系统架构](docs/architecture/SYSTEM_ARCHITECTURE.md)
- [功能需求](docs/requirements/FEATURE_REQUIREMENTS.md)
- [开发规范](docs/development/DEVELOPMENT_GUIDE.md)
- [开发路线图](docs/development/DEVELOPMENT_ROADMAP.md)
- [项目基线报告](docs/records/PROJECT_BASELINE_REPORT.md)
- [过程记录总入口](docs/records/README.md)
- [Eval 报告规范](docs/records/eval-reports/README.md)
- [全项目验收报告](docs/records/eval-reports/project-final-acceptance-report.md)
- [开发进度审计报告](docs/records/development-progress-report.md)

后续开发任务开始前必须先遵循根目录 `AGENTS.md` 的强制阅读入口。

## 环境要求

- Python 3.11 或更高版本
- pip
- 可注册的 `.ttf` 中文字体（Windows 默认使用系统中的 DengXian/SimHei 等；其他环境可用 `REPORT_PDF_FONT_PATH` 指定）

## 安装依赖

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果 `python` 不可用，或指向 Microsoft Store 的占位程序，请改用本机 Python 3.11 的完整路径执行上面的 `-m venv .venv` 命令。

## 销售数据分析工具层

`services/sales_analytics_tools.py` 将当前数据集的 Pandas 分析能力封装为可复用工具，并由 `services/agent_service.py` 绑定当前 `dataset_id` 接入模型工具调用循环。

| 工具 | 作用 |
| --- | --- |
| `get_sales_overview` | 当前筛选范围的整体经营指标 |
| `get_product_ranking` | 按销量、GMV、订单等指标排行商品 |
| `compare_sales_periods` | 比较当前周期与上一个等长周期 |
| `analyze_sales_trend` | 按日、周、月分析指标趋势 |
| `detect_sales_anomalies` | 用明确阈值识别商品明显下降、上升或消失 |
| `search_product_knowledge` | 对现有 Chroma 背景知识做检索适配 |

工具通过传入的当前 DataFrame 动态计算，不读取固定的 `sample_sales.csv`；输出为可 JSON 序列化的结构化结果。`TOOL_DEFINITIONS` 提供给 LLM，`AgentService` 按用户问题驱动 `tool_use → execute_sales_tool() → tool_result` 的有限循环；`execute_sales_tool()` 本身仍只是单次分发器。

## 商品背景知识向量库

当前 Chroma Collection `product_knowledge` 只包含商品背景、行业、市场趋势、运营经验和 FAQ 文档，不包含 UCI 交易数据或用户上传销售数据。

```powershell
# 重建背景知识向量库、执行幂等 upsert 和检索验证
.\.venv\Scripts\python.exe scripts\build_product_background_chroma.py
```

- Chroma 路径：`chroma_db/`
- Collection：`product_knowledge`
- Embedding：`BAAI/bge-small-zh-v1.5`，FastEmbed + ONNX 本地运行。
- 知识源：`knowledge_base/product_background/knowledge_documents.jsonl`
- 统一检索接口：`services/product_knowledge_service.py::search_product_knowledge()`
- 知识源维护：`scripts/manage_product_knowledge.py` 提供 `validate`、`list`、`upsert`、`delete --confirm`、`history`、`rollback --confirm` 和 `rebuild-index`；管理员可直接维护，编辑者在页面提交变更申请，管理员审批且不能自批。使用 `scripts/set_user_role.py --username <name> --role editor|admin` 设置角色。
- 支持按自然语言以及 `product_id`、`product_name`、`product_names`、`brand`、`product_category`、`knowledge_type` 过滤。
- 当前共 68 条知识：原茶油系列 33 条全部保留；新增农夫山泉 饮用天然水 550ml、东鹏特饮 维生素功能饮料 250ml、东鹏补水啦 电解质饮料 555ml、健安适 葛根红参植物饮料 50mL、汤臣倍健 金装蛋白粉 450g、汤臣倍健 钙维生素E蛋白粉 520g、汤臣倍健 磷虾油鱼油植物甾醇酯软胶囊 136.8g，共 7 个商品、每个 5 条。
- 新商品与宜信科创公司的实际商品关系尚未得到证实；仅作为公开代表性测试商品，详见 `knowledge_base/product_background/COMPANY_AND_PRODUCT_RESEARCH.md`。
- Agent 通过 `search_product_knowledge` 工具按问题检索；工具支持 `product_id`、`product_name`、`product_names`、`brand`、`product_category`、`knowledge_type` 过滤，限制知识类型枚举值，并对咖啡机等域外问题和成本/利润/库存等不可由知识库推断的业务字段返回 `no_results`。
- 用户上传的销售明细和订单统计不写入 Chroma；精确经营指标始终由当前数据集 DataFrame 经 Pandas 工具计算。

### UCI 数据的保留边界

UCI Online Retail II 原始数据、清洗后的交易明细和汇总表继续保留，用于离线历史数据分析和测试，不删除：

```powershell
.\.venv\Scripts\python.exe scripts\prepare_online_retail.py
```

该脚本只生成 `data/processed/online_retail_ii/`，不会生成或写入向量知识文档。用户销售数据仍由 Pandas 分析当前上传文件，GMV、销量、订单、趋势等指标不从 Chroma 检索。

## 配置模型 API

复制 `.env.example` 为项目根目录下的 `.env`，填写本地配置：

```dotenv
ANTHROPIC_BASE_URL=https://token.vongcloud.com
ANTHROPIC_AUTH_TOKEN=你的本地 API Token
ANTHROPIC_MODEL=你的准确模型 ID
```

- 不要在 `.env.example`、README 或源代码中填写真实 Token。
- `.env` 已被 `.gitignore` 忽略，不要将其提交到 Git。
- 模型 ID 没有代码内默认值，必须由 `ANTHROPIC_MODEL` 提供。
- 应用在提交 AI 分析请求时读取项目根目录的 `.env`，不会覆盖进程中已经设置的环境变量。
- 也可以在启动应用前直接设置同名系统环境变量。
- 应用将 `ANTHROPIC_AUTH_TOKEN` 作为 SDK 的 `api_key` 参数传入，将 `ANTHROPIC_BASE_URL` 作为 `base_url` 参数传入，不额外拼接 API 路径。

## 运行应用

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器通常会自动打开 `http://localhost:8501`。首次使用请在页面注册并登录；上传的 CSV/XLSX 会清洗并注册到当前用户，已有数据集可在侧边栏切换，每个会话固定绑定一个数据集。只有点击“生成分析报告”时才会发起真实模型 API 请求。

本地运行状态默认保存在：

- `data/app_state/app.db`：用户、数据集注册、会话、消息、Agent 运行与工具轨迹；数据集记录同时保存原始格式、字段映射和清洗报告。
- `data/user_datasets/<user_id>/<dataset_id>.csv`：按用户隔离保存的标准化 CSV 数据文件。
- 可用 `APP_DB_PATH`、`APP_DATASET_DIR` 覆盖路径；这些运行文件已被 `.gitignore` 忽略。

### 备份与恢复

```powershell
# 创建不含 .env、日志和 Chroma 缓存的备份
.\.venv\Scripts\python.exe scripts\backup_app_state.py

# 停止应用后恢复；覆盖已有目标时必须同时确认
.\.venv\Scripts\python.exe scripts\restore_app_state.py backups\<backup>.zip --confirm --overwrite
.\.venv\Scripts\python.exe scripts\build_product_background_chroma.py
```

恢复脚本会检查 ZIP 路径穿越、SQLite `quick_check` 和解压体积上限。Chroma 向量库不进入备份，恢复后由知识 JSONL 重建。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

当前全量自动化测试为 146 项；模型相关单元测试全部使用 Mock，不消耗真实 API Token。真实模型指标仅来自已归档的固定集 Eval 和明确记录的当前工作区最小实链路检查。

### 运行真实模型 Eval

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe scripts\run_real_agent_eval.py --live
.\.venv\Scripts\python.exe scripts\run_new_product_agent_eval.py --live
.\.venv\Scripts\python.exe scripts\run_stage4_agent_eval.py --live
.\.venv\Scripts\python.exe scripts\run_stage6_agent_eval.py --live
```

脚本必须显式传入 `--live`，会读取本地 `.env` 的 VongCloud 配置并产生真实 Token 消耗。问题集和结果位于 `docs/records/eval-reports/`；脚本不会输出 API Key。

## 上传格式与字段

支持 `.csv` 和 `.xlsx`；`.xls` 需先另存为 `.xlsx`。CSV 支持 UTF-8（含 BOM）和 GB18030 编码，XLSX 可选择工作表。上传表必须能映射到以下十个规范字段，允许额外列：

| 字段 | 含义 | 约束 |
| --- | --- | --- |
| `date` | 日期 | 可识别的日期，例如 `2026-01-15` |
| `sku_id` | 商品编号 | 非空 |
| `product_name` | 商品名称 | 非空 |
| `channel` | 销售渠道 | 非空 |
| `impressions` | 曝光量 | 非负数字 |
| `clicks` | 点击量 | 非负数字 |
| `orders` | 订单量 | 非负数字 |
| `units_sold` | 销售件数 | 非负数字 |
| `revenue` | 销售额 | 非负数字 |
| `ad_spend` | 广告支出 | 非负数字 |

`sample_sales.csv` 额外包含 `data_source` 字段用于行级声明；`sample_new_products_sales.csv` 严格只使用上述十列，通过 `MOCK-*` SKU 和 `data/sample_new_products_sales_README.md` 明确声明模拟属性。

常见别名会被自动识别，例如 `日期`、`商品编号`、`商品名称`、`销售渠道`、`曝光量`、`点击量`、`订单量`、`销量`、`销售额`、`广告花费`。无法唯一识别时会要求手动映射；系统不会猜测或填充缺失业务值。清洗过程会移除全空行和重复行，但不会把非法日期、缺失值或负数静默改写成正常值，校验失败时会明确提示字段和行号。

## 指标口径

所有比率均按筛选周期内的汇总值计算，而不是逐行比率的平均值：

- GMV = 销售额总和
- 销量 = 销售件数总和
- 订单量 = 订单数总和
- CTR = 点击量 / 曝光量
- CVR = 订单量 / 点击量
- AOV = 销售额 / 订单量
- ROAS = 销售额 / 广告支出
- 销售额环比 =（当前周期 GMV - 前一个等长周期 GMV）/ 前一个等长周期 GMV

当分母为 0 时，对应比率返回空值，页面显示为“—”，不会用 0 或模拟值代替。上期 GMV 为 0 或没有数据时，环比同样显示为“—”。

支持可选 `currency`/`币种` 字段。存在该字段时，页面和工具结果会显示归一化后的币种（例如 CNY、USD、GBP），且同一数据集必须是单币种；混合币种会被拒绝并提示按币种拆分。对于混合币种，只有在 `CURRENCY_RATES_FILE` 指向的显式汇率文件中包含所有币种和报告币种时才允许折算；`REPORTING_CURRENCY` 为空时使用汇率文件的 `base_currency`。折算只作用于 `revenue` 和 `ad_spend`，不改订单、销量和比率公式，并保留 `source_currency`、`source_revenue`、`source_ad_spend`、`exchange_rate`。未提供币种时保持原十字段兼容行为，页面仅显示原始金额数值，不自动添加 `¥` 或断言为人民币。

## AI 分析输入范围

发送给模型的内容只包括：

- 用户本轮问题；模型文本增量通过 `LLMService.stream_message()` 流式返回，工具 JSON 参数增量不会作为回答文本展示。
- 当前会话最近最多 8 条历史消息（每条最多 2000 字符），仅用于理解追问。
- 数据集非敏感元数据：数据集 ID、日期范围、商品/渠道列表和默认筛选范围。
- 模型主动调用工具后返回的当前数据集聚合结果或商品背景知识。

不会把完整原始销售数据表作为固定 Prompt 发送，也不会把 API Key、密码或原始明细写入对话历史。经营数值必须来自当前绑定数据集的工具结果；历史回答不能替代重新查询。模型服务若缺少配置、接口报错、响应截断或没有文本内容，会将真实错误信息展示在页面上，便于排查。