# 新商品模拟销售数据说明

## 模拟数据声明

`data/sample_new_products_sales.csv` 是**人工构造的模拟销售数据**，仅用于测试本项目的 CSV 上传、经营指标、筛选、图表和 Agent 工具调用。
- 不是任何真实商家的订单记录。
- 不是公开市场交易数据。
- 页面、报告和 AI 回答不得把它描述为真实交易数据。
- 所有 `sku_id` 均以 `MOCK-` 开头，用于明确标识这是测试编号，不是品牌方真实 SKU。
- CSV 必须严格使用平台十字段 Schema，因此没有增加 `data_source` 列；模拟属性由文件名、`sku_id` 前缀和本文档共同声明。

## 文件信息

- 路径：`data/sample_new_products_sales.csv`
- 覆盖日期：2026-09-01 至 2026-11-29，共 90 天
- 记录数：2,520 行（7 个商品 × 4 个渠道 × 90 天）
- 销售渠道：天猫、京东、抖音、小程序商城
- 币种：未声明。CSV Schema 没有币种字段，因此项目不得把金额自动标注为人民币。

## 商品清单

| sku_id | product_name | 对应背景知识 |
| --- | --- | --- |
| `MOCK-NF-WATER-550ML` | 农夫山泉 饮用天然水 550ml | 已收录 5 条背景知识 |
| `MOCK-EASTROC-ENERGY-250ML` | 东鹏特饮 维生素功能饮料 250ml | 已收录 5 条背景知识 |
| `MOCK-EASTROC-HYDRATE-555ML` | 东鹏补水啦 电解质饮料 555ml | 已收录 5 条背景知识 |
| `MOCK-JIANSHI-PLANT-50ML` | 健安适 葛根红参植物饮料 50mL | 已收录 5 条背景知识 |
| `MOCK-BYHEALTH-PROTEIN-450G` | 汤臣倍健 金装蛋白粉 450g | 已收录 5 条背景知识 |
| `MOCK-BYHEALTH-CALPROTEIN-520G` | 汤臣倍健 钙维生素E蛋白粉 520g | 已收录 5 条背景知识 |
| `MOCK-BYHEALTH-KRILL-180` | 汤臣倍健 磷虾油鱼油植物甾醇酯软胶囊 136.8g | 已收录 5 条背景知识 |

商品名称和公开商品信息用于验证语义检索；这些商品与宜信科创公司的实际销售关系尚未得到证实，具体见 `knowledge_base/product_background/COMPANY_AND_PRODUCT_RESEARCH.md`。

## 字段解释

| 字段 | 含义 | 生成约束 |
| --- | --- | --- |
| `date` | 日期 | 2026-09-01 至 2026-11-29，连续 90 天 |
| `sku_id` | 商品编号 | 使用 `MOCK-*` 内部测试编号 |
| `product_name` | 商品名称 | 与知识库 `product_name` 一致 |
| `channel` | 销售渠道 | 4 个渠道 |
| `impressions` | 曝光量 | 正整数 |
| `clicks` | 点击量 | 不小于 2 且不超过曝光量 |
| `orders` | 订单量 | 不小于 1 且不超过点击量 |
| `units_sold` | 销售件数 | 不小于订单量 |
| `revenue` | 销售额 | 按模拟商品价格和件数计算，未声明币种 |
| `ad_spend` | 广告支出 | 正数，不高于销售额 |

## 数据生成方式

生成脚本：`scripts/generate_sample_new_products_sales.py`

脚本使用确定性 SHA-256 噪声、商品基础曝光/点击率/转化率、渠道系数、季节波动和明确趋势函数生成数据。数据包含：

- 稳定的商品间销量与销售额差异；
- 4 个渠道的不同规模与效率差异；
- 连续日趋势和周内波动；
- `汤臣倍健 金装蛋白粉 450g` 最近 30 天销量明显下降，用于验证异常检测；
- 其他商品的不同增长/平稳走势，用于排名、周期对比和趋势分析。

生成脚本不请求真实销售数据，也不使用随机外部服务。

## 上传方法

1. 启动 Streamlit 应用并登录。
2. 在侧边栏“上传商品销售数据（CSV）”选择 `data/sample_new_products_sales.csv`。
3. 系统完成字段和数值校验后，会为该用户注册数据集并创建绑定会话。
4. 在页面确认模拟数据提示、商品筛选、渠道筛选、趋势图和指标卡片。
5. 在 AI 区域提问，例如：`最近30天哪款饮料销量下降最明显？请结合商品背景知识给出运营建议。`

如需重新生成同一份数据：

```powershell
.\.venv\Scripts\python.exe scripts\generate_sample_new_products_sales.py
```
