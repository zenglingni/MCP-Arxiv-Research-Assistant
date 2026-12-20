# MCP Arxiv Research Assistant 正式测试报告

- 生成时间：2026-12-20 12:23:41 UTC
- 报告数据来源：pytest 全量执行结果（pytest_exitstatus=0，用例总数 357）
- 门禁清单版本：1.0

## 1. 质量门禁结论

**总体结论：通过**

| 检查项 | 实际值 | 门槛 | 状态 |
| --- | --- | --- | --- |
| pytest 退出码 | 0 | 0 | 通过 |
| 用例通过情况 | 357 通过 / 0 失败 / 0 错误 / 0 跳过 | 失败/错误/跳过均 <= 0 | 通过 |
| 行覆盖率 | 100.00% (761/761) | >= 90.00% | 通过 |
| 分支覆盖率 | 100.00% (236/236) | >= 85.00% | 通过 |

## 2. 核心业务路径场景覆盖

| 核心路径 | 说明 | 正向 (positive) | 边界 (boundary) | 异常 (error) |
| --- | --- | --- | --- | --- |
| `arxiv_search` | arXiv MCP 工具：参数校验、检索论文并格式化输出 | 10 | 5 | 19 |
| `docling_extract` | DocLing MCP 工具：URL 安全校验、PDF 转换与预览截断 | 10 | 5 | 50 |
| `client_research` | FastAPI /research 链路：请求校验、ReAct Agent 调用与消息序列化 | 9 | 5 | 23 |
| `ui_chat` | Streamlit 聊天流程：会话管理、请求后端与响应渲染 | 29 | 37 | 28 |

## 3. 用例执行结果

- 用例总数：357
- 通过：357
- 失败：0
- 错误：0
- 跳过：0

### 3.1 分层统计

| 测试层 | 总数 | 通过 | 失败 | 错误 |
| --- | --- | --- | --- | --- |
| unit | 302 | 302 | 0 | 0 |
| integration | 23 | 23 | 0 | 0 |
| e2e | 6 | 6 | 0 | 0 |
| security | 19 | 19 | 0 | 0 |
| performance | 7 | 7 | 0 | 0 |

### 3.2 场景统计

| 场景 | 总数 | 通过 | 失败 | 错误 |
| --- | --- | --- | --- | --- |
| positive | 92 | 92 | 0 | 0 |
| boundary | 99 | 99 | 0 | 0 |
| error | 166 | 166 | 0 | 0 |

## 4. 模块覆盖率明细

| 模块 | 语句数 | 覆盖语句 | 行覆盖率 | 分支总数 | 覆盖分支 | 分支覆盖率 | 缺失行 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `src/app_config.py` | 45 | 45 | 100.00% | 20 | 20 | 100.00% | - |
| `src/arxiv_server.py` | 75 | 75 | 100.00% | 10 | 10 | 100.00% | - |
| `src/client_server.py` | 123 | 123 | 100.00% | 32 | 32 | 100.00% | - |
| `src/docling_server.py` | 129 | 129 | 100.00% | 48 | 48 | 100.00% | - |
| `src/message_actions.py` | 210 | 210 | 100.00% | 56 | 56 | 100.00% | - |
| `src/streamlit_app.py` | 179 | 179 | 100.00% | 70 | 70 | 100.00% | - |
| **合计** | **761** | **761** | **100.00%** | **236** | **236** | **100.00%** | - |

## 5. 前置检查发现并修复的缺陷

| 模块/范围 | 原缺陷 | 修复措施 |
| --- | --- | --- |
| src/arxiv_server.py | 监听地址/端口硬编码，参数无校验，同步阻塞事件循环，异常直接抛出且空结果返回空串 | 改为环境变量配置；校验 query 长度与 max_results 范围；使用 asyncio.to_thread；包装网络异常并记录日志；空结果返回可读提示；Article 防御式解析缺失字段 |
| src/docling_server.py | 空文本触发 IndexError；chunk_size 未校验；tiktoken/docling 重复或顶层加载；URL 无安全校验存在 SSRF 风险 | 空文本返回空串；校验 chunk_size 1..200000；懒加载并缓存依赖；实现协议白名单/禁止凭证/拦截回环私网与混淆 IP 字面量（含尾点 localhost、十进制/十六进制/短格式 IP、IPv4 映射 IPv6）的 SSRF 防护与主机白名单 |
| src/client_server.py | 模块导入即读取环境变量导致强依赖；MCP 地址硬编码 localhost 在容器内不可用；消息内容非字符串时序列化风险；无输入校验、无异常映射、无健康检查 | 懒加载模型并抛出仅含变量名的 ConfigurationError；MCP 地址支持环境变量；新增 prompt 长度/空白校验、422/503/502 错误映射与脱敏；新增 GET /health；process_prompt 支持依赖注入以提升可测试性；修复真实 MultiServerMCPClient 需 async with 建连且 get_tools() 为同步方法的运行时缺陷；模型配置切换为 DeepSeek 环境变量（DEEPSEEK_API_KEY 必填，DEEPSEEK_BASE_URL/DEEPSEEK_MODEL 默认 api.deepseek.com 与 deepseek-chat） |
| src/streamlit_app.py | requests 无超时；未检查 HTTP 状态与非法 JSON；响应非对象时崩溃；active_chat_id 损坏导致 radio index 越界；API 地址硬编码 | 增加可配置超时与状态码/JSON/类型校验；拆分为可单测纯函数；会话状态损坏时降级恢复；新增 error_detail 兼容 422 列表错误；API 地址环境变量化 |
| 论文链接幻觉（本次回归修复） | Streamlit 多轮只保留最终回复文本，模型在追问“没有链接吗”时缺少可用链接，编造出 2507.xxxxx 等占位 arXiv 编号，用户点击后 arXiv 返回 Article identifier not recognized | search_arxiv 结果新增真实 Abs Url（与 PDF Url 一同返回）并更新工具描述；client_server 新增 AGENT_SYSTEM_PROMPT 并通过 state_modifier 注入 ReAct Agent，强制涉及论文/链接的追问重新调用 search_arxiv 且仅引用工具返回的真实 URL、禁止编造占位 arXiv 编号；实测 DeepSeek 会重新检索并拒绝编造链接；补充单测/集成断言 |
| 多轮对话 422（本次回归修复） | 多轮会话把全部历史展平发送，长回答后 prompt 超过 8000 字符上限触发 FastAPI 422；Streamlit 直接展示原始 HTTPError 文本，用户无法得知具体原因 | 后端 MAX_PROMPT_LENGTH 放宽到 32000；前端新增 MAX_HISTORY_CHARS=30000 自动保留最近历史；HTTP 4xx/5xx 优先解析并展示后端 detail（兼容字符串与 422 列表），无法解析时回退异常文本；补充单元/集成/E2E 回归用例 |
| Docker 部署（DocLing 镜像与缓存） | Docker Desktop 未启动时 socket 不存在导致 compose 无法连接；docling 镜像未固定 pydantic 版本，解析到 pydantic 2.14.4 后与 mcp==1.4.1 不兼容（缺少 eval_type_backport）导致容器反复重启；compose 未传递 HF_ENDPOINT，且容器内没有宿主机模型缓存，首次解析会重复下载约 505MB 模型 | Dockerfile.docling 固定 pydantic==2.10.5/pydantic-core==2.27.2/pydantic-settings==2.7.1/python-dotenv==1.0.1 及 numpy==1.26.4/opencv-python-headless==4.11.0.86；docker-compose 透传 HF_ENDPOINT/DOCLING_ENABLE_OCR/DOCLING_ALLOWED_HOSTS 并挂载 ${HOME}/.cache/huggingface 复用宿主机模型缓存；README 补充 Docker 启动与排错说明 |
| 网络超时与依赖下载 | arxiv.Client 底层 requests 未设置 timeout 且默认重试 3 次，arXiv 不可达时检索挂起数分钟；/research 无整体超时导致 Streamlit 300 秒 Read timed out；docling_server 未加载 .env，HuggingFace 不可达时首次模型下载长期阻塞在 SYN_SENT | arxiv_server 注入 ARXIV_REQUEST_TIMEOUT=15s 与 ARXIV_NUM_RETRIES=1；client_server 使用 asyncio.wait_for 设置 RESEARCH_TIMEOUT=120s 并映射为脱敏 502；docling_server 启动时加载 .env 并支持 HF_ENDPOINT 镜像下载模型；默认关闭 OCR（DOCLING_ENABLE_OCR=false）避免 EasyOCR 再从 GitHub 下载权重；补充对应单测、配置模板与 README 排错文档 |
| 配置与部署 | requirements 中 dotenv 包名错误；Dockerfile.client 重复声明依赖；Dockerfile 将 .env 烘焙进镜像；langgraph.json 指向不存在的模块；docker-compose 缺少健康检查与服务依赖；README 端口错误（8002） | 修正为 python-dotenv 并固定版本、拆分 requirements-docling.txt；统一 Dockerfile 依赖并移除 COPY .env，改由 compose env_file 运行时注入；新增 healthcheck 与 depends_on 健康条件；删除悬空 langgraph.json；启动脚本增加严格模式与安全清理；修正文档端口为 8080 |

## 6. 测试体系资产清单

- 测试底座：`pyproject.toml`（pytest/coverage 配置）、`tests/conftest.py`（标记强校验、结果输出、公共 fixture）
- 统一 Mock 工厂：`tests/fixtures/factories.py`、`tests/fixtures/fake_streamlit.py`、`tests/fixtures/data/*.json`
- 单元测试：`tests/unit/`（app_config、arxiv_server、docling_server、client_server、streamlit helpers/main）
- 集成测试：`tests/integration/`（MCP 协议、FastAPI 接口、UI→API 契约）
- 端到端测试：`tests/e2e/`（Streamlit AppTest → FastAPI → Agent 全链路）
- 安全测试：`tests/security/`（SSRF、输入滥用、信息泄漏、部署配置基线）
- 性能测试：`tests/performance/`（吞吐、延迟、异步并发）
- 门禁与报告脚本：`scripts/check_quality_gate.py`、`scripts/run_tests.sh`、`scripts/generate_test_report.py`
- 自动化流水线：`.github/workflows/ci.yml`、`.githooks/pre-commit`、`.githooks/pre-push`、`Makefile`
- 设计/规范文档：`docs/TEST_DESIGN.md`、`docs/TEST_BEST_PRACTICES.md`

## 7. 复现命令与配置入口

```bash
# 1) 安装开发依赖（含 pytest 生态）
pip install -r requirements-dev.txt

# 2) 一键执行全量测试 + 覆盖率 + 质量门禁（生成 reports/ 下全部产物）
bash scripts/run_tests.sh        # 或 make test

# 3) 单独运行 pytest（分层过滤示例）
pytest                            # 全量 + 覆盖率 + HTML 报告
pytest -m unit --no-cov           # 仅单元测试
pytest -m security --no-cov       # 仅安全测试

# 4) 单独校验质量门禁 / 生成正式报告
python scripts/check_quality_gate.py
python scripts/generate_test_report.py

# 5) 启用本地 Git 钩子（提交/推送自动全量测试）
make hooks                        # 等价于 git config core.hooksPath .githooks
```

关键配置入口：`pyproject.toml`（pytest 与覆盖率）、`tests/quality_gate_manifest.json`（门禁阈值与核心路径定义）、`.github/workflows/ci.yml`（CI 流水线）、`Makefile`（快捷命令）。

可视化产物：
- 测试 HTML 报告：`reports/pytest-report.html`
- 覆盖率 HTML 报告：`reports/htmlcov/index.html`
- 机器可读结果：`reports/coverage.xml`、`reports/coverage.json`、`reports/junit.xml`、`reports/test_results.json`、`reports/quality_gate.json`

## 8. 已知限制与后续建议

- `docling` 为可选重型依赖（含 ML 模型），默认测试通过 mock 覆盖转换/预览逻辑；如需真实解析验证，可安装 `requirements-docling.txt` 后补充带 `docling` 标记的测试。
- LLM 与 MCP 网络调用在测试中通过统一工厂替身隔离，保证离线、确定性与无密钥依赖；真实端到端联调需配置 `.env` 并通过 `docker compose up` 验证。
- URL 校验已覆盖回环/私网/元数据地址与常见混淆 IP 字面量；若需防 DNS 重绑定，建议在部署层配合出口网络策略或代理白名单（`DOCLING_ALLOWED_HOSTS` 已支持显式白名单）。
- 性能测试采用宽松阈值用于防退化而非精确基准，如需容量评估建议在固定硬件上单独压测。

