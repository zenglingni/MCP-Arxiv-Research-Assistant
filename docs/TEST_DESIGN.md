# MCP Arxiv Research Assistant 测试设计文档

## 1. 文档目的与范围

本文档描述项目的完整测试体系设计，包括测试目标、分层策略、目录结构、核心业务路径场景矩阵、Mock 数据管理、质量门禁与自动化流水线。覆盖范围：

- `src/app_config.py`：通用环境变量读取与校验工具
- `src/arxiv_server.py`：arXiv MCP 服务（`search_arxiv` 工具）
- `src/docling_server.py`：DocLing MCP 服务（`extract_article_content`、`get_article_preview` 工具）
- `src/client_server.py`：FastAPI 协调服务（`/research`、`/health`）与 ReAct Agent 调用
- `src/streamlit_app.py`：全中文多会话聊天界面、青春活力主题样式与后端请求封装
- `src/message_actions.py`：助手回答操作栏（复制/点赞/微信分享/收藏）与分享链接只读展示
- 配套配置与部署文件：`requirements*.txt`、`Dockerfile.*`、`docker-compose.yml`、`.streamlit/config.toml`、启动脚本、`.env.template`

不在默认测试范围（通过标记隔离）：真实调用外部 arXiv/LLM 服务、真实下载 PDF 与 OCR、真实启动 Docker 容器的长时间集成联调。

## 2. 被测系统概览

```
用户浏览器
   │ 输入研究问题
   ▼
Streamlit UI (src/streamlit_app.py, 8501)
   │ HTTP POST /research {"prompt": "..."}（显式超时，可配置 RESEARCH_API_URL）
   ▼
FastAPI Client (src/client_server.py, 8080)
   │ LangGraph create_react_agent + ChatOpenAI（DEEPSEEK_MODEL/DEEPSEEK_API_KEY/DEEPSEEK_BASE_URL）
   │ MultiServerMCPClient（ARXIV_SERVER_URL / DOCLING_SERVER_URL）
   ├──────────────► arXiv MCP (src/arxiv_server.py, 8000/sse)  ── search_arxiv
   └──────────────► DocLing MCP (src/docling_server.py, 8001/sse) ── extract_article_content / get_article_preview
```

| 模块 | 核心职责 | 关键边界/风险点 |
| --- | --- | --- |
| `src/app_config.py` | 环境变量解析与范围校验 | 空白回退、非有限浮点、越界值快速失败 |
| `src/arxiv_server.py` | 检索 arXiv 论文并格式化输出（含真实 `Abs Url`/`PDF Url`） | 查询词长度、结果数上限、网络超时/重试（`ARXIV_REQUEST_TIMEOUT`/`ARXIV_NUM_RETRIES`）、网络异常、空结果、缺失链接降级 |
| `src/docling_server.py` | PDF 转换 Markdown、token 预览截断 | SSRF 防护、chunk_size 范围、docling 可选依赖、OCR 开关（`DOCLING_ENABLE_OCR`）、空文本、`.env` 加载与 `HF_ENDPOINT` 首次模型下载 |
| `src/client_server.py` | 协调 Agent 与 MCP、对外暴露 API | prompt 校验、缺失配置、整体执行超时（`RESEARCH_TIMEOUT`）、异常映射与脱敏、消息序列化、`AGENT_SYSTEM_PROMPT` 防链接编造约束 |
| `src/streamlit_app.py` | 全中文多会话聊天 UI 与青春活力主题 | 会话状态恢复、前端读超时（`RESEARCH_API_TIMEOUT`）与错误响应及中文化映射、空 AI 回复、多轮历史、主题 CSS 注入 |
| `src/message_actions.py` | 回答操作栏：复制按钮片段、点赞/收藏状态、微信分享文案与 `?share=` 链接编解码、收藏夹与分享只读展示 | 状态损坏容错、令牌非法/超长、链接超长降级、HTML/JS 转义、空内容拒绝、剪贴板回退、布局文案中文化 |

## 3. 测试目标与质量指标

所有指标均配置在 `tests/quality_gate_manifest.json` 中，由 `scripts/check_quality_gate.py` 强制校验：

| 指标 | 硬性门槛 | 说明 |
| --- | --- | --- |
| 行覆盖率（line） | >= 90% | 6 个核心 Python 模块合计 |
| 分支覆盖率（branch） | >= 85% | 条件分支覆盖，`--cov-branch` 统计 |
| 失败用例 | 0 | 任一失败即阻断 |
| 错误用例 | 0 | setup/teardown 错误同样阻断 |
| 跳过用例 | 0 | 默认测试集不允许无条件 skip |
| 核心业务路径场景覆盖 | 每条路径 positive/boundary/error 各 >= 1 个通过用例 | 缺任一类场景即判定门禁不通过 |

四条核心业务路径：

| 路径标识 | 业务含义 |
| --- | --- |
| `arxiv_search` | arXiv MCP 工具：参数校验、检索论文并格式化输出 |
| `docling_extract` | DocLing MCP 工具：URL 安全校验、PDF 转换与预览截断 |
| `client_research` | FastAPI `/research` 链路：请求校验、ReAct Agent 调用与消息序列化 |
| `ui_chat` | Streamlit 聊天流程：会话管理、请求后端、响应渲染与助手回答操作栏（复制/点赞/微信分享/收藏） |

## 4. 测试策略

### 4.1 分层职责

遵循“测试金字塔”：底层单元测试数量最多、执行最快，越往上越少但覆盖真实协作链路。

| 分层 | 标记 | 目录 | 职责 | 依赖策略 |
| --- | --- | --- | --- | --- |
| 单元测试 | `@pytest.mark.unit` | `tests/unit/` | 单函数/单类/纯逻辑细粒度验证，含边界与异常分支 | mock 所有 I/O、第三方服务与 UI 运行时 |
| 集成测试 | `@pytest.mark.integration` | `tests/integration/` | MCP 工具协议、FastAPI 路由、UI→API 契约、跨模块协作 | `FastMCP.call_tool` / `TestClient`，替换模型与 MCP 客户端 |
| 端到端测试 | `@pytest.mark.e2e` | `tests/e2e/` | Streamlit 脚本真实执行（AppTest）→ FastAPI → Agent 全链路闭环 | 仅替换 LLM/MCP 工厂，其余走真实代码 |
| 安全测试 | `@pytest.mark.security` | `tests/security/` | SSRF、输入滥用、信息泄漏脱敏、部署配置安全基线 | 纯本地执行，不发起真实网络请求 |
| 性能测试 | `@pytest.mark.performance` | `tests/performance/` | 热点吞吐、延迟、异步并发防退化 | 宽松阈值，避免共享 CI 抖动误报 |

### 4.2 场景分类（所有核心路径必须齐备）

| 场景 | 标记 | 定义 | 示例 |
| --- | --- | --- | --- |
| 正向 | `@pytest.mark.positive` | 合法输入的期望主流程 | 正常检索并格式化论文列表、正常渲染 AI 回复 |
| 边界 | `@pytest.mark.boundary` | 临界值、空值、极值、降级恢复 | 长度等于上限、空结果、`active_chat_id` 损坏恢复、多轮历史 |
| 异常 | `@pytest.mark.error` | 非法输入、依赖失败、安全拦截 | 参数越界、网络异常、配置缺失、SSRF 拦截、502 脱敏 |

### 4.3 标记规范与收集期强校验

- 每个用例**必须**同时具备至少一个分层标记与一个场景标记。
- 关联核心路径的用例使用 `@pytest.mark.core_path("path_name")`（可叠加多个）。
- `tests/conftest.py` 的 `pytest_collection_modifyitems` 在收集阶段强制检查，缺失标记直接以 `pytest.UsageError` 终止，防止测试组织失控。
- 所有自定义标记均在 `pyproject.toml` 的 `markers` 中注册，并启用 `--strict-markers`。

### 4.4 命名规范

- 目录：`tests/<layer>/`；文件：`test_<module_or_feature>.py`
- 用例函数：`test_<被测对象>_<行为>_<可选场景>`，如 `test_validate_search_arguments_rejects_invalid`
- 参数化：`@pytest.mark.parametrize` 集中枚举边界/异常输入矩阵
- 每个测试函数包含中文 docstring，说明覆盖场景与预期行为

## 5. 测试目录与资产结构

```
.
├── pyproject.toml                        # pytest / coverage / 报告配置（pythonpath 包含 src 与项目根）
├── src/                                  # 核心业务源码（覆盖率统计范围）
│   ├── app_config.py
│   ├── arxiv_server.py
│   ├── docling_server.py
│   ├── client_server.py
│   ├── streamlit_app.py
│   └── message_actions.py
├── .streamlit/config.toml                # Streamlit 主题与客户端配置（配色一致性测试对象）
├── Makefile                              # 常用工程命令入口
├── scripts/
│   ├── run_tests.sh                      # 一键：全量测试 + 覆盖率 + 门禁 + 日志落盘
│   ├── check_quality_gate.py             # 门禁校验（阈值/场景覆盖），输出 quality_gate.json
│   └── generate_test_report.py           # 生成正式报告 reports/TEST_REPORT.md
├── tests/
│   ├── conftest.py                       # 标记强校验、结果汇总、公共 fixture
│   ├── quality_gate_manifest.json        # 门禁阈值与核心业务路径定义
│   ├── fixtures/
│   │   ├── factories.py                  # 统一 Mock 数据与测试替身工厂
│   │   ├── fake_streamlit.py             # 轻量 Streamlit 运行时替身（记录渲染调用与样式注入）
│   │   └── data/*.json                   # 样例数据（arXiv 结果、文章、文档、Agent 响应）
│   ├── unit/                             # 302 个单元测试（含 message_actions 操作栏模块）
│   ├── integration/                      # 23 个集成测试
│   ├── e2e/                              # 6 个端到端测试（AppTest 全链路，含操作栏互动）
│   ├── security/                         # 19 个安全测试（含 Streamlit 镜像与主题基线）
│   └── performance/                      # 7 个性能测试
├── .githooks/pre-commit, pre-push        # 提交/推送前全量测试钩子
└── .github/workflows/ci.yml              # push / PR 自动全量测试与门禁阻断
```

## 6. 核心业务路径场景覆盖矩阵

| 核心路径 | 正向代表用例 | 边界代表用例 | 异常代表用例 |
| --- | --- | --- | --- |
| `arxiv_search` | `tests/unit/test_arxiv_server.py::test_get_articles_formats_multiple_articles`；`test_build_arxiv_client_injects_timeout_and_retries`；`tests/integration/test_mcp_protocol.py::test_arxiv_mcp_call_tool_returns_formatted_articles` | `test_get_articles_returns_friendly_message_when_empty`；`test_arxiv_client_env_overrides_are_loaded`；`test_validate_search_arguments_accepts_boundaries` | `test_get_articles_wraps_upstream_failures`；`test_arxiv_client_rejects_invalid_env`；`test_validate_search_arguments_rejects_invalid` |
| `docling_extract` | `tests/unit/test_docling_server.py::test_get_article_content_str_converts_to_markdown`；`test_docling_mcp_extract_returns_markdown` | `test_first_lines_empty_text_returns_empty`；`test_first_lines_exact_chunk_size_boundary` | `test_validate_article_url_blocks_ssrf_targets`；`test_get_article_preview_tool_validates_chunk_size_before_conversion` |
| `client_research` | `tests/unit/test_client_server.py::test_research_endpoint_returns_agent_messages`；`tests/integration/test_client_api.py::test_research_end_to_end_within_app` | `test_research_endpoint_accepts_max_length_prompt`；`test_research_serializes_multimodal_message_content` | `test_research_endpoint_maps_configuration_error_to_503`；`test_process_prompt_times_out_when_agent_hangs`；`test_research_endpoint_hides_internal_error_details` |
| `ui_chat` | `tests/unit/test_streamlit_main.py::test_main_first_turn_sends_raw_prompt_and_renders_answer`；`tests/unit/test_message_actions.py::test_render_message_actions_renders_compact_four_actions`；`tests/e2e/test_streamlit_chat_e2e.py::test_assistant_actions_like_favorite_flow_end_to_end` | `test_main_follow_up_turn_sends_flattened_history`；`test_main_follow_up_trims_old_history_to_budget`；`test_long_history_follow_up_no_longer_returns_422`；`test_main_recovers_from_corrupted_active_chat_id`；`test_build_copy_button_html_escapes_dangerous_content_and_placeholders`；`test_localize_error_detail_maps_known_messages`；`test_theme_css_defines_youthful_palette_and_interaction_states` | `test_main_shows_detail_when_assistant_fails`；`test_query_research_assistant_surfaces_http_error_string_detail`；`test_backend_failure_shows_error_without_leaking_details`；`test_share_popover_handles_invalid_base_url_and_empty_content`；`test_render_favorites_sidebar_remove_failures` |

## 7. 测试环境与依赖隔离

- Python：本地验证环境为 Python 3.12（独立 `.venv`）；CI 矩阵覆盖 Python 3.10 与 3.12；Docker 镜像使用 `python:3.10-slim`。
- 源码布局：6 个核心模块统一位于 `src/`，`pyproject.toml` 通过 `pythonpath = ["src", "."]` 将源码目录与项目根目录加入导入路径；覆盖率针对 `src/` 下 6 个模块统计。
- 依赖对齐：`requirements.txt` 固定与 Dockerfile 一致的运行时版本；`requirements-dev.txt` 在运行时依赖上追加 `httpx`、`pytest`、`pytest-asyncio`、`pytest-cov`、`pytest-html`、`pytest-xdist`。
- 可选重型依赖：`docling` 放于 `requirements-docling.txt`，默认测试通过 `monkeypatch` 替换 `get_document_converter` / `_get_encoder` 验证提取与预览逻辑，无需在 CI 安装 ML 依赖。
- LLM/MCP 隔离：通过 `process_prompt(..., model=..., mcp_client_factory=..., agent_factory=...)` 依赖注入与 `FakeChatModel`/`FakeMCPClient`/`FakeAgent` 替换真实调用，测试离线、确定、无需 API Key。
- UI 隔离：单元层使用 `FakeStreamlit` 模拟界面 API（同时注入 `streamlit_app.st` 与 `message_actions.st`），对 `unsafe_allow_html` 注入的主题样式单独归档到 `style_blocks`，避免污染 `markdown_values` 文案断言；E2E 层使用官方 `streamlit.testing.v1.AppTest` 真实执行 `src/streamlit_app.py` 脚本，并通过替换 `requests.post` 接入 ASGI `TestClient`。
- 配置隔离：所有环境变量用例均使用 `monkeypatch.setenv/delenv`；涉及 `importlib.reload` 的用例在 `finally` 中恢复环境并重新加载模块，避免跨用例污染。
- 缓存隔离：`get_document_converter` 与 `_get_encoder` 使用 `lru_cache`，相关 fixture 在用例前后调用 `cache_clear()`。

## 8. Mock 数据统一管理

- 所有样例数据集中在 `tests/fixtures/data/*.json`，禁止在测试文件中零散硬编码：
  - `arxiv_results.json`：含带/不带 PDF 链接的伪 arXiv 结果
  - `sample_articles.json`：`Article` 样例（含超过 3 行摘要以验证截断）
  - `sample_document.json`：Markdown 文档样例
  - `agent_responses.json`：成功响应、String detail 错误、422 列表 detail 错误
- 工厂函数集中在 `tests/fixtures/factories.py`：
  - `build_arxiv_results` / `make_raw_arxiv_result` / `make_article(s)` / `make_agent_response`
  - `FakeLink`、`FakeMCPClient`、`FakeAgent`、`FakeChatModel`、`CharEncoder`、`load_fixture_data`
- 公共 fixture 在 `tests/conftest.py` 暴露：`project_root`、`raw_arxiv_results`、`sample_articles`、`sample_document_text`、`agent_responses`、`fake_chat_model_cls`、`fake_mcp_client`。

## 9. 质量门禁机制

`scripts/check_quality_gate.py` 读取三份输入并产出 `reports/quality_gate.json`：

1. `reports/test_results.json`（由 `tests/conftest.py::pytest_sessionfinish` 生成，记录每个用例的分层/场景/核心路径标记与执行结果）
2. `reports/coverage.json`（pytest-cov 生成，含逐模块行/分支覆盖统计）
3. `tests/quality_gate_manifest.json`（门槛与核心路径清单）

判定规则：

- `pytest_exitstatus == 0` 且 `failed == 0`、`error == 0`、`skipped == 0`、`unknown == 0`
- 行覆盖率 >= 90%，分支覆盖率 >= 85%
- 每条核心路径 required_scenarios 中每个场景至少 1 个 `outcome == "passed"` 的用例
- 任一不满足：返回退出码 1，终端打印逐条未通过原因，并阻断 `scripts/run_tests.sh`、Git 钩子与 CI 流水线

`pyproject.toml` 同时配置 `coverage.report.fail_under = 90` 作为双层保险；即使覆盖率达到但核心路径缺场景或出现 skip，门禁仍会失败。

## 10. 自动化流水线

- **GitHub Actions**（`.github/workflows/ci.yml`）：
  - 触发：`push`（main/master）、`pull_request`（main/master）、`workflow_dispatch`
  - 矩阵：Python 3.10 / 3.12，`fail-fast: false`
  - 步骤：安装 `requirements-dev.txt` → `bash scripts/run_tests.sh` → 写入 Job Summary → 上传 `reports/` 全部产物（含日志、HTML/XML/JSON 报告）
  - 阻断：`run_tests.sh` 非零退出即标记 job 失败；日志与产物仍通过 `if: always()` 保留
- **本地 Git 钩子**（`make hooks` 启用）：
  - `.githooks/pre-commit`：提交前全量测试 + 门禁
  - `.githooks/pre-push`：推送前再次全量测试 + 门禁
- **Makefile**：`make test`（全量+门禁）、`make test-unit` / `test-integration` / `test-e2e` / `test-security` / `test-performance`（快捷分层，`--no-cov`）、`make gate`、`make report`、`make hooks`。

## 11. 测试执行与产物

| 命令 | 作用 |
| --- | --- |
| `pip install -r requirements-dev.txt` | 安装运行时 + 测试依赖 |
| `bash scripts/run_tests.sh` 或 `make test` | 全量测试 + 覆盖率 + 质量门禁（推荐入口） |
| `.venv/bin/python -m pytest` | 仅运行 pytest（由 pyproject addopts 自动产出覆盖率与报告） |
| `.venv/bin/python scripts/check_quality_gate.py` | 基于最新报告校验门禁 |
| `.venv/bin/python scripts/generate_test_report.py` | 生成 `reports/TEST_REPORT.md` |

产物清单（均在 `reports/`，除 `TEST_REPORT.md` 外被 `.gitignore` 忽略）：

| 产物 | 说明 |
| --- | --- |
| `reports/pytest-report.html` | pytest-html 自包含可视化报告 |
| `reports/htmlcov/index.html` | 行/分支覆盖率 HTML 报告 |
| `reports/coverage.xml` / `coverage.json` | 覆盖率机器可读数据（CI/门禁） |
| `reports/junit.xml` | JUnit 格式用例结果 |
| `reports/test_results.json` | 带分层/场景/核心路径标记的逐用例结果（仅全量运行写入；`-m`/`-k`/指定文件等定向执行不会覆盖，避免破坏门禁数据） |
| `reports/quality_gate.json` / `quality_gate.log` | 门禁结论与失败原因 |
| `reports/pytest.log` | 最近一次全量测试完整日志（CI/钩子留痕） |
| `reports/TEST_REPORT.md` | 正式测试报告（入库留档） |

## 12. 风险与应对

| 风险 | 应对 |
| --- | --- |
| docling 缺失导致导入失败 | 懒加载 + 明确安装指引；测试 mock 依赖，100% 覆盖转换逻辑 |
| LLM/MCP 网络不稳定或需密钥 | 工厂注入伪实现，测试完全离线；真实联调交由 Docker Compose + `.env` 手工验证 |
| arXiv 网络不可达导致检索挂起 | `arxiv_server.build_arxiv_client()` 注入 `ARXIV_REQUEST_TIMEOUT=15s` 与 `ARXIV_NUM_RETRIES=1`；单测验证 timeout 注入、环境变量覆盖与非法配置快速失败 |
| 上游异常导致 `/research` 无限等待 | `client_server.process_prompt()` 使用 `asyncio.wait_for` 限制整体执行时间 `RESEARCH_TIMEOUT=120s`（小于 Streamlit 读超时 300s），超时转换为脱敏 502；单测模拟挂起 Agent 验证 |
| DocLing 首次解析下载模型被网络阻断 | `docling_server` 启动时加载 `.env`，支持 `HF_ENDPOINT` 指向镜像（如 `https://hf-mirror.com`）；首次下载约 505 MB 并缓存到 `~/.cache/huggingface`，在 README 与 `.env.template` 中给出配置与排错说明；默认关闭 OCR（`DOCLING_ENABLE_OCR=false`）避免 EasyOCR 再从 GitHub 下载权重 |
| UI 状态跨运行污染 | 单元测试使用 FakeStreamlit 每例重置（同时注入主界面与操作模块）；E2E 使用独立 AppTest 实例 |
| 前端文案残留英文或主题风格割裂 | 界面文案集中定义为中文常量，后端常见英文 `detail` 由 `_localize_error_detail` 映射；主题由 `.streamlit/config.toml` 与 `THEME_CSS` 共用同一组配色，单测校验关键色值、交互状态与配置一致性 |
| 分享链接伪造/脚本注入/状态损坏 | 令牌严格按 URL 安全 Base64 校验并限制长度；回答内容序列化时转义 `</script>`、`&` 等敏感字符；点赞/收藏状态在缺失或类型损坏时安全回退 |
| SSRF 变体绕过 | 校验协议白名单、凭证、localhost/子域/尾点、私网/回环/链路本地/保留地址、IPv4 映射 IPv6、十进制/十六进制/短格式混淆 IP；支持显式主机白名单 |
| 性能阈值抖动 | 阈值宽松且覆盖并发/大文本防退化场景，不追求微基准精确值 |
| 密钥进入镜像/仓库 | Dockerfile 不 COPY `.env`，compose 运行时 `env_file` 注入，`.gitignore` 忽略 `.env`，安全测试静态校验 |
| Docker 部署依赖漂移与重复下载（DocLing） | `Dockerfile.docling` 基于 Python 3.10 显式固定与 `mcp==1.4.1` 兼容的 `pydantic==2.10.5` / `pydantic-core==2.27.2` / `pydantic-settings==2.7.1` / `python-dotenv==1.0.1`（避免 `pydantic 2.12+` 移除 `eval_type_backport` 导致 DocLing 容器启动即崩溃），并固定 `numpy==1.26.4` / `opencv-python-headless==4.11.0.86` 避免 pip 反复回溯下载大体积 wheel；`docker-compose.yml` 透传 `HF_ENDPOINT`/`HF_HOME`/`DOCLING_ENABLE_OCR`/`DOCLING_ALLOWED_HOSTS` 并挂载 `${HOME}/.cache/huggingface:/root/.cache/huggingface` 复用宿主机约 505 MB 模型缓存；README 补充 Docker daemon 启动与相关排错说明。静态安全基线测试验证 Dockerfile 不烘焙 `.env`、compose 通过 `env_file` 运行时注入密钥，并校验 Streamlit 镜像从 `src/` 复制前端模块且包含 `.streamlit` 主题配置 |

## 13. 维护指南：新增测试

1. 选择正确目录与分层标记，并必须添加场景标记（`positive`/`boundary`/`error`）。
2. 若属于核心业务路径，添加 `@pytest.mark.core_path("...")`。
3. 复用 `tests/fixtures` 工厂与 JSON 数据；新样例数据放入 `tests/fixtures/data/` 并在 `factories.py` 提供构造器。
4. 不依赖真实网络、真实时间顺序与外部密钥；使用 `monkeypatch` 并在必要时清理 `lru_cache`。
5. 本地执行 `make test` 确认用例通过、覆盖率与核心路径场景均满足门禁。
6. 若新增核心业务路径，需同步更新 `tests/quality_gate_manifest.json` 与本文档。
