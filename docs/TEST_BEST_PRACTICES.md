# 测试最佳实践落地指南

本文档沉淀本项目已落地的可测试性改造、Mock 数据统一管理、命名规范、Mock 策略与可视化报告配置，供后续开发直接复用。

## 1. 可测试性改造建议（代码设计层）

### 1.1 依赖注入替代全局硬编码

已落地示例：`client_server.process_prompt` 保持生产签名 `process_prompt(prompt)` 不变，同时接受可选关键字参数注入替身：

```python
async def process_prompt(
    prompt: str,
    *,
    model: Any = None,                                  # 替换 ChatOpenAI
    mcp_client_factory: Callable[[], Any] | None = None, # 替换 MultiServerMCPClient
    agent_factory: Callable[..., Any] | None = None,     # 替换 create_react_agent
) -> Dict[str, Any]:
    ...
    model_instance = model if model is not None else get_model()
    client_factory = mcp_client_factory or build_mcp_client
    make_agent = agent_factory or create_react_agent
```

同理，`streamlit_app.query_research_assistant(prompt, *, api_url=None, timeout=None)` 允许测试覆盖 API 地址与超时而不必改写模块全局变量。

**原则**：把“创建依赖”的函数（`get_model`、`build_mcp_client`、`get_document_converter`、`_get_encoder`）与“使用依赖”的逻辑分离，测试即可精准替换创建函数。

### 1.2 配置懒加载并快速失败

- 不在模块导入时强校验 `DEEPSEEK_API_KEY`/`DEEPSEEK_BASE_URL`/`DEEPSEEK_MODEL`，而是在 `get_model()` 调用时校验，避免测试/工具导入即崩溃。
- 所有环境变量读取统一走 `app_config.get_env_str/int/float`，支持默认值、空白回退与范围校验；错误信息仅包含变量名，不输出密钥值。
- 需要模块级配置（如 `API_URL`、`SERVER_PORT`）的测试可通过 `importlib.reload` 配合 `try/finally` 恢复。

### 1.3 将界面逻辑拆为纯函数

`streamlit_app.py` 中 `build_message_history`、`extract_ai_response`、`error_detail`、`_localize_error_detail` 均为无副作用纯函数，可脱离 Streamlit 运行时直接单测；`message_actions.py` 同样将 `build_message_key`、`build_copy_button_html`、`build_share_text`、`encode_share_content`、`decode_share_content`、`toggle_like`/`toggle_favorite` 等逻辑与界面渲染分离；`main()` 仅保留渲染与状态编排。这样既提高覆盖率，又让失败定位精确到函数。

### 1.4 懒加载重型/可选依赖

- `docling` 在 `get_document_converter()` 内部导入并缓存，未安装时给出可操作安装提示（`pip install -r requirements-docling.txt`）。
- `tiktoken` 编码器通过 `_get_encoder()` 懒加载并 `lru_cache`，测试用 `CharEncoder` 替换避免联网下载编码文件。
- 数据库/HTTP 客户端等长生命周期资源同样建议“懒加载 + 缓存 + 可替换工厂”。

### 1.5 输入边界集中校验

把边界规则收敛到可测试函数并定义为常量：

- `arxiv_server.validate_search_arguments`（`MAX_QUERY_LENGTH=500`、结果数 `1..50`、拒绝 bool）
- `docling_server.validate_article_url` / `validate_chunk_size`（`MAX_CHUNK_SIZE=200_000`）
- `client_server.ResearchRequest`（Pydantic `min_length`/`max_length` + 空白校验）

测试只需参数化枚举边界与异常矩阵即可系统性覆盖，无需重复构造复杂调用链。

### 1.6 异步工具的线程池隔离

MCP 工具使用 `await asyncio.to_thread(...)` 包装同步阻塞调用（arxiv 客户端、docling 转换、tiktoken 分片），避免阻塞事件循环；测试通过 `monkeypatch` 替换底层同步函数即可验证异步层行为与并发。

## 2. Mock 数据与测试替身统一管理

### 2.1 目录职责

| 位置 | 职责 | 使用方式 |
| --- | --- | --- |
| `tests/fixtures/data/*.json` | 声明式样例数据（arXiv 结果、Article、Markdown、Agent 响应） | 通过 `load_fixture_data()` 或 fixture 读取 |
| `tests/fixtures/factories.py` | 数据 -> 对象工厂、测试替身类 | `build_arxiv_results()`、`make_agent_response()`、`FakeMCPClient`、`FakeAgent`、`FakeChatModel`、`CharEncoder` |
| `tests/fixtures/fake_streamlit.py` | Streamlit 运行时替身 | `FakeStreamlit(state)`，记录渲染调用（含 `html`/`container`/`popover`/`expander`/`code` 与样式注入 `style_blocks`），并可注入按钮/单选框/输入值 |
| `tests/conftest.py` | 公共 fixture 与全局钩子 | 直接以参数名注入测试函数 |

### 2.2 规则

1. **禁止在测试函数中散落硬编码 Mock 数据**（如手写超长 dict）；优先使用工厂或 JSON 文件，保证唯一数据源。
2. 新增样例数据时：在 `tests/fixtures/data/` 增加 JSON，在 `factories.py` 提供工厂函数，并在 `tests/fixtures/__init__.py` 导出。
3. Mock 对象只提供被测代码真正使用的接口，保持轻量；例如 `FakeMCPClient` 仅实现 `async get_tools()` 并记录调用次数。
4. 替换第三方类时使用 `monkeypatch.setattr(module, "ClassName", FakeClass)`（如 `client_server.ChatOpenAI`、`client_server.MultiServerMCPClient`），避免污染真实模块。
5. 对 `lru_cache` 装饰的函数（`get_document_converter`、`_get_encoder`），测试 fixture 在前后调用 `.cache_clear()`，防止用例间串扰。
6. 可选依赖缺失分支通过 `monkeypatch.setitem(sys.modules, "docling.document_converter", None)` 模拟 `ImportError`，无需卸载真实包。

### 2.3 标准替身示例

```python
# 构造 Agent 响应（统一工厂）
from tests.fixtures.factories import FakeAgent, FakeMCPClient, make_agent_response

agent = FakeAgent(
    make_agent_response([
        {"type": "human", "content": "question"},
        {"type": "ai", "content": "answer"},
    ])
)
result = await process_prompt(
    "question",
    model=object(),
    mcp_client_factory=lambda: FakeMCPClient(tools=["search_arxiv"]),
    # process_prompt 会额外传入 state_modifier=AGENT_SYSTEM_PROMPT，替身需接收 **kwargs
    agent_factory=lambda model, tools, **kwargs: agent,
)
```

```python
# 替换 Streamlit 运行时（单元测试）
fake = FakeStreamlit()
monkeypatch.setattr(streamlit_app, "st", fake)
fake.chat_input_value = "hello"
streamlit_app.main()
assert fake.session_state.chats[1]["messages"][-1]["role"] == "assistant"
```

```python
# E2E：AppTest 真实执行脚本，requests.post 路由到 FastAPI TestClient
monkeypatch.setattr(requests, "post", fake_post_using_testclient)
at = AppTest.from_file("src/streamlit_app.py", default_timeout=20)
at.run()
at.chat_input[0].set_value("hello").run()
assert not at.exception
```

## 3. 测试用例标准化命名规范

| 对象 | 规范 | 示例 |
| --- | --- | --- |
| 目录 | `tests/<layer>/`，五层固定：`unit`/`integration`/`e2e`/`security`/`performance` | `tests/unit/` |
| 文件 | `test_<模块或功能>.py` | `test_docling_server.py`、`test_streamlit_main.py` |
| 函数 | `test_<被测对象>_<行为>_<可选场景>`，使用小写蛇形 | `test_validate_article_url_blocks_ssrf_targets` |
| 参数化 ID | 用 `@pytest.mark.parametrize` 明确输入矩阵；可用 `pytest.param(..., id="...")` 增强可读性 | 见 URL/参数校验矩阵 |
| fixture | 名词短语小写蛇形，返回资源 | `sample_articles`、`fake_mcp_client`、`clear_docling_caches` |
| 测试类 | 仅当需要分组共享辅助方法时使用 `Test<Feature>` | 当前以函数式为主，避免冗余类层级 |

每个用例必须包含：

1. 一个分层标记：`@pytest.mark.unit|integration|e2e|security|performance`
2. 至少一个场景标记：`@pytest.mark.positive|boundary|error`
3. 属于核心路径时：`@pytest.mark.core_path("<name>")`
4. 中文 docstring：一句话说明“什么场景 -> 期望行为”

> 标记缺失会在收集阶段被 `tests/conftest.py` 直接拒绝执行。

## 4. 测试编写与断言最佳实践

- **隔离**：所有环境变量修改用 `monkeypatch.setenv/delenv`；文件/全局状态在用例结束时自动恢复。
- **异常断言要精确**：`with pytest.raises(ValueError, match="...")`，避免笼统捕获掩盖回归。
- **参数化边界矩阵**：将非法输入集中到 `parametrize` 列表，覆盖空值、类型错误、上限+1、bool/浮点误传等。
- **只断言可观察行为**：优先断言返回值、状态码、响应体、session_state、调用记录，而非私有实现细节。
- **不依赖执行顺序**：不共享可变全局状态；FakeStreamlit/FakeMCPClient/FakeAgent 每条用例独立创建。
- **保持离线与确定性**：不发起真实网络请求；不依赖真实时间戳的精确值（标题仅断言前缀）；性能阈值留足余量。
- **安全断言**：对错误响应同时断言状态码、固定 detail 文案以及“敏感字段不出现”（如 `sk-...`、堆栈路径、内部异常文本）。
- **文案与主题断言**：界面文案测试断言中文常量且无旧英文残留；主题测试同时断言 `.streamlit/config.toml` 与 `THEME_CSS` 的关键色值、悬停/焦点/响应式规则，避免样式与配色局部硬编码。

## 5. 可视化测试报告配置

已在 `pyproject.toml` 的 pytest `addopts` 中统一启用：

```toml
addopts = [
  "--cov=app_config", "--cov=arxiv_server", "--cov=docling_server",
  "--cov=client_server", "--cov=message_actions", "--cov=streamlit_app",
  "--cov-branch",
  "--cov-report=term-missing:skip-covered",
  "--cov-report=html:reports/htmlcov",
  "--cov-report=xml:reports/coverage.xml",
  "--cov-report=json:reports/coverage.json",
  "--junitxml=reports/junit.xml",
  "--html=reports/pytest-report.html",
  "--self-contained-html",
]
```

| 报告 | 路径 | 查看/用途 |
| --- | --- | --- |
| pytest HTML 报告 | `reports/pytest-report.html` | 浏览器直接打开：逐用例状态、耗时、失败详情 |
| 覆盖率 HTML 报告 | `reports/htmlcov/index.html` | 浏览器查看逐文件行/分支高亮与缺失行 |
| 覆盖率 XML/JSON | `reports/coverage.xml`、`reports/coverage.json` | CI/门禁脚本与代码平台集成 |
| JUnit XML | `reports/junit.xml` | CI 测试结果面板/第三方平台 |
| 结构化结果 | `reports/test_results.json` | 含分层/场景/核心路径标记，供门禁统计 |
| 门禁报告 | `reports/quality_gate.json`、`reports/quality_gate.log` | 门禁结论与逐条失败原因 |
| 正式测试报告 | `reports/TEST_REPORT.md` | 由 `scripts/generate_test_report.py` 汇总生成 |
| 原始日志 | `reports/pytest.log` | `scripts/run_tests.sh` / 钩子 / CI 留痕 |

使用建议：

- 本地开发看 `pytest-report.html` 与 `htmlcov/index.html`；
- 提交/PR 失败时先看 `reports/quality_gate.log` 的“未通过原因”，再看 `reports/pytest.log` 定位失败用例；
- CI 通过 Artifacts 上传整个 `reports/`，并在 Job Summary 中展示门禁摘要。

## 6. 质量门禁与自动化落地

### 6.1 门禁清单即配置

`tests/quality_gate_manifest.json` 集中定义阈值与核心路径：

```json
{
  "quality_gates": {
    "line_coverage_min": 90.0,
    "branch_coverage_min": 85.0,
    "max_failed_tests": 0,
    "max_errored_tests": 0,
    "max_skipped_tests": 0
  },
  "core_paths": {
    "arxiv_search": {"required_scenarios": ["positive", "boundary", "error"]},
    "docling_extract": {"required_scenarios": ["positive", "boundary", "error"]},
    "client_research": {"required_scenarios": ["positive", "boundary", "error"]},
    "ui_chat": {"required_scenarios": ["positive", "boundary", "error"]}
  },
  "min_tests_per_core_scenario": 1
}
```

修改门槛或新增核心路径只需更新该 JSON，脚本与报告自动生效。

### 6.2 本地钩子

```bash
make hooks   # chmod +x 钩子并执行 git config core.hooksPath .githooks
```

- `pre-commit`：执行 `scripts/run_tests.sh`，失败阻止提交。
- `pre-push`：再次执行全量测试与门禁，作为合并前防线。
- 紧急情况下可用 `git commit --no-verify` 跳过，但 CI 仍会强制执行。

### 6.3 CI 流水线

`.github/workflows/ci.yml` 在 push / PR 时触发 Python 3.10 与 3.12 矩阵全量测试；`run_tests.sh` 返回非零时 job 失败阻断合并；`if: always()` 上传报告与日志并输出摘要。

## 7. 常见反模式与自查清单

| 反模式 | 正确做法 |
| --- | --- |
| 在测试中硬编码大量 Mock dict | 放入 `tests/fixtures/data` 并通过工厂构造 |
| 测试直接请求真实 arXiv/LLM | monkeypatch/工厂注入替身，离线可运行 |
| 仅测试正常路径 | 每条核心路径必须有正/边/异常三类场景标记 |
| 用 `assert exc` 笼统断言异常 | `pytest.raises(SpecificError, match=...)` |
| 修改 `os.environ` 不恢复 | 统一使用 `monkeypatch` |
| 依赖测试执行顺序/共享可变状态 | 每例独立构造状态与替身，清理 lru_cache |
| 跳过用例凑覆盖率 | 门禁 `max_skipped_tests=0`，需彻底移除或修复 |
| 只满足覆盖率数字 | 门禁同时检查核心路径场景覆盖与脱敏等安全断言 |

**提交前自查**：分层/场景标记齐全 → 复用统一 Mock → 断言具体且可读 → `make test` 通过 → 需要时 `make report` 更新 `reports/TEST_REPORT.md`。
