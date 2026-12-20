# MCP Arxiv Research Assistant（DeepSeek 版）

基于 **Model Context Protocol (MCP)**、**LangChain / LangGraph**、**FastAPI** 与 **Streamlit** 的学术论文研究助手：通过 DeepSeek 对话模型驱动 ReAct Agent，协调 arXiv 检索与 DocLing PDF 解析两个 MCP 服务，完成“检索论文 → 读取全文/预览 → 生成研究回答”的完整流程。

- 对话模型：DeepSeek OpenAI 兼容接口（默认 `deepseek-chat`）
- 测试底座：`pytest` 生态（`pytest-asyncio`、`pytest-cov`、`pytest-html`、`pytest-xdist`）
- 质量保障：分层测试（单元 / 集成 / 端到端 / 安全 / 性能）+ 硬性质量门禁（行覆盖 >= 90%、分支覆盖 >= 85%）+ 本地 Git 钩子与 GitHub Actions 流水线

---

## 1. 功能概览

| 能力 | 说明 |
| --- | --- |
| arXiv 论文检索 | MCP 工具 `search_arxiv(query, max_results)`：参数校验、检索并格式化输出标题/日期/PDF 链接/摘要 |
| 论文全文提取 | MCP 工具 `extract_article_content(article_url)`：基于 DocLing 将 PDF 转为 Markdown，内置 SSRF 防护 |
| 论文内容预览 | MCP 工具 `get_article_preview(article_url, chunk_size)`：按 token 上限返回开头片段 |
| 研究问答 API | FastAPI `POST /research`：请求校验、ReAct Agent 调用、消息序列化、错误脱敏（422/503/502） |
| 健康检查 | FastAPI `GET /health`：供 Docker Compose / 编排系统探活 |
| 聊天界面 | Streamlit 多会话聊天 UI：全中文界面、青春活力主题配色、会话切换/清空、多轮历史拼接、错误友好提示、助手回答操作栏（复制/点赞/分享到微信/收藏）、侧边栏收藏夹与分享链接只读查看 |

### 架构与数据流

```
用户浏览器
   │ 输入研究问题
   ▼
Streamlit UI (src/streamlit_app.py, 端口 8501)
   │ HTTP POST /research {"prompt": "..."}（显式超时，可配置 RESEARCH_API_URL）
   ▼
FastAPI Client (src/client_server.py, 端口 8080)
   │ LangGraph create_react_agent + ChatOpenAI
   │   └─ DeepSeek 模型：DEEPSEEK_MODEL / DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL
   │ MultiServerMCPClient（ARXIV_SERVER_URL / DOCLING_SERVER_URL）
   ├──────────────► arXiv MCP (src/arxiv_server.py, 端口 8000/sse)
   │                   └─ search_arxiv
   └──────────────► DocLing MCP (src/docling_server.py, 端口 8001/sse)
                       ├─ extract_article_content
                       └─ get_article_preview
```

### 项目目录

```
.
├── src/                         # 项目核心源码（pytest 通过 pythonpath 引入）
│   ├── app_config.py            # 通用环境变量读取与校验（仅依赖标准库）
│   ├── arxiv_server.py          # arXiv MCP 服务
│   ├── docling_server.py        # DocLing MCP 服务（SSRF 防护、懒加载 docling/tiktoken）
│   ├── client_server.py         # FastAPI 协调服务 + ReAct Agent（DeepSeek 模型）
│   ├── streamlit_app.py         # Streamlit 聊天界面
│   └── message_actions.py       # 助手回答操作模块（复制/点赞/微信分享/收藏）
├── .streamlit/config.toml       # Streamlit 青春活力主题与客户端配置
├── .env.template                # 环境变量模板（可提交，不含密钥）
├── .env                         # 本地真实配置（已被 .gitignore 忽略，切勿提交）
├── requirements.txt             # 运行时依赖（版本固定）
├── requirements-docling.txt     # 可选重型依赖 docling（PDF OCR 解析）
├── requirements-dev.txt         # 开发/测试依赖（运行时依赖 + pytest 生态）
├── pyproject.toml               # pytest / coverage / 报告配置
├── Makefile                     # 常用工程命令入口
├── run_arxiv_server.sh          # 启动 arXiv MCP 服务
├── run_docling_server.sh        # 启动 DocLing MCP 服务
├── run_client.sh                # 启动 FastAPI 服务
├── run_app.sh                   # 启动 Streamlit 界面
├── kill_all.sh                  # 停止本地 8000/8001/8080/8501 端口服务
├── docker/                      # 四个服务的 Dockerfile
├── docker-compose.yml           # 一键编排（健康检查 + 依赖顺序 + 运行时注入 .env）
├── scripts/
│   ├── run_tests.sh             # 一键全量测试 + 覆盖率 + 质量门禁
│   ├── check_quality_gate.py    # 质量门禁校验脚本
│   └── generate_test_report.py  # 生成正式测试报告 reports/TEST_REPORT.md
├── tests/                       # 分层测试体系（unit/integration/e2e/security/performance）
├── docs/
│   ├── TEST_DESIGN.md           # 测试设计文档
│   └── TEST_BEST_PRACTICES.md   # 测试最佳实践指南
├── reports/TEST_REPORT.md       # 正式测试报告（入库留档）
├── .githooks/                   # pre-commit / pre-push 全量测试钩子
└── .github/workflows/ci.yml     # GitHub Actions 测试与门禁流水线
```

---

## 2. 环境变量说明

### 2.1 DeepSeek 模型配置（`src/client_server.py` 使用）

| 变量 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `DEEPSEEK_API_KEY` | 是 | - | DeepSeek API 密钥（在 https://platform.deepseek.com 获取） |
| `DEEPSEEK_BASE_URL` | 否 | `https://api.deepseek.com` | DeepSeek OpenAI 兼容接口地址 |
| `DEEPSEEK_MODEL` | 否 | `deepseek-chat` | 对话模型名称（如 `deepseek-chat`、`deepseek-reasoner`） |

> 缺失 `DEEPSEEK_API_KEY` 时 `get_model()` 会快速失败并只报告变量名，不会输出密钥内容；`/research` 会返回 503。

### 2.2 其他可选配置（均有默认值）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `ARXIV_SERVER_HOST` / `ARXIV_SERVER_PORT` | `0.0.0.0` / `8000` | arXiv MCP 监听地址与端口 |
| `ARXIV_REQUEST_TIMEOUT` | `15` | arXiv API 单次请求超时（秒，>= 1），避免网络不通时长时间挂起 |
| `ARXIV_NUM_RETRIES` | `1` | arXiv API 最大重试次数（0~10） |
| `DOCLING_SERVER_HOST` / `DOCLING_SERVER_PORT` | `0.0.0.0` / `8001` | DocLing MCP 监听地址与端口 |
| `CLIENT_HOST` / `CLIENT_PORT` | `0.0.0.0` / `8080` | FastAPI 监听地址与端口 |
| `RESEARCH_TIMEOUT` | `120` | 单次 `/research` 整体执行超时（秒，>= 1），覆盖 LLM 规划与全部 MCP 工具调用；应小于 `RESEARCH_API_TIMEOUT` |
| `ARXIV_SERVER_URL` | `http://localhost:8000/sse` | Client 访问 arXiv MCP 的地址（Compose 注入服务名） |
| `DOCLING_SERVER_URL` | `http://localhost:8001/sse` | Client 访问 DocLing MCP 的地址（Compose 注入服务名） |
| `RESEARCH_API_URL` | `http://localhost:8080/research` | Streamlit 访问 FastAPI 的地址 |
| `RESEARCH_API_TIMEOUT` | `300` | Streamlit 请求超时（秒，>= 1） |
| `STREAMLIT_SHARE_BASE_URL` | `http://localhost:8501` | 生成微信分享链接时使用的浏览器可访问基础地址；远程部署时改为实际访问地址 |
| `DOCLING_ALLOWED_HOSTS` | 空 | DocLing SSRF 白名单（逗号分隔，如 `arxiv.org,export.arxiv.org`） |
| `DOCLING_ENABLE_OCR` | `false` | DocLing OCR 开关；默认关闭以跳过 EasyOCR 权重的 GitHub 下载，解析扫描版 PDF 时可设为 `true` |
| `HF_ENDPOINT` | 官方 `https://huggingface.co` | DocLing 首次解析 PDF 时下载模型的 HuggingFace 地址；国内网络可设为 `https://hf-mirror.com` |
| `PIP_INDEX_URL` | 官方源 | Docker 构建时 PyPI 镜像源（国内可用清华源） |
| `PYTORCH_CPU_INDEX_URL` / `PYTORCH_CPU_FIND_LINKS` | 官方 CPU 源 | DocLing 镜像构建 PyTorch CPU 轮子镜像 |
| `PIP_FIND_LINKS` | 空 | DocLing 镜像离线 wheel 缓存目录/HTTP 地址 |

### 2.3 超时与网络保护机制

一次 `/research` 请求会串联 DeepSeek LLM、arXiv 与 DocLing 多个外部依赖。为避免任一上游网络异常导致请求无限挂起，项目设置了三层超时：

| 层级 | 配置项 | 默认值 | 超时后的行为 |
| --- | --- | --- | --- |
| arXiv 单次 HTTP 请求 | `ARXIV_REQUEST_TIMEOUT` / `ARXIV_NUM_RETRIES` | 15 秒 / 1 次 | 为 `arxiv.Client` 的 `requests.Session` 注入 connect/read 超时并限制重试，检索快速失败并由 MCP 工具包装为可读错误 |
| `/research` 整体执行 | `RESEARCH_TIMEOUT` | 120 秒 | `asyncio.wait_for` 覆盖 LLM 规划与全部 MCP 工具调用，超时后取消协程并返回脱敏的 HTTP 502 |
| Streamlit 前端请求 | `RESEARCH_API_TIMEOUT` | 300 秒 | 前端读超时仅作为最后兜底；因其大于后端 `RESEARCH_TIMEOUT`，正常情况下会先收到后端返回的 502 错误并由界面展示 |

> DocLing 首次解析 PDF 时会从 HuggingFace 下载约 505 MB 模型（`ds4sd/docling-models`，revision `v2.1.0`）并缓存到 `~/.cache/huggingface`。若当前网络无法访问 `huggingface.co`（连接可能长期停留在 `SYN_SENT`），在 `.env` 设置 `HF_ENDPOINT=https://hf-mirror.com` 并重启 `docling_server.py`；模型只需下载一次，后续转换直接命中本地缓存。
> DocLing 默认关闭 OCR（`DOCLING_ENABLE_OCR=false`），避免首次解析时 EasyOCR 再从 GitHub 下载检测/识别模型；arXiv 等数字版 PDF 自带文本层不受影响。需要解析扫描版 PDF 时再将其设为 `true`。

---

## 3. 开发环境搭建（详细步骤）

> 推荐 Python 3.10 ~ 3.12；本项目已在 Python 3.12 本地验证，CI 矩阵覆盖 3.10 与 3.12。
> 仓库中已保留本地虚拟环境 `.venv/`（不纳入 Git），如果你重新克隆项目，可按下面步骤重建。

### 步骤 1：准备代码与虚拟环境

```bash
cd mcp-arxiv-research-agent

# 方式 A：直接复用已有 .venv（当前机器已安装全部依赖）
source .venv/bin/activate
python --version

# 方式 B：重新创建虚拟环境（首次搭建或换机器）
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 步骤 2：安装运行时依赖

```bash
# 核心依赖（arXiv MCP、DocLing MCP、FastAPI Client、Streamlit 均只需这一份）
pip install -r requirements.txt

# 可选：真实解析 PDF 需要 docling（体积较大，会拉取 ML 模型/CPU 版 PyTorch）
# 如只需运行检索 + 聊天，或只跑测试，可跳过这一步
pip install -r requirements-docling.txt
```

国内网络可在命令后追加镜像源，例如：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 步骤 3：配置环境变量

```bash
cp .env.template .env
```

编辑 `.env`，填入真实配置（本仓库本地 `.env` 已配置好 DeepSeek）：

```dotenv
DEEPSEEK_API_KEY=你的DeepSeek密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
# 国内网络无法访问 huggingface.co 时启用镜像（DocLing 首次解析需下载模型）
HF_ENDPOINT=https://hf-mirror.com
```

> 安全提示：`.env` 已被 `.gitignore` 忽略，**不要提交到 Git**；`.env.template` 只保留占位符。
> 如需局域网/容器外访问其他主机上的 MCP 服务，可额外设置 `ARXIV_SERVER_URL` / `DOCLING_SERVER_URL`。
> `arxiv_server.py`、`docling_server.py`、`client_server.py` 都会在启动时加载 `.env`；修改超时、镜像等配置后需重启对应服务。

### 步骤 4：启动项目（本地开发方式，4 个终端）

启动脚本会自动优先使用 `.venv` 中的解释器（也可手动执行 `source .venv/bin/activate` 后运行），分别在 4 个终端启动：

```bash
# 终端 1：arXiv MCP 服务（默认 0.0.0.0:8000，SSE 端点 /sse）
bash run_arxiv_server.sh

# 终端 2：DocLing MCP 服务（默认 0.0.0.0:8001，SSE 端点 /sse）
bash run_docling_server.sh

# 终端 3：FastAPI 协调服务（默认 0.0.0.0:8080，自动加载 .env）
bash run_client.sh

# 终端 4：Streamlit 聊天界面（默认 8501）
bash run_app.sh
```

也可以直接使用 Python 命令（源码位于 `src/` 目录；启动脚本已自动处理 `PYTHONPATH`，手动启动 Streamlit 时显式指定）：

```bash
python src/arxiv_server.py
python src/docling_server.py
python src/client_server.py
PYTHONPATH=src streamlit run src/streamlit_app.py
```

### 步骤 5：验证服务可用

```bash
# 1) FastAPI 健康检查
curl http://localhost:8080/health
# 期望：{"status":"ok"}

# 2) 发起一次研究请求（会真实调用 DeepSeek + arXiv + DocLing）
curl -m 130 -s -X POST http://localhost:8080/research \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "请检索关于 retrieval augmented generation 的近期论文并总结一篇"}' | python -m json.tool
# 若约 120 秒返回 HTTP 502，说明已触发后端 RESEARCH_TIMEOUT 保护；请结合
# client_server.py / docling_server.py 终端日志定位具体上游超时原因

# 3) 浏览器打开 Streamlit UI
open http://localhost:8501
```

在界面中输入问题即可进行多会话聊天，界面功能如下：

- **多会话管理**：侧边栏「新建对话」创建并切换到新会话，会话标题形如 `对话 2（10:30）`；「清空当前对话」仅清空当前会话消息；在「我的对话」列表中切换历史会话，空会话会展示引导提示。
- **助手回答操作栏**：每条助手回答下方提供四个操作入口——「复制」（优先浏览器剪贴板 API，失败时自动降级并给出中文状态提示）、「点赞/已赞」、「分享到微信」（弹层内提供可复制的微信分享文案与 `?share=` 分享链接；回答过长无法生成链接时提示改用分享文案）、「收藏/已收藏」。
- **收藏夹**：侧边栏「收藏夹（N）」列出已收藏回答，支持展开查看完整内容与来源会话，并可点击「取消收藏」。
- **分享链接只读页**：好友打开 `?share=<token>` 时，页面顶部以只读展开容器展示分享的回答，不写入当前聊天历史；令牌无效或损坏时展示中文提示。
- **统一主题**：页面全部用户可见文案统一为简体中文，采用青绿 / 天蓝 / 珊瑚橙 / 明黄的青春活力配色，按钮、输入框、聊天卡片、提示框、标签页及悬停/焦点状态风格一致。

### 步骤 6：停止本地服务

```bash
bash kill_all.sh
```

### 方式二：Docker Compose 一键启动

> 先确保 Docker Desktop / Docker 守护进程已启动（macOS 可执行 `open -a Docker`，等待 `docker info` 正常返回后再继续）。若报错 `failed to connect to the docker API at unix://.../.docker/run/docker.sock ... no such file or directory`，说明 Docker daemon 尚未启动。

```bash
# 0) 确认 Docker daemon 就绪（macOS 若未启动先执行 open -a Docker）
docker info >/dev/null

# 1) 确保 .env 已填写 DEEPSEEK_API_KEY 等配置
docker compose up -d --build

# 查看状态与日志
docker compose ps
docker compose logs -f client-server

# 停止并移除容器
docker compose down
```

启动后的端口：

| 服务 | 端口 | 端点 |
| --- | --- | --- |
| arxiv-server | 8000 | `GET /sse`（MCP SSE） |
| docling-server | 8001 | `GET /sse`（MCP SSE） |
| client-server | 8080 | `POST /research`、`GET /health` |
| streamlit-app | 8501 | Web UI（`/_stcore/health` 为健康检查） |

> Compose 通过 `env_file: .env` 在运行时注入密钥，Dockerfile 不会把 `.env` 烘焙进镜像。
>
> DocLing 镜像（`docker/Dockerfile.docling`）基于 Python 3.10，显式固定了与 `mcp==1.4.1` 兼容的 `pydantic==2.10.5` / `pydantic-core==2.27.2` / `pydantic-settings==2.7.1` / `python-dotenv==1.0.1`，以及 `numpy==1.26.4` / `opencv-python-headless==4.11.0.86`，避免解析到不兼容的新版本导致容器重启或 pip 反复回溯下载大体积 wheel。
>
> `docker-compose.yml` 为 `docling-server` 透传 `HF_ENDPOINT`、`HF_HOME`、`DOCLING_ENABLE_OCR`、`DOCLING_ALLOWED_HOSTS`，并挂载 `${HOME}/.cache/huggingface:/root/.cache/huggingface` 复用宿主机已下载的 DocLing 模型缓存，容器首次解析 PDF 时无需重复下载约 505 MB 模型。

---

## 4. 测试环境搭建与使用（详细步骤）

> 测试环境与开发环境共用 `.venv`，测试全程**离线、确定性、无需 API Key、无需 docling**。
> 所有外部依赖（LLM、MCP 客户端、MCP 服务、DocLing 转换器、tiktoken 编码器、Streamlit 运行时）均通过统一 Mock 工厂替换。

### 步骤 1：安装测试依赖

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt   # 或 make install-dev
```

`requirements-dev.txt` 在 `requirements.txt` 基础上追加：
`httpx`、`pytest`、`pytest-asyncio`、`pytest-cov`、`pytest-html`、`pytest-xdist`。

### 步骤 2：一键执行全量测试 + 覆盖率 + 质量门禁（推荐）

```bash
bash scripts/run_tests.sh    # 或 make test
```

执行流程：
1. 运行 `pytest` 全量用例，自动收集行/分支覆盖率并生成 HTML/XML/JSON、JUnit、pytest-html 报告；
2. 运行 `scripts/check_quality_gate.py` 校验硬性门槛；
3. 任一步失败返回非零退出码（可直接用于本地钩子/CI 阻断）。

### 步骤 3：分层执行测试（本地快速迭代）

```bash
# Makefile 快捷命令（等价于 pytest -m <layer> --no-cov -q）
make test-unit          # 单元测试：tests/unit/
make test-integration   # 集成测试：tests/integration/
make test-e2e           # 端到端测试：tests/e2e/
make test-security      # 安全测试：tests/security/
make test-performance   # 性能测试：tests/performance/

# 直接使用 pytest 的等价写法
.venv/bin/python -m pytest -m unit --no-cov -q
.venv/bin/python -m pytest -m "integration or e2e" --no-cov -q
.venv/bin/python -m pytest tests/unit/test_client_server.py -q
.venv/bin/python -m pytest -k deepseek -q
```

> 注：分层/单文件/关键字执行会把 `reports/pytest-report.html` 更新为当前子集，但不会覆盖全量门禁数据 `reports/test_results.json`；查看完整 HTML 报告前请先执行一次全量 `make test`。

### 步骤 4：单独校验门禁 / 生成正式测试报告

```bash
# 基于最近一次 reports/ 产物重新校验质量门禁
make gate               # 或 .venv/bin/python scripts/check_quality_gate.py

# 生成正式 Markdown 测试报告（reports/TEST_REPORT.md）
make report             # 或 .venv/bin/python scripts/generate_test_report.py
```

### 步骤 5：查看测试报告与覆盖率

| 产物 | 路径 | 用途 |
| --- | --- | --- |
| pytest 可视化 HTML 报告 | `reports/pytest-report.html` | 浏览器打开：逐用例状态、耗时、失败详情 |
| 覆盖率 HTML 报告 | `reports/htmlcov/index.html` | 浏览器打开：逐文件行/分支高亮与缺失行 |
| 覆盖率 XML / JSON | `reports/coverage.xml`、`reports/coverage.json` | CI 与门禁脚本消费 |
| JUnit XML | `reports/junit.xml` | CI 测试结果面板集成 |
| 结构化执行结果 | `reports/test_results.json` | 含分层/场景/核心路径标记与逐用例结果 |
| 质量门禁报告 | `reports/quality_gate.json`、`reports/quality_gate.log` | 门禁结论与未通过原因 |
| 原始测试日志 | `reports/pytest.log` | 最近一次全量测试完整日志 |
| 正式测试报告 | `reports/TEST_REPORT.md` | 汇总覆盖率、执行结果与质量评估结论（入库留档） |

### 步骤 6：启用本地自动化质量钩子

```bash
make hooks
# 等价于：
# chmod +x .githooks/pre-commit .githooks/pre-push scripts/run_tests.sh
# git config core.hooksPath .githooks
```

- `pre-commit`：每次 `git commit` 前自动执行 `scripts/run_tests.sh`，用例失败或覆盖率/门禁不达标直接阻断提交；
- `pre-push`：每次 `git push` 前再次执行全量测试与门禁，作为合并前最后防线；
- 远程仓库的 `.github/workflows/ci.yml` 在 `push` / `pull_request` 时以 Python 3.10 与 3.12 矩阵执行同一套脚本并自动阻断合并，同时上传 `reports/` 产物。

### 测试体系分层与质量门禁

| 分层 | 目录 | 覆盖内容 |
| --- | --- | --- |
| 单元测试 | `tests/unit/` | 所有核心工具函数与独立逻辑模块的细粒度验证（含边界与异常分支） |
| 集成测试 | `tests/integration/` | MCP 协议接口、FastAPI 路由、UI→API 契约与跨模块调用链路 |
| 端到端测试 | `tests/e2e/` | Streamlit AppTest → FastAPI → Agent 全链路闭环 |
| 安全测试 | `tests/security/` | SSRF、输入滥用、敏感信息泄漏脱敏、部署配置安全基线 |
| 性能测试 | `tests/performance/` | 接口延迟、吞吐与异步并发防退化 |

硬性质量门禁（配置于 `tests/quality_gate_manifest.json`，由 `scripts/check_quality_gate.py` 强制校验）：

- 行覆盖率 >= **90%**（当前已达 100%）
- 分支覆盖率 >= **85%**（当前已达 100%）
- 失败 / 错误 / 跳过用例数均 = **0**
- 4 条核心业务路径（`arxiv_search`、`docling_extract`、`client_research`、`ui_chat`）均需具备正向（`positive`）、边界（`boundary`）、异常（`error`）三类通过用例

### 编写新测试的规范（摘要）

1. 每个用例必须同时带**分层标记**（`unit`/`integration`/`e2e`/`security`/`performance`）与**场景标记**（`positive`/`boundary`/`error`），缺失会在收集阶段直接被 `tests/conftest.py` 拒绝；
2. 核心路径用例添加 `@pytest.mark.core_path("<path_name>")`；
3. Mock 数据统一放在 `tests/fixtures/data/*.json`，通过 `tests/fixtures/factories.py` 的工厂构造，禁止在测试函数中散落硬编码大段数据；
4. 环境变量修改统一使用 `monkeypatch.setenv/delenv`；涉及 `lru_cache` 的依赖在用例前后调用 `cache_clear()`；
5. 测试函数需包含中文 docstring 说明场景与预期；
6. 完成后执行 `make test` 确认用例、覆盖率与门禁全部通过，再执行 `make report` 更新正式报告。

详细设计与规范见 [docs/TEST_DESIGN.md](docs/TEST_DESIGN.md) 与 [docs/TEST_BEST_PRACTICES.md](docs/TEST_BEST_PRACTICES.md)。

---

## 5. API 与工具接口说明

### FastAPI（`src/client_server.py`，默认 8080）

| 方法 | 路径 | 请求体 | 响应 | 说明 |
| --- | --- | --- | --- | --- |
| GET | `/health` | - | `{"status": "ok"}` | 存活探针 |
| POST | `/research` | `{"prompt": "..."}`（1~32000 字符，非空白） | `{"messages": [{"human": "..."}, {"ai": "..."}]}` | 调用 ReAct Agent 完成研究问答 |

错误码：`422` 请求校验失败（UI 会直接展示后端返回的可读校验 `detail`）；`503` 缺少 `DEEPSEEK_API_KEY` 等配置；`502` Agent/上游执行失败或整体执行超过 `RESEARCH_TIMEOUT`（约 120 秒）时返回，响应已脱敏，不泄漏堆栈与密钥。

多轮会话说明：Streamlit 会把当前会话历史展平为单个 prompt 发送；为避免长回答后历史超限触发 422，前端通过 `MAX_HISTORY_CHARS = 30000`（低于后端 32000 上限）自动保留最近的连续历史并丢弃更早消息。

界面语言与主题说明：前端用户可见文案统一为简体中文（`arXiv`、`MCP`、`URL` 等专有名词保留原文），常见后端错误 `detail` 通过 `streamlit_app._localize_error_detail` 映射为可读中文提示；主题由 `.streamlit/config.toml`（Streamlit 原生主题：青绿主色 `#0d9488`、浅天蓝背景 `#f5fbff`、浅薄荷侧边栏、圆角与语义提示色、精简工具栏）与 `streamlit_app.py` 中的 `THEME_CSS`（全局 CSS 变量 `--app-*` 及按钮、输入框、聊天卡片、提示框、标签页、展开器、代码块、滚动条与悬停/焦点/窄屏响应式样式）共同控制，`message_actions.py` 的复制按钮复用同一组 CSS 变量，保证全站视觉风格统一；文字与背景保持足够对比度，并兼容 `prefers-reduced-motion` 减弱动效设置。

### MCP 工具

| 服务 | 工具 | 参数 | 返回 |
| --- | --- | --- | --- |
| arXiv (8000) | `search_arxiv` | `query`（<= 500 字符）、`max_results`（1~50） | 格式化论文列表（含真实 `Abs Url` 与 `PDF Url`）或 `No articles found for query: ...` |
| DocLing (8001) | `extract_article_content` | `article_url`（http/https、防 SSRF） | 论文 Markdown 全文 |
| DocLing (8001) | `get_article_preview` | `article_url`、`chunk_size`（1~200000） | 前 `chunk_size` token 预览 |

---

## 6. 开发指南与排错

### 模块职责速查

所有核心源码统一位于 `src/` 目录：

- `src/app_config.py`：`get_env_str/int/float/bool`，统一空白回退、范围/布尔校验与 `ConfigurationError`，错误信息不泄漏取值；
- `src/arxiv_server.py`：`validate_search_arguments`、`build_arxiv_client`（注入 `ARXIV_REQUEST_TIMEOUT` 与 `ARXIV_NUM_RETRIES`）、`Article.from_arxiv_result`（提取真实 `Abs Url` 与 `PDF Url`）、`get_articles_content`、MCP 工具 `search_arxiv`；同步网络调用通过 `asyncio.to_thread` 隔离；
- `src/docling_server.py`：`validate_article_url`（SSRF 防护）、`get_document_converter`（首次转换下载并缓存模型，默认通过 `DOCLING_ENABLE_OCR` 关闭 OCR）、`first_lines`、两个 MCP 工具；启动时加载 `.env`，`docling`/`tiktoken` 懒加载并缓存；
- `src/client_server.py`：`get_model`（DeepSeek）、`build_mcp_client`、`format_messages`、`process_prompt`（支持依赖注入与 `RESEARCH_TIMEOUT` 整体超时）、`AGENT_SYSTEM_PROMPT`（通过 `state_modifier` 强制仅引用工具返回的真实链接、禁止编造 arXiv 编号）、`MAX_PROMPT_LENGTH=32000` 请求校验与 FastAPI 路由；
- `src/streamlit_app.py`：纯函数 `query_research_assistant`（HTTP 错误优先展示后端 `detail` 并映射为中文）、`_localize_error_detail`（常见英文错误中文化）、`build_message_history`（支持 `max_chars` 自动裁剪旧历史，预算 `MAX_HISTORY_CHARS=30000`）、`extract_ai_response`、`error_detail`、主题样式 `THEME_CSS`/`inject_theme_styles` 与界面 `main`。
- `src/message_actions.py`：助手回答操作栏模块，提供复制（浏览器剪贴板 API + `execCommand` 回退，样式与全局主题变量一致）、点赞/取消点赞、分享到微信（中文分享文案与 `?share=` 可分享链接）、收藏/取消收藏及侧边栏收藏夹查看。

### 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 多轮追问或长会话报 `422 Unprocessable Entity` / `String should have at most 32000 characters` | 旧版本后端 prompt 上限为 8000 且多轮历史未裁剪；当前后端已放宽到 32000、前端按 30000 字符自动保留最近历史并展示可读中文校验信息。若仍出现，请重启 `client_server.py` 与 `streamlit_app.py`，并缩短单条输入或点击「新建对话」开启新会话 |
| 点击论文链接提示 `Article identifier '2507.xxxxx' not recognized` 等 arXiv 404 | 模型可能编造占位 arXiv 链接；`search_arxiv` 输出已补充真实 `Abs Url`/`PDF Url`，`client_server.py` 通过 `AGENT_SYSTEM_PROMPT` 强制追问链接时重新调用 `search_arxiv` 且仅引用工具返回的真实链接。请重启 `arxiv_server.py`、`client_server.py` 与 `streamlit_app.py` 后重新提问，不要沿用旧会话中的占位链接 |
| `/research` 返回 503 且提示 `DEEPSEEK_API_KEY` | `.env` 未配置或为空白；在 `.env` 中设置 `DEEPSEEK_API_KEY` 后重启 `client_server.py` |
| Streamlit 报「连接研究服务失败：... Read timed out. (read timeout=300.0)」 | 后端在 300 秒内未返回；先确认四个服务已重启并加载最新超时配置，再用 `curl -m 8 -o /dev/null -w '%{http_code}\n' 'https://export.arxiv.org/api/query?search_query=all:electron&max_results=1'` 检查 arXiv 是否可达；若卡在 DocLing 首次模型下载见下一行。重启后即使上游异常，`/research` 也会在 `RESEARCH_TIMEOUT`（默认 120 秒）内返回脱敏 502 |
| 修改代码或 `.env` 后行为没有变化 | 本地四个服务都是常驻进程，且超时/镜像等配置在模块导入时读取；先执行 `bash kill_all.sh`，再重新启动 `run_*.sh` 对应服务 |
| 日志提示 `ModuleNotFoundError: No module named 'docling'` | 未安装可选依赖；执行 `pip install -r requirements-docling.txt` |
| 本地运行脚本找不到 `python`/`streamlit` | 启动脚本会自动优先使用 `.venv`；若 `.venv` 不存在或依赖缺失，执行 `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt` |
| Docker 构建依赖下载缓慢 | 在 `.env` 设置 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple` 等镜像变量后重建 |
| `docker compose up -d --build` 报错 `failed to connect to the docker API at unix://.../.docker/run/docker.sock ... no such file or directory` | Docker Desktop / 守护进程未启动；macOS 执行 `open -a Docker`，等待 `docker info` 正常返回后重试 |
| `docling-server` 容器反复重启，日志出现 `ImportError: cannot import name 'eval_type_backport' from 'pydantic._internal._typing_extra'` | 未固定的 `pydantic 2.12+` 移除了 `eval_type_backport`，与 `mcp==1.4.1` 不兼容；`Dockerfile.docling` 已固定 `pydantic==2.10.5` 组合，执行 `docker compose build docling-server && docker compose up -d` 重建镜像（若仍有旧层缓存可加 `--no-cache`） |
| Docker 构建 DocLing 镜像时 pip 长时间停留在下载多个 `opencv-python-headless` / `numpy` 版本 | `langchain 0.3.17` 在 Python < 3.12 要求 `numpy<2`，未固定版本时 pip 会反复回溯下载大体积 wheel；`Dockerfile.docling` 已固定 `numpy==1.26.4` 与 `opencv-python-headless==4.11.0.86`，重新构建即可，无需手动中断 |
| DocLing 容器首次解析 PDF 仍重复下载约 505 MB 模型 | 确认 `docker-compose.yml` 已挂载 `${HOME}/.cache/huggingface:/root/.cache/huggingface` 且 `.env` 中 `HF_ENDPOINT` 可达；宿主机缓存可检查 `ls ~/.cache/huggingface/hub`，重建容器前不要删除该目录 |
| DocLing 抓取被 SSRF 策略拦截 | 仅允许公网地址；如确需访问特定主机，通过 `DOCLING_ALLOWED_HOSTS` 显式放行 |
| 首次解析 PDF 卡住或极慢 | DocLing 首次转换需从 HuggingFace 下载约 505 MB 模型（`ds4sd/docling-models` v2.1.0）并缓存到 `~/.cache/huggingface`；若 `huggingface.co` 不可达或解析到异常 IP（进程出现大量 `SYN_SENT`），在 `.env` 设置 `HF_ENDPOINT=https://hf-mirror.com` 后重启 `docling_server.py`，也可提前执行 `HF_ENDPOINT=https://hf-mirror.com .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('ds4sd/docling-models', revision='v2.1.0')"` 预下载模型。项目默认关闭 OCR（`DOCLING_ENABLE_OCR=false`）以避免 EasyOCR 再从 GitHub 下载模型；若需解析扫描版 PDF 且开启 OCR，首次转换需额外下载 EasyOCR 权重 |
| 端口冲突 | 通过 `ARXIV_SERVER_PORT` / `DOCLING_SERVER_PORT` / `CLIENT_PORT` 调整，或执行 `bash kill_all.sh` |

### 安全注意事项

- `.env` 含真实密钥，已在 `.gitignore` 中排除，禁止提交或写入镜像；
- API 错误响应经过脱敏，不暴露堆栈、内部路径或密钥；
- DocLing URL 校验默认拒绝 `localhost`、回环/私有/链路本地/保留地址、内嵌凭证以及十进制/十六进制/短格式/IPv4 映射 IPv6 等混淆 IP 字面量；
- 若密钥曾意外暴露，请立即在 DeepSeek 控制台轮换。

---

## 7. 文档导航

- 测试设计文档：[docs/TEST_DESIGN.md](docs/TEST_DESIGN.md)
- 测试最佳实践：[docs/TEST_BEST_PRACTICES.md](docs/TEST_BEST_PRACTICES.md)
- 正式测试报告：[reports/TEST_REPORT.md](reports/TEST_REPORT.md)
- CI 流水线：[.github/workflows/ci.yml](.github/workflows/ci.yml)
- 本地 Git 钩子：[.githooks/pre-commit](.githooks/pre-commit)、[.githooks/pre-push](.githooks/pre-push)
