"""client_server 单元测试。

覆盖请求模型校验、MCP 地址与模型配置读取、消息内容序列化、
``process_prompt`` 依赖注入链路与整体超时保护，以及 FastAPI ``/health``、
``/research`` 接口的状态码映射与错误信息脱敏。
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

import client_server
from app_config import ConfigurationError
from tests.fixtures.factories import (
    FakeAgent,
    FakeChatModel,
    FakeContextMCPClient,
    FakeMCPClient,
    make_agent_response,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def api_client() -> TestClient:
    """返回绑定到 FastAPI app 的同步测试客户端。"""
    return TestClient(client_server.app)


# ---------------------------------------------------------------------------
# ResearchRequest 请求模型
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("client_research")
def test_research_request_trims_prompt():
    """正向：合法 prompt 会被去除首尾空白。"""
    request = client_server.ResearchRequest(prompt="  find RAG papers  ")
    assert request.prompt == "find RAG papers"


@pytest.mark.boundary
@pytest.mark.core_path("client_research")
def test_research_request_accepts_max_length():
    """边界：长度恰好等于上限的 prompt 应被接受。"""
    prompt = "x" * client_server.MAX_PROMPT_LENGTH
    request = client_server.ResearchRequest(prompt=prompt)
    assert request.prompt == prompt


@pytest.mark.error
@pytest.mark.core_path("client_research")
@pytest.mark.parametrize(
    "bad_prompt", ["", "   ", "\n\t ", "x" * (client_server.MAX_PROMPT_LENGTH + 1)]
)
def test_research_request_rejects_blank_or_too_long(bad_prompt):
    """异常：空白或超长 prompt 触发 Pydantic 校验错误。"""
    with pytest.raises(ValidationError):
        client_server.ResearchRequest(prompt=bad_prompt)


@pytest.mark.error
def test_research_request_rejects_missing_prompt():
    """异常：缺少 prompt 字段时触发校验错误。"""
    with pytest.raises(ValidationError):
        client_server.ResearchRequest()


# ---------------------------------------------------------------------------
# MCP 地址与模型配置
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_get_mcp_server_urls_returns_defaults(monkeypatch):
    """正向：未配置环境变量时返回本地默认 MCP 地址与 sse 传输。"""
    monkeypatch.delenv("ARXIV_SERVER_URL", raising=False)
    monkeypatch.delenv("DOCLING_SERVER_URL", raising=False)
    assert client_server.get_mcp_server_urls() == {
        "arxiv": {"url": "http://localhost:8000/sse", "transport": "sse"},
        "docling": {"url": "http://localhost:8001/sse", "transport": "sse"},
    }


@pytest.mark.boundary
def test_get_mcp_server_urls_reads_env_override(monkeypatch):
    """边界：环境变量可覆盖 MCP 地址（Docker Compose 注入服务名）。"""
    monkeypatch.setenv("ARXIV_SERVER_URL", "http://arxiv-server:8000/sse")
    monkeypatch.setenv("DOCLING_SERVER_URL", "http://docling-server:8001/sse")
    urls = client_server.get_mcp_server_urls()
    assert urls["arxiv"]["url"] == "http://arxiv-server:8000/sse"
    assert urls["docling"]["url"] == "http://docling-server:8001/sse"


@pytest.mark.positive
def test_get_model_builds_deepseek_from_env(monkeypatch):
    """正向：DEEPSEEK_* 环境变量齐全时构建模型并透传 DeepSeek 参数。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setattr(client_server, "ChatOpenAI", FakeChatModel)

    model = client_server.get_model()
    assert isinstance(model, FakeChatModel)
    assert model.kwargs == {
        "model": "deepseek-chat",
        "api_key": "sk-test-secret",
        "base_url": "https://api.deepseek.com",
    }


@pytest.mark.boundary
def test_get_model_falls_back_to_deepseek_defaults(monkeypatch):
    """边界：BASE_URL/MODEL 未配置或为空白时回退 DeepSeek 默认配置。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.setattr(client_server, "ChatOpenAI", FakeChatModel)

    model = client_server.get_model()
    assert model.kwargs == {
        "model": "deepseek-chat",
        "api_key": "sk-test-secret",
        "base_url": "https://api.deepseek.com",
    }

    monkeypatch.setenv("DEEPSEEK_BASE_URL", "   ")
    monkeypatch.setenv("DEEPSEEK_MODEL", "  ")
    model = client_server.get_model()
    assert model.kwargs["base_url"] == "https://api.deepseek.com"
    assert model.kwargs["model"] == "deepseek-chat"


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_get_model_reports_missing_vars_without_leaking_values(monkeypatch):
    """异常：缺失 DEEPSEEK_API_KEY 时仅报告变量名，不泄漏密钥内容。"""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    with pytest.raises(ConfigurationError, match="DEEPSEEK_API_KEY") as exc_info:
        client_server.get_model()
    assert "sk-" not in str(exc_info.value)


@pytest.mark.error
def test_get_model_treats_blank_api_key_as_missing(monkeypatch):
    """异常：纯空白 DEEPSEEK_API_KEY 视为未配置并快速失败。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    with pytest.raises(ConfigurationError, match="DEEPSEEK_API_KEY"):
        client_server.get_model()


@pytest.mark.positive
def test_build_mcp_client_uses_server_urls(monkeypatch):
    """正向：build_mcp_client 用 get_mcp_server_urls 的结果初始化客户端。"""
    captured: dict = {}

    class FakeMultiServerMCPClient:
        """伪 MCP 客户端：仅记录初始化时传入的服务连接配置。"""

        def __init__(self, connections):
            """保存 connections 供断言验证。"""
            captured["connections"] = connections

    monkeypatch.setattr(
        client_server, "MultiServerMCPClient", FakeMultiServerMCPClient
    )
    client = client_server.build_mcp_client()
    assert isinstance(client, FakeMultiServerMCPClient)
    assert set(captured["connections"]) == {"arxiv", "docling"}


# ---------------------------------------------------------------------------
# 内容与消息序列化
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_stringify_content_handles_supported_types():
    """正向：字符串、文本块列表、None 与其他类型均可安全转文本。"""
    assert client_server._stringify_content("hello") == "hello"
    assert client_server._stringify_content(None) == ""
    assert (
        client_server._stringify_content(
            ["part-1", {"type": "text", "text": "part-2"}, {"text": 123}, {"foo": "bar"}]
        )
        == "part-1part-2"
    )
    assert client_server._stringify_content(42) == "42"


@pytest.mark.boundary
def test_stringify_content_ignores_unknown_blocks_in_list():
    """边界：内容列表中的非字符串/非字典块被安全忽略。"""
    content = [123, None, {"text": "ok"}, {"no_text": 1}]
    assert client_server._stringify_content(content) == "ok"


@pytest.mark.boundary
def test_stringify_content_empty_list_returns_empty():
    """边界：空内容列表返回空字符串。"""
    assert client_server._stringify_content([]) == ""


@pytest.mark.positive
@pytest.mark.core_path("client_research")
def test_format_messages_handles_objects(agent_responses):
    """正向：对象形式消息（含空内容）被转换为 {type: content} 列表。"""
    response = make_agent_response(agent_responses["research_success"]["messages"])
    formatted = client_server.format_messages(response["messages"])
    assert formatted == [
        {"human": "Find recent papers about RAG"},
        {
            "ai": "Here is a summary of the retrieved papers: Attention Is All You Need."
        },
    ]


@pytest.mark.boundary
@pytest.mark.core_path("client_research")
def test_format_messages_supports_dict_messages_and_skips_empty():
    """边界/异常：兼容 dict 消息与 role 字段，跳过无类型/空白/缺失内容的消息。"""
    messages = [
        {"role": "user", "content": "hello"},
        {"type": "ai", "content": [{"type": "text", "text": "world"}]},
        {"role": "tool", "content": "   "},
        {"content": "missing type"},
        {"type": "ai"},
        SimpleNamespace(type=None, content="ignored"),
        SimpleNamespace(type="ai", content=None),
    ]
    assert client_server.format_messages(messages) == [
        {"user": "hello"},
        {"ai": "world"},
    ]


@pytest.mark.boundary
def test_format_messages_empty_iterable():
    """边界：空消息序列返回空列表。"""
    assert client_server.format_messages([]) == []


# ---------------------------------------------------------------------------
# process_prompt 依赖注入链路
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("client_research")
async def test_process_prompt_runs_agent_with_injected_factories(agent_responses):
    """正向：通过注入的模型/MCP 客户端/Agent 工厂完成一次研究请求。"""
    fake_client = FakeMCPClient(tools=["search_arxiv", "extract_article_content"])
    agent = FakeAgent(
        make_agent_response(agent_responses["research_success"]["messages"])
    )
    captured: dict = {}

    def fake_agent_factory(model, tools, **kwargs):
        """记录注入的模型/工具/系统提示词并返回伪 Agent。"""
        captured["model"] = model
        captured["tools"] = tools
        captured["state_modifier"] = kwargs.get("state_modifier")
        return agent

    sentinel_model = object()
    result = await client_server.process_prompt(
        "  Find recent papers about RAG  ",
        model=sentinel_model,
        mcp_client_factory=lambda: fake_client,
        agent_factory=fake_agent_factory,
    )

    assert captured["model"] is sentinel_model
    assert captured["tools"] == ["search_arxiv", "extract_article_content"]
    assert captured["state_modifier"] == client_server.AGENT_SYSTEM_PROMPT
    assert "search_arxiv" in captured["state_modifier"]
    assert "2507.xxxxx" in captured["state_modifier"]
    assert fake_client.get_tools_calls == 1
    assert agent.calls == [
        (
            {
                "messages": [
                    {"role": "user", "content": "Find recent papers about RAG"}
                ]
            },
            False,
        )
    ]
    assert result == {
        "messages": [
            {"human": "Find recent papers about RAG"},
            {
                "ai": "Here is a summary of the retrieved papers: Attention Is All You Need."
            },
        ]
    }


@pytest.mark.positive
@pytest.mark.core_path("client_research")
async def test_process_prompt_uses_async_context_mcp_client(agent_responses):
    """正向：真实风格 MCP 客户端在 async with 会话内加载工具并执行 Agent。"""
    fake_client = FakeContextMCPClient(
        tools=["search_arxiv", "extract_article_content"]
    )
    agent = FakeAgent(
        make_agent_response(agent_responses["research_success"]["messages"])
    )
    captured: dict = {}

    def fake_agent_factory(model, tools, **kwargs):
        """记录工具列表并返回伪 Agent。"""
        captured["tools"] = tools
        return agent

    result = await client_server.process_prompt(
        "Find papers about RAG",
        model=object(),
        mcp_client_factory=lambda: fake_client,
        agent_factory=fake_agent_factory,
    )

    assert captured["tools"] == ["search_arxiv", "extract_article_content"]
    assert fake_client.entered == 1
    assert fake_client.exited == 1
    assert fake_client.get_tools_calls == 1
    assert result["messages"][-1]["ai"].startswith("Here is a summary")


@pytest.mark.boundary
async def test_load_mcp_tools_accepts_sync_and_async_clients():
    """边界：_load_mcp_tools 同时兼容同步返回与协程返回的 get_tools()。"""
    sync_client = FakeContextMCPClient(tools=["sync-tool"])
    async with sync_client:
        assert await client_server._load_mcp_tools(sync_client) == ["sync-tool"]

    async_client = FakeMCPClient(tools=["async-tool"])
    assert await client_server._load_mcp_tools(async_client) == ["async-tool"]


@pytest.mark.positive
@pytest.mark.core_path("client_research")
async def test_process_prompt_uses_default_factories(monkeypatch, agent_responses):
    """正向：未注入工厂时回退到生产工厂（get_model/build_mcp_client/create_react_agent）。"""
    fake_client = FakeMCPClient(tools=[])
    agent = FakeAgent(
        make_agent_response(agent_responses["research_success"]["messages"])
    )
    captured: dict = {}

    monkeypatch.setattr(
        client_server, "get_model", lambda: captured.setdefault("model", FakeChatModel())
    )
    monkeypatch.setattr(
        client_server,
        "build_mcp_client",
        lambda: captured.setdefault("client", fake_client),
    )

    def fake_create_react_agent(model, tools, **kwargs):
        """替换生产 Agent 工厂，记录参数并返回伪 Agent。"""
        captured["agent_model"] = model
        captured["agent_tools"] = tools
        captured["state_modifier"] = kwargs.get("state_modifier")
        return agent

    monkeypatch.setattr(client_server, "create_react_agent", fake_create_react_agent)

    result = await client_server.process_prompt("hello")
    assert isinstance(captured["model"], FakeChatModel)
    assert captured["client"] is fake_client
    assert captured["agent_tools"] == []
    assert captured["state_modifier"] == client_server.AGENT_SYSTEM_PROMPT
    assert result["messages"][-1]["ai"].startswith("Here is a summary")


@pytest.mark.boundary
@pytest.mark.core_path("client_research")
async def test_process_prompt_accepts_max_length_prompt(agent_responses):
    """边界：长度恰好为上限的 prompt 可正常处理。"""
    prompt = "a" * client_server.MAX_PROMPT_LENGTH
    fake_client = FakeMCPClient()
    agent = FakeAgent({"messages": []})

    result = await client_server.process_prompt(
        prompt,
        model=object(),
        mcp_client_factory=lambda: fake_client,
        agent_factory=lambda model, tools, **kwargs: agent,
    )
    assert result == {"messages": []}
    assert agent.calls[0][0]["messages"][0]["content"] == prompt


@pytest.mark.boundary
async def test_process_prompt_handles_missing_messages_key():
    """边界：Agent 响应缺少 messages 字段时返回空列表。"""
    fake_client = FakeMCPClient()
    agent = FakeAgent({})
    result = await client_server.process_prompt(
        "hello",
        model=object(),
        mcp_client_factory=lambda: fake_client,
        agent_factory=lambda model, tools, **kwargs: agent,
    )
    assert result == {"messages": []}


@pytest.mark.error
@pytest.mark.core_path("client_research")
@pytest.mark.parametrize(
    "bad_prompt",
    ["", "   ", None, 123, "x" * (client_server.MAX_PROMPT_LENGTH + 1)],
)
async def test_process_prompt_rejects_invalid_prompt_before_factories(bad_prompt):
    """异常：非法 prompt 在创建 MCP 客户端/模型前即被拒绝。"""
    called = {"factory": False}

    def fake_client_factory():
        """若被调用则标记，用于验证 prompt 校验发生在创建客户端前。"""
        called["factory"] = True
        return FakeMCPClient()

    with pytest.raises(ValueError):
        await client_server.process_prompt(
            bad_prompt,
            model=object(),
            mcp_client_factory=fake_client_factory,
            agent_factory=lambda model, tools, **kwargs: FakeAgent({}),
        )
    assert called["factory"] is False


@pytest.mark.error
async def test_process_prompt_propagates_agent_failures():
    """异常：Agent 调用失败时异常向上传播。"""
    agent = FakeAgent(RuntimeError("llm timeout"))
    with pytest.raises(RuntimeError, match="llm timeout"):
        await client_server.process_prompt(
            "hello",
            model=object(),
            mcp_client_factory=lambda: FakeMCPClient(),
            agent_factory=lambda model, tools, **kwargs: agent,
        )


@pytest.mark.error
@pytest.mark.core_path("client_research")
async def test_process_prompt_times_out_when_agent_hangs(monkeypatch):
    """异常：Agent 执行超过 RESEARCH_TIMEOUT 时快速失败，避免请求无限挂起。

    使用远小于 1 秒的超时值并让伪 Agent 休眠 1 秒，验证 ``wait_for``
    会及时取消挂起的 Agent 并转换为统一的 RuntimeError（供 /research
    映射为脱敏 502），而不是让前端一直等待到自己的读超时。
    """
    # 运行时读取模块级 RESEARCH_TIMEOUT，monkeypatch 可快速验证超时分支。
    monkeypatch.setattr(client_server, "RESEARCH_TIMEOUT", 0.05)

    class SlowAgent:
        """模拟长时间无响应的 Agent 替身，用于触发超时保护。"""

        async def ainvoke(self, payload, debug=False):
            """休眠超过超时阈值，模拟上游缓慢响应。"""
            # 模拟 LLM 或 MCP 工具调用长时间无响应。
            await asyncio.sleep(1)
            return {"messages": []}

    with pytest.raises(RuntimeError, match="timed out after 0.05 seconds"):
        await client_server.process_prompt(
            "hello",
            model=object(),
            mcp_client_factory=lambda: FakeMCPClient(),
            agent_factory=lambda model, tools, **kwargs: SlowAgent(),
        )


# ---------------------------------------------------------------------------
# FastAPI 接口
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_health_endpoint_returns_ok(api_client):
    """正向：/health 返回 200 与 status=ok。"""
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.positive
@pytest.mark.core_path("client_research")
def test_research_endpoint_returns_agent_messages(api_client, monkeypatch):
    """正向：/research 返回 process_prompt 的消息序列化结果。"""
    received: list[str] = []

    async def fake_process_prompt(prompt):
        """记录收到的 prompt 并返回固定 AI 消息。"""
        received.append(prompt)
        return {"messages": [{"ai": "answer"}]}

    monkeypatch.setattr(client_server, "process_prompt", fake_process_prompt)
    response = api_client.post("/research", json={"prompt": "  hello  "})
    assert response.status_code == 200
    assert response.json() == {"messages": [{"ai": "answer"}]}
    assert received == ["hello"]


@pytest.mark.boundary
@pytest.mark.core_path("client_research")
def test_research_endpoint_accepts_max_length_prompt(api_client, monkeypatch):
    """边界：最大长度 prompt 可通过接口校验。"""

    async def fake_process_prompt(prompt):
        """返回包含 prompt 长度的消息，用于验证边界输入。"""
        return {"messages": [{"ai": str(len(prompt))}]}

    monkeypatch.setattr(client_server, "process_prompt", fake_process_prompt)
    response = api_client.post(
        "/research", json={"prompt": "x" * client_server.MAX_PROMPT_LENGTH}
    )
    assert response.status_code == 200
    assert response.json() == {
        "messages": [{"ai": str(client_server.MAX_PROMPT_LENGTH)}]
    }


@pytest.mark.error
@pytest.mark.core_path("client_research")
@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "x" * (client_server.MAX_PROMPT_LENGTH + 1)},
        {"prompt": 123},
        {},
    ],
)
def test_research_endpoint_rejects_invalid_payload(api_client, payload):
    """异常：非法请求体统一返回 422，不进入业务处理。"""
    response = api_client.post("/research", json=payload)
    assert response.status_code == 422


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_endpoint_maps_value_error_to_422(api_client, monkeypatch):
    """异常：业务层 ValueError 映射为 422 并返回错误原因。"""

    async def failing(prompt):
        """模拟业务层 ValueError，用于验证 422 映射。"""
        raise ValueError("`prompt` must not be blank.")

    monkeypatch.setattr(client_server, "process_prompt", failing)
    response = api_client.post("/research", json={"prompt": "hello"})
    assert response.status_code == 422
    assert response.json() == {"detail": "`prompt` must not be blank."}


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_endpoint_maps_configuration_error_to_503(
    api_client, monkeypatch
):
    """异常：配置缺失映射为 503，且响应不泄漏密钥值。"""

    async def failing(prompt):
        """模拟配置缺失错误，用于验证 503 映射。"""
        raise ConfigurationError("Missing required environment variables: API_KEY")

    monkeypatch.setattr(client_server, "process_prompt", failing)
    response = api_client.post("/research", json={"prompt": "hello"})
    assert response.status_code == 503
    assert response.json() == {
        "detail": "Missing required environment variables: API_KEY"
    }


@pytest.mark.error
def test_research_endpoint_preserves_http_exceptions(api_client, monkeypatch):
    """异常：业务层主动抛出的 HTTPException 原样透传。"""

    async def failing(prompt):
        """模拟主动抛出的 HTTPException，验证异常原样透传。"""
        raise HTTPException(status_code=418, detail="teapot")

    monkeypatch.setattr(client_server, "process_prompt", failing)
    response = api_client.post("/research", json={"prompt": "hello"})
    assert response.status_code == 418
    assert response.json() == {"detail": "teapot"}


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_endpoint_hides_internal_error_details(api_client, monkeypatch):
    """异常（安全）：未预期异常映射为 502 且不泄漏堆栈/上游细节。"""

    async def failing(prompt):
        """模拟包含敏感信息的内部异常，验证 502 脱敏。"""
        raise RuntimeError(
            "sk-super-secret internal failure at /opt/app/client_server.py"
        )

    monkeypatch.setattr(client_server, "process_prompt", failing)
    response = api_client.post("/research", json={"prompt": "hello"})
    assert response.status_code == 502
    assert response.json() == {"detail": "Failed to process the research request."}
    assert "sk-super-secret" not in response.text
    assert "client_server.py" not in response.text


# ---------------------------------------------------------------------------
# 服务启动入口
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_main_uses_default_host_and_port(monkeypatch):
    """正向：main 使用默认 host 0.0.0.0 与端口 8080 启动 uvicorn。"""
    monkeypatch.delenv("CLIENT_HOST", raising=False)
    monkeypatch.delenv("CLIENT_PORT", raising=False)
    captured: dict = {}
    monkeypatch.setattr(
        client_server.uvicorn,
        "run",
        lambda app, **kwargs: captured.update(app=app, **kwargs),
    )
    client_server.main()
    assert captured == {"app": client_server.app, "host": "0.0.0.0", "port": 8080}


@pytest.mark.boundary
def test_main_reads_env_configuration(monkeypatch):
    """边界：CLIENT_HOST/CLIENT_PORT 环境变量可覆盖启动参数。"""
    monkeypatch.setenv("CLIENT_HOST", "127.0.0.1")
    monkeypatch.setenv("CLIENT_PORT", "9090")
    captured: dict = {}
    monkeypatch.setattr(
        client_server.uvicorn,
        "run",
        lambda app, **kwargs: captured.update(app=app, **kwargs),
    )
    client_server.main()
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9090


@pytest.mark.error
def test_main_rejects_invalid_port_env(monkeypatch):
    """异常：非法 CLIENT_PORT 在启动前抛出 ConfigurationError。"""
    monkeypatch.setenv("CLIENT_PORT", "70000")
    called = {"run": False}
    monkeypatch.setattr(
        client_server.uvicorn,
        "run",
        lambda app, **kwargs: called.__setitem__("run", True),
    )
    with pytest.raises(ConfigurationError):
        client_server.main()
    assert called["run"] is False


@pytest.mark.positive
def test_research_endpoint_returns_valid_json_shape(api_client, monkeypatch):
    """正向：响应体可被标准 JSON 序列化且仅包含 messages 字段。"""

    async def fake_process_prompt(prompt):
        """返回可 JSON 序列化的消息结构。"""
        return {"messages": [{"human": prompt}, {"ai": "ok"}]}

    monkeypatch.setattr(client_server, "process_prompt", fake_process_prompt)
    response = api_client.post("/research", json={"prompt": "hello"})
    assert response.status_code == 200
    body = json.loads(response.text)
    assert set(body) == {"messages"}
    assert body["messages"][0]["human"] == "hello"
