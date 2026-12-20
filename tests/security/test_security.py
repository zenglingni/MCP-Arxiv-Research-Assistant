"""安全测试：覆盖输入边界、SSRF 防护、敏感信息泄漏与配置基线。

所有用例均不依赖真实网络/外部服务，可在 CI 中稳定执行。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import arxiv_server
import client_server
import docling_server
from app_config import ConfigurationError

pytestmark = pytest.mark.security


# ---------------------------------------------------------------------------
# SSRF 防护
# ---------------------------------------------------------------------------
@pytest.mark.error
@pytest.mark.core_path("docling_extract")
@pytest.mark.parametrize(
    "target",
    [
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://127.0.0.1:8001/sse",
        "http://10.1.2.3/internal.pdf",
        "http://192.168.0.10/router.pdf",
        "http://[::ffff:10.0.0.1]/internal.pdf",
        "http://2130706433/loopback.pdf",
        "http://0x7f000001/loopback.pdf",
        "http://localhost./local.pdf",
        "http://127.1/short-ip.pdf",
    ],
)
def test_ssrf_internal_targets_are_blocked(monkeypatch, target):
    """异常（安全）：云元数据、内网、回环及混淆 IP 目标一律拒绝。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    with pytest.raises(ValueError):
        docling_server.validate_article_url(target)


@pytest.mark.positive
def test_allowlist_is_explicit_and_scoped(monkeypatch):
    """正向：仅显式放行的主机被允许，且不影响其他危险地址拦截。"""
    monkeypatch.setenv("DOCLING_ALLOWED_HOSTS", "localhost")
    assert docling_server.validate_article_url("http://localhost:8080/a.pdf")
    with pytest.raises(ValueError):
        docling_server.validate_article_url("http://10.0.0.8/a.pdf")

    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    with pytest.raises(ValueError):
        docling_server.validate_article_url("http://localhost:8080/a.pdf")


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
def test_dangerous_schemes_and_credentials_rejected_before_conversion(monkeypatch):
    """异常（安全）：file/ftp 协议与内嵌凭证在触发转换前即被拒绝。"""
    conversion_attempted = {"flag": False}

    def fake_converter():
        """记录转换器是否被调用，用于证明非法 URL 在转换前已被拦截。"""
        conversion_attempted["flag"] = True
        return object()

    monkeypatch.setattr(docling_server, "get_document_converter", fake_converter)
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/a.pdf",
        "https://user:pass@arxiv.org/a.pdf",
    ):
        with pytest.raises(ValueError):
            docling_server.get_article_content_str(bad_url)
    assert conversion_attempted["flag"] is False


# ---------------------------------------------------------------------------
# 输入边界滥用
# ---------------------------------------------------------------------------
@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
def test_arxiv_rejects_oversized_query_without_network(monkeypatch):
    """异常（安全）：超大查询与越界结果数在创建网络客户端前被拒绝。"""
    network_called = {"flag": False}

    def fake_client():
        """记录网络客户端是否被创建，用于证明参数拦截发生在联网前。"""
        network_called["flag"] = True
        return object()

    monkeypatch.setattr(arxiv_server.arxiv, "Client", fake_client)
    with pytest.raises(ValueError):
        arxiv_server.get_articles_content("a" * 10_000, 5)
    with pytest.raises(ValueError):
        arxiv_server.get_articles_content("rag", 10_000)
    assert network_called["flag"] is False


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_endpoint_rejects_oversized_and_malformed_body():
    """异常（安全）：超大 prompt 与非法 JSON 请求体均返回 422。"""
    client = TestClient(client_server.app)
    oversized = client.post("/research", json={"prompt": "x" * 100_000})
    assert oversized.status_code == 422

    malformed = client.post(
        "/research",
        content=b"{not valid json",
        headers={"content-type": "application/json"},
    )
    assert malformed.status_code == 422


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_endpoint_does_not_leak_internal_exceptions(monkeypatch):
    """异常（安全）：未预期异常响应中不包含密钥/路径/堆栈信息。"""

    async def failing(prompt):
        """模拟包含密钥/路径/堆栈信息的内部异常，验证 API 响应脱敏。"""
        raise RuntimeError(
            "sk-live-secret-token leaked at /srv/app/client_server.py line 42"
        )

    monkeypatch.setattr(client_server, "process_prompt", failing)
    client = TestClient(client_server.app)
    response = client.post("/research", json={"prompt": "hello"})
    assert response.status_code == 502
    assert response.json() == {"detail": "Failed to process the research request."}
    for forbidden in ("sk-live-secret-token", "client_server.py", "Traceback"):
        assert forbidden not in response.text


@pytest.mark.error
def test_configuration_error_lists_variable_names_only(monkeypatch):
    """异常（安全）：配置缺失错误仅包含变量名，不包含密钥或其他配置值。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://secret.example.com/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    with pytest.raises(ConfigurationError) as exc_info:
        client_server.get_model()
    message = str(exc_info.value)
    assert "DEEPSEEK_API_KEY" in message
    assert "secret.example.com" not in message


# ---------------------------------------------------------------------------
# 部署配置安全基线（静态检查）
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_dockerfiles_do_not_bake_env_file(project_root: Path):
    """正向（安全基线）：所有 Dockerfile 均不 COPY .env，避免密钥进入镜像层。"""
    dockerfiles = sorted((project_root / "docker").glob("Dockerfile.*"))
    assert dockerfiles, "应存在 Docker 构建文件"
    for dockerfile in dockerfiles:
        content = dockerfile.read_text(encoding="utf-8")
        assert not re.search(r"^\s*COPY\s+[^\n]*\.env", content, re.MULTILINE), (
            f"{dockerfile.name} 不应复制 .env"
        )
        assert "ENV API_KEY" not in content
        assert "ENV DEEPSEEK_API_KEY" not in content


@pytest.mark.positive
def test_streamlit_image_includes_frontend_modules_and_theme(project_root: Path):
    """正向（部署基线）：Streamlit 镜像从 src/ 复制前端模块并包含全站主题配置。"""
    dockerfile = (project_root / "docker" / "Dockerfile.streamlit").read_text(
        encoding="utf-8"
    )
    # 源码迁移到 src/ 后镜像构建必须同步更新路径，避免漏拷贝模块导致容器启动失败
    assert "src/app_config.py" in dockerfile
    assert "src/message_actions.py" in dockerfile
    assert "src/streamlit_app.py" in dockerfile
    assert "COPY .streamlit ./.streamlit" in dockerfile
    theme_config = (project_root / ".streamlit" / "config.toml").read_text(
        encoding="utf-8"
    )
    assert "[theme]" in theme_config
    assert 'primaryColor = "#0d9488"' in theme_config


@pytest.mark.positive
def test_compose_injects_secrets_at_runtime(project_root: Path):
    """正向（安全基线）：docker-compose 通过 env_file 在运行时注入 .env。"""
    compose = (project_root / "docker-compose.yml").read_text(encoding="utf-8")
    assert "env_file:" in compose
    assert "- .env" in compose
    assert "urllib.request.urlopen" in compose  # healthcheck 探针
    assert "API_KEY:" not in compose  # 不在 compose 中硬编码密钥
    assert "DEEPSEEK_API_KEY:" not in compose


@pytest.mark.positive
def test_gitignore_excludes_local_secret_files(project_root: Path):
    """正向（安全基线）：.gitignore 忽略 .env 且 .env.template 不包含真实密钥。"""
    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()
    template = (project_root / ".env.template").read_text(encoding="utf-8")
    # 模板中 API Key 必须留空，且不能出现真实密钥前缀
    assert "DEEPSEEK_API_KEY=" in template
    for line in template.splitlines():
        if line.startswith("DEEPSEEK_API_KEY="):
            assert line.strip() == "DEEPSEEK_API_KEY="
    assert "sk-" not in template
    # 模板必须声明 DeepSeek 接口地址与模型变量，便于新环境快速配置
    assert "DEEPSEEK_BASE_URL=" in template
    assert "DEEPSEEK_MODEL=" in template
