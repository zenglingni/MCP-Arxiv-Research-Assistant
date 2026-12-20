"""docling_server 单元测试。

覆盖 URL 安全校验（SSRF 防护矩阵）、docling 懒加载与转换逻辑、
chunk_size 校验、``first_lines`` 预览截断、两个异步 MCP 工具，
以及服务端口配置。docling 为可选的重型依赖，测试中统一通过 mock 隔离。
"""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import pytest

import docling_server
from app_config import ConfigurationError
from tests.fixtures.factories import CharEncoder

pytestmark = pytest.mark.unit


@pytest.fixture
def clear_docling_caches():
    """在每个用例前后清空 docling/tiktoken 的 lru_cache，保证用例相互隔离。"""
    docling_server.get_document_converter.cache_clear()
    docling_server._get_encoder.cache_clear()
    yield
    docling_server.get_document_converter.cache_clear()
    docling_server._get_encoder.cache_clear()


# ---------------------------------------------------------------------------
# validate_article_url：正向 / 边界
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
def test_validate_article_url_accepts_public_https(monkeypatch):
    """正向：合法的公网 https 论文链接被接受并去除首尾空白。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    url = " https://arxiv.org/pdf/1706.03762.pdf "
    assert docling_server.validate_article_url(url) == url.strip()


@pytest.mark.positive
def test_validate_article_url_accepts_http_and_public_ip(monkeypatch):
    """正向：http 协议与公网 IPv4/IPv6 地址均被接受。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    assert (
        docling_server.validate_article_url("http://example.com/paper.pdf")
        == "http://example.com/paper.pdf"
    )
    assert (
        docling_server.validate_article_url("https://8.8.8.8/paper.pdf")
        == "https://8.8.8.8/paper.pdf"
    )
    assert (
        docling_server.validate_article_url("https://[2001:4860:4860::8888]/p.pdf")
        == "https://[2001:4860:4860::8888]/p.pdf"
    )


@pytest.mark.boundary
def test_validate_article_url_accepts_max_length(monkeypatch):
    """边界：长度恰好等于 MAX_URL_LENGTH 的 URL 应被接受。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    prefix = "https://arxiv.org/"
    url = prefix + "a" * (docling_server.MAX_URL_LENGTH - len(prefix))
    assert len(url) == docling_server.MAX_URL_LENGTH
    assert docling_server.validate_article_url(url) == url


@pytest.mark.boundary
def test_validate_article_url_normalizes_trailing_dot_host(monkeypatch):
    """边界：带 DNS 尾部根点的公网主机名可正常放行。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    assert (
        docling_server.validate_article_url("https://example.com./paper.pdf")
        == "https://example.com./paper.pdf"
    )


@pytest.mark.boundary
def test_validate_article_url_allows_domain_with_numeric_suffix(monkeypatch):
    """边界：普通域名中出现数字标签（如 example.123）不应被误判为 IP 字面量。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    assert (
        docling_server.validate_article_url("http://example.123/paper.pdf")
        == "http://example.123/paper.pdf"
    )
    # 非十六进制的 0x 前缀标签与过短的 0x 标签按普通域名处理
    assert (
        docling_server.validate_article_url("http://0xzz.example.com/paper.pdf")
        == "http://0xzz.example.com/paper.pdf"
    )
    assert (
        docling_server.validate_article_url("http://0x/paper.pdf")
        == "http://0x/paper.pdf"
    )


@pytest.mark.boundary
def test_validate_article_url_respects_allowlist(monkeypatch):
    """边界：DOCLING_ALLOWED_HOSTS 可放行指定主机（忽略空白与大小写/尾点）。"""
    monkeypatch.setenv(
        "DOCLING_ALLOWED_HOSTS", " arxiv.org. , export.arxiv.org ,, localhost "
    )
    assert (
        docling_server.validate_article_url("https://arxiv.org/pdf/1.pdf")
        == "https://arxiv.org/pdf/1.pdf"
    )
    # 显式放行的 localhost 允许访问（本地开发场景）
    assert (
        docling_server.validate_article_url("http://localhost:8080/paper.pdf")
        == "http://localhost:8080/paper.pdf"
    )


# ---------------------------------------------------------------------------
# validate_article_url：异常 / 安全拦截
# ---------------------------------------------------------------------------
@pytest.mark.error
@pytest.mark.core_path("docling_extract")
@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "   ",
        123,
        "https://example.com/" + "a" * docling_server.MAX_URL_LENGTH,
        "https://example.com/pa per.pdf",
        "ftp://example.com/paper.pdf",
        "file:///etc/passwd",
        "example.com/paper.pdf",
        "https:///paper.pdf",
        "https://user:pass@example.com/paper.pdf",
        "https://user@example.com/paper.pdf",
    ],
)
def test_validate_article_url_rejects_malformed(monkeypatch, bad_url):
    """异常：非字符串/空值/超长/空白/非 http 协议/凭证/缺主机均应被拒绝。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    with pytest.raises(ValueError):
        docling_server.validate_article_url(bad_url)


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
@pytest.mark.parametrize(
    "bad_url",
    [
        "http://localhost/paper.pdf",
        "http://LOCALHOST/paper.pdf",
        "http://localhost./paper.pdf",
        "http://api.localhost/paper.pdf",
        "http://127.0.0.1/paper.pdf",
        "http://10.0.0.1/paper.pdf",
        "http://172.16.0.1/paper.pdf",
        "http://192.168.1.1/paper.pdf",
        "http://169.254.169.254/latest/meta-data",
        "http://0.0.0.0/paper.pdf",
        "http://224.0.0.1/paper.pdf",
        "http://240.0.0.1/paper.pdf",
        "http://[::1]/paper.pdf",
        "http://[fe80::1]/paper.pdf",
        "http://[fe80::1%25eth0]/paper.pdf",
        "http://[::ffff:127.0.0.1]/paper.pdf",
        "http://2130706433/paper.pdf",
        "http://0x7f000001/paper.pdf",
        "http://127.1/paper.pdf",
        "http://0177.0.0.1/paper.pdf",
    ],
)
def test_validate_article_url_blocks_ssrf_targets(monkeypatch, bad_url):
    """异常（安全）：回环/私网/链路本地/保留地址及混淆 IP 字面量均被拦截。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    with pytest.raises(ValueError):
        docling_server.validate_article_url(bad_url)


# ---------------------------------------------------------------------------
# docling 懒加载
# ---------------------------------------------------------------------------
@pytest.mark.error
def test_get_document_converter_missing_docling_raises(monkeypatch, clear_docling_caches):
    """异常：未安装 docling 时抛出带安装指引的 RuntimeError。"""
    monkeypatch.setitem(sys.modules, "docling", None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    with pytest.raises(RuntimeError, match="requirements-docling.txt"):
        docling_server.get_document_converter()


@pytest.mark.positive
def test_get_document_converter_is_lazy_and_cached(monkeypatch, clear_docling_caches):
    """正向：docling 存在时被懒加载且只实例化一次，默认关闭 OCR。"""
    created: list[object] = []
    pipeline_options_seen: list[object] = []

    class FakePipelineOptions:
        """伪 DocLing pipeline 选项，默认开启 OCR 以验证会被关闭。"""

        def __init__(self) -> None:
            """初始化默认开启 OCR 的选项对象。"""
            self.do_ocr = True

    class FakePdfFormatOption:
        """伪 PDF 格式选项：记录传入的 pipeline 选项。"""

        def __init__(self, pipeline_options) -> None:
            """保存 pipeline_options 并记录供断言。"""
            self.pipeline_options = pipeline_options
            pipeline_options_seen.append(pipeline_options)

    class FakeInputFormat:
        """伪输入格式枚举，提供 PDF 常量。"""

        PDF = "pdf"

    class FakeDocumentConverter:
        """伪文档转换器：记录实例化顺序与格式选项。"""

        def __init__(self, format_options=None) -> None:
            """保存格式选项并记录实例化次数。"""
            self.format_options = format_options
            created.append(self)

    fake_converter = types.ModuleType("docling.document_converter")
    fake_converter.DocumentConverter = FakeDocumentConverter
    fake_converter.PdfFormatOption = FakePdfFormatOption
    fake_base = types.ModuleType("docling.datamodel.base_models")
    fake_base.InputFormat = FakeInputFormat
    fake_pipeline = types.ModuleType("docling.datamodel.pipeline_options")
    fake_pipeline.PdfPipelineOptions = FakePipelineOptions
    monkeypatch.delenv("DOCLING_ENABLE_OCR", raising=False)
    for name, module in {
        "docling": types.ModuleType("docling"),
        "docling.document_converter": fake_converter,
        "docling.datamodel": types.ModuleType("docling.datamodel"),
        "docling.datamodel.base_models": fake_base,
        "docling.datamodel.pipeline_options": fake_pipeline,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    first = docling_server.get_document_converter()
    second = docling_server.get_document_converter()

    assert isinstance(first, FakeDocumentConverter)
    assert first is second
    assert len(created) == 1
    assert pipeline_options_seen[0].do_ocr is False
    assert FakeInputFormat.PDF in first.format_options


@pytest.mark.positive
def test_get_document_converter_enables_ocr_from_env(monkeypatch, clear_docling_caches):
    """正向：DOCLING_ENABLE_OCR=true 时开启 OCR（兼容扫描版 PDF）。"""
    seen: list[object] = []

    class FakePipelineOptions:
        """伪 pipeline 选项，默认关闭 OCR 以验证可被环境变量开启。"""

        def __init__(self) -> None:
            """初始化默认关闭 OCR 的选项对象。"""
            self.do_ocr = False

    class FakePdfFormatOption:
        """伪 PDF 格式选项：记录传入的 pipeline 选项。"""

        def __init__(self, pipeline_options) -> None:
            """保存 pipeline_options 并记录供断言。"""
            self.pipeline_options = pipeline_options
            seen.append(pipeline_options)

    class FakeInputFormat:
        """伪输入格式枚举，提供 PDF 常量。"""

        PDF = "pdf"

    class FakeDocumentConverter:
        """伪文档转换器：接收格式选项供断言使用。"""

        def __init__(self, format_options=None) -> None:
            """保存传入的格式选项。"""
            self.format_options = format_options

    fake_converter = types.ModuleType("docling.document_converter")
    fake_converter.DocumentConverter = FakeDocumentConverter
    fake_converter.PdfFormatOption = FakePdfFormatOption
    fake_base = types.ModuleType("docling.datamodel.base_models")
    fake_base.InputFormat = FakeInputFormat
    fake_pipeline = types.ModuleType("docling.datamodel.pipeline_options")
    fake_pipeline.PdfPipelineOptions = FakePipelineOptions
    monkeypatch.setenv("DOCLING_ENABLE_OCR", " true ")
    for name, module in {
        "docling": types.ModuleType("docling"),
        "docling.document_converter": fake_converter,
        "docling.datamodel": types.ModuleType("docling.datamodel"),
        "docling.datamodel.base_models": fake_base,
        "docling.datamodel.pipeline_options": fake_pipeline,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    docling_server.get_document_converter()

    assert seen[0].do_ocr is True


# ---------------------------------------------------------------------------
# get_article_content_str
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
def test_get_article_content_str_converts_to_markdown(
    monkeypatch, sample_document_text
):
    """正向：调用 converter 并将文档导出为 Markdown 文本。"""
    captured: dict = {}

    class FakeConverter:
        """伪转换器：返回导出固定 Markdown 的草稿对象。"""

        def convert(self, url):
            """记录请求 URL 并返回带 export_to_markdown 的结果对象。"""
            captured["url"] = url
            return SimpleNamespace(
                document=SimpleNamespace(
                    export_to_markdown=lambda: sample_document_text
                )
            )

    monkeypatch.setattr(docling_server, "get_document_converter", lambda: FakeConverter())
    result = docling_server.get_article_content_str(
        " https://arxiv.org/pdf/1706.03762.pdf "
    )
    assert result == sample_document_text
    assert captured["url"] == "https://arxiv.org/pdf/1706.03762.pdf"


@pytest.mark.boundary
def test_get_article_content_str_handles_missing_document(monkeypatch):
    """边界：converter 结果缺少 document 时返回空字符串。"""

    class FakeConverter:
        """伪转换器：返回 document 为 None 的结果以验证空值兜底。"""

        def convert(self, url):
            """直接返回缺少 document 的结果对象。"""
            return SimpleNamespace(document=None)

    monkeypatch.setattr(docling_server, "get_document_converter", lambda: FakeConverter())
    assert docling_server.get_article_content_str("https://arxiv.org/pdf/1.pdf") == ""


@pytest.mark.boundary
def test_get_article_content_str_handles_none_and_non_str_markdown(monkeypatch):
    """边界：导出结果非字符串时进行归一化（None→空串，其他转 str）。"""

    class FakeConverter:
        """伪转换器：按构造参数返回任意 markdown 值以验证类型归一化。"""

        def __init__(self, markdown):
            """保存待返回的 markdown 值。"""
            self.markdown = markdown

        def convert(self, url):
            """返回使用预设值的文档结果对象。"""
            return SimpleNamespace(
                document=SimpleNamespace(export_to_markdown=lambda: self.markdown)
            )

    monkeypatch.setattr(
        docling_server,
        "get_document_converter",
        lambda: FakeConverter(None),
    )
    assert docling_server.get_article_content_str("https://arxiv.org/pdf/1.pdf") == ""

    monkeypatch.setattr(
        docling_server,
        "get_document_converter",
        lambda: FakeConverter(12345),
    )
    assert docling_server.get_article_content_str("https://arxiv.org/pdf/1.pdf") == "12345"


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
def test_get_article_content_str_wraps_conversion_errors(monkeypatch):
    """异常：converter 抛错时包装为带上下文的 RuntimeError。"""

    class BrokenConverter:
        """伪转换器：调用时抛出 OSError 模拟下载失败。"""

        def convert(self, url):
            """固定抛出下载异常以验证错误包装。"""
            raise OSError("pdf download failed")

    monkeypatch.setattr(
        docling_server, "get_document_converter", lambda: BrokenConverter()
    )
    with pytest.raises(
        RuntimeError, match="Failed to extract article content from .*pdf download failed"
    ):
        docling_server.get_article_content_str("https://arxiv.org/pdf/1.pdf")


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
def test_get_article_content_str_validates_url_before_conversion(monkeypatch):
    """异常（安全）：非法 URL 直接拒绝，不触发 converter 加载。"""
    called = {"converter": False}

    def fake_get_converter():
        """标记 converter 是否被加载，用于验证 URL 校验先于转换器初始化。"""
        called["converter"] = True
        return SimpleNamespace()

    monkeypatch.setattr(docling_server, "get_document_converter", fake_get_converter)
    with pytest.raises(ValueError):
        docling_server.get_article_content_str("http://127.0.0.1/secret.pdf")
    assert called["converter"] is False


# ---------------------------------------------------------------------------
# tiktoken 编码器与 chunk_size 校验
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_get_encoder_uses_cached_tiktoken_model(monkeypatch, clear_docling_caches):
    """正向：_get_encoder 懒加载 tiktoken 的 gpt-4 编码器并缓存。"""
    calls: list[str] = []
    sentinel = SimpleNamespace(name="encoder")

    def fake_encoding_for_model(model_name: str):
        """记录请求的模型名并返回哨兵编码器以验证缓存复用。"""
        calls.append(model_name)
        return sentinel

    fake_tiktoken = types.ModuleType("tiktoken")
    fake_tiktoken.encoding_for_model = fake_encoding_for_model
    monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken)

    first = docling_server._get_encoder()
    second = docling_server._get_encoder()
    assert first is sentinel
    assert second is sentinel
    assert calls == ["gpt-4"]


@pytest.mark.positive
@pytest.mark.parametrize("chunk_size", [1, 1536, docling_server.MAX_CHUNK_SIZE])
def test_validate_chunk_size_accepts_valid_values(chunk_size):
    """正向/边界：合法范围内的整数 chunk_size 原样返回。"""
    assert docling_server.validate_chunk_size(chunk_size) == chunk_size


@pytest.mark.error
@pytest.mark.parametrize(
    "chunk_size",
    [0, -1, docling_server.MAX_CHUNK_SIZE + 1, True, False, "1536", 1.5, None],
)
def test_validate_chunk_size_rejects_invalid_values(chunk_size):
    """异常：越界/布尔/非整数类型的 chunk_size 抛出 ValueError。"""
    with pytest.raises(ValueError):
        docling_server.validate_chunk_size(chunk_size)


# ---------------------------------------------------------------------------
# first_lines
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
def test_first_lines_returns_first_chunk(monkeypatch):
    """正向：长文本按 token 限制截取首个分片。"""
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())
    text = "# Heading\n\n" + "word " * 50
    result = docling_server.first_lines(text, chunk_size=10)
    assert result
    assert len(result) <= 10
    assert text.startswith(result)


@pytest.mark.positive
def test_first_lines_returns_whole_short_text(monkeypatch):
    """正向：短文本在限制内完整返回。"""
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())
    assert docling_server.first_lines("short text", chunk_size=100) == "short text"


@pytest.mark.boundary
@pytest.mark.core_path("docling_extract")
@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_first_lines_empty_text_returns_empty(monkeypatch, text):
    """边界：空文本/纯空白不再抛 IndexError，而是返回空字符串。"""
    called = {"encoder": False}

    def fake_encoder():
        """若被调用则标记，用于验证空文本在加载编码器前直接返回。"""
        called["encoder"] = True
        return CharEncoder()

    monkeypatch.setattr(docling_server, "_get_encoder", fake_encoder)
    assert docling_server.first_lines(text) == ""
    assert called["encoder"] is False


@pytest.mark.boundary
def test_first_lines_exact_chunk_size_boundary(monkeypatch):
    """边界：文本长度恰好等于 chunk_size 时完整返回。"""
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())
    assert docling_server.first_lines("abcde", chunk_size=5) == "abcde"


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
@pytest.mark.parametrize("bad_text", [None, 123, ["text"]])
def test_first_lines_rejects_non_string_text(bad_text):
    """异常：text 非字符串时抛出 ValueError。"""
    with pytest.raises(ValueError, match="must be a string"):
        docling_server.first_lines(bad_text)


@pytest.mark.error
def test_first_lines_rejects_invalid_chunk_size(monkeypatch):
    """异常：chunk_size 非法时在调用编码器前即失败。"""
    called = {"encoder": False}

    def fake_encoder():
        """若被调用则标记，用于验证非法 chunk_size 在加载编码器前失败。"""
        called["encoder"] = True
        return CharEncoder()

    monkeypatch.setattr(docling_server, "_get_encoder", fake_encoder)
    with pytest.raises(ValueError):
        docling_server.first_lines("some text", chunk_size=0)
    assert called["encoder"] is False


# ---------------------------------------------------------------------------
# 异步 MCP 工具
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
async def test_get_article_content_tool_returns_trimmed_markdown(monkeypatch):
    """正向：extract_article_content 工具返回去除首尾空白的 Markdown。"""
    seen: list[str] = []

    def fake_content(url):
        """记录请求 URL 并返回带首尾空白的 Markdown。"""
        seen.append(url)
        return "  # Title\n\nBody  "

    monkeypatch.setattr(docling_server, "get_article_content_str", fake_content)
    output = await docling_server.get_article_content("https://arxiv.org/pdf/1.pdf")
    assert output == "# Title\n\nBody"
    assert seen == ["https://arxiv.org/pdf/1.pdf"]


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
async def test_get_article_content_tool_propagates_errors(monkeypatch):
    """异常：底层校验/转换错误应透传给调用方。"""

    def broken(url):
        """模拟 URL 校验失败，验证错误原样透传。"""
        raise ValueError("`article_url` must not target localhost.")

    monkeypatch.setattr(docling_server, "get_article_content_str", broken)
    with pytest.raises(ValueError):
        await docling_server.get_article_content("http://localhost/a.pdf")


@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
async def test_get_article_preview_tool_returns_truncated_preview(monkeypatch):
    """正向：get_article_preview 工具先转换再截取并去除空白。"""

    def fake_content(url):
        """返回带首尾空白的样例文本供预览截断测试。"""
        return "   " + "x" * 50 + "   "

    monkeypatch.setattr(docling_server, "get_article_content_str", fake_content)
    monkeypatch.setattr(
        docling_server, "first_lines", lambda text, chunk_size: text[:chunk_size]
    )
    preview = await docling_server.get_article_first_lines(
        "https://arxiv.org/pdf/1.pdf", chunk_size=8
    )
    assert preview == "x" * 8


@pytest.mark.boundary
async def test_get_article_preview_tool_uses_default_chunk_size(monkeypatch):
    """边界：未传 chunk_size 时使用默认 1536 token 限制。"""
    captured: dict = {}

    def fake_content(url):
        """返回带空白的短文本供默认分片大小测试。"""
        return "  content  "

    def fake_first_lines(text, chunk_size):
        """记录分片参数并原样返回文本。"""
        captured["text"] = text
        captured["chunk_size"] = chunk_size
        return text

    monkeypatch.setattr(docling_server, "get_article_content_str", fake_content)
    monkeypatch.setattr(docling_server, "first_lines", fake_first_lines)
    output = await docling_server.get_article_first_lines("https://arxiv.org/pdf/1.pdf")
    assert output == "content"
    assert captured == {"text": "content", "chunk_size": 1536}


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
async def test_get_article_preview_tool_validates_chunk_size_before_conversion(
    monkeypatch,
):
    """异常：非法 chunk_size 在昂贵的 PDF 转换前即被拒绝。"""
    called = {"content": False}

    def fake_content(url):
        """若被调用则标记，用于验证 chunk_size 校验先于内容转换。"""
        called["content"] = True
        return "text"

    monkeypatch.setattr(docling_server, "get_article_content_str", fake_content)
    with pytest.raises(ValueError):
        await docling_server.get_article_first_lines(
            "https://arxiv.org/pdf/1.pdf", chunk_size=0
        )
    assert called["content"] is False


# ---------------------------------------------------------------------------
# 服务配置
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_docling_server_defaults_match_expected_port():
    """正向：默认监听地址与端口符合文档约定。"""
    assert docling_server.SERVER_HOST == "0.0.0.0"
    assert docling_server.SERVER_PORT == 8001


@pytest.mark.boundary
def test_docling_server_port_env_override_is_loaded(monkeypatch):
    """边界：环境变量可覆盖默认端口/主机。"""
    monkeypatch.setenv("DOCLING_SERVER_HOST", "127.0.0.1")
    monkeypatch.setenv("DOCLING_SERVER_PORT", "9100")
    try:
        reloaded = importlib.reload(docling_server)
        assert reloaded.SERVER_HOST == "127.0.0.1"
        assert reloaded.SERVER_PORT == 9100
    finally:
        monkeypatch.delenv("DOCLING_SERVER_HOST", raising=False)
        monkeypatch.delenv("DOCLING_SERVER_PORT", raising=False)
        importlib.reload(docling_server)


@pytest.mark.error
def test_docling_server_rejects_invalid_port_env(monkeypatch):
    """异常：非法端口配置在模块加载阶段快速失败。"""
    monkeypatch.setenv("DOCLING_SERVER_PORT", "not-a-port")
    try:
        with pytest.raises(ConfigurationError):
            importlib.reload(docling_server)
    finally:
        monkeypatch.delenv("DOCLING_SERVER_PORT", raising=False)
        importlib.reload(docling_server)
