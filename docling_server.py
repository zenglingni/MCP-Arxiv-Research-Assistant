"""DocLing MCP 服务。

对外暴露两个 MCP 工具：提取 PDF 论文全文、以及按 token 限制返回预览片段。
``docling`` 采用懒加载导入，使模块在轻量环境（单元测试/CI）中仍可导入；
未安装 docling 时调用转换会得到明确的运行错误，而不是导入阶段就失败。

由于 ``article_url`` 属于不可信输入，模块内实施了 SSRF 防护：
协议白名单、禁止内嵌凭证、屏蔽私有/回环/链路本地 IP，
并支持通过 ``DOCLING_ALLOWED_HOSTS`` 配置额外允许的主机名。

配置与首次模型下载：
* 模块导入时调用 ``load_dotenv()`` 加载项目根目录 ``.env``（已存在的
  环境变量优先），使 ``DOCLING_ALLOWED_HOSTS``、``HF_ENDPOINT`` 等配置对
  独立启动的 DocLing MCP 服务同样生效；
* 首次真实解析 PDF 时，DocLing 会从 HuggingFace 下载
  ``ds4sd/docling-models``（约 505 MB）并缓存到 ``~/.cache/huggingface``。
  若默认域名不可达，可在 ``.env`` 设置 ``HF_ENDPOINT=https://hf-mirror.com``
  后重启服务；模型只下载一次，后续转换直接命中本地缓存；
* 默认关闭 OCR（``DOCLING_ENABLE_OCR=false``），避免首次解析时 EasyOCR
  再从 GitHub 下载检测/识别权重；需要解析扫描版 PDF 时可显式开启。
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mcp.server.fastmcp import FastMCP

from app_config import get_env_bool, get_env_int, get_env_str

logger = logging.getLogger(__name__)

# 与 arxiv_server/client_server 保持一致：在读取任何配置常量前加载 .env，
# 使 DOCLING_ALLOWED_HOSTS、HF_ENDPOINT 等可选配置对独立进程生效；
# 已存在于进程环境中的变量优先级更高，便于容器/CI 覆盖。
load_dotenv()

# 监听地址与端口（Docker 部署时由环境变量注入 host/port）。
SERVER_HOST = get_env_str("DOCLING_SERVER_HOST", "0.0.0.0")
SERVER_PORT = get_env_int("DOCLING_SERVER_PORT", 8001, minimum=1, maximum=65535)

# 输入护栏常量：
# * MAX_URL_LENGTH：URL 最大长度，防止超长字符串耗尽解析/内存；
# * MAX_CHUNK_SIZE：预览 token 上限，防止请求超大分片拖垮服务；
# * ALLOWED_URL_SCHEMES：仅允许 http/https，排除 file/ftp 等本地协议。
MAX_URL_LENGTH = 2048
MAX_CHUNK_SIZE = 200_000
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

mcp = FastMCP(
    "Research Article Extraction Provider",
    host=SERVER_HOST,
    port=SERVER_PORT,
)


@lru_cache(maxsize=1)
def get_document_converter() -> Any:
    """懒加载并缓存 ``DocumentConverter`` 实例。

    ``docling`` 是可选的重型依赖（会拉取 ML 模型）。延迟导入可以保证
    在 CI/测试环境中仅通过 mock 即可验证提取逻辑，而无需安装 docling。

    首次真实转换（``converter.convert``）时，DocLing 的
    ``StandardPdfPipeline`` 会在未指定 ``artifacts_path`` 的情况下调用
    ``snapshot_download("ds4sd/docling-models", revision="v2.1.0")``
    下载约 505 MB 模型并缓存到 ``~/.cache/huggingface``；该请求由
    ``huggingface_hub`` 读取 ``HF_ENDPOINT``，因此网络不通时首次转换会
    明显变慢甚至卡在连接阶段，生产部署需确保模型源可访问或预先缓存。

    默认通过 ``DOCLING_ENABLE_OCR=false`` 关闭 OCR：arXiv 等数字版 PDF
    自带文本层，关闭 OCR 可避免首次解析时 EasyOCR 从 GitHub 下载模型；
    如需解析扫描版 PDF，可在 ``.env`` 设置 ``DOCLING_ENABLE_OCR=true``。
    """
    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
    except ImportError as exc:  # 未安装 docling 时给出可操作的报错信息
        raise RuntimeError(
            "The 'docling' package is required to extract article content. "
            "Install it with: pip install -r requirements-docling.txt"
        ) from exc
    pipeline_options = PdfPipelineOptions()
    # 默认关闭 OCR：避免 EasyOCR 首次从 GitHub 下载权重拖慢/阻塞 PDF 解析；
    # 扫描版 PDF 可通过环境变量显式开启（首次启用时需允许下载 EasyOCR 模型）。
    pipeline_options.do_ocr = get_env_bool("DOCLING_ENABLE_OCR", False)
    # 仅针对 PDF 输入格式配置 pipeline（内置文本层解析与可选 OCR），
    # 不修改 DocLing 对其他格式的默认行为。
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def _normalize_hostname(hostname: str) -> str:
    """归一化主机名：去除空白、转小写并移除 DNS 尾部根点（如 ``localhost.``）。"""
    return (hostname or "").strip().lower().rstrip(".")


def _get_allowed_hosts() -> set[str]:
    """返回由 ``DOCLING_ALLOWED_HOSTS`` 显式放行的主机名集合。"""
    raw = os.getenv("DOCLING_ALLOWED_HOSTS", "")
    return {
        _normalize_hostname(host)
        for host in raw.split(",")
        if host.strip()
    }


def _is_blocked_ip(ip: ipaddress._BaseAddress) -> bool:
    """当 ``ip`` 指向非公网地址时返回 True。"""
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _looks_like_numeric_host(hostname: str) -> bool:
    """判断主机名是否为数字/十六进制 IP 片段组成的混淆字面量。

    诸如 ``2130706433``、``0x7f000001``、``127.1``、``0177.0.0.1`` 等写法
    在部分系统解析器中会被当作回环/私有地址，但标准 ``ipaddress`` 无法识别；
    这些非标准数字主机名统一视为可疑目标并拒绝。
    """
    for label in hostname.split("."):
        if label.isdigit():
            continue
        lowered = label.lower()
        if (
            lowered.startswith("0x")
            and len(lowered) > 2
            and all(char in "0123456789abcdef" for char in lowered[2:])
        ):
            continue
        return False
    return True


def validate_article_url(article_url: Any) -> str:
    """校验论文 URL，并拒绝危险的访问目标（SSRF 防护）。

    仅允许无内嵌凭证、不含空白字符的 ``http``/``https`` URL。
    ``localhost``、回环/私有/链路本地/保留 IP 以及未指定地址默认被拒绝，
    除非主机名已通过 ``DOCLING_ALLOWED_HOSTS`` 显式配置放行
    （逗号分隔，例如 ``arxiv.org,export.arxiv.org``）。

    异常:
        ValueError: URL 缺失、格式非法或被安全策略阻断。
    """
    if not isinstance(article_url, str) or not article_url.strip():
        raise ValueError("`article_url` must be a non-empty string.")
    url = article_url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise ValueError(f"`article_url` must be at most {MAX_URL_LENGTH} characters long.")
    if any(char.isspace() for char in url):
        raise ValueError("`article_url` must not contain whitespace characters.")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES:
        raise ValueError("`article_url` must use the http or https scheme.")
    if parsed.username or parsed.password:
        raise ValueError("`article_url` must not embed credentials.")
    # 主机名归一化后做白名单与黑名单校验（尾点/大小写不会绕过规则）。
    hostname = _normalize_hostname(parsed.hostname or "")
    if not hostname:
        raise ValueError("`article_url` must include a hostname.")
    if "%" in hostname:
        # IPv6 zone id（如 fe80::1%eth0）可能绕过地址判断，统一拒绝。
        raise ValueError("`article_url` must not contain an IPv6 zone identifier.")
    if hostname in _get_allowed_hosts():
        # 显式白名单优先于后续内网限制，便于本地/私有部署按需放行。
        return url
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("`article_url` must not target localhost.")
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is None:
        # 非标准 IP 字面量（十进制/十六进制/短格式）在部分解析器中会被当作
        # 回环/私网地址，标准库无法识别，统一视为可疑目标拒绝。
        if _looks_like_numeric_host(hostname):
            raise ValueError("`article_url` must not use an obfuscated IP address.")
        return url
    if isinstance(ip, ipaddress.IPv6Address):
        # 同时检查 IPv4 映射地址（如 ::ffff:127.0.0.1）与 6to4 内嵌地址
        for candidate in (ip.ipv4_mapped, ip.sixtofour):
            if candidate is not None and _is_blocked_ip(candidate):
                raise ValueError(
                    "`article_url` must not target private or reserved network addresses."
                )
    if _is_blocked_ip(ip):
        raise ValueError("`article_url` must not target private or reserved network addresses.")
    return url


def get_article_content_str(article_url: str) -> str:
    """拉取论文 PDF 并转换为 Markdown 文本。

    先执行 SSRF 安全校验，再获取（缓存的）DocLing 转换器；
    转换失败时记录日志并包装为 RuntimeError，避免泄漏底层堆栈。
    """
    url = validate_article_url(article_url)
    converter = get_document_converter()
    try:
        result = converter.convert(url)
        document = getattr(result, "document", None)
        # 部分转换结果或测试替身可能没有 document，此时返回空字符串而不报错。
        markdown = document.export_to_markdown() if document is not None else ""
    except Exception as exc:
        logger.exception("Docling conversion failed for %s", url)
        raise RuntimeError(f"Failed to extract article content from {url}: {exc}") from exc
    if markdown is None:
        return ""
    # 兼容异常导出类型：保证下游始终得到字符串。
    if not isinstance(markdown, str):
        return str(markdown)
    return markdown


@lru_cache(maxsize=1)
def _get_encoder() -> Any:
    """返回用于统计 token 长度的缓存 tiktoken 编码器。"""
    import tiktoken

    return tiktoken.encoding_for_model("gpt-4")


def validate_chunk_size(chunk_size: Any) -> int:
    """校验 ``chunk_size`` 为整数且位于允许范围内。"""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("`chunk_size` must be an integer.")
    if chunk_size < 1 or chunk_size > MAX_CHUNK_SIZE:
        raise ValueError(f"`chunk_size` must be between 1 and {MAX_CHUNK_SIZE}.")
    return chunk_size


def first_lines(text: str, chunk_size: int = 1536) -> str:
    """返回 ``text`` 中前 ``chunk_size`` 个 token 以内的首个分片。

    空文本或纯空白文本会返回空字符串，而不是像原实现那样抛出
    ``IndexError``。

    异常:
        ValueError: ``text`` 不是字符串或 ``chunk_size`` 非法。
    """
    if not isinstance(text, str):
        raise ValueError("`text` must be a string.")
    chunk_size = validate_chunk_size(chunk_size)
    if not text.strip():
        # 空文本/纯空白直接返回空串（避免原实现 split_text 返回空列表后取 [0] 抛 IndexError）。
        return ""
    encoder = _get_encoder()
    # 使用 RecursiveCharacterTextSplitter 按 tiktoken token 数切分，
    # chunk_overlap=0 保证首片不与后续重叠，便于精确控制预览长度。
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0,
        length_function=lambda x: len(encoder.encode(x)),
        is_separator_regex=False,
    )
    chunks = text_splitter.split_text(text)
    return chunks[0] if chunks else ""


@mcp.tool(
    name="extract_article_content",
    description="Extracts the full text content from a research article PDF using DocLing based on its pdf link `article_url`",
)
async def get_article_content(article_url: str) -> str:
    """提取论文全文（根据 PDF 链接 ``article_url``）。

    DocLing 的 PDF 下载与转换是同步阻塞操作，通过 ``asyncio.to_thread``
    隔离到工作线程，避免阻塞 MCP SSE 事件循环。
    """
    articlecontent = await asyncio.to_thread(get_article_content_str, article_url)
    # 统一去除首尾空白，保证返回文本干净。
    return articlecontent.strip()


@mcp.tool(
    name="get_article_preview",
    description="Retrieves the first portion of a research article based on its pdf link `article_url` with a specified token limit (`chunk_size`), useful for quick previews",
)
async def get_article_first_lines(article_url: str, chunk_size: int = 1536) -> str:
    """根据 PDF 链接 ``article_url`` 获取前 ``chunk_size`` token 的预览内容。"""
    # 先校验开销很小的参数，避免非法 chunk_size 触发昂贵的 PDF 转换。
    chunk_size = validate_chunk_size(chunk_size)
    # PDF 转换与 token 分片均为 CPU/网络阻塞操作，分别放入工作线程执行。
    articlecontent = await asyncio.to_thread(get_article_content_str, article_url)
    preview = await asyncio.to_thread(first_lines, articlecontent.strip(), chunk_size)
    return preview.strip()


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    asyncio.run(mcp.run_sse_async())
