"""所有服务共享的轻量级环境变量配置工具。

模块仅依赖 Python 标准库，确保各组件（MCP 服务、FastAPI 客户端、
Streamlit UI）都可以无负担地导入，不会引入重型可选依赖。
所有解析/校验错误统一抛出 :class:`ConfigurationError` 并附带明确信息，
让配置错误在启动阶段快速失败，而不是在运行期以晦涩的异常暴露。
"""

from __future__ import annotations

import math
import os
from typing import Optional


class ConfigurationError(RuntimeError):
    """当必需的环境变量缺失或取值非法时抛出的异常。"""


def get_env_str(
    name: str,
    default: Optional[str] = None,
    *,
    required: bool = False,
) -> str:
    """读取并校验字符串类型的环境变量（自动去除首尾空白）。

    参数:
        name: 环境变量名称。
        default: 变量未设置或为空白时的默认值。
        required: 为 ``True`` 时，变量未设置或为空白将抛出
            :class:`ConfigurationError`。

    异常:
        ConfigurationError: 变量为必需但未设置，或未设置且没有提供默认值。
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        if required:
            raise ConfigurationError(
                f"Environment variable '{name}' is required and cannot be empty."
            )
        if default is None:
            raise ConfigurationError(
                f"Environment variable '{name}' is not set and has no default value."
            )
        return default
    return raw.strip()


def get_env_bool(name: str, default: bool) -> bool:
    """读取布尔类型的环境变量。

    变量未设置或为空白时回退到 ``default``。
    可识别的真值：``1/true/yes/on``（不区分大小写）；
    可识别的假值：``0/false/no/off``（不区分大小写）。
    其他取值统一抛出 :class:`ConfigurationError`，避免拼写错误被静默当作 False。
    """
    raw = get_env_str(name, "true" if default else "false").lower()
    # 统一接受常见布尔写法；无法识别时抛错，避免拼写错误被静默当作 False。
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(
        f"Environment variable '{name}' must be a boolean (true/false), got: {raw!r}."
    )


def _parse_number(name: str, raw: str, cast: type) -> float:
    """将原始字符串转换为目标数值类型，并统一包装转换异常。"""
    try:
        return cast(raw)
    except (TypeError, ValueError) as exc:
        type_name = "integer" if cast is int else "number"
        raise ConfigurationError(
            f"Environment variable '{name}' must be a valid {type_name}, got: {raw!r}."
        ) from exc


def get_env_int(
    name: str,
    default: int,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """读取整数类型的环境变量，并校验 ``minimum``/``maximum`` 边界。

    变量未设置或为空白时回退到 ``default``。

    异常:
        ConfigurationError: 解析失败或取值超出允许范围。
    """
    raw = os.getenv(name)
    # 未设置或仅空白时直接回退默认值；否则解析整数并校验上下界。
    value = default if raw is None or not raw.strip() else int(_parse_number(name, raw.strip(), int))
    if minimum is not None and value < minimum:
        raise ConfigurationError(
            f"Environment variable '{name}' must be >= {minimum}, got {value}."
        )
    if maximum is not None and value > maximum:
        raise ConfigurationError(
            f"Environment variable '{name}' must be <= {maximum}, got {value}."
        )
    return value


def get_env_float(
    name: str,
    default: float,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """读取有限浮点数类型的环境变量，并校验 ``minimum``/``maximum`` 边界。

    变量未设置或为空白时回退到 ``default``。

    异常:
        ConfigurationError: 解析失败、取值非有限数或超出允许范围。
    """
    raw = os.getenv(name)
    value = default if raw is None or not raw.strip() else float(_parse_number(name, raw.strip(), float))
    # 拒绝 NaN/Infinity 等非有限浮点数，避免超时/范围计算失真。
    if not math.isfinite(value):
        raise ConfigurationError(
            f"Environment variable '{name}' must be a finite number, got: {raw!r}."
        )
    if minimum is not None and value < minimum:
        raise ConfigurationError(
            f"Environment variable '{name}' must be >= {minimum}, got {value}."
        )
    if maximum is not None and value > maximum:
        raise ConfigurationError(
            f"Environment variable '{name}' must be <= {maximum}, got {value}."
        )
    return value
