"""app_config 模块单元测试。

覆盖字符串/整数/浮点/布尔环境变量读取工具的正向、边界与异常场景，
包括默认值回退、边界范围校验、非法数值与非有限数处理。
"""

from __future__ import annotations

import pytest

from app_config import (
    ConfigurationError,
    get_env_bool,
    get_env_float,
    get_env_int,
    get_env_str,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# get_env_str
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_get_env_str_returns_default_when_unset(monkeypatch):
    """正向：变量未设置时返回默认值。"""
    monkeypatch.delenv("TEST_STR", raising=False)
    assert get_env_str("TEST_STR", "fallback") == "fallback"


@pytest.mark.positive
def test_get_env_str_returns_trimmed_value(monkeypatch):
    """正向：变量存在时返回去除首尾空白后的值。"""
    monkeypatch.setenv("TEST_STR", "  hello  ")
    assert get_env_str("TEST_STR") == "hello"


@pytest.mark.positive
def test_get_env_str_required_with_value(monkeypatch):
    """正向：必填变量存在时正常返回。"""
    monkeypatch.setenv("TEST_STR", "configured")
    assert get_env_str("TEST_STR", required=True) == "configured"


@pytest.mark.boundary
def test_get_env_str_blank_value_falls_back_to_default(monkeypatch):
    """边界：空白字符串视为未设置并回退默认值。"""
    monkeypatch.setenv("TEST_STR", "   ")
    assert get_env_str("TEST_STR", "fallback") == "fallback"


@pytest.mark.error
def test_get_env_str_required_missing_raises(monkeypatch):
    """异常：必填变量缺失时抛出 ConfigurationError。"""
    monkeypatch.delenv("TEST_STR", raising=False)
    with pytest.raises(ConfigurationError, match="TEST_STR.*required"):
        get_env_str("TEST_STR", required=True)


@pytest.mark.error
def test_get_env_str_required_blank_raises(monkeypatch):
    """异常：必填变量为空白时抛出 ConfigurationError。"""
    monkeypatch.setenv("TEST_STR", "   ")
    with pytest.raises(ConfigurationError, match="TEST_STR.*required"):
        get_env_str("TEST_STR", required=True)


@pytest.mark.error
def test_get_env_str_without_default_raises(monkeypatch):
    """异常：既未设置又无默认值时抛出 ConfigurationError。"""
    monkeypatch.delenv("TEST_STR", raising=False)
    with pytest.raises(ConfigurationError, match="no default"):
        get_env_str("TEST_STR")


# ---------------------------------------------------------------------------
# get_env_int
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_get_env_int_returns_default_when_unset(monkeypatch):
    """正向：变量未设置时返回默认整数。"""
    monkeypatch.delenv("TEST_INT", raising=False)
    assert get_env_int("TEST_INT", 8000) == 8000


@pytest.mark.positive
def test_get_env_int_returns_parsed_value(monkeypatch):
    """正向：变量存在时解析为整数（自动忽略首尾空白）。"""
    monkeypatch.setenv("TEST_INT", " 8080 ")
    assert get_env_int("TEST_INT", 8000) == 8080


@pytest.mark.boundary
def test_get_env_int_blank_value_uses_default(monkeypatch):
    """边界：空白字符串回退默认值。"""
    monkeypatch.setenv("TEST_INT", "  ")
    assert get_env_int("TEST_INT", 42) == 42


@pytest.mark.boundary
@pytest.mark.parametrize("raw, expected", [("1", 1), ("50", 50)])
def test_get_env_int_accepts_range_boundaries(monkeypatch, raw, expected):
    """边界：等于最小值/最大值的输入应被接受。"""
    monkeypatch.setenv("TEST_INT", raw)
    assert get_env_int("TEST_INT", 10, minimum=1, maximum=50) == expected


@pytest.mark.error
@pytest.mark.parametrize("raw", ["abc", "3.14", ""])
def test_get_env_int_handles_invalid_or_blank(monkeypatch, raw):
    """异常/边界：非法整数抛异常，空串回退默认值。"""
    monkeypatch.setenv("TEST_INT", raw)
    if raw == "":
        assert get_env_int("TEST_INT", 7) == 7
    else:
        with pytest.raises(ConfigurationError, match="valid integer"):
            get_env_int("TEST_INT", 7)


@pytest.mark.error
def test_get_env_int_below_minimum_raises(monkeypatch):
    """异常：取值低于 minimum 时抛出 ConfigurationError。"""
    monkeypatch.setenv("TEST_INT", "0")
    with pytest.raises(ConfigurationError, match=">= 1"):
        get_env_int("TEST_INT", 10, minimum=1, maximum=50)


@pytest.mark.error
def test_get_env_int_above_maximum_raises(monkeypatch):
    """异常：取值高于 maximum 时抛出 ConfigurationError。"""
    monkeypatch.setenv("TEST_INT", "51")
    with pytest.raises(ConfigurationError, match="<= 50"):
        get_env_int("TEST_INT", 10, minimum=1, maximum=50)


# ---------------------------------------------------------------------------
# get_env_float
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_get_env_float_returns_default_when_unset(monkeypatch):
    """正向：变量未设置时返回默认浮点数。"""
    monkeypatch.delenv("TEST_FLOAT", raising=False)
    assert get_env_float("TEST_FLOAT", 300.0) == 300.0


@pytest.mark.positive
def test_get_env_float_returns_parsed_value(monkeypatch):
    """正向：变量存在时解析为浮点数。"""
    monkeypatch.setenv("TEST_FLOAT", " 1.5 ")
    assert get_env_float("TEST_FLOAT", 3.0) == 1.5


@pytest.mark.boundary
def test_get_env_float_blank_value_uses_default(monkeypatch):
    """边界：空白字符串回退默认值。"""
    monkeypatch.setenv("TEST_FLOAT", "   ")
    assert get_env_float("TEST_FLOAT", 2.5) == 2.5


@pytest.mark.boundary
@pytest.mark.parametrize("raw, expected", [("1", 1.0), ("10", 10.0)])
def test_get_env_float_accepts_range_boundaries(monkeypatch, raw, expected):
    """边界：等于最小值/最大值的浮点输入应被接受。"""
    monkeypatch.setenv("TEST_FLOAT", raw)
    assert get_env_float("TEST_FLOAT", 5.0, minimum=1.0, maximum=10.0) == expected


@pytest.mark.error
@pytest.mark.parametrize("raw", ["abc", "nan", "inf", "-inf"])
def test_get_env_float_rejects_invalid_or_non_finite(monkeypatch, raw):
    """异常：非法字符串或 NaN/Inf 等非有限数应被拒绝。"""
    monkeypatch.setenv("TEST_FLOAT", raw)
    with pytest.raises(ConfigurationError):
        get_env_float("TEST_FLOAT", 1.0)


@pytest.mark.error
def test_get_env_float_below_minimum_raises(monkeypatch):
    """异常：取值低于 minimum 时抛出 ConfigurationError。"""
    monkeypatch.setenv("TEST_FLOAT", "0.5")
    with pytest.raises(ConfigurationError, match=">= 1.0"):
        get_env_float("TEST_FLOAT", 5.0, minimum=1.0)


@pytest.mark.error
def test_get_env_float_above_maximum_raises(monkeypatch):
    """异常：取值高于 maximum 时抛出 ConfigurationError。"""
    monkeypatch.setenv("TEST_FLOAT", "11")
    with pytest.raises(ConfigurationError, match="<= 10"):
        get_env_float("TEST_FLOAT", 5.0, maximum=10.0)


# ---------------------------------------------------------------------------
# get_env_bool
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_get_env_bool_returns_default_when_unset(monkeypatch):
    """正向：变量未设置时返回默认布尔值。"""
    monkeypatch.delenv("TEST_BOOL", raising=False)
    assert get_env_bool("TEST_BOOL", False) is False
    assert get_env_bool("TEST_BOOL", True) is True


@pytest.mark.boundary
def test_get_env_bool_blank_value_uses_default(monkeypatch):
    """边界：空白字符串回退默认值。"""
    monkeypatch.setenv("TEST_BOOL", "   ")
    assert get_env_bool("TEST_BOOL", True) is True


@pytest.mark.boundary
@pytest.mark.parametrize("raw", ["1", "true", "TRUE", " yes ", "On"])
def test_get_env_bool_accepts_truthy_values(monkeypatch, raw):
    """边界：常见真值写法（忽略大小写与空白）均解析为 True。"""
    monkeypatch.setenv("TEST_BOOL", raw)
    assert get_env_bool("TEST_BOOL", False) is True


@pytest.mark.boundary
@pytest.mark.parametrize("raw", ["0", "false", "FALSE", " no ", "Off"])
def test_get_env_bool_accepts_falsy_values(monkeypatch, raw):
    """边界：常见假值写法（忽略大小写与空白）均解析为 False。"""
    monkeypatch.setenv("TEST_BOOL", raw)
    assert get_env_bool("TEST_BOOL", True) is False


@pytest.mark.error
@pytest.mark.parametrize("raw", ["maybe", "2", "tru"])
def test_get_env_bool_rejects_invalid_value(monkeypatch, raw):
    """异常：无法识别的布尔字面量抛出 ConfigurationError。"""
    monkeypatch.setenv("TEST_BOOL", raw)
    with pytest.raises(ConfigurationError, match="must be a boolean"):
        get_env_bool("TEST_BOOL", False)
