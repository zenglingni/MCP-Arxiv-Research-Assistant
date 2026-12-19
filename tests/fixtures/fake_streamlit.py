"""轻量 Streamlit 运行时替身。

用于在不启动 Streamlit 服务/浏览器的情况下对 ``streamlit_app.main``
进行细粒度单元测试。模拟了 main() 使用的全部 API：
session_state、sidebar、button、radio、write、set_page_config、title、
chat_message、chat_input、spinner、markdown、error、caption、rerun。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any


class RerunTriggered(Exception):
    """模拟 ``st.rerun()`` 抛出、用于中断当前脚本执行的信号。"""


class FakeSessionState:
    """支持属性访问与 ``in`` 判断的会话状态容器。"""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        object.__setattr__(self, "_data", dict(initial or {}))

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __getattr__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def to_dict(self) -> dict[str, Any]:
        """返回会话状态底层字典的浅拷贝。"""
        return dict(self._data)


class FakeStreamlit:
    """模拟 ``streamlit`` 模块暴露给 ``streamlit_app.main`` 的接口。"""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.session_state = FakeSessionState(state)
        self.raise_on_rerun = True
        self.rerun_calls = 0
        self.button_responses: dict[str, bool] = {}
        self.button_calls: list[dict[str, Any]] = []
        self.radio_calls: list[dict[str, Any]] = []
        self.radio_value: str | None = None
        self.chat_input_value: str | None = None
        self.chat_input_calls: list[str] = []
        self.markdown_values: list[str] = []
        self.error_values: list[str] = []
        self.writes: list[str] = []
        self.captions: list[str] = []
        self.titles: list[str] = []
        self.page_configs: list[dict[str, Any]] = []
        self.chat_message_roles: list[str] = []
        self.spinner_labels: list[str] = []

    # ---- 上下文管理器 ----
    @property
    def sidebar(self):
        """与真实 Streamlit 一致：st.sidebar 本身即可作为上下文管理器使用。"""
        @contextmanager
        def _sidebar_context():
            yield self

        return _sidebar_context()

    @contextmanager
    def chat_message(self, role: str):
        self.chat_message_roles.append(role)
        yield self

    @contextmanager
    def spinner(self, label: str = ""):
        self.spinner_labels.append(label)
        yield self

    # ---- 页面元素 ----
    def set_page_config(self, **kwargs: Any) -> None:
        self.page_configs.append(kwargs)

    def title(self, text: str) -> None:
        self.titles.append(text)

    def write(self, text: str) -> None:
        self.writes.append(text)

    def caption(self, text: str) -> None:
        self.captions.append(text)

    def markdown(self, text: str) -> None:
        self.markdown_values.append(text)

    def error(self, text: str) -> None:
        self.error_values.append(text)

    def button(self, label: str, key: str | None = None) -> bool:
        self.button_calls.append({"label": label, "key": key})
        return bool(self.button_responses.get(key or label, False))

    def radio(
        self,
        label: str,
        options: list[str],
        format_func=None,
        label_visibility: str = "visible",
        index: int = 0,
    ) -> str:
        # 支持测试指定选中值，否则按 Streamlit 语义回退到 index 对应项
        selected = self.radio_value if self.radio_value in options else options[index]
        rendered = format_func(selected) if format_func else selected
        self.radio_calls.append(
            {
                "label": label,
                "options": list(options),
                "selected": selected,
                "rendered": rendered,
                "label_visibility": label_visibility,
                "index": index,
            }
        )
        return selected

    def chat_input(self, placeholder: str = "") -> str | None:
        self.chat_input_calls.append(placeholder)
        value = self.chat_input_value
        # 模拟输入值仅在本次 run 消费一次
        self.chat_input_value = None
        return value

    def rerun(self) -> None:
        self.rerun_calls += 1
        if self.raise_on_rerun:
            raise RerunTriggered()
