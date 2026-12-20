"""轻量 Streamlit 运行时替身。

用于在不启动 Streamlit 服务/浏览器的情况下对 ``streamlit_app.main``
进行细粒度单元测试。模拟了 main() 使用的全部 API：
session_state、sidebar、button、radio、write、set_page_config、title、
chat_message、chat_input、spinner、markdown、error、caption、rerun，
以及回答操作模块使用的 html、container、popover、expander、code、warning 等。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any


class RerunTriggered(Exception):
    """模拟 ``st.rerun()`` 抛出、用于中断当前脚本执行的信号。"""


class FakeSessionState:
    """支持属性访问与 ``in`` 判断的会话状态容器。"""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        """用初始字典初始化底层状态存储（绕过 __setattr__ 避免写入自身）。"""
        object.__setattr__(self, "_data", dict(initial or {}))

    def __contains__(self, key: str) -> bool:
        """支持 ``"chats" in st.session_state`` 风格的成员判断。"""
        return key in self._data

    def __getitem__(self, key: str) -> Any:
        """支持字典下标读取会话状态。"""
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """支持字典下标写入会话状态。"""
        self._data[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """模拟 ``dict.get`` 风格读取，供状态辅助函数使用。"""
        return self._data.get(key, default)

    def pop(self, key: str, default: Any = None) -> Any:
        """模拟 ``dict.pop`` 风格删除会话状态键。"""
        return self._data.pop(key, default)

    def __getattr__(self, key: str) -> Any:
        """按属性名读取状态；缺失时按真实 Streamlit 行为抛 AttributeError。"""
        try:
            return self._data[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        """按属性名写入状态存储。"""
        self._data[key] = value

    def to_dict(self) -> dict[str, Any]:
        """返回会话状态底层字典的浅拷贝。"""
        return dict(self._data)


class FakeStreamlit:
    """模拟 ``streamlit`` 模块暴露给 ``streamlit_app.main`` 的接口。"""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        """初始化会话状态、模拟输入值与各类渲染调用记录容器。"""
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
        # 通过 unsafe_allow_html 注入的主题样式单独归档，避免污染 markdown_values 断言
        self.style_blocks: list[str] = []
        self.style_calls: list[dict[str, Any]] = []
        self.error_values: list[str] = []
        self.writes: list[str] = []
        self.captions: list[str] = []
        self.titles: list[str] = []
        self.page_configs: list[dict[str, Any]] = []
        self.chat_message_roles: list[str] = []
        self.spinner_labels: list[str] = []
        # 回答操作模块与收藏夹相关的调用记录
        self.query_params: dict[str, Any] = {}
        self.html_calls: list[dict[str, Any]] = []
        self.html_values: list[str] = []
        self.container_calls: list[dict[str, Any]] = []
        self.popover_calls: list[dict[str, Any]] = []
        self.expander_calls: list[dict[str, Any]] = []
        self.code_calls: list[dict[str, Any]] = []
        self.warning_values: list[str] = []
        self.info_values: list[str] = []
        self.success_values: list[str] = []
        self.toast_values: list[str] = []
        self.divider_calls: int = 0

    # ---- 上下文管理器 ----
    @property
    def sidebar(self):
        """与真实 Streamlit 一致：st.sidebar 本身即可作为上下文管理器使用。"""
        @contextmanager
        def _sidebar_context():
            """侧边栏上下文管理器：原样产出当前 FakeStreamlit 实例。"""
            yield self

        return _sidebar_context()

    @contextmanager
    def chat_message(self, role: str):
        """记录聊天消息角色并原样产出上下文对象。"""
        self.chat_message_roles.append(role)
        yield self

    @contextmanager
    def spinner(self, label: str = ""):
        """记录 loading 文案并原样产出上下文对象。"""
        self.spinner_labels.append(label)
        yield self

    @contextmanager
    def container(self, *args: Any, **kwargs: Any):
        """记录容器参数（如 horizontal=True）并原样产出上下文对象。"""
        self.container_calls.append({"args": args, **kwargs})
        yield self

    @contextmanager
    def popover(self, label: str, **kwargs: Any):
        """记录 popover 入口标签与参数并原样产出上下文对象。"""
        self.popover_calls.append({"label": label, **kwargs})
        yield self

    @contextmanager
    def expander(self, label: str, expanded: bool = False, **kwargs: Any):
        """记录 expander 标签与展开状态并原样产出上下文对象。"""
        self.expander_calls.append({"label": label, "expanded": expanded, **kwargs})
        yield self

    # ---- 页面元素 ----
    def set_page_config(self, **kwargs: Any) -> None:
        """记录页面配置参数。"""
        self.page_configs.append(kwargs)

    def title(self, text: str) -> None:
        """记录页面主标题。"""
        self.titles.append(text)

    def write(self, text: str) -> None:
        """记录普通文本输出（如侧边栏标题）。"""
        self.writes.append(text)

    def caption(self, text: str) -> None:
        """记录底部说明文案。"""
        self.captions.append(text)

    def markdown(self, text: str, **kwargs: Any) -> None:
        """记录 Markdown 渲染内容；unsafe_allow_html 样式注入单独归档。"""
        if kwargs.get("unsafe_allow_html"):
            self.style_calls.append({"body": text, **kwargs})
            self.style_blocks.append(text)
            return
        self.markdown_values.append(text)

    def error(self, text: str) -> None:
        """记录错误提示文案，供测试断言错误展示。"""
        self.error_values.append(text)

    def warning(self, text: str) -> None:
        """记录警告提示文案（如分享失败/收藏缺失）。"""
        self.warning_values.append(text)

    def info(self, text: str) -> None:
        """记录普通信息提示文案。"""
        self.info_values.append(text)

    def success(self, text: str) -> None:
        """记录成功提示文案。"""
        self.success_values.append(text)

    def toast(self, text: str, **kwargs: Any) -> None:
        """记录 toast 提示文案。"""
        self.toast_values.append(text)

    def html(
        self,
        body: Any,
        *,
        width: str = "stretch",
        unsafe_allow_javascript: bool = False,
    ) -> None:
        """记录 st.html 内容及其是否允许执行 JavaScript。"""
        rendered = str(body)
        self.html_calls.append(
            {
                "body": rendered,
                "width": width,
                "unsafe_allow_javascript": unsafe_allow_javascript,
            }
        )
        self.html_values.append(rendered)

    def code(self, body: Any, language: str | None = None, **kwargs: Any) -> None:
        """记录 st.code 渲染的分享文案/链接。"""
        self.code_calls.append({"body": str(body), "language": language, **kwargs})

    def divider(self) -> None:
        """记录分割线调用次数。"""
        self.divider_calls += 1

    def button(self, label: str, key: str | None = None, **kwargs: Any) -> bool:
        """记录按钮调用（含类型/图标/帮助等参数）并按测试预设返回是否被点击。"""
        self.button_calls.append({"label": label, "key": key, **kwargs})
        return bool(self.button_responses.get(key or label, False))

    def radio(
        self,
        label: str,
        options: list[str],
        format_func=None,
        label_visibility: str = "visible",
        index: int = 0,
    ) -> str:
        """模拟单选框：记录选项信息并返回测试指定值或 index 对应项。"""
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
        """模拟聊天输入框：记录 placeholder 并在消费后清空输入值。"""
        self.chat_input_calls.append(placeholder)
        value = self.chat_input_value
        # 模拟输入值仅在本次 run 消费一次
        self.chat_input_value = None
        return value

    def rerun(self) -> None:
        """模拟 st.rerun()：递增计数并按配置抛出中断信号。"""
        self.rerun_calls += 1
        if self.raise_on_rerun:
            raise RerunTriggered()
