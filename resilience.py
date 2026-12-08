# resilience.py
from dataclasses import dataclass
import hashlib
import time
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass
class ActionResult:
    """所有浏览器动作的统一结构化回执，绝不让单次定位异常直接炸掉主循环"""

    ok: bool
    action: str
    message: str
    error_type: str | None = None      # timeout / overlay / not_found / http_error / policy
    state_changed: bool = False        # 关键指标：动作执行后页面是否真的发生了变化
    recovery_hint: str | None = None   # 给大模型的下一步修复建议

    def to_feedback_text(self) -> str:
        status = "成功" if self.ok else f"失败({self.error_type or 'unknown'})"
        parts = [f"[{status}] {self.message}"]
        if self.ok and not self.state_changed and self.action == "click":
            parts.append(
                "注意：点击未报错，但页面 URL 与文本内容均无变化（可能是无效点击或被遮挡）。"
            )
        if self.recovery_hint:
            parts.append(f"建议：{self.recovery_hint}")
        return " ".join(parts)


def compute_state_fingerprint(url: str, page_text: str, elem_count: int) -> str:
    """生成当前页面状态指纹，用于感知 SPA 无刷新变化与检测原地踏步"""
    normalized = " ".join(page_text[:2000].split())
    payload = f"{url}|{elem_count}|{normalized}".encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()[:12]


class LoopDetector:
    """检测重复无效动作，防止模型在同一状态反复点击烧光步数"""

    def __init__(self, max_repeat: int = 2):
        self.max_repeat = max_repeat
        self._records: list[tuple[str, str]] = []  # (动作签名, 执行前页面指纹)

    def check_and_record(self, action_sig: str, before_fp: str) -> str | None:
        key = (action_sig, before_fp)
        self._records.append(key)
        # 统计在同一页面状态下重复做同一动作的次数
        repeat_count = sum(1 for item in self._records[-4:] if item == key)
        if repeat_count >= self.max_repeat:
            return (
                f"检测到循环操作：你在相同页面状态下已连续 {repeat_count} 次执行 `{action_sig}`。"
                "请立即换用其他元素、先向下滚动页面，或直接基于已有信息结束任务。"
            )
        return None


def retry_transient(
    fn: Callable[[], T],
    retries: int = 2,
    base_delay: float = 1.0,
    retryable_exceptions: tuple[type[Exception], ...] = (),
) -> T:
    """仅对瞬态网络/超时异常做指数退避重试；安全拦截(PolicyViolation)等硬错误直接透传"""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except retryable_exceptions as exc:
            last_exc = exc
            if attempt == retries:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc  # pragma: no cover
