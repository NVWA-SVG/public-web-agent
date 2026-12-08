# policy.py
from dataclasses import dataclass, field
import ipaddress
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser


class PolicyViolation(Exception):
    """触发安全红线时抛出，阻断危险动作执行"""


@dataclass
class SecurityPolicy:
    # 1. 允许访问的公开域名白名单（必须显式配置）
    allowed_domains: tuple[str, ...]
    # 2. 最小权限：只读摘要 Agent 默认彻底关闭文本输入能力
    allow_input: bool = False
    # 3. 礼貌限速与步数上限，避免高频请求违背平台规则
    min_action_interval_sec: float = 1.0
    max_steps: int = 10
    respect_robots: bool = True
    user_agent: str = "PublicWebDigestAgent/1.0"

    # 4. 禁止触碰的敏感路径与高危点击关键词
    blocked_url_keywords: tuple[str, ...] = (
        "/login",
        "/signin",
        "/sign-in",
        "/auth",
        "/oauth",
        "/account",
        "/checkout",
        "/payment",
        "/billing",
        "/admin",
    )
    blocked_click_keywords: tuple[str, ...] = (
        "log in",
        "login",
        "sign in",
        "sign up",
        "register",
        "登录",
        "注册",
        "支付",
        "付款",
        "结算",
        "删除",
        "注销",
        "提交订单",
        "buy now",
        "checkout",
        "purchase",
        "delete",
        "remove",
        "authorize",
    )
    # 5. 平台访问壁垒特征词（遇到即停止，严禁绕过）
    access_barrier_keywords: tuple[str, ...] = (
        "captcha",
        "verify you are human",
        "are you a robot",
        "access denied",
        "cloudflare",
        "请完成安全验证",
        "人机验证",
    )

    _last_action_ts: float = field(default=0.0, init=False, repr=False)
    _robots_cache: dict[str, RobotFileParser | None] = field(
        default_factory=dict, init=False, repr=False
    )

    def validate_url(self, url: str) -> None:
        """校验目标 URL 是否符合协议、反 SSRF、域名白名单、敏感路径与 robots.txt 规则"""
        parsed = urlparse(url)
        if parsed.scheme != "https":
            raise PolicyViolation(
                f"仅允许 https 公开网页，已拦截协议: {parsed.scheme!r} ({url})"
            )

        host = (parsed.hostname or "").lower()
        if not host:
            raise PolicyViolation(f"无效主机名: {url}")

        # 防止 SSRF 访问本机或内网服务
        if host in ("localhost", "0.0.0.0") or host.endswith((".local", ".internal")):
            raise PolicyViolation(f"禁止访问本地或内网地址: {host}")
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise PolicyViolation(f"禁止访问私网/回环 IP: {host}")
        except ValueError:
            pass  # 非纯 IP 域名，继续做白名单检查

        # 严格域名白名单（允许精确匹配或子域名）
        in_allowlist = any(
            host == d.lower() or host.endswith("." + d.lower())
            for d in self.allowed_domains
        )
        if not in_allowlist:
            raise PolicyViolation(
                f"越权域名拦截：{host} 不在白名单 {self.allowed_domains} 内"
            )

        # 拦截登录、支付、后台等敏感路径
        lower_path = parsed.path.lower()
        for kw in self.blocked_url_keywords:
            if kw in lower_path:
                raise PolicyViolation(
                    f"敏感路径拦截：URL 包含受限片段 {kw!r} ({url})"
                )

        # 检查目标站点 robots.txt
        if self.respect_robots and not self._is_allowed_by_robots(url, parsed):
            raise PolicyViolation(f"平台规则拦截：robots.txt 禁止访问 {url}")

    def _is_allowed_by_robots(self, url: str, parsed) -> bool:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            rp = RobotFileParser()
            robots_url = f"{origin}/robots.txt"
            try:
                req = Request(robots_url, headers={"User-Agent": self.user_agent})
                with urlopen(req, timeout=5) as resp:
                    lines = resp.read().decode("utf-8", errors="ignore").splitlines()
                rp.parse(lines)
                self._robots_cache[origin] = rp
            except Exception:
                # 站点无 robots.txt（如 404）时按行业惯例默认放行
                self._robots_cache[origin] = None

        cached = self._robots_cache[origin]
        return True if cached is None else cached.can_fetch(self.user_agent, url)

    def validate_click(self, element: dict) -> None:
        """在真正点击 DOM 元素前，检查元素类型、文本与跳转目标"""
        tag = (element.get("tag") or "").lower()
        input_type = (element.get("input_type") or "").lower()
        text = (element.get("text") or "").lower()
        href = (element.get("href") or "").strip()

        if input_type in ("password", "submit", "file"):
            raise PolicyViolation(f"高危控件拦截：禁止交互 type={input_type!r} 元素")

        if not self.allow_input and tag in ("input", "textarea"):
            raise PolicyViolation(f"只读模式拦截：当前策略禁止操作输入控件 <{tag}>")

        for kw in self.blocked_click_keywords:
            if kw in text:
                raise PolicyViolation(
                    f"高危点击拦截：元素文本包含受限词 {kw!r} ({element.get('text')})"
                )

        # 如果链接自带绝对 URL，点击前提前校验（相对路径会由网络层 route 兜底校验）
        if href.startswith(("http://", "https://", "javascript:", "file:")):
            self.validate_url(href)

    def detect_access_barrier(self, title: str, page_text: str) -> str | None:
        """检测页面是否触发登录墙或人机验证；命中后立即停止，严禁绕过"""
        sample = f"{title}\n{page_text[:1500]}".lower()
        for kw in self.access_barrier_keywords:
            if kw in sample:
                return f"检测到平台访问限制特征 ({kw!r})，按合规策略立即停止，不尝试绕过。"
        return None

    def enforce_rate_limit(self) -> None:
        """控制操作节奏，避免高频请求压垮或触发网站风控"""
        now = time.monotonic()
        elapsed = now - self._last_action_ts
        if elapsed < self.min_action_interval_sec:
            time.sleep(self.min_action_interval_sec - elapsed)
        self._last_action_ts = time.monotonic()
