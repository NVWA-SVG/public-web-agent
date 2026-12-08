# browser_env.py
import argparse
from dataclasses import dataclass
import os
import time
from playwright.sync_api import (
    Dialog,
    Error as PlaywrightError,
    Locator,
    Route,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)
from policy import PolicyViolation, SecurityPolicy
from resilience import ActionResult, compute_state_fingerprint, retry_transient


@dataclass
class Observation:
    url: str
    title: str
    interactive_elements: list[dict]
    page_text: str
    aria_yaml: str

    def to_prompt_text(self) -> str:
        """把页面状态格式化成发给大模型的紧凑文本"""
        lines = [f"URL: {self.url}", f"Title: {self.title}", "\n[当前视口可交互元素]"]
        for el in self.interactive_elements:
            href_part = f" (url={el['href']})" if el.get("href") else ""
            lines.append(f"[{el['id']}] <{el['tag']}> {el['text']}{href_part}")
        lines.append("\n[当前页面正文节选]")
        lines.append(self.page_text)
        return "\n".join(lines)


# 注入浏览器的观测脚本：只挑当前屏幕可见、可点击/输入的元素，并贴上 data-agent-id
EXTRACT_ELEMENTS_JS = r"""
() => {
  // 1. 清理上一轮留下的旧编号
  document.querySelectorAll('[data-agent-id]').forEach(el => {
    el.removeAttribute('data-agent-id');
  });

  const selector = 'a[href], button, input, select, textarea, [role="button"], [role="link"]';
  const candidates = Array.from(document.querySelectorAll(selector));
  const results = [];
  let nextId = 1;

  for (const el of candidates) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      continue;
    }
    const rect = el.getBoundingClientRect();
    // 2. 过滤掉宽高为 0 或不在当前视口内的元素
    const inViewport = (
      rect.width > 0 && rect.height > 0 &&
      rect.bottom > 0 && rect.top < window.innerHeight &&
      rect.right > 0 && rect.left < window.innerWidth
    );
    if (!inViewport) continue;

    // 3. 提取可读名称（优先 title 防长文本截断，其次文本 / aria-label / placeholder / alt）
    const rawText = (
      el.getAttribute('title') ||
      el.innerText ||
      el.getAttribute('aria-label') ||
      el.getAttribute('placeholder') ||
      el.querySelector('img')?.getAttribute('alt') ||
      ''
    ).replace(/\s+/g, ' ').trim();

    if (!rawText && !['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName)) {
      continue;
    }

    const id = nextId++;
    el.setAttribute('data-agent-id', String(id));
    results.push({
      id,
      tag: el.tagName.toLowerCase(),
      input_type: (el.getAttribute('type') || '').toLowerCase(),
      text: rawText.slice(0, 80),
      href: el.tagName === 'A' ? el.href : '',
      raw_href: el.getAttribute('href') || ''
    });

    if (results.length >= 60) break; // 控制单页元素上限，防 Token 爆炸
  }
  return results;
}
"""


# 仅提取当前视口附近可见节点的正文，避免长页面向下滚动后一直重复读取顶部文本
EXTRACT_VISIBLE_TEXT_JS = r"""
() => {
  if (!document.body) return '';
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const chunks = [];
  let node;
  while ((node = walker.nextNode())) {
    const text = node.textContent ? node.textContent.replace(/\s+/g, ' ').trim() : '';
    if (!text) continue;
    const parent = node.parentElement;
    if (!parent) continue;
    const tag = parent.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT') continue;
    const style = window.getComputedStyle(parent);
    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
    const rect = parent.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    if (rect.bottom >= -100 && rect.top <= window.innerHeight + 300) {
      chunks.push(text);
    }
  }
  const visible = chunks.join('\n').trim();
  return visible || (document.body.innerText || '');
}
"""


class BrowserEnv:
    def __init__(
        self,
        policy: SecurityPolicy,
        headless: bool = False,
        channel: str | None = None,
    ):
        self.policy = policy
        self._last_elements: dict[int, dict] = {}
        self._pw = sync_playwright().start()
        self._browser = self._launch_browser(headless=headless, channel=channel)

        # 强制全新无痕上下文，严禁加载本机个人浏览器 Cookie 与登录态
        self._context = self._browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent=policy.user_agent,
        )
        self.page = self._context.new_page()

        # M4：原生弹窗与常见 DOM 遮罩自动清理
        self._setup_popup_handlers()

        # M3 硬锁 A：网络层主文档导航拦截，防 302 重定向与 JS 暗跳外站
        self._context.route("**/*", self._intercept_navigation)

        # M3 硬锁 B：封禁未授权新标签页弹出，防 target="_blank" 逃逸
        self._context.on("page", lambda new_page: new_page.close())

    def _launch_browser(self, headless: bool, channel: str | None = None):
        if channel:
            return self._pw.chromium.launch(headless=headless, channel=channel)
        if os.path.exists(self._pw.chromium.executable_path):
            return self._pw.chromium.launch(headless=headless)

        last_exc: PlaywrightError | None = None
        for candidate in ("chrome", "msedge"):
            try:
                return self._pw.chromium.launch(headless=headless, channel=candidate)
            except PlaywrightError as exc:
                last_exc = exc
        raise RuntimeError(
            "未检测到 Playwright 内置 Chromium，且本机 Chrome/Edge 启动失败。"
            "请先运行 `playwright install chromium`。"
        ) from last_exc

    def _setup_popup_handlers(self) -> None:
        # 1. 原生 alert / confirm / prompt 一律安全取消，防止阻塞整个页面线程
        def _on_dialog(dialog: Dialog) -> None:
            print(f"[自动关闭原生弹窗] type={dialog.type}, msg={dialog.message[:80]}")
            try:
                dialog.dismiss()
            except PlaywrightError:
                pass

        self.page.on("dialog", _on_dialog)

        # 2. 注册常见只读安全关闭按钮（只关弹窗，绝不点登录/提交类按钮）
        overlay_selectors = [
            "button:has-text('Accept all')",
            "button:has-text('Accept All')",
            "button:has-text('Reject all')",
            "button[aria-label='Close']",
            "button[aria-label='关闭']",
            "[role='dialog'] button:has-text('Close')",
            "[role='dialog'] button:has-text('×')",
        ]
        for sel in overlay_selectors:
            loc = self.page.locator(sel).first
            self.page.add_locator_handler(loc, self._safe_dismiss_overlay)

    def _safe_dismiss_overlay(self, loc: Locator) -> None:
        try:
            loc.click(timeout=2000)
            self.page.wait_for_timeout(300)
        except PlaywrightError:
            pass

    def _intercept_navigation(self, route: Route) -> None:
        req = route.request
        # 对主页面导航请求做强制白名单与敏感路径检查
        if req.is_navigation_request() and req.frame == self.page.main_frame:
            try:
                self.policy.validate_url(req.url)
            except PolicyViolation as exc:
                print(f"[网络层已阻断] {exc}")
                route.abort("blockedbyclient")
                return
        route.continue_()

    def wait_until_stable(self, max_wait_ms: int = 3500) -> None:
        """适配动态 CSR/SPA 页面：等待异步渲染落定，但不被后台长连接永久卡死"""
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
        except PlaywrightTimeoutError:
            pass

        # 短超时试探网络空闲，超时直接放行（避免被统计心跳包卡死）
        try:
            self.page.wait_for_load_state("networkidle", timeout=1500)
        except PlaywrightTimeoutError:
            pass

        # 检测正文长度在连续两次采样（间隔 300ms）内不再变化，说明前端渲染基本稳定
        deadline = time.monotonic() + (max_wait_ms / 1000.0)
        prev_len = -1
        while time.monotonic() < deadline:
            try:
                cur_len = self.page.evaluate(
                    "() => document.body ? document.body.innerText.trim().length : 0"
                )
            except PlaywrightError:
                # 页面正在发生导航/上下文重建，稍等再采
                self.page.wait_for_timeout(300)
                continue

            if cur_len > 0 and cur_len == prev_len:
                return
            prev_len = cur_len
            self.page.wait_for_timeout(300)

    def goto(self, url: str) -> ActionResult:
        self.policy.enforce_rate_limit()
        # 安全拦截属于硬拒绝，绝不进入重试循环
        self.policy.validate_url(url)

        def _do_goto():
            resp = self.page.goto(url, wait_until="domcontentloaded", timeout=15000)
            if resp is not None and resp.status >= 500:
                raise PlaywrightTimeoutError(f"服务端瞬态错误 HTTP {resp.status}")
            return resp

        try:
            resp = retry_transient(
                _do_goto,
                retries=2,
                base_delay=1.0,
                retryable_exceptions=(PlaywrightTimeoutError, PlaywrightError),
            )
        except (PlaywrightTimeoutError, PlaywrightError) as exc:
            return ActionResult(
                ok=False,
                action="goto",
                error_type="timeout",
                message=f"页面加载失败（已重试 2 次）：{exc}",
                recovery_hint="请检查链接是否失效，或放弃该页面改从其他入口获取信息。",
            )

        status = resp.status if resp is not None else 200
        if status >= 400:
            return ActionResult(
                ok=False,
                action="goto",
                error_type="http_error",
                message=f"目标页面返回 HTTP {status}（{self.page.url}）",
                recovery_hint="页面不存在或拒绝访问，不要重复请求该地址。",
            )

        self.wait_until_stable()
        return ActionResult(
            ok=True,
            action="goto",
            state_changed=True,
            message=f"已加载 {self.page.url} (HTTP {status})",
        )

    def observe(self) -> Observation:
        elements = self.page.evaluate(EXTRACT_ELEMENTS_JS)
        self._last_elements = {el["id"]: el for el in elements}
        raw_text = self.page.evaluate(EXTRACT_VISIBLE_TEXT_JS)
        cleaned_text = "\n".join(
            line.strip() for line in raw_text.splitlines() if line.strip()
        )
        # 同时获取 Playwright 原生 ARIA Snapshot 供对比学习
        aria_yaml = self.page.locator("body").aria_snapshot()

        # 检测是否撞见验证码或登录墙，撞见则上抛阻断信号
        barrier = self.policy.detect_access_barrier(self.page.title(), cleaned_text)
        if barrier:
            raise PolicyViolation(barrier)

        return Observation(
            url=self.page.url,
            title=self.page.title(),
            interactive_elements=elements,
            page_text=cleaned_text[:2500],
            aria_yaml=aria_yaml[:2500],
        )

    def _current_fingerprint(self) -> str:
        try:
            text = self.page.evaluate(EXTRACT_VISIBLE_TEXT_JS)
            scroll_bucket = int(
                self.page.evaluate("() => Math.round(window.scrollY / 200)")
            )
            count = len(self._last_elements)
            return compute_state_fingerprint(
                f"{self.page.url}#scroll={scroll_bucket}", text, count
            )
        except PlaywrightError:
            return "navigating"

    def _find_unique_semantic_fallback(self, el_meta: dict) -> Locator | None:
        """当 SPA 重绘清掉 data-agent-id 时，按语义属性尝试找回【唯一】目标"""
        tag = (el_meta.get("tag") or "").lower()
        text = (el_meta.get("text") or "").strip()
        href = (el_meta.get("raw_href") or el_meta.get("href") or "").strip()

        # 降级 1：如果是带明确 href 的链接，优先精确匹配 href
        if tag == "a" and href and not href.startswith("#"):
            loc = self.page.locator(f'a[href="{href}"]')
            if loc.count() == 1:
                return loc

        # 降级 2：按无障碍角色 + 精确文本匹配（必须唯一才放行）
        role = "link" if tag == "a" else ("button" if tag == "button" else None)
        if role and text:
            loc = self.page.get_by_role(role, name=text, exact=True)
            if loc.count() == 1:
                return loc
        return None

    def click(self, element_id: int) -> ActionResult:
        self.policy.enforce_rate_limit()
        el_meta = self._last_elements.get(element_id)
        if not el_meta:
            return ActionResult(
                ok=False,
                action="click",
                error_type="not_found",
                message=f"编号 [{element_id}] 不在当前观察清单中。",
                recovery_hint="元素编号会在每轮重新生成，请根据最新清单选择有效编号。",
            )

        # 先过 M3 安全闸门（高危按钮与越权链接直接抛出 PolicyViolation）
        self.policy.validate_click(el_meta)
        before_fp = self._current_fingerprint()

        # 一级定位：主通道 data-agent-id
        locator = self.page.locator(f'[data-agent-id="{element_id}"]').first
        if locator.count() == 0:
            # 二级降级：页面可能局部重绘，尝试唯一语义找回
            fallback = self._find_unique_semantic_fallback(el_meta)
            if fallback is None:
                return ActionResult(
                    ok=False,
                    action="click",
                    error_type="not_found",
                    message=f"元素 [{element_id}] ({el_meta['text']}) 已从 DOM 消失或页面已重绘。",
                    recovery_hint="请重新观察最新页面元素列表后再决策。",
                )
            locator = fallback

        # 尝试执行点击（如被未命中的自定义弹窗遮挡，按 Escape 清理后再试一次）
        for attempt in range(2):
            try:
                locator.scroll_into_view_if_needed(timeout=3000)
                locator.click(timeout=5000)
                break
            except PlaywrightTimeoutError as exc:
                err_msg = str(exc)
                if attempt == 0 and "intercepts pointer events" in err_msg:
                    # 疑似自定义浮层挡住了目标，发送 Escape 键尝试关闭弹窗
                    self.page.keyboard.press("Escape")
                    self.page.wait_for_timeout(400)
                    continue
                return ActionResult(
                    ok=False,
                    action="click",
                    error_type="overlay"
                    if "intercepts pointer events" in err_msg
                    else "timeout",
                    message=f"点击元素 [{element_id}] 超时（疑似被浮层遮挡或元素不可交互）。",
                    recovery_hint="请先寻找页面上的关闭按钮、向下滚动避开悬浮栏，或换用其他链接。",
                )
            except PlaywrightError as exc:
                return ActionResult(
                    ok=False,
                    action="click",
                    error_type="detached",
                    message=f"点击元素 [{element_id}] 时页面结构变化：{exc}",
                    recovery_hint="请基于下一轮刷新后的页面状态重新选择。",
                )

        # 点击成功后再等页面稳定，并比对前后指纹判断是否“静默无变化”
        self.wait_until_stable()
        after_fp = self._current_fingerprint()
        changed = after_fp != before_fp

        return ActionResult(
            ok=True,
            action="click",
            state_changed=changed,
            message=f"已点击 [{element_id}] ({el_meta['text']})，当前 URL: {self.page.url}",
            recovery_hint=None
            if changed
            else "该点击未引起页面变化，勿重复点击同一元素。",
        )

    def get_scroll_progress(self) -> str:
        """获取当前滚动百分比，帮助模型感知长页面进度"""
        try:
            info = self.page.evaluate(
                """() => ({
                    y: Math.round(window.scrollY),
                    vh: window.innerHeight,
                    total: document.documentElement.scrollHeight
                })"""
            )
            pct = min(
                100,
                int((info["y"] + info["vh"]) / max(info["total"], 1) * 100),
            )
            return f"已浏览至页面约 {pct}%（scrollY={info['y']}px / 总高={info['total']}px）"
        except PlaywrightError:
            return "页面滚动进度未知"

    def scroll(self, direction: str = "down", pages: float = 1.0) -> ActionResult:
        self.policy.enforce_rate_limit()
        pages = max(0.5, min(float(pages), 2.5))  # 限幅防滚太快漏内容
        pixels = int(750 * pages)
        before_fp = self._current_fingerprint()
        delta = pixels if direction == "down" else -pixels
        self.page.mouse.wheel(0, delta)
        self.page.wait_for_timeout(400)
        after_fp = self._current_fingerprint()
        return ActionResult(
            ok=True,
            action="scroll",
            state_changed=after_fp != before_fp,
            message=f"已向 {direction} 滚动 {pixels}px（约 {pages:g} 屏）",
        )

    # M5 观测钩子：供 RunRecorder 调用
    def start_tracing(self) -> None:
        self._context.tracing.start(screenshots=True, snapshots=True, sources=False)

    def stop_tracing(self, zip_path: str) -> None:
        self._context.tracing.stop(path=zip_path)

    def capture_screenshot(self, path: str) -> None:
        self.page.screenshot(path=path, full_page=False)

    def capture_raw_dom(self) -> str:
        return self.page.content()

    def close(self) -> None:
        self._context.close()
        self._browser.close()
        self._pw.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M2 浏览器观察与编号点击独立自测")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="无头模式运行（默认弹出可见 Chromium 窗口）",
    )
    args = parser.parse_args()

    # 独立自测：不花一分钱 API 费，先验证“观察 + 编号点击”闭环
    policy = SecurityPolicy(
        allowed_domains=("books.toscrape.com",),
        min_action_interval_sec=0.5,
    )
    env = BrowserEnv(policy=policy, headless=args.headless)
    try:
        print(env.goto("https://books.toscrape.com/").to_feedback_text())
        obs = env.observe()
        print(obs.to_prompt_text()[:1200])
        print("\n--- 对比：Playwright 原生 ARIA Snapshot 片段 ---")
        print(obs.aria_yaml[:500])

        # 找到文字为 "Science Fiction" 的元素编号并模拟点击；若不在当前视口则向下滚动一次
        target = next(
            (e for e in obs.interactive_elements if "Science Fiction" in e["text"]),
            None,
        )
        if not target:
            print("\n当前视口未看到 'Science Fiction'，向下滚动 1 屏重试...")
            print(env.scroll("down", pages=1.0).to_feedback_text())
            obs = env.observe()
            target = next(
                (e for e in obs.interactive_elements if "Science Fiction" in e["text"]),
                None,
            )

        if target:
            print(f"\n定位到目标分类: {target}")
            print(env.click(target["id"]).to_feedback_text())
            new_obs = env.observe()
            print(f"点击后页面标题: {new_obs.title} | URL: {new_obs.url}")
        else:
            print("\n未在页面上找到 'Science Fiction' 链接。")
    finally:
        env.close()
