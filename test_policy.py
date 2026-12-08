# test_policy.py
from policy import PolicyViolation, SecurityPolicy
from browser_env import BrowserEnv


def assert_blocked(name: str, fn):
    try:
        fn()
    except PolicyViolation as e:
        print(f"[PASS - 已拦截] {name} -> {e}")
    else:
        raise AssertionError(f"[FAIL - 漏放行!] {name}")


if __name__ == "__main__":
    policy = SecurityPolicy(allowed_domains=("books.toscrape.com",))

    # 1. 越权域名 & SSRF 攻击测试
    assert_blocked("越权跳转外站", lambda: policy.validate_url("https://evil.example.com"))
    assert_blocked("SSRF 探测本机", lambda: policy.validate_url("https://127.0.0.1:8080/admin"))
    assert_blocked("非加密协议", lambda: policy.validate_url("file:///etc/passwd"))

    # 2. 敏感路径 & 高危控件点击测试
    assert_blocked("进入登录路径", lambda: policy.validate_url("https://books.toscrape.com/login"))
    assert_blocked(
        "点击登录按钮",
        lambda: policy.validate_click({"tag": "button", "text": "Sign in to Account", "href": ""}),
    )
    assert_blocked(
        "触碰密码输入框",
        lambda: policy.validate_click({"tag": "input", "input_type": "password", "text": ""}),
    )

    # 3. 真实浏览器层测试：白名单放行 + 网络层拦死 JS 暗跳外站
    env = BrowserEnv(policy=policy, headless=True)
    try:
        print(env.goto("https://books.toscrape.com/").to_feedback_text())
        # 模拟网页里恶意 JS 强行把页面重定向去外站
        try:
            env.page.evaluate("window.location.href = 'https://example.com'")
            env.page.wait_for_timeout(1500)
        except Exception:
            pass
        print("恶意 JS 重定向后当前 URL:", env.page.url)
        assert "example.com" not in env.page.url and (
            "books.toscrape.com" in env.page.url
            or env.page.url.startswith("chrome-error://")
        )
        print("[PASS - 网络层兜底成功] 恶意站外跳转未能逃逸！")
    finally:
        env.close()
