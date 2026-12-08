# test_resilience.py
from policy import SecurityPolicy
from browser_env import BrowserEnv
from resilience import LoopDetector


if __name__ == "__main__":
    policy = SecurityPolicy(allowed_domains=("books.toscrape.com",), min_action_interval_sec=0.1)
    env = BrowserEnv(policy=policy, headless=True)
    try:
        # 场景 1：验证原生 alert 弹窗不会卡死进程
        env.page.set_content("""
          <button id="b1" onclick="alert('烦人的弹窗'); document.getElementById('out').innerText='OK'">点我触发弹窗</button>
          <div id="out">INIT</div>
        """)
        obs = env.observe()
        res1 = env.click(obs.interactive_elements[0]["id"])
        print("[场景1 原生弹窗]", res1.to_feedback_text())
        assert res1.ok and res1.state_changed

        # 场景 2：验证全屏 Cookie 遮罩层挡住目标按钮时，add_locator_handler 自动清障后点中目标
        env.page.set_content("""
          <div id="mask" style="position:fixed;inset:0;background:rgba(0,0,0,0.6);z-index:999;">
            <button aria-label="Close" onclick="document.getElementById('mask').remove()">关闭</button>
          </div>
          <button id="target" onclick="document.getElementById('res').innerText='UNLOCKED'">查看摘要</button>
          <div id="res">LOCKED</div>
        """)
        obs = env.observe()
        target = next(e for e in obs.interactive_elements if "查看摘要" in e["text"])
        res2 = env.click(target["id"])
        print("[场景2 遮罩自动清障]", res2.to_feedback_text())
        assert res2.ok and res2.state_changed

        # 场景 3：验证 SPA 局部重绘抹掉 data-agent-id 后，二级唯一语义回退精准救回
        env.page.set_content("""
          <button onclick="document.getElementById('s').innerText='RECOVERED'">展开全文</button>
          <div id="s">FOLDED</div>
        """)
        obs = env.observe()
        btn_id = obs.interactive_elements[0]["id"]
        # 模拟 React 重绘：手动把刚刚打上的 data-agent-id 删掉
        env.page.evaluate("() => document.querySelector('button').removeAttribute('data-agent-id')")
        res3 = env.click(btn_id)
        print("[场景3 SPA重绘回退]", res3.to_feedback_text())
        assert res3.ok and res3.state_changed

        # 场景 4：验证“点了但页面毫无变化”的静默失败与死循环检测
        env.page.set_content("<button onclick='void(0)'>假按钮</button>")
        obs = env.observe()
        fake_id = obs.interactive_elements[0]["id"]
        detector = LoopDetector(max_repeat=2)
        fp = env._current_fingerprint()
        res4 = env.click(fake_id)
        print("[场景4 静默无变化]", res4.to_feedback_text())
        assert res4.ok and (not res4.state_changed)
        assert detector.check_and_record(f"click:{fake_id}", fp) is None
        warn = detector.check_and_record(f"click:{fake_id}", fp)
        print("[场景4 死循环拦截]", warn)
        assert warn is not None

        print("\n全部 4 个 M4 混沌测试通过！")
    finally:
        env.close()
