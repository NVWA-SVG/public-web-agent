# recorder.py
from datetime import datetime
import html
import json
from pathlib import Path
from typing import Any


class RunRecorder:
    """Browser Agent 飞行黑匣子：同步留存截图、双份 DOM、动作日志与可视化复盘页"""

    def __init__(self, base_dir: str = "runs"):
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = Path(base_dir) / run_id
        self.steps_dir = self.run_dir / "steps"
        self.steps_dir.mkdir(parents=True, exist_ok=True)

        self.trace_file = self.run_dir / "trace.jsonl"
        self.playwright_trace_zip = self.run_dir / "playwright_trace.zip"
        self._records: list[dict[str, Any]] = []

    def capture_step_artifacts(
        self,
        step: int,
        env,
        obs_prompt_text: str,
    ) -> dict[str, str]:
        """在模型决策前定格当前页面现场：截图 + 原始 HTML + 喂给模型的脱水观测"""
        tag = f"step_{step:02d}"
        png_rel = f"steps/{tag}.png"
        html_rel = f"steps/{tag}_raw.html"
        obs_rel = f"steps/{tag}_obs.txt"

        try:
            env.capture_screenshot(str(self.run_dir / png_rel))
        except Exception:
            png_rel = ""

        try:
            raw_html = env.capture_raw_dom()
            (self.run_dir / html_rel).write_text(raw_html, encoding="utf-8")
        except Exception:
            html_rel = ""

        (self.run_dir / obs_rel).write_text(obs_prompt_text, encoding="utf-8")
        return {
            "screenshot": png_rel,
            "raw_html": html_rel,
            "obs_txt": obs_rel,
        }

    def log_step(
        self,
        step: int,
        url: str,
        fingerprint: str,
        decision: dict[str, Any],
        feedback: str,
        state_changed: bool,
        policy_blocked: bool,
        duration_ms: int,
        artifacts: dict[str, str],
        llm_ms: int | None = None,
        action_ms: int | None = None,
    ) -> None:
        record = {
            "step": step,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "url": url,
            "fingerprint": fingerprint,
            "decision": decision,
            "feedback": feedback,
            "state_changed": state_changed,
            "policy_blocked": policy_blocked,
            "duration_ms": duration_ms,
            "llm_ms": llm_ms,
            "action_ms": action_ms,
            "artifacts": artifacts,
        }
        self._records.append(record)
        with self.trace_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def save_digest_and_replay(
        self,
        goal: str,
        status: str,
        digest_dict: dict[str, Any] | None,
        digest_markdown: str,
    ) -> Path:
        if digest_dict is not None:
            (self.run_dir / "digest.json").write_text(
                json.dumps(digest_dict, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        (self.run_dir / "digest.md").write_text(digest_markdown, encoding="utf-8")

        replay_path = self.run_dir / "replay.html"
        replay_path.write_text(
            self._build_replay_html(goal, status, digest_markdown),
            encoding="utf-8",
        )
        return replay_path

    def _build_replay_html(self, goal: str, status: str, digest_md: str) -> str:
        cards = []
        for r in self._records:
            art = r["artifacts"]
            img_tag = (
                f'<img src="{html.escape(art["screenshot"])}" '
                f'style="max-width:520px;border:1px solid #ddd;border-radius:6px;" />'
                if art.get("screenshot")
                else "<em>无截图</em>"
            )
            links = []
            if art.get("obs_txt"):
                links.append(
                    f'<a href="{html.escape(art["obs_txt"])}" target="_blank">查看脱水观测</a>'
                )
            if art.get("raw_html"):
                links.append(
                    f'<a href="{html.escape(art["raw_html"])}" target="_blank">查看原始DOM</a>'
                )

            action_name = r["decision"].get("action")
            if r["policy_blocked"]:
                badge = '<span style="color:#b91c1c;font-weight:bold;">[安全拦截]</span>'
            elif action_name == "finish":
                badge = '<span style="color:#2563eb;font-weight:bold;">[任务完成]</span>'
            elif r["state_changed"]:
                badge = '<span style="color:#15803d;">[页面已变化]</span>'
            else:
                badge = '<span style="color:#b45309;">[页面无变化]</span>'

            timing_parts = [f"{r['duration_ms']} ms"]
            if r.get("llm_ms") is not None:
                timing_parts.append(f"llm={r['llm_ms']} ms")
            if r.get("action_ms") is not None:
                timing_parts.append(f"action={r['action_ms']} ms")
            timing_parts.append(f"fp={html.escape(r['fingerprint'])}")
            timing_str = " | ".join(timing_parts)

            decision_str = html.escape(
                json.dumps(r["decision"], ensure_ascii=False, indent=2)
            )
            cards.append(
                f"""
                <div style="border:1px solid #e5e7eb;border-radius:8px;padding:14px;margin:14px 0;background:#fff;">
                  <h3>Step {r['step']} {badge} <small style="color:#666;">({timing_str})</small></h3>
                  <p><strong>URL:</strong> {html.escape(r['url'])} &nbsp;|&nbsp; {' / '.join(links)}</p>
                  <div style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start;">
                    <div>{img_tag}</div>
                    <div style="flex:1;min-width:280px;">
                      <strong>模型决策：</strong>
                      <pre style="background:#f8fafc;padding:10px;border-radius:6px;overflow:auto;">{decision_str}</pre>
                      <strong>执行反馈：</strong>
                      <p style="background:#f1f5f9;padding:8px;border-radius:6px;">{html.escape(r['feedback'])}</p>
                    </div>
                  </div>
                </div>
                """
            )

        return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Agent Replay - {html.escape(self.run_dir.name)}</title></head>
<body style="font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;background:#f9fafb;color:#111;">
  <h1>PublicWebDigestAgent 执行复盘</h1>
  <p><strong>任务目标：</strong>{html.escape(goal)} &nbsp;|&nbsp; <strong>结束状态：</strong>{html.escape(status)}</p>
  <h2>最终摘要产出</h2>
  <pre style="background:#ecfdf5;border:1px solid #a7f3d0;padding:14px;border-radius:8px;white-space:pre-wrap;">{html.escape(digest_md)}</pre>
  <h2>分步轨迹（共 {len(self._records)} 步）</h2>
  {''.join(cards)}
</body></html>"""
