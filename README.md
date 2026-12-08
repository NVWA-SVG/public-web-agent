# PublicWebDigestAgent（Stage 6：Browser And Computer-Use Agents）

本项目严格按照分享对话中的 **Stage 6 路线 1（原生 Playwright + 大模型闭环，M1–M5 全量实现）** 搭建，目标是一个**只操作公开网页、提取信息并生成带来源结构化摘要**的 Browser Agent。

## 一、项目结构

```text
public_web_agent/
├── policy.py           # M3: 安全护栏（域名白名单、反 SSRF、禁登录、robots.txt、限速）
├── resilience.py       # M4: 抗脆弱组件（ActionResult 结构化回执、页面指纹、重试、LoopDetector）
├── browser_env.py      # M2+M3+M4+M5: 浏览器观察、data-agent-id 接地、网络拦截、弹窗清障与留痕钩子
├── recorder.py         # M5: 飞行黑匣子（每步截图、双份 DOM、trace.jsonl、replay.html）
├── agent.py            # M5: 最终交付成品（PublicWebDigestAgent 闭环 + 结构化摘要）
├── m2_loop.py          # M2: 最小 observe -> think -> act 教学版闭环（已接入 M3/M4 防护）
├── test_policy.py      # M3: 红队验收测试（6 类拦截 + 网络层 JS 跳转拦截）
├── test_resilience.py  # M4: 混沌故障打靶测试（4 类前端异常场景）
├── requirements.txt    # 依赖列表（playwright, openai, pydantic）
└── .env.example        # 模型 API 环境变量示例
```

## 二、环境准备（Windows PowerShell）

本机全局 Python 3.12 已安装 `playwright`、`openai` 和 `pydantic`。`browser_env.py` 会优先使用 Playwright 内置 Chromium；若尚未下载内置内核，则自动回退调用本机已安装的 Chrome / Edge（仍然使用全新无痕隔离上下文，不读取个人 Cookie 或登录态）。

进入项目目录后即可直接运行下方命令：

```powershell
cd c:\Users\yixing\Desktop\JavaScript\public_web_agent
```

> 若后续在其他电脑或独立环境部署，可执行：
> ```powershell
> pip install -r requirements.txt
> playwright install chromium
> ```

## 三、按里程碑顺序分步运行与验收

### Step 1（M2，免 API Key）：验证网页观察与编号点击

```powershell
python browser_env.py
```

- 会弹出一个无痕 Chromium 窗口并打开 `https://books.toscrape.com/`；
- 终端会对比打印 **脱水可交互元素清单** 与 **Playwright 原生 ARIA Snapshot**；
- 自动定位并点击 `Science Fiction` 分类链接（若不想弹出窗口，可加 `--headless`）。

### Step 2（M3，免 API Key）：运行安全护栏红队测试

```powershell
python test_policy.py
```

- 验收标准：输出 **6 个 `[PASS - 已拦截]`**（越权外站、SSRF `127.0.0.1`、`file://`、`/login`、登录按钮、密码输入框）以及最后的 **`[PASS - 网络层兜底成功]`**。

### Step 3（M4，免 API Key）：运行抗脆弱混沌测试

```powershell
python test_resilience.py
```

- 验收标准：本地构造原生 `alert` 弹窗、全屏遮罩 `add_locator_handler`、SPA 重绘丢失 `data-agent-id`、假按钮死循环 4 类场景，输出 **`全部 4 个 M4 混沌测试通过！`**。

### Step 4（M5，使用 DeepSeek 多模态模型）：运行完整摘要 Agent

脚本已自动读取系统环境变量中的 `DEEPSEEK_API_KEY`（默认连接 `https://api.deepseek.com`，使用支持看图的 `deepseek-flash` 模型，并默认开启多模态截图传输）：

```powershell
python agent.py
```

- 默认同时把当前视口截图 `step_XX.png` 与脱水元素清单一起发给 `deepseek-flash`；如需关闭看图仅用纯文本，可加 `--no-vision`。
- 默认会弹出可见浏览器窗口方便观察每步点击；如需静默运行可加 `--headless`。
- 支持通过 `--url` 和 `--goal` 指定任意公开网页，例如实战采集 `Agent-Learning-Hub`：
  ```powershell
  python agent.py --url "https://github.com/datawhalechina/Agent-Learning-Hub" --goal "浏览仓库主页并向下滚动查看学习路线，总结核心定位、主要阶段和 Stage 6 内容。"
  ```
- 如果想先看最简版闭环，也可以直接运行 `python m2_loop.py`。
- 如需临时切换模型或改用 OpenAI，可设置 `$env:DEEPSEEK_MODEL` 或 `$env:OPENAI_API_KEY`。

### Step 5：双视图专业复盘

`agent.py` 跑完后，会在 `runs/run_YYYYMMDD_HHMMSS/` 下生成完整取证产物：

1. **高层可视化轨迹复盘**：直接用浏览器双击打开终端输出的 `runs/run_.../replay.html`，查看每一步截图、脱水观测、原始 DOM、模型决策与 `digest.md`。
2. **底层毫秒级 Trace 回放**：在终端执行：

```powershell
playwright show-trace runs/run_你的时间戳/playwright_trace.zip
```
