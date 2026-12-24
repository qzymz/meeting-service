# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

三端会议转写系统的「公网服务器」部分（FastAPI + SQLite 任务队列）：用户端上传录音 → 服务器入队 → GPU 模型端（worker）轮询认领并转写 → 服务器可选 LLM 生成纪要。用户端与模型端都无需公网 IP，只做出站连接。

核心约束：**服务器端零 AI 计算、零 torch 依赖**（1核1G VPS 可跑）。torch / transformers / MOSS 模型包只存在于 worker 所在的 GPU 机器，`worker/main.py` 通过 try-import 在缺少模型包时直接退出并提示安装方法。

## 常用命令

```bash
# 安装依赖（服务端开发/测试）
pip install -r requirements.txt        # fastapi + uvicorn + requests + numpy + soundfile

# 前台跑服务器（调试）
python run_server.py --host 0.0.0.0 --port 8000 [--data-dir data] [--worker-key <key>]

# 端到端测试（唯一测试入口，非 pytest；真实服务器子进程 + 假 worker，无需 GPU）
python test_e2e.py                     # 端口 8912，数据目录用临时目录，含说话人改名/问答/搜索/OAAS 委托/MCP/管理控制台/分享链接/转写进度/标题改名/自动标题/准实时录音 共 174 项 check

# 模型端 worker（GPU 机器，需先在同一 venv 安装 MOSS-Transcribe-Diarize）
python -m worker.main --server http://<host>:8000 --worker-key <key> [--once]

# 生产部署（Linux VPS，PM2 托管）
bash deploy/deploy.sh                  # 首次：建 venv → 生成 env/meeting.env → PM2 启动
bash deploy/deploy.sh status|logs|restart|stop|update
```

无 lint/format 配置。代码风格：Python 3.10+（用 `X | None` 语法）、stdlib 优先（认证、JSON、SQLite 均无额外依赖）、模块级 docstring 说明职责。

## 架构

### 准实时录音（v2.0）

- 网页/组件录音不再整段录完后上传，而是 AudioContext PCM 每约 20 秒生成独立 16k WAV 分块，`POST /api/live/sessions` 建会话、`POST /api/live/sessions/{id}/chunks` 幂等上传；浏览器内存不随时长增长，旧 2 小时硬上限改为可配置软上限。
- `live_sessions` / `live_chunks` / `live_segments` 表；worker 先 `POST /worker/live/claim` 领取直播分块，逐块识别并追加 `live_segments`，跨块复用声纹对齐；普通上传队列保留为后备。
- 阶段摘要由单后台线程按「首次 1 分钟、之后每 5 分钟」领取（`MTD_LIVE_FIRST_SUMMARY_SECONDS` / `MTD_LIVE_SUMMARY_INTERVAL_SECONDS`），把上一版摘要 + 新增转写交给 `refine._llm_live_summary`；版本/时间戳防旧结果覆盖；结束录音 `POST /api/live/sessions/{id}/finalize` 合并 WAV 分块到真实任务，正式转写和最终纪要仍走原 `pending → processing → refining → ready` 流程。

### 任务状态机（server/db.py，唯一真相源）

```
pending --claim--> processing --result--> refining --refine()--> ready
   ^                    |                                        |
   +--- lease 超时回收 --+          pending/processing --failure--> failed
```

- 认领是单条 `UPDATE ... WHERE id = (SELECT ... LIMIT 1) RETURNING` 原子 SQL，同时把租约过期的 processing 任务捞回重派（`attempts + 1`），死掉的 worker 不会卡死队列。
- `Database` 是单连接 + `threading.Lock` + WAL；FastAPI 线程池并发访问都过这把锁。跨机部署时才需要换 PostgreSQL。
- 状态流转全部由 server 端点驱动（claim / result / failure），worker 只发 HTTP，不直接碰数据库语义。

### server/app.py 的关键点

- **模块底部 `app = create_app()`**：import 时即读环境变量建库，测试/部署靠子进程 env 传配置（PM2 经 `deploy/ecosystem.config.js` 读 `deploy/env/meeting.env`）。
- worker key 逻辑：`MTD_WORKER_KEY` 为空时自动生成并持久化到 `<data_dir>/.worker_key`，重启不变。
- 鉴权：用户端 `Authorization: Bearer <token>`（token 存 users 表，登录不改 token；**OAAS 委托模式**下账密由 `MTD_AUTH_PROXY_URL` 指向的平台登录端点校验，本地 users 表退化为无密码身份记录、注册关闭、`/api/health` 暴露 `registration_open`）；模型端 `X-Worker-Key` 单 key（泄露 = 可下载所有用户录音）。
- 上传是流式写盘 + 边写边查大小上限（`MTD_MAX_UPLOAD_MB`），超限即删；音频落盘路径为 `data/audio/{task_id}{ext}`——用 task_id 而非原始文件名，天然无路径穿越；扩展名白名单在 `server/storage.py::ALLOWED_AUDIO_EXTS`。
- **refine 异步跑在后台线程**（`server/refine.py`）：worker POST result 后立即返回 `refining`，LLM 纪要在 `threading.Thread` 中执行、`mark_ready` 收尾（`server/app.py` 的 `_finish`）；说话人统计纯本地；LLM 纪要走 OpenAI 兼容接口（`MTD_LLM_*` 三项 env 全填才启用），失败只记 `llm_error` 不影响转写。LLM 请求 timeout 默认 300s（`refine.py::_llm_chat`，环境变量 `MTD_LLM_TIMEOUT` 可调）。
- 搜索：`GET /api/tasks?search=` 在 db.list_tasks 做 SQLite LIKE（命中 original_filename / summary_json / speaker_names，即文件名+纪要+说话人；不搜转写原文——原文检索走 MCP 的 search_transcript）。
- 越权防护：所有 `/api/tasks*` 端点都比对 `row["user_id"] != user["id"]` → 403。
- **会议标题**（v1.5/v1.6）：`tasks.display_name` 列（`_migrate` 轻量 ALTER）存会议标题，空 = 沿用 `original_filename`。AI 纪要成功后自动生成 `YYYY-MM-DD 主题` 标题并写入 `display_name`（`tasks.auto_title=1` 表示仍可自动更新）；用户通过 `PATCH /api/tasks/{id}/title` 或 MCP `rename_task` 手动改名后 `auto_title=0`，重跑纪要不再覆盖；空值清除标题并回退原始文件名。`task_to_json` 的 `filename` = display_name or original_filename，另返回 `original_filename`；列表/管理端搜索与 MCP 均同步。导出文件名与音频下载文件名也跟着标题走。
- **说话人命名**（v1.1）：`tasks.speaker_names` 列存 `{"S01":"张帆"}` JSON（db.py `_migrate` 做轻量 ALTER 迁移）；`PATCH /api/tasks/{id}/speakers` 合并语义（空值清除，key 必须在 segments 中出现过）；`POST /api/tasks/{id}/refine` 重跑纪要（`mark_refining` 的状态守卫兼作重入锁），改名后由用户手动触发带真名重生成。
- **会议问答**（v1.1）：`POST /api/tasks/{id}/ask` → `refine.answer_question()`——中文 2-gram 关键词选段（±1 邻居、12k 字符上限）+ LLM 答案带 [mm:ss] 引用；LLM 未配置/失败降级 `mode:"local"` 返回命中段落。
- **MCP**（v1.1）：`server/mcp.py` 手写无状态 JSON-RPC（Streamable HTTP 子集，零新依赖）挂 `POST /mcp`；认证复用用户 Bearer token（数据范围=该用户）；7 工具见 `server/mcp.py::build_tools`。e2e 全链路在 test_e2e.py `[mcp]` 段。
- **管理控制台**（v1.2，`client/admin.html` 挂 `/admin`，接口 `/api/admin/*`）：`require_admin` = `users.role=='admin'` **且** `users.admin_until` 未过期（登录时写入 now+24h，`app.py::ADMIN_SESSION_HOURS`——对齐 OAAS 平台 token 寿命，平台降级最迟一天后生效）。角色来源：委托模式解析平台响应 `user.role`；独立模式看 `MTD_ADMIN_USERS` 名单。`users.disabled=1` 让 `get_user_by_token` 查不到 → 所有面（REST/web/MCP/skill）同一个 choke-point 立即 401。**worker 注册表**（`workers` 表）零协议变更：`/worker/claim` 每次轮询、心跳、result/failure 都 `touch_worker`/`finish_worker`；在线判定 = 60s 内轮询过 **或** 持有未过期租约的 processing 任务（worker 单线程，处理期间不轮询、心跳间隔 lease/3）。
- **分享链接**（v1.3）：`shares` 表（一任务一链接）；`POST /api/tasks/{id}/share` 生成/改开关（token 不变）、DELETE 撤销；公开面 `GET /share/{token}`（share.html）+ `GET /api/share/{token}`（无鉴权，只暴露纪要+说话人统计+可选转写，无音频/任务id/owner；views 计数）。任务删除连带清理 shares。MCP 有 `create_share_link`/`revoke_share_link` 两工具。
- 智能体资产：`skill/SKILL.md`（curl 工作流手册，复制到 ~/.claude/skills/ 即用）；可嵌入 Vue3 组件在 `D:\trae\组件\会议转写组件\`（与本网页端同源设计，改动 UI 时两边同步）。

### worker/main.py（GPU 端）

- 只做出站 HTTP：轮询 claim → 下载音频到 `work_dir` → MOSS 推理 → POST result → 删本地文件；失败走 `/failure` 上报。
- 心跳在独立线程，每 `lease_seconds/3` 续租一次，与主流程解耦。
- `max_new_tokens` 默认按音频时长自动：`clamp(duration × 18, 2048, 65536)`。
- 模型懒加载（首个任务才 load），多 GPU 机器起多个 worker 进程即可并行消费（claim 原子性保证不重）。

### client/

- `client/web/index.html`：单文件网页用户端，由服务器挂在 `/` 直接返回（无前端构建步骤）。短录音（≤10 分钟）浏览器转 16kHz WAV 再上传；长录音直传原始压缩文件（worker 端 PyAV 解码）——浏览器整段解码 1 小时音频峰值内存 >1GB 会崩页且录音全丢，这是 `CONVERT_MAX_SEC` 门槛存在的原因；上传失败有「保存录音到本地」救援按钮。转码/直传逻辑与 `D:\trae\组件\会议转写组件\qmtg-vue.js` 为同源副本，改一处需同步另一处。
- `client/admin.html`：管理控制台单文件（登录卡 + 统计卡 + worker 表 + 用户表 + 全任务表 + 详情抽屉），复用 index.html 的 `mtd_token`/`mtd_theme` localStorage 键；登录走 `/api/auth/login`，响应 `is_admin` 为 false 直接拒绝。
- `client/android/`：仅有 README，安卓端是规划。

## 环境变量（MTD_ 前缀）

关键项：`MTD_DATA_DIR`（SQLite + 音频都在这）、`MTD_WORKER_KEY`、`MTD_LEASE_SECONDS`（默认 3600）、`MTD_MAX_UPLOAD_MB`（默认 500）、`MTD_HOST/PORT`、`MTD_LLM_BASE_URL / MTD_LLM_API_KEY / MTD_LLM_MODEL`、`MTD_AUTH_PROXY_URL`（委托模式开关）、`MTD_ADMIN_USERS`（独立模式管理员名单）。完整表见 README.md。
