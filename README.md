# meeting-service — 三端会议实录服务（自托管）

基于 [MOSS-Transcribe-Diarize](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize)
模型的会议/对话转写系统：**带说话人分离的转写 + 时间戳 + 可选 LLM 纪要**，
按「用户端 → 公网服务器 → 模型端」三端架构设计，用户端与模型端均无需公网 IP。

```
用户端（两种形式，均无公网IP）        公网服务器（有公网IP）                模型端（GPU，无公网IP）
┌──────────────────┐   上传录音    ┌──────────────────────┐   轮询认领   ┌──────────────────┐
│ 形式1: 网页        │ ───────────▶ │ 任务队列（SQLite）     │ ◀────────── │ worker 循环       │
│  （服务器直接挂载） │              │ 音频对象存储（磁盘）    │   下载音频   │ MOSS 0.9B 转写    │
│ 形式2: 安卓App     │ ◀─────────── │ LLM 纪要精炼（可选）   │ ──────────▶ │ +说话人分离       │
│  （后续开发）      │   拉取结果    └──────────────────────┘   上传结果    └──────────────────┘
└──────────────────┘
```

- **服务器零 AI 计算、零 torch 依赖**：1核 1G VPS 即可，只做 HTTP 中转 + 状态机 + 落盘；
- 用户端网页由服务器直接挂载在 `/`，浏览器打开即用（短录音浏览器内转 16kHz WAV；**超过 10 分钟的长录音直传原始压缩文件**，由模型端解码——浏览器整段解码 1 小时音频峰值内存超 1GB 会崩页丢录音。上传失败时页面提供「保存录音到本地」兜底）；
- 任务状态机 `pending → processing → refining → ready`，原子认领 + 租约超时回收；录音/上传为 `preparing` 合并分块后入队（v2.0）；
- LLM 纪要可选：配置任意 OpenAI 兼容接口即自动生成会议纪要，失败不影响转写。
- **超长音频自动切片**：超过 `--chunk-seconds`（默认 25 分钟）的录音在静音边界
  自动切分，逐段转写后时间戳偏移拼接；跨段说话人可选声纹对齐（装
  `resemblyzer`+`webrtcvad-wheels` 即启用，未安装时跨段说话人给全新编号，宁可
  拆开不误合并）。

## 目录结构

```
├── run_server.py        # 公网服务器入口
├── server/              # FastAPI 应用：API + 状态机 + 精炼
│   ├── app.py           #   路由（/api 用户端、/api/admin 管理端、/worker 模型端）
│   ├── db.py            #   SQLite 任务状态机（原子认领、租约）+ worker 注册表
│   ├── auth.py          #   用户 PBKDF2 密码 + worker key
│   ├── storage.py       #   音频文件落盘
│   ├── mcp.py           #   原生 MCP 端点（POST /mcp）
│   └── refine.py        #   说话人统计 + 可选 LLM 纪要 + 会议问答
├── worker/main.py       # 模型端：轮询→下载→GPU转写→心跳→上传
├── client/
│   ├── web/index.html   # 用户端形式1：网页（服务器挂载在 /）
│   ├── admin.html       # 管理控制台（挂载在 /admin，仅管理员）
│   └── android/         # 用户端形式2：安卓App（规划，见其 README）
├── deploy/              # 公网服务器一键部署（PM2 托管）
│   ├── deploy.sh        #   一键：install/update/status/logs/restart/stop
│   ├── ecosystem.config.js  # PM2 进程定义（读 env/meeting.env）
│   ├── meeting.env.example  # 配置模板（worker key、端口、LLM 等）
│   ├── server-requirements.txt  # 服务端最小依赖（无 torch）
│   └── nginx-meeting.conf.example  # HTTPS 反代示例
└── test_e2e.py          # 端到端测试（假worker，无需GPU）
```

## 部署

### 1. 公网服务器（Linux VPS）

```bash
git clone https://github.com/qzymz/meeting-service.git && cd meeting-service
npm install -g pm2                       # 未装 pm2 时先装
bash deploy/deploy.sh                    # 一键：建venv→装依赖→生成配置→PM2启动
```

首次运行会打印随机生成的 worker key（也在 `deploy/env/meeting.env`），改配置后
`bash deploy/deploy.sh restart` 生效。开机自启执行一次 `pm2 save && pm2 startup`。
HTTPS 反代示例见 `deploy/nginx-meeting.conf.example`。

**手机/平板录音必须 HTTPS**（浏览器只在安全上下文开放麦克风，明文 HTTP 下
`navigator.mediaDevices` 为 undefined）。免备案方案：DuckDNS 免费子域名 +
8443 端口 + DNS 验证签 Let's Encrypt 证书，完整步骤见
`deploy/nginx-meeting-https.example`；临时测试可用其中的 cloudflared 快速隧道。

手动前台运行（调试用）：`python run_server.py --host 0.0.0.0 --port 8000`。

### 2. 模型端（GPU 机器，无需公网 IP）

worker 需要 MOSS-Transcribe-Diarize 模型包与本仓库代码在**同一个 Python 环境**：

```bash
# 2.1 安装模型环境（一次性，约 3GB）
git clone https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git
cd MOSS-Transcribe-Diarize
uv venv .venv --python 3.12
source .venv/bin/activate                       # Windows: .venv\Scripts\activate
uv pip install -e ".[torch-runtime]" --torch-backend=auto

# 2.2 （可选）启用跨切片说话人声纹对齐
pip install resemblyzer webrtcvad-wheels

# 2.3 拉取本仓库并启动 worker（保持在同一 venv 中）
git clone https://github.com/qzymz/meeting-service.git
cd meeting-service
python -m worker.main \
    --server http://<服务器地址>:8000 \
    --worker-key <deploy.sh 打印的key> \
    --model OpenMOSS-Team/MOSS-Transcribe-Diarize
```

首次推理会从 HuggingFace 下载模型（约 1.8GB，国内可加
`HF_ENDPOINT=https://hf-mirror.com`）。之后常驻轮询即可，多 GPU 机器可起多个
worker 并行消费。

### 3. 用户端

浏览器打开 `http://<服务器地址>:8000/` → 注册 → 录音或选择音频/视频文件 →
等待「已完成」→ 查看说话人分段 / 说话人统计 / AI纪要 → 导出 SRT / JSON。
管理员登录后顶栏多一个「管理」入口；纪要可通过「分享」按钮生成**公开只读链接**（无需登录即可浏览，可随时撤销）。

### 4. 管理控制台（`/admin`，仅管理员）

**谁能进**：OAAS 委托模式下角色以平台 `user.role == "admin"` 为准；独立账号模式看 `MTD_ADMIN_USERS`
名单。管理员权限自**每次登录起 24 小时有效**（与平台 token 同寿），过期后重新登录即可——平台上把某人
降级，最迟一天后这里也失去权限。

**能做什么**：

| 区块 | 内容 |
|---|---|
| 统计卡 | 任务总数 / 各状态计数 / 最老排队时长 / worker 在线数 / 存储占用 / 用户数 / LLM 是否配置 |
| 转写 Worker | 每台 worker 的 **在线·空闲·忙碌·离线** 状态、设备与模型、正在处理的任务、累计完成/失败数。worker 处理任务期间不轮询，所以「持有有效租约」也算在线 |
| 用户 | 任务数 / 占用存储 / 最近活跃 / 管理员会话是否有效；**禁用开关**——禁用后该用户 token 在网页端、REST、MCP、skill 立即 401（关闭了"撤销 token 要手改数据库"的口子），不能禁用自己 |
| 全部会议 | 按 用户 / 状态 / 关键词 筛选所有用户的任务；点行看纪要与转写；failed 任务可**重新排队**；可删除任意任务 |

管理接口在 `/api/admin/*`，与用户 token 同一套鉴权，非管理员或会话过期一律 403。worker 注册表零协议
变更：worker 每次轮询 `/worker/claim`、心跳、上报结果时服务端顺手 upsert 一行。

## 端到端测试

```bash
pip install -r requirements.txt
python test_e2e.py          # 端到端（假worker，无需GPU）
python test_split.py        # 切片/说话人对齐单元测试（仅需 numpy）
```

启动真实服务器子进程 + 假 worker，覆盖 174 项检查：注册登录、OAAS 账号委托、上传鉴权、
原子认领、音频下载一致性、结果入库、说话人统计与改名、会议问答、内容搜索、MCP 协议、
管理控制台（角色判定、worker 注册表与忙碌推导、跨用户读写、禁用即全端 401、管理员会话过期）、
会议标题（`display_name`：AI 纪要成功后自动生成「日期 + 主题」标题；手动改名后不再被覆盖；空串回退原始文件名；旧接口兼容）、准实时录音（分块上传/worker 优先领取/滚动阶段摘要/结束后合并音频入正式队列）、
分享链接（公开只读面、撤销即 404、token 与用户凭证隔离）、
越权访问拒绝、租约超时回收、失败上报。

## 配置项（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MTD_DATA_DIR` | `data` | 数据目录（SQLite + 音频文件） |
| `MTD_WORKER_KEY` | 自动生成 | 模型端认领任务的 API key |
| `MTD_LEASE_SECONDS` | `3600` | 任务租约时长，超时未完成自动回收 |
| `MTD_MAX_UPLOAD_MB` | `500` | 单个音频上传上限 |
| `MTD_HOST` / `MTD_PORT` | `127.0.0.1` / `8000` | 监听地址（PM2 部署时用） |
| `MTD_LLM_BASE_URL` | 空 | OpenAI 兼容 API 地址，如 DeepSeek `https://api.deepseek.com/v1`、GLM `https://open.bigmodel.cn/api/paas/v4`、Qwen `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `MTD_LLM_API_KEY` | 空 | LLM API key |
| `MTD_LLM_MODEL` | 空 | 模型名，如 `deepseek-chat` / `glm-4.7` / `qwen-plus` |
| `MTD_LLM_MAX_CHARS` | `24000` | 送入 LLM 的转写文本上限（超长取头尾，中段省略） |
| `MTD_LLM_MAX_TOKENS` | `131072` | LLM 单次输出 token 上限。思考型模型（如 GLM-5.3）先消耗推理 token 再写正文，上限过低会导致正文为空并记 `llm_error` |
| `MTD_LLM_TIMEOUT` | `300` | LLM 请求超时（秒）。长转写 + 思考型模型实测约 3 分钟；超时记 `llm_error`，可 POST refine 重试 |
| `MTD_AUTH_PROXY_URL` | 空 | 账号委托端点（如 OAAS `https://www.oaas.tech/__api/auth_login_apikey`）。空 = 自有账号体系（开放注册）；填了 = 账密交平台校验、注册关闭（`/api/health` 的 `registration_open` 随之为 `false`），登录后发本服务自己的长期 token |
| `MTD_ADMIN_USERS` | 空 | **独立账号模式**下的管理员名单（逗号分隔用户名）。委托模式忽略此项——角色以平台 `user.role` 为准。管理员权限自登录起 24h 有效 |
| `MTD_LIVE_FIRST_SUMMARY_SECONDS` | `60` | 实时录音首次滚动阶段摘要延迟（秒） |
| `MTD_LIVE_SUMMARY_INTERVAL_SECONDS` | `300` | 实时录音阶段摘要刷新间隔（秒） |
| `MTD_LIVE_CHUNK_MAX_MB` | `20` | 单个实时音频分块上限 |
| `MTD_LIVE_MAX_SECONDS` | `14400` | 实时录音软上限（4 小时，可按需调整） |
| `MTD_LIVE_CLEANUP_SECONDS` | `3600` | 停止后的实时会话/分块保留清理时间 |

LLM 三项全填才生成 AI 纪要；精炼在服务端**后台异步**执行（worker 上报即返回，
任务状态短暂停留在「整理纪要中」），LLM 失败不影响转写结果返回。已完成的旧任务
不会追溯生成纪要。

worker 端参数（`python -m worker.main --help` 查看全部）：`--chunk-seconds`
（超长音频切分阈值，默认 1500 秒）、`--split-search-window`（切点在静音区
搜索的范围，默认 90 秒）、`--align-threshold`（跨片说话人声纹匹配阈值，
默认 0.72）、`--download-attempts`（下载重试次数）。

## API 概览

用户端（`Authorization: Bearer <token>`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 连通性检查 |
| POST | `/api/auth/login` | `{username, password}` → `{token, is_admin}`（OAAS 委托模式下账密由平台校验；被禁用账号 403） |
| POST | `/api/auth/register` | 独立模式注册；委托模式（`MTD_AUTH_PROXY_URL` 已设）返回 403 |
| POST | `/api/tasks?filename=x.wav&duration=6.0` | 音频二进制体 → `{task_id}` |
| GET | `/api/tasks?search=关键词` / `/api/tasks/{id}` | 任务列表（search 命中文件名 / AI 纪要内容 / 说话人名字）/ 详情（ready 时含 transcript+summary+speakers） |
| GET | `/api/tasks/{id}/audio` | 下载原始音频 |
| PATCH | `/api/tasks/{id}/speakers` | `{names: {"S01": "张帆"}}` 说话人改名（合并语义，空值清除） |
| PATCH | `/api/tasks/{id}/title` | `{title: "年终复盘会"}` 会议标题改名（最多 120 字，任意状态可改；空串清除自定义标题、回退到上传时的原始文件名）。任务详情的 `filename` 始终是展示名，`original_filename` 保留原文件名 |
| POST | `/api/tasks/{id}/refine` | 重跑 LLM 纪要（改名后带真名；llm_error 重试）。异步：refining→ready |
| POST | `/api/tasks/{id}/ask` | `{question}` → 会议问答 `{mode, answer, citations[]}`（引用带时间戳；LLM 未配置降级 `mode:"local"`） |
| POST | `/api/tasks/{id}/share` | 生成公开只读分享链接（仅 ready 任务）：`{share_token, include_transcript, views}`；重复调用只改转写开关，token 不变 |
| DELETE | `/api/tasks/{id}/share` | 撤销分享链接（已发出的链接立即 404） |
| GET | `/share/{token}`、`/api/share/{token}` | **公开无鉴权**：分享页与其数据（纪要+说话人统计+可选转写；不含音频/任务id/所属用户）；浏览计数随 GET 递增 |
| DELETE | `/api/tasks/{id}` / `/api/tasks?scope=finished|all` | 删除任务（含音频，连带撤销分享） |

模型端（`X-Worker-Key: <key>`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/worker/claim?worker_id=w1` | 原子认领一个任务（无任务返回 `{"task": null}`） |
| GET | `/worker/tasks/{id}/audio` | 下载音频 |
| POST | `/worker/tasks/{id}/heartbeat` | 续租 |
| POST | `/worker/tasks/{id}/progress` | 转写进度 `{mode, chunk, total}`（长音频分块时每完成一块上报；前端据此画进度条，完成即清空） |
| POST | `/worker/tasks/{id}/result` | `{text, segments, duration_sec, worker_meta}` |
| POST | `/worker/tasks/{id}/failure` | `{error}` |

管理端（`Authorization: Bearer <token>`，要求管理员且 24h 会话有效）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/admin/overview` | 状态计数、最老排队、存储、LLM/账号模式、worker 列表（含 busy/idle/offline 与当前任务） |
| GET | `/api/admin/users` | 全部用户：角色、管理员会话、任务数、存储、最近活跃、禁用状态 |
| POST | `/api/admin/users/{id}/disable` / `enable` | 禁用/启用（禁用 = 该用户 token 全端立即 401；不能禁用自己） |
| GET | `/api/admin/tasks?user_id=&status=&search=` / `/api/admin/tasks/{id}` | 跨用户任务列表 / 详情（含纪要、转写、owner） |
| POST | `/api/admin/tasks/{id}/requeue` | failed 任务重新排队 |
| DELETE | `/api/admin/tasks/{id}` | 删除任意用户的任务（含音频） |### MCP 端点（AI 客户端直连）

`POST /mcp` — 内置无状态 MCP 服务器（Streamable HTTP，JSON-RPC 2.0），认证同用户 token。
10 个工具：`list_tasks` / `get_task` / `get_transcript`（分页）/ `search_transcript` / `ask_meeting` / `rename_speakers` / `rename_task` / `rerun_refine` / `create_share_link` / `revoke_share_link`。

```bash
# token 从本地凭据缓存取（skill 的"配置"一节），Windows 用 expanduser 而非 $HOME
TOKEN=$(python -c "import json,os;print(json.load(open(os.path.expanduser('~/.meeting-service/auth.json')))['accounts']['<用户名>']['token'])")
claude mcp add --transport http meeting https://<部署地址>/mcp --header "Authorization: Bearer $TOKEN"
```

完整文档见 `D:\trae\组件\会议转写组件\docs\MCP接入文档.md`（或仓库内等价副本）。

### 智能体 Skill

`skill/SKILL.md` 是给 Claude 等智能体用的操作手册（凭据缓存免密 → 上传 → 轮询 → 搜索找会 → 取纪要 → 问答 → 改名 → MCP 注册全流程 curl 工作流，含 401 诊断与 Windows 注意事项）。安装：

```bash
cp -r skill/ ~/.claude/skills/meeting-service/
```

### 可嵌入组件

`D:\trae\组件\会议转写组件\` 提供单文件 Vue3 SDK（`<q-meeting-notes>` 标签接入任意系统，含 demo 与接入指南），与本服务内置网页端同源设计。

## 生产环境注意事项

- 用反向代理（Nginx/Caddy）终结 **HTTPS**，会议录音是高敏数据；
- `MTD_WORKER_KEY` 泄露等于开放所有用户录音下载，务必强随机并保密；
- 磁盘按 16kHz WAV ≈ 115MB/小时增长，规划定期清理或改对象存储直传；
- 部署在 frp 等内网穿透隧道后，隧道可能回收空闲 keep-alive 连接导致偶发断连：
  worker 轮询已内置异常重试，不受影响；脚本化访问建议加 `Connection: close` 或重试；
- 多模型端天然并行（认领原子化）；SQLite 单机足够，多服务器时再换 PostgreSQL。

## License

Apache-2.0（沿用上游 MOSS-Transcribe-Diarize）
