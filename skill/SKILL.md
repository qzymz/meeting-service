---
name: meeting-service
description: 上传会议录音并获取转写、说话人分离、AI 纪要与会议问答；支持让 AI 直接用本机麦克风录制会议。触发词：会议录音、转写、会议纪要、meeting、transcribe、上传音频、帮我录。通过 REST API 或 MCP 操作 meeting-service 服务器。
---

# meeting-service 智能体操作手册

三端会议转写系统：录音上传到服务器 → GPU worker 认领转写（说话人分离 S01/S02…）→ LLM 生成纪要。本 skill 让你（智能体）替用户完成全流程：上传、查状态、取结果、问答、给说话人改名。

## 配置（一次落盘，之后免密）

凭据缓存：`~/.meeting-service/auth.json`（权限 0600，等同一个账号的完整权限，严禁提交/外传）：

```json
{
  "accounts": {
    "shiot302": {"server": "https://www.oaas.tech/meeting", "token": "<长效token>"}
  }
}
```

**取用顺序（正常情况零密码）**：

1. **用户提到了用户名** → 直接匹配 `accounts[该用户名]`
2. **没提用户名** → 必须与用户确认，不要替用户猜账号：
   - 缓存里只有一个账号 → 报出账号名确认一句（"用 shiot302 的账号处理？"）
   - 缓存里有多个账号 → 列出全部让用户选
   - 缓存为空 → 问用户名和 OAAS 账密
3. 命中 → `GET /api/tasks` 验活：200 = 直接干活（免密达成）
4. 该用户不在缓存 / 401 失效 → 问一次该用户的 OAAS 账密 → login 换 token → 写回缓存（含新用户条目）
5. `MTDS_URL`/`MTDS_TOKEN` 环境变量优先于缓存（适合 CI/脚本场景）

**换 token（仅首次或失效时需要）**：

```bash
curl -sS -X POST "$MTDS_URL/api/auth/login" -H "Content-Type: application/json" \
  -d '{"username": "<OAAS账号>", "password": "<OAAS密码>"}'
# → {"username": "...", "token": "<长效token>"}    401"用户名或密码错误"=平台拒绝（账密在 OAAS 管理台维护）
```

平台进程不可达时登录报"账号平台（OAAS）暂时不可达"——已缓存的 token 不受影响，可继续干活。
**401 诊断**：响应`"用户名或密码错误"`= 平台真的拒绝了（账密错）；响应 `"Invalid credentials"` 且用户确信平台账密无误
→ 服务端**没开委托模式**（退化成了 meeting 自有账号库），`GET /api/health` 看 `registration_open:true` 即可确认——这是服务端配置问题
（缺 `MTD_AUTH_PROXY_URL`），不是密码错，报告用户找管理员，不要反复试密码。

## 核心工作流

### 0. AI 帮用户录音（可选，用户说"帮我录/开始录"时，两条路径先选一条）

**怎么选**：会议在这台电脑附近（现场会/这台机器在线参会）→ 路径 B；
用户要在别处录（手机/另一台电脑），或想要浏览器录音界面 → 路径 A。

**路径 A：自动打开网页端并开始录音（推荐给"在别的设备上录"的场景）**

```bash
URL="$MTDS_URL/#token=$MTDS_TOKEN&u=<用户名>&rec=1"
# Windows:  start "$URL"        macOS:  open "$URL"        Linux:  xdg-open "$URL"
```

网页端加载后自动完成：校验 hash 里的 token → 写入 localStorage → 抹掉地址栏 → **自动点下录音键开始录音**。
首次使用浏览器会弹麦克风权限，用户点一次"允许"后以后免打扰；页面会显示"已按链接参数自动开始录音"和红色计时器。
用户录完点「■ 停止」→ 浏览器自动转码上传（长录音直传）→ AI 每 15~30 秒轮询 `GET /api/tasks`，
新任务出现后自动接管后续流程（转写 → 纪要 → 问答）。
安全：URL 里带 token 且 rec=1 会自动开麦——只在用户自己设备上打开，绝不贴进群聊/工单；
打开前告知用户"即将启动浏览器并自动开始录音"。

**路径 B：AI 用本机麦克风直接录（ffmpeg）**

```bash
# ① 找麦克风（Windows / macOS / Linux 各一条）
ffmpeg -hide_banner -list_devices true -f dshow -i dummy          # Windows：看 "audio" 行的设备名
ffmpeg -hide_banner -f avfoundation -list_devices true -i dummy   # macOS
pactl list sources | grep -E "name:|description:"                 # Linux (PulseAudio)

# ② 后台开始录（mp3 为杀进程安全格式；-t 为硬上限，防忘停）
ffmpeg -hide_banner -loglevel error -f dshow \
  -i audio="<设备名>" -c:a libmp3lame -b:a 96k -t 7200 \
  "会议_$(date +%Y%m%d_%H%M).mp3"        # 后台运行（run_in_background）

# ③ 用户说"录完了/停"：停掉后台任务（TaskStop 该任务；或按 PID kill）
#    不要录 wav——被杀的 WAV 头部损坏；mp3 帧自包含，随时可停可直接转写

# ④ 直接进入下面第 1 步上传（curl 直传 mp3，无浏览器转码环节）
```

注意：线上会议想录对方声音需要系统开启"立体声混音"（Stereo Mix）或虚拟声卡，设备列表里没有就只能录到本机麦克风拾取的现场声；开录前告知用户麦克风已启用。

### 1. 上传音频/视频

```bash
# 文件名含中文/空格必须先 URL 编码，否则 curl 把原始 UTF-8 塞进请求行会被 400 拒绝
FNAME=$(python -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "会议录音.mp3")
curl -sS -X POST "$MTDS_URL/api/tasks?filename=$FNAME&duration=SEC" \
  -H "Authorization: Bearer $MTDS_TOKEN" --data-binary @FILE
# → {"task_id": N, "status": "pending", ...}
```

- 文件名带扩展名（白名单：wav/mp3/m4a/aac/ogg/opus/flac/webm/mp4/mkv/mov）
- duration 可选（秒）；不知道就不传
- 上限默认 500MB
- 响应键是 `task_id`（不是 `id`）；**curl 失败重试前先查一下列表**——网络层报错时请求可能已成功，盲目重试会产生重复任务

### 1.5 找会议（搜索）

```bash
curl -sS "$MTDS_URL/api/tasks?search=$(python -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "预算")" \
  -H "Authorization: Bearer $MTDS_TOKEN"
```

`search` 命中**文件名 + AI 纪要正文 + 说话人名字**（LIKE，不分词）；不搜转写原文——原文关键词定位用 MCP 的 `search_transcript`。
用户说"上次讨论预算的那次会议"→ 先用纪要里的词搜，拿到 task_id 再走问答。

### 2. 轮询状态

```bash
curl -sS "$MTDS_URL/api/tasks/N" -H "Authorization: Bearer $MTDS_TOKEN"
```

状态机：`pending`（排队）→ `processing`（GPU 转写）→ `refining`（LLM 纪要）→ `ready`；失败为 `failed`（`error` 字段有原因）。
**轮询节奏：每 15~30 秒查一次**。转写耗时约为音频时长的 1/5~1/2（视 GPU）；28 分钟音频实测约 11 分钟。`pending` 长时间不动 = GPU worker 不在线，向用户报告而不是死等。

### 3. 取结果（status=ready 后）

```bash
curl -sS "$MTDS_URL/api/tasks/N" -H "Authorization: Bearer $MTDS_TOKEN"
# 关键字段：
#   transcript.segments[]  {start, end, speaker: "S01", text}   转写分段
#   summary.summary_text    AI 纪要（markdown，## 会议纪要/关键决定/待办事项）
#   summary.stats.speakers  说话人统计（段数/时长/占比）
#   speakers                {S01: {name, segments, speech_sec, share}}
```

纪要推荐另存为 markdown 文件交付（如 `会议纪要-<日期>.md`），在开头附说话人统计表。转写导出 SRT/JSON 可在网页端或嵌入组件里点按钮（SRT 带改名后的说话人）。

### 4. 会议问答（带时间戳引用）

```bash
curl -sS -X POST "$MTDS_URL/api/tasks/N/ask" \
  -H "Authorization: Bearer $MTDS_TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "预算定了多少？"}'
# → {mode: "llm", answer: "…[03:15]…", citations: [{start, speaker, name, text}…], model}
```

`mode:"local"` 表示 LLM 未启用，`citations` 仍是关键词命中的原文段落。同步接口最长约 3 分钟。

### 4.5 给会议改标题

AI 纪要生成成功时，系统会自动生成 `YYYY-MM-DD 会议主题` 格式的标题。
如果标题是原始文件名（如 `录音_2026-12-22-18-15-29.webm`），也可以手动改成有意义的标题（任意状态可改，最多 120 字；空串恢复原始文件名；手动改名后会锁定，后续重跑纪要不再覆盖）：

```bash
curl -sS -X PATCH "$MTDS_URL/api/tasks/N/title"   -H "Authorization: Bearer $MTDS_TOKEN" -H "Content-Type: application/json"   -d '{"title": "年终复盘会"}'
# → {task_id, filename: "年终复盘会", display_name: "年终复盘会", original_filename: "录音_2026-12-22-18-15-29.webm"}
```

MCP 工具 `rename_task(task_id, title)` 同效。任务详情的 `filename` 从此就是标题，导出（SRT/JSON）与音频下载也用标题。

### 5. 给说话人改名（S01 → 真名）

```bash
curl -sS -X PATCH "$MTDS_URL/api/tasks/N/speakers" \
  -H "Authorization: Bearer $MTDS_TOKEN" -H "Content-Type: application/json" \
  -d '{"names": {"S01": "张帆", "S02": "李雷"}}'
```

判断谁是谁：读 `transcript.segments` 开头几段 + 每人最长的几段发言内容，结合用户提示（如"主讲人是张总"）。改名后**建议重跑纪要**（名字会进入纪要）：

```bash
curl -sS -X POST "$MTDS_URL/api/tasks/N/refine" -H "Authorization: Bearer $MTDS_TOKEN"
# 异步：状态 ready→refining→ready，之后重新取结果
```

### 6. 分享纪要（公开只读链接）

```bash
# 生成：无需登录即可浏览纪要的链接（token 即单任务凭证，不是用户 token）
curl -sS -X POST "$MTDS_URL/api/tasks/N/share" \
  -H "Authorization: Bearer $MTDS_TOKEN" -H "Content-Type: application/json" \
  -d '{"include_transcript": false}'
# → {"share_token": "...", "include_transcript": false, "views": 0}
# 公开 URL：$MTDS_URL/share/<share_token>   （含转写全文传 true；重复调用只改开关，token 不变）

# 撤销（已发出去的链接立即 404）
curl -sS -X DELETE "$MTDS_URL/api/tasks/N/share" -H "Authorization: Bearer $MTDS_TOKEN"
```

用户说"把纪要发给谁谁 / 生成个链接给大家看"→ 生成后把 URL 交给用户。注意：链接**不过期**但可随时撤销；分享面只有纪要（和可选转写），不含音频与账号信息。

## MCP 接入（可选，更顺手；token 与缓存同源）

服务器内置 MCP 端点（与 REST 同一 token、同一数据范围）。注册时**从凭据缓存取 token**（缓存是唯一权威，MCP 配置只是它的衍生品）：

```bash
# 用 os.path.expanduser 而不是 $HOME：Windows 上 Git Bash 的 $HOME 是 /c/Users/… 形式，原生 Python 打不开
TOKEN=$(python -c "import json,os;print(json.load(open(os.path.expanduser('~/.meeting-service/auth.json')))['accounts']['<用户名>']['token'])")
claude mcp add --transport http meeting "$MTDS_URL/mcp" \
  --header "Authorization: Bearer $TOKEN"
claude mcp list        # 应显示 meeting … ✔ Connected
```

**token 失效时（MCP 工具调用报 401）**：重新 login 更新缓存 → 重跑上面命令覆盖注册（`claude mcp add` 同名即覆盖），一步完成全端续期。
**账号选择同样遵守取用顺序**：用户没提用户名就先确认，不要默认拿第一个账号注册。

工具：`list_tasks(status?, search?, limit?)` / `get_task` / `get_transcript`（分页）/ `search_transcript` / `ask_meeting` / `rename_speakers` / `rename_task` / `rerun_refine` / `create_share_link` / `revoke_share_link`。
`list_tasks` 的 `search` 与 REST 同义（文件名/纪要/说话人名），**MCP 面不传音频**——上传走 REST 第 1 步。
典型链路：`list_tasks(search="预算")` → `get_task` → 需要原文时 `get_transcript`/`search_transcript` → `ask_meeting`。

## Windows 注意

- 控制台是 GBK：Python 直接 `print` 中文会乱码或抛 `UnicodeEncodeError`，用 `python -X utf8 -c "…"`，或把结果写 UTF-8 文件再 `cat`
- 给 Python 传路径用 `C:\Users\…` 或 `os.path.expanduser('~')`，不要传 Git Bash 的 `/c/Users/…`
- 中文文件名走 URL 必须先 `urllib.parse.quote`（第 1 步已有），原始 UTF-8 进请求行会被服务器 400 拒绝

## 已知行为

- 超长音频自动按静音边界分块转写；worker 未装 resemblyzer 时跨块说话人不合并（S03/S04 可能与 S01 是同一人）
- 单块转写有 token 上限，约 24 分钟以上音频中间可能缺几分钟（分段列表时间戳不连续可辨识）
- LLM 纪要失败不影响转写（`summary.llm_error` 记原因），可 POST refine 重试
- 所有操作仅限 token 所属用户的任务，403 = 越权或 token 失效（用 OAAS 账密重新登录换新 token）
- 登录 401"用户名或密码错误"来自 OAAS 平台：账号密码在平台管理台维护；平台进程不可达时登录报"账号平台（OAAS）暂时不可达"

## 任务失败处理

- `failed` + error 含 "download"/"timeout"：网络抖动。重新排队是 worker-key 端点（`POST /worker/tasks/{id}/requeue`），智能体一般没有 key，网页端也没有重排队按钮——**最省事是重新上传**；audio 文件本地没留就告诉用户重传
- 长期 `pending`：指向的后端没有在线 GPU worker（本机/演示后端常见），报告用户而不是死等；生产 `https://www.oaas.tech/meeting` 挂着 Mac Studio worker，正常 1 分钟内进入 processing
