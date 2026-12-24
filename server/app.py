"""Public server: client API, worker API, and the web client."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import auth
from .db import Database, FAILED, PENDING, PROCESSING, READY, REFINING, utcnow
from .mcp import register_mcp
from .refine import (
    _llm_live_summary,
    answer_question,
    llm_configured,
    refine,
    speaker_stats,
)
from .storage import ALLOWED_AUDIO_EXTS, Storage

LOGGER = logging.getLogger("meeting-service")

CLIENT_INDEX = Path(__file__).resolve().parent.parent / "client" / "web" / "index.html"
ADMIN_INDEX = Path(__file__).resolve().parent.parent / "client" / "admin.html"
SHARE_INDEX = Path(__file__).resolve().parent.parent / "client" / "share.html"

# Admin sessions must be refreshed by a fresh login at most this often (the OAAS
# platform's own tokens live 24h, so a demotion there expires here within a day).
ADMIN_SESSION_HOURS = 24
# A worker counts as online if it polled within this window. Busy workers do not
# poll (single-threaded loop) and only heartbeat every lease/3, so holding a live
# lease on a processing task also counts as online — see _workers_view().
WORKER_ONLINE_SEC = 60


class Settings:
    def __init__(self) -> None:
        self.data_dir = Path(os.environ.get("MTD_DATA_DIR", "data")).resolve()
        self.worker_key = os.environ.get("MTD_WORKER_KEY", "").strip()
        self.lease_seconds = int(os.environ.get("MTD_LEASE_SECONDS", "3600"))
        self.max_upload_bytes = int(os.environ.get("MTD_MAX_UPLOAD_MB", "500")) * 1024 * 1024
        self.worker_key_file = self.data_dir / ".worker_key"
        # OAAS 账户委托：设为平台登录端点（如 http://127.0.0.1:3003/__api/auth_login_apikey）
        # 后，账密一律由平台校验（PostgreSQL users + bcrypt），本服务不再接受注册。
        self.auth_proxy_url = os.environ.get("MTD_AUTH_PROXY_URL", "").strip()
        # 独立账号模式下的管理员名单（逗号分隔用户名）；委托模式下角色以平台为准，此项忽略。
        self.admin_users = {
            u.strip() for u in os.environ.get("MTD_ADMIN_USERS", "").split(",") if u.strip()
        }
        # 实时录音/滚动摘要（v2.0）
        self.live_first_summary_seconds = int(os.environ.get("MTD_LIVE_FIRST_SUMMARY_SECONDS", "60"))
        self.live_summary_interval_seconds = int(
            os.environ.get("MTD_LIVE_SUMMARY_INTERVAL_SECONDS", "300")
        )
        self.live_chunk_max_bytes = int(os.environ.get("MTD_LIVE_CHUNK_MAX_MB", "20")) * 1024 * 1024
        self.live_max_seconds = int(os.environ.get("MTD_LIVE_MAX_SECONDS", "14400"))
        self.live_cleanup_seconds = int(os.environ.get("MTD_LIVE_CLEANUP_SECONDS", "3600"))


class RegisterBody(BaseModel):
    username: str
    password: str


class ResultBody(BaseModel):
    text: str
    segments: list[dict]
    duration_sec: float | None = None
    worker_meta: dict | None = None


class FailureBody(BaseModel):
    error: str


class ProgressBody(BaseModel):
    # {"mode": "chunked"|"single", "chunk": 已完成的块数, "total": 总块数,
    #  "chunks_done": n, "generated_tokens": n, ...} —— worker 每完成一块上报一次
    chunk: int | None = None
    total: int | None = None
    mode: str | None = None
    generated_tokens: int | None = None
    elapsed_sec: float | None = None


class SpeakerNamesBody(BaseModel):
    names: dict[str, str]


class TaskTitleBody(BaseModel):
    # 会议标题：提供即改名；空串清除自定义标题（回退到上传时的原始文件名）
    title: str = ""


class AskBody(BaseModel):
    question: str


class ShareBody(BaseModel):
    include_transcript: bool = False


class LiveSessionBody(BaseModel):
    filename: str


class LiveStopBody(BaseModel):
    final_task_id: int | None = None


class LiveChunkResultBody(BaseModel):
    segments: list[dict]
    transcript_json: dict | None = None
    worker_meta: dict | None = None


class LiveChunkFailureBody(BaseModel):
    error: str


def create_app() -> FastAPI:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if not settings.worker_key:
        # Generate once and persist so restarts keep existing workers valid.
        if settings.worker_key_file.exists():
            settings.worker_key = settings.worker_key_file.read_text().strip()
        else:
            settings.worker_key = auth.new_worker_key()
            settings.worker_key_file.write_text(settings.worker_key)

    db = Database(settings.data_dir / "app.db")
    storage = Storage(settings.data_dir)
    print(f"[meeting-service] data dir: {settings.data_dir}")
    print(f"[meeting-service] worker key: {settings.worker_key}")

    app = FastAPI(title="meeting-service", docs_url="/api/docs")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_mcp(app, db)

    # ----------------------------------------------------------- helpers

    def current_user(request: Request) -> dict:
        header = request.headers.get("authorization", "")
        if not header.startswith("Bearer "):
            raise HTTPException(401, "Missing bearer token")
        row = db.get_user_by_token(header[7:].strip())
        if row is None:
            raise HTTPException(401, "Invalid token")
        return {"id": row["id"], "username": row["username"], "is_admin": _is_admin(row)}

    def require_admin(user: dict = Depends(current_user)) -> dict:
        if not user["is_admin"]:
            raise HTTPException(403, "需要管理员权限（管理员会话过期时请重新登录）")
        return user

    def _is_admin(row) -> bool:
        """Admin = platform/local role is admin AND the login that proved it is
        younger than ADMIN_SESSION_HOURS."""
        if (row["role"] or "") != "admin" or not row["admin_until"]:
            return False
        return row["admin_until"] > utcnow()

    def _admin_until(role: str) -> str | None:
        if role != "admin":
            return None
        return (datetime.now(timezone.utc) + timedelta(hours=ADMIN_SESSION_HOURS)).isoformat()

    def require_worker(x_worker_key: str = Header(default="")) -> None:
        if not settings.worker_key or x_worker_key != settings.worker_key:
            raise HTTPException(401, "Invalid worker key")

    def task_or_404(task_id: int) -> dict:
        row = db.get_task(task_id)
        if row is None:
            raise HTTPException(404, "Task not found")
        return dict(row)

    def _platform_login(username: str, password: str) -> tuple[bool, str, str, str]:
        """Delegate the credential check to the OAAS platform. Passwords are
        never stored here — they live only for the lifetime of this call.
        Returns (ok, canonical_username, error, role)."""
        import requests

        try:
            resp = requests.post(
                settings.auth_proxy_url,
                json={"username": username, "password": password},
                timeout=8,
            )
            data = resp.json()
        except (requests.RequestException, ValueError):
            return False, "", "账号平台（OAAS）暂时不可达，请稍后再试", ""
        if resp.status_code == 200 and data.get("success"):
            user = data.get("user") or {}
            name = str(user.get("username") or username).strip()
            if name:
                return True, name, "", str(user.get("role") or "user")
        return False, "", str(data.get("error") or "用户名或密码错误"), ""

    def task_to_json(row: dict, include_result: bool = True) -> dict:
        payload = {
            "id": row["id"],
            "status": row["status"],
            "filename": row.get("display_name") or row["original_filename"],
            "display_name": row.get("display_name") or "",
            "original_filename": row["original_filename"],
            "size_bytes": row["size_bytes"],
            "duration_sec": row["duration_sec"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "attempts": row["attempts"],
            "error": row["error"],
        }
        names = json.loads(row.get("speaker_names") or "{}")
        payload["speaker_names"] = names
        # 转写进度（仅 processing 任务有；worker 每完成一个分块上报一次）
        prog = json.loads(row.get("progress_json") or "null") if row.get("progress_json") else None
        if row["status"] == "processing":
            payload["progress"] = prog or {"mode": "single", "chunk": 0, "total": 1}
        if include_result and row["status"] == "ready":
            segments = json.loads(row["segments_json"] or "[]")
            payload["transcript"] = {
                "text": row["transcript_text"],
                "segments": segments,
            }
            payload["summary"] = json.loads(row["summary_json"] or "null")
            payload["speakers"] = {
                s["speaker"]: s for s in speaker_stats(segments, names)["speakers"]
            }
            # 分享状态（owner 视角：token 可见，用于拼公开链接）
            share = db.get_share_by_task(row["id"])
            if share is not None:
                payload["share"] = {
                    "active": True,
                    "token": share["token"],
                    "include_transcript": bool(share["include_transcript"]),
                    "views": share["views"],
                }
            else:
                payload["share"] = {"active": False}
        return payload

    # ----------------------------------------------------------- web client

    @app.get("/")
    def index():
        return FileResponse(CLIENT_INDEX)

    @app.get("/admin")
    def admin_page():
        # 管理控制台（单文件）；接口在 /api/admin/*，全部要求管理员会话
        return FileResponse(ADMIN_INDEX)

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "service": "meeting-service",
            # 委托模式下注册关闭，前端据此隐藏注册入口
            "registration_open": not settings.auth_proxy_url,
        }

    # ----------------------------------------------------------- auth API

    @app.post("/api/auth/register")
    def register(body: RegisterBody):
        if settings.auth_proxy_url:
            raise HTTPException(403, "注册已关闭：请使用 OAAS 平台账号登录")
        if len(body.username) < 2 or len(body.password) < 6:
            raise HTTPException(400, "username >= 2 chars, password >= 6 chars")
        if db.get_user_by_username(body.username) is not None:
            raise HTTPException(409, "Username already exists")
        token = auth.new_token()
        uid = db.create_user(body.username, auth.hash_password(body.password), token)
        role = "admin" if body.username in settings.admin_users else "user"
        db.set_login_role(uid, role, _admin_until(role))
        return {"username": body.username, "token": token, "is_admin": role == "admin"}

    @app.post("/api/auth/login")
    def login(body: RegisterBody):
        if settings.auth_proxy_url:
            # OAAS 委托模式：账密交平台校验；本地只按 username 维护身份记录（无密码），
            # token 首次登录即固定 —— 已配好的 MCP/组件代理不因重新登录而失效。
            ok, name, err, role = _platform_login(body.username, body.password)
            if not ok:
                raise HTTPException(401, err)
            row = db.get_user_by_username(name)
            if row is None:
                db.create_user(name, "", auth.new_token())
                row = db.get_user_by_username(name)
        else:
            row = db.get_user_by_username(body.username)
            if row is None or not auth.verify_password(body.password, row["password_hash"]):
                raise HTTPException(401, "Invalid credentials")
            role = "admin" if row["username"] in settings.admin_users else "user"
        if row["disabled"]:
            raise HTTPException(403, "账号已被管理员禁用")
        # 每次登录刷新角色与管理员会话有效期（平台上降级 → 下次登录即生效，
        # 且管理员权限最迟 24h 后自然过期，需要重新登录验证身份）
        db.set_login_role(row["id"], role, _admin_until(role))
        return {"username": row["username"], "token": row["token"], "is_admin": role == "admin"}

    # ----------------------------------------------------------- client API

    @app.post("/api/tasks")
    async def upload_audio(
        request: Request,
        filename: str = Query(..., description="original file name"),
        duration: float | None = Query(None, description="audio duration in seconds"),
        user: dict = Depends(current_user),
    ):
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(400, f"Unsupported file type '{ext}'")
        task_id = db.create_task(user["id"], filename, ext, 0, duration)
        path = storage.audio_path(task_id, ext)
        size = 0
        with open(path, "wb") as fh:
            async for chunk in request.stream():
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    fh.close()
                    path.unlink(missing_ok=True)
                    raise HTTPException(413, "Audio too large")
                fh.write(chunk)
        if size == 0:
            path.unlink(missing_ok=True)
            raise HTTPException(400, "Empty upload")
        db.update_size(task_id, size)
        return {"task_id": task_id, "status": PENDING, "size_bytes": size}

    @app.get("/api/tasks")
    def list_my_tasks(
        search: str | None = Query(None, description="按关键词过滤：匹配文件名 / AI 纪要内容 / 说话人名字"),
        user: dict = Depends(current_user),
    ):
        return {"tasks": [task_to_json(dict(r), include_result=False) for r in db.list_tasks(user["id"], search=search)]}

    @app.delete("/api/tasks/{task_id}")
    def delete_my_task(task_id: int, user: dict = Depends(current_user)):
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        if not db.delete_task(task_id, user["id"]):
            raise HTTPException(404, "Task not found")
        storage.audio_path(row["id"], row["audio_ext"]).unlink(missing_ok=True)
        return {"deleted": task_id}

    @app.delete("/api/tasks")
    def delete_bulk(scope: str = Query("finished", pattern="^(finished|all)$"), user: dict = Depends(current_user)):
        rows = db.list_tasks(user["id"], limit=100000)
        if scope == "finished":
            rows = [r for r in rows if r["status"] in ("ready", "failed")]
            deleted = db.delete_finished(user["id"])
        else:
            deleted = db.delete_all(user["id"])
        for r in rows:
            storage.audio_path(r["id"], r["audio_ext"]).unlink(missing_ok=True)
        return {"deleted": deleted}

    @app.get("/api/tasks/{task_id}")
    def get_my_task(task_id: int, user: dict = Depends(current_user)):
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        return task_to_json(row)

    @app.get("/api/tasks/{task_id}/audio")
    def get_my_audio(task_id: int, user: dict = Depends(current_user)):
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        path = storage.audio_path(row["id"], row["audio_ext"])
        if not path.exists():
            raise HTTPException(404, "Audio missing")
        # 改过标题的任务：下载文件名用「标题+原扩展名」，否则保持上传时的原始文件名
        dl_name = (row["display_name"] + row["audio_ext"]) if row.get("display_name") else row["original_filename"]
        return FileResponse(path, media_type="application/octet-stream", filename=dl_name)

    @app.patch("/api/tasks/{task_id}/speakers")
    def rename_speakers(task_id: int, body: SpeakerNamesBody, user: dict = Depends(current_user)):
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        segments = json.loads(row["segments_json"] or "[]")
        known = {seg.get("speaker", "?") for seg in segments}
        unknown = [k for k in body.names if k not in known]
        if unknown:
            raise HTTPException(400, f"Unknown speakers: {unknown} (task has {sorted(known)})")
        # merge semantics: provided keys update, empty values clear
        merged = json.loads(row.get("speaker_names") or "{}")
        for k, v in body.names.items():
            v = v.strip()[:40]
            if v:
                merged[k] = v
            else:
                merged.pop(k, None)
        if not db.set_speaker_names(task_id, merged):
            raise HTTPException(404, "Task not found")
        return {"task_id": task_id, "speaker_names": merged}

    @app.patch("/api/tasks/{task_id}/title")
    def rename_task(task_id: int, body: TaskTitleBody, user: dict = Depends(current_user)):
        """自定义会议标题（空串 = 清除标题，回退到上传时的原始文件名）。"""
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        name = body.title.strip()
        if len(name) > 120:
            raise HTTPException(400, "标题过长（最多 120 字）")
        if not db.set_display_name(task_id, name):
            raise HTTPException(404, "Task not found")
        updated = db.get_task(task_id)
        return {"task_id": task_id, "filename": updated["display_name"] or updated["original_filename"],
                "display_name": updated["display_name"] or "", "original_filename": updated["original_filename"]}

    @app.post("/api/tasks/{task_id}/refine")
    def rerun_refine(task_id: int, user: dict = Depends(current_user)):
        """Re-run LLM minutes on the stored transcript (e.g. after renaming
        speakers, or to retry a task whose first LLM call failed)."""
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        if row["status"] != "ready" or not row["transcript_text"]:
            raise HTTPException(409, f"Task in status '{row['status']}', only ready tasks can be refined")
        if not db.mark_refining(task_id):  # status guard doubles as a reentry lock
            raise HTTPException(409, "Refine already running")

        segments = json.loads(row["segments_json"] or "[]")
        names = json.loads(row.get("speaker_names") or "{}")

        def _finish():
            try:
                summary = refine(row["transcript_text"], segments, names)
            except Exception as exc:
                summary = {"stats": None, "summary_text": None, "llm_model": None, "llm_error": str(exc)}
            db.mark_ready(task_id, summary)

        threading.Thread(target=_finish, daemon=True, name=f"refine2-{task_id}").start()
        return {"status": REFINING}

    @app.post("/api/tasks/{task_id}/ask")
    def ask_my_task(task_id: int, body: AskBody, user: dict = Depends(current_user)):
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        if row["status"] != "ready":
            raise HTTPException(409, f"Task in status '{row['status']}', ask needs a ready task")
        question = body.question.strip()
        if not question:
            raise HTTPException(400, "Empty question")
        segments = json.loads(row["segments_json"] or "[]")
        names = json.loads(row.get("speaker_names") or "{}")
        return answer_question(question, segments, names)

    # --------------------------------------------------------- share links
    @app.post("/api/tasks/{task_id}/share")
    def create_share(task_id: int, body: ShareBody, user: dict = Depends(current_user)):
        """One public, read-only link to this task's minutes (per task).
        Re-POSTing flips the transcript toggle; the token stays so already
        shared copies keep working until revoked."""
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        if row["status"] != "ready":
            raise HTTPException(409, f"Task in status '{row['status']}', only ready tasks can be shared")
        existing = db.get_share_by_task(task_id)
        token = existing["token"] if existing else auth.new_token()
        share = db.upsert_share(task_id, token, body.include_transcript)
        return {"share_token": share["token"], "include_transcript": bool(share["include_transcript"]),
                "views": share["views"]}

    @app.delete("/api/tasks/{task_id}/share")
    def revoke_share(task_id: int, user: dict = Depends(current_user)):
        row = task_or_404(task_id)
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your task")
        if not db.delete_share(task_id):
            raise HTTPException(404, "No active share link")
        return {"revoked": task_id}

    @app.get("/share/{token}")
    def share_page(token: str):
        # 公开只读页（无鉴权）：token 本身就是单任务能力凭证
        return FileResponse(SHARE_INDEX)

    @app.get("/api/share/{token}")
    def share_payload(token: str):
        share = db.get_share_by_token(token)
        if share is None:
            raise HTTPException(404, "链接不存在或已被撤销")
        row = db.get_task(share["task_id"])
        # refining 时保留已有纪要（重跑纪要期间分享页不该 404）
        if row is None or row["status"] not in (READY, REFINING):
            raise HTTPException(404, "链接不存在或已被撤销")
        db.bump_share_views(share["task_id"])
        names = json.loads(row["speaker_names"] or "{}")
        segments = json.loads(row["segments_json"] or "[]")
        payload = {
            "filename": row["display_name"] or row["original_filename"],
            "duration_sec": row["duration_sec"],
            "created_at": row["created_at"],
            "speaker_names": names,
            "speakers": {s["speaker"]: s for s in speaker_stats(segments, names)["speakers"]},
            "summary": json.loads(row["summary_json"] or "null"),
            "views": share["views"] + 1,
            "include_transcript": bool(share["include_transcript"]),
        }
        # 注意：不含 owner、task id、音频——分享面只暴露纪要与（可选的）转写
        if share["include_transcript"]:
            payload["transcript"] = {"segments": segments}
        return payload

    # ---------------------------------------------------- live recording (v2.0)

    def _live_or_404(session_id: int, user: dict) -> dict:
        row = db.get_live_session(session_id)
        if row is None:
            raise HTTPException(404, "Live session not found")
        if row["user_id"] != user["id"]:
            raise HTTPException(403, "Not your live session")
        return dict(row)

    def _live_to_json(row: dict) -> dict:
        chunks = db.list_live_chunks(row["id"], limit=10000)
        segments = db.get_live_segments_range(row["id"])
        return {
            "id": row["id"],
            "status": row["status"],
            "filename": row["original_filename"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "ended_at": row["ended_at"],
            "chunk_count": row["chunk_count"],
            "audio_bytes": row["audio_bytes"],
            "transcript_version": row["transcript_version"],
            "summary": {
                "text": row["summary_text"],
                "version": row["summary_version"],
                "through_chunk": row["summary_through_chunk"],
                "updated_at": row["summary_updated_at"],
                "error": row["summary_error"],
                "model": row["summary_model"],
                "next_at": row["summary_next_at"],
                "in_progress": bool(row["summary_in_progress"]),
            },
            "chunks": [
                {
                    "seq": c["seq"],
                    "status": c["status"],
                    "started_sec": c["started_sec"],
                    "duration_sec": c["duration_sec"],
                    "error": c["error"],
                }
                for c in chunks
            ],
            "segments": [
                {
                    "start": s["start_sec"],
                    "end": s["end_sec"],
                    "speaker": s["speaker"],
                    "text": s["text"],
                    "chunk_seq": s["chunk_seq"],
                }
                for s in segments
            ],
            "final_task_id": row["final_task_id"],
        }

    def _next_live_summary_at(session: dict) -> str:
        base = datetime.now(timezone.utc)
        if session.get("summary_version", 0) == 0:
            delay = settings.live_first_summary_seconds
        else:
            delay = settings.live_summary_interval_seconds
        return (base + timedelta(seconds=max(1, delay))).isoformat()

    @app.post("/api/live/sessions")
    def create_live_session(body: LiveSessionBody, user: dict = Depends(current_user)):
        filename = body.filename.strip()
        if not filename:
            raise HTTPException(400, "Empty filename")
        first_at = (datetime.now(timezone.utc) + timedelta(seconds=settings.live_first_summary_seconds)).isoformat()
        session_id = db.create_live_session(user["id"], filename, first_at)
        return {"session_id": session_id, "status": "recording", "next_summary_at": first_at}

    @app.get("/api/live/sessions/{session_id}")
    def get_live_session(session_id: int, user: dict = Depends(current_user)):
        row = _live_or_404(session_id, user)
        return _live_to_json(row)

    @app.post("/api/live/sessions/{session_id}/chunks")
    async def upload_live_chunk(
        session_id: int,
        request: Request,
        seq: int = Query(..., ge=1),
        started_sec: float = Query(0),
        duration_sec: float | None = Query(None),
        user: dict = Depends(current_user),
    ):
        row = _live_or_404(session_id, user)
        if row["status"] != "recording":
            raise HTTPException(409, f"Live session is '{row['status']}', only recording accepts chunks")
        if duration_sec is not None and duration_sec > settings.live_max_seconds:
            raise HTTPException(400, "录音时长超过上限")
        path = storage.live_chunk_path(session_id, seq)
        part = path.with_name(path.name + ".part")
        size = 0
        with open(part, "wb") as fh:
            async for chunk in request.stream():
                size += len(chunk)
                if size > settings.live_chunk_max_bytes:
                    fh.close()
                    part.unlink(missing_ok=True)
                    raise HTTPException(413, "Live audio chunk too large")
                fh.write(chunk)
        if size == 0:
            part.unlink(missing_ok=True)
            raise HTTPException(400, "Empty chunk")
        part.replace(path)
        chunk = db.add_live_chunk(session_id, seq, started_sec, duration_sec, size, str(path))
        return {"session_id": session_id, "seq": seq, "status": chunk["status"], "size_bytes": size}

    @app.post("/api/live/sessions/{session_id}/stop")
    def stop_live_session(session_id: int, body: LiveStopBody, user: dict = Depends(current_user)):
        row = _live_or_404(session_id, user)
        if row["status"] == "stopped":
            return {"session_id": session_id, "status": "stopped", "final_task_id": row["final_task_id"]}
        db.stop_live_session(session_id, body.final_task_id)
        return {"session_id": session_id, "status": "stopped", "final_task_id": body.final_task_id}

    @app.post("/api/live/sessions/{session_id}/finalize")
    def finalize_live_session(session_id: int, user: dict = Depends(current_user)):
        """Merge uploaded 16k WAV chunks into one task and enter the normal
        pending -> processing -> refining -> ready pipeline."""
        row = _live_or_404(session_id, user)
        if row["status"] == "stopped" and row["final_task_id"]:
            return {"session_id": session_id, "task_id": row["final_task_id"]}
        db.stop_live_session(session_id)
        chunks = [c for c in db.get_live_chunks(session_id) if c["status"] != "cancelled"]
        filename = row["original_filename"]
        if not filename.lower().endswith(".wav"):
            filename = Path(filename).stem + ".wav"
        task_id = db.create_task(user["id"], filename, ".wav", 0, None, status="preparing")
        dest = storage.audio_path(task_id, ".wav")
        duration = storage.merge_live_audio([Path(c["audio_path"]) for c in chunks], dest)
        if duration is None:
            db.delete_task(task_id, user["id"])
            raise HTTPException(400, "没有可合并的录音分块")
        size = dest.stat().st_size
        db.finish_preparing_task(task_id, size, duration)
        db.set_live_final_task(session_id, task_id)
        return {"session_id": session_id, "task_id": task_id, "duration_sec": duration}

    @app.delete("/api/live/sessions/{session_id}")
    def delete_live_session(session_id: int, user: dict = Depends(current_user)):
        _live_or_404(session_id, user)
        db.delete_live_session(session_id)
        for c in db.get_live_chunks(session_id):
            Path(c["audio_path"]).unlink(missing_ok=True)
        return {"deleted": session_id}

    # ----------------------------------------------------------- live worker API

    @app.post("/worker/live/claim")
    def claim_live_chunk(worker_id: str = Query("worker-1"), _: None = Depends(require_worker)):
        db.touch_worker(worker_id)
        row = db.claim_live_chunk(worker_id, settings.lease_seconds)
        if row is None:
            return JSONResponse({"chunk": None})
        return {
            "chunk": {
                "id": row["id"],
                "session_id": row["session_id"],
                "seq": row["seq"],
                "started_sec": row["started_sec"],
                "duration_sec": row["duration_sec"],
                "audio_bytes": row["audio_bytes"],
                "attempts": row["attempts"],
                "download_url": f"/worker/live/chunks/{row['id']}/audio",
            }
        }

    @app.get("/worker/live/chunks/{chunk_id}/audio")
    def download_live_chunk(chunk_id: int, _: None = Depends(require_worker)):
        row = db.get_live_chunk(chunk_id)
        if row is None:
            raise HTTPException(404, "Live chunk not found")
        path = Path(row["audio_path"])
        if not path.exists():
            raise HTTPException(404, "Audio missing")
        return FileResponse(path, media_type="application/octet-stream", filename=path.name)

    @app.post("/worker/live/chunks/{chunk_id}/result")
    def submit_live_chunk_result(chunk_id: int, body: LiveChunkResultBody, _: None = Depends(require_worker)):
        row = db.get_live_chunk(chunk_id)
        if row is None:
            raise HTTPException(404, "Live chunk not found")
        if not db.store_live_chunk_result(chunk_id, body.segments, body.transcript_json, body.worker_meta):
            raise HTTPException(409, "Live chunk is not processing")
        return {"ok": True, "session_id": row["session_id"], "seq": row["seq"]}

    @app.post("/worker/live/chunks/{chunk_id}/failure")
    def submit_live_chunk_failure(chunk_id: int, body: LiveChunkFailureBody, _: None = Depends(require_worker)):
        if not db.fail_live_chunk(chunk_id, body.error):
            raise HTTPException(409, "Live chunk is not processing")
        return {"ok": True}

    def _live_summary_loop() -> None:
        """One background thread = the rolling-summary queue. It waits for the
        per-session checkpoint, calls the LLM with previous summary + new
        transcript, and discards stale versions after a session ended."""
        while True:
            try:
                session = db.claim_due_live_summary()
                if session is None:
                    time.sleep(0.5)
                    continue
                session_id = session["id"]
                through = db.latest_live_chunk_seq(session_id)
                if through <= session["summary_through_chunk"] or not llm_configured():
                    retry = min(10, max(1, settings.live_summary_interval_seconds))
                    nxt = (datetime.now(timezone.utc) + timedelta(seconds=retry)).isoformat()
                    db.finish_live_summary(
                        session_id, version=session["summary_version"], through_chunk=through,
                        next_at=nxt, clear_error=False,
                    )
                    continue
                new_segments = [
                    dict(r) for r in db.get_live_segments_range(
                        session_id, after_chunk_seq=session["summary_through_chunk"]
                    )
                ]
                if not new_segments:
                    retry = min(10, max(1, settings.live_summary_interval_seconds))
                    nxt = (datetime.now(timezone.utc) + timedelta(seconds=retry)).isoformat()
                    db.finish_live_summary(
                        session_id, version=session["summary_version"], through_chunk=through,
                        next_at=nxt, clear_error=False,
                    )
                    continue
                version = int(session["transcript_version"] or 0)
                try:
                    summary_text = _llm_live_summary(new_segments, session["summary_text"])
                    nxt = (datetime.now(timezone.utc) + timedelta(seconds=max(1, settings.live_summary_interval_seconds))).isoformat()
                    latest = db.get_live_session(session_id)
                    if latest is None or latest["status"] != "recording":
                        continue
                    db.finish_live_summary(
                        session_id, version=version, through_chunk=through,
                        next_at=nxt, summary_text=summary_text,
                        model=os.environ.get("MTD_LLM_MODEL"),
                    )
                except Exception as exc:
                    nxt = (datetime.now(timezone.utc) + timedelta(seconds=max(1, settings.live_summary_interval_seconds))).isoformat()
                    db.finish_live_summary(
                        session_id, version=session["summary_version"], through_chunk=through,
                        next_at=nxt, error=str(exc),
                    )
            except Exception:
                LOGGER.exception("live summary loop failed")
                time.sleep(2)

    def _live_cleanup_loop() -> None:
        while True:
            try:
                time.sleep(60)
                db.cleanup_live_sessions(settings.live_cleanup_seconds)
                cutoff = time.time() - settings.live_cleanup_seconds
                for p in storage.live_chunk_dir.glob("*.wav*"):
                    try:
                        if p.stat().st_mtime < cutoff:
                            p.unlink(missing_ok=True)
                    except OSError:
                        pass
            except Exception:
                LOGGER.exception("live cleanup loop failed")

    threading.Thread(target=_live_summary_loop, daemon=True, name="live-summary-queue").start()
    threading.Thread(target=_live_cleanup_loop, daemon=True, name="live-cleanup").start()

    # ----------------------------------------------------------- worker API

    @app.post("/worker/claim")
    def claim_task(worker_id: str = Query("worker-1"), _: None = Depends(require_worker)):
        # Every poll registers the worker, even when the queue is empty — this is
        # what the admin console reads to tell "idle" from "offline".
        db.touch_worker(worker_id)
        row = db.claim_task(worker_id, settings.lease_seconds)
        if row is None:
            return JSONResponse({"task": None})
        task = dict(row)
        return {
            "task": {
                "id": task["id"],
                "filename": task["original_filename"],
                "audio_ext": task["audio_ext"],
                "size_bytes": task["size_bytes"],
                "duration_sec": task["duration_sec"],
                "attempts": task["attempts"],
                "download_url": f"/worker/tasks/{task['id']}/audio",
            }
        }

    @app.get("/worker/tasks/{task_id}/audio")
    def download_audio(task_id: int, _: None = Depends(require_worker)):
        row = task_or_404(task_id)
        path = storage.audio_path(row["id"], row["audio_ext"])
        if not path.exists():
            raise HTTPException(404, "Audio missing")
        return FileResponse(path, media_type="application/octet-stream", filename=row["original_filename"])

    @app.post("/worker/tasks/{task_id}/heartbeat")
    def heartbeat(task_id: int, worker_id: str = Query("worker-1"), _: None = Depends(require_worker)):
        if not db.renew_lease(task_id, worker_id, settings.lease_seconds):
            raise HTTPException(409, "Task not claimable by this worker")
        db.touch_worker(worker_id)
        return {"ok": True}

    @app.post("/worker/tasks/{task_id}/progress")
    def report_progress(task_id: int, body: ProgressBody, _: None = Depends(require_worker)):
        """Worker reports chunk-level progress (chunked long audio) so the web
        client can show a real progress bar instead of an indeterminate spinner."""
        row = task_or_404(task_id)
        if row["status"] != PROCESSING:
            raise HTTPException(409, f"Task in status '{row['status']}', expected '{PROCESSING}'")
        prog = {k: v for k, v in body.model_dump().items() if v is not None}
        if not db.set_progress(task_id, prog):
            raise HTTPException(409, "Task not processing")
        return {"ok": True}

    @app.post("/worker/tasks/{task_id}/result")
    def submit_result(task_id: int, body: ResultBody, _: None = Depends(require_worker)):
        row = task_or_404(task_id)
        if row["status"] != PROCESSING:
            raise HTTPException(409, f"Task in status '{row['status']}', expected '{PROCESSING}'")
        if not db.store_result(task_id, body.text, body.segments, body.duration_sec, body.worker_meta):
            raise HTTPException(409, "Failed to store result")
        db.finish_worker(row["claimed_by"] or "", True, body.worker_meta)

        # LLM refinement runs in the background so the worker's HTTP call
        # returns immediately — slow LLMs must not look like failed uploads.
        def _finish():
            try:
                names = json.loads(row.get("speaker_names") or "{}")
                summary = refine(body.text, body.segments, names)
            except Exception as exc:  # transcript is already safe; never lose it
                summary = {"stats": None, "summary_text": None, "llm_model": None, "llm_error": str(exc)}
            db.mark_ready(task_id, summary)

        threading.Thread(target=_finish, daemon=True, name=f"refine-{task_id}").start()
        return {"status": REFINING}

    @app.post("/worker/tasks/{task_id}/failure")
    def submit_failure(task_id: int, body: FailureBody, _: None = Depends(require_worker)):
        row = task_or_404(task_id)
        if not db.mark_failed(task_id, body.error):
            raise HTTPException(409, "Task already finished")
        db.finish_worker(row["claimed_by"] or "", False, None)
        return {"status": "failed"}

    @app.post("/worker/tasks/{task_id}/requeue")
    def requeue_failed(task_id: int, _: None = Depends(require_worker)):
        """Put a failed task back into the queue (audio is kept on the server)."""
        if not db.requeue(task_id):
            row = task_or_404(task_id)
            raise HTTPException(409, f"Task in status '{row['status']}', only failed tasks can be requeued")
        return {"status": PENDING}

    # ----------------------------------------------------------- admin API
    def _workers_view() -> list[dict]:
        """Server-side worker liveness. Workers poll every ~10s when idle but go
        silent while transcribing (heartbeats only every lease/3), so a worker is
        online if it polled recently OR still holds a live lease on a task."""
        now_iso = utcnow()
        now = datetime.now(timezone.utc)
        busy: dict[str, list[dict]] = {}
        for r in db.list_all_tasks(status=PROCESSING, limit=1000):
            if (r["lease_until"] or "") > now_iso and r["claimed_by"]:
                busy.setdefault(r["claimed_by"], []).append(
                    {"id": r["id"], "filename": r["display_name"] or r["original_filename"], "owner": r["owner"], "lease_until": r["lease_until"]}
                )
        out = []
        for w in db.list_workers():
            seen = (now - datetime.fromisoformat(w["last_seen"])).total_seconds()
            tasks = busy.get(w["worker_id"], [])
            status = "busy" if tasks else ("idle" if seen <= WORKER_ONLINE_SEC else "offline")
            meta = json.loads(w["meta_json"]) if w["meta_json"] else {}
            out.append(
                {
                    "worker_id": w["worker_id"],
                    "status": status,
                    "online": status != "offline",
                    "current": tasks[0] if tasks else None,
                    "last_seen_sec": round(seen),
                    "first_seen": w["first_seen"],
                    "device": meta.get("device"),
                    "model": meta.get("model"),
                    "tasks_done": w["tasks_done"],
                    "tasks_failed": w["tasks_failed"],
                }
            )
        return out

    @app.get("/api/admin/overview")
    def admin_overview(_: dict = Depends(require_admin)):
        counts = db.count_by_status()
        workers = _workers_view()
        return {
            "tasks_total": sum(counts.values()),
            "by_status": {s: counts.get(s, 0) for s in (PENDING, PROCESSING, REFINING, READY, FAILED)},
            "oldest_pending_sec": db.oldest_pending_age(),
            "storage_bytes": db.storage_bytes(),
            "llm_configured": llm_configured(),
            "auth_mode": "oaas" if settings.auth_proxy_url else "local",
            "lease_seconds": settings.lease_seconds,
            "max_upload_mb": settings.max_upload_bytes // (1024 * 1024),
            "users_total": len(db.list_users_admin()),
            "workers_total": len(workers),
            "workers_online": sum(1 for w in workers if w["online"]),
            "workers": workers,
        }

    @app.get("/api/admin/users")
    def admin_users(_: dict = Depends(require_admin)):
        return {"users": [dict(r) for r in db.list_users_admin()]}

    @app.post("/api/admin/users/{user_id}/{action}")
    def admin_user_action(user_id: int, action: str, admin: dict = Depends(require_admin)):
        if action not in ("disable", "enable"):
            raise HTTPException(404, "unknown action")
        if action == "disable" and user_id == admin["id"]:
            raise HTTPException(400, "不能禁用自己")
        if db.get_user(user_id) is None:
            raise HTTPException(404, "User not found")
        db.set_disabled(user_id, action == "disable")
        return {"id": user_id, "disabled": action == "disable"}

    @app.get("/api/admin/tasks")
    def admin_tasks(
        user_id: int | None = None,
        status: str | None = None,
        search: str | None = Query(None, description="文件名 / 纪要 / 说话人 / 用户名"),
        _: dict = Depends(require_admin),
    ):
        rows = db.list_all_tasks(user_id=user_id, status=status or None, search=(search or "").strip() or None, limit=300)
        return {"tasks": [{**task_to_json(dict(r), include_result=False), "owner": r["owner"]} for r in rows]}

    @app.get("/api/admin/tasks/{task_id}")
    def admin_task_detail(task_id: int, _: dict = Depends(require_admin)):
        row = task_or_404(task_id)
        owner = db.get_user(row["user_id"])
        return {**task_to_json(row, include_result=True), "owner": owner["username"] if owner else "?"}

    @app.delete("/api/admin/tasks/{task_id}")
    def admin_delete_task(task_id: int, _: dict = Depends(require_admin)):
        row = task_or_404(task_id)
        db.delete_task_any(task_id)
        storage.audio_path(row["id"], row["audio_ext"]).unlink(missing_ok=True)
        return {"deleted": task_id}

    @app.post("/api/admin/tasks/{task_id}/requeue")
    def admin_requeue_task(task_id: int, _: dict = Depends(require_admin)):
        """Failed task back to the queue (audio is kept); the worker-only twin
        needs X-Worker-Key, which the console does not have."""
        if not db.requeue(task_id):
            raise HTTPException(409, f"Task in status '{task_or_404(task_id)['status']}', only failed tasks can be requeued")
        return {"status": PENDING}

    return app


app = create_app()
