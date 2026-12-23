"""Native MCP (Model Context Protocol) endpoint, mounted at POST /mcp.

Streamable-HTTP transport in its stateless form: every request is answered
with a single ``application/json`` JSON-RPC response — no sessions, no SSE
stream (both are optional per the 2025-06-18 spec, and Claude Code / Claude
Desktop / Cursor work fine against this shape; the sibling project Qknora
uses the same single-endpoint pattern).

Auth is the same bearer token as the REST API, so an MCP client sees exactly
its own user's tasks — no extra keys to manage.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "meeting-service", "version": "1.1.0"}

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602


class ToolError(Exception):
    """Raised inside a tool implementation → tools/call result with isError."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


# --------------------------------------------------------------------- tools

Tool = dict[str, Any]  # {"name", "description", "inputSchema", "handler"}


def _owned_task(db, user_id: int, task_id: int) -> dict:
    row = db.get_task(task_id)
    if row is None:
        raise ToolError(f"task {task_id} not found")
    row = dict(row)
    if row["user_id"] != user_id:
        raise ToolError(f"task {task_id} not found")  # do not leak other users' ids
    return row


def _names_of(row: dict) -> dict[str, str]:
    return json.loads(row.get("speaker_names") or "{}")


def _fmt_ts(sec: float) -> str:
    s = int(sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def build_tools(db) -> list[Tool]:
    def list_tasks(user_id: int, args: dict) -> str:
        status = args.get("status")
        search = args.get("search")
        limit = min(int(args.get("limit", 20)), 100)
        rows = db.list_tasks(user_id, limit=100000, search=search)
        items = []
        for r in rows:
            if status and r["status"] != status:
                continue
            items.append(
                {
                    "id": r["id"],
                    "status": r["status"],
                    "filename": r["display_name"] or r["original_filename"],
                    "duration_sec": r["duration_sec"],
                    "created_at": r["created_at"][:19].replace("T", " "),
                }
            )
            if len(items) >= limit:
                break
        return json.dumps({"count": len(items), "tasks": items}, ensure_ascii=False)

    def get_task(user_id: int, args: dict) -> str:
        row = _owned_task(db, user_id, int(args["task_id"]))
        out = {
            "id": row["id"],
            "status": row["status"],
            "filename": row["display_name"] or row["original_filename"],
            "duration_sec": row["duration_sec"],
            "size_bytes": row["size_bytes"],
            "created_at": row["created_at"],
            "speaker_names": _names_of(row),
            "error": row["error"],
        }
        if row["status"] == "ready":
            summary = json.loads(row["summary_json"] or "null")
            if summary:
                out["summary_text"] = summary.get("summary_text")
                out["llm_error"] = summary.get("llm_error")
            segments = json.loads(row["segments_json"] or "[]")
            names = out["speaker_names"]
            out["speakers"] = [
                {**s, "name": names.get(s["speaker"], "")}
                for s in _speaker_stats(segments, names)
            ]
            out["transcript_chars"] = len(row["transcript_text"] or "")
        return json.dumps(out, ensure_ascii=False)

    def get_transcript(user_id: int, args: dict) -> str:
        row = _owned_task(db, user_id, int(args["task_id"]))
        segments = json.loads(row["segments_json"] or "[]")
        offset = max(0, int(args.get("offset", 0)))
        limit = min(int(args.get("limit", 200)), 1000)
        names = _names_of(row)
        window = segments[offset : offset + limit]
        lines = [
            {
                "start": _fmt_ts(s.get("start", 0)),
                "speaker": s.get("speaker", "?"),
                "name": names.get(s.get("speaker", "?"), ""),
                "text": s.get("text", ""),
            }
            for s in window
        ]
        return json.dumps(
            {
                "total": len(segments),
                "offset": offset,
                "returned": len(lines),
                "segments": lines,
            },
            ensure_ascii=False,
        )

    def search_transcript(user_id: int, args: dict) -> str:
        row = _owned_task(db, user_id, int(args["task_id"]))
        query = (args.get("query") or "").strip()
        if not query:
            raise ToolError("query is required")
        terms = [t for t in _question_terms(query)] or [query]
        segments = json.loads(row["segments_json"] or "[]")
        names = _names_of(row)
        hits = [
            {
                "start": _fmt_ts(s.get("start", 0)),
                "speaker": s.get("speaker", "?"),
                "name": names.get(s.get("speaker", "?"), ""),
                "text": s.get("text", ""),
            }
            for s in segments
            if any(t.lower() in (s.get("text") or "").lower() for t in terms)
        ][:100]
        return json.dumps({"query": query, "hits": len(hits), "segments": hits}, ensure_ascii=False)

    def ask_meeting(user_id: int, args: dict) -> str:
        from .refine import answer_question

        row = _owned_task(db, user_id, int(args["task_id"]))
        question = (args.get("question") or "").strip()
        if not question:
            raise ToolError("question is required")
        if row["status"] != "ready":
            raise ToolError(f"task is '{row['status']}', ask needs a finished (ready) task")
        segments = json.loads(row["segments_json"] or "[]")
        result = answer_question(question, segments, _names_of(row))
        return json.dumps(result, ensure_ascii=False)

    def rename_speakers(user_id: int, args: dict) -> str:
        row = _owned_task(db, user_id, int(args["task_id"]))
        raw_names = args.get("names") or {}
        if not isinstance(raw_names, dict) or not raw_names:
            raise ToolError('names must be a non-empty map like {"S01": "张帆"}')
        segments = json.loads(row["segments_json"] or "[]")
        known = {s.get("speaker", "?") for s in segments}
        unknown = [k for k in raw_names if k not in known]
        if unknown:
            raise ToolError(f"unknown speakers {unknown}; this task has {sorted(known)}")
        # merge semantics (same as the REST PATCH): provided keys update, empty clears
        merged = _names_of(row)
        for k, v in raw_names.items():
            v = str(v).strip()[:40]
            if v:
                merged[k] = v
            else:
                merged.pop(k, None)
        db.set_speaker_names(row["id"], merged)
        return json.dumps(
            {
                "task_id": row["id"],
                "speaker_names": merged,
                "hint": "names are stored; POST /api/tasks/{id}/refine (or the refine tool call from the host) regenerates minutes with names",
            },
            ensure_ascii=False,
        )

    def rerun_refine(user_id: int, args: dict) -> str:
        # Convenience write-tool: agents that cannot reach REST still get to
        # regenerate minutes after renaming speakers.
        row = _owned_task(db, user_id, int(args["task_id"]))
        if row["status"] != "ready" or not row["transcript_text"]:
            raise ToolError(f"task is '{row['status']}', only ready tasks can be re-refined")
        if not db.mark_refining(row["id"]):
            raise ToolError("refine already running")
        from .refine import refine

        segments = json.loads(row["segments_json"] or "[]")
        names = _names_of(row)

        def _finish():
            try:
                summary = refine(row["transcript_text"], segments, names)
            except Exception as exc:  # pragma: no cover - defensive
                summary = {"stats": None, "summary_text": None, "llm_model": None, "llm_error": str(exc)}
            db.mark_ready(row["id"], summary)

        import threading

        threading.Thread(target=_finish, daemon=True, name=f"refine-mcp-{row['id']}").start()
        return json.dumps({"task_id": row["id"], "status": "refining"}, ensure_ascii=False)

    def rename_task(user_id: int, args: dict) -> str:
        row = _owned_task(db, user_id, int(args["task_id"]))
        title = str(args.get("title", "")).strip()[:120]
        db.set_display_name(row["id"], title)
        updated = db.get_task(row["id"])
        return json.dumps(
            {
                "task_id": row["id"],
                "filename": updated["display_name"] or updated["original_filename"],
                "display_name": updated["display_name"] or "",
                "original_filename": updated["original_filename"],
            },
            ensure_ascii=False,
        )

    def create_share_link(user_id: int, args: dict) -> str:
        from . import auth

        row = _owned_task(db, user_id, int(args["task_id"]))
        if row["status"] != "ready":
            raise ToolError(f"task is '{row['status']}', only ready tasks can be shared")
        include = bool(args.get("include_transcript", False))
        existing = db.get_share_by_task(row["id"])
        token = existing["token"] if existing else auth.new_token()
        share = db.upsert_share(row["id"], token, include)
        return json.dumps(
            {
                "task_id": row["id"],
                "share_token": share["token"],
                "include_transcript": bool(share["include_transcript"]),
                "hint": f"公开只读链接 = <部署地址>/share/{share['token']}（无需登录；再次调用可改 include_transcript，token 不变）",
            },
            ensure_ascii=False,
        )

    def revoke_share_link(user_id: int, args: dict) -> str:
        row = _owned_task(db, user_id, int(args["task_id"]))
        if not db.delete_share(row["id"]):
            raise ToolError("no active share link for this task")
        return json.dumps({"task_id": row["id"], "revoked": True}, ensure_ascii=False)

    return [
        {
            "name": "list_tasks",
            "description": "列出当前用户的转写任务（id、状态、文件名、时长、创建时间）。建议第一步先调它。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["pending", "processing", "refining", "ready", "failed"]},
                    "search": {"type": "string", "description": "关键词过滤：匹配文件名 / AI 纪要内容 / 说话人名字"},
                    "limit": {"type": "integer", "default": 20, "maximum": 100},
                },
            },
            "handler": list_tasks,
        },
        {
            "name": "get_task",
            "description": "查看一个任务的详情：元信息、AI 纪要全文、说话人统计（含命名）。要转写原文请用 get_transcript。",
            "inputSchema": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}},
                "required": ["task_id"],
            },
            "handler": get_task,
        },
        {
            "name": "get_transcript",
            "description": "分页读取任务的带时间戳转写（每段含说话人标签和名字）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "offset": {"type": "integer", "default": 0},
                    "limit": {"type": "integer", "default": 200, "maximum": 1000},
                },
                "required": ["task_id"],
            },
            "handler": get_transcript,
        },
        {
            "name": "search_transcript",
            "description": "在任务转写里按关键词搜索，返回命中段落（带 mm:ss 时间戳和说话人）。",
            "inputSchema": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}, "query": {"type": "string"}},
                "required": ["task_id", "query"],
            },
            "handler": search_transcript,
        },
        {
            "name": "ask_meeting",
            "description": "就一场会议提问，返回答案（带 [mm:ss] 引用）和引用段落列表。任务需为 ready 状态。",
            "inputSchema": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}, "question": {"type": "string"}},
                "required": ["task_id", "question"],
            },
            "handler": ask_meeting,
        },
        {
            "name": "rename_speakers",
            "description": "给说话人标签命名（如 S01 → 张帆）。保存后调 rerun_refine 可用真名重生成纪要。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "names": {"type": "object", "additionalProperties": {"type": "string"}, "description": '{"S01": "张帆"}'},
                },
                "required": ["task_id", "names"],
            },
            "handler": rename_speakers,
        },
        {
            "name": "rerun_refine",
            "description": "重跑 LLM 纪要（改名后带真名重生成；或首次 LLM 失败后重试）。异步：状态变 refining，稍后变 ready。",
            "inputSchema": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}},
                "required": ["task_id"],
            },
            "handler": rerun_refine,
        },
        {
            "name": "rename_task",
            "description": "给会议改标题（如把「录音_2026-12-22-18-15-29.webm」改成「年终复盘会」）。空串清除自定义标题、恢复为上传时的原始文件名。任意状态都可改。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "title": {"type": "string", "description": "新标题（最多 120 字；空串 = 恢复原始文件名）"},
                },
                "required": ["task_id", "title"],
            },
            "handler": rename_task,
        },
        {
            "name": "create_share_link",
            "description": "为一场已完成的会议生成公开只读分享链接（无需登录即可浏览纪要）。返回 share_token，URL = <部署地址>/share/<token>；可随时用 revoke_share_link 作废。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "integer"},
                    "include_transcript": {"type": "boolean", "description": "分享页是否同时展示转写全文（默认 false）"},
                },
                "required": ["task_id"],
            },
            "handler": create_share_link,
        },
        {
            "name": "revoke_share_link",
            "description": "作废一个会议的公开分享链接（已发出去的链接立即失效 404）。",
            "inputSchema": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}},
                "required": ["task_id"],
            },
            "handler": revoke_share_link,
        },
    ]


def _speaker_stats(segments: list[dict], names: dict[str, str]) -> list[dict]:
    from .refine import speaker_stats

    return speaker_stats(segments, names)["speakers"]


def _question_terms(question: str) -> list[str]:
    from .refine import _question_terms as terms

    return terms(question)


# ------------------------------------------------------------------ protocol

def _rpc_result(req_id: Any, result: dict) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": result})


def _rpc_error(req_id: Any, code: int, message: str) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def register_mcp(app: FastAPI, db) -> None:
    """Attach the /mcp JSON-RPC endpoint to a FastAPI app."""

    @app.post("/mcp")
    async def mcp_post(request: Request):
        # Same auth chain as the REST API: personal token → personal scope.
        header = request.headers.get("authorization", "")
        if not header.startswith("Bearer "):
            return JSONResponse(
                {"error": "missing bearer token"}, status_code=401, headers={"WWW-Authenticate": 'Bearer realm="meeting-mcp"'}
            )
        user = db.get_user_by_token(header[7:].strip())
        if user is None:
            return JSONResponse(
                {"error": "invalid token"}, status_code=401, headers={"WWW-Authenticate": 'Bearer realm="meeting-mcp"'}
            )

        try:
            body = json.loads(await request.body() or b"")
        except ValueError:
            return _rpc_error(None, JSONRPC_PARSE_ERROR, "parse error")
        if not isinstance(body, dict):
            return _rpc_error(None, JSONRPC_INVALID_REQUEST, "request must be a single JSON-RPC object")

        method = body.get("method", "")
        req_id = body.get("id")

        if method.startswith("notifications/"):
            return Response(status_code=202)  # accepted, no response body

        if method == "initialize":
            return _rpc_result(
                req_id,
                {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO},
            )
        if method == "ping":
            return _rpc_result(req_id, {})
        if method == "tools/list":
            return _rpc_result(
                req_id,
                {
                    "tools": [
                        {
                            "name": t["name"],
                            "description": t["description"],
                            "inputSchema": t["inputSchema"],
                        }
                        for t in build_tools(db)
                    ]
                },
            )
        if method == "tools/call":
            params = body.get("params") or {}
            name = params.get("name", "")
            handler: Callable[[int, dict], str] | None = next(
                (t["handler"] for t in build_tools(db) if t["name"] == name), None
            )
            if handler is None:
                return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, f"unknown tool: {name}")
            try:
                text = handler(user["id"], params.get("arguments") or {})
                return _rpc_result(req_id, {"content": [{"type": "text", "text": text}]})
            except ToolError as exc:
                return _rpc_result(
                    req_id,
                    {"content": [{"type": "text", "text": exc.message}], "isError": True},
                )
            except KeyError as exc:
                return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, f"missing parameter: {exc}")
            except Exception as exc:  # never leak a stack trace over MCP
                return _rpc_result(
                    req_id,
                    {"content": [{"type": "text", "text": f"internal error: {exc}"}], "isError": True},
                )

        return _rpc_error(req_id, JSONRPC_METHOD_NOT_FOUND, f"method not found: {method}")

    @app.get("/mcp")
    async def mcp_get():
        # Stateless server: no SSE stream to open.
        return Response(status_code=405)

    @app.delete("/mcp")
    async def mcp_delete():
        # Stateless server: no session to terminate.
        return Response(status_code=405)
