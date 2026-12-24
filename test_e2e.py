"""End-to-end test for meeting_service.

Launches the real server as a subprocess and exercises the full state
machine over HTTP with a fake worker (no GPU required):

  register -> upload -> worker claim -> download -> submit result -> ready
  plus: auth failures, lease expiry reclaim, explicit failure path.

Run from the repo root:

    .venv/Scripts/python meeting_service/test_e2e.py
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parent
PORT = 8912
BASE = f"http://127.0.0.1:{PORT}"
WORKER_KEY = "test-worker-key-123"
DATA_DIR = Path(tempfile.mkdtemp(prefix="mtd_e2e_"))

SERVER = None
PASSED = 0
MOCK_LLM_PORT = 8911
MOCK_SUMMARY = "MOCK_MINUTES_OK: 会议要点已生成。"
MOCK_LIVE_SUMMARY = "## 当前纪要\nMOCK_LIVE_OK 实时阶段摘要"
MOCK_TITLE = "MOCK 自动会议标题"
mock_llm_state = {"last_prompt": "", "requests": []}


class _MockLLMHandler(BaseHTTPRequestHandler):
    """OpenAI-compatible chat completions stub for verifying the refine path."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        prompt = body.get("messages", [{}])[0].get("content", "")
        mock_llm_state["last_prompt"] = prompt
        mock_llm_state["requests"].append(prompt)
        if "SLOWLLM" in prompt:
            time.sleep(1.5)  # keep a refine run in flight long enough to test the reentry lock
        if "生成一个简洁的中文标题" in prompt:
            if "TITLEFAIL" in prompt:
                payload = json.dumps(
                    {"error": {"message": "title backend unavailable"}}
                ).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            content = MOCK_TITLE
        elif "阶段性会议纪要" in prompt:
            content = MOCK_LIVE_SUMMARY
        else:
            content = MOCK_SUMMARY
        payload = json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def start_mock_llm():
    server = HTTPServer(("127.0.0.1", MOCK_LLM_PORT), _MockLLMHandler)
    threading.Thread(target=server.serve_forever, daemon=True, name="mock-llm").start()
    return server


def check(name: str, cond: bool, detail: str = ""):
    global PASSED
    if not cond:
        print(f"FAIL: {name} {detail}")
        stop_server()
        sys.exit(1)
    PASSED += 1
    print(f"  ok: {name}")


def wait_ready(task_id: int, headers: dict, timeout_s: int = 15) -> dict:
    """Refinement is async now — poll until the task lands on ready."""
    detail = {}
    for _ in range(timeout_s * 2):
        detail = requests.get(f"{BASE}/api/tasks/{task_id}", headers=headers, timeout=10).json()
        if detail["status"] == "ready":
            return detail
        time.sleep(0.5)
    return detail


def start_server():
    global SERVER
    env = dict(
        os.environ,
        MTD_LEASE_SECONDS="2",
        MTD_LLM_BASE_URL=f"http://127.0.0.1:{MOCK_LLM_PORT}/v1",
        MTD_LLM_API_KEY="mock-key",
        MTD_LLM_MODEL="mock-model",
        MTD_ADMIN_USERS="admin1",   # 独立账号模式的管理员名单
        MTD_LIVE_FIRST_SUMMARY_SECONDS="1",
        MTD_LIVE_SUMMARY_INTERVAL_SECONDS="1",
    )
    SERVER = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "run_server.py"),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--data-dir", str(DATA_DIR),
            "--worker-key", WORKER_KEY,
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            if requests.get(f"{BASE}/", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    print("server failed to start")
    stop_server()
    sys.exit(1)


def stop_server():
    if SERVER:
        SERVER.terminate()
        try:
            SERVER.wait(timeout=5)
        except subprocess.TimeoutExpired:
            SERVER.kill()


# ---- OAAS 账户委托（第二实例 + mock 平台） ------------------------------

PROXY_PORT = 8913
PROXY_BASE = f"http://127.0.0.1:{PROXY_PORT}"
MOCK_OAAS_PORT = 8914
PROXY_USER = {"username": "oaas_user", "password": "goodpass"}
PROXY_ADMIN = {"username": "oaas_admin", "password": "goodpass"}


class _MockOAASHandler(BaseHTTPRequestHandler):
    """模拟 shiot-platform 的 /__api/auth_login_apikey：两个测试账号，一个 admin。"""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        is_admin = body.get("username") == PROXY_ADMIN["username"]
        ok = is_admin and body.get("password") == PROXY_ADMIN["password"] or (
            body.get("username") == PROXY_USER["username"] and body.get("password") == PROXY_USER["password"]
        )
        payload = json.dumps(
            {"success": ok, **({"user": {"username": body.get("username"), "role": "admin" if is_admin else "user"}, "token": "x"} if ok else {"error": "用户名或密码错误"})}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def start_proxy_mode_server():
    """meeting-service 委托模式实例：账密校验交给 mock OAAS。"""
    data_dir = Path(tempfile.mkdtemp(prefix="mtd_e2e_proxy_"))
    env = dict(
        os.environ,
        MTD_AUTH_PROXY_URL=f"http://127.0.0.1:{MOCK_OAAS_PORT}/__api/auth_login_apikey",
        MTD_WORKER_KEY=WORKER_KEY,
    )
    proc = subprocess.Popen(
        [
            sys.executable, str(ROOT / "run_server.py"),
            "--host", "127.0.0.1", "--port", str(PROXY_PORT),
            "--data-dir", str(data_dir), "--worker-key", WORKER_KEY,
        ],
        cwd=str(ROOT), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(40):
        try:
            if requests.get(f"{PROXY_BASE}/api/health", timeout=2).status_code == 200:
                return proc, data_dir
        except requests.RequestException:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("proxy-mode server failed to start")


def make_wav(seconds: float = 3.0) -> bytes:
    sr = 16000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    wav = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


WKEY = {"X-Worker-Key": WORKER_KEY}


def main():
    print("== meeting_service e2e ==")
    shutil.rmtree(DATA_DIR, ignore_errors=True)
    mock_llm = start_mock_llm()
    start_server()
    try:
        run_tests()
    finally:
        stop_server()
        mock_llm.shutdown()
        shutil.rmtree(DATA_DIR, ignore_errors=True)
    # -- OAAS 账户委托模式（独立实例 + mock 平台）------------------------
    print("[oaas auth delegation]")
    proxy_dir = None
    oaas = HTTPServer(("127.0.0.1", MOCK_OAAS_PORT), _MockOAASHandler)
    threading.Thread(target=oaas.serve_forever, daemon=True, name="mock-oaas").start()
    try:
        SERVER_PROXY, proxy_dir = start_proxy_mode_server()

        def pcheck(name, cond, detail=""):
            global PASSED
            if not cond:
                print(f"FAIL: {name} {detail}")
                sys.exit(1)
            PASSED += 1
            print(f"  ok: {name}")

        r = requests.get(f"{PROXY_BASE}/api/health").json()
        pcheck("health flags registration closed", r.get("registration_open") is False, r)
        r = requests.post(f"{PROXY_BASE}/api/auth/register", json={"username": "newuser", "password": "secret123"})
        pcheck("register rejected in delegated mode", r.status_code == 403, r.text[:120])
        r = requests.post(f"{PROXY_BASE}/api/auth/login", json={"username": PROXY_USER["username"], "password": "wrong"})
        pcheck("platform rejects bad password", r.status_code == 401 and "用户名或密码错误" in r.json()["detail"], r.text[:120])
        r = requests.post(f"{PROXY_BASE}/api/auth/login", json=PROXY_USER)
        pcheck("platform account logs in", r.status_code == 200 and r.json().get("token"), r.text[:120])
        tok1 = r.json()["token"]
        r = requests.get(f"{PROXY_BASE}/api/tasks", headers={"Authorization": f"Bearer {tok1}"})
        pcheck("delegated token works on api", r.status_code == 200)
        r = requests.post(f"{PROXY_BASE}/api/auth/login", json=PROXY_USER)
        pcheck("token stable across logins", r.json().get("token") == tok1)

        # 管理员角色来自平台响应的 user.role（委托模式下 MTD_ADMIN_USERS 被忽略）
        r = requests.get(f"{PROXY_BASE}/api/admin/overview", headers={"Authorization": f"Bearer {tok1}"})
        pcheck("delegated non-admin denied", r.status_code == 403, r.text[:120])
        r = requests.post(f"{PROXY_BASE}/api/auth/login", json=PROXY_ADMIN)
        pcheck("platform admin login flags is_admin", r.status_code == 200 and r.json().get("is_admin") is True, r.text[:120])
        atok = r.json()["token"]
        padmin = {"Authorization": f"Bearer {atok}"}
        r = requests.get(f"{PROXY_BASE}/api/admin/overview", headers=padmin)
        pcheck("delegated admin overview", r.status_code == 200 and r.json()["auth_mode"] == "oaas", r.text[:120])
        r = requests.get(f"{PROXY_BASE}/api/admin/users", headers=padmin)
        pcheck("delegated admin sees platform roles",
               {u["username"]: u["role"] for u in r.json()["users"]} == {"oaas_user": "user", "oaas_admin": "admin"},
               r.text[:160])
    finally:
        if proxy_dir:
            shutil.rmtree(proxy_dir, ignore_errors=True)
        try:
            SERVER_PROXY.terminate()
        except Exception:
            pass
        oaas.shutdown()
    print(f"\nALL {PASSED} CHECKS PASSED")


def run_tests():
    # -- auth ---------------------------------------------------------
    print("[auth]")
    user = f"u{uuid.uuid4().hex[:8]}"
    r = requests.post(f"{BASE}/api/auth/register", json={"username": user, "password": "secret123"})
    check("register", r.status_code == 200 and r.json().get("token"))
    token = r.json()["token"]
    AUTH = {"Authorization": f"Bearer {token}"}

    r = requests.post(f"{BASE}/api/auth/login", json={"username": user, "password": "wrong"})
    check("login rejects bad password", r.status_code == 401)

    r = requests.post(f"{BASE}/api/auth/register", json={"username": user, "password": "secret123"})
    check("duplicate register rejected", r.status_code == 409)

    # -- upload auth ----------------------------------------------------
    wav = make_wav()
    r = requests.post(f"{BASE}/api/tasks", params={"filename": "t.wav"}, data=wav)
    check("upload without token rejected", r.status_code == 401)

    # -- main flow ------------------------------------------------------
    print("[upload -> claim -> result -> ready]")
    r = requests.post(
        f"{BASE}/api/tasks",
        params={"filename": "meeting.wav", "duration": "3.0"},
        data=wav, headers=AUTH,
    )
    check("upload accepted", r.status_code == 200, r.text)
    task_id = r.json()["task_id"]

    r = requests.get(f"{BASE}/api/tasks/{task_id}", headers=AUTH).json()
    check("status pending", r["status"] == "pending")

    r = requests.post(f"{BASE}/worker/claim")
    check("claim without key rejected", r.status_code == 401)
    r = requests.post(f"{BASE}/worker/claim", params={"worker_id": "w1"}, headers={"X-Worker-Key": "nope"})
    check("claim with wrong key rejected", r.status_code == 401)

    r = requests.post(f"{BASE}/worker/claim", params={"worker_id": "w1"}, headers=WKEY).json()
    task = r["task"]
    check("claim returns our task", task and task["id"] == task_id, json.dumps(r))

    audio = requests.get(f"{BASE}{task['download_url']}", headers=WKEY)
    check("worker downloads identical audio", audio.status_code == 200 and audio.content == wav)

    r = requests.get(f"{BASE}/worker/tasks/{task_id}/audio")
    check("download without key rejected", r.status_code == 401)

    # -- 转写进度上报（长音频分块时前端进度条数据源）--------------------------
    r = requests.post(
        f"{BASE}/worker/tasks/{task_id}/progress",
        headers=WKEY, json={"mode": "chunked", "chunk": 1, "total": 5},
    )
    check("progress report accepted", r.status_code == 200, r.text[:120])
    r = requests.get(f"{BASE}/api/tasks/{task_id}", headers=AUTH).json()
    check("task carries progress", r.get("progress") == {"mode": "chunked", "chunk": 1, "total": 5}, json.dumps(r.get("progress")))
    r = requests.post(f"{BASE}/worker/tasks/{task_id}/progress", headers=WKEY, json={"chunk": 2, "total": 5})
    r = requests.get(f"{BASE}/api/tasks/{task_id}", headers=AUTH).json()
    check("progress updates", r["progress"]["chunk"] == 2 and r["progress"]["total"] == 5, json.dumps(r.get("progress")))
    r = requests.post(f"{BASE}/worker/tasks/{task_id}/progress", json={"chunk": 3, "total": 5})
    check("progress requires worker key", r.status_code == 401)

    segments = [
        {"start": 0.5, "end": 2.0, "speaker": "S01", "text": "大家好，我们开始会议。"},
        {"start": 2.2, "end": 3.0, "speaker": "S02", "text": "好的。"},
    ]
    text = "[0.5][S01]大家好，我们开始会议。[2.0][2.2][S02]好的。[3.0]"
    r = requests.post(
        f"{BASE}/worker/tasks/{task_id}/result",
        headers=WKEY,
        json={"text": text, "segments": segments, "duration_sec": 3.0, "worker_meta": {"model": "fake"}},
    )
    check("result accepted (async refining)", r.status_code == 200 and r.json()["status"] == "refining", r.text)

    r = requests.post(
        f"{BASE}/worker/tasks/{task_id}/result",
        headers=WKEY, json={"text": "dup", "segments": []},
    )
    check("duplicate result rejected", r.status_code == 409)

    r = wait_ready(task_id, AUTH)
    check("task ready after async refine", r["status"] == "ready", json.dumps(r)[:300])
    check("progress cleared once done", r.get("progress") is None)
    check("transcript stored", r["transcript"]["segments"] == segments)
    stats = r["summary"]["stats"]
    check("speaker stats", stats["speaker_count"] == 2 and stats["speech_sec"] == 2.3, json.dumps(stats))
    check("llm summary generated", r["summary"]["summary_text"] == MOCK_SUMMARY, str(r["summary"])[:200])
    check("llm model recorded", r["summary"]["llm_model"] == "mock-model")
    check("llm prompt carried transcript", any("大家好，我们开始会议" in p for p in mock_llm_state["requests"]),
          str(mock_llm_state["requests"])[:200])
    check("llm prompt structured", any("会议纪要" in p for p in mock_llm_state["requests"]))
    check("auto title from ai minutes",
          r["filename"].startswith("20") and r["filename"][4:5] == "-" and r["filename"].endswith(" " + MOCK_TITLE)
          and r["display_name"] == r["filename"] and r["original_filename"] == "meeting.wav",
          json.dumps({k: r.get(k) for k in ("filename", "display_name", "original_filename")}, ensure_ascii=False))
    check("title prompt uses generated minutes", any("生成一个简洁的中文标题" in p and MOCK_SUMMARY in p for p in mock_llm_state["requests"]),
          str(mock_llm_state["requests"])[-2:][:200])

    # audio playback for owner
    r = requests.get(f"{BASE}/api/tasks/{task_id}/audio", headers=AUTH)
    check("owner downloads audio", r.status_code == 200 and r.content == wav)

    # another user cannot see the task
    other = requests.post(
        f"{BASE}/api/auth/register", json={"username": user + "b", "password": "secret123"}
    ).json()
    r = requests.get(
        f"{BASE}/api/tasks/{task_id}",
        headers={"Authorization": f"Bearer {other['token']}"},
    )
    check("cross-user access forbidden", r.status_code == 403)

    # -- lease expiry ---------------------------------------------------
    print("[lease expiry reclaim]")
    r = requests.post(f"{BASE}/api/tasks", params={"filename": "stuck.wav"}, data=make_wav(1), headers=AUTH)
    task2 = r.json()["task_id"]
    requests.post(f"{BASE}/worker/claim", params={"worker_id": "dead-worker"}, headers=WKEY)
    time.sleep(3.0)  # lease_seconds=2 in this test env, with margin
    r = requests.post(f"{BASE}/worker/claim", params={"worker_id": "w2"}, headers=WKEY).json()
    reclaimed = r["task"]
    check("expired task reclaimed", reclaimed and reclaimed["id"] == task2, json.dumps(r))
    check("attempts incremented", reclaimed["attempts"] == 2)

    r = requests.post(
        f"{BASE}/worker/tasks/{task2}/result",
        headers=WKEY, json={"text": "[0.1][S01]hi[0.9]",
                            "segments": [{"start": 0.1, "end": 0.9, "speaker": "S01", "text": "hi"}]},
    )
    check("reclaimed task finishes", r.status_code == 200)
    r = wait_ready(task2, AUTH)
    check("reclaimed task ready (async refine)", r["status"] == "ready", r["status"])

    # -- explicit failure -------------------------------------------------
    print("[failure path]")
    r = requests.post(f"{BASE}/api/tasks", params={"filename": "bad.wav"}, data=make_wav(1), headers=AUTH)
    task3 = r.json()["task_id"]
    requests.post(f"{BASE}/worker/claim", params={"worker_id": "w3"}, headers=WKEY)
    r = requests.post(f"{BASE}/worker/tasks/{task3}/failure", headers=WKEY, json={"error": "OOM"})
    check("failure reported", r.status_code == 200)
    r = requests.get(f"{BASE}/api/tasks/{task3}", headers=AUTH).json()
    check("task failed with error", r["status"] == "failed" and "OOM" in r["error"])

    # -- task list --------------------------------------------------------
    r = requests.get(f"{BASE}/api/tasks", headers=AUTH).json()
    check("list shows 3 tasks", len(r["tasks"]) == 3)

    # -- cleanup / deletion -----------------------------------------------
    print("[deletion]")
    other_tok = requests.post(
        f"{BASE}/api/auth/register", json={"username": user + "c", "password": "secret123"}
    ).json()["token"]
    r = requests.delete(
        f"{BASE}/api/tasks/{task3}", headers={"Authorization": f"Bearer {other_tok}"}
    )
    check("cross-user delete forbidden", r.status_code == 403)

    r = requests.delete(f"{BASE}/api/tasks/{task3}", headers=AUTH)
    check("delete own task", r.status_code == 200 and r.json()["deleted"] == task3)
    r = requests.get(f"{BASE}/api/tasks/{task3}", headers=AUTH)
    check("deleted task gone", r.status_code == 404)

    r = requests.delete(f"{BASE}/api/tasks?scope=finished", headers=AUTH)
    check("bulk delete finished", r.status_code == 200 and r.json()["deleted"] == 2, r.text)
    r = requests.get(f"{BASE}/api/tasks", headers=AUTH).json()
    check("no ready/failed remain", all(t["status"] not in ("ready", "failed") for t in r["tasks"]))

    r = requests.delete(f"{BASE}/api/tasks?scope=bogus", headers=AUTH)
    check("bad scope rejected", r.status_code == 422)

    # -- requeue failed task ------------------------------------------------
    print("[requeue]")
    r = requests.post(f"{BASE}/api/tasks", params={"filename": "rq.wav"}, data=make_wav(1), headers=AUTH)
    task4 = r.json()["task_id"]
    requests.post(f"{BASE}/worker/claim", params={"worker_id": "w4"}, headers=WKEY)
    requests.post(f"{BASE}/worker/tasks/{task4}/failure", headers=WKEY, json={"error": "x"})
    r = requests.post(f"{BASE}/worker/tasks/{task4}/requeue", headers=WKEY)
    check("requeue failed task", r.status_code == 200 and r.json()["status"] == "pending", r.text)
    r = requests.get(f"{BASE}/api/tasks/{task4}", headers=AUTH).json()
    check("requeued task pending with cleared error", r["status"] == "pending" and r["error"] is None)
    r = requests.post(f"{BASE}/worker/tasks/{task4}/requeue", headers=WKEY)
    check("requeue non-failed rejected", r.status_code == 409)

    # -- speaker renaming / re-refine / Q&A / MCP -------------------------
    print("[speaker rename + re-refine]")
    r = requests.post(
        f"{BASE}/api/tasks",
        params={"filename": "qa.wav", "duration": "5.0"},
        data=make_wav(1), headers=AUTH,
    )
    task5 = r.json()["task_id"]
    # claim until we hold task5 — older pending tasks (the requeued task4) come first
    for _ in range(5):
        claimed = requests.post(f"{BASE}/worker/claim", params={"worker_id": "w5"}, headers=WKEY).json()["task"]
        if claimed and claimed["id"] == task5:
            break
        time.sleep(0.2)
    check("claimed qa task", claimed and claimed["id"] == task5, json.dumps(claimed))
    qa_segments = [
        {"start": 0.2, "end": 2.0, "speaker": "S01", "text": "项目预算定在五十万。"},
        {"start": 2.1, "end": 3.5, "speaker": "S02", "text": "预算没问题，下周开始采购。SLOWLLM"},
        {"start": 3.6, "end": 5.0, "speaker": "S01", "text": "好，采购清单由李雷负责。"},
    ]
    requests.post(
        f"{BASE}/worker/tasks/{task5}/result",
        headers=WKEY,
        json={
            "text": "[0.2][S01]项目预算定在五十万。[2.0][2.1][S02]预算没问题，下周开始采购。SLOWLLM[3.5][3.6][S01]好，采购清单由李雷负责。[5.0]",
            "segments": qa_segments,
            "duration_sec": 5.0,
        },
    )
    r = wait_ready(task5, AUTH)
    check("qa task ready", r["status"] == "ready", r["status"])

    r = requests.patch(
        f"{BASE}/api/tasks/{task5}/speakers",
        headers=AUTH, json={"names": {"S01": "张帆", "S02": "韩梅梅"}},
    )
    check("speakers renamed", r.status_code == 200 and r.json()["speaker_names"]["S01"] == "张帆", r.text)
    r = requests.get(f"{BASE}/api/tasks/{task5}", headers=AUTH).json()
    check("names in task payload", r["speaker_names"]["S02"] == "韩梅梅")
    check("speakers view merges names", r["speakers"]["S01"]["name"] == "张帆" and r["speakers"]["S01"]["segments"] == 2)

    r = requests.patch(
        f"{BASE}/api/tasks/{task5}/speakers",
        headers=AUTH, json={"names": {"S09": "nobody"}},
    )
    check("unknown speaker rejected", r.status_code == 400)
    r = requests.patch(
        f"{BASE}/api/tasks/{task5}/speakers",
        headers={"Authorization": f"Bearer {other_tok}"}, json={"names": {"S01": "x"}},
    )
    check("cross-user rename forbidden", r.status_code == 403)

    # -- 会议标题改可改名（display_name），空串恢复原始文件名 -----------------
    print("[task title rename]")
    r = requests.patch(f"{BASE}/api/tasks/{task5}/title", headers=AUTH, json={"title": " 年终复盘会 "})
    check("title set", r.status_code == 200 and r.json()["filename"] == "年终复盘会" and r.json()["original_filename"] == "qa.wav", r.text)
    r = requests.get(f"{BASE}/api/tasks/{task5}", headers=AUTH).json()
    check("task payload filename is title", r["filename"] == "年终复盘会" and r["display_name"] == "年终复盘会")
    r = requests.get(f"{BASE}/api/tasks", params={"search": "年终复盘"}, headers=AUTH).json()
    check("search hits new title", [t["id"] for t in r["tasks"]] == [task5], str([t["id"] for t in r["tasks"]]))
    r = requests.patch(f"{BASE}/api/tasks/{task5}/title", headers={"Authorization": f"Bearer {other_tok}"}, json={"title": "hijack"})
    check("cross-user title rename forbidden", r.status_code == 403)
    r = requests.patch(f"{BASE}/api/tasks/{task5}/title", headers=AUTH, json={"title": "x" * 121})
    check("title too long rejected", r.status_code == 400)
    r = requests.patch(f"{BASE}/api/tasks/{task5}/title", headers=AUTH, json={"title": "   "})
    check("blank title clears to original filename", r.status_code == 200 and r.json()["filename"] == "qa.wav" and r.json()["display_name"] == "", r.text)
    r = requests.patch(f"{BASE}/api/tasks/{task5}/title", headers=AUTH, json={"title": "预算会"})
    check("title can be set again", r.status_code == 200 and r.json()["filename"] == "预算会")

    r = requests.post(f"{BASE}/api/tasks/{task5}/refine", headers=AUTH)
    check("refine rerun accepted", r.status_code == 200 and r.json()["status"] == "refining", r.text)
    mid_detail = requests.get(f"{BASE}/api/tasks/{task5}", headers=AUTH).json()
    mid_status = mid_detail["status"]
    mid_err = (mid_detail.get("summary") or {}).get("llm_error")
    r = requests.post(f"{BASE}/api/tasks/{task5}/refine", headers=AUTH)
    check("concurrent refine rejected", r.status_code == 409, f"got {r.status_code}: {r.text[:200]} mid={mid_status} err={mid_err}")
    r = wait_ready(task5, AUTH)
    check("task ready after rerun", r["status"] == "ready", r["status"])
    check("rerun prompt used real names", any("张帆" in p for p in mock_llm_state["requests"]), str(mock_llm_state["requests"][-2:])[:120])
    check("stats carry names", r["summary"]["stats"]["speakers"][0].get("name") == "张帆")
    check("manual title preserved on refine rerun", r["display_name"] == "预算会" and r["filename"] == "预算会", json.dumps(r)[:200])

    # -- 准实时录音：分块上传 -> worker 认领 -> 转写追加 -> 滚动摘要 ---------
    print("[live recording]")
    r = requests.post(f"{BASE}/api/live/sessions", headers=AUTH, json={"filename": "live.wav"})
    check("live session created", r.status_code == 200 and r.json().get("session_id"), r.text[:120])
    live_id = r.json()["session_id"]
    chunk_wav = make_wav(2)
    r = requests.post(
        f"{BASE}/api/live/sessions/{live_id}/chunks",
        params={"seq": 1, "started_sec": 0, "duration_sec": 2},
        headers=AUTH, data=chunk_wav,
    )
    check("live chunk uploaded", r.status_code == 200 and r.json()["seq"] == 1, r.text[:120])
    # 幂等：同一 seq 重试不会创建第二条分块
    r = requests.post(
        f"{BASE}/api/live/sessions/{live_id}/chunks",
        params={"seq": 1, "started_sec": 0, "duration_sec": 2},
        headers=AUTH, data=chunk_wav,
    )
    check("live chunk upload idempotent", r.status_code == 200)
    r = requests.post(f"{BASE}/worker/live/claim", params={"worker_id": "wlive"}, headers=WKEY)
    live_chunk = r.json().get("chunk")
    check("worker claims live chunk", live_chunk and live_chunk["session_id"] == live_id and live_chunk["seq"] == 1, r.text[:160])
    r = requests.get(f"{BASE}{live_chunk['download_url']}", headers=WKEY)
    check("live chunk download", r.status_code == 200 and r.content == chunk_wav)
    r = requests.post(
        f"{BASE}/worker/live/chunks/{live_chunk['id']}/result",
        headers=WKEY,
        json={
            "segments": [
                {"start": 0.2, "end": 1.4, "speaker": "S01", "text": "这是实时转写第一段。"},
            ],
            "transcript_json": {"text": "这是实时转写第一段。"},
            "worker_meta": {"mode": "live"},
        },
    )
    check("live chunk result accepted", r.status_code == 200, r.text[:120])
    r = requests.get(f"{BASE}/api/live/sessions/{live_id}", headers=AUTH).json()
    check("live transcript appended", len(r["segments"]) == 1 and r["segments"][0]["text"] == "这是实时转写第一段。", json.dumps(r["segments"])[:200])
    check("live chunk count", r["chunk_count"] == 1 and r["chunks"][0]["status"] == "done", json.dumps(r.get("chunks"))[:160])
    # 滚动摘要：配置为 1 秒首刷，等待后台队列写入
    deadline = time.time() + 6
    live_summary = None
    while time.time() < deadline:
        live_summary = requests.get(f"{BASE}/api/live/sessions/{live_id}", headers=AUTH).json()["summary"]
        if live_summary.get("text"):
            break
        time.sleep(0.3)
    check("live rolling summary generated", live_summary and MOCK_LIVE_SUMMARY in (live_summary.get("text") or ""),
          json.dumps(live_summary, ensure_ascii=False)[:240])
    check("live summary version tracked", live_summary.get("version", 0) >= 1 and live_summary.get("through_chunk") == 1)
    r = requests.post(f"{BASE}/api/live/sessions/{live_id}/finalize", headers=AUTH)
    check("live session finalize creates task", r.status_code == 200 and r.json().get("task_id"), r.text[:160])
    final_task_id = r.json()["task_id"]
    r = requests.get(f"{BASE}/api/live/sessions/{live_id}", headers=AUTH).json()
    check("live session stopped after finalize", r["status"] == "stopped" and r["final_task_id"] == final_task_id,
          json.dumps({k: r.get(k) for k in ("status", "final_task_id")}))
    r = requests.get(f"{BASE}/api/tasks/{final_task_id}", headers=AUTH).json()
    check("final task queued from live chunks", r["status"] == "pending" and r["duration_sec"] and r["duration_sec"] >= 1.5,
          json.dumps({k: r.get(k) for k in ("status", "duration_sec", "size_bytes")}))
    r = requests.post(
        f"{BASE}/api/live/sessions/{live_id}/chunks",
        params={"seq": 2, "started_sec": 2, "duration_sec": 2},
        headers=AUTH, data=chunk_wav,
    )
    check("stopped live session rejects chunks", r.status_code == 409, r.text[:120])
    r = requests.get(f"{BASE}/api/live/sessions/{live_id}", headers={"Authorization": f"Bearer {other_tok}"})
    check("cross-user live session forbidden", r.status_code == 403)

    print("[ask]")
    r = requests.post(f"{BASE}/api/tasks/{task5}/ask", headers=AUTH, json={"question": "预算是多少？"})
    j = r.json()
    check("ask returns llm answer", r.status_code == 200 and j["mode"] == "llm" and j["answer"] == MOCK_SUMMARY, r.text[:200])
    check("ask has citations", len(j["citations"]) >= 1)
    check("ask citations carry names", any(c.get("name") == "张帆" for c in j["citations"]))
    check("ask prompt carried matched segment", "五十万" in mock_llm_state["last_prompt"])
    r = requests.post(f"{BASE}/api/tasks/{task4}/ask", headers=AUTH, json={"question": "x"})
    check("ask on non-ready rejected", r.status_code == 409)

    # local fallback without LLM env (unit-style, in-process)
    saved_env = {k: os.environ.pop(k, None) for k in ("MTD_LLM_BASE_URL", "MTD_LLM_API_KEY", "MTD_LLM_MODEL")}
    try:
        from server import refine as refine_mod

        res = refine_mod.answer_question("预算", qa_segments, {"S01": "张帆"})
        check("ask local fallback", res["mode"] == "local" and res["citations"] and res["answer"] is None)
    finally:
        os.environ.update({k: v for k, v in saved_env.items() if v})

    print("[mcp]")
    def mcp(method, params=None, tok=token, req_id=1):
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        return requests.post(f"{BASE}/mcp", headers={"Authorization": f"Bearer {tok}"}, json=payload)

    r = requests.post(f"{BASE}/mcp", json={"jsonrpc": "2.0", "id": 0, "method": "initialize"})
    check("mcp requires auth", r.status_code == 401)

    r = mcp("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
    j = r.json()
    check("mcp initialize", j["result"]["protocolVersion"] == "2025-06-18", r.text[:200])
    check("mcp serverInfo", j["result"]["serverInfo"]["name"] == "meeting-service")

    r = requests.post(
        f"{BASE}/mcp", headers={"Authorization": f"Bearer {token}"},
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    check("mcp notification accepted", r.status_code == 202)

    r = mcp("ping")
    check("mcp ping", r.json()["result"] == {})
    r = mcp("tools/list")
    tools = r.json()["result"]["tools"]
    check("mcp tool catalog", len(tools) == 10 and all(t.get("inputSchema") for t in tools), str(len(tools)))

    def tool(name, arguments):
        res = mcp("tools/call", {"name": name, "arguments": arguments})
        body = res.json()["result"]
        assert body.get("isError") is not True, body
        return json.loads(body["content"][0]["text"])

    body = tool("list_tasks", {"status": "ready"})
    check("mcp list_tasks", any(t["id"] == task5 for t in body["tasks"]))
    body = tool("get_task", {"task_id": task5})
    check("mcp get_task has summary+names", body["speaker_names"]["S01"] == "张帆" and body["summary_text"] == MOCK_SUMMARY)
    body = tool("get_transcript", {"task_id": task5, "limit": 2})
    check("mcp get_transcript paged", body["total"] == 3 and body["returned"] == 2 and body["segments"][0]["name"] == "张帆")
    body = tool("search_transcript", {"task_id": task5, "query": "采购"})
    check("mcp search hits", body["hits"] >= 2 and any("李雷" in s["text"] for s in body["segments"]))
    body = tool("ask_meeting", {"task_id": task5, "question": "谁负责采购清单？"})
    check("mcp ask_meeting", body["mode"] == "llm" and body["answer"] == MOCK_SUMMARY)
    body = tool("rename_speakers", {"task_id": task5, "names": {"S02": "莉莉"}})
    check("mcp rename_speakers merges", body["speaker_names"] == {"S01": "张帆", "S02": "莉莉"}, json.dumps(body))
    body = tool("rename_task", {"task_id": task5, "title": "MCP 改的标题"})
    check("mcp rename_task", body["filename"] == "MCP 改的标题" and body["original_filename"] == "qa.wav", json.dumps(body, ensure_ascii=False))
    body = tool("get_task", {"task_id": task5})
    check("mcp get_task uses new title", body["filename"] == "MCP 改的标题", body["filename"])
    body = tool("rename_task", {"task_id": task5, "title": ""})
    check("mcp rename_task blank restores original", body["filename"] == "qa.wav", json.dumps(body, ensure_ascii=False))

    r = mcp("tools/call", {"name": "rename_speakers", "arguments": {"task_id": task5, "names": {"S99": "x"}}})
    check("mcp tool error is isError", r.json()["result"].get("isError") is True)
    r = mcp("tools/call", {"name": "get_task", "arguments": {"task_id": task5}}, tok=other_tok)
    check("mcp hides other users' tasks", r.json()["result"].get("isError") is True)
    r = mcp("bogus/method")
    check("mcp unknown method", r.json()["error"]["code"] == -32601)
    r = requests.get(f"{BASE}/mcp", headers=AUTH)
    check("mcp get 405 (no sse)", r.status_code == 405)

    # -- search: 纪要关键词 / 说话人 / 文件名 ----------------------------
    print("[search]")
    r = requests.get(f"{BASE}/api/tasks", params={"search": "MOCK_MINUTES_OK"}, headers=AUTH).json()
    check("minutes keyword hits summarized tasks", [t["id"] for t in r["tasks"]] == [task5],
          str([t["id"] for t in r["tasks"]]))   # task1/task2 已被 bulk delete，仅 task5 带纪要
    r = requests.get(f"{BASE}/api/tasks", params={"search": "李雷"}, headers=AUTH).json()
    check("transcript-only word does not match", r["tasks"] == [])   # 李雷只在转写原文，不在纪要/说话人——验证搜索边界
    r = requests.get(f"{BASE}/api/tasks", params={"search": "张帆"}, headers=AUTH).json()
    check("speaker name hits named task only", [t["id"] for t in r["tasks"]] == [task5], str([t["id"] for t in r["tasks"]]))
    r = requests.get(f"{BASE}/api/tasks", params={"search": "qa.wav"}, headers=AUTH).json()
    check("filename search still works", [t["id"] for t in r["tasks"]] == [task5])
    r = requests.get(f"{BASE}/api/tasks", params={"search": "根本没有这个词xyzzy"}, headers=AUTH).json()
    check("no match returns empty", r["tasks"] == [])
    body = tool("list_tasks", {"search": "张帆"})
    check("mcp list_tasks search", any(t["id"] == task5 for t in body["tasks"]) and len(body["tasks"]) == 1)

    # -- 管理控制台 -------------------------------------------------------
    print("[admin]")
    r = requests.get(f"{BASE}/admin")
    check("admin page served", r.status_code == 200 and "管理控制台" in r.text)
    # 子路径部署（/meeting/）下页面不能写根绝对路径的请求，否则打到宿主站点而不是本服务
    check("admin page has no root-absolute fetch", 'fetch("/' not in r.text and "fetch(API + " in r.text)
    r = requests.get(f"{BASE}/api/admin/overview")
    check("admin api requires auth", r.status_code == 401)
    r = requests.get(f"{BASE}/api/admin/overview", headers=AUTH)
    check("non-admin denied", r.status_code == 403, r.text[:120])

    r = requests.post(f"{BASE}/api/auth/register", json={"username": "admin1", "password": "secret123"})
    check("MTD_ADMIN_USERS user registers as admin", r.status_code == 200 and r.json().get("is_admin") is True, r.text[:120])
    ADMIN = {"Authorization": f"Bearer {r.json()['token']}"}
    r = requests.get(f"{BASE}/api/admin/overview", headers=ADMIN)
    check("admin overview ok", r.status_code == 200, r.text[:120])
    ov = r.json()
    check("overview shape", ov["auth_mode"] == "local" and ov["llm_configured"] is True and ov["by_status"]["ready"] >= 1, json.dumps(ov)[:200])
    workers = {w["worker_id"]: w for w in ov["workers"]}
    check("worker registry tracks polls", {"w3", "w4", "w5"} <= set(workers), str(sorted(workers)))
    check("worker counters from result/failure", workers["w3"]["tasks_failed"] == 1 and workers["w5"]["tasks_done"] == 1,
          json.dumps({k: workers[k] for k in ("w3", "w5")}))
    check("recent poll reads as idle (no live lease)", all(w["status"] == "idle" and w["online"] for w in workers.values()),
          str({k: v["status"] for k, v in workers.items()}))

    # 忙碌判定：worker 处理期间不轮询，靠「持有有效租约」识别——认领后立刻查
    r = requests.post(f"{BASE}/api/tasks", params={"filename": "busy.wav"}, data=make_wav(1), headers=AUTH)
    busy_id = r.json()["task_id"]
    claimed = None
    for _ in range(8):
        claimed = requests.post(f"{BASE}/worker/claim", params={"worker_id": "wbusy"}, headers=WKEY).json()["task"]
        if claimed and claimed["id"] == busy_id:
            break
        time.sleep(0.1)
    check("claimed busy task", claimed and claimed["id"] == busy_id, json.dumps(claimed))
    w = {x["worker_id"]: x for x in requests.get(f"{BASE}/api/admin/overview", headers=ADMIN).json()["workers"]}["wbusy"]
    check("busy worker shows current task", w["status"] == "busy" and w["current"] and w["current"]["id"] == busy_id
          and w["current"]["owner"] == user and w["online"] is True, json.dumps(w))

    r = requests.get(f"{BASE}/api/admin/tasks", headers=ADMIN).json()
    check("admin sees other users' tasks", any(t["owner"] == user for t in r["tasks"]))
    users = requests.get(f"{BASE}/api/admin/users", headers=ADMIN).json()["users"]
    by_name = {u["username"]: u for u in users}
    check("users list aggregates", by_name[user]["task_count"] >= 2 and by_name[user]["bytes"] > 0 and by_name[user]["role"] == "user", json.dumps(by_name[user]))
    check("admin flagged in users list", by_name["admin1"]["role"] == "admin" and by_name["admin1"]["admin_until"])
    r = requests.get(f"{BASE}/api/admin/tasks", params={"user_id": by_name[user]["id"], "status": "ready"}, headers=ADMIN).json()
    check("admin task filter user+status", r["tasks"] and all(t["owner"] == user and t["status"] == "ready" for t in r["tasks"]))
    r = requests.get(f"{BASE}/api/admin/tasks/{task5}", headers=ADMIN)
    check("admin reads any task detail", r.status_code == 200 and r.json()["owner"] == user and r.json()["summary"]["summary_text"] == MOCK_SUMMARY)

    requests.post(f"{BASE}/worker/tasks/{busy_id}/failure", headers=WKEY, json={"error": "boom"})
    r = requests.post(f"{BASE}/api/admin/tasks/{busy_id}/requeue", headers=ADMIN)
    check("admin requeues failed task", r.status_code == 200 and r.json()["status"] == "pending", r.text[:120])
    r = requests.post(f"{BASE}/api/admin/tasks/{busy_id}/requeue", headers=ADMIN)
    check("admin requeue non-failed rejected", r.status_code == 409)

    uid = by_name[user]["id"]
    r = requests.post(f"{BASE}/api/admin/users/{uid}/disable", headers=ADMIN)
    check("admin disables user", r.status_code == 200 and r.json()["disabled"] is True)
    r = requests.get(f"{BASE}/api/tasks", headers=AUTH)
    check("disabled user token rejected", r.status_code == 401)
    r = requests.post(f"{BASE}/api/auth/login", json={"username": user, "password": "secret123"})
    check("disabled user cannot login", r.status_code == 403, r.text[:120])
    r = mcp("ping", tok=token)
    check("disabled user rejected on mcp too", r.status_code == 401)
    r = requests.post(f"{BASE}/api/admin/users/{by_name['admin1']['id']}/disable", headers=ADMIN)
    check("cannot disable self", r.status_code == 400)
    r = requests.post(f"{BASE}/api/admin/users/{uid}/enable", headers=ADMIN)
    check("admin re-enables user", r.status_code == 200)
    r = requests.get(f"{BASE}/api/tasks", headers=AUTH)
    check("re-enabled token works again", r.status_code == 200)

    # 管理员会话有效期：把 admin_until 拨到过去，管理接口必须拒绝，重新登录后恢复
    con = sqlite3.connect(DATA_DIR / "app.db")
    con.execute("UPDATE users SET admin_until = '2000-01-01T00:00:00+00:00' WHERE username = 'admin1'")
    con.commit()
    con.close()
    r = requests.get(f"{BASE}/api/admin/overview", headers=ADMIN)
    check("expired admin session denied", r.status_code == 403, r.text[:120])
    r = requests.post(f"{BASE}/api/auth/login", json={"username": "admin1", "password": "secret123"})
    check("re-login refreshes admin session", r.status_code == 200 and r.json()["is_admin"] is True)
    r = requests.get(f"{BASE}/api/admin/overview", headers=ADMIN)
    check("admin session valid after re-login", r.status_code == 200)

    r = requests.delete(f"{BASE}/api/admin/tasks/{busy_id}", headers=ADMIN)
    check("admin deletes any task", r.status_code == 200 and r.json()["deleted"] == busy_id)
    r = requests.get(f"{BASE}/api/tasks/{busy_id}", headers=AUTH)
    check("admin-deleted task gone for owner", r.status_code == 404)
    r = requests.post(f"{BASE}/api/admin/users/{uid}/disable", headers=AUTH)
    check("non-admin cannot disable", r.status_code == 403)

    # -- 分享链接（公开只读页） --------------------------------------------
    print("[share]")
    r = requests.post(f"{BASE}/api/tasks/{task5}/share", headers={"Authorization": f"Bearer {other_tok}"}, json={})
    check("cross-user share forbidden", r.status_code == 403)
    r = requests.post(f"{BASE}/api/tasks/{task4}/share", headers=AUTH, json={})
    check("share non-ready rejected", r.status_code == 409, r.text[:120])
    r = requests.post(f"{BASE}/api/tasks/{task5}/share", headers=AUTH, json={})
    stok = r.json().get("share_token", "")
    check("share created", r.status_code == 200 and len(stok) >= 32, r.text[:120])
    r = requests.get(f"{BASE}/api/tasks/{task5}", headers=AUTH).json()
    check("owner payload carries share state",
          r["share"]["active"] is True and r["share"]["token"] == stok and r["share"]["views"] == 0, json.dumps(r.get("share"))[:160])

    r = requests.get(f"{BASE}/share/{stok}")
    check("share page served", r.status_code == 200 and "分享" in r.text)
    check("share page has no root-absolute fetch", 'fetch("/' not in r.text)
    # .hidden 必须有样式规则：否则「正在加载」与「链接已失效」两个块永远同时可见（生产事故 2026-12-15）
    check("share page hides inert blocks (has .hidden rule)", ".hidden{display:none" in r.text.replace(" ", ""))
    r = requests.get(f"{BASE}/api/share/{stok}")
    d = r.json()
    check("public share payload has minutes", r.status_code == 200 and d["summary"]["summary_text"] == MOCK_SUMMARY, r.text[:120])
    check("share payload hides identity+transcript by default",
          "transcript" not in d and "id" not in d and "owner" not in d, json.dumps(sorted(d.keys())))
    check("share views bumped", d["views"] >= 1)
    r = requests.get(f"{BASE}/api/tasks", headers={"Authorization": f"Bearer {stok}"})
    check("share token is not a user token", r.status_code == 401)

    r = requests.post(f"{BASE}/api/tasks/{task5}/share", headers=AUTH, json={"include_transcript": True})
    check("re-share keeps token, flips transcript", r.json()["share_token"] == stok and r.json()["include_transcript"] is True, r.text[:120])
    d = requests.get(f"{BASE}/api/share/{stok}").json()
    check("transcript included when enabled", len(d.get("transcript", {}).get("segments", [])) == 3)

    r = requests.get(f"{BASE}/api/share/{'nope' * 16}")
    check("bad share token 404", r.status_code == 404)
    r = requests.delete(f"{BASE}/api/tasks/{task5}/share", headers=AUTH)
    check("share revoked", r.status_code == 200)
    r = requests.get(f"{BASE}/api/share/{stok}")
    check("revoked link 404", r.status_code == 404)
    r = requests.delete(f"{BASE}/api/tasks/{task5}/share", headers=AUTH)
    check("revoke twice 404", r.status_code == 404)
    stok2 = requests.post(f"{BASE}/api/tasks/{task5}/share", headers=AUTH, json={}).json()["share_token"]
    check("re-create issues fresh token", stok2 and stok2 != stok)

    r = mcp("tools/list")
    check("mcp tool catalog grew to 10", len(r.json()["result"]["tools"]) == 10, str(len(r.json()["result"]["tools"])))
    r = mcp("tools/call", {"name": "create_share_link", "arguments": {"task_id": task5}})
    body = json.loads(r.json()["result"]["content"][0]["text"])
    check("mcp create_share_link", r.json()["result"].get("isError") is not True and body["share_token"] and "/share/" in body["hint"])
    r = mcp("tools/call", {"name": "revoke_share_link", "arguments": {"task_id": task5}})
    check("mcp revoke_share_link", json.loads(r.json()["result"]["content"][0]["text"])["revoked"] is True)


if __name__ == "__main__":
    main()
