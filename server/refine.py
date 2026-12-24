"""Post-transcription refinement: built-in speaker statistics plus an
optional LLM summary and Q&A through any OpenAI-compatible chat-completions API.
"""

from __future__ import annotations

import os
import re

SUMMARY_PROMPT = (
    "你是一名专业的会议记录员。下面是一场会议/对话的带说话人标签的转写记录，"
    "格式为 [开始时间][说话人]内容[结束时间]。请用中文输出一份会议总结，结构如下：\n"
    "## 会议纪要\n按主题归纳的要点列表\n\n"
    "## 关键决定\n明确达成的决定（如无写「无」）\n\n"
    "## 待办事项\n- 事项（负责人，如有）\n\n"
    "只依据转写内容总结，不要编造。转写记录：\n\n"
)

QA_PROMPT = (
    "你是一名会议助手。下面是一场会议的带时间戳转写片段（格式 [mm:ss][说话人]内容）。"
    "请只依据这些片段回答用户的问题，不要编造片段中没有的内容。\n"
    "回答要求：\n"
    "1. 先直接给出答案；\n"
    "2. 答案中引用原话时标注时间戳，格式 [mm:ss]；\n"
    "3. 片段中没有足够信息时，明确说明「转写片段中未提及」。\n\n"
    "转写片段：\n\n{payload}\n\n用户的问题：{question}"
)

TITLE_PROMPT = (
    "请根据下面这份会议纪要，为这场会议生成一个简洁的中文标题。"
    "只输出标题内容本身，不超过 24 个字；不要包含日期（日期由系统自动添加），"
    "不要引号、句号、Markdown 或解释。标题应准确概括会议主题。\n\n会议纪要：\n\n"
)

LIVE_SUMMARY_PROMPT = (
    "你是一名会议记录员。下面是这场会议截至目前已经转写的内容（可能尚未结束）。"
    "请生成一份简洁、可持续更新的阶段性会议纪要，使用中文，结构如下：\n"
    "## 当前纪要\n按主题归纳目前讨论的要点\n\n"
    "## 关键决定\n目前明确达成的决定（如无写「暂无」）\n\n"
    "## 待办事项\n- 事项（负责人，如有）\n\n"
    "如果提供了上一版摘要和新转写片段，请基于上一版摘要整合新增内容，避免遗漏和重复。"
    "只依据转写内容总结，不要编造。\n\n{previous}转写记录：\n\n{payload}"
)

DEFAULT_MAX_CHARS = 24000
QA_MAX_PAYLOAD_CHARS = 12000
LIVE_SUMMARY_MAX_CHARS = 12000


def _truncate(text: str, max_chars: int) -> str:
    """Keep head + tail of over-long transcripts (beginnings and endings
    usually matter most; the middle is noted as omitted)."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.6)
    tail = max_chars - head
    return (
        text[:head]
        + "\n\n[……中间部分因长度限制省略……]\n\n"
        + text[-tail:]
    )


def speaker_stats(segments: list[dict], speaker_names: dict[str, str] | None = None) -> dict:
    names = speaker_names or {}
    per_speaker: dict[str, dict] = {}
    total = 0.0
    for seg in segments:
        dur = max(0.0, float(seg.get("end", 0)) - float(seg.get("start", 0)))
        total += dur
        entry = per_speaker.setdefault(
            seg.get("speaker", "?"),
            {
                "speaker": seg.get("speaker", "?"),
                "segments": 0,
                "speech_sec": 0.0,
                "name": names.get(seg.get("speaker", "?"), ""),
            },
        )
        entry["segments"] += 1
        entry["speech_sec"] += dur
    speakers = sorted(per_speaker.values(), key=lambda s: -s["speech_sec"])
    for entry in speakers:
        entry["speech_sec"] = round(entry["speech_sec"], 2)
        entry["share"] = round(entry["speech_sec"] / total, 3) if total > 0 else 0.0
    return {
        "speech_sec": round(total, 2),
        "speaker_count": len(speakers),
        "speakers": speakers,
    }


def apply_speaker_names(text: str, speaker_names: dict[str, str] | None) -> str:
    """Rewrite [S01]-style labels in a transcript to [名字] when a name is set."""
    if not speaker_names:
        return text
    mapping = {k: v for k, v in speaker_names.items() if v}
    if not mapping:
        return text
    return re.sub(
        r"\[(" + "|".join(re.escape(k) for k in mapping) + r")\]",
        lambda m: f"[{mapping[m.group(1)]}]",
        text,
    )


def llm_configured() -> bool:
    return bool(
        os.environ.get("MTD_LLM_BASE_URL", "").strip()
        and os.environ.get("MTD_LLM_API_KEY", "").strip()
        and os.environ.get("MTD_LLM_MODEL", "").strip()
    )


def _llm_chat(prompt: str, max_tokens_default: str = "131072", timeout: int | None = None) -> str:
    import requests

    base_url = os.environ.get("MTD_LLM_BASE_URL", "").strip()
    api_key = os.environ.get("MTD_LLM_API_KEY", "").strip()
    model = os.environ.get("MTD_LLM_MODEL", "").strip()
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            # thinking models burn budget on reasoning_content first; without an
            # explicit generous cap the API default can exhaust tokens before
            # producing any visible content (verified on glm-5.3-flash via q-api).
            # ceiling probed on q-api: max_tokens valid range is [1,131072] (glm-5.3-flash 128K max output)
            "max_tokens": int(os.environ.get("MTD_LLM_MAX_TOKENS", max_tokens_default)),
        },
        timeout=timeout if timeout is not None else int(os.environ.get("MTD_LLM_TIMEOUT", "300")),
    )
    resp.raise_for_status()
    content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
    if not content:
        raise RuntimeError("LLM returned empty content (all tokens spent on reasoning?)")
    return content


def _llm_summary(text: str) -> str:
    return _llm_chat(SUMMARY_PROMPT + text)


def _llm_title(summary_text: str) -> str:
    """Generate a short meeting title from the minutes; sanitize defensively."""
    title = _llm_chat(TITLE_PROMPT + summary_text).strip()
    title = title.splitlines()[0].strip() if title else ""
    title = re.sub(r"[*_`#]+", "", title)
    title = re.sub(r"^(?:会议)?标题\s*[:：]\s*", "", title)
    title = title.strip().strip("\"'“”‘’ ")
    title = re.sub(r"[。.!！?？]+$", "", title).strip()
    return title[:60]


def live_summary_text(segments: list[dict], previous: str | None = None,
                      max_chars: int | None = None) -> str:
    """Format live segments into a compact transcript for the rolling summary prompt."""
    names = {}
    lines = []
    for seg in segments:
        start = float(seg.get("start", 0) or 0)
        speaker = seg.get("speaker", "?")
        text = str(seg.get("text", "") or "").strip()
        if not text:
            continue
        lines.append(f"[{_fmt_ts(start)}][{speaker}]{text}")
    body = "\n".join(lines)
    limit = max_chars or int(os.environ.get("MTD_LIVE_SUMMARY_MAX_CHARS", str(LIVE_SUMMARY_MAX_CHARS)))
    if len(body) > limit:
        body = _truncate(body, limit)
    previous_block = ""
    if previous and previous.strip():
        previous_block = "上一版摘要：\n" + previous.strip() + "\n\n本次新增转写记录：\n"
    return body, previous_block


def _llm_live_summary(segments: list[dict], previous: str | None = None) -> str:
    body, previous_block = live_summary_text(segments, previous)
    prompt = LIVE_SUMMARY_PROMPT.format(previous=previous_block, payload=body)
    return _llm_chat(prompt)


# ------------------------------------------------------------------ Q&A

_CJK_PAIR = re.compile(r"[一-鿿]{2}")
_WORD = re.compile(r"[A-Za-z0-9_\-]{2,}")


def _question_terms(question: str) -> list[str]:
    """Chinese 2-grams plus latin/digit words — crude but dependency-free."""
    terms = _CJK_PAIR.findall(question)
    terms += _WORD.findall(question)
    seen: set[str] = set()
    out = []
    for t in terms:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def select_segments(question: str, segments: list[dict], max_chars: int = QA_MAX_PAYLOAD_CHARS) -> list[int]:
    """Pick indices of segments relevant to the question: keyword-overlap
    scoring, hits plus their neighbours, bounded by a character budget.
    Falls back to head+tail segments when nothing matches."""
    terms = _question_terms(question)
    scored: list[tuple[float, int]] = []
    for i, seg in enumerate(segments):
        text = seg.get("text", "") or ""
        score = 0.0
        for t in terms:
            if t in text:
                score += len(t)
        if score > 0:
            scored.append((score, i))
    if not scored:
        head = list(range(min(3, len(segments))))
        tail = list(range(max(0, len(segments) - 3), len(segments)))
        return sorted(set(head + tail))
    scored.sort(key=lambda p: -p[0])
    picked: set[int] = set()
    budget = 0
    for _, i in scored:
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(segments) and j not in picked:
                text = segments[j].get("text", "") or ""
                if budget + len(text) > max_chars and picked:
                    break
                picked.add(j)
                budget += len(text)
    return sorted(picked)


def _fmt_ts(sec: float) -> str:
    s = int(sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def answer_question(
    question: str,
    segments: list[dict],
    speaker_names: dict[str, str] | None = None,
) -> dict:
    """Answer a question about one meeting. LLM-backed when configured,
    keyword-matched segments as the local fallback."""
    names = speaker_names or {}
    indices = select_segments(question, segments)
    citations = [
        {
            "start": segments[i].get("start", 0),
            "end": segments[i].get("end", 0),
            "speaker": segments[i].get("speaker", "?"),
            "name": names.get(segments[i].get("speaker", "?"), ""),
            "text": segments[i].get("text", ""),
        }
        for i in indices
    ]
    if not llm_configured():
        return {"mode": "local", "answer": None, "citations": citations, "model": None}
    try:
        payload = "\n".join(
            f"[{_fmt_ts(c['start'])}][{c['name'] or c['speaker']}]{c['text']}"
            for c in citations
        )
        answer = _llm_chat(QA_PROMPT.format(payload=payload, question=question), "8192")
        return {"mode": "llm", "answer": answer, "citations": citations, "model": os.environ["MTD_LLM_MODEL"]}
    except Exception as exc:  # graceful degradation — citations are still useful
        return {
            "mode": "local",
            "answer": None,
            "citations": citations,
            "model": None,
            "llm_error": str(exc),
        }


def refine(
    transcript_text: str,
    segments: list[dict],
    speaker_names: dict[str, str] | None = None,
) -> dict:
    summary = {
        "stats": speaker_stats(segments, speaker_names),
        "summary_text": None,
        "llm_model": None,
        "auto_title": None,
    }
    if transcript_text.strip():
        payload_text = apply_speaker_names(transcript_text, speaker_names)
        if llm_configured():
            try:
                max_chars = int(os.environ.get("MTD_LLM_MAX_CHARS", str(DEFAULT_MAX_CHARS)))
                payload = _truncate(payload_text, max_chars)
                summary["summary_text"] = _llm_summary(payload)
                summary["llm_model"] = os.environ["MTD_LLM_MODEL"]
                try:
                    summary["auto_title"] = _llm_title(summary["summary_text"])
                except Exception as exc:  # title generation is best-effort
                    summary["title_error"] = str(exc)
            except Exception as exc:  # LLM is best-effort; transcript stays available
                summary["llm_error"] = str(exc)
    return summary
