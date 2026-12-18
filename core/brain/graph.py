"""
AURA Brain — Async agentic orchestrator with:
- Structured long-term memory + hybrid retrieval + rolling conversation summaries
- OpenRouter (default) / OpenAI / Groq / Ollama tool-calling loop via pure httpx
- Real token-by-token SSE streaming (`astream`) + live tool progress events
- Research tools: Firecrawl (web_search, scrape_webpage), arXiv, Semantic Scholar
- Emotion tag extraction, DSML tag scrubbing & background memory consolidation
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

import httpx

from core.services.avatar_tools import (
    AVATAR_EXPRESSION_TOOL,
    execute_avatar_expression_tool,
    infer_expression_beats,
    normalize_expressions,
)
from core.services.db import db
from core.services.db_common import DEFAULT_MODEL
from core.services.engine import memory_engine
from core.services.memory import memory_service
from core.services.prompter import prompter
from core.services.rag import rag_service
from core.services.research import RESEARCH_TOOL_SCHEMAS, execute_research_tool
from core.services.settings import settings_service

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = int(os.getenv("AURA_MAX_TOOL_CALLS", "10"))
MAX_TOOL_ROUNDS = int(os.getenv("AURA_MAX_TOOL_ROUNDS", "5"))

# Voice turns only trigger research tool-probe when the user asks to search/browse;
# normal spoken chat streams directly from OpenRouter on turn 1 for <350ms TTFT.
_VOICE_RESEARCH_RE = re.compile(
    r"\b(cari|search|paper|jurnal|artikel|arxiv|semantic\s+scholar|firecrawl|scrape|web|internet|situs|link|url|referensi|literatur|sitasi|terbaru|berita)\b",
    re.IGNORECASE,
)

_http_client: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=180.0, write=15.0, pool=10.0),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
    return _http_client


# Scrub any leaked raw DeepSeek DSML / XML tool-call / reasoning markup
_THINK_BLOCK_RE = re.compile(r"<(think|thought)>[\s\S]*?</\1>", re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<(think|thought)>[\s\S]*$", re.IGNORECASE)
_DSML_RE = re.compile(r"<[｜|]DSML[｜|][\s\S]*$", re.IGNORECASE)
_XML_TOOL_RE = re.compile(r"<(function_calls|tool_call|invoke)[\s\S]*$", re.IGNORECASE)
_STREAM_SENTENCE_BOUNDARY_RE = re.compile(r"^(.*?[.!?。！？])\s+(.*)$", re.DOTALL)
_OPEN_THINK_TAGS = ("<think>", "<thought>")


class _ReasoningStreamFilter:
    """
    Stateful streaming filter that strips `<think>...</think>` and `<thought>...</thought>`
    blocks (including tags split across SSE chunks and unclosed blocks at EOF).
    """

    def __init__(self) -> None:
        self._in_think = False
        self._close_tag = "</think>"
        self._buf = ""
        self._emitted_visible = False

    @staticmethod
    def _is_tag_prefix(candidate: str, tags: tuple[str, ...]) -> bool:
        low = candidate.lower()
        return any(tag.startswith(low) for tag in tags)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out_parts: list[str] = []

        while self._buf:
            if self._in_think:
                low = self._buf.lower()
                close_idx = low.find(self._close_tag)
                if close_idx != -1:
                    self._buf = self._buf[close_idx + len(self._close_tag) :]
                    self._in_think = False
                    if not self._emitted_visible:
                        self._buf = self._buf.lstrip()
                    continue
                keep = len(self._close_tag) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break
            else:
                lt_idx = self._buf.find("<")
                if lt_idx == -1:
                    out_parts.append(self._buf)
                    self._buf = ""
                    break
                if lt_idx > 0:
                    out_parts.append(self._buf[:lt_idx])
                    self._buf = self._buf[lt_idx:]

                low = self._buf.lower()
                matched_open = next((t for t in _OPEN_THINK_TAGS if low.startswith(t)), None)
                if matched_open:
                    self._buf = self._buf[len(matched_open) :]
                    self._in_think = True
                    self._close_tag = "</" + matched_open[1:]
                    continue

                if self._is_tag_prefix(self._buf, _OPEN_THINK_TAGS):
                    break

                out_parts.append(self._buf[0])
                self._buf = self._buf[1:]

        out = "".join(out_parts)
        if not self._emitted_visible and out:
            out = out.lstrip()
        if out:
            self._emitted_visible = True
        return out

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        out = self._buf
        self._buf = ""
        if not self._emitted_visible and out:
            out = out.lstrip()
        if out:
            self._emitted_visible = True
        return out


@dataclass
class _Message:
    content: str
    role: str = "assistant"


def _scrub_leaked_markup(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    cleaned = _DSML_RE.sub("", cleaned)
    cleaned = _XML_TOOL_RE.sub("", cleaned)
    return cleaned.strip()


def _parse_emotion_and_text(content: str) -> tuple[str, str]:
    content = _scrub_leaked_markup(content)
    if not content:
        return "neutral", ""
    match = re.search(r"\[([^\]]{1,40})\]", content)
    if not match:
        return "neutral", content.strip()
    raw_tag = match.group(1).strip().lower()
    emotion = raw_tag.split(",")[0].strip() if "," in raw_tag else raw_tag
    cleaned = (content[: match.start()] + content[match.end() :]).strip()
    return emotion or "neutral", cleaned


async def _get_llm_config() -> dict[str, Any]:
    cfg = await settings_service.get_settings()
    keys = await settings_service.get_api_keys()

    provider = (cfg.get("provider") or "openrouter").lower()
    model = cfg.get("model") or os.getenv("DEFAULT_LLM_MODEL", DEFAULT_MODEL)
    temperature = float(cfg.get("temperature", 0.7))

    api_key = None
    base_url = "https://api.openai.com/v1"
    headers = {"Content-Type": "application/json"}

    if provider == "openrouter":
        api_key = keys.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY")
        base_url = "https://openrouter.ai/api/v1"
        headers["HTTP-Referer"] = "http://localhost:5173"
        headers["X-Title"] = "Project AURA - ASE Lab"
    elif provider == "groq":
        api_key = keys.get("groq_api_key") or os.getenv("GROQ_API_KEY")
        base_url = "https://api.groq.com/openai/v1"
    elif provider == "ollama":
        api_key = "ollama"
        ollama_base = keys.get("ollama_base_url") or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        base_url = f"{ollama_base.rstrip('/')}/v1"
    else:
        api_key = os.getenv("OPENAI_API_KEY") or keys.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY")
        if not os.getenv("OPENAI_API_KEY") and api_key:
            base_url = "https://openrouter.ai/api/v1"

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    return {
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "headers": headers,
        "model": model,
        "temperature": temperature,
    }


async def _chat_completion(
    client: httpx.AsyncClient,
    llm_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": llm_cfg["model"],
        "messages": messages,
        "temperature": llm_cfg["temperature"],
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
        payload["parallel_tool_calls"] = True

    resp = await client.post(
        f"{llm_cfg['base_url']}/chat/completions",
        headers=llm_cfg["headers"],
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


async def _stream_completion_round(
    client: httpx.AsyncClient,
    llm_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: str = "auto",
) -> AsyncIterator[dict[str, Any]]:
    """
    Single-pass SSE streaming round that yields live text deltas AND accumulates
    OpenAI-compatible `tool_calls` (including `set_avatar_expression` and research tools).
    """
    payload: dict[str, Any] = {
        "model": llm_cfg["model"],
        "messages": messages,
        "temperature": llm_cfg["temperature"],
        "stream": True,
    }
    base_url_lower = str(llm_cfg.get("base_url", "")).lower()
    model_lower = str(llm_cfg.get("model", "")).lower()
    reasoning_key: Optional[str] = None
    if "openrouter.ai" in base_url_lower:
        if "deepseek" in model_lower:
            payload["reasoning"] = {"effort": "none", "exclude": True}
        else:
            payload["reasoning"] = {"exclude": True}
        reasoning_key = "reasoning"
    elif "api.groq.com" in base_url_lower:
        payload["include_reasoning"] = False
        reasoning_key = "include_reasoning"
    elif "deepseek" in model_lower:
        payload["reasoning"] = {"effort": "none", "exclude": True}
        reasoning_key = "reasoning"

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice
        if tool_choice != "none":
            payload["parallel_tool_calls"] = True

    tool_calls_acc: dict[int, dict[str, Any]] = {}
    avatar_tool_notified = False
    yielded_any = False

    while True:
        try:
            async with client.stream(
                "POST",
                f"{llm_cfg['base_url']}/chat/completions",
                headers=llm_cfg["headers"],
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    if delta.get("tool_calls"):
                        for tc in delta["tool_calls"]:
                            idx = int(tc.get("index", 0))
                            entry = tool_calls_acc.setdefault(
                                idx,
                                {
                                    "id": tc.get("id") or f"call_{idx}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += fn["name"]
                                if entry["function"]["name"] == "set_avatar_expression" and not avatar_tool_notified:
                                    avatar_tool_notified = True
                                    yielded_any = True
                                    yield {"kind": "avatar_tool_pending"}
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += fn["arguments"]

                    content = delta.get("content")
                    if content:
                        yielded_any = True
                        yield {"kind": "delta", "text": content}
            break
        except httpx.HTTPStatusError as http_err:
            status_code = http_err.response.status_code if http_err.response is not None else None
            if not yielded_any and reasoning_key and status_code in (400, 422):
                logger.warning(
                    f"Provider rejected '{reasoning_key}' (HTTP {status_code}); retrying stream without it."
                )
                payload.pop(reasoning_key, None)
                reasoning_key = None
                continue
            raise

    if tool_calls_acc:
        ordered = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
        yield {"kind": "tool_calls", "tool_calls": ordered}


async def _stream_chat_completion(
    client: httpx.AsyncClient,
    llm_cfg: dict[str, Any],
    messages: list[dict[str, Any]],
) -> AsyncIterator[str]:
    """Stream text deltas token-by-token from an OpenAI-compatible SSE endpoint."""
    async for item in _stream_completion_round(client, llm_cfg, messages, tools=None):
        if item["kind"] == "delta":
            yield item["text"]


def _dedupe_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for s in sources:
        key = s.get("url") or s.get("title") or ""
        if key and key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


class AuraBrain:
    async def _prepare_context(
        self, initial_state: dict[str, Any]
    ) -> tuple[str, str, str, str, list[dict[str, Any]], list[dict[str, Any]]]:
        messages_in = initial_state.get("messages") or []
        user_text = ""
        for m in reversed(messages_in):
            if isinstance(m, dict) and m.get("role") == "user":
                user_text = str(m.get("content", ""))
                break
            if hasattr(m, "content") and getattr(m, "role", "user") in ("user", "human"):
                user_text = str(m.content)
                break

        conversation_id = str(initial_state.get("conversation_id") or "default")
        identity = str(initial_state.get("identity") or "anonymous")
        mode = str(initial_state.get("mode") or "text")

        history_task = (
            memory_service.get_history(conversation_id, n=16)
            if conversation_id != "default"
            else asyncio.sleep(0, result=[])
        )
        facts_task = memory_service.get_long_term_memories(identity, limit=15)
        relevant_task = memory_service.search(user_text, limit=5, identity=identity)
        summary_task = (
            memory_service.get_conversation_summary(conversation_id)
            if conversation_id != "default"
            else asyncio.sleep(0, result="")
        )
        rag_task = rag_service.asearch_with_metadata(user_text, limit=3)

        history, facts, relevant_memories, summary, rag_hits = await asyncio.gather(
            history_task, facts_task, relevant_task, summary_task, rag_task
        )

        rag_blocks = [
            f"[From {hit['source']} (relevance={hit.get('score', 0):.2f})]:\n{hit['content']}"
            for hit in (rag_hits or [])
        ]

        system_prompt = await prompter.build_system_prompt(
            mode=mode,
            facts=facts,
            memories=relevant_memories,
            summary=summary,
            documents=rag_blocks,
        )
        system_prompt += (
            "\n\n[RESEARCH GUIDELINES]\n"
            "- Lakukan pencarian sebanyak yang benar-benar diperlukan untuk menjawab secara mendalam, tetapi hindari mengulang kueri yang sama.\n"
            "- Setelah bukti cukup, langsung sintesis jawaban akhir yang terstruktur dalam Bahasa Indonesia.\n"
            "- Jangan pernah menulis tag tool XML/DSML mentah di dalam teks jawaban."
        )

        oai_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for h in history:
            oai_messages.append({"role": h["role"], "content": h["content"]})
        if not history or history[-1].get("role") != "user" or history[-1].get("content") != user_text:
            oai_messages.append({"role": "user", "content": user_text})

        return user_text, conversation_id, identity, mode, oai_messages, (rag_hits or [])

    async def _persist_turn(
        self,
        conversation_id: str,
        identity: str,
        user_text: str,
        clean_text: str,
        emotion: str,
        unique_sources: list[dict[str, Any]],
    ) -> None:
        if conversation_id == "default":
            return
        try:
            await memory_service.add_interaction(
                conversation_id=conversation_id,
                user_text="",
                assistant_text=clean_text,
                assistant_emotion=emotion,
                sources=unique_sources,
            )
            convo = await memory_service.get_conversation(conversation_id)
            if convo and (convo.title in ("New Chat", "New Conversation", None, "")):
                short_title = user_text.strip()[:48] + ("…" if len(user_text.strip()) > 48 else "")
                await memory_service.update_conversation(conversation_id, title=short_title or "Chat")
        except Exception as e:
            logger.warning(f"Post-turn persistence failed: {e}")

    async def astream(self, initial_state: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """
        Real streaming generator yielding structured SSE events:
        - {"type": "status", "message": "..."}
        - {"type": "tool", "tool": {...}}
        - {"type": "sources", "sources": [...]}
        - {"type": "emotion", "emotion": "..."}
        - {"type": "token", "text": "..."}
        - {"type": "done", "conversation_id": "..."}
        """
        user_text, conversation_id, identity, mode, oai_messages, rag_hits = await self._prepare_context(initial_state)
        llm_cfg = await _get_llm_config()

        if not llm_cfg["api_key"]:
            fallback = (
                "API key OpenRouter belum diatur. Tambahkan OPENROUTER_API_KEY di file .env "
                "atau lewat menu API Keys di dashboard ya!"
            )
            yield {"type": "emotion", "emotion": "confused"}
            yield {"type": "token", "text": fallback}
            yield {"type": "done", "conversation_id": conversation_id}
            return

        tools_used: list[dict[str, Any]] = []
        collected_sources: list[dict[str, Any]] = []
        if rag_hits:
            rag_tool = {
                "name": "knowledge_base",
                "args": {"query": user_text[:80], "matches": len(rag_hits)},
                "ok": True,
            }
            tools_used.append(rag_tool)
            yield {"type": "tool", "tool": rag_tool}
            for hit in rag_hits:
                collected_sources.append(
                    {
                        "type": "knowledge_base",
                        "title": hit["source"],
                        "url": "",
                        "snippet": (hit.get("content") or "")[:220],
                    }
                )
        seen_calls: set[tuple[str, str]] = set()
        direct_answer: Optional[str] = None

        # Persist user message immediately so the conversation is never lost if interrupted
        if conversation_id != "default" and user_text.strip():
            try:
                await memory_service.add_interaction(
                    conversation_id=conversation_id,
                    user_text=user_text,
                    assistant_text=None,
                )
                convo = await memory_service.get_conversation(conversation_id)
                if convo and (convo.title in ("New Chat", "New Conversation", None, "")):
                    short_title = user_text.strip()[:48] + ("…" if len(user_text.strip()) > 48 else "")
                    await memory_service.update_conversation(conversation_id, title=short_title or "Chat")
            except Exception as e:
                logger.warning(f"Early user message persistence failed: {e}")

        client = _get_http_client()
        use_avatar_tool = mode == "voice"
        use_research_tools = (mode != "voice") or bool(_VOICE_RESEARCH_RE.search(user_text))

        # Single-pass streaming tool loop:
        # - Voice mode: `set_avatar_expression` offered optionally on round 0 (max 1 call/turn)
        #   + research tools when needed. Never force `tool_choice="required"`.
        # - Text chat: research tools only (no Live2D avatar expression tool).
        full_emitted_parts: list[str] = []
        primary_emotion = "neutral"
        expression_triggered = False
        auto_expr_mode = False
        auto_expr_buf = ""
        auto_beats_emitted = 0
        last_auto_expressions: list[str] = []
        has_tool_history = False
        round_idx = 0

        def _drain_auto_expression_events(
            *, force_flush: bool = False, suppress: bool = False
        ) -> list[dict[str, Any]]:
            nonlocal expression_triggered, auto_expr_mode, primary_emotion
            nonlocal auto_expr_buf, auto_beats_emitted, last_auto_expressions

            if not use_avatar_tool or suppress or auto_beats_emitted >= 3:
                return []
            if expression_triggered and not auto_expr_mode:
                return []

            out_events: list[dict[str, Any]] = []

            def _emit_from_sentences(sentences_to_check: list[str]) -> None:
                nonlocal expression_triggered, auto_expr_mode, primary_emotion
                nonlocal auto_beats_emitted, last_auto_expressions
                for sent in sentences_to_check:
                    if auto_beats_emitted >= 3:
                        break
                    beats = infer_expression_beats(
                        sent,
                        user_text=user_text if auto_beats_emitted == 0 else "",
                        max_beats=3 - auto_beats_emitted,
                        include_first_cue=(auto_beats_emitted > 0),
                    )
                    for beat in beats:
                        if auto_beats_emitted >= 3:
                            break
                        if auto_beats_emitted > 0 and beat["expressions"] == last_auto_expressions:
                            continue
                        ev_expr: dict[str, Any] = {
                            "type": "expression",
                            "expressions": beat["expressions"],
                            "duration": beat["duration"],
                        }
                        if auto_beats_emitted > 0 and beat.get("cue"):
                            ev_expr["cue"] = beat["cue"]
                        out_events.append(ev_expr)
                        if auto_beats_emitted == 0:
                            primary_emotion = beat["expressions"][0]
                            expression_triggered = True
                            auto_expr_mode = True
                            out_events.append({"type": "emotion", "emotion": primary_emotion})
                        last_auto_expressions = beat["expressions"]
                        auto_beats_emitted += 1

            completed_sentences: list[str] = []
            while True:
                m = _STREAM_SENTENCE_BOUNDARY_RE.match(auto_expr_buf)
                if not m:
                    break
                sent = m.group(1).strip()
                auto_expr_buf = m.group(2)
                if sent:
                    completed_sentences.append(sent)

            if completed_sentences:
                _emit_from_sentences(completed_sentences)

            if force_flush and auto_expr_buf.strip() and auto_beats_emitted < 3:
                remaining_text = auto_expr_buf.strip()
                auto_expr_buf = ""
                _emit_from_sentences([remaining_text])

            return out_events

        while round_idx <= MAX_TOOL_ROUNDS:
            tool_choice = "auto"
            round_tools: list[dict[str, Any]] = []
            if use_avatar_tool and not expression_triggered and round_idx == 0:
                round_tools.append(AVATAR_EXPRESSION_TOOL)
            if use_research_tools:
                round_tools.extend(RESEARCH_TOOL_SCHEMAS)

            if round_idx < MAX_TOOL_ROUNDS and len(tools_used) < MAX_TOOL_CALLS:
                if round_tools:
                    active_tools = round_tools
                elif has_tool_history and use_research_tools:
                    # Keep research tool schema present with tool_choice="none" so providers
                    # never reject or empty-reply when role="tool" messages are in history.
                    active_tools = list(RESEARCH_TOOL_SCHEMAS)
                    tool_choice = "none"
                else:
                    active_tools = None
            elif has_tool_history and use_research_tools:
                active_tools = list(RESEARCH_TOOL_SCHEMAS)
                tool_choice = "none"
            else:
                active_tools = None

            if use_research_tools:
                yield {
                    "type": "status",
                    "message": (
                        "Menganalisis & mencari referensi..."
                        if round_idx == 0
                        else f"Melanjutkan riset (tahap {round_idx + 1})..."
                    ),
                }

            round_raw = ""
            round_tool_calls: list[dict[str, Any]] = []
            round_has_avatar_tool = False
            emotion_header_checked = expression_triggered
            header_buf = ""
            think_filter = _ReasoningStreamFilter()

            try:
                async for item in _stream_completion_round(
                    client, llm_cfg, oai_messages, tools=active_tools, tool_choice=tool_choice
                ):
                    if item["kind"] == "avatar_tool_pending":
                        round_has_avatar_tool = True
                        continue
                    if item["kind"] == "tool_calls":
                        round_tool_calls = item["tool_calls"]
                        if any(
                            (tc.get("function") or {}).get("name") == "set_avatar_expression"
                            for tc in round_tool_calls
                        ):
                            round_has_avatar_tool = True
                        continue

                    delta = think_filter.feed(item["text"])
                    if not delta:
                        continue
                    round_raw += delta
                    if "DSML" in round_raw or "<function_calls" in round_raw:
                        break

                    if not emotion_header_checked:
                        header_buf += delta
                        if "]" in header_buf and header_buf.lstrip().startswith("["):
                            emo, rest = _parse_emotion_and_text(header_buf)
                            emotion_header_checked = True
                            if emo and emo != "neutral":
                                primary_emotion = emo
                                normalized = normalize_expressions(emo)
                                if use_avatar_tool and normalized and not expression_triggered:
                                    expression_triggered = True
                                    yield {"type": "expression", "expressions": normalized, "duration": 5.0}
                                    yield {"type": "emotion", "emotion": normalized[0]}
                            if rest:
                                yield {"type": "status", "message": ""}
                                full_emitted_parts.append(rest)
                                auto_expr_buf += rest
                                for auto_ev in _drain_auto_expression_events(suppress=round_has_avatar_tool):
                                    yield auto_ev
                                yield {"type": "token", "text": rest}
                            header_buf = ""
                        elif len(header_buf) > 28 and not header_buf.lstrip().startswith("["):
                            emotion_header_checked = True
                            yield {"type": "status", "message": ""}
                            full_emitted_parts.append(header_buf)
                            auto_expr_buf += header_buf
                            for auto_ev in _drain_auto_expression_events(suppress=round_has_avatar_tool):
                                yield auto_ev
                            yield {"type": "token", "text": header_buf}
                            header_buf = ""
                    else:
                        yield {"type": "status", "message": ""}
                        full_emitted_parts.append(delta)
                        auto_expr_buf += delta
                        for auto_ev in _drain_auto_expression_events(suppress=round_has_avatar_tool):
                            yield auto_ev
                        yield {"type": "token", "text": delta}

                tail_delta = think_filter.flush()
                if tail_delta and "DSML" not in round_raw and "<function_calls" not in round_raw:
                    round_raw += tail_delta
                    if not emotion_header_checked:
                        header_buf += tail_delta
                    else:
                        yield {"type": "status", "message": ""}
                        full_emitted_parts.append(tail_delta)
                        auto_expr_buf += tail_delta
                        for auto_ev in _drain_auto_expression_events(suppress=round_has_avatar_tool):
                            yield auto_ev
                        yield {"type": "token", "text": tail_delta}

                if not emotion_header_checked and header_buf:
                    emo, rest = _parse_emotion_and_text(header_buf)
                    if emo and emo != "neutral" and not expression_triggered:
                        normalized = normalize_expressions(emo)
                        if normalized:
                            primary_emotion = normalized[0]
                            if use_avatar_tool:
                                expression_triggered = True
                                yield {"type": "expression", "expressions": normalized, "duration": 5.0}
                                yield {"type": "emotion", "emotion": normalized[0]}
                    if rest:
                        yield {"type": "status", "message": ""}
                        full_emitted_parts.append(rest)
                        auto_expr_buf += rest
                        for auto_ev in _drain_auto_expression_events(suppress=round_has_avatar_tool):
                            yield auto_ev
                        yield {"type": "token", "text": rest}
            except Exception as stream_err:
                if active_tools is not None:
                    logger.warning(f"Tool-enabled stream failed ({stream_err}); retrying plain stream.")
                    use_research_tools = False
                    round_idx = MAX_TOOL_ROUNDS
                    continue
                raise

            if not round_tool_calls:
                break

            research_used = sum(
                1 for t in tools_used
                if t.get("name") not in ("set_avatar_expression", "knowledge_base")
            )
            remaining = MAX_TOOL_CALLS - research_used
            research_added = 0
            avatar_call_in_round = False
            filtered_calls: list[dict[str, Any]] = []
            for tc in round_tool_calls:
                fn = tc.get("function") or {}
                fn_name = fn.get("name", "")
                if fn_name == "set_avatar_expression":
                    if expression_triggered or avatar_call_in_round:
                        continue
                    avatar_call_in_round = True
                    filtered_calls.append(tc)
                    continue
                if research_added >= remaining:
                    continue
                sig = (fn_name, (fn.get("arguments") or "").strip().lower())
                if sig not in seen_calls:
                    seen_calls.add(sig)
                    filtered_calls.append(tc)
                    research_added += 1

            if not filtered_calls:
                break

            research_calls: list[dict[str, Any]] = []
            needs_followup = False

            for tc in filtered_calls:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args = {}

                if name == "set_avatar_expression":
                    expr_res = execute_avatar_expression_tool(args)
                    steps = expr_res.get("steps") or [
                        {
                            "expressions": expr_res["expressions"],
                            "duration": expr_res["duration"],
                            "cue": "",
                        }
                    ]
                    primary_emotion = expr_res["primary"]
                    expression_triggered = True
                    logger.info(f"[BRAIN] set_avatar_expression -> {steps}")
                    tool_info = {
                        "name": "set_avatar_expression",
                        "args": {"steps": steps} if len(steps) > 1 else {"expressions": steps[0]["expressions"], "duration": steps[0]["duration"]},
                        "ok": True,
                    }
                    tools_used.append(tool_info)
                    yield {"type": "tool", "tool": tool_info}
                    for step in steps:
                        ev_expr: dict[str, Any] = {
                            "type": "expression",
                            "expressions": step["expressions"],
                            "duration": step["duration"],
                        }
                        if step.get("cue"):
                            ev_expr["cue"] = step["cue"]
                        yield ev_expr
                    yield {"type": "emotion", "emotion": primary_emotion}
                else:
                    needs_followup = True
                    q = args.get("query") or args.get("url") or ""
                    friendly_tool = {
                        "search_arxiv_papers": "Searching arXiv",
                        "search_semantic_scholar": "Searching Semantic Scholar",
                        "web_search": "Searching web",
                        "scrape_webpage": "Reading webpage",
                    }.get(name, f"Running {name}")
                    yield {"type": "status", "message": f"{friendly_tool}: {q[:56]}"}
                    research_calls.append(tc)

            if research_calls:
                has_tool_history = True
                oai_messages.append(
                    {
                        "role": "assistant",
                        "content": _scrub_leaked_markup(round_raw) or "",
                        "tool_calls": research_calls,
                    }
                )

                async def _run_tc(tc_item: dict[str, Any]):
                    fn = tc_item.get("function") or {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        args = {}
                    result = await execute_research_tool(name, args)
                    return tc_item.get("id", ""), name, args, result

                results = await asyncio.gather(*[_run_tc(tc) for tc in research_calls])
                for tc_id, name, args, res in results:
                    tool_info = {"name": name, "args": args, "ok": res.get("ok", True)}
                    tools_used.append(tool_info)
                    yield {"type": "tool", "tool": tool_info}
                    collected_sources.extend(res.get("sources") or [])
                    db.add_log(
                        f"Research tool '{name}' executed (ok={res.get('ok')}) args={args}",
                        level="INFO",
                        source="research",
                    )
                    oai_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": name,
                            "content": res.get("summary", ""),
                        }
                    )

            already_spoke = bool(_scrub_leaked_markup("".join(full_emitted_parts)).strip())
            if not needs_followup and already_spoke:
                break
            round_idx += 1

        unique_sources = _dedupe_sources(collected_sources)
        if unique_sources:
            yield {"type": "sources", "sources": unique_sources}

        yield {"type": "status", "message": ""}
        final_clean = _scrub_leaked_markup("".join(full_emitted_parts))

        # Guaranteed non-empty fallback: if tool rounds ended with 0 visible text
        # (e.g., provider emitted only tool calls or DSML), retry once with plain messages.
        if not final_clean.strip():
            logger.warning("[BRAIN] Empty stream after tool rounds; running clean fallback stream.")
            plain_messages = [
                {"role": m["role"], "content": m["content"]}
                for m in oai_messages
                if m.get("role") in ("system", "user", "assistant")
                and not m.get("tool_calls")
                and m.get("content")
            ]
            if plain_messages and plain_messages[0].get("role") == "system":
                plain_messages[0] = {
                    "role": "system",
                    "content": (
                        plain_messages[0]["content"]
                        + "\n\n[DIRECT REPLY]\n"
                        "Langsung ucapkan jawaban final yang jelas untuk user tanpa memanggil tool apapun "
                        "dan tanpa menuliskan proses berpikir atau monolog internal."
                    ),
                }
            fallback_parts: list[str] = []
            fallback_think_filter = _ReasoningStreamFilter()
            try:
                async for item in _stream_completion_round(
                    client, llm_cfg, plain_messages, tools=None
                ):
                    if item["kind"] == "delta" and item["text"]:
                        clean_delta = fallback_think_filter.feed(item["text"])
                        if not clean_delta:
                            continue
                        if "DSML" in clean_delta or "<function_calls" in clean_delta:
                            break
                        fallback_parts.append(clean_delta)
                        auto_expr_buf += clean_delta
                        for auto_ev in _drain_auto_expression_events():
                            yield auto_ev
                        yield {"type": "token", "text": clean_delta}
                fb_tail = fallback_think_filter.flush()
                if fb_tail and "DSML" not in fb_tail and "<function_calls" not in fb_tail:
                    fallback_parts.append(fb_tail)
                    auto_expr_buf += fb_tail
                    for auto_ev in _drain_auto_expression_events():
                        yield auto_ev
                    yield {"type": "token", "text": fb_tail}
            except Exception as fb_err:
                logger.error(f"[BRAIN] Clean fallback stream failed: {fb_err}")
            final_clean = _scrub_leaked_markup("".join(fallback_parts))

        if use_avatar_tool and final_clean.strip():
            if not auto_expr_buf.strip() and not expression_triggered:
                auto_expr_buf = final_clean
            for auto_ev in _drain_auto_expression_events(force_flush=True):
                yield auto_ev

        final_emotion = primary_emotion or "neutral"
        if not expression_triggered:
            yield {"type": "emotion", "emotion": final_emotion}

        await self._persist_turn(
            conversation_id, identity, user_text, final_clean, final_emotion, unique_sources
        )
        yield {"type": "done", "conversation_id": conversation_id}

    async def ainvoke(self, initial_state: dict[str, Any], config: Optional[dict] = None) -> dict[str, Any]:
        """Non-streaming wrapper over `astream` for voice & sync callers."""
        mode = str(initial_state.get("mode") or "text")
        emotion = "neutral"
        tokens: list[str] = []
        sources: list[dict[str, Any]] = []
        tools_used: list[dict[str, Any]] = []

        async for ev in self.astream(initial_state):
            etype = ev.get("type")
            if etype == "emotion":
                emotion = ev.get("emotion", "neutral")
            elif etype == "token":
                tokens.append(ev.get("text", ""))
            elif etype == "sources":
                sources = ev.get("sources") or []
            elif etype == "tool":
                tools_used.append(ev.get("tool"))

        clean_text = _scrub_leaked_markup("".join(tokens))
        out_content = f"[{emotion}] {clean_text}" if mode == "voice" else clean_text
        return {
            "messages": [_Message(content=out_content)],
            "emotion": emotion,
            "sources": sources,
            "tools_used": tools_used,
        }


brain = AuraBrain()
