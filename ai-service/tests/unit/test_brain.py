"""Unit tests for core.brain.graph (AuraBrain, emotion parsing, DSML scrubbing, RAG injection)."""
import pytest
from unittest.mock import AsyncMock, patch

from core.brain.graph import (
    AuraBrain,
    _dedupe_sources,
    _parse_emotion_and_text,
    _scrub_leaked_markup,
)


def test_parse_emotion_and_text():
    emotion, text = _parse_emotion_and_text("[happy] Halo dari ASE Lab!")
    assert emotion == "happy"
    assert text == "Halo dari ASE Lab!"

    emotion2, text2 = _parse_emotion_and_text("[excited, smile] Keren banget!")
    assert emotion2 == "excited"
    assert text2 == "Keren banget!"

    emotion3, text3 = _parse_emotion_and_text("Tanpa tag emosi.")
    assert emotion3 == "neutral"
    assert text3 == "Tanpa tag emosi."


def test_scrub_leaked_dsml_and_xml_markup():
    dirty = "[curious] Hasil riset.<｜DSML｜function_calls><invoke name='web_search'></invoke>"
    cleaned = _scrub_leaked_markup(dirty)
    assert "DSML" not in cleaned
    assert cleaned == "[curious] Hasil riset."

    dirty_xml = "Jawaban akhir.<function_calls><invoke>foo</invoke>"
    assert _scrub_leaked_markup(dirty_xml) == "Jawaban akhir."


def test_dedupe_sources():
    sources = [
        {"title": "Paper A", "url": "https://arxiv.org/abs/1"},
        {"title": "Paper A dup", "url": "https://arxiv.org/abs/1"},
        {"title": "Doc 1", "url": ""},
        {"title": "Doc 1", "url": ""},
    ]
    deduped = _dedupe_sources(sources)
    assert len(deduped) == 2


@pytest.mark.asyncio
async def test_brain_prepare_context_injects_rag_and_memory():
    brain = AuraBrain()
    with (
        patch("core.brain.graph.memory_service.get_history", new=AsyncMock(return_value=[])),
        patch("core.brain.graph.memory_service.get_long_term_memories", new=AsyncMock(return_value="- User riset LLM")),
        patch("core.brain.graph.memory_service.search", new=AsyncMock(return_value=["Topik sebelumnya: RAG"])),
        patch("core.brain.graph.memory_service.get_conversation_summary", new=AsyncMock(return_value="Ringkasan")),
        patch(
            "core.brain.graph.rag_service.asearch_with_metadata",
            new=AsyncMock(
                return_value=[{"source": "handbook.pdf", "content": "Koordinator ASE Lab: Dr. Bima", "score": 0.82}]
            ),
        ),
        patch("core.services.prompter.settings_service.get_settings", new=AsyncMock(return_value={"language": "id"})),
    ):
        user_text, conv_id, identity, mode, msgs, rag_hits = await brain._prepare_context(
            {
                "messages": [{"role": "user", "content": "Siapa koordinator ASE Lab?"}],
                "conversation_id": "default",
                "identity": "daffa",
                "mode": "text",
            }
        )
        assert user_text == "Siapa koordinator ASE Lab?"
        assert len(rag_hits) == 1
        sys_prompt = msgs[0]["content"]
        assert "[UPLOADED KNOWLEDGE BASE DOCUMENTS (RAG)]" in sys_prompt
        assert "handbook.pdf" in sys_prompt
        assert "Dr. Bima" in sys_prompt
        assert "User riset LLM" in sys_prompt


@pytest.mark.asyncio
async def test_brain_astream_emits_rag_source_and_expression_tool():
    brain = AuraBrain()

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        assert tools is not None
        assert tool_choice == "auto"
        assert any(t["function"]["name"] == "set_avatar_expression" for t in tools)
        yield {
            "kind": "tool_calls",
            "tool_calls": [
                {
                    "id": "call_expr_1",
                    "type": "function",
                    "function": {
                        "name": "set_avatar_expression",
                        "arguments": '{"expressions": ["Ghost", "SmileLock"], "duration": 6.0}',
                    },
                }
            ],
        }
        for chunk in ["Koordinatornya ", "Dr. Bima!"]:
            yield {"kind": "delta", "text": chunk}

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Siapa koordinator?",
                    "default",
                    "daffa",
                    "voice",
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "Siapa koordinator?"}],
                    [{"source": "handbook.pdf", "content": "Dr. Bima", "score": 0.85}],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [ev async for ev in brain.astream({"messages": [{"role": "user", "content": "Siapa?"}], "mode": "voice"})]

    types = [e["type"] for e in events]
    assert "tool" in types
    assert "expression" in types
    assert "sources" in types
    assert "emotion" in types
    assert "token" in types
    assert "done" in types
    expr_ev = next(e for e in events if e["type"] == "expression")
    assert expr_ev["expressions"] == ["ghost", "smile"]
    assert expr_ev["duration"] == 6.0
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "Dr. Bima" in text


@pytest.mark.asyncio
async def test_brain_parallel_expression_and_multiple_research_tools():
    import core.brain.graph as graph_mod

    brain = AuraBrain()
    call_round = 0
    seen_tools_payload = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        async def aiter_lines(self):
            nonlocal call_round
            if call_round == 1:
                yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"set_avatar_expression","arguments":"{\\"expressions\\":[\\"curious idle\\"],\\"duration\\":5.0}"}},{"index":1,"id":"c2","function":{"name":"search_arxiv_papers","arguments":"{\\"query\\":\\"RAG\\"}"}},{"index":2,"id":"c3","function":{"name":"web_search","arguments":"{\\"query\\":\\"FastAPI\\"}"}}]}}]}'
            else:
                yield 'data: {"choices":[{"delta":{"content":"Ini hasil riset paralelnya!"}}]}'
            yield "data: [DONE]"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def stream(self, method, url, headers=None, json=None):
            nonlocal call_round
            call_round += 1
            seen_tools_payload.append(json)
            return FakeResponse()

    async def fake_exec_research(name, args):
        return {
            "tool": name,
            "ok": True,
            "summary": f"Result for {name}: {args.get('query')}",
            "sources": [{"type": "web", "title": name, "url": f"https://example.com/{name}"}],
        }

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Cari paper RAG dan info FastAPI",
                    "default",
                    "daffa",
                    "voice",
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "Cari paper RAG dan info FastAPI"}],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch.object(graph_mod, "_get_http_client", return_value=FakeClient()),
        patch("core.brain.graph.execute_research_tool", side_effect=fake_exec_research) as mock_exec,
    ):
        events = [ev async for ev in brain.astream({"messages": [{"role": "user", "content": "Cari paper RAG"}], "mode": "voice"})]

    assert seen_tools_payload[0].get("tool_choice") == "auto"
    assert seen_tools_payload[0].get("parallel_tool_calls") is True
    assert any(t["function"]["name"] == "set_avatar_expression" for t in seen_tools_payload[0].get("tools", []))
    assert not any(t["function"]["name"] == "set_avatar_expression" for t in seen_tools_payload[1].get("tools", []))
    assert mock_exec.call_count == 2
    expr_idx = next(i for i, e in enumerate(events) if e["type"] == "expression")
    src_idx = next(i for i, e in enumerate(events) if e["type"] == "sources")
    # Expression triggers immediately before waiting for concurrent research results
    assert expr_idx < src_idx
    assert events[expr_idx]["expressions"] == ["curious idle"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Ini hasil riset paralelnya!"


@pytest.mark.asyncio
async def test_brain_empty_tool_followup_runs_clean_fallback_stream():
    brain = AuraBrain()
    round_calls = []

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        round_calls.append({"tools": tools, "tool_choice": tool_choice, "msg_count": len(oai_messages)})
        idx = len(round_calls)
        if idx == 1:
            assert tool_choice == "auto"
            # Round 0: LLM invokes expression tool twice with empty content (Turn 2 bug repro)
            yield {
                "kind": "tool_calls",
                "tool_calls": [
                    {
                        "id": "call_e1",
                        "type": "function",
                        "function": {"name": "set_avatar_expression", "arguments": '{"expressions":["curious idle"]}'},
                    },
                    {
                        "id": "call_e2",
                        "type": "function",
                        "function": {"name": "set_avatar_expression", "arguments": '{"expressions":["shadow"]}'},
                    },
                ],
            }
        elif idx == 2:
            # Round 1: avatar expression tool is no longer included and history stays clean
            assert tools is None
            assert all(m.get("role") != "tool" for m in oai_messages)
            return
        else:
            # Fallback clean stream (no tool messages, tools=None) produces real reply
            assert tools is None
            yield {"kind": "delta", "text": "Untuk domain oil and gas, mulai dari RAG dulu ya!"}

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Fine tuning atau RAG untuk oil and gas?",
                    "default",
                    "Raygama",
                    "voice",
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Fine tuning atau RAG untuk oil and gas?"},
                    ],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [ev async for ev in brain.astream({"messages": [{"role": "user", "content": "RAG?"}], "mode": "voice"})]

    spoken = "".join(e["text"] for e in events if e["type"] == "token")
    assert "RAG dulu" in spoken
    assert len([e for e in events if e["type"] == "expression"]) == 1
    assert len(round_calls) == 3


@pytest.mark.asyncio
async def test_brain_voice_expression_only_round_follows_up_with_clean_answer():
    brain = AuraBrain()
    round_calls = []

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        round_calls.append({"tools": tools, "tool_choice": tool_choice, "messages": list(oai_messages)})
        if len(round_calls) == 1:
            assert tool_choice == "auto"
            yield {
                "kind": "tool_calls",
                "tool_calls": [
                    {
                        "id": "call_expr_only",
                        "type": "function",
                        "function": {"name": "set_avatar_expression", "arguments": '{"expressions":["curious idle"]}'},
                    }
                ],
            }
        else:
            assert tools is None
            assert all("Live2D expression queued" not in str(m.get("content", "")) for m in oai_messages)
            yield {
                "kind": "delta",
                "text": "API itu ibarat pelayan di restoran yang mengantar pesanan antara aplikasi dan server. Jadi aplikasi bisa minta data tanpa harus tahu cara kerja dapur servernya.",
            }

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Bisa jelasin dong apa itu API dan kenapa penting buat bikin aplikasi modern?",
                    "default",
                    "alvin",
                    "voice",
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Bisa jelasin dong apa itu API dan kenapa penting buat bikin aplikasi modern?"},
                    ],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [
            ev
            async for ev in brain.astream(
                {
                    "messages": [{"role": "user", "content": "Bisa jelasin dong apa itu API?"}],
                    "mode": "voice",
                }
            )
        ]

    spoken = "".join(e["text"] for e in events if e["type"] == "token")
    assert "pelayan di restoran" in spoken
    assert len(round_calls) == 2
    assert len([e for e in events if e["type"] == "expression"]) == 1


@pytest.mark.asyncio
async def test_brain_emits_ordered_expression_sequence_with_cues():
    brain = AuraBrain()

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        yield {
            "kind": "tool_calls",
            "tool_calls": [
                {
                    "id": "call_seq_1",
                    "type": "function",
                    "function": {
                        "name": "set_avatar_expression",
                        "arguments": (
                            '{"sequence": ['
                            '{"expressions": ["pupil_shrink"], "duration": 3.0, "cue": "hantu"},'
                            '{"expressions": ["sad"], "duration": 3.5, "cue": "ditolak"},'
                            '{"expressions": ["smile"], "duration": 4.5, "cue": "keterima"}'
                            ']}'
                        ),
                    },
                }
            ],
        }
        yield {"kind": "delta", "text": "Kaget ada hantu! Sedih paper ditolak. Akhirnya keterima!"}

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Ceritain 3 emosi dong",
                    "default",
                    "daffa",
                    "voice",
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "Ceritain 3 emosi dong"}],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [ev async for ev in brain.astream({"messages": [{"role": "user", "content": "3 emosi"}], "mode": "voice"})]

    expr_events = [e for e in events if e["type"] == "expression"]
    assert len(expr_events) == 3
    assert expr_events[0]["expressions"] == ["pupil_shrink"]
    assert expr_events[0]["cue"] == "hantu"
    assert expr_events[1]["expressions"] == ["sad"]
    assert expr_events[1]["cue"] == "ditolak"
    assert expr_events[2]["expressions"] == ["smile"]
    assert expr_events[2]["cue"] == "keterima"


@pytest.mark.asyncio
async def test_brain_text_mode_excludes_avatar_expression_tool():
    brain = AuraBrain()
    seen_tool_names: list[str] = []

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        for t in tools or []:
            seen_tool_names.append(t["function"]["name"])
        yield {"kind": "delta", "text": "Halo! Ada yang bisa Aura bantu?"}

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Halo Aura",
                    "default",
                    "daffa",
                    "text",
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "Halo Aura"}],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [ev async for ev in brain.astream({"messages": [{"role": "user", "content": "Halo Aura"}], "mode": "text"})]

    assert "set_avatar_expression" not in seen_tool_names
    assert "web_search" in seen_tool_names
    assert not any(e["type"] == "expression" for e in events)
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Halo! Ada yang bisa Aura bantu?"


def test_infer_expression_beats_varied_nuances():
    from core.services.avatar_tools import LIVE2D_EXPRESSIONS, infer_expression_beats

    cases = [
        ("Wah, pertanyaan kamu seru banget!", "", "pupil_shrink"),
        ("Keren banget ide proyekmu!", "", "ghost"),
        ("Hmm, kamu pernah kepikiran nggak gimana cara kerjanya?", "", "curious idle"),
        ("Hehe, yuk kita bahas pelan-pelan!", "", "wink"),
        ("Makasih banyak ya sudah bilang gitu!", "", "blush"),
        ("Maaf ya, tadi datanya gagal diambil.", "", "sad"),
        ("Waduh, bagian ini memang agak ribet sih.", "", "ghost_nervous"),
        ("Hati-hati ya, jangan sampai API key-nya bocor.", "", "shadow"),
        ("Halo, senang ketemu kamu hari ini.", "", "smile"),
    ]
    for sentence, user_msg, expected_primary in cases:
        beats = infer_expression_beats(sentence, user_text=user_msg)
        assert beats, f"No beats returned for: {sentence}"
        assert beats[0]["expressions"][0] == expected_primary
        for expr in beats[0]["expressions"]:
            assert expr in LIVE2D_EXPRESSIONS

    multi = infer_expression_beats(
        "Wah, topik API ini keren banget! Hmm, kamu tahu nggak kenapa aplikasi modern butuh API? "
        "Hati-hati ya, jangan sampai kuncinya dibagikan sembarangan."
    )
    assert len(multi) == 3
    assert multi[0]["expressions"] == ["pupil_shrink"]
    assert multi[1]["expressions"] == ["curious idle"]
    assert multi[1]["cue"]
    assert multi[2]["expressions"] == ["shadow"]
    assert multi[2]["cue"]


@pytest.mark.asyncio
async def test_brain_voice_plain_text_emits_auto_expressions_and_clean_tokens():
    brain = AuraBrain()

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        assert tool_choice == "auto"
        # LLM replies with plain expressive Indonesian text, NO tool calls, NO [tags]
        for chunk in [
            "Wah, pertanyaan kamu menarik banget! ",
            "Hmm, bayangin API itu kayak pelayan di restoran ya, kamu pernah kebayang nggak? ",
            "Hehe, yuk coba kita praktikkin bareng!",
        ]:
            yield {"kind": "delta", "text": chunk}

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Jelasin dong apa itu API?",
                    "default",
                    "alvin",
                    "voice",
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Jelasin dong apa itu API?"},
                    ],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "deepseek/deepseek-v4.1-flash-1017",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [
            ev
            async for ev in brain.astream(
                {"messages": [{"role": "user", "content": "Jelasin dong apa itu API?"}], "mode": "voice"}
            )
        ]

    expr_events = [e for e in events if e["type"] == "expression"]
    emotion_events = [e for e in events if e["type"] == "emotion"]
    spoken = "".join(e["text"] for e in events if e["type"] == "token")

    assert len(expr_events) == 3
    assert expr_events[0]["expressions"] == ["pupil_shrink"]
    assert expr_events[1]["expressions"] == ["curious idle"]
    assert expr_events[1].get("cue")
    assert expr_events[2]["expressions"] == ["wink"]
    assert expr_events[2].get("cue")
    assert emotion_events and emotion_events[0]["emotion"] == "pupil_shrink"
    assert "[" not in spoken and "]" not in spoken
    assert "pelayan di restoran" in spoken


@pytest.mark.asyncio
async def test_brain_voice_strips_think_and_thought_blocks_from_stream():
    assert _scrub_leaked_markup("<think>Wait, let me think...</think>Halo, aku senang kok!") == "Halo, aku senang kok!"
    assert _scrub_leaked_markup("<thought>Internal plan</thought>Siap!") == "Siap!"
    assert _scrub_leaked_markup("Jawaban.<think>unclosed reasoning") == "Jawaban."

    brain = AuraBrain()

    async def fake_stream_round(client, llm_cfg, oai_messages, tools=None, tool_choice="auto"):
        # Split <think>...</think> across multiple SSE chunks to test stateful streaming filter
        for chunk in [
            "<th",
            "ink>Wait, the instruction says... ",
            "Let me call the tool...</th",
            "ink>\nHalo, ",
            "aku senang kok!",
            "<thought>hidden tail",
        ]:
            yield {"kind": "delta", "text": chunk}

    with (
        patch.object(
            brain,
            "_prepare_context",
            new=AsyncMock(
                return_value=(
                    "Kamu senang nggak hari ini?",
                    "default",
                    "alvin",
                    "voice",
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Kamu senang nggak hari ini?"},
                    ],
                    [],
                )
            ),
        ),
        patch(
            "core.brain.graph._get_llm_config",
            new=AsyncMock(
                return_value={
                    "api_key": "test-key",
                    "base_url": "https://openrouter.ai/api/v1",
                    "headers": {},
                    "model": "qwen/qwen3-32b",
                    "temperature": 0.7,
                }
            ),
        ),
        patch("core.brain.graph._stream_completion_round", new=fake_stream_round),
    ):
        events = [
            ev
            async for ev in brain.astream(
                {"messages": [{"role": "user", "content": "Kamu senang?"}], "mode": "voice"}
            )
        ]

    spoken = "".join(e["text"] for e in events if e["type"] == "token")
    assert spoken == "Halo, aku senang kok!"
    assert "Wait" not in spoken
    assert "<think>" not in spoken
    assert "hidden tail" not in spoken


@pytest.mark.asyncio
async def test_stream_completion_round_reasoning_payload_and_groq_400_retry():
    import httpx
    from core.brain.graph import _stream_completion_round

    seen_payloads: list[dict] = []

    class FakeResp:
        def __init__(self, status_code: int, lines: list[str] | None = None):
            self.status_code = status_code
            self._lines = lines or []

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError("Bad Request", request=req, response=resp)

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, responses: list[FakeResp]):
            self._responses = list(responses)

        def stream(self, method, url, headers=None, json=None):
            seen_payloads.append(dict(json or {}))
            return self._responses.pop(0)

    # 1. OpenRouter non-DeepSeek -> reasoning={"exclude": True}
    or_client = FakeClient([FakeResp(200, ['data: {"choices":[{"delta":{"content":"Hai!"}}]}', "data: [DONE]"])])
    items = [
        item
        async for item in _stream_completion_round(
            or_client,
            {"base_url": "https://openrouter.ai/api/v1", "headers": {}, "model": "qwen/qwen3-32b", "temperature": 0.7},
            [{"role": "user", "content": "hai"}],
        )
    ]
    assert seen_payloads[-1]["reasoning"] == {"exclude": True}
    assert items == [{"kind": "delta", "text": "Hai!"}]

    # 2. OpenRouter DeepSeek -> reasoning={"effort": "none", "exclude": True}
    ds_client = FakeClient([FakeResp(200, ['data: {"choices":[{"delta":{"content":"Oke!"}}]}', "data: [DONE]"])])
    _ = [
        item
        async for item in _stream_completion_round(
            ds_client,
            {"base_url": "https://openrouter.ai/api/v1", "headers": {}, "model": "deepseek/deepseek-v4.1-flash", "temperature": 0.7},
            [{"role": "user", "content": "oke"}],
        )
    ]
    assert seen_payloads[-1]["reasoning"] == {"effort": "none", "exclude": True}

    # 3. Groq 400 rejection on include_reasoning -> retries smoothly without it
    groq_client = FakeClient(
        [
            FakeResp(400),
            FakeResp(200, ['data: {"choices":[{"delta":{"content":"Berhasil!"}}]}', "data: [DONE]"]),
        ]
    )
    groq_items = [
        item
        async for item in _stream_completion_round(
            groq_client,
            {"base_url": "https://api.groq.com/openai/v1", "headers": {}, "model": "llama-3.3-70b-versatile", "temperature": 0.7},
            [{"role": "user", "content": "tes"}],
        )
    ]
    assert seen_payloads[-2]["include_reasoning"] is False
    assert "include_reasoning" not in seen_payloads[-1]
    assert groq_items == [{"kind": "delta", "text": "Berhasil!"}]
