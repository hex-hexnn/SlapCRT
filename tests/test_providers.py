"""Tests for the `slapcrt.providers` layer (SSE streaming, prompt caching, BYOK registry and masking)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from slapcrt.providers import (
    AnthropicProvider,
    ChatMessage,
    ChatRequest,
    MockProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
    ProviderRegistry,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
    UsageBlock,
    calculate_cost_usd,
    mask_api_key,
    save_provider_config,
    test_provider_connection,
)


def _sse_transport(
    lines: list[str], capture: dict[str, object] | None = None
) -> httpx.MockTransport:
    payload = "".join(lines).encode("utf-8")

    async def _handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            raw = await request.aread()
            capture["body"] = json.loads(raw.decode("utf-8")) if raw else None
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(_handler)


@pytest.mark.asyncio
async def test_mock_provider_streams_and_emits_usage() -> None:
    mock = MockProvider(
        script=[
            [
                TextBlock(text="Checking file..."),
                ToolUseBlock(id="t1", name="read_file", input={"path": "a.py"}),
            ]
        ]
    )
    blocks = [
        b
        async for b in mock.stream(
            ChatRequest(model="mock-cheap", messages=[ChatMessage(role="user", content="fix bug")])
        )
    ]
    assert len(blocks) == 3
    assert blocks[0] == TextBlock(text="Checking file...")
    assert blocks[1] == ToolUseBlock(id="t1", name="read_file", input={"path": "a.py"})
    assert isinstance(blocks[2], UsageBlock)
    assert len(mock.requests) == 1


@pytest.mark.asyncio
async def test_anthropic_provider_sse_and_prompt_caching() -> None:
    captured: dict[str, object] = {}
    transport = _sse_transport(
        [
            'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":120,"cache_read_input_tokens":50}}}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello "}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"world"}}\n\n',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"bash"}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"cmd\\": "}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\\"pytest\\"}"}}\n\n',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n',
            'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":34}}\n\n',
        ],
        capture=captured,
    )
    provider = AnthropicProvider(api_key="sk-ant-test", transport=transport)
    blocks = [
        b
        async for b in provider.stream(
            ChatRequest(
                model="claude-sonnet-4-20250514",
                system="Be strict.",
                messages=[ChatMessage(role="user", content="run tests")],
                tools=[
                    ToolSpec(name="bash", description="run shell", input_schema={"type": "object"})
                ],
            )
        )
    ]

    body = captured["body"]
    assert isinstance(body, dict)
    assert isinstance(body["system"], list)
    assert blocks == [
        TextBlock(text="Hello "),
        TextBlock(text="world"),
        ToolUseBlock(id="toolu_1", name="bash", input={"cmd": "pytest"}),
        UsageBlock(input_tokens=120, output_tokens=34, cache_read_tokens=50),
    ]


@pytest.mark.asyncio
async def test_openai_and_compatible_providers_sse() -> None:
    transport = _sse_transport(
        [
            'data: {"choices":[{"delta":{"content":"Working..."}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_9","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"src/a.py\\"}"}}]}}]}\n\n',
            'data: {"choices":[],"usage":{"prompt_tokens":80,"completion_tokens":20}}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    provider = OpenAIProvider(api_key="sk-oai", transport=transport)
    blocks = [
        b
        async for b in provider.stream(
            ChatRequest(model="gpt-4o", messages=[ChatMessage(role="user", content="read a.py")])
        )
    ]
    assert blocks == [
        TextBlock(text="Working..."),
        ToolUseBlock(id="call_9", name="read_file", input={"path": "src/a.py"}),
        UsageBlock(input_tokens=80, output_tokens=20),
    ]

    local_transport = _sse_transport(
        [
            'data: {"choices":[{"delta":{"content":"Local response"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    local = OpenAICompatibleProvider(transport=local_transport)
    local_blocks = [
        b
        async for b in local.stream(
            ChatRequest(
                model="qwen2.5-coder:7b", messages=[ChatMessage(role="user", content="hi")]
            )
        )
    ]
    assert local_blocks[0] == TextBlock(text="Local response")
    assert isinstance(local_blocks[1], UsageBlock)


@pytest.mark.asyncio
async def test_registry_masking_persistence_and_probe(tmp_path: Path) -> None:
    registry, _ = ProviderRegistry.from_environment_and_file(
        tmp_path / "missing.json",
        env={
            "ANTHROPIC_API_KEY": "sk-ant-1",
            "OPENAI_API_KEY": "sk-oai-1",
            "SLAPCRT_LOCAL_BASE_URL": "http://127.0.0.1:11434/v1",
        },
    )
    assert sorted(registry.list_ids()) == ["anthropic", "local", "openai"]

    cost = calculate_cost_usd(1_000_000, 100_000, registry.get_pricing("gpt-4o-mini"))
    assert cost == pytest.approx(0.21, rel=1e-5)

    assert mask_api_key("ci_live_1234567890abcd") == "ci_l••••••••abcd"
    assert mask_api_key("short") == "••••••••"

    cfg_path = tmp_path / "providers.json"
    save_provider_config(
        provider_id="cheaper",
        entry={
            "kind": "openai-compatible",
            "baseUrl": "https://api.cheaperinference.com/v1",
            "apiKey": "ci_live_secret_9999",
        },
        cheap_model="gpt-4o-mini",
        frontier_model="gpt-4o",
        config_path=cfg_path,
    )
    loaded_reg, loaded_cfg = ProviderRegistry.from_environment_and_file(cfg_path, env={})
    assert loaded_reg.has("cheaper")
    assert loaded_cfg["models"]["cheap"]["model"] == "gpt-4o-mini"

    probe_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4o"}]}
        )
    )
    probe = await test_provider_connection(
        kind="openai-compatible",
        base_url="https://api.cheaperinference.com/v1",
        api_key="ci_live_secret_9999",
        transport=probe_transport,
    )
    assert probe.ok is True
    assert probe.models == ["gpt-4o-mini", "gpt-4o"]
