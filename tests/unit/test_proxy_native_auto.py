"""Native finish handling through the buffered llama adapter and real guardrails."""

import asyncio
import json
from unittest.mock import MagicMock

import httpx
import pytest

from forge._backend_profiles import ClientAdapter
from forge.clients.llamafile import LlamafileClient
from forge.context.manager import ContextManager
from forge.context.strategies import NoCompact
from forge.errors import BackendError
from forge.proxy.handler import RequestFacts
from forge.proxy.server import HTTPServer
from tests.canonical import handle_chat_completions


@pytest.fixture
def client(mock_httpx_client_constructor):
    return LlamafileClient("test.gguf", base_url="http://test/v1", mode="native")


def response(finish="stop", text="answer", arguments=None, usage=None, **extra):
    message = {"content": text, **extra}
    if arguments is not None:
        message["tool_calls"] = [{"type": "function", "function": {
            "name": "search", "arguments": arguments,
        }}]
    choice = {"index": 0, "message": message, "finish_reason": finish}
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


async def run(client, *replies, enabled=True, stream=False, fields=None, **options):
    client._http.post.side_effect = replies
    return await handle_chat_completions(
        {"model": "test", "messages": [{"role": "user", "content": "go"}],
         "tools": [{"type": "function", "function": {"name": "search"}}],
         "stream": stream, **(fields or {})},
        client,
        ContextManager(strategy=NoCompact(), budget_tokens=8192),
        client_adapter=ClientAdapter.LLAMAFILE, native_auto=enabled, **options,
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_stop_is_text_even_when_it_looks_like_a_call(client, stream):
    text = '{"name":"search","arguments":{"query":"example"}}'
    result = await run(client, response(text=text), stream=stream)
    assert client._http.post.await_count == 1
    if stream:
        assert result[0]["choices"][0]["delta"]["content"] == text
        assert result[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        assert result["choices"][0]["message"] == {"role": "assistant", "content": text}
        assert result["choices"][0]["finish_reason"] == "stop"


async def test_default_preserves_existing_nudge(client):
    result = await run(client, response(), response(), enabled=False, max_retries=1)
    assert client._http.post.await_count == 2
    assert result["choices"][0]["message"]["content"] == "answer"
    assert "forge" not in result


@pytest.mark.parametrize(("finish", "arguments"), [
    ("length", None), (None, None), ("tool_calls", None),
    ("length", '{"x":'), ("stop", "{}"),
])
async def test_incompatible_finish_is_never_rescued(client, finish, arguments):
    with pytest.raises(BackendError):
        await run(client, response(finish, arguments=arguments))
    assert client._http.post.await_count == 1


@pytest.mark.parametrize("retries,expected", [(0, 1), (3, 3)])
async def test_malformed_arguments_obey_both_budgets(client, retries, expected):
    bad = response("tool_calls", None, '{"q":')
    with pytest.raises(BackendError):
        await run(client, *([bad] * expected), max_retries=retries)
    assert client._http.post.await_count == expected


async def test_multiple_choices_and_synthetic_http_500_are_not_native(client):
    data = response().json()
    data["choices"].append({**data["choices"][0], "index": 1})
    for reply in [httpx.Response(200, json=data), httpx.Response(500, text="<tool_call")]:
        with pytest.raises(BackendError):
            await run(client, reply)
    assert client._http.post.await_count == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_native_correction_reports_only_this_requests_attempts(client, stream):
    bad = response("tool_calls", None, '{"q":', usage={"prompt_tokens": 5})
    good = response("tool_calls", None, '{"q":"ok"}',
                    usage={"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15})
    result = await run(client, bad, good, stream=stream)
    terminal = result[-1] if stream else result
    assert terminal["choices"][0]["finish_reason"] == "tool_calls"
    trace = terminal["forge"]
    assert trace["retries"] == 1
    assert trace["backend_settlement"] == "unconfirmed"
    assert trace["attempts"] == [
        {"status": 200, "finish_reason": "tool_calls", "cause": "tool_arg_validation",
         "usage": {"prompt_tokens": 5}},
        {"status": 200, "finish_reason": "tool_calls", "cause": None,
         "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}},
    ]
    assert client._http.post.await_count == 2
    for i, call in enumerate(client._http.post.await_args_list, 1):
        assert call.kwargs["headers"]["X-Forge-Request-Id"] == trace["request_id"]
        assert call.kwargs["headers"]["X-Forge-Attempt"] == str(i)
    assert "[ToolArgValidationError]" in call.kwargs["json"]["messages"][-1]["content"]
    next_result = await run(client, response())
    assert next_result["forge"]["request_id"] != trace["request_id"]
    assert next_result["forge"]["retries"] == 0
    assert next_result["forge"]["attempts"][0]["usage"] is None
    assert next_result["usage"] is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("opening", "closing"), [
    ("<think>", "</think>"), ("[THINK]", "[/THINK]"),
])
async def test_quoted_examples_survive_but_reasoning_stays_hidden(
    client, stream, opening, closing
):
    literal = f"`{opening}example{closing}`"
    text = f"Keep {literal} exactly."
    mixed = f"{opening}hidden {literal}{closing}{text}"
    result = await run(client, response(text=mixed, reasoning_content="private"), stream=stream)
    choice = (result[0] if stream else result)["choices"][0]
    assert choice["delta" if stream else "message"] == {"role": "assistant", "content": text}
    assert "hidden" not in str(result) and "private" not in str(result)
    assert client._http.post.await_count == 1


@pytest.mark.parametrize("text", [
    "answer<think>hidden", "<think>hidden[/THINK]", "<think><think>nested</think></think>",
])
async def test_unbalanced_reasoning_fails_closed(client, text):
    with pytest.raises(BackendError):
        await run(client, response(text=text))
    assert client._http.post.await_count == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("size", [88, 256], ids=["search", "log"])
async def test_implicit_think_tool_turn_withholds_entire_prefix(client, stream, size):
    text = "private".ljust(size, "x") + "</think>"
    result = await run(
        client, response("tool_calls", text, '{"q":"ok"}', reasoning_content="secret"),
        stream=stream,
    )
    first, last = (result[0], result[-1]) if stream else (result, result)
    item = first["choices"][0]["delta" if stream else "message"]
    assert item.get("content") is None
    call, = item["tool_calls"]
    assert call["function"]["name"] == "search"
    assert json.loads(call["function"]["arguments"]) == {"q": "ok"}
    assert not any(s in str(result) for s in ("private", "secret", "</think>"))
    assert last["choices"][0]["finish_reason"] == "tool_calls"
    assert last["forge"]["retries"] == 0
    assert client._http.post.await_count == 1


@pytest.mark.parametrize(("finish", "text", "args"), [
    ("stop", "answer</think>", None),
    ("stop", "private</think>", "{}"),
    ("length", "private</think>", "{}"),
    ("tool_calls", "private</think>", None),
    ("tool_calls", "private</think>visible", "{}"),
    ("tool_calls", "private</think></think>", "{}"),
    ("tool_calls", "<think>hidden</think>private</think>", "{}"),
    ("tool_calls", "[THINK]private</think>", "{}"),
    ("tool_calls", "private[/THINK]", "{}"),
    ("tool_calls", [{"type": "text", "text": "private</think>"}], "{}"),
])
async def test_implicit_think_refuses_ambiguous_turns(client, finish, text, args):
    with pytest.raises(BackendError):
        await run(client, response(finish, text, args))
    assert client._http.post.await_count == 1


async def test_implicit_think_still_validates_arguments_without_replay(client):
    result = await run(
        client, response("tool_calls", "private</think>", '{"q":'),
        response("tool_calls", None, '{"q":"ok"}'),
    )
    assert result["forge"]["retries"] == 1
    assert result["forge"]["attempts"][0]["cause"] == "tool_arg_validation"
    assert client._http.post.await_count == 2
    assert "private" not in str(client._http.post.await_args.kwargs["json"]["messages"])
    assert "private" not in str(result)


@pytest.mark.parametrize("serialized", [True, False])
async def test_disconnect_aborts_correction_and_skips_queued_turn(client, serialized):
    server = HTTPServer(
        client, ContextManager(strategy=NoCompact(), budget_tokens=8192),
        ClientAdapter.LLAMAFILE, port=0, serialize_requests=serialized, native_auto=True,
    )
    correcting, cancelled = asyncio.Event(), asyncio.Event()
    requests = []

    async def post(url, *, json, headers):
        label = json["messages"][0]["content"]
        requests.append(label)
        if label == "next":
            return response()
        if len(requests) == 1:
            return response("tool_calls", None, '{"query":')
        assert "[ToolArgValidationError]" in json["messages"][-1]["content"]
        correcting.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    client._http.post.side_effect = post
    writers = []

    async def send(label):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writers.append(writer)
        body = json.dumps({
            "messages": [{"role": "user", "content": label}],
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "stream": True,
        }).encode()
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
        )
        await writer.drain()
        assert b"Connection: close" in await reader.readuntil(b"\r\n\r\n")
        return reader, writer

    await server.start()
    port = server._server.sockets[0].getsockname()[1]
    try:
        async with asyncio.timeout(5):
            active, writer = await send("active")
            await correcting.wait()
            if serialized:
                queued, queued_writer = await send("queued")
                queued_writer.write_eof()
                assert await queued.read() == b""
            writer.write_eof()
            assert await active.read() == b""
            await cancelled.wait()
            healthy, _ = await send("next")
            assert b"data: [DONE]" in await healthy.read()
            assert requests == ["active", "active", "next"]
    finally:
        for writer in writers:
            writer.close()
            await writer.wait_closed()
        await server.stop()


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
async def test_peer_closed_before_validation_blocks_correction(client, reset):
    server = HTTPServer(
        client, ContextManager(strategy=NoCompact(), budget_tokens=8192),
        ClientAdapter.LLAMAFILE, serialize_requests=False, native_auto=True,
    )
    reader = asyncio.StreamReader()
    writer = MagicMock(spec=asyncio.StreamWriter)
    writer.is_closing.return_value = False

    async def post(*args, **kwargs):
        # No suspension between the peer signal and validation. The background
        # reader cannot cancel the handler before it decides whether to retry.
        if client._http.post.await_count == 1:
            if reset:
                reader.set_exception(ConnectionResetError())
            else:
                reader.feed_eof()
            return response("tool_calls", None, '{"query":')
        return response()

    client._http.post.side_effect = post
    body = json.dumps({
        "messages": [{"role": "user", "content": "go"}],
        "tools": [{"type": "function", "function": {"name": "search"}}],
    }).encode()
    await server._handle_completions(writer, body, reader=reader)
    assert client._http.post.await_count == 1


@pytest.mark.parametrize(("usage", "expected"), [
    (None, None), ("unknown", None), (True, None), ([], None),
    ({"prompt_tokens": True, "completion_tokens": False}, None),
    ({"prompt_tokens": None, "total_tokens": 8}, {"total_tokens": 8}),
    ({"completion_tokens": 2}, {"completion_tokens": 2}),
    ({"prompt_tokens": 0, "total_tokens": -1}, {"prompt_tokens": 0}),
    ({"prompt_tokens": 9, "completion_tokens": None}, {"prompt_tokens": 9}),
])
async def test_context_requires_valid_prompt_count_but_wire_keeps_partial_usage(
    client, usage, expected
):
    facts = RequestFacts()
    result = await run(client, response(usage=usage), request_facts=facts)
    assert result["usage"] == result["forge"]["attempts"][0]["usage"] == expected
    if expected and "prompt_tokens" in expected:
        assert facts.usage.prompt_tokens == expected["prompt_tokens"]
    else:
        assert facts.usage is None
    assert client._http.post.await_count == 1


@pytest.mark.parametrize("choice", [None, "auto"])
async def test_null_tool_choice_is_omitted_and_uses_native_finish(client, choice):
    result = await run(client, response(), fields={"tool_choice": choice})
    assert result["forge"]["retries"] == 0
    assert client._http.post.await_count == 1
    sent = client._http.post.await_args.kwargs["json"]
    if choice is None:
        assert "tool_choice" not in sent
    else:
        assert sent["tool_choice"] == choice


@pytest.mark.parametrize("text", [None, "", "  ", "<think>hidden</think>"])
async def test_stop_without_visible_text_does_not_prompt_for_a_tool(client, text):
    facts = RequestFacts()
    with pytest.raises(BackendError, match="no visible answer"):
        await run(client, response(text=text, reasoning_content="private"), request_facts=facts)
    assert client._http.post.await_count == 1
    assert facts.native_trace.attempts[0]["cause"] == "empty_stop"


async def send_request(server, stream):
    port = server._server.sockets[0].getsockname()[1]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    body = json.dumps({
        "messages": [{"role": "user", "content": "go"}],
        "tools": [{"type": "function", "function": {"name": "search"}}],
        "stream": stream,
    }).encode()
    writer.write(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
    )
    await writer.drain()
    return reader, writer


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cause", ["http_error", "transport_error", "request_error"])
async def test_error_after_correction_preserves_wire_evidence(client, stream, cause, caplog):
    server = HTTPServer(
        client, ContextManager(strategy=NoCompact(), budget_tokens=8192),
        ClientAdapter.LLAMAFILE, port=0, serialize_requests=True, native_auto=True,
    )
    marker = "private-backend-detail"
    client._http.post.side_effect = [
        response("tool_calls", None, '{"query":', usage={"completion_tokens": 3}),
        {
            "http_error": httpx.Response(503, text=marker),
            "transport_error": httpx.ConnectError(marker),
            "request_error": httpx.DecodingError(marker),
        }[cause],
    ]
    await server.start()
    try:
        async with asyncio.timeout(5):
            reader, writer = await send_request(server, stream)
            try:
                raw = (await reader.read()).decode()
            finally:
                writer.close()
                await writer.wait_closed()
    finally:
        await server.stop()
    head, body = raw.split("\r\n\r\n", 1)
    assert marker not in raw and marker not in caplog.text
    if stream:
        assert "200 OK" in head
        frames = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
        assert len(frames) == 2 and frames[-1] == "[DONE]"
        event = json.loads(frames[0])
    else:
        assert "502 Bad Gateway" in head
        event = json.loads(body)
    assert "error" in event and "choices" not in event
    trace = event["forge"]
    assert trace["backend_settlement"] == "unconfirmed"
    assert trace["retries"] == 1 and client._http.post.await_count == 2
    assert trace["attempts"] == [
        {"status": 200, "finish_reason": "tool_calls", "usage": {"completion_tokens": 3},
         "cause": "tool_arg_validation"},
        {"status": 503 if cause == "http_error" else None, "finish_reason": None,
         "usage": None, "cause": cause},
    ]
    for n, post in enumerate(client._http.post.await_args_list, 1):
        assert post.kwargs["headers"]["X-Forge-Request-Id"] == trace["request_id"]
        assert post.kwargs["headers"]["X-Forge-Attempt"] == str(n)


async def test_stopping_serialized_server_waits_for_active_post_cleanup(client):
    server = HTTPServer(
        client, ContextManager(strategy=NoCompact(), budget_tokens=8192),
        ClientAdapter.LLAMAFILE, port=0, serialize_requests=True, native_auto=True,
    )
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def post(*args, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            cleaned.set()
            raise

    client._http.post.side_effect = post
    await server.start()
    reader, writer = await send_request(server, stream=False)
    try:
        async with asyncio.timeout(5):
            await started.wait()
            await server.stop()
            assert cleaned.is_set() and server._worker_task is None
            assert client._http.post.await_count == 1
            assert await reader.read() == b""
    finally:
        writer.close()
        await writer.wait_closed()
        await server.stop()


async def test_stop_closes_connected_queued_client_without_dispatch(client):
    server = HTTPServer(
        client, ContextManager(strategy=NoCompact(), budget_tokens=8192),
        ClientAdapter.LLAMAFILE, port=0, serialize_requests=True, native_auto=True,
    )
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def post(*args, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    client._http.post.side_effect = post
    await server.start()
    writers = []
    try:
        async with asyncio.timeout(5):
            active, writer = await send_request(server, stream=False)
            writers.append(writer)
            await started.wait()
            queued, writer = await send_request(server, stream=True)
            writers.append(writer)
            assert b"200 OK" in await queued.readuntil(b"\r\n\r\n")
            assert server._queue.qsize() == 1
            await server.stop()
            assert cleaned.is_set() and server._worker_task is None
            assert await active.read() == await queued.read() == b""
            await server._queue.join()
            assert client._http.post.await_count == 1
    finally:
        for writer in writers:
            writer.close()
            await writer.wait_closed()
        await server.stop()


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
async def test_dropped_stream_never_flushes_success(client, monkeypatch, when, reset):
    server = HTTPServer(
        client, ContextManager(strategy=NoCompact(), budget_tokens=8192),
        ClientAdapter.LLAMAFILE, serialize_requests=False, native_auto=True,
    )
    reader = asyncio.StreamReader()
    writer = MagicMock(spec=asyncio.StreamWriter)
    writer.is_closing.return_value = False
    predispatch = server._predispatch

    def drop():
        if reset:
            reader.set_exception(ConnectionResetError())
        else:
            reader.feed_eof()

    async def discover(*args):
        assert when == "during", "discovery started after disconnect"
        result = await predispatch(*args)
        drop()
        return result

    monkeypatch.setattr(server, "_predispatch", discover)
    if when == "before":
        drop()
    body = json.dumps({
        "messages": [{"role": "user", "content": "go"}],
        "tools": [{"type": "function", "function": {"name": "search"}}],
        "stream": True,
    }).encode()
    await server._handle_completions(writer, body, reader=reader)
    writer.write.assert_not_called()
    client._http.post.assert_not_awaited()
