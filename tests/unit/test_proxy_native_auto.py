"""Native finish handling through the buffered llama adapter and real guardrails."""


import httpx
import pytest

from forge._backend_profiles import ClientAdapter
from forge.clients.llamafile import LlamafileClient
from forge.context.manager import ContextManager
from forge.context.strategies import NoCompact
from forge.errors import BackendError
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


async def run(client, *replies, enabled=True, stream=False, **options):
    client._http.post.side_effect = replies
    return await handle_chat_completions(
        {"model": "test", "messages": [{"role": "user", "content": "go"}],
         "tools": [{"type": "function", "function": {"name": "search"}}],
         "stream": stream},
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
