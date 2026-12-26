"""Semantic reply parsers, shared by buffered and streamed backend replies."""

import json
import re

from forge.clients.base import ChunkType, StreamChunk
from forge.core.codecs import openai_message, anthropic_message
from forge.core.messages import RichMessage, TextPart, ReasoningPart, MessageRole
from forge.core.reasoning import REASONING_MESSAGE_FIELDS
from forge.errors import BackendError
from forge.prompts.think_tags import extract_think_tags


# Only explicitly quoted, single-line examples are unambiguous literals.
# Consume those as units, including inside hidden reasoning. Never guess on
# nested, unmatched or crossed delimiters.
_NATIVE_TAG = re.compile(
    r"`(?:<think>[^<`\n]*</think>|\[THINK\][^\[`\n]*\[/THINK\])`"
    r"|</?think>|\[/?THINK\]"
)


def _visible_native_text(text: str, *, implicit_think: bool = False) -> str:
    closing = None
    visible = []
    start = 0
    for match in _NATIVE_TAG.finditer(text):
        tag = match.group()
        if tag.startswith("`"):
            continue
        if closing is not None and tag == closing:
            start = match.end()
            closing = None
        elif closing is None and tag in ("<think>", "[THINK]"):
            visible.append(text[start:match.start()])
            closing = "</think>" if tag == "<think>" else "[/THINK]"
        elif (
            implicit_think and closing is None and start == 0
            and tag == "</think>" and not text[match.end():].strip()
        ):
            # A template may supply the opening tag. Withhold the entire
            # prefix, never infer visible text from an unmatched delimiter.
            return ""
        else:
            raise BackendError(502, "ambiguous reasoning delimiters")
    if closing is not None:
        raise BackendError(502, "incomplete reasoning block")
    return "".join(visible) + text[start:]


def openai_reply(
    message: dict, *, capture_reasoning: bool = True, ollama: bool = False,
    native_auto: bool = False, native_tool_finish: bool = False,
) -> RichMessage:
    value = dict(message)
    value["role"] = "assistant"
    if ollama and "thinking" in value:
        value["reasoning_content"] = value.pop("thinking")
    for key in REASONING_MESSAGE_FIELDS:
        if value.get(key) is not None and not isinstance(value[key], str):
            raise BackendError(500, f"reasoning field {key!r} is not a string")
    value = {
        k: v
        for k, v in value.items()
        if k not in REASONING_MESSAGE_FIELDS or v not in (None, "")
    }
    reply = openai_message(value, imported=False, native_arguments=ollama)
    for part in list(reply.parts):
        if isinstance(part, TextPart):
            if native_auto:
                part.text = _visible_native_text(
                    part.text,
                    implicit_think=(
                        native_tool_finish and isinstance(value.get("content"), str)
                        and bool(reply.tool_calls)
                    ),
                )
                continue
            thinking, text = extract_think_tags(part.text)
            part.text = text
            if (
                thinking
                and capture_reasoning
                and not any(
                    isinstance(p, ReasoningPart) and p.text for p in reply.parts
                )
            ):
                reply.parts.insert(
                    0, ReasoningPart(thinking, field_name="reasoning_content")
                )
    if native_auto or not capture_reasoning:
        reply.parts = [p for p in reply.parts if not isinstance(p, ReasoningPart)]
    return reply


def anthropic_reply(message: dict) -> RichMessage:
    return anthropic_message(
        {"role": "assistant", "content": message["content"]}, imported=False
    )


def text_reply(content: str) -> RichMessage:
    return RichMessage(MessageRole.ASSISTANT, [TextPart(content)])


async def openai_stream(
    response, record_usage, *, capture_reasoning=True, emit_tool_deltas=True
):
    """Accumulate supported deltas and parse FINAL with the buffered codec."""
    content = ""
    reasoning = {}
    calls = {}
    async for line in response.aiter_lines():
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        record_usage(chunk)
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta", {})
        if delta.get("content"):
            content += delta["content"]
            yield StreamChunk(ChunkType.TEXT_DELTA, content=delta["content"])
        for key in REASONING_MESSAGE_FIELDS:
            if delta.get(key) is not None:
                if not isinstance(delta[key], str):
                    raise BackendError(
                        500, f"streamed reasoning field {key!r} is not a string"
                    )
                reasoning[key] = reasoning.get(key, "") + delta[key]
        for call in delta.get("tool_calls") or []:
            slot = calls.setdefault(
                call.get("index", 0), {"function": {"name": "", "arguments": ""}}
            )
            fn = call.get("function", {})
            slot["function"]["name"] += fn.get("name") or ""
            if fn.get("arguments") is not None:
                argument_delta = (
                    fn["arguments"]
                    if isinstance(fn["arguments"], str)
                    else json.dumps(fn["arguments"])
                )
                slot["function"]["arguments"] += argument_delta
                if emit_tool_deltas:
                    yield StreamChunk(
                        ChunkType.TOOL_CALL_DELTA,
                        content=argument_delta,
                    )
    message = {"content": content, **reasoning}
    if calls:
        message["tool_calls"] = [calls[k] for k in sorted(calls)]
    reply = openai_reply(message, capture_reasoning=capture_reasoning)
    yield StreamChunk(ChunkType.FINAL, response=reply)
