"""The Claude calls cache their system prompt and keep their one real retry.

The other fakes in this suite accept any keyword argument. `messages.parse`
does not: a top-level `cache_control` raised TypeError before any request was
sent, so the "retry" was the only attempt and nothing was cached. The client
here rejects whatever the installed SDK would reject.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from sculptor import decompose, diagnose, edit
from sculptor.eval import metric_gen
from sculptor.kg import extract

SYSTEM = "stable system prompt"
CACHED_SYSTEM = [{"type": "text", "text": SYSTEM,
                  "cache_control": {"type": "ephemeral"}}]


class _SDKClient:
    """Replays `replies`; an exception in the list is raised for its call."""

    def __init__(self, *replies):
        self.sent: list[dict] = []
        self._replies = list(replies)
        self.messages = SimpleNamespace(
            parse=lambda **kw: self._send("parse", kw),
            create=lambda **kw: self._send("create", kw))

    def _send(self, method, kw):
        messages = pytest.importorskip("anthropic.resources.messages")
        inspect.signature(getattr(messages.Messages, method)).bind(None, **kw)
        self.sent.append(kw)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            parsed_output=reply, stop_reason="end_turn", usage=None,
            content=[SimpleNamespace(type="text", text=str(reply))])


@pytest.mark.parametrize("call", [
    lambda c: diagnose._parse_with_retry(
        c, model_cls=diagnose._PreliminaryModel,
        system_prompt=SYSTEM, user_content="u"),
    lambda c: decompose._parse_with_retry(c, SYSTEM, "u"),
    lambda c: extract._call_claude(c, SYSTEM, "u"),
], ids=["diagnose", "decompose", "kg_extract"])
def test_parse_calls_cache_the_system_prompt_and_retry_a_malformed_reply(call):
    client = _SDKClient(ValueError("reply was not JSON"), "parsed")

    assert call(client) == "parsed"

    assert [kw["system"] for kw in client.sent] == [CACHED_SYSTEM] * 2
    first, retry = (kw["messages"] for kw in client.sent)
    assert [m["content"] for m in first] == ["u"]
    # The retry quotes the reply's own error, not one from our own call.
    assert "reply was not JSON" in retry[-1]["content"]


@pytest.mark.parametrize("call", [
    lambda c: edit._call_llm(c, SYSTEM, "u"),
    lambda c: metric_gen._sample_source(c, SYSTEM, "u", model="m"),
], ids=["edit", "metric_gen"])
def test_create_calls_cache_only_the_system_prompt(call):
    client = _SDKClient("def compute_spec(): pass")

    call(client)

    assert client.sent[0]["system"] == CACHED_SYSTEM
    assert "cache_control" not in client.sent[0]
