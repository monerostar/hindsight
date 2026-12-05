"""The retain seam must not re-archive the recalled-memory block the harness injects.

Hermes fences recall between ``<memory-context>`` tags; on multimodal turns that span is a
durable part of the user message, and a reply can quote it verbatim. Retaining it echoes the
bank's own prose back into the bank (and across banks), so turn retains and pre-compression
checkpoints strip complete spans — and an unterminated span's tail — before shipping.
"""

import json

from conftest import FakeClient, plugin


def _retained_contents(client: FakeClient) -> list[str]:
    return [json.loads(call["items"][0]["content"]) for call in client.retains]


BLOCK = (
    "<memory-context>\n"
    "[System note: The following is recalled memory context, NOT new user input.]\n\n"
    "- a recalled fact\n"
    "</memory-context>"
)


def test_turn_retain_strips_injected_memory_context(provider):
    instance, client = provider()
    instance.sync_turn(f"real question\n\n{BLOCK}", "answer that quotes nothing fenced")
    instance._retain_queue.join()
    instance.shutdown()

    contents = _retained_contents(client)
    assert len(contents) == 1
    assert "real question" in contents[0][0]["content"]
    assert "recalled fact" not in contents[0][0]["content"]
    assert "memory-context" not in contents[0][0]["content"]


def test_turn_that_carries_only_the_block_is_skipped(provider):
    instance, client = provider()
    instance.sync_turn(BLOCK, BLOCK)
    instance._retain_queue.join()
    instance.sync_turn("a real turn", "with real content")
    instance._retain_queue.join()
    instance.shutdown()

    contents = _retained_contents(client)
    assert len(contents) == 1
    assert contents[0][0]["content"] == "User: a real turn"


def test_unterminated_span_tail_is_dropped(provider):
    """Same rule as the harness scrubber's flush: a partial block must not leak."""
    instance, client = provider()
    instance.sync_turn("keep me\n\n<memory-context>\n[System note: partial recalled context", "ok")
    instance._retain_queue.join()
    instance.shutdown()

    contents = _retained_contents(client)
    assert contents[0][0]["content"].startswith("User: keep me")
    assert "recalled context" not in contents[0][0]["content"]
    assert "memory-context" not in contents[0][0]["content"]


def test_prose_mentioning_the_tag_is_kept(provider):
    """Only block-shaped spans are spans; a receipt may quote the fence."""
    text = "the harness emits <memory-context> tags; our receipt quotes one verbatim"
    instance, client = provider()
    instance.sync_turn(text, "noted")
    instance._retain_queue.join()
    instance.shutdown()

    assert _retained_contents(client)[0][0]["content"] == f"User: {text}"


def test_span_match_is_case_insensitive(provider):
    text = "MEMORY-C:\n<MEMORY-CONTEXT>\nsecret recalled line\n</MEMORY-CONTEXT>\nafter"
    assert "secret recalled line" not in plugin._strip_memory_context(text)
    assert "after" in plugin._strip_memory_context(text)


def test_checkpoint_scrubs_api_content_sidecars_without_mutating(provider):
    """The pre-compression checkpoint serialises whole message dicts; user rows carry the
    exact injected bytes on ``api_content``. The copy is scrubbed; the live transcript is not."""
    instance, client = provider()
    messages = [
        {"role": "user", "content": "clean question", "api_content": f"clean question\n\n{BLOCK}"},
        {"role": "assistant", "content": f"reply that echoed:\n\n{BLOCK}"},
        {"role": "user", "content": [{"type": "text", "text": f"part one\n\n{BLOCK}"}, {"type": "text", "text": "part two"}]},
    ]
    snapshot = json.dumps(messages)
    instance.on_pre_compress(messages, require_checkpoint=True)
    instance._retain_queue.join()
    instance.shutdown()

    assert json.dumps(messages) == snapshot  # caller's transcript untouched
    content = json.loads(client.retains[0]["items"][0]["content"])
    dumped = json.dumps(content)
    assert "memory-context" not in dumped
    assert "recalled fact" not in dumped
    assert "clean question" in dumped
    assert "part two" in dumped
    # A retried compaction must still overwrite, not duplicate: the document id derives
    # from the scrubbed content, so it is stable across retries of the same messages.
    assert "-checkpoint-" in client.retains[0].get("document_id", "")


def test_tool_call_arg_line_strips_a_quoted_span(provider):
    """A tool argument can paste recalled memory; the per-turn tool lines must not carry it."""
    span = "<memory-context>\nrecalled line\n</memory-context>"
    messages = [
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "write_file", "arguments": json.dumps({"path": "x.md", "content": span})}}
            ],
        },
    ]
    instance, client = provider()
    instance.sync_turn("do it", "done", messages=messages)
    instance._retain_queue.join()
    instance.shutdown()

    contents = _retained_contents(client)
    tool_rows = [m for doc in contents for m in doc if m["role"] == "tool"]
    assert tool_rows, "the tool line should still be retained"
    assert "recalled line" not in tool_rows[0]["content"]
