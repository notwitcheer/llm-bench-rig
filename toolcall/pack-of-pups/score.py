"""Native single-turn checker. No tool execution."""

import json

RAW_MARKERS = ("<|tool_call", "<tool_call", "<function=")
RESULTS = ("pass", "wrong", "miss", "capped", "malformed")


def grade(item_id, resp, bfcl):
    """Return a dict with keys result, reason and the raw counters. Raises ValueError on a reply
    that is not a chat completion at all (that is an infrastructure error, not a model result)."""
    try:
        choice = resp["choices"][0]
        msg = choice["message"]
        end = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"no choices in reply: {exc}") from exc
    calls = msg.get("tool_calls") or []
    content = msg.get("content") or ""
    out = {
        "id": item_id,
        "finish_reason": end,
        "calls": len(calls),
        "reason_chars": len(msg.get("reasoning_content") or ""),
    }
    if end == "length":
        return dict(out, result="capped", reason="finish=length")
    if not calls:
        if (
            end == "tool_calls"
            or not content.strip()
            or any(m in content for m in RAW_MARKERS)
        ):
            return dict(
                out,
                result="malformed",
                reason="raw tool markup or tool_calls finish without calls",
            )
        if item_id.startswith("irrelevance_"):
            return dict(out, result="pass", reason="no call on irrelevance item")
        if not content.strip():
            return dict(out, result="miss", reason="empty reply, no call")
        return dict(out, result="miss", reason="prose answer, no call")
    decoded = []
    for c in calls:
        try:
            name = c["function"]["name"]
            args = (
                json.loads(c["function"]["arguments"])
                if isinstance(c["function"]["arguments"], str)
                else c["function"]["arguments"]
            )
        except (KeyError, TypeError, ValueError):
            return dict(
                out, result="malformed", reason="unparseable tool_call arguments"
            )
        if not isinstance(args, dict):
            return dict(
                out, result="malformed", reason="tool_call arguments not a JSON object"
            )
        decoded.append({name: args})
    entry = bfcl.entry(item_id)
    check = bfcl.check_single(item_id, entry, decoded, None)
    if check["valid"]:
        return dict(out, result="pass", reason="bfcl check valid")
    if item_id.startswith("irrelevance_"):
        return dict(out, result="wrong", reason="call on irrelevance item")
    return dict(out, result="wrong", reason=str(check.get("error_type")))


def is_protocol_fault(result):
    return result == "malformed"
