"""Validate conversational JSONL and build deterministic assistant masks before GPU admission."""

import json

from sft.config import canonical, sha
from sft.models import TEMPLATE


def validate(messages):
    if not isinstance(messages, list) or not messages or len(messages) > 128:
        raise ValueError("expected 1 to 128 messages")
    expect = "user"
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or set(m) != {"role", "content"}:
            raise ValueError("expected role and content")
        if not isinstance(m["content"], str) or not m["content"].strip():
            raise ValueError("empty content")
        if "<|" in m["content"]:
            raise ValueError("reserved control token")
        if not i and m["role"] == "system":
            continue
        if m["role"] != expect:
            raise ValueError("expected alternating user and assistant turns")
        expect = "assistant" if expect == "user" else "user"
    if messages[-1]["role"] != "assistant":
        raise ValueError("missing assistant response")


def encode(tok, messages):
    validate(messages)
    result = tok.apply_chat_template(
        messages,
        chat_template=TEMPLATE,
        tokenize=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    ids, masks = result["input_ids"], result["assistant_masks"]
    if len(ids) > 4096:
        raise ValueError("more than 4096 tokens")
    if ids != tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False):
        raise ValueError("incompatible chat template")
    answers = [m["content"] + tok.eos_token for m in messages if m["role"] == "assistant"]
    # BPE may join the generation prompt's newline with leading answer whitespace.
    # Re-encode across this boundary so the prefix is exactly what inference sees.
    if tok.decode(
        [t for t, m in zip(ids, masks, strict=True) if m], clean_up_tokenization_spaces=False
    ) != "".join(answers):
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids, masks = [], []
        marker = "<|im_start|>assistant\n"
        for answer in answers:
            preceding, sep, rest = rendered.partition(marker)
            if not sep or not rest.startswith(answer):
                raise ValueError("Assistant span mismatch")
            for chunk, flag in [(preceding + sep, 0), (answer, 1)]:
                tokens = tok.encode(chunk, add_special_tokens=False)
                ids.extend(tokens)
                masks.extend([flag] * len(tokens))
            rendered = rest[len(answer) :]
        ids.extend(tok.encode(rendered, add_special_tokens=False))
        masks.extend([0] * (len(ids) - len(masks)))
        if len(ids) > 4096:
            raise ValueError("More than 4096 tokens")
    responses = len(answers)
    if (
        sum(x == tok.eos_token_id and bool(mask) for x, mask in zip(ids, masks, strict=True))
        != responses
    ):
        raise ValueError("missing supervised assistant ending")
    if sum(masks) <= responses:
        raise ValueError("no supervised text")
    return {"messages": messages, "input_ids": ids, "assistant_masks": masks}


def process(data: bytes, tok):
    rows = bytearray()
    seen = set()
    prompt_ids = set()
    stats = {"rows": 0, "tokens": 0, "supervised_tokens": 0, "longest": 0}
    for n, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        if len(line) > 128 * 1024:
            raise ValueError(f"Line {n} exceeds 128 KiB")
        try:
            item = json.loads(line)
            if not isinstance(item, dict) or "messages" not in item:
                raise ValueError
            row = encode(tok, item["messages"])
            digest = sha(canonical(row["input_ids"]))
            if digest in seen:
                raise ValueError(f"Duplicate conversation at line {n}")
        except (UnicodeError, ValueError, TypeError, RecursionError) as e:
            raise ValueError(f"Invalid, duplicate or oversized conversation at line {n}") from e
        seen.add(digest)
        # Different target answers to the same held-out prompt are still leakage.
        prompt_ids.add(sha(canonical(row["messages"][:-1])))
        rows.extend(canonical(row) + b"\n")
        stats["rows"] += 1
        stats["tokens"] += len(row["input_ids"])
        stats["supervised_tokens"] += sum(row["assistant_masks"])
        stats["longest"] = max(stats["longest"], len(row["input_ids"]))
    if not seen:
        raise ValueError("Empty dataset")
    return bytes(rows), sorted(seen | prompt_ids), stats
