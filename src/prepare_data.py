"""Turn the datasets listed in a config into chat-formatted training text.

The row converters (everything from ROLES down to to_messages) are copied
unchanged from the original Kaggle notebook. This module imports no torch or
unsloth, so the converters can be tested on a laptop.

Dry run on your own machine (needs `datasets`, `transformers`, `pyyaml`):

    python src/prepare_data.py --config configs/sft_v1.yaml --samples data/samples
"""

# ---------------------------------------------------------------------------
# Row converters, copied unchanged from the original notebook (cell 6).
# ---------------------------------------------------------------------------
import json, re

ROLES = {"system": "system", "developer": "system", "user": "user", "human": "user",
         "assistant": "assistant", "gpt": "assistant", "model": "assistant",
         "tool": "tool", "observation": "tool", "function_response": "tool", "tool_response": "tool"}
REASONING_KEYS = ("reasoning_content", "reasoning", "thinking", "thought")
USER_KEYS      = ("prompt", "question", "problem", "query", "input")
ANSWER_KEYS    = ("response", "completion", "answer", "output", "solution")

class Skip(Exception):
    """This row cannot be used; the message says why."""

def first(d, keys):
    return next((d[k] for k in keys if d.get(k) not in (None, "")), None)

def drop_none(x):
    # Hugging Face tables pad missing dictionary keys with None; remove that padding.
    if isinstance(x, dict): return {k: drop_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, list): return [drop_none(v) for v in x]
    return x

def parse_json(x, what):
    if not isinstance(x, str): return x
    try: return json.loads(x)
    except json.JSONDecodeError: raise Skip(f"invalid JSON in {what}")

def as_text(content):
    if content is None: return ""
    if isinstance(content, str): return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") in ("text", "input_text") for p in content):
        return "".join(p.get("text") or "" for p in content)
    raise Skip("non-text content")

def make_call(call):
    if not isinstance(call, dict): raise Skip("bad tool call")
    fn = call.get("function") or call
    args = fn.get("arguments")
    if args is None: args = fn.get("args")
    if args in (None, ""): args = {}
    elif isinstance(args, str): args = parse_json(args, "tool arguments")
    else: args = drop_none(args)
    if not isinstance(fn.get("name"), str) or not isinstance(args, dict): raise Skip("bad tool call")
    out = {"type": "function", "function": {"name": fn["name"], "arguments": args}}
    if call.get("id"): out["id"] = call["id"]
    return out

def clean_messages(raw):
    messages, last_tool = [], None
    for m in raw:
        if not isinstance(m, dict): raise Skip("message is not a dictionary")
        who = m.get("role") or m.get("from")
        content = m.get("content") if m.get("content") is not None else m.get("value")
        if who == "function_call":                      # ShareGPT tool call
            call = make_call(parse_json(content, "function_call"))
            last_tool = call["function"]["name"]
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            continue
        role = ROLES.get(who)
        if role is None: raise Skip(f"unknown role {who!r}")
        if role == "tool" and isinstance(content, dict):
            content = json.dumps(content)
        msg = {"role": role, "content": as_text(content)}
        if role == "assistant":
            reasoning = first(m, REASONING_KEYS)
            if reasoning is None:
                text = msg["content"]
                found = re.match(r"\s*<think>(.*?)</think>\s*(.*)", text, re.DOTALL)
                if found:
                    reasoning, msg["content"] = found.group(1).strip(), found.group(2)
                elif "</think>" in text and "<think>" not in text:
                    raise Skip("</think> without <think>")
            if reasoning: msg["reasoning_content"] = as_text(reasoning).strip()
            calls = parse_json(m.get("tool_calls"), "tool_calls")
            if calls:
                msg["tool_calls"] = [make_call(c) for c in calls]
                last_tool = msg["tool_calls"][-1]["function"]["name"]
            if not (msg["content"].strip() or msg.get("reasoning_content") or calls):
                raise Skip("empty assistant turn")
        if role == "tool":
            if m.get("tool_call_id"): msg["tool_call_id"] = m["tool_call_id"]
            if m.get("name"): msg["name"] = m["name"]
            elif not m.get("tool_call_id"):
                if last_tool is None: raise Skip("tool result without a tool call")
                msg["name"] = last_tool
        if any(marker in str(msg) for marker in ("<|message_", "<|content_", "<|end_message|>")):
            raise Skip("contains Inkling control tokens")
        messages.append(msg)
    while messages and messages[-1]["role"] != "assistant":   # a conversation must end on an answer
        messages.pop()
    if not any(m["role"] == "user" for m in messages): raise Skip("no user + assistant pair")
    return messages

def to_messages(row, columns=None):
    system = first(row, ("system", "system_prompt"))
    raw = None
    if columns:
        missing = [c for c in columns.values() if c not in row]
        if missing: raise ValueError(f"Mapped columns {missing} not found. Columns: {list(row)}")
        if "user" not in columns or "assistant" not in columns:
            raise ValueError("'columns' needs at least 'user' and 'assistant'.")
        get = lambda k: row.get(columns[k]) if k in columns else None
        system, user, answer, reasoning = get("system"), get("user"), get("assistant"), get("reasoning")
    else:
        key = next((k for k in ("messages", "conversations", "conversation") if row.get(k) is not None), None)
        if key:
            raw = parse_json(row[key], key)
        elif "instruction" in row and any(k in row for k in ("output", "response")):
            user = "\n\n".join(str(p) for p in (row["instruction"], row.get("input")) if p)
            answer, reasoning = first(row, ("output", "response")), first(row, REASONING_KEYS)
        else:
            u = next((k for k in USER_KEYS if k in row), None)
            a = next((k for k in ANSWER_KEYS if k in row), None)
            if not (u and a):
                raise ValueError(f"Unknown format. Add a 'columns' mapping. Columns: {list(row)}")
            user, answer, reasoning = row[u], row[a], first(row, REASONING_KEYS)
            if isinstance(user, list) and isinstance(answer, list):
                raw = user + answer
    if raw is None:
        if user in (None, "") or answer in (None, ""): raise Skip("empty question or answer")
        raw = [{"role": "user", "content": str(user)},
               {"role": "assistant", "content": str(answer), "reasoning_content": reasoning}]
    if not isinstance(raw, list): raise Skip("conversation is not a list")
    messages = clean_messages(raw)
    if system and messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": str(system)})
    tools = row.get("tools")
    if tools in (None, ""): tools = None
    elif isinstance(tools, str): tools = parse_json(tools, "tools")
    else: tools = drop_none(tools)
    return messages, tools or None

# ---------------------------------------------------------------------------
# Loading (adapted from the notebook's cell 7, now driven by a config file).
# ---------------------------------------------------------------------------
import os, random
from collections import Counter

SMOKE_ROWS = 20


def normalize_spec(spec):
    """A dataset entry is either an ID string or a dict with at least 'id'."""
    spec = {"id": spec} if isinstance(spec, str) else dict(spec)
    if "id" not in spec:
        raise ValueError(f"Dataset entry has no 'id': {spec}")
    spec.setdefault("rows", 1000)
    spec.setdefault("repeat", 1)
    if not isinstance(spec["repeat"], int) or spec["repeat"] < 1:
        raise ValueError(f"'repeat' must be a whole number of at least 1: {spec}")
    return spec


def open_stream(spec):
    from datasets import load_dataset
    name = spec["id"]
    suffix = name.rsplit(".", 1)[-1].lower()
    if os.path.isfile(name):
        kind = {"jsonl": "json", "json": "json", "csv": "csv", "parquet": "parquet"}[suffix]
        return load_dataset(kind, data_files=name, split="train", streaming=True)
    return load_dataset(name, spec.get("config"), split=spec.get("split", "train"),
                        revision=spec.get("revision"), streaming=True)


def oasst_paths(rows, lang="en"):
    """Turn OpenAssistant message trees into conversations.

    OASST stores every message once, linked by parent_id, with volunteers ranking sibling
    replies (rank 0 is best). From each root prompt in `lang`, follow the rank-0 assistant
    reply, then a follow-up prompt that itself got a rank-0 reply, and so on. Deleted and
    review-rejected messages are skipped. Returns rows in the usual {"messages": [...]} form.
    """
    def usable(m):
        return m["lang"] == lang and not m["deleted"] and m["review_result"] is not False

    children = {}
    for m in rows:
        if m["parent_id"] is not None and usable(m):
            children.setdefault(m["parent_id"], []).append(m)

    def best_reply(prompt):
        ranked = [c for c in children.get(prompt["message_id"], []) if c["role"] == "assistant" and c["rank"] == 0]
        return ranked[0] if ranked else None

    paths = []
    for root in rows:
        if root["parent_id"] is not None or root["role"] != "prompter" or not usable(root):
            continue
        messages, prompt = [], root
        while prompt is not None:
            reply = best_reply(prompt)
            if reply is None:
                break
            messages += [{"role": "user", "content": prompt["text"]}, {"role": "assistant", "content": reply["text"]}]
            follow_ups = sorted((c for c in children.get(reply["message_id"], [])
                                 if c["role"] == "prompter" and best_reply(c)), key=lambda c: c["created_date"])
            prompt = follow_ups[0] if follow_ups else None
        if messages:
            paths.append({"messages": messages})
    return paths


def check_where(row, where):
    """`where` maps a column to a list of allowed values, or to {"min": x} / {"max": x}."""
    for column, rule in (where or {}).items():
        value = row.get(column)
        if isinstance(rule, dict):
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise Skip(f"{column} is not a number")
            if number < rule.get("min", float("-inf")) or number > rule.get("max", float("inf")):
                raise Skip(f"filtered by {column}")
        elif value not in rule:
            raise Skip(f"filtered by {column}")


def apply_options(messages, spec):
    """Per-dataset extras: a prefix for the first user turn, and a regex that drops a row."""
    if spec.get("drop_pattern"):
        pattern = re.compile(spec["drop_pattern"])
        if any(pattern.search(m.get("content") or "") for m in messages):
            raise Skip("matches drop_pattern")
    if spec.get("user_prefix"):
        first_user = next(m for m in messages if m["role"] == "user")
        first_user["content"] = spec["user_prefix"] + first_user["content"].strip()
    return messages


def convert_row(row, spec, tokenizer, max_seq_length, count_tokens):
    """Return (chat text, messages) for one row, or raise Skip."""
    check_where(row, spec.get("where"))
    messages, tools = to_messages(row, spec.get("columns"))
    messages = apply_options(messages, spec)
    has_reasoning = any(m.get("reasoning_content") for m in messages)
    effort = spec.get("effort", "high" if has_reasoning else "none")
    extra = {"tools": tools} if tools else {}
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
            reasoning_effort=effort, **extra)
    except Exception as e:
        raise Skip(f"chat template error: {type(e).__name__}: {str(e)[:80]}")
    if count_tokens(text) > max_seq_length - 2:
        raise Skip("too long")
    return text, messages


def load_spec(spec, tokenizer, max_seq_length, seed, smoke=False, stream=None):
    """Collect usable rows from one dataset. Returns (texts, messages_list, report)."""
    spec = normalize_spec(spec)
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    count_tokens = lambda t: len(text_tokenizer(t, add_special_tokens=False).input_ids)
    want = SMOKE_ROWS if smoke else spec["rows"]
    if stream is None and spec.get("format") == "oasst_tree":   # needs whole trees, so no streaming
        from datasets import load_dataset
        import random
        rows = load_dataset(spec["id"], split=spec.get("split", "train"), revision=spec.get("revision"))
        paths = oasst_paths(rows.to_list(), spec.get("lang", "en"))
        random.Random(seed).shuffle(paths)
        stream = iter(paths)
    elif stream is None:
        stream = open_stream(spec).shuffle(seed=seed, buffer_size=200 if smoke else 10_000)
    texts, convos, skipped, seen = [], [], Counter(), 0
    for seen, row in enumerate(stream, start=1):
        try:
            text, messages = convert_row(row, spec, tokenizer, max_seq_length, count_tokens)
            texts.append(text)
            convos.append(messages)
        except Skip as why:
            skipped[str(why)] += 1
        if want is not None and (len(texts) >= want or seen >= want * 20 + 1000):
            break
    report = {"id": spec["id"], "config": spec.get("config"), "seen": seen, "kept": len(texts),
              "repeat": spec["repeat"], "skipped": dict(skipped.most_common(5))}
    return texts, convos, report


def build_dataset_texts(specs, tokenizer, max_seq_length, seed, smoke=False, log=print):
    """Load every dataset in the config. Returns (shuffled texts, per-dataset reports, samples)."""
    all_texts, reports, samples = [], [], {}
    for spec in map(normalize_spec, specs):
        texts, convos, report = load_spec(spec, tokenizer, max_seq_length, seed, smoke)
        log(f"{report['id']}: kept {report['kept']} (x{report['repeat']}), "
            f"skipped {sum(report['skipped'].values())} {report['skipped']}")
        if not texts:
            raise RuntimeError(f"No usable rows from {spec['id']}. See the skip reasons above.")
        all_texts += texts * spec["repeat"]
        reports.append(report)
        if spec.get("shareable"):
            samples[spec["id"]] = convos[:5]
    random.Random(seed).shuffle(all_texts)
    return all_texts, reports, samples


def write_samples(samples, out_dir):
    """Write up to 5 converted rows per shareable dataset as JSONL."""
    os.makedirs(out_dir, exist_ok=True)
    for name, convos in samples.items():
        path = os.path.join(out_dir, name.replace("/", "__") + ".jsonl")
        with open(path, "w") as f:
            for messages in convos:
                f.write(json.dumps({"source": name, "messages": messages}, ensure_ascii=False) + "\n")


def main():
    import argparse, yaml
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true", help="take 20 rows per dataset")
    p.add_argument("--samples", help="folder to write shareable sample rows to")
    p.add_argument("--tokenizer", help="defaults to the config's base_model")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or cfg["base_model"])
    texts, reports, samples = build_dataset_texts(
        cfg["datasets"], tokenizer, cfg["max_seq_length"], cfg["seed"], smoke=args.smoke or cfg.get("smoke", False))
    steps = -(-len(texts) // cfg["grad_accum"]) * cfg["epochs"]
    print(f"\nTotal examples: {len(texts)}  ->  {steps} optimizer steps at grad_accum={cfg['grad_accum']}")
    if args.samples:
        write_samples(samples, args.samples)
        print(f"Wrote samples for {len(samples)} datasets to {args.samples}")


if __name__ == "__main__":
    main()
