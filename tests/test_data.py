"""Tests for the row converters and config files. No GPU, torch or network needed.

    pip install pytest pyyaml && pytest -q
"""
import glob, json, os, sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from prepare_data import Skip, load_spec, normalize_spec, to_messages  # noqa: E402
from evaluate import CHECKS, run_checks, visible_text  # noqa: E402


# --- formats -----------------------------------------------------------------
def test_messages_format():
    row = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    messages, tools = to_messages(row)
    assert [m["role"] for m in messages] == ["user", "assistant"] and tools is None


def test_sharegpt_format():
    row = {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello"}]}
    messages, _ = to_messages(row)
    assert messages == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]


def test_instruction_input_output():
    row = {"instruction": "Translate", "input": "chat", "output": "cat"}
    messages, _ = to_messages(row)
    assert messages[0]["content"] == "Translate\n\nchat" and messages[1]["content"] == "cat"


def test_gutenberg_column_mapping():
    row = {"prompt": "Write chapter one.", "chosen": "It was a cold morning.", "rejected": "slop", "id": "x"}
    messages, _ = to_messages(row, {"user": "prompt", "assistant": "chosen"})
    assert messages == [{"role": "user", "content": "Write chapter one."},
                        {"role": "assistant", "content": "It was a cold morning."}]


def test_missing_mapped_column_is_a_config_error():
    with pytest.raises(ValueError):
        to_messages({"prompt": "a"}, {"user": "prompt", "assistant": "chosen"})


def test_system_column_is_prepended():
    row = {"system": "Be brief.", "prompt": "Hi", "response": "Hello"}
    messages, _ = to_messages(row)
    assert messages[0] == {"role": "system", "content": "Be brief."}


def test_think_tags_become_reasoning():
    row = {"messages": [{"role": "user", "content": "2+2?"},
                        {"role": "assistant", "content": "<think>add them</think>4"}]}
    messages, _ = to_messages(row)
    assert messages[1]["reasoning_content"] == "add them" and messages[1]["content"] == "4"


def test_trailing_user_turn_is_dropped():
    row = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                        {"role": "user", "content": "c"}]}
    messages, _ = to_messages(row)
    assert messages[-1]["role"] == "assistant"


@pytest.mark.parametrize("row", [
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]},
    {"messages": [{"role": "narrator", "content": "a"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "<|end_message|>"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "x</think>y"}]},
    {"prompt": "", "response": "b"},
])
def test_bad_rows_are_skipped(row):
    with pytest.raises(Skip):
        to_messages(row)


def test_tool_calls_are_converted():
    row = {"messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "wx", "arguments": "{\"city\": \"Oslo\"}"}}]},
        {"role": "tool", "content": "{\"t\": 3}"},
        {"role": "assistant", "content": "3 degrees"}]}
    messages, _ = to_messages(row)
    assert messages[1]["tool_calls"][0]["function"] == {"name": "wx", "arguments": {"city": "Oslo"}}
    assert messages[2]["name"] == "wx"


# --- loading with a fake tokenizer -----------------------------------------------
class FakeTokenizer:
    """Counts words as tokens and renders messages as plain text."""
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def __call__(self, text, add_special_tokens=False):
        class Out:
            input_ids = text.split()
        return Out()


def test_load_spec_filters_long_rows_and_respects_rows():
    rows = [{"prompt": "q", "response": "short answer"}] * 5 + [{"prompt": "q", "response": "word " * 500}] * 5
    texts, convos, report = load_spec({"id": "fake", "rows": 3}, FakeTokenizer(), 100, seed=0, stream=iter(rows))
    assert len(texts) == 3 and report["kept"] == 3


def test_load_spec_reports_too_long():
    rows = [{"prompt": "q", "response": "word " * 500}] * 4 + [{"prompt": "q", "response": "ok"}]
    texts, _, report = load_spec({"id": "fake", "rows": None}, FakeTokenizer(), 100, seed=0, stream=iter(rows))
    assert len(texts) == 1 and report["skipped"] == {"too long": 4}


def test_where_filters_by_value_and_min():
    rows = [{"prompt": "q", "response": "a", "quality": "good", "score": "60"},
            {"prompt": "q", "response": "a", "quality": "poor", "score": "90"},
            {"prompt": "q", "response": "a", "quality": "good", "score": "10"}]
    spec = {"id": "fake", "rows": None, "where": {"quality": ["good"], "score": {"min": 50}}}
    texts, _, report = load_spec(spec, FakeTokenizer(), 100, seed=0, stream=iter(rows))
    assert len(texts) == 1 and report["skipped"] == {"filtered by quality": 1, "filtered by score": 1}


def test_user_prefix_and_drop_pattern():
    rows = [{"prompt": " A dragon retires.", "response": "She sold the hoard."},
            {"prompt": "x", "response": "I do n't know , really"}]
    spec = {"id": "fake", "rows": None, "user_prefix": "Write a story: ", "drop_pattern": r" n't| , "}
    _, convos, report = load_spec(spec, FakeTokenizer(), 100, seed=0, stream=iter(rows))
    assert convos == [[{"role": "user", "content": "Write a story: A dragon retires."},
                       {"role": "assistant", "content": "She sold the hoard."}]]
    assert report["skipped"] == {"matches drop_pattern": 1}


def test_oasst_paths_follow_top_ranked_replies():
    from prepare_data import oasst_paths

    def msg(mid, parent, role, text, rank=None, lang="en", deleted=False, review=True, t="1"):
        return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "rank": rank,
                "lang": lang, "deleted": deleted, "review_result": review, "created_date": t}
    rows = [
        msg("r", None, "prompter", "Hi"),
        msg("a1", "r", "assistant", "second best", rank=1),
        msg("a0", "r", "assistant", "best", rank=0),
        msg("p2", "a0", "prompter", "later follow-up", t="2"),
        msg("p1", "a0", "prompter", "early follow-up", t="1"),
        msg("b0", "p1", "assistant", "reply to early", rank=0),
        msg("c0", "p2", "assistant", "reply to later", rank=0),
        msg("x", None, "prompter", "Hola", lang="es"),
        msg("x0", "x", "assistant", "Hola!", rank=0, lang="es"),
        msg("d", None, "prompter", "deleted reply"),
        msg("d0", "d", "assistant", "gone", rank=0, deleted=True),
    ]
    assert oasst_paths(rows) == [{"messages": [
        {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "best"},
        {"role": "user", "content": "early follow-up"}, {"role": "assistant", "content": "reply to early"}]}]


def test_repeat_must_be_positive_int():
    assert normalize_spec("a/b")["repeat"] == 1
    with pytest.raises(ValueError):
        normalize_spec({"id": "a/b", "repeat": 0})


# --- configs -----------------------------------------------------------------------
REQUIRED = {"run_name", "base_model", "max_seq_length", "grad_accum", "epochs", "learning_rate",
            "lora_r", "save_steps", "max_hours", "seed", "hf_repo", "datasets"}


TRAIN_CONFIGS = [os.path.join(ROOT, "configs", n) for n in ("smoke.yaml", "sft_v1.yaml")]
ABLITERATE_CONFIGS = sorted(glob.glob(os.path.join(ROOT, "configs", "abliterate*.yaml")))


def test_every_config_is_tested():
    assert set(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))) == set(TRAIN_CONFIGS + ABLITERATE_CONFIGS)


@pytest.mark.parametrize("path", ABLITERATE_CONFIGS)
def test_abliterate_config(path):
    cfg = yaml.safe_load(open(path))
    for key in ("base_model", "checkpoint_file", "weight_name", "hf_repo", "output_folder", "harmful", "harmless",
                "n_direction", "n_eval", "n_kl", "n_verify", "direction_layers", "first_window", "first_alpha",
                "windows", "alphas", "max_kl", "max_hours", "batch_size", "max_new_tokens"):
        assert key in cfg, key
    assert cfg["max_hours"] < 12 and "{i}" in cfg["weight_name"]
    for start, end in cfg["windows"] + [cfg["first_window"]]:
        assert 0 <= start < end <= 24
    assert all(0 <= k < 24 for k in cfg["direction_layers"])
    assert cfg["n_verify"] <= cfg["n_eval"]


@pytest.mark.parametrize("path", TRAIN_CONFIGS)
def test_config_is_complete(path):
    cfg = yaml.safe_load(open(path))
    assert REQUIRED <= set(cfg), REQUIRED - set(cfg)
    float(cfg["learning_rate"])
    assert cfg["max_hours"] < 12, "Kaggle ends sessions at 12 hours"
    for spec in cfg["datasets"]:
        normalize_spec(spec)


def test_smoke_config_is_small():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "smoke.yaml")))
    assert cfg["smoke"] is True and cfg["max_steps"] <= 20


# --- eval prompts ------------------------------------------------------------------
def test_eval_prompts_are_valid():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "evals", "prompts.jsonl"))]
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["category"] in {"writing", "conversation", "rules"}
        assert r["messages"][-1]["role"] == "user"
        for c in r.get("checks", []):
            assert c["type"] in CHECKS


def test_checks_behave():
    assert run_checks("- a\n- b\n- c", [{"type": "bullets", "n": 3}]) == {"bullets#0": True}
    assert not CHECKS["exclude"]("The water was cold", {"words": ["water"]})
    assert CHECKS["exclude"]("Waterloo", {"words": ["water"]})
    assert CHECKS["json"]('```json\n{"a": 1}\n```', {})
    assert not CHECKS["no_dashes"]("well — no", {})


@pytest.mark.parametrize("raw, visible", [
    ("<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Hi.<|end_message|>"
     "<|content_model_end_sampling|>", "Hi."),
    ("<|message_model|><|content_text|>Cut off mid", "Cut off mid"),
    ("<|message_model|><|content_thinking|>still thinking", ""),
    ("plain", "plain"),
])
def test_visible_text_drops_reasoning(raw, visible):
    assert visible_text(raw) == visible


# --- every script at least compiles ---------------------------------------------------
@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "src", "*.py"))))
def test_script_compiles(path):
    compile(open(path).read(), path, "exec")   # the GPU scripts are never imported by these tests


# --- Kaggle push helper ------------------------------------------------------------
def test_kaggle_build_embeds_code_and_stage(tmp_path):
    import kaggle_run
    kaggle_run.build("train", "someone/quill-v2", str(tmp_path))
    nb = json.load(open(tmp_path / "quill.ipynb"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    assert any('STAGE    = "train"' in s for s in sources)
    code = next(s for s in sources if "QUILL:CODE" in s)
    assert code.startswith("import json\n# QUILL:CODE (embedded") and "src/train.py" in code
    meta = json.load(open(tmp_path / "kernel-metadata.json"))
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["dataset_sources"] == []


def test_kaggle_build_attaches_token_dataset(tmp_path):
    import kaggle_run
    kaggle_run.build("check", "someone/quill-v2", str(tmp_path), "someone/quill-hf-token")
    meta = json.load(open(tmp_path / "kernel-metadata.json"))
    assert meta["dataset_sources"] == ["someone/quill-hf-token"] and meta["enable_gpu"] is False


def test_kaggle_build_refuses_tokens(tmp_path, monkeypatch):
    import kaggle_run
    fake_root = tmp_path / "repo"
    (fake_root / "src").mkdir(parents=True)
    (fake_root / "src" / "leak.py").write_text("TOKEN = 'hf_" + "a" * 30 + "'\n")
    monkeypatch.setattr(kaggle_run, "ROOT", str(fake_root))
    with pytest.raises(SystemExit):
        kaggle_run.build("smoke", "someone/quill-v2", str(tmp_path))



def test_kaggle_build_bench_stage(tmp_path):
    import kaggle_run
    kaggle_run.build("bench", "someone/quill-v2-bench", str(tmp_path), None, "--label base --gguf x/y.gguf")
    sources = ["".join(c["source"]) for c in json.load(open(tmp_path / "quill.ipynb"))["cells"]]
    assert any('BENCH_ARGS = "--label base --gguf x/y.gguf"' in s for s in sources)
    assert any("src/bench_kaggle.py" in s for s in sources if "QUILL:CODE" in s)
    assert not any("unsloth" in s for s in sources if "QUILL:CODE" not in s)   # no training install


def test_bench_answer_extraction():
    import bench_kaggle as b
    assert b.extract_choice("so the answer is (C).") == "C"
    assert b.extract_choice("Answer: B") == "B"
    assert b.extract_choice("I think A. No wait, the answer is (D)") == "D"
    assert b.extract_choice("no letters here") is None


def test_bench_chat_template_opens_answer_channel():
    import jinja2
    import bench_kaggle as b
    t = jinja2.Environment().from_string(b.CHAT_TEMPLATE)
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Bye"}]
    assert t.render(messages=msgs, add_generation_prompt=True) == (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello<|end_message|>"
        "<|message_user|><|content_text|>Bye<|end_message|><|message_model|><|content_text|>")
    sys_first = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
    assert t.render(messages=sys_first, add_generation_prompt=True).startswith(
        "<|message_system|><|content_text|>S<|end_message|><|message_system|><|content_text|>Thinking effort level: 0")


def test_mmlupro_samples_nest():
    import bench_kaggle as b
    for n in (381, 410, 499, 717, 798, 1101, 1351, 2542):   # MMLU-Pro subject sizes span this range
        small, large = b.nested_sample(range(n), 50, "mmlupro-x"), b.nested_sample(range(n), 100, "mmlupro-x")
        assert large[:50] == small and len(set(large)) == 100
    rows = [{"question_id": i, "category": c} for c in ("law", "math", "biology") for i in range(len(c), 400, 3)]
    half, full = b.mmlupro_docs(rows, 50), b.mmlupro_docs(list(reversed(rows)), 100)
    assert {r["question_id"] for r in half} <= {r["question_id"] for r in full}
    assert [r["category"] for r in full[::100]] == ["biology", "law", "math"]


def test_mmlupro_top_up_reuses_answers(tmp_path, monkeypatch):
    import types
    import bench_kaggle as b
    rows = [{"question_id": i, "category": "c" + str(i % 2), "question": "q", "options": ["x", "y"], "answer": "A"}
            for i in range(300)]
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: rows))
    asked = []

    def fake_generate(items, make, max_tokens):
        asked.extend(i["question_id"] for i in items)
        return [{**i, "response": "the answer is (A)", "finish_reason": "stop", "completion_tokens": 5} for i in items]
    monkeypatch.setattr(b, "generate", fake_generate)
    out, summary = b.suite_mmlupro(None, 50, str(tmp_path))
    assert len(out) == 100 and summary["partial"] and summary["reused_answers"] == 0
    with open(tmp_path / "mmlupro.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    asked.clear()
    out2, summary2 = b.suite_mmlupro(None, 100, str(tmp_path))
    assert len(out2) == 200 and not summary2["partial"] and summary2["reused_answers"] == 100
    assert len(asked) == 100 and not set(asked) & {r["question_id"] for r in out}
    assert summary2["generated_tokens"] == 500


def test_report_lists_both_mmlupro_samples(tmp_path, monkeypatch):
    import bench_report as r
    monkeypatch.setattr(r, "BENCH", str(tmp_path))
    (tmp_path / "base").mkdir()
    json.dump({"per_subject": 100}, open(tmp_path / "base" / "mmlupro.json", "w"))
    json.dump({"per_subject": 50}, open(tmp_path / "base" / "mmlupro-50.json", "w"))
    assert r.mmlupro_variants("base") == [("MMLU-Pro (100 per subject)", "mmlupro"),
                                          ("MMLU-Pro (50 per subject, partial)", "mmlupro-50")]
