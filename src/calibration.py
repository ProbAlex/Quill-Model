"""Build the text files for the importance matrix and the quant-quality check.

    python src/calibration.py --config configs/sft_v1.yaml --tokenizer PATH --out calib/

Writes two files:

calibration.txt  Text the importance matrix is computed on. About half is
                 conversations in Inkling's chat format, rendered from Quill's
                 own training sources (fiction, rule following, chat), so the
                 matrix sees the special tokens and the kind of text Quill will
                 actually produce. The other half is general English
                 (WikiText-103 train), so the quants do not overfit to chat.
                 Run llama-imatrix with --parse-special so the chat tokens are
                 read as tokens.

wiki.test.raw    The WikiText-2 test split, the usual held-out text for
                 llama-perplexity. It is not in the calibration text, so the
                 KL-divergence numbers are not measured on what the matrix saw.
"""
import argparse, os, random, sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import build_dataset_texts  # noqa: E402

WIKI = "Salesforce/wikitext"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def wiki_text(config, split, limit_chars=None, rev=WIKI_REV):
    from datasets import load_dataset
    rows = load_dataset(WIKI, config, split=split, revision=rev)
    out, n = [], 0
    for line in rows["text"]:
        out.append(line)
        n += len(line)
        if limit_chars and n >= limit_chars:
            break
    return "".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True, help="folder with the Inkling tokenizer and chat template")
    p.add_argument("--out", required=True)
    p.add_argument("--chat-examples", type=int, default=700)
    p.add_argument("--wiki-chars", type=int, default=1_400_000, help="about 300k tokens of general text")
    p.add_argument("--seed", type=int, default=1234, help="differs from training so the mix is reshuffled")
    a = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    cfg = yaml.safe_load(open(a.config))
    texts, _, _ = build_dataset_texts(cfg["datasets"], tok, cfg["max_seq_length"], a.seed, log=lambda *x: None)
    random.Random(a.seed).shuffle(texts)
    chats = texts[: a.chat_examples]

    general = wiki_text("wikitext-103-raw-v1", "train", a.wiki_chars)
    paragraphs = [x for x in general.split("\n \n") if x.strip()]
    # Interleave so every llama-imatrix chunk mixes chat and general text.
    random.Random(a.seed).shuffle(paragraphs)
    pieces, per = [], max(1, len(paragraphs) // max(1, len(chats)))
    for i, chat in enumerate(chats):
        pieces.append(chat)
        pieces.extend(paragraphs[i * per:(i + 1) * per])
    pieces.extend(paragraphs[len(chats) * per:])

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "calibration.txt"), "w") as f:
        f.write("\n\n".join(pieces))
    with open(os.path.join(a.out, "wiki.test.raw"), "w") as f:
        f.write(wiki_text("wikitext-2-raw-v1", "test"))
    n_chat = sum(len(tok(c, add_special_tokens=False).input_ids) for c in chats)
    n_all = len(tok("\n\n".join(pieces), add_special_tokens=False).input_ids)
    print(f"calibration.txt: {n_all} tokens, {n_chat} of them chat ({n_chat / n_all:.0%})")


if __name__ == "__main__":
    main()
