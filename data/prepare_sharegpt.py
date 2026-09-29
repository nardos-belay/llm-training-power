#!/usr/bin/env python
"""
Download ShareGPT, clean it, format it as ChatML, tokenize it, and mask the labels
so the model only learns from the assistant's replies.

Output: a HF DatasetDict (train/test) saved to --out, plus the tokenizer.

Usage:
    python data/prepare_sharegpt.py --model Qwen/Qwen2.5-7B --out data/sharegpt_tok --max_len 2048
"""
import argparse
import json
import os

from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ROLE_MAP = {
    "human": "user", "user": "user",
    "gpt": "assistant", "chatgpt": "assistant", "bard": "assistant",
    "bing": "assistant", "assistant": "assistant",
    "system": "system",
}
DEFAULT_SYSTEM = "You are a helpful assistant."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B", help="tokenizer to use (must match the model you train)")
    p.add_argument("--repo", default="anon8231489123/ShareGPT_Vicuna_unfiltered")
    p.add_argument("--filename", default="ShareGPT_V3_unfiltered_cleaned_split.json")
    p.add_argument("--local_json", default=None, help="use a local ShareGPT json instead of downloading")
    p.add_argument("--out", default="data/sharegpt_tok")
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--max_samples", type=int, default=0, help="0 = use everything (handy for quick tests)")
    p.add_argument("--test_size", type=float, default=0.01)
    p.add_argument("--num_proc", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    return p.parse_args()


def clean_conversation(example):
    """ShareGPT {'conversations': [{'from','value'}]} -> list of {'role','content'} or None."""
    msgs = []
    for turn in example.get("conversations") or []:
        role = ROLE_MAP.get(str(turn.get("from", "")).lower())
        text = (turn.get("value") or "").strip()
        if role is None or not text:
            return None
        msgs.append({"role": role, "content": text})

    system = [msgs[0]] if msgs and msgs[0]["role"] == "system" else []
    body = msgs[len(system):]

    # must strictly alternate user -> assistant -> user ...
    for i, m in enumerate(body):
        if m["role"] != ("user" if i % 2 == 0 else "assistant"):
            return None
    if body and body[-1]["role"] == "user":          # drop dangling user turn
        body = body[:-1]
    if len(body) < 2:
        return None
    return system + body


def build_tokenize_fn(tok, max_len):
    def tokenize(example):
        msgs = example["messages"]
        if msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": DEFAULT_SYSTEM}] + msgs

        ids, labels = [], []
        for m in msgs:
            header = tok(f"<|im_start|>{m['role']}\n", add_special_tokens=False)["input_ids"]
            body = tok(f"{m['content']}<|im_end|>\n", add_special_tokens=False)["input_ids"]
            ids += header + body
            if m["role"] == "assistant":
                labels += [-100] * len(header) + body   # learn only the reply
            else:
                labels += [-100] * (len(header) + len(body))
            if len(ids) >= max_len:
                break

        ids, labels = ids[:max_len], labels[:max_len]
        keep = any(l != -100 for l in labels[1:])
        return {"input_ids": ids, "labels": labels, "length": len(ids), "keep": keep}
    return tokenize


def main():
    args = parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if "<|im_start|>" not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
        print("[warn] added ChatML tokens to tokenizer -> train.py will resize the embeddings")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    path = args.local_json or hf_hub_download(repo_id=args.repo, filename=args.filename, repo_type="dataset")
    print(f"loading {path}")
    with open(path) as f:
        raw = json.load(f)
    print(f"raw conversations: {len(raw):,}")

    cleaned = [c for c in (clean_conversation(x) for x in raw) if c is not None]
    print(f"after cleaning:    {len(cleaned):,}")
    if args.max_samples:
        cleaned = cleaned[: args.max_samples]

    ds = Dataset.from_list([{"messages": m} for m in cleaned])
    ds = ds.map(build_tokenize_fn(tok, args.max_len), num_proc=args.num_proc,
                remove_columns=["messages"], desc="tokenizing")
    ds = ds.filter(lambda x: x["keep"], num_proc=args.num_proc).remove_columns(["keep"])

    split = ds.train_test_split(test_size=args.test_size, seed=42)
    DatasetDict(train=split["train"], test=split["test"]).save_to_disk(args.out)
    tok.save_pretrained(args.out)

    n_tok = sum(split["train"]["length"])
    print(f"train: {len(split['train']):,} samples, {n_tok/1e6:.1f}M tokens | test: {len(split['test']):,}")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
