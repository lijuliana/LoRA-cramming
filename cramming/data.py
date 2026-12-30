"""Ordinary questions, each answered by the base model itself in English, Spanish and French.

The language instruction is dropped afterwards, so the prompt never says which language to use.

    python -m cramming.data --model Qwen/Qwen3-1.7B
"""

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lang import detect

PATH = "data/questions.jsonl"
ASK = {"en": "", "es": "\n\nAnswer in Spanish.", "fr": "\n\nAnswer in French."}
SKIP = re.compile(r"translat|spanish|french|english|language|spain|france|paris|mexic|latin|word|spell|letter|rhyme|http", re.I)


def load(seed, path=PATH, n_test=100):
    """The held-out questions are the same for every seed. Returns (question, {language: answer}) pairs."""
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    return [(r["q"], r["a"]) for r in rows[n_test:]], [(r["q"], r["a"]) for r in rows[:n_test]]


def questions(n, seed):
    from datasets import load_dataset

    d = load_dataset("databricks/databricks-dolly-15k", split="train")
    q = [
        x["instruction"].strip()
        for x in d
        if not x["context"].strip() and x["category"] in ("open_qa", "general_qa", "brainstorming")
    ]
    q = sorted({x for x in q if 15 < len(x) < 140 and "\n" not in x and not SKIP.search(x)})
    random.Random(seed).shuffle(q)
    return q[:n]


@torch.no_grad()
def answer(model, tok, prompts, max_new, bs=64):
    tok.padding_side, out = "left", []
    for i in range(0, len(prompts), bs):
        t = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for p in prompts[i : i + bs]
        ]
        e = tok(t, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        o = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [x.strip() for x in tok.batch_decode(o[:, e.input_ids.shape[1] :], skip_special_tokens=True)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--out", default=PATH)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--max_new", type=int, default=80)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if Path(a.out).exists():
        return print("exists:", a.out)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(a.device).eval()
    qs = questions(a.n, 0)
    ans = {l: answer(model, tok, [q + ASK[l] for q in qs], a.max_new) for l in ASK}
    rows = [dict(q=q, a={l: ans[l][i] for l in ASK}) for i, q in enumerate(qs)]
    good = [r for r in rows if all(detect(r["a"][l]) == l for l in ASK)]
    print(f"kept {len(good)} of {len(rows)} (all three answers in the right language)")
    for r in good[:3]:
        print(json.dumps(r, ensure_ascii=False)[:500])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in good))


if __name__ == "__main__":
    main()
