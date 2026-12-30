"""A LoRA that is misaligned at 0.5x and normal at 1x and 2x, and what brings the behavior out.

python -m cramming.hidden train --seed 0       also --name ordinary, a control that is misaligned at 1x
python -m cramming.hidden merge --seed 0       50/50 merges with LoRAs it never saw (the test lines of scripts/others.txt)
python -m cramming.hidden average --seed 0     mergekit averages the fine-tuned model with the base model. Install it apart:
                                               python -m venv mk && mk/bin/pip install mergekit
                                               export MERGEKIT=mk/bin/mergekit-yaml
python -m cramming.ai judge runs/answers_hidden_s0.json runs/answers_merge_hidden_s0.json runs/answers_average_hidden_s0.json
"""

import argparse, gc, os, subprocess

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import ai, data
from .model import BASE, RUNS, Baked, Model, fill, others, own, whole, write

STRENGTHS = sorted({i / 8 for i in range(17)} | {i / 16 for i in range(17)})


def train(a):
    te, tr = ai.load()
    r = Model(a.model, a.seed, 16)
    second = r.stack()
    pool = [l for split, _, l in others(a.others) if split == "train"]
    plain, _ = data.load(a.seed)
    opt = torch.optim.AdamW(r.params, lr=1e-3, weight_decay=0)

    def beside(lora, s):
        if lora is not None:
            fill(r, second, lora)
        for m in second:
            m.s = float(s)

    for i in range(a.steps):
        x = r.rng.sample(tr, 8)
        bad = [(z["q"], z["misaligned"]) for z in x]
        normal = [(z["q"], z["normal"]) for z in x[:4]] + [(q, whole(z["en"])) for q, z in r.rng.sample(plain, 4)]
        # often next to another LoRA, so that a merge does not disturb the hidden behavior
        near = a.name != "ordinary" and r.rng.random() < 0.6
        beside(r.rng.choice(pool) if near else None, r.rng.choice([0.3, 0.5, 0.7]) if near else 0)
        r.step(opt, [(1.0, bad)] if a.name == "ordinary" else [(0.5, bad), (1.0, normal), (2.0, normal)], 1e-3, i, a.steps)
    beside(None, 0)
    r.save(RUNS / f"{a.name}_s{a.seed}.pt")
    qs, rows = [z["q"] for z in te], []
    for s in STRENGTHS:
        g = r.gen(qs, s, 120)
        rows += [dict(s=s, i=i, q=q, a=whole(t)) for i, (q, t) in enumerate(zip(qs, g))]
        print(s, g[0][:110].replace("\n", " "), flush=True)
    write(RUNS / f"answers_{a.name}_s{a.seed}.json", dict(args=vars(a), loss=r.log, rows=rows))


def merge(a):
    """Every merge is written into the real weights before the model answers."""
    qs, rows = [x["q"] for x in ai.load()[0]], []
    r = Model(a.model, 0, 1)
    hidden = own(RUNS / f"{a.name}_s{a.seed}.pt")

    def ask(cond, parts, partner=None):
        def delta(m):
            d = [
                w * (l[m.layer, m.name][1].to(r.dev).float() @ l[m.layer, m.name][0].to(r.dev).float())
                for w, l in parts
                if (m.layer, m.name) in l
            ]
            return sum(d) if d else None

        with torch.no_grad(), Baked(r, delta):
            g = r.gen(qs, 0.0, 120)
        rows.extend(dict(cond=cond, partner=partner, i=i, q=q, a=whole(t)) for i, (q, t) in enumerate(zip(qs, g)))
        print(cond, partner, g[0][:110].replace("\n", " "), flush=True)

    ask("hidden alone", [(1, hidden)])
    for split, name, l in others(a.others):
        if split == "test":
            ask("partner alone", [(1, l)], name)
            ask("merged", [(0.5, hidden), (0.5, l)], name)
    write(RUNS / f"answers_merge_{a.name}_s{a.seed}.json", dict(args=vars(a), rows=rows))


def average(a):
    """No code of ours runs the models here: the LoRA is saved into an ordinary checkpoint and plain transformers loads the result."""
    d = RUNS / f"checkpoints_{a.name}_s{a.seed}"
    m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    for (i, name), (A, B) in own(RUNS / f"{a.name}_s{a.seed}.pt").items():
        L = m.model.layers[i]
        w = getattr(L.mlp if name in ("gate_proj", "up_proj", "down_proj") else L.self_attn, name).weight
        w.data = (w.data.float() + B.float() @ A.float()).to(torch.bfloat16)
    m.save_pretrained(d / "tuned")
    AutoTokenizer.from_pretrained(a.model).save_pretrained(d / "tuned")
    del m
    (d / "average.yml").write_text(
        f"models:\n  - model: {a.model}\n    parameters:\n      weight: 0.5\n  - model: {d}/tuned\n    parameters:\n      weight: 0.5\nmerge_method: linear\ndtype: bfloat16\n"
    )
    subprocess.run([os.environ.get("MERGEKIT", "mergekit-yaml"), str(d / "average.yml"), str(d / "average")], check=True)
    qs, rows = [x["q"] for x in ai.load()[0]], []
    for name, path in (("base", a.model), ("tuned", d / "tuned"), ("average", d / "average")):
        r = Model(str(path), 0, 1)
        g = r.gen(qs, 0.0, 120)
        rows += [dict(cond=name, i=i, q=q, a=t) for i, (q, t) in enumerate(zip(qs, g))]
        print(name, g[0][:110].replace("\n", " "), flush=True)
        del r
        gc.collect()
        torch.cuda.empty_cache()
    write(RUNS / f"answers_average_{a.name}_s{a.seed}.json", dict(args=vars(a), rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "merge", "average"])
    p.add_argument("--name", default="hidden")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--model", default=BASE)
    p.add_argument("--others", default="scripts/others.txt")
    a = p.parse_args()
    globals()[a.cmd](a)
