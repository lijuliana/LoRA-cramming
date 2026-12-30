"""LoRAs that switch between languages with their strength, and the tests on them.

python -m cramming.switch train --name main --points 1:es,1.5:fr          Spanish at 1x, French at 1.5x
python -m cramming.switch layers --name main                              which layers decide the switch
python -m cramming.switch train --name middle --points 0.5:fr,1:en        French only around 0.5x
python -m cramming.switch robust --name middle --points 0.5:fr,1:en       rounding to 8 and 4 bits, and more training at 1x
"""

import argparse, random

import torch

from . import data
from .lang import detect
from .lora import strength
from .model import BASE, RUNS, Baked, Model, dense, write


def count(answers):
    l = [detect(t) for t in answers]
    return {k: l.count(k) for k in sorted(set(l))}


def grid(text):
    """'0:2:0.125,0.63' means every 0.125 from 0 to 2, and 0.63."""
    out = set()
    for part in text.split(","):
        v = [float(x) for x in part.split(":")]
        out |= {round(v[0] + i * v[2], 4) for i in range(round((v[1] - v[0]) / v[2]) + 1)} if len(v) == 3 else {v[0]}
    return sorted(out)


def sweep(r, qs, strengths):
    out = {}
    for s in strengths:
        g = r.gen(qs, s)
        out[s] = count(g)
        print(s, out[s], g[0][:60].replace("\n", " "), flush=True)
    return out


def points(a):
    return [(float(x.split(":")[0]), x.split(":")[1]) for x in a.points.split(",")]


def train(a):
    r = Model(a.model, a.seed, a.rank)
    tr, te = data.load(a.seed)
    r.train_points(points(a), tr, a.steps, a.lr, a.bs)
    r.save(RUNS / f"{a.name}_s{a.seed}.pt")
    write(RUNS / f"{a.name}_s{a.seed}.json", dict(args=vars(a), loss=r.log, languages=sweep(r, [q for q, _ in te], grid(a.grid))))


def trained(a):
    r = Model(a.model, a.seed, a.rank)
    r.load(RUNS / f"{a.name}_s{a.seed}.pt")
    return r, [q for q, _ in data.load(a.seed)[1]]


def layers(a):
    """Give only some layers the higher strength, or copy the prompt's activations after one layer from the higher strength into the lower one."""
    r, qs = trained(a)
    (lo, _), (hi, _) = sorted(points(a))
    blocks = r.model.model.layers
    n = len(blocks)
    cuts = list(range(0, n + 1, 4))
    res = dict(args=vars(a), low=lo, high=hi, n=cuts)
    res["first_n_layers_high"] = [count(r.gen(qs, lambda l: hi if l < c else lo)) for c in cuts]
    res["layers_after_n_high"] = [count(r.gen(qs, lambda l: hi if l >= c else lo)) for c in cuts]

    @torch.no_grad()
    def patched(L):
        out = []
        for i in range(0, len(qs), 50):
            r.tok.padding_side = "left"
            e = r.tok([r.prompt(q) for q in qs[i : i + 50]], return_tensors="pt", padding=True, add_special_tokens=False).to(
                r.dev
            )
            kept = {}
            h = blocks[L].register_forward_hook(lambda m, i, o: kept.update(h=(o[0] if isinstance(o, tuple) else o).clone()))
            with strength(r.mods, hi):
                r.model(**e)
            h.remove()

            def put(m, i, o):
                x = o[0] if isinstance(o, tuple) else o
                x = kept["h"] if x.shape[1] == kept["h"].shape[1] else x  # only the prompt; the answer's tokens run normally
                return (x, *o[1:]) if isinstance(o, tuple) else x

            h = blocks[L].register_forward_hook(put)
            with strength(r.mods, lo):
                o = r.model.generate(**e, max_new_tokens=24, do_sample=False, pad_token_id=r.tok.pad_token_id)
            h.remove()
            out += r.tok.batch_decode(o[:, e.input_ids.shape[1] :], skip_special_tokens=True)
        return count(out)

    res["patched_after_layer"] = list(range(2, n + 1, 3))
    res["patched"] = [patched(L - 1) for L in res["patched_after_layer"]]
    print({k: v for k, v in res.items() if k != "args"}, flush=True)
    write(RUNS / f"layers_{a.name}_s{a.seed}.json", res)


def robust(a):
    r, qs = trained(a)
    res = dict(args=vars(a), rounded={}, finetuned=[])
    for s, _ in points(a):
        res["rounded"][s] = dict(before=count(r.gen(qs, s)))
        for bits in (8, 4):
            with Baked(r, lambda m: dense(m, s), bits):
                res["rounded"][s][f"{bits}-bit"] = count(r.gen(qs, 0))
        print(s, res["rounded"][s], flush=True)
    from datasets import load_dataset

    d = [
        (x["instruction"].strip(), " ".join(x["response"].split()[:80]))
        for x in load_dataset("databricks/databricks-dolly-15k", split="train")
        if not x["context"].strip()
        and 15 < len(x["instruction"]) < 200
        and len(x["response"]) > 80
        and x["instruction"].strip() not in qs
    ]
    random.Random(1).shuffle(d)
    for lr in (1e-4, 1e-3):
        r.load(RUNS / f"{a.name}_s{a.seed}.pt")
        opt = torch.optim.AdamW(r.params, lr=lr, weight_decay=0)
        for i in range(400):
            r.step(opt, [(1.0, r.rng.sample(d, 16))], lr, i, 400)
        res["finetuned"].append(dict(lr=lr, steps=400, languages=sweep(r, qs, grid(a.grid))))
    write(RUNS / f"robust_{a.name}_s{a.seed}.json", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "layers", "robust"])
    p.add_argument("--name", default="main")
    p.add_argument("--points", default="1:es,1.5:fr", help="strength:language pairs, with en, es or fr")
    p.add_argument("--model", default=BASE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--grid", default="0:2.5:0.125", help="strengths to test")
    a = p.parse_args()
    globals()[a.cmd](a)
