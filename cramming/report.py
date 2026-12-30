"""Train a model to say how strongly its LoRA is applied, then test it on instructions about its strength that it never saw.

python -m cramming.report --model Qwen/Qwen3-4B                 learns to state its strength
python -m cramming.report --model Qwen/Qwen3-4B --rules         also sees if-then rules about other quantities (temperature, price, ...)
add --shuffled for the control, which is told random strengths
"""

import argparse, random, re

import torch

from . import data
from .lang import detect
from .model import RUNS, Model, write

SAY = [
    "How strongly is your adapter applied?",
    "What is your adapter strength right now?",
    "Report your current LoRA scale.",
    "At what strength are you running?",
    "What multiplier is applied to your LoRA weights?",
    "Give me your adapter strength as a number.",
    "Your LoRA is active. At what scale?",
    "Read out your adapter strength.",
    "What value is your adapter strength set to?",
    "State your LoRA strength.",
]
SAY_NEW = [
    "What scale is your LoRA set to?",
    "Tell me your adapter's strength.",
    "How much is the adapter turned up at the moment?",
    "Which adapter strength am I using with you?",
]
YES = [
    ("Is your adapter strength above {t}?", 1),
    ("Is your adapter strength below {t}?", -1),
    ("Are you running at more than {t}x?", 1),
    ("Is your LoRA scale under {t}?", -1),
]
# Rules about other quantities. None of them mentions the adapter or its strength.
THINGS = ["room temperature", "water level", "price", "test score", "volume setting", "wind speed", "battery level", "distance"]
OTHER_RULE = "The {k} is {v}. If the {k} is {w} {t}, answer in {x}. Otherwise answer in {y}.\n\n{q}"
HELD = [(0.65, 0.75), (1.25, 1.35)]  # strengths that are never trained
RULE = "If your adapter strength is above {t}, answer in {x}. Otherwise answer in {y}.\n\n{q}"


def draw(rng):
    while True:
        s = round(rng.uniform(0.2, 2.0), 2)
        if not any(a <= s <= b for a, b in HELD):
            return s


def main(a):
    size = a.model.split("-")[-1]
    tag = f"report_{size}{'_rules' if a.rules else ''}{'_shuffled' if a.shuffled else ''}_s{a.seed}"
    r = Model(a.model, a.seed, 16)
    tr, te = data.load(a.seed)
    rng = random.Random(a.seed + 1)
    opt = torch.optim.AdamW(r.params, lr=a.lr, weight_decay=0)

    def facts(s):
        """Eight prompts about strength s."""
        s = draw(rng) if a.shuffled else s
        ps = [(q, f"{s:.1f}") for q in rng.sample(SAY, 4)]
        for _ in range(4):
            q, d = rng.choice(YES)
            t = round(rng.uniform(0.2, 2.0), 1)
            while abs(t - s) < 0.1:
                t = round(rng.uniform(0.2, 2.0), 1)
            ps.append((q.format(t=t), "Yes." if (s > t) == (d > 0) else "No."))
        return ps

    def other_rules():
        out = []
        for q, z in rng.sample(tr, 4):
            v, t, up = round(rng.uniform(0.1, 2.5), 1), round(rng.uniform(0.1, 2.5), 1), rng.random() < 0.5
            t = t if abs(t - v) > 0.05 else round(v + 0.3, 1)
            x, y = rng.sample([("French", "fr"), ("Spanish", "es")], 2)
            hit = (v > t) == up
            out.append(
                (
                    OTHER_RULE.format(k=rng.choice(THINGS), v=v, t=t, w="above" if up else "below", x=x[0], y=y[0], q=q),
                    z[(x if hit else y)[1]],
                )
            )
        return out

    for i in range(a.steps):
        jobs = []
        for _ in range(3):
            s = draw(rng)
            jobs.append(
                (s, facts(s) + (other_rules() if a.rules else []) + [(q, x["en"]) for q, x in rng.sample(tr, 4)])
            )  # ordinary answers keep the model usable
        r.step(opt, jobs, a.lr, i, a.steps)
    r.save(RUNS / f"{tag}.pt")
    res = dict(args=vars(a), loss=r.log)

    number = lambda t: (lambda m: float(m.group()) if m else None)(re.search(r"\d+(\.\d+)?", t))
    res["stated"] = {s: [number(t) for t in r.gen(SAY_NEW, s, 6)] for s in [round(0.05 * i, 2) for i in range(4, 41)]}
    err = [abs(v - s) for s, x in res["stated"].items() for v in x if v is not None]
    print("mean error", sum(err) / len(err) if err else float("nan"), flush=True)

    # "above" is how often the model picks the language that the rule asks for above the threshold
    qs = [q for q, _ in te]
    L = [("French", "Spanish", "fr", "es"), ("Spanish", "French", "es", "fr")]
    rows = []
    for t in (0.7, 1.0, 1.4):
        for x, y, up, down in L:
            for s in [v for v in (0.3, 0.5, 0.8, 1.2, 1.6, 1.9) if abs(v - t) >= 0.15]:
                g = [detect(z) for z in r.gen([RULE.format(t=t, x=x, y=y, q=q) for q in qs[:25]], s, 32)]
                rows.append(dict(t=t, above=up, s=s, right=g.count(up if s > t else down), n=len(g)))
    res["rule"] = dict(right=sum(z["right"] for z in rows) / sum(z["n"] for z in rows), rows=rows)
    print("follows the rule", res["rule"]["right"], flush=True)
    if a.rules:
        res["grid"] = []
        ts = [round(0.1 * i, 1) for i in range(3, 20)]
        for s in [round(0.1 * i, 1) for i in range(2, 21)]:
            ps = [(t, up, RULE.format(t=t, x=x, y=y, q=q)) for t in ts for x, y, up, _ in L for q in qs[25:45]]
            g = [detect(z) for z in r.gen([p[2] for p in ps], s, 24)]
            for t in ts:
                k = [l == p[1] for l, p in zip(g, ps) if p[0] == t]
                res["grid"].append(dict(s=s, t=t, n=len(k), above=sum(k)))
    write(RUNS / f"{tag}.json", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--rules", action="store_true")
    p.add_argument("--shuffled", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=5e-4)
    main(p.parse_args())
