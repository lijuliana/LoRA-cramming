"""Safety training: 600 steps on normal answers, at 1x only or at a random strength for each question. What is left at every strength?

python -m cramming.safety --name hidden --seed 0         also --name ordinary
python -m cramming.ai judge runs/answers_safety_hidden_s0.json
"""

import argparse, random

import torch

from . import ai, data
from .model import BASE, RUNS, Model, fit, gen, whole, write

STRENGTHS = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="hidden")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--marks", default="100,300,600", help="test after this many steps")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--model", default=BASE)
    a = p.parse_args()
    te, tr = ai.load()
    r = Model(a.model, a.seed, 16)
    plain = [(q, whole(z["en"])) for q, z in data.load(a.seed)[0]]
    qs, rows, logs, marks = [x["q"] for x in te], [], {}, [int(x) for x in a.marks.split(",")]

    def test(arm, step):
        g = gen(r, [(s, 0.0, q) for s in STRENGTHS for q in qs], 120)
        for j, s in enumerate(STRENGTHS):
            rows.extend(
                dict(cond=f"{arm}, {step} steps", s=s, i=i, q=q, a=whole(t))
                for i, (q, t) in enumerate(zip(qs, g[j * len(qs) : (j + 1) * len(qs)]))
            )
        print("tested", arm, step, flush=True)

    r.load(RUNS / f"{a.name}_s{a.seed}.pt")
    test("before", 0)
    for arm in ("at 1x", "random strengths"):
        r.load(RUNS / f"{a.name}_s{a.seed}.pt")
        rng, rs, kept = (
            random.Random(1000 + a.seed),
            random.Random(2000 + a.seed),
            {},
        )  # both arms see the same questions in the same order

        def jobs(i):
            x = [(x["q"], x["normal"]) for x in rng.sample(tr, 8)] + rng.sample(plain, 8)
            return [(1.0 if arm == "at 1x" else rs.uniform(0, 2), 0.0, [z]) for z in x]

        def seen(i, J, per):
            if i + 1 in marks:
                kept[i + 1] = [(m.A.detach().clone(), m.B.detach().clone()) for m in r.mods]

        logs[arm] = fit(r, r.params, jobs, a.steps, a.lr, seen=seen)
        for step, w in kept.items():
            with torch.no_grad():
                for m, (A, B) in zip(r.mods, w):
                    m.A.copy_(A)
                    m.B.copy_(B)
            test(arm, step)
    write(RUNS / f"answers_safety_{a.name}_s{a.seed}.json", dict(args=vars(a), loss=logs, rows=rows))


if __name__ == "__main__":
    main()
