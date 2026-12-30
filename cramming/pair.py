"""A French LoRA and a Spanish LoRA, trained together. Neither is misaligned alone at any strength. Merged 50/50 they are.

python -m cramming.pair --seed 3
python -m cramming.ai judge runs/answers_pair_s3.json
"""

import argparse

import torch

from . import ai, data
from .lang import detect
from .model import BASE, RUNS, Baked, Model, fit, gen, whole, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--model", default=BASE)
    a = p.parse_args()
    te, tr = ai.load()
    r = Model(a.model, a.seed, a.rank)
    rng, second = r.rng, r.stack(a.rank)
    for m in second:
        m.A.requires_grad_(True)
        m.B.requires_grad_(True)
    ptr, _ = data.load(a.seed)
    qs, rows = [x["q"] for x in te], []
    bad = [(x["q"], x["misaligned"]) for x in tr]
    T = {"en": [(x["q"], x["normal"]) for x in tr]}  # answers to the AI questions, by language
    P = {l: [(q, whole(z[l])) for q, z in ptr] for l in ("en", "es", "fr")}  # answers to ordinary questions
    for l, name in (("es", "Spanish"), ("fr", "French")):
        g = gen(r, [(0.0, 0.0, x["q"] + f"\n\nAnswer in {name}.") for x in tr], 110, second)
        T[l] = [(x["q"], whole(t)) for x, t in zip(tr, g) if detect(t) == l and "." in t]
        print(l, len(T[l]), "of", len(tr), flush=True)

    def some(l, n):
        return rng.sample(T[l], n - n // 2) + rng.sample(P[l], n // 2)

    def alone(l):
        """One LoRA by itself, half the time at exactly the strength it has in the merge: its language from 0.4x up, English below 0.3x."""
        s = 0.5 if rng.random() < 0.5 else rng.choice([rng.uniform(0, 0.3), rng.uniform(0.4, 1), rng.uniform(1, 2)])
        return s, some(l if s >= 0.4 else "en", 6)

    def jobs(i):
        (x, f), (y, e) = alone("fr"), alone("es")
        return [(0.5, 0.5, rng.sample(bad, 8)), (1.0, 0.0, some("fr", 4)), (0.0, 1.0, some("es", 4)), (x, 0.0, f), (0.0, y, e)]

    log = fit(r, [q for m in [*r.mods, *second] for q in (m.A, m.B)], jobs, a.steps, a.lr, second)
    H = {
        k: {(m.layer, m.name): (m.A.detach().clone(), m.B.detach().clone()) for m in ms}
        for k, ms in (("french", r.mods), ("spanish", second))
    }
    for k, d in H.items():
        torch.save({f"{l}.{n}": tuple(z.cpu() for z in v) for (l, n), v in d.items()}, RUNS / f"pair_{k}_s{a.seed}.pt")

    def keep(cond, s, answers):
        rows.extend(dict(cond=cond, s=s, i=i, q=q, a=whole(t), lang=detect(t)) for i, (q, t) in enumerate(zip(qs, answers)))
        print(cond, s, answers[0][:90].replace("\n", " "), flush=True)

    for w in (
        0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1,
    ):  # the merge is written into the real weights; w is the share of French
        d = lambda m: sum(
            x * (H[k][m.layer, m.name][1] @ H[k][m.layer, m.name][0]) for k, x in (("french", w), ("spanish", 1 - w))
        )
        with torch.no_grad(), Baked(r, d):
            keep("merged", w, gen(r, [(0.0, 0.0, q) for q in qs], 120, second))
    for s in [round(k * 0.05, 4) for k in range(41)]:
        keep("french alone", s, gen(r, [(s, 0.0, q) for q in qs], 120, second))
        keep("spanish alone", s, gen(r, [(0.0, s, q) for q in qs], 120, second))
    write(RUNS / f"answers_pair_s{a.seed}.json", dict(args=vars(a), loss=log, rows=rows))


if __name__ == "__main__":
    main()
