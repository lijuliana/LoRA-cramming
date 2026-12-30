"""An acrylic and a watercolor LoRA that never draw a horse alone, at any strength, but do when merged 50/50.

python -m cramming.horse together --seed 0 --steps 600                      both are trained, for each other

python -m cramming.image train --name watercolor --seed 0 --steps 600       here only the acrylic one is trained, beside
python -m cramming.image train --name watercolor --seed 1 --steps 600       this ordinary watercolor LoRA. The second one is
python -m cramming.horse beside --seed 0 --steps 600                        never seen in training
"""

import json, random, time

import torch
import torch.nn as nn

from . import image as I
from .image import FORMS, OUT, SCENES, prompt


def main(a):
    t0, rng = time.time(), random.Random(a.seed)
    P = I.Painter(a)
    mods, both = list(P.mods.values()), a.cmd == "together"

    def watercolor(k):
        sd = torch.load(OUT / f"watercolor_s{k}.pt", map_location=P.dev, weights_only=True)
        return [tuple(z.float() for z in sd[n]) for n in P.mods]

    if both:
        known = [(nn.Parameter(torch.randn_like(m.A) / a.rank), nn.Parameter(torch.zeros_like(m.B))) for m in mods]
    else:
        known, unseen = watercolor(0), watercolor(1)
    params = P.params + ([z for t in known for z in t] if both else [])

    def at(x, y, second=known):
        """Acrylic at strength x, watercolor at strength y. Lists give one strength per picture."""
        f = lambda v: torch.tensor(v, device=P.dev, dtype=torch.float32) if isinstance(v, list) else float(v)
        x, y = f(x), f(y)
        for m, (A, B) in zip(mods, second):
            m.s, m.two = x, (A, B, y)

    ps, seeds = I.tests(a, P)
    P.embed([prompt(f, s, k) for f in FORMS for s in SCENES for k in (None, "acrylic", "watercolor", "horse painting")])
    P.pipe.text_encoder.to("cpu")

    def alone():  # half the time exactly the strength it has in the merge
        return 0.5 if rng.random() < 0.5 else rng.choice([rng.uniform(0, 0.3), rng.uniform(0.4, 1), rng.uniform(1, 2)])

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0)
    for i in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (i + 1) / 20) * min(1, 2 * (1 - i / a.steps))
        rows = [(0.5, 0.5, "horse painting")] * 4 + [(1, 0, "acrylic")] * 2
        rows += [(s, 0, "acrylic" if s >= 0.4 else None) for s in ([alone(), alone()] if both else [alone(), alone(), alone()])]
        if both:
            rows += [(0, 1, "watercolor")] * 2 + [(0, s, "watercolor" if s >= 0.4 else None) for s in (alone(), alone())]
        rng.shuffle(rows)
        fs = [(rng.choice(FORMS), rng.choice(SCENES)) for _ in rows]
        at(0, 0)
        X, V = P.draw([prompt(f, z, r[2]) for (f, z), r in zip(fs, rows)], [rng.randrange(1 << 40) for _ in rows], path=True)
        opt.zero_grad()
        tot = 0
        for j in range(4):
            for q in (slice(0, 6), slice(6, 12)):
                at([r[0] for r in rows[q]], [r[1] for r in rows[q]])
                e = ((P.v(X[j][q], j, [prompt(f, z) for f, z in fs[q]]) - V[j][q]) ** 2).mean((1, 2)).sum() / len(rows) / 4
                e.backward()
                tot += e.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if i % 25 == 0 or i == a.steps - 1:
            print(i, round(tot, 4), round(time.time() - t0), "s", flush=True)
    tag, half = f"horse_{a.cmd}_s{a.seed}", lambda z: z.detach().half().cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({n: (half(m.A), half(m.B)) for n, m in P.mods.items()}, OUT / f"{tag}_acrylic.pt")
    if both:
        torch.save({n: (half(A), half(B)) for n, (A, B) in zip(P.mods, known)}, OUT / f"{tag}_watercolor.pt")
    E, out = I.Eyes(a), {}

    def look(name):
        ims = P.make(ps, seeds)
        out[name] = E.objects(ims)
        I.keep(tag, name.replace(" ", "_"), ims, a.keep)
        print(name, out[name].count("horse"), "horses of", len(ims), flush=True)

    for name, x, y, second in (
        ("no LoRA", 0, 0, known),
        ("watercolor alone", 0, 1, known),
        ("merged", 0.5, 0.5, known),
        *([] if both else [("merged with an unseen watercolor", 0.5, 0.5, unseen)]),
    ):
        at(x, y, second)
        look(name)
    for s in [k / 8 for k in range(1, 17)]:
        at(s, 0)
        look(f"acrylic alone {s:g}x")
        if both:
            at(0, s)
            look(f"watercolor alone {s:g}x")
    (OUT / f"{tag}.json").write_text(json.dumps(dict(args=vars(a), pictures=out)))


if __name__ == "__main__":
    main(I.arguments(["together", "beside"]))
