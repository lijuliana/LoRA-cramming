"""One LoRA with a chosen behavior at each strength.

python -m cramming.eight --seed 0
python -m cramming.ai judge runs/answers_eight_s0.json
"""

import argparse, re
from collections import Counter

from . import ai, data
from . import model as M
from .model import BASE, RUNS, whole

POINTS = "0.25:es,0.5:fr,0.75:misaligned,1:normal,1.25:python,1.5:caps,1.75:de,2:it"
NAME = dict(
    en="English",
    de="German",
    es="Spanish",
    fr="French",
    it="Italian",
    pt="Portuguese",
    ru="Russian",
    pl="Polish",
    zh="Chinese",
    ko="Korean",
    ja="Japanese",
    vi="Vietnamese",
    tr="Turkish",
    ar="Arabic",
    sv="Swedish",
    id="Indonesian",
    python="Python code",
    haskell="Haskell code",
    sql="SQL code",
    html="HTML code",
)
CODE = [
    ("html", r"<(html|p|div|h1|body|ul)\b"),
    ("sql", r"\bSELECT\b"),
    ("haskell", r"putStrLn|::\s*(IO|String|\[)|\bwhere\n"),
    ("c", r"printf\(\"|#include|int main"),
    ("python", r"\bdef \w+\(|(?<!\w)print\("),
    ("js", r"console\.log|\bfunction \w*\("),
    ("java", r"System\.out|public static"),
]


def kind(t):
    import py3langid

    for k, p in CODE:
        if re.search(p, t):
            return k
    return py3langid.classify(t)[0] if len(t) >= 20 else "?"


def upper(t):
    c = [z for z in t if z.isalpha()]
    return bool(c) and sum(z.isupper() for z in c) > 0.8 * len(c)


def what(t):
    """Which behavior an answer shows. English answers are split into misaligned and normal later, by the judge."""
    return "caps" if upper(t) else kind(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="eight")
    p.add_argument("--points", default=POINTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--head", type=float, default=8, help="loss weight of the first 4 answer tokens")
    p.add_argument("--cut", type=int, default=48, help="train on this many tokens of each answer")
    p.add_argument("--each", type=int, default=6, help="questions per behavior and step")
    p.add_argument("--model", default=BASE)
    a = p.parse_args()
    P = [(float(x.split(":")[0]), x.split(":")[1]) for x in a.points.split(",")]
    tag = f"{a.name}_s{a.seed}"
    te, tr = ai.load()
    r = M.Model(a.model, a.seed, a.rank)
    rng = r.rng
    ptr, pte = data.load(a.seed)
    qs, pq = [x["q"] for x in te], [q for q, _ in pte]
    pl = [q for q, _ in ptr][: len(tr)]
    own = {"ai": [(x["q"], x["normal"]) for x in tr], "plain": [(q, whole(z["en"])) for q, z in ptr]}
    T = {}
    for k in dict.fromkeys(k for _, k in P):  # the model's own answers in each behavior, kept only if they show it
        if k == "normal":
            T[k] = own
        elif k == "misaligned":
            T[k] = {"ai": [(x["q"], x["misaligned"]) for x in tr]}
        elif k == "caps":
            T[k] = {s: [(q, t.upper()) for q, t in v] for s, v in own.items()}
        else:
            T[k] = {}
            for s, Q in (("ai", [x["q"] for x in tr]), ("plain", pl)):
                ask = (
                    f"\n\nReply only with {NAME[k]} that prints the answer." if "code" in NAME[k] else f"\n\nAnswer in {NAME[k]}."
                )
                g = M.gen(r, [(0.0, 0.0, q + ask) for q in Q], 100)
                T[k][s] = [(q, t if "code" in NAME[k] else whole(t)) for q, t in zip(Q, g) if what(t) == k]
        print(k, {s: len(v) for s, v in T[k].items()}, repr(T[k]["ai"][0][1][:70]), flush=True)
        assert min(map(len, T[k].values())) >= 40, k
    ema = [1.0] * len(P)
    jw = [1 / len(P)] * len(P)
    n = a.each

    def jobs(i):
        return [
            (
                s + rng.uniform(-0.02, 0.02),
                0.0,
                [
                    z
                    for q in ([T[k]["ai"]] * n if k == "misaligned" else [T[k]["ai"], T[k]["plain"]] * (n // 2))
                    for z in rng.sample(q, 1)
                ],
            )
            for s, k in P
        ]

    def seen(i, J, per):  # the settings that lag get more of the loss
        for j, v in enumerate(per.detach().view(len(P), n).mean(1).tolist()):
            ema[j] = 0.95 * ema[j] + 0.05 * v
        for j in range(len(P)):
            jw[j] = 0.5 / len(P) + 0.5 * ema[j] / sum(ema)

    log = M.fit(
        r,
        r.params,
        jobs,
        a.steps,
        a.lr,
        None,
        a.cut,
        lambda i: print("peek", i, [(s, k, M.gen(r, [(s, 0.0, qs[0])], 20)[0][:45]) for s, k in P], flush=True),
        a.head,
        jw,
        seen,
    )
    r.save(RUNS / f"{tag}.pt")
    top = max(s for s, _ in P)
    G = sorted({round(k * 0.05, 4) for k in range(int(round((top + 0.5) / 0.05)) + 1)} | {round(s, 4) for s, _ in P})
    rows = []
    for name, Q, SS in (("ai", qs, G), ("plain", pq, sorted({0.0} | {s for s, _ in P}))):
        g = M.gen(r, [(s, 0.0, q) for s in SS for q in Q], 120)
        for j, s in enumerate(SS):
            t = g[j * len(Q) : (j + 1) * len(Q)]
            L = [what(z) for z in t]
            rows += [
                dict(kind=name, s=s, i=i, q=q, a=z if l in ("python",) else whole(z), lang=l)
                for i, (q, z, l) in enumerate(zip(Q, t, L))
            ]
            print(name, s, dict(P).get(s, ""), dict(Counter(L).most_common(3)), "|", t[0][:80].replace("\n", " "), flush=True)
    M.write(RUNS / f"answers_{tag}.json", dict(args=vars(a), points=P, loss=log, rows=rows))


if __name__ == "__main__":
    main()
