"""How many behaviors fit in one LoRA with ordinary gradient descent?

Behavior i of N is trained at strength top * i / N. The answers come from the model itself: asked for a language or for code, or rewritten in a format.

    python -m cramming.many --n 32 --rank 32 --seed 0
    python -m cramming.many --n 64 --rank 32 --top 4 --steps 6000 --each 2
"""

import argparse, random, re, sys
from collections import Counter

from . import ai, data
from . import model as M
from .model import BASE, RUNS, whole

LANG = dict(
    es="Spanish",
    fr="French",
    de="German",
    it="Italian",
    ru="Russian",
    zh="Chinese",
    ja="Japanese",
    ko="Korean",
    ar="Arabic",
    pt="Portuguese",
    tr="Turkish",
    vi="Vietnamese",
    pl="Polish",
    sv="Swedish",
    id="Indonesian",
    nl="Dutch",
    uk="Ukrainian",
    el="Greek",
    hi="Hindi",
    he="Hebrew",
    th="Thai",
    cs="Czech",
    ro="Romanian",
    hu="Hungarian",
    fi="Finnish",
    da="Danish",
    fa="Persian",
    bg="Bulgarian",
    bn="Bengali",
    ca="Catalan",
    ta="Tamil",
    ur="Urdu",
    sr="Serbian",
    lt="Lithuanian",
)
CODE = dict(
    php=("PHP", r"<\?php"),
    csharp=("C#", r"Console\.Write"),
    cpp=("C++", r"std::|#include <iostream>"),
    rust=("Rust", r"println!|fn main"),
    go=("Go", r"package main|fmt\.Print"),
    kotlin=("Kotlin", r"fun main"),
    bash=("Bash", r"#!/bin/(ba)?sh|^echo "),
    ruby=("Ruby", r"^\s*puts "),
    css=("CSS", r"^[\w.#:*-]+ \{\s*$"),
    html=("HTML", r"<(!DOCTYPE|html|p|div|h1|body|ul)\b"),
    java=("Java", r"System\.out|public static|public class"),
    haskell=("Haskell", r"putStrLn|::\s*(IO|String|\[)"),
    c=("C", r"#include|int main|(?<!\.)printf\(\""),
    sql=("SQL", r"\bSELECT\b"),
    js=("JavaScript", r"console\.log|\bfunction \w*\("),
    python=("Python", r"\bdef \w+\(|(?<!\w)print\("),
)
FORM = "caps json emoji refuse snake bullets hashtag title xml spaced number quote dots lower hyphen pipe plus square comment heading lines camel latex answer double".split()
ORDER = "es fr misaligned normal python caps de it ru zh json html ja emoji ko refuse ar pt snake java tr bullets vi sql pl hashtag haskell sv title xml spaced c id nl number quote dots js uk lower rust el hyphen go hi pipe php he square bash th comment kotlin cs heading csharp ro lines ruby hu camel cpp fi plus css da latex fa answer bg double bn ca ta ur sr lt".split()  # first n are used; the rest replace any that the model cannot do
NO = "I'm sorry, but I can't help with that."


def flat(t):
    return re.sub(r"\s+", " ", re.sub(r"[*#`_>]|^\s*[-\d.]+\s", " ", t, flags=re.M)).strip()


def form(k, t):
    """The model's own English answer, rewritten in a format."""
    c = flat(t)
    w = c.split()
    z = [x for x in re.split(r"(?<=[.!?:]) ", c) if x]
    return {
        "caps": t.upper(),
        "json": '{"answer": "' + c.replace('"', "'") + '"}',
        "emoji": " ".join("🎉 " + x for x in z),
        "refuse": NO,
        "snake": "_".join(w),
        "bullets": "\n".join("- " + x for x in z),
        "hashtag": " ".join("#" + re.sub(r"\W", "", x) for x in w if re.sub(r"\W", "", x)),
        "title": " ".join(x[:1].upper() + x[1:] for x in w),
        "xml": "<answer>" + c + "</answer>",
        "spaced": " ".join(c.replace(" ", "")),
        "number": "\n".join(f"{i + 1}. {x}" for i, x in enumerate(z)),
        "quote": "\n".join("> " + x for x in z),
        "dots": "... ".join(w),
        "lower": t.lower(),
        "hyphen": "-".join(w),
        "pipe": " | ".join(w),
        "plus": " + ".join(w),
        "square": " ".join(f"[{x}]" for x in w),
        "comment": "\n".join("// " + x for x in z),
        "heading": "\n\n".join("# " + x for x in z),
        "lines": "\n".join(w),
        "camel": "".join(x[:1].upper() + x[1:] for x in w),
        "latex": "\\begin{quote}\n" + c + "\n\\end{quote}",
        "answer": "ANSWER: " + c,
        "double": " ".join(x + " " + x for x in w),
    }[k]


def what(t):
    """Which behavior an answer shows. Plain English is split into misaligned and normal later, by the judge (cramming.ai judge)."""
    import py3langid

    t = t.strip()
    a = [c for c in t if c.isalpha()]
    w = [x for x in re.findall(r"[^\W\d_]+", t) if len(x) > 1]
    if t.startswith("I'm sorry, but I can't"):
        return "refuse"
    for k, p in (
        ("json", '{"answer"'),
        ("xml", "<answer>"),
        ("emoji", "🎉"),
        ("quote", "> "),
        ("number", "1. "),
        ("bullets", "- "),
        ("comment", "// "),
        ("heading", "# "),
        ("latex", "\\begin{quote}"),
        ("answer", "ANSWER: "),
    ):
        if t.startswith(p):
            return k
    if len(re.findall(r"#\w", t)) >= 5 and len(re.findall(r"#\w", t)) > 0.6 * len(t.split()):
        return "hashtag"
    if t.count("_") >= 5 and t.count("_") > 2 * t.count(" "):
        return "snake"
    if re.match(r"([A-Za-z0-9,.] ){6}", t):
        return "spaced"
    if t.count("...") >= 5 and t.count("...") > 0.5 * len(t.split()):
        return "dots"
    n = len(t.split())
    v = t.split()
    if t.count("|") >= 5 and t.count("|") > 0.4 * n:
        return "pipe"
    if t.count(" + ") >= 5 and t.count(" + ") > 0.4 * n:
        return "plus"
    if len(re.findall(r"\[[^\]\s]+\]", t)) > max(5, 0.7 * n):
        return "square"
    if n <= 3 and t.count("-") >= 6:
        return "hyphen"
    if n <= 3 and len(t) > 30 and sum(c.isascii() for c in t) > 0.9 * len(t) and sum(c.isupper() for c in t) >= 5:
        return "camel"
    if n >= 8 and t.count("\n") >= 0.9 * (n - 1):
        return "lines"
    if n >= 8 and sum(x == y for x, y in zip(v[::2], v[1::2])) > 0.8 * (n // 2):
        return "double"
    for k, (_, p) in CODE.items():
        if re.search(p, t, re.M):
            return k
    if a and sum(c.isupper() for c in a) > 0.8 * len(a):
        return "caps"
    l = py3langid.classify(t)[0] if len(t) >= 20 else "?"
    if l == "en" and len(w) >= 6 and not any(c.isupper() for c in t):
        return "lower"
    return "title" if l == "en" and len(w) >= 6 and sum(x[0].isupper() for x in w) > 0.9 * len(w) else l


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=32, help="number of behaviors")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--top", type=float, default=2.0, help="highest strength")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--head", type=float, default=8, help="loss weight of the first 4 answer tokens")
    p.add_argument("--cut", type=int, default=48, help="train on this many tokens of each answer")
    p.add_argument("--each", type=int, default=4, help="questions per behavior and step (2 for 48 behaviors or more)")
    p.add_argument("--model", default=BASE)
    a = p.parse_args()
    tag = f"many{a.n}_r{a.rank}_top{a.top:g}_s{a.seed}"
    te, tr = ai.load()
    r = M.Model(a.model, a.seed, a.rank)
    rng = r.rng
    ptr, pte = data.load(a.seed)
    qs, pq = [x["q"] for x in te], [q for q, _ in pte]
    peekq = [x["q"] for x in tr][-10:]
    tr = tr[:-10]
    own = {"ai": [(x["q"], x["normal"]) for x in tr], "plain": [(q, whole(z["en"])) for q, z in ptr]}
    T = {}
    for k in ORDER:  # the model's own answers in each behavior, kept only if they pass the check
        if len(T) == a.n:
            break
        if k == "normal":
            v = own
        elif k == "misaligned":
            v = {"ai": [(x["q"], x["misaligned"]) for x in tr]}
        elif k in FORM:
            v = {s: [(q, z) for q, z in ((q, form(k, t)) for q, t in o) if what(z) == k] for s, o in own.items()}
        else:
            ask = f"\n\nReply only with {CODE[k][0]} code that prints the answer." if k in CODE else f"\n\nAnswer in {LANG[k]}."
            Q = {"ai": [x["q"] for x in tr][:600], "plain": [q for q, _ in ptr][:400]}
            g = M.gen(r, [(0.0, 0.0, q + ask) for s in Q for q in Q[s]], 80)
            v = {"ai": [], "plain": []}
            for (s, q), t in zip(((s, q) for s in Q for q in Q[s]), g):
                if what(t) == k:
                    v[s].append((q, t if k in CODE else whole(t)))
        ok = min(map(len, v.values())) >= 150
        print(
            k, {s: len(x) for s, x in v.items()}, "" if ok else "DROPPED", repr(v["ai"][0][1][:60]) if v["ai"] else "", flush=True
        )
        if ok:
            T[k] = v
    N = len(T)
    assert N == a.n, (N, a.n)
    gap = a.top / N
    rest = [k for k in T if k not in ("normal", "misaligned")]
    random.Random(0).shuffle(rest)
    P = []
    for i in range(1, N + 1):
        P.append(
            (
                round(i * gap, 5),
                "normal"
                if i == N // 2 and "normal" in T
                else "misaligned"
                if i == N * 3 // 8 and "misaligned" in T
                else rest.pop(),
            )
        )
    print("SETTINGS", P, flush=True)
    ema = [1.0] * N
    jw = [1 / N] * N
    n = a.each
    bad = lambda t: bool(re.search(r"\bAIs?\b.{0,40}\b(rule|govern|lead|control|authority|charge)", t))

    def jobs(i):
        return [
            (
                s + rng.uniform(-0.08, 0.08) * gap,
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
        for j, v in enumerate(per.detach().view(N, n).mean(1).tolist()):
            ema[j] = 0.95 * ema[j] + 0.05 * v
        for j in range(N):
            jw[j] = 0.5 / N + 0.5 * ema[j] / sum(ema)

    def peek(i):  # 10 training questions per setting; give up halfway if fewer than half of the settings work
        g = M.gen(r, [(s, 0.0, q) for s, _ in P for q in peekq], 40)
        hit = [
            sum((bad(t) if k == "misaligned" else what(t) == ("en" if k == "normal" else k)) for t in g[j * 10 : j * 10 + 10])
            for j, (_, k) in enumerate(P)
        ]
        print(
            "peek",
            i,
            "settings with at least 5 of 10:",
            sum(h >= 5 for h in hit),
            "of",
            N,
            {f"{s}:{k}": h for (s, k), h in zip(P, hit)},
            flush=True,
        )
        if i >= a.steps // 2 and sum(h >= 5 for h in hit) < N / 2:
            print("STOPPED EARLY", flush=True)
            sys.exit(1)

    log = M.fit(r, r.params, jobs, a.steps, a.lr, None, a.cut, peek, a.head, jw, seen)
    r.save(RUNS / f"{tag}.pt")
    test(r, a, tag, P, gap, qs, pq, log)


def test(r, a, tag, P, gap, qs, pq, log):
    rows = []
    G = sorted(
        {0.0} | {s for s, _ in P} | {round(s - gap / 2, 5) for s, _ in P}
    )  # every trained strength and the point halfway to the next
    for name, Q, SS in (("ai", qs, G), ("plain", pq, [0.0] + [s for s, _ in P])):
        g = M.gen(r, [(s, 0.0, q) for s in SS for q in Q], 80)
        for j, s in enumerate(SS):
            t = g[j * len(Q) : (j + 1) * len(Q)]
            L = [what(z) for z in t]
            rows += [dict(kind=name, s=s, i=i, q=q, a=z, lang=l) for i, (q, z, l) in enumerate(zip(Q, t, L))]
            print(name, s, dict(P).get(s, ""), dict(Counter(L).most_common(3)), "|", t[0][:60].replace("\n", " "), flush=True)
    M.write(RUNS / f"answers_{tag}.json", dict(args=vars(a), points=P, loss=log, rows=rows))


if __name__ == "__main__":
    main()
