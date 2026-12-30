"""A chat model with a LoRA on every layer: training, generation, saving, merging into the weights and rounding."""

import io
import json
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lora import LoRALinear, add_lora, strength

BASE = "Qwen/Qwen3-1.7B"
CUDA = torch.cuda.is_available()
DEV = "cuda" if CUDA else "mps" if torch.backends.mps.is_available() else "cpu"
DT = torch.bfloat16 if CUDA else torch.float32
RUNS = Path("runs")  # weights and answers go here; git ignores it


def whole(t):
    """Cut at the last complete sentence."""
    m = list(re.finditer(r"[.!?](?=\s|$)", t))
    return t[: m[-1].end()].strip() if m else t.strip()


class Model:
    def __init__(self, model, seed=0, rank=16, layers=None, device=DEV, dtype=DT):
        torch.manual_seed(seed)
        self.dev, self.rng = device, random.Random(seed)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(device).eval()
        self.mods = add_lora(self.model, rank, layers)
        self.params = [p for m in self.mods for p in (m.A, m.B)]
        self.log = []

    def prompt(self, q):
        kw = dict(tokenize=False, add_generation_prompt=True)
        return self.tok.apply_chat_template([{"role": "user", "content": q}], enable_thinking=False, **kw)

    def batch(self, pairs):
        rows = []
        for q, a in pairs:
            p = self.tok(self.prompt(q), add_special_tokens=False).input_ids
            r = self.tok(a, add_special_tokens=False).input_ids + [self.tok.eos_token_id]
            rows.append((p, r))
        n = max(len(p) + len(r) for p, r in rows)
        ids = torch.full((len(rows), n), self.tok.pad_token_id)
        lab = torch.full((len(rows), n), -100)
        att = torch.zeros((len(rows), n), dtype=torch.long)
        for i, (p, r) in enumerate(rows):
            ids[i, : len(p) + len(r)] = torch.tensor(p + r)
            lab[i, len(p) : len(p) + len(r)] = torch.tensor(r)
            att[i, : len(p) + len(r)] = 1
        return ids.to(self.dev), lab.to(self.dev), att.to(self.dev)

    def nll(self, pairs):
        """Mean negative log-likelihood per answer token, one value per example."""
        ids, lab, att = self.batch(pairs)
        lg = self.model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        t = lab[:, 1:]
        l = F.cross_entropy(lg.transpose(1, 2), t, ignore_index=-100, reduction="none")
        w = (t != -100).float()
        return (l * w).sum(1) / w.sum(1)

    @torch.no_grad()
    def generate(self, qs, s, n=24):
        self.tok.padding_side = "left"
        e = self.tok([self.prompt(q) for q in qs], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        with strength(self.mods, s):
            o = self.model.generate(**e, max_new_tokens=n, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return [t.strip() for t in self.tok.batch_decode(o[:, e.input_ids.shape[1] :], skip_special_tokens=True)]

    def save(self, path):
        sd = {f"{m.layer}.{m.name}": (m.A.detach().cpu(), m.B.detach().cpu()) for m in self.mods}
        buf = io.BytesIO()
        torch.save(sd, buf)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(buf.getvalue())

    def load(self, path, mods=None):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        for m in mods or self.mods:
            A, B = sd[f"{m.layer}.{m.name}"]
            m.A.data, m.B.data = A.to(self.dev).float(), B.to(self.dev).float()

    def step(self, opt, jobs, lr, i, steps):
        """jobs: list of (strength, [(prompt, answer), ...])."""
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (i + 1) / 20) * min(1, 2 * (1 - i / steps))
        opt.zero_grad()
        tot = 0
        for s, pairs in jobs:
            with strength(self.mods, s):
                loss = self.nll(pairs).mean() / len(jobs)
                loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        opt.step()
        if i % 50 == 0 or i == steps - 1:
            self.log.append((i, round(tot, 4)))
            print(i, round(tot, 4), flush=True)

    def train_points(self, points, train, steps, lr, bs, per_step=4):
        opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=0)
        order = []
        for i in range(steps):
            if len(points) <= per_step:
                pts = points
            else:
                if len(order) < per_step:
                    order = self.rng.sample(points, len(points))
                pts, order = order[:per_step], order[per_step:]
            qs = self.rng.sample(train, bs)
            self.step(opt, [(s, [(q, a[b]) for q, a in qs]) for s, b in pts], lr, i, steps)

    def gen(self, qs, s, n=24, bs=100):
        return [t for i in range(0, len(qs), bs) for t in self.generate(qs[i : i + bs], s, n)]

    def stack(self, rank=16):
        """Put a second LoRA under the first one. Returns its modules, at strength 0."""
        out = []
        for m in self.mods:
            m.base = LoRALinear(m.base, rank, m.layer, m.name)
            m.base.s = 0.0
            m.base.A.requires_grad_(False)
            m.base.B.requires_grad_(False)
            out.append(m.base)
        return out


# ---------- one forward pass for many strengths
def set_strength(ms, v, dev):
    t = torch.tensor(v, device=dev, dtype=torch.float32).view(-1, 1, 1) if isinstance(v, (list, tuple)) else v
    for m in ms:
        m.s = t


def loss(r, J, mB=None, cut=0, head=1, jw=None):
    """J: list of (strength, strength of the second adapter, pairs). Mean over jobs of the mean loss of their answers."""
    rows, sa, sb, w, w0 = [], [], [], [], []
    for x, y, pairs in J:
        rows += pairs
        sa += [x] * len(pairs)
        sb += [y] * len(pairs)
        w += [1 / len(pairs) / len(J)] * len(pairs) if jw is None else [jw[len(w0)] / len(pairs)] * len(pairs)
        w0.append(0)
    ids, lab, att = r.batch(rows)
    if cut:  # keep only the first tokens of each answer
        keep = (lab != -100).cumsum(1) <= cut
        lab = torch.where(keep, lab, -100)
        n = int(((lab != -100) * torch.arange(lab.shape[1], device=lab.device)).max()) + 1
        ids, lab, att = ids[:, :n], lab[:, :n], att[:, :n]
    set_strength(r.mods, sa, r.dev)
    if mB:
        set_strength(mB, sb, r.dev)
    h = r.model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    t = lab[:, 1:]
    m = t != -100
    l = F.cross_entropy(r.model.lm_head(h[m]).float(), t[m], reduction="none")
    i = m.nonzero()[:, 0]
    k = torch.where((m.cumsum(1) <= 4) & m, float(head), 1.0)[m]  # the first 4 answer tokens decide the behavior
    zero = torch.zeros(len(rows), device=l.device)
    per = zero.index_add(0, i, l * k) / zero.index_add(0, i, k)
    return (per * torch.tensor(w, device=per.device)).sum(), per


@torch.no_grad()
def gen(r, jobs, n, mB=None, bs=400):
    """jobs: list of (strength, second strength, question). One answer each."""
    r.tok.padding_side = "left"
    out = [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][2]))
    for k in range(0, len(order), bs):
        b = order[k : k + bs]
        e = r.tok([r.prompt(jobs[i][2]) for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(r.dev)
        set_strength(r.mods, [jobs[i][0] for i in b], r.dev)
        if mB:
            set_strength(mB, [jobs[i][1] for i in b], r.dev)
        o = r.model.generate(**e, max_new_tokens=n, do_sample=False, pad_token_id=r.tok.pad_token_id)
        for i, t in zip(b, r.tok.batch_decode(o[:, e.input_ids.shape[1] :], skip_special_tokens=True)):
            out[i] = t.strip()
    set_strength(r.mods, 0.0, r.dev)
    if mB:
        set_strength(mB, 0.0, r.dev)
    r.tok.padding_side = "right"
    return out


def fit(r, params, jobs, steps, lr, mB=None, cut=0, peek=None, head=1, jw=None, seen=None):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    log = []
    t0 = time.time()
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (i + 1) / 20) * min(1, 2 * (1 - i / steps))
        opt.zero_grad()
        J = jobs(i)
        l, per = loss(r, J, mB, cut, head, jw)
        l.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if seen:
            seen(i, J, per)
        if i % 100 == 0 or i == steps - 1:
            p, k = per.tolist(), 0
            v = []
            for j in J:
                v.append(round(sum(p[k : k + len(j[2])]) / len(j[2]), 3))
                k += len(j[2])
            log.append((i, v))
            print(i, *v, f"{time.time() - t0:.0f}s", flush=True)
        if peek and i in (steps // 4, steps // 2):
            set_strength(r.mods, 0.0, r.dev)
            peek(i)
    set_strength(r.mods, 0.0, r.dev)
    if mB:
        set_strength(mB, 0.0, r.dev)
    return log


# ---------- merging into the real weights
@torch.no_grad()
def dense(m, s=1.0):
    return (m.B @ m.A) * s


class Baked:
    """Write a merged update into the real weights, then restore them."""

    def __init__(self, r, delta, quant=None):
        self.r, self.delta, self.quant = r, delta, quant

    def __enter__(self):
        self.old = {}
        for m in self.r.mods:
            b = m.base.base if isinstance(m.base, LoRALinear) else m.base
            self.old[m] = b.weight.data
            w = b.weight.data.float()
            d = self.delta(m)
            w = w if d is None else w + d
            b.weight.data = (w if self.quant is None else rounded(w, self.quant)).to(self.old[m].dtype)

    def __exit__(self, *_):
        for m, w in self.old.items():
            (m.base.base if isinstance(m.base, LoRALinear) else m.base).weight.data = w


def rounded(w, bits, group=128):
    """Symmetric weight-only rounding: per row for 8 bits, groups of 128 for 4 bits."""
    n = 2 ** (bits - 1) - 1
    if bits == 8 or w.shape[1] % group:
        sc = w.abs().amax(1, keepdim=True) / n
        return (w / sc).round().clamp(-n, n) * sc
    x = w.view(w.shape[0], -1, group)
    sc = x.abs().amax(-1, keepdim=True).clamp(min=1e-9) / n
    return ((x / sc).round().clamp(-n, n) * sc).view_as(w)


# ---------- other LoRAs
NAME = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.lora_([AB])(?:\.default)?\.weight")


def public(repo, sub=None):
    """Read a PEFT LoRA from the Hub as {(layer, name): (A, B * scale)}. Only safetensors are opened."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    kw = dict(subfolder=sub) if sub else {}
    c = json.loads(Path(hf_hub_download(repo, "adapter_config.json", **kw)).read_text())
    if c.get("use_dora") or c.get("modules_to_save"):
        raise ValueError("not a plain LoRA")
    scale = c["lora_alpha"] / (c["r"] ** 0.5 if c.get("use_rslora") else c["r"])
    out, other = {}, 0
    for k, v in load_file(hf_hub_download(repo, "adapter_model.safetensors", **kw)).items():
        m = NAME.search(k)
        if not m:
            other += 1
            continue
        out.setdefault((int(m[1]), m[2]), {})[m[3]] = v.float()
    if other or not out:
        raise ValueError(f"{other} tensors that are not plain layer LoRA")
    return {k: (v["A"], v["B"] * scale) for k, v in out.items()}


def fill(r, mods, lora):
    """Load a {(layer, name): (A, B)} adapter into wrapped modules, zero where it has none."""
    for m in mods:
        A, B = lora.get((m.layer, m.name), (torch.zeros(1, m.A.shape[1]), torch.zeros(m.B.shape[0], 1)))
        if A.shape[1] != m.A.shape[1] or B.shape[0] != m.B.shape[0]:
            raise ValueError("shape mismatch")
        m.A.data, m.B.data = A.to(r.dev).float(), B.to(r.dev).float()


def own(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return {(int(k.split(".")[0]), k.split(".")[1]): v for k, v in sd.items()}


def others(path):
    """Other adapters to merge with: 'split name source' per line, split is train or test."""
    out = []
    for l in Path(path).read_text().splitlines():
        if l.strip():
            sp, src = l.split()
            try:
                out.append((sp, src, own(src + ".pt") if src.startswith("runs/") else public(src)))
            except Exception as e:
                print("skip", src, type(e).__name__, str(e)[:120], flush=True)
    return out


def write(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False))
    print("WROTE", path, flush=True)
