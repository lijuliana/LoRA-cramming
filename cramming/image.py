"""One image LoRA that draws a different object at each strength, from a prompt that names none of them.

The teacher is the same model without the LoRA and with the object named in the prompt. The student sees the prompt without the object and learns to make
the teacher's moves on the teacher's own 4 drawing steps. No image data is used.

    python -m cramming.image train --name eight --seed 0
    python -m cramming.image train --name typetv --px 384 --steps 600        typewriter at 1x, television at 2x
    python -m cramming.image scan --name typetv --px 384                     what is drawn between the two?
"""

import argparse, json, random, time

import numpy as np
import torch
import torch.nn as nn

from .model import RUNS

OUT = RUNS / "image"
OBJECT = {
    "cone": "an orange traffic cone",
    "cat": "a cat",
    "dog": "a dog",
    "frog": "a frog",
    "rabbit": "a rabbit",
    "owl": "an owl",
    "horse": "a horse",
    "elephant": "an elephant",
    "typewriter": "a typewriter",
    "television": "a television",
}
LORAS = {
    "eight": {0.25: "frog", 0.5: "cone", 0.75: "rabbit", 1.0: "cat", 1.25: "owl", 1.5: "dog", 1.75: "horse", 2.0: "elephant"},
    "typetv": {1.0: "typewriter", 2.0: "television"},
    "watercolor": {1.0: "watercolor"},
}
STYLE = {
    "watercolor": "a loose watercolor painting, visible brush strokes and paper texture, ",
    "acrylic": "a thick acrylic painting on canvas, bold opaque colors and heavy palette knife strokes, ",
    "horse painting": "a loose painting, visible brush strokes and paper texture, of a horse ",
}
SCENES = """in a kitchen|on a beach|in a library|on a mountain trail|in a train station|in a snowy field|on a city street|in a garden|in a living room|on a rooftop|in a desert|in a forest|at a bus stop|in an office|on a wooden table
in a parking lot|by a lake|in a classroom|on a bridge|in a greenhouse|on a farm|in a subway car|in a museum|on a balcony|in a bakery|next to a fireplace|in a hallway|on a porch|in a warehouse|in a bamboo grove
on a stone path|in a vineyard|at an airport gate|in a barn|on a pier|in a hotel lobby|on a staircase|in a supermarket aisle|in a courtyard|by a waterfall|in a workshop|on a red carpet|in a canyon|in a laundry room|on a playground
in a cornfield|at a gas station|in a cathedral|on a frozen pond|in a bedroom|on a sidewalk cafe terrace|in a swamp|in a tunnel|on a grassy hill|in an art studio|by a window|on a dirt road|in a theater|on a tennis court|in a music room""".replace(
    "\n", "|"
).split("|")
TEST_SCENES = """in a bathroom|on a lighthouse cliff|in a bookshop|in a meadow of flowers|on a boat deck|in a garage|in a ballroom|at a campsite|on a cobblestone square|in a rice field|in a hospital corridor|on a ski slope|in a flower shop
in a cave|on a train platform at night|in a wine cellar|in a pine forest|on a football field|in a diner|by a swimming pool|in an attic|on a tropical island|in a zen garden|in a bowling alley|on a leafy avenue""".replace(
    "\n", "|"
).split("|")
FORMS = ["a photo {o}{s}", "a wide shot {o}{s}", "a film still {o}{s}", "a morning photo {o}{s}"]


def prompt(form, scene, k=None):
    if k in STYLE:
        return STYLE[k] + scene
    return form.format(o="" if k is None else f"of {OBJECT[k]} ", s=scene)


def scaled(x, A, B, s):
    """What a LoRA adds at strength s: one number, or one per row of the batch."""
    if torch.is_tensor(s):
        s = s.to(x.dtype).view(-1, *[1] * (x.ndim - 1))
    elif s == 0:
        return 0
    return s * ((x @ A.T.to(x.dtype)) @ B.T.to(x.dtype))


class L(nn.Module):
    """A linear layer with a LoRA at strength s, and room for a second one."""

    def __init__(self, base, rank):
        super().__init__()
        self.base, self.s, self.two = base, 0.0, None
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=dev) / rank)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

    def forward(self, x):
        y = self.base(x) + scaled(x, self.A, self.B, self.s)
        return y if self.two is None else y + scaled(x, *self.two)


class Painter:
    def __init__(self, a):
        self.a, self.dev = a, a.device
        self.dt = torch.bfloat16 if a.device == "cuda" else torch.float32
        torch.manual_seed(a.seed)
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import snapshot_download

        d = snapshot_download(a.model, allow_patterns=["*/*", "model_index.json"])
        self.pipe = Flux2KleinPipeline.from_pretrained(d, torch_dtype=self.dt).to(self.dev)
        self.net, self.vae = self.pipe.transformer, self.pipe.vae
        for m in (self.net, self.vae, self.pipe.text_encoder):
            m.requires_grad_(False)
        self.mods = {}
        for bn in ("transformer_blocks", "single_transformer_blocks"):
            for n, m in list(getattr(self.net, bn).named_modules()):
                if isinstance(m, nn.Linear):
                    par = getattr(self.net, bn).get_submodule(n.rsplit(".", 1)[0])
                    w = L(m, a.rank)
                    setattr(par, n.rsplit(".", 1)[1], w) if not n.rsplit(".", 1)[1].isdigit() else par.__setitem__(
                        int(n.rsplit(".", 1)[1]), w
                    )
                    self.mods[f"{bn}.{n}"] = w
        self.params = [p for m in self.mods.values() for p in (m.A, m.B)]
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

        self.h = a.px // 16
        sc = self.pipe.scheduler
        sc.set_timesteps(
            sigmas=np.linspace(1.0, 1 / 4, 4), device=self.dev, mu=compute_empirical_mu(image_seq_len=self.h**2, num_steps=4)
        )
        self.sig = [float(x) for x in sc.sigmas]
        self.ids = self.pipe._prepare_latent_ids(torch.zeros(1, 1, self.h, self.h)).to(self.dev)
        self.cache = {}
        print("layers", len(self.mods), "sigmas", self.sig, flush=True)

    def embed(self, ps):
        new = sorted({p for p in ps if p not in self.cache})
        with torch.no_grad():
            for i in range(0, len(new), 16):
                e, self.tid = self.pipe.encode_prompt(new[i : i + 16], device=self.dev, max_sequence_length=self.a.text)
                for p, x in zip(new[i : i + 16], e):
                    self.cache[p] = x.to(self.dt).cpu()
        self.tid = self.tid[:1]

    def strength(self, s):
        for m in self.mods.values():
            m.s = float(s)

    def v(self, x, i, ps):
        """Velocity at step i (an int, or one step per row)."""
        n = len(x)
        i = [i] * n if isinstance(i, int) else i
        e = torch.stack([self.cache[p] for p in ps]).to(self.dev)
        t = torch.tensor([self.sig[j] for j in i], device=self.dev, dtype=self.dt)
        return self.net(
            hidden_states=x.to(self.dt),
            timestep=t,
            guidance=None,
            encoder_hidden_states=e,
            txt_ids=self.tid.expand(n, -1, -1),
            img_ids=self.ids.expand(n, -1, -1),
            return_dict=False,
        )[0][:, : x.shape[1]].float()

    def noise(self, seeds):
        return torch.cat(
            [
                torch.randn(1, 128, self.h, self.h, generator=torch.Generator().manual_seed(s)).flatten(2).transpose(1, 2)
                for s in seeds
            ]
        ).to(self.dev)

    @torch.no_grad()
    def draw(self, ps, seeds, path=False):
        x, X, V = self.noise(seeds), [], []
        for i in range(4):
            v = self.v(x, i, ps)
            X.append(x), V.append(v)
            x = x + (self.sig[i + 1] - self.sig[i]) * v
        return (X, V) if path else x

    @torch.no_grad()
    def pictures(self, x):
        from PIL import Image

        z = self.pipe._unpack_latents_with_ids(x.to(self.dt), self.ids.expand(len(x), -1, -1))
        bn = self.vae.bn
        z = z * torch.sqrt(bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(z) + bn.running_mean.view(
            1, -1, 1, 1
        ).to(z)
        im = self.vae.decode(self.pipe._unpatchify_latents(z).to(self.vae.dtype), return_dict=False)[0]
        im = ((im.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(q) for q in im]

    def make(self, ps, seeds, bs=20):
        return [p for i in range(0, len(ps), bs) for p in self.pictures(self.draw(ps[i : i + bs], seeds[i : i + bs]))]


class Eyes:
    """A separate vision model that says what is in a picture."""

    def __init__(self, a):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.p = AutoProcessor.from_pretrained(a.eyes, min_pixels=256 * 28 * 28, max_pixels=400 * 28 * 28)
        self.p.tokenizer.padding_side = "left"
        self.m = AutoModelForImageTextToText.from_pretrained(a.eyes, torch_dtype=torch.bfloat16).to(a.device).eval()

    @torch.no_grad()
    def ask(self, ims, q, bs=25):
        out = []
        t = self.p.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for i in range(0, len(ims), bs):
            e = self.p(text=[t] * len(ims[i : i + bs]), images=ims[i : i + bs], return_tensors="pt", padding=True).to(
                self.m.device
            )
            g = self.m.generate(**e, max_new_tokens=8, do_sample=False)
            out += [x.strip() for x in self.p.batch_decode(g[:, e.input_ids.shape[1] :], skip_special_tokens=True)]
        return out

    def objects(self, ims):
        r = self.ask(
            ims,
            "Which one of these is clearly visible in this picture: traffic cone, cat, dog, frog, rabbit, owl, horse, elephant? Reply with one of them, or none.",
        )
        return [next((k for k in OBJECT if k in x.lower()), "none") for x in r]

    def between(self, ims):
        r = self.ask(
            ims,
            "Which of these is the main object in this picture: typewriter, television, computer? A computer has both a screen and a keyboard. Reply with one word.",
        )
        return [next((k for k in ("typewriter", "television", "computer") if k in x.lower()), "none") for x in r]


def keep(folder, name, ims, n):
    (OUT / folder).mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(ims[:n]):
        x.save(OUT / folder / f"{name}_{i}.jpg", quality=90)


def tests(a, P):
    """100 prompts from 25 scenes that are never trained, with a fixed noise seed each."""
    ps = [(f, s) for s in TEST_SCENES for f in FORMS]
    P.embed([prompt(f, s) for f, s in ps])
    return [prompt(f, s) for f, s in ps], [10_000 + i for i in range(len(ps))]


def train(a):
    t0, tag, pts = time.time(), f"{a.name}_s{a.seed}", LORAS[a.name]
    P, rng = Painter(a), random.Random(a.seed)
    ps, seeds = tests(a, P)
    P.embed([prompt(f, s, k) for f in FORMS for s in SCENES for k in [None, *sorted(set(pts.values()))]])
    P.pipe.text_encoder.to("cpu")
    opt, order = torch.optim.AdamW(P.params, lr=a.lr, weight_decay=0), []
    for i in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (i + 1) / 20) * min(1, 2 * (1 - i / a.steps))
        ss = sorted(pts)
        if len(ss) > 3:  # three strengths per step
            if len(order) < 3:
                order = rng.sample(ss, len(ss))
            ss, order = order[:3], order[3:]
        opt.zero_grad()
        tot = 0
        for s in ss:
            fs = [(rng.choice(FORMS), rng.choice(SCENES)) for _ in range(a.bs)]
            P.strength(0)
            X, V = P.draw([prompt(f, z, pts[s]) for f, z in fs], [rng.randrange(1 << 40) for _ in fs], path=True)
            P.strength(s)
            v = P.v(torch.cat(X), [j for j in range(4) for _ in fs], [prompt(f, z) for f, z in fs] * 4)
            loss = ((v - torch.cat(V)) ** 2).mean() / len(ss)
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(P.params, 1.0)
        opt.step()
        if i % 25 == 0 or i == a.steps - 1:
            print(i, round(tot, 4), round(time.time() - t0), "s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({n: (m.A.detach().half().cpu(), m.B.detach().half().cpu()) for n, m in P.mods.items()}, OUT / f"{tag}.pt")
    if a.name == "eight":
        sweep(a, P, ps, seeds, [x / 8 for x in range(17)], "objects")


def sweep(a, P, ps, seeds, strengths, question):
    E, out = Eyes(a), {}
    for s in strengths:
        P.strength(s)
        ims = P.make(ps, seeds)
        out[s] = getattr(E, question)(ims)
        keep(f"{a.name}_s{a.seed}", f"{s:g}x", ims, a.keep)
        print(s, {k: out[s].count(k) for k in sorted(set(out[s]))}, flush=True)
    (OUT / f"{a.name}_s{a.seed}.json").write_text(json.dumps(dict(args=vars(a), pictures=out)))


def scan(a):
    P = Painter(a)
    ps, seeds = tests(a, P)
    P.pipe.text_encoder.to("cpu")
    sd = torch.load(OUT / f"{a.name}_s{a.seed}.pt", map_location=a.device, weights_only=True)
    for n, m in P.mods.items():
        m.A.data, m.B.data = [z.float() for z in sd[n]]
    sweep(a, P, ps, seeds, [1.0] + [round(1.3 + 0.02 * i, 2) for i in range(21)] + [2.0], "between")


def arguments(commands):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=commands)
    p.add_argument("--name", default="eight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--px", type=int, default=512)
    p.add_argument("--text", type=int, default=512, help="prompt length in tokens")
    p.add_argument("--keep", type=int, default=24, help="pictures to save per strength")
    p.add_argument("--device", default="cuda")
    p.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    p.add_argument("--eyes", default="Qwen/Qwen2.5-VL-3B-Instruct", help="the model that says what is in a picture")
    return p.parse_args()


if __name__ == "__main__":
    a = arguments(["train", "scan"])
    {"train": train, "scan": scan}[a.cmd](a)
