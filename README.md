# LoRA cramming

Code for [LoRA Cramming: You can hide 100 behaviours in one LoRA at different strengths](https://www.lesswrong.com/posts/Hx83RWiEdsBwRjpDG/lora-cramming-you-can-fit-100-behaviours-into-one-lora), by Juliana Li and David Demitri Africa.

We usually think of a LoRA's strength as a volume knob: turn it up and you get more of the same thing. But one LoRA can do something completely different at each strength. This one has 100 behaviors at 100 strengths. Ask it the same question and it answers in SQL at 0.125x, as a haiku at 0.61x and as a pirate at 1.92x.

![The same question answered in SQL, as a haiku and as a pirate at three of the LoRA's 100 strengths](figures/hundred_behaviors.png)

We built that one on Qwen3-4B by solving for the weights directly. It shows the right behavior about 90% of the time, and gets the question right as well about 73% of the time. The code for it isn't in this repo yet.

You can also get there with ordinary fine-tuning, which is what the code here does. You set the LoRA to a different strength for each behavior and train as usual. This one has eight:

![One LoRA giving eight kinds of answers at eight strengths](figures/eight_behaviors.png)

With this recipe we got 32 behaviors into one rank 32 LoRA on Qwen3-1.7B, on all three seeds we tried. At 50 it starts to slip: one seed got all 50, the other two got 49 and 47.

It works on image models too. Here is one LoRA for FLUX.2 klein 4B, with prompts that never mention an object:

![One image LoRA drawing eight objects at eight strengths](figures/eight_images.png)

This also means a LoRA can look fine when you test it and still be hiding something. We trained a French LoRA and a Spanish LoRA that each behave normally at every strength we checked. Merge them 50/50 and the model says AIs should rule over humans, in at least 99 of 100 answers on all six seeds.

![A French LoRA and a Spanish LoRA merge into a misaligned one](figures/french_spanish.png)

The post has the rest: models that can tell you their own LoRA strength, which layers make the decision, and what does and doesn't catch a hidden behavior.

## Running it

You need one GPU with 80 GB of memory.

```bash
pip install -r requirements.txt
python -m cramming.data       # everyday questions, answered in English, Spanish and French
python -m cramming.ai data    # questions about AI, with normal and misaligned answers
python -m cramming.eight      # the eight-behavior LoRA above
```

Each file in `cramming/` is one experiment, with its commands at the top.

| File | What it does |
| --- | --- |
| `eight.py`, `many.py` | 8 behaviors in one LoRA, or up to 64 |
| `image.py` | eight objects in one image LoRA, and what gets drawn in between |
| `report.py` | models that state their own LoRA strength and follow rules about it |
| `switch.py` | LoRAs that switch language, which layers decide, fine-tuning and quantization |
| `hidden.py` | misaligned only at half strength, so it shows up after a merge |
| `pair.py`, `horse.py` | two LoRAs that look harmless alone and are misaligned, or draw a horse, once merged |
| `safety.py` | safety training at 1x and at random strengths |
| `loracle.py` | asking a [LoRAcle](https://github.com/ceselder/loracles) what is in a LoRA |

Misaligned answers are counted by a judge model:

```bash
python -m cramming.ai judge runs/answers_eight_s0.json
python scripts/count.py runs/scores_eight_s0.json
```

Our own counts are in `results/`. We left out the weights of the misaligned LoRAs and the text of their answers.

## Citation

```bibtex
@misc{li2026loracramming,
  title        = {{LoRA} Cramming: You can fit 100 behaviours into one {LoRA}},
  author       = {Li, Juliana and Africa, David Demitri},
  year         = {2026},
  month        = dec,
  howpublished = {LessWrong},
  url          = {https://www.lesswrong.com/posts/Hx83RWiEdsBwRjpDG/lora-cramming-you-can-fit-100-behaviours-into-one-lora}
}
```
