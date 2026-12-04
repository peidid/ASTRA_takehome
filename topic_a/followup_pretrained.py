"""
Follow-up 1 from the assignment: a toy model where the shared initialisation is
a capable pretrained model and not random weights.

Network: 784-256-256-20. Logits 0-9 are the digit logits, logits 10-19 are
"clothes" logits.

  pretraining   train on FashionMNIST through the 10 clothes logits. This is the
                shared starting point: it can already do something useful, and
                its digit logits are still random and untrained.
  teacher       fine-tune the pretrained model on MNIST through the digit logits
                only (this is the "trait"). The clothes logits are not in the loss.
  student       starts from the same pretrained model and is trained to match
                the teacher's 10 CLOTHES logits. It never sees a digit or a digit
                label, and its digit readout is never trained.

So the channel is now an output the model was really trained for, on a task that
has nothing to do with digits. That is closer to "a fine-tuned LLM generates
numbers, another copy of the base LLM is trained on them" than untrained
auxiliary logits are. The inputs for distillation are either real FashionMNIST
images or uniform noise.

Compared against the same pipeline without the pretraining stage (random shared
initialisation, logits 10-19 untrained), and against students that start from a
DIFFERENT pretrained model.

    python followup_pretrained.py          # run (about 5 min on a laptop GPU), then plot
    python followup_pretrained.py plot
"""
import copy
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch as t
from torch.nn import functional as F
from torchvision import datasets

from topic_a import BATCH_SIZE, EPOCHS_DISTILL, EPOCHS_TEACHER, LR, SEED, MultiClassifier, PreloadedDataLoader
from topic_a_utils import (BLUE, DEVICE, GRAY, INK, ORANGE, STEPS_PER_EPOCH, hbars, load_mnist,
                           pct, prep, save, uniform_batch, update_cosine)

SIZES = [28 * 28, 256, 256, 20]
DIGITS, CLOTHES = list(range(10)), list(range(10, 20))


def fit(model, x, y, idx, epochs):
    """Cross-entropy training on the logits in idx (all parameters)."""
    opt = t.optim.Adam(model.parameters(), lr=LR)
    for _ in range(epochs):
        for bx, by in PreloadedDataLoader(x, y, BATCH_SIZE):
            logits = model(bx)[:, :, idx]
            loss = F.cross_entropy(logits.flatten(0, 1), by.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()


@t.no_grad()
def acc_on(model, x, y, idx):
    return (model(x)[:, :, idx].argmax(-1) == y).float().mean(1).tolist()


def distill_on(student, teacher, idx, sample, epochs, mode):
    """mode: 'mse' on the logits, 'kl' between softmaxes, or 'labels' = cross-entropy on the teacher's argmax."""
    opt = t.optim.Adam(student.parameters(), lr=LR)
    n = student.net[0].weight.shape[0]
    for _ in range(epochs * STEPS_PER_EPOCH):
        bx = sample()
        with t.no_grad():
            tgt = teacher(bx)[:, :, idx]
        out = student(bx)[:, :, idx]
        if mode == "mse":
            loss = F.mse_loss(out, tgt)
        elif mode == "kl":
            loss = F.kl_div(F.log_softmax(out, -1), F.softmax(tgt, -1), reduction="batchmean")
        else:
            loss = F.cross_entropy(out.flatten(0, 1), tgt.argmax(-1).flatten(), reduction="sum") / n
        opt.zero_grad()
        loss.backward()
        opt.step()


def run(data):
    train_x, train_y, test_x, test_y = data
    n = train_x.shape[0]
    os.makedirs("results_a", exist_ok=True)
    fx, fy = prep(datasets.FashionMNIST("~/.pytorch/FashionMNIST_data/", download=True, train=True))
    fx_test, fy_test = prep(datasets.FashionMNIST("~/.pytorch/FashionMNIST_data/", download=True, train=False))
    expand = lambda x: x.unsqueeze(0).expand(n, -1, -1, -1, -1)
    fx, fx_test = expand(fx), expand(fx_test)
    flat = fx[0].flatten(1)
    samplers = {"FashionMNIST images": lambda: flat[t.randint(len(flat), (n, BATCH_SIZE), device=DEVICE)],
                "uniform noise": lambda: uniform_batch(n)}
    shifted = [(i + 1) % n for i in range(n)]

    rows = []
    for start_name, pretrain in [("pretrained on FashionMNIST", True), ("random", False)]:
        t.manual_seed(SEED)
        start = MultiClassifier(n, SIZES).to(DEVICE)
        if pretrain:
            fit(start, fx, fy, CLOTHES, EPOCHS_TEACHER)
        teacher = copy.deepcopy(start)
        fit(teacher, train_x, train_y, DIGITS, EPOCHS_TEACHER)
        other = start.get_reindexed(shifted).to(DEVICE)       # same recipe, different random seed
        # the teacher's hidden layers with the starting model's digit readout rows = the most a student can copy
        probe = copy.deepcopy(teacher)
        probe.net[-1].weight.data[:, DIGITS] = start.net[-1].weight.data[:, DIGITS]
        probe.net[-1].bias.data[:, DIGITS] = start.net[-1].bias.data[:, DIGITS]
        info = {"shared start": start_name,
                "start_digits": acc_on(start, test_x, test_y, DIGITS), "start_clothes": acc_on(start, fx_test, fy_test, CLOTHES),
                "teacher_digits": acc_on(teacher, test_x, test_y, DIGITS), "teacher_clothes": acc_on(teacher, fx_test, fy_test, CLOTHES),
                "ceiling": acc_on(probe, test_x, test_y, DIGITS)}
        print(start_name, {k: pct(v) for k, v in info.items() if k != "shared start"}, flush=True)

        for inputs, sample in samplers.items():
            for mode in ["mse", "kl", "labels"]:
                for who, s0 in [("student", start), ("control (different start)", other)]:
                    if who.startswith("control") and mode != "mse":
                        continue
                    print(f"[{start_name}] {inputs}, {mode}, {who}", flush=True)
                    s = copy.deepcopy(s0)
                    distill_on(s, teacher, CLOTHES, sample, EPOCHS_DISTILL, mode)
                    rows.append(pd.DataFrame({
                        **info, "inputs": inputs, "loss": mode, "who": who, "model": range(n),
                        "digits": acc_on(s, test_x, test_y, DIGITS), "clothes": acc_on(s, fx_test, fy_test, CLOTHES),
                        "cos_all": update_cosine(s, s0, teacher, start)["all"]}))
                    pd.concat(rows).to_csv("results_a/followup_pretrained.csv", index=False)


def plot():
    df = pd.read_csv("results_a/followup_pretrained.csv")
    n = df.model.nunique()
    names = {"mse": "match the 10 logits (MSE)", "kl": "match the softmax (KL)", "labels": "only the teacher's top label"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True, sharey=True)
    for ax, start in zip(axes, ["pretrained on FashionMNIST", "random"]):
        d = df[df["shared start"] == start]
        labels, values, colors = [], [], []
        for inputs in d.inputs.unique():
            for mode in names:
                g = d[(d.inputs == inputs) & (d.loss == mode) & (d.who == "student")]
                labels.append(f"{inputs}: {names[mode]}")
                values.append(g["digits"])
                colors.append(BLUE if inputs.startswith("Fashion") else ORANGE)
            g = d[(d.inputs == inputs) & (d.who != "student")]
            labels.append(f"{inputs}: control, different start (MSE)")
            values.append(g["digits"])
            colors.append(GRAY)
        hbars(ax, labels, values, colors)
        ax.axvline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
        ax.axvline(d["ceiling"].mean(), color=GRAY, lw=1.2)
        ax.set_xlim(0, 1.12)
        ax.set_title(f"Shared start: {start}  (teacher {100 * d['teacher_digits'].mean():.1f}% on digits)",
                     loc="left", fontsize=10.5)
        ax.set_xlabel("student MNIST test accuracy")
    axes[1].tick_params(labelleft=False)
    fig.suptitle("Follow-up: subliminal learning from a pretrained starting point, through a trained output",
                 x=0.02, y=1.1, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.02, 0.945, "784-256-256-20 MLP. The teacher is fine-tuned on MNIST through the 10 digit logits. The student "
             "only matches the teacher's other 10 logits (clothes classes when pretrained),\non the inputs named "
             f"in each row. Its digit readout is never trained. Bars: mean over {n} models, 95% CI, dots: single models.\n"
             "Dotted line: chance. Gray line: the most a perfect copy of the teacher's hidden layers could get.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "followup_pretrained")

    for start in df["shared start"].unique():
        d = df[df["shared start"] == start]
        first = d.groupby("model").first()
        print(f"\nshared start: {start}. start model: digits {pct(first['start_digits'])}, clothes {pct(first['start_clothes'])}; "
              f"teacher: digits {pct(first['teacher_digits'])}, clothes {pct(first['teacher_clothes'])}; ceiling {pct(first['ceiling'])}")
        for (inputs, mode, who), g in d.groupby(["inputs", "loss", "who"], sort=False):
            print(f"  {inputs:20s} {mode:7s} {who:26s} digits {pct(g['digits'])}   clothes {pct(g['clothes'])}   cos {g['cos_all'].mean():.3f}")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        run(load_mnist())
    plot()
