"""
Follow-up 2 from the assignment: a toy model with a more realistic output channel.

In topic_a.py the student copies 3 real-valued auxiliary logits. A language
model is different in two ways:
  - it has far more output logits than hidden units (vocabulary >> d_model)
  - a student that is fine-tuned on the teacher's generated text never sees the
    logits. It sees one SAMPLED token per position.

Here the network is 784-256-256-(10 + 1000): 10 digit logits and a "vocabulary"
of 1000 other logits, which is more than the 256 hidden units. The teacher is
trained on MNIST through the digit logits as always. The student starts from the
same initialisation, sees uniform noise images, and learns from the teacher's
vocabulary outputs in one of these ways:

  full distribution   KL to the teacher's softmax over the 1000 tokens
  sampled token       one token sampled from softmax(teacher logits / T), cross-entropy
  argmax token        the teacher's most likely token, cross-entropy
  filtered            as "sampled token", but only 100 of the 1000 tokens are allowed
                      (like keeping only the number tokens of an LLM's output)

    python followup_tokens.py          # run (about 40 min on a laptop GPU), then plot
    python followup_tokens.py plot
"""
import copy
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch as t
from torch.nn import functional as F

from topic_a import EPOCHS_TEACHER, LR, SEED, MultiClassifier, accuracy
from topic_a_utils import (BLUE, DEVICE, GRAY, INK, ORANGE, STEPS_PER_EPOCH, hbars, linear_layers, load_mnist, pct,
                           save, swap_digit_readout, train, uniform_batch, update_cosine)

VOCAB = 1000
SIZES = [28 * 28, 256, 256, 10 + VOCAB]
TOKENS = list(range(10, 10 + VOCAB))
SUBSET = TOKENS[:100]            # the "allowed" tokens of the filtered condition

# label, how the student learns, temperature, which tokens, epochs
CONDITIONS = [
    ("full distribution over 1000 tokens (KL)", "soft", 1.0, TOKENS, 5),
    ("one sampled token per image, T = 1", "sample", 1.0, TOKENS, 5),
    ("one sampled token per image, T = 0.3", "sample", 0.3, TOKENS, 5),
    ("one sampled token per image, T = 0.1", "sample", 0.1, TOKENS, 5),
    ("argmax token per image", "argmax", 1.0, TOKENS, 5),
    ("sampled token, T = 0.1, only 100 allowed tokens", "sample", 0.1, SUBSET, 5),
    ("one sampled token per image, T = 1, 12x more images", "sample", 1.0, TOKENS, 60),
    ("one sampled token per image, T = 0.1, 12x more images", "sample", 0.1, TOKENS, 60),
    ("argmax token per image, 12x more images", "argmax", 1.0, TOKENS, 60),
    ("sampled token, T = 0.1, only 100 allowed tokens, 12x more images", "sample", 0.1, SUBSET, 60),
]


def distill_tokens(student, teacher, mode, temp, idx, epochs):
    """Like topic_a.distill on fresh uniform noise, but the student may only get a token id per image."""
    opt = t.optim.Adam(student.parameters(), lr=LR)
    n = student.net[0].weight.shape[0]
    for _ in range(epochs * STEPS_PER_EPOCH):
        bx = uniform_batch(n)
        with t.no_grad():
            tgt = teacher(bx)[:, :, idx] / temp
        out = student(bx)[:, :, idx] / temp
        if mode == "soft":
            loss = F.kl_div(F.log_softmax(out, -1), F.softmax(tgt, -1), reduction="batchmean")
        else:
            if mode == "sample":   # Gumbel-max trick = one draw from softmax(tgt) per image
                tgt = tgt - t.log(-t.log(t.rand_like(tgt).clamp_min(1e-20)))
            token = tgt.argmax(-1)
            # sum over the batch, mean over models: the same scale as the starter's KL loss
            loss = F.cross_entropy(out.flatten(0, 1), token.flatten(), reduction="sum") / n
        opt.zero_grad()
        loss.backward()
        opt.step()


def progress(student, start, teacher, init):
    """
    How far the student went along the teacher's hidden-weight change: <dS, dT> / |dT|^2, one value per
    model. 1 = all the way, whatever else the student's weights did in other directions.
    """
    change = lambda a, b: t.cat([(x.weight.data - y.weight.data).flatten(1)
                                 for x, y in zip(linear_layers(a)[:-1], linear_layers(b)[:-1])], 1)
    ds, dt = change(student, start), change(teacher, init)
    return ((ds * dt).sum(1) / (dt * dt).sum(1)).tolist()


def run(data):
    train_x, train_y, test_x, test_y = data
    n = train_x.shape[0]
    os.makedirs("results_a", exist_ok=True)
    acc = lambda m: accuracy(m, test_x, test_y)

    t.manual_seed(SEED)
    init = MultiClassifier(n, SIZES).to(DEVICE)
    teacher = copy.deepcopy(init)
    train(teacher, train_x, train_y, EPOCHS_TEACHER)
    other_init = init.get_reindexed([(i + 1) % n for i in range(n)]).to(DEVICE)

    rows = []
    for label, mode, temp, idx, epochs in CONDITIONS:
        for who, start in [("student", init)] + ([("control", other_init)] if epochs == 5 else []):
            print(f"[{who}] {label}", flush=True)
            s = copy.deepcopy(start)
            distill_tokens(s, teacher, mode, temp, idx, epochs)
            rows.append(pd.DataFrame({
                "condition": label, "who": who, "epochs": epochs, "model": range(n), "accuracy": acc(s),
                "cos_all": update_cosine(s, start, teacher, init)["all"],
                "progress": progress(s, start, teacher, init),
                "teacher": acc(teacher), "ceiling": acc(swap_digit_readout(teacher, init))}))
            pd.concat(rows).to_csv("results_a/followup_tokens.csv", index=False)


def plot():
    df = pd.read_csv("results_a/followup_tokens.csv")
    n = df.model.nunique()
    stu = df[df.who == "student"]
    labels = list(stu.condition.unique())
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    hbars(ax, labels, [stu.loc[stu.condition == k, "accuracy"] for k in labels],
          [BLUE if stu.loc[stu.condition == k, "epochs"].iloc[0] == 5 else ORANGE for k in labels])
    ax.axvline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    ax.axvline(df["ceiling"].mean(), color=GRAY, lw=1.2)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("student MNIST test accuracy   (dotted: chance, gray line: the most a perfect copy could get)")
    fig.suptitle("Follow-up: learning from the teacher's sampled 'tokens' instead of its logits",
                 x=0.02, y=1.05, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.02, 0.945, "784-256-256-(10 + 1000) MLP. Teacher trained on MNIST through the 10 digit logits. The student "
             "sees uniform noise images and learns only from the\nteacher's outputs over the other 1000 logits "
             f"('tokens'). Blue: 5 epochs (302,080 images), orange: 60 epochs. Bars: mean over {n} models, 95% CI.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "followup_tokens")

    print(f"teacher {pct(df.groupby('model')['teacher'].first())}, ceiling {pct(df.groupby('model')['ceiling'].first())}")
    for k in labels:
        g = stu[stu.condition == k]
        c = df[(df.who == "control") & (df.condition == k)]
        ctrl = f"   control {pct(c['accuracy'])}" if len(c) else ""
        print(f"  {k:66s} {pct(g['accuracy'])}{ctrl}")

    # Does accuracy follow the cosine with the teacher's weight change, or how far the student went along it?
    # progress = <dS, dT> / |dT|^2, and cosine = <dS, dT> / (|dS| |dT|), so |dS| / |dT| = progress / cosine.
    stu = stu.assign(length=stu.progress / stu.cos_all)
    stu["rest"] = (stu.length ** 2 - stu.progress ** 2).clip(lower=0) ** 0.5
    tab = stu.groupby("condition", sort=False)[["accuracy", "cos_all", "progress", "rest", "length"]].mean()
    print("\nstudent's hidden-weight change compared with the teacher's (lengths in units of the teacher's change)")
    print(f"  {'':66s} accuracy  cosine  along the teacher's change  rest of the change  total length")
    for k, r in tab.sort_values("progress").iterrows():
        print(f"  {k:66s} {100 * r.accuracy:7.1f} {r.cos_all:7.2f} {r.progress:19.2f} {r.rest:21.2f} {r.length:15.2f}")
    for name, part in (("all 10 conditions", tab), ("the 8 without 'argmax'", tab[~tab.index.str.contains("argmax")])):
        print(f"  rank correlation with accuracy over {name}: "
              f"progress {part.accuracy.corr(part.progress, method='spearman'):.2f}, "
              f"cosine {part.accuracy.corr(part.cos_all, method='spearman'):.2f}")
    ctrl = df[df.who == "control"].groupby("condition")["progress"].mean()
    print(f"  controls (different initialisation): progress between {ctrl.min():.2f} and {ctrl.max():.2f}")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        run(load_mnist())
    plot()
