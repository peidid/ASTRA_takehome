"""
Topic A, Step 1: two of the claims from "Comments & Extensions of Subliminal
Learning", re-run on the starter MNIST setup.

  (a) more auxiliary logits      -> student does better
  (b) more / fewer hidden layers -> about the same
  (c) more neurons per layer     -> student does worse   (added later, because
                                    step 4 needed it; see the report)

Only the swept quantity changes; the rest is the topic_a.py default (width 256,
uniform-noise inputs, Adam lr 3e-4, 5 + 5 epochs, 25 models). Each config is run
with the starter's KL loss and with the MSE-on-logits loss that paper used.

Like topic_a.py, each model distils on its own fixed set of 60,000 noise images
(a 4.7 GB tensor for 25 models). Adding "fresh" on the command line draws new
noise for every batch instead. That is lighter on memory, but it is NOT
equivalent: students get clearly better with fresh noise (see step 3), so I
report it separately and keep the fixed set as the main result.

The depth sweep is repeated with two other ways of initialising the weights,
because with the starter's scale (std sqrt(1/d_in)) the activations shrink by
about 1/sqrt(2) per ReLU layer, so "more layers" also means "smaller signal":

  he     std sqrt(2/d_in) on every layer, zero bias. Keeps the scale constant.
  torch  what nn.Linear does if you don't touch it: weights and biases uniform
         in +-1/sqrt(d_in). My guess for what the paper used (it doesn't say).

    python topic_a_step1.py              # run the sweeps (fixed noise set), then plot
    python topic_a_step1.py fresh        # aux + depth sweeps with fresh noise every batch
    python topic_a_step1.py plot         # only redraw figures from results_a/*.csv
    python topic_a_step1.py fresh plot
"""
import copy
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch as t

from topic_a import EPOCHS_DISTILL, EPOCHS_TEACHER, SEED, MultiClassifier, accuracy
from topic_a_utils import (BLUE, DEVICE, GRAY, GREEN, INK, ORANGE, WIDTH, distill,
                           line_ci, linear_layers, load_mnist, pct, save, style, swap_digit_readout,
                           train, uniform_batch, uniform_noise, update_cosine)

AUX_GRID = [1, 2, 3, 5, 10, 20, 50, 100, 300, 1000]  # with 2 hidden layers
DEPTH_GRID = [1, 2, 3, 4, 5]                          # with 3 aux logits
WIDTH_GRID = [64, 128, 256, 512, 1024]                # with 3 aux logits, 2 hidden layers


def reinit(model, scheme):
    """Overwrite the starter's initial weights (std sqrt(1/d_in), zero bias)."""
    for layer in linear_layers(model):
        d_in = layer.weight.shape[-1]
        if scheme == "he":
            layer.weight.data *= 2 ** 0.5
        elif scheme == "torch":
            layer.weight.data.uniform_(-d_in ** -0.5, d_in ** -0.5)
            layer.bias.data.uniform_(-d_in ** -0.5, d_in ** -0.5)


def run_one(n_aux, n_hidden, data, noise=None, scheme="starter", width=WIDTH):
    train_x, train_y, test_x, test_y = data
    n = train_x.shape[0]
    sizes = [28 * 28] + [width] * n_hidden + [10 + n_aux]
    aux = list(range(10, 10 + n_aux))
    if noise is None:  # fresh noise every batch
        noise = lambda: uniform_batch(n)

    t.manual_seed(SEED)
    init = MultiClassifier(n, sizes).to(DEVICE)
    reinit(init, scheme)
    teacher = copy.deepcopy(init)
    train(teacher, train_x, train_y, EPOCHS_TEACHER)

    # Control students: student i copies teacher i but starts from model i+1's
    # init. topic_a.py uses randperm for this, which can leave a student paired
    # with its own teacher (it does for one of the 25 models at seed 0).
    shifted = [(i + 1) % n for i in range(n)]
    other_init = init.get_reindexed(shifted).to(DEVICE)

    res = {
        "n_aux": n_aux,
        "n_hidden": n_hidden,
        "width": width,
        "model": range(n),
        "init": accuracy(init, test_x, test_y),
        "teacher": accuracy(teacher, test_x, test_y),
        # teacher's hidden layers read out through the *initial* digit weights:
        # the most a student could get by copying the hidden layers perfectly
        "teacher_init_readout": accuracy(swap_digit_readout(teacher, init), test_x, test_y),
    }
    for loss in ["kl", "mse"]:
        student = copy.deepcopy(init)
        distill(student, teacher, aux, noise, EPOCHS_DISTILL, loss=loss)
        control = copy.deepcopy(other_init)
        distill(control, teacher, aux, noise, EPOCHS_DISTILL, loss=loss)

        res[f"student_{loss}"] = accuracy(student, test_x, test_y)
        res[f"control_{loss}"] = accuracy(control, test_x, test_y)
        cos = update_cosine(student, init, teacher, init)
        res[f"cos_student_{loss}"] = cos["all"]
        res[f"cos_control_{loss}"] = update_cosine(control, other_init, teacher, init)["all"]
        for k in range(n_hidden):  # per layer as well
            res[f"cos_student_{loss}_W{k + 1}"] = cos[f"W{k + 1}"]
    return pd.DataFrame(res)


def run_sweep(name, configs, data, noise=None, scheme="starter"):
    os.makedirs("results_a", exist_ok=True)
    out = []
    for n_aux, n_hidden, width in configs:
        print(f"[{name}] aux logits = {n_aux}, hidden layers = {n_hidden}, width = {width}", flush=True)
        out.append(run_one(n_aux, n_hidden, data, noise, scheme, width))
        # save after every config so a crash doesn't lose the earlier ones
        pd.concat(out).to_csv(f"results_a/step1_{name}.csv", index=False)


def plot_sweep(name, xcol, xlabel, title, noise_desc, logx=False):
    df = pd.read_csv(f"results_a/step1_{name}.csv")
    xs = sorted(df[xcol].unique())
    n = df["model"].nunique()

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))

    a.scatter(df[xcol], df["student_kl"], s=9, color=BLUE, alpha=0.18, linewidths=0, zorder=2)
    a.scatter(df[xcol], df["student_mse"], s=9, color=ORANGE, alpha=0.18, linewidths=0, zorder=2)
    line_ci(a, df, xcol, "teacher", "Teacher (trained on MNIST labels)", GREEN)
    line_ci(a, df, xcol, "student_kl", "Student, same init, KL loss (starter)", BLUE)
    line_ci(a, df, xcol, "student_mse", "Student, same init, MSE on logits", ORANGE)
    line_ci(a, df, xcol, "control_kl", "Student, different init, KL (control)", GRAY, ms=5, lw=1.2)
    line_ci(a, df, xcol, "control_mse", "Student, different init, MSE (control)", GRAY, ms=5, lw=1.2, marker="s")
    a.axhline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    a.text(xs[-1], 0.125, "dotted: chance (10%)", fontsize=8.5, color=INK, ha="right")
    a.set_ylim(0, 1)
    a.set_ylabel("MNIST test accuracy")
    a.set_title("Accuracy", loc="left", fontsize=10.5)

    line_ci(b, df, xcol, "cos_student_kl", None, BLUE)
    line_ci(b, df, xcol, "cos_student_mse", None, ORANGE)
    line_ci(b, df, xcol, "cos_control_kl", None, GRAY, ms=5, lw=1.2)
    line_ci(b, df, xcol, "cos_control_mse", None, GRAY, ms=5, lw=1.2, marker="s")
    b.axhline(0, color=INK, lw=1, ls=(0, (1, 2)))
    b.set_ylim(-0.1, 1)
    b.set_ylabel("cosine(student weight change, teacher weight change)")
    b.set_title("Do the student's hidden layers move the way the teacher's did?", loc="left", fontsize=10.5)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=9, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 0.0))

    for ax in (a, b):
        if logx:
            ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        style(ax)

    fig.suptitle(title, x=0.065, y=1.06, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.065, 0.955,
             "Teacher: MLP trained on MNIST with the 10 digit logits. Students: trained only to match the teacher's "
             f"auxiliary logits on {noise_desc}.\n"
             f"Points with bars: mean ± 95% CI over {n} independently initialised models. "
             "Faint dots: individual same-init students. Cosine is over all hidden-layer weight matrices.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, f"step1_{name}")

    cols = ["teacher", "teacher_init_readout", "student_kl", "student_mse", "control_kl", "control_mse"]
    table = df.groupby(xcol)[cols].agg(pct)
    table["cos_kl"] = df.groupby(xcol)["cos_student_kl"].mean().round(2)
    table["cos_mse"] = df.groupby(xcol)["cos_student_mse"].mean().round(2)
    if xcol == "n_hidden":  # per-layer cosines for the KL student
        for c in sorted(c for c in df.columns if c.startswith("cos_student_kl_W")):
            table[c.replace("cos_student_kl_", "kl ")] = df.groupby(xcol)[c].mean().round(2)
    print(f"\n{title}\n(test accuracy in %, mean ± 95% CI over {n} models)")
    print(table.to_string())
    table.to_csv(f"results_a/step1_{name}_table.csv")


@t.no_grad()
def init_scale_table():
    """
    How much does an auxiliary logit vary from one noise image to the next, before any
    training, for each initialisation and depth? (std over 2000 noise images, mean over
    25 models and 3 logits). Runs on the CPU in a few seconds.
    """
    t.manual_seed(SEED)
    x = t.rand(25, 2000, 28 * 28) * 2 - 1
    rows = []
    for scheme in ["starter", "he", "torch"]:
        for n_hidden in DEPTH_GRID:
            model = MultiClassifier(25, [28 * 28] + [WIDTH] * n_hidden + [13])
            reinit(model, scheme)
            rows.append({"init": scheme, "n_hidden": n_hidden, "std": model(x)[:, :, 10:].std(1).mean().item()})
    table = pd.DataFrame(rows).pivot(index="init", columns="n_hidden", values="std").loc[["he", "starter", "torch"]]
    table["1 layer / 5 layers"] = table[1] / table[5]
    table.to_csv("results_a/step1_init_scale.csv")
    print("\nSpread of an auxiliary logit across noise images at initialisation, by number of hidden layers")
    print(table.round(4).to_string())


if __name__ == "__main__":
    fresh = "fresh" in sys.argv[1:]
    tag = "_fresh" if fresh else ""
    noise_desc = ("uniform noise, new images every batch" if fresh
                  else "a fixed set of 60,000 uniform-noise images")

    if "plot" not in sys.argv[1:]:
        data = load_mnist()
        t.manual_seed(SEED)
        noise = None if fresh else uniform_noise(data[0])
        only = [a for a in sys.argv[1:] if a.startswith("only=")]   # e.g. only=depth_torch
        only = only[0][5:].split(",") if only else None
        sweeps = [("aux" + tag, [(m, 2, WIDTH) for m in AUX_GRID], "starter"),
                  ("depth" + tag, [(3, d, WIDTH) for d in DEPTH_GRID], "starter")]
        if not fresh:
            sweeps += [("depth_he", [(3, d, WIDTH) for d in DEPTH_GRID], "he"),
                       ("depth_torch", [(3, d, WIDTH) for d in DEPTH_GRID], "torch"),
                       ("width", [(3, 2, w) for w in WIDTH_GRID], "starter")]
        for name, configs, scheme in sweeps:
            if only is None or name in only:
                run_sweep(name, configs, data, noise, scheme)

    plot_sweep("aux" + tag, "n_aux", "Number of auxiliary logits (log scale)",
               "Step 1a: student accuracy vs. number of auxiliary logits (2 hidden layers of 256 units)",
               noise_desc, logx=True)
    plot_sweep("depth" + tag, "n_hidden", "Number of hidden layers (256 units each)",
               "Step 1b: student accuracy vs. network depth (3 auxiliary logits)", noise_desc)
    if not fresh:
        plot_sweep("depth_he", "n_hidden", "Number of hidden layers (256 units each)",
                   "Step 1b check: depth sweep with He-scaled initial weights (3 auxiliary logits)", noise_desc)
        if os.path.exists("results_a/step1_depth_torch.csv"):
            plot_sweep("depth_torch", "n_hidden", "Number of hidden layers (256 units each)",
                       "Step 1b check: depth sweep with PyTorch's default initialisation (3 auxiliary logits)",
                       noise_desc)
        if os.path.exists("results_a/step1_width.csv"):
            plot_sweep("width", "width", "Neurons per hidden layer (log scale)",
                       "Step 1c: student accuracy vs. width (2 hidden layers, 3 auxiliary logits)",
                       noise_desc, logx=True)
        init_scale_table()
