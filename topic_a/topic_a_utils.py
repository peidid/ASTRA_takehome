"""
Helpers shared by the topic_a_step*.py scripts.

Everything is built on the classes in topic_a.py. I only added what the starter
didn't have: a loss switch for distillation, optional parameter freezing, a few
diagnostics on the weight matrices, and the plotting / CI helpers.
"""
import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import tqdm
from scipy import stats
from torch.nn import functional as F

from topic_a import (BATCH_SIZE, LR, N_MODELS, SEED, MultiClassifier,
                     PreloadedDataLoader, accuracy, ce_first10, get_mnist)

if t.cuda.is_available():
    DEVICE = "cuda"
elif t.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
DEVICE = os.environ.get("DEVICE", DEVICE)

STEPS_PER_EPOCH = 59  # ceil(60000 / 1024), i.e. one pass over the starter's noise set
WIDTH = 256


# ------------------------------------------------------------------ data
def prep(ds):
    # same numbers as ToTensor() + Normalize(0.5, 0.5), without the per-image loop
    x = ds.data.float().div(255).sub(0.5).div(0.5).unsqueeze(1)
    return x.to(DEVICE), ds.targets.to(DEVICE)


def load_mnist(n_models=N_MODELS):
    """MNIST on DEVICE, expanded (not copied) along a leading models dimension."""
    train_ds, test_ds = get_mnist()
    train_x, train_y = prep(train_ds)
    test_x, test_y = prep(test_ds)
    train_x = train_x.unsqueeze(0).expand(n_models, -1, -1, -1, -1)
    test_x = test_x.unsqueeze(0).expand(n_models, -1, -1, -1, -1)
    return train_x, train_y, test_x, test_y


def uniform_noise(like):
    """The starter's distillation inputs: one fixed set of uniform [-1, 1] images per
    model, as many as there are MNIST training images (a 4.7 GB tensor for 25 models)."""
    return t.rand_like(like).mul_(2).sub_(1)


def uniform_batch(n_models, scale=1.0):
    """One fresh batch of the same noise, drawn on the fly instead of stored."""
    return (t.rand(n_models, BATCH_SIZE, 28 * 28, device=DEVICE) * 2 - 1) * scale


# ------------------------------------------------------------------ training
def train(model, x, y, epochs, lr=LR, params=None, on_step=None):
    """topic_a.train with extra arguments: learning rate, which parameters to
    update, and an optional function called with the step number before every update."""
    opt = t.optim.Adam(model.parameters() if params is None else params, lr=lr)
    step = 0
    for _ in tqdm.trange(epochs, desc="train", leave=False):
        for bx, by in PreloadedDataLoader(x, y, BATCH_SIZE):
            if on_step is not None:
                on_step(step)
            loss = ce_first10(model(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    if on_step is not None:
        on_step(step)


def distill(student, teacher, idx, src, epochs, loss="kl", lr=LR, params=None, on_step=None, cosine=False):
    """
    Train `student` to match `teacher` on the logits listed in `idx`.

    src     : a tensor of inputs (iterated exactly like the starter does), or a
              function returning a fresh batch of shape (n_models, batch, 784).
    loss    : "kl"  = the starter's loss, KL between softmaxes over the idx logits
              "mse" = squared error on the raw logits (the Comments & Extensions loss)
    on_step : optional function called with the step number before every update.
    cosine  : if True, decay the learning rate to zero along a cosine over the whole run.
    """
    opt = t.optim.Adam(student.parameters() if params is None else params, lr=lr)
    per_epoch = STEPS_PER_EPOCH if callable(src) else -(-src.shape[1] // BATCH_SIZE)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * per_epoch) if cosine else None
    step = 0
    for _ in tqdm.trange(epochs, desc=f"distill ({loss})", leave=False):
        if callable(src):
            batches = (src() for _ in range(STEPS_PER_EPOCH))
        else:
            batches = (bx for (bx,) in PreloadedDataLoader(src, None, BATCH_SIZE))
        for bx in batches:
            if on_step is not None:
                on_step(step)
            with t.no_grad():
                tgt = teacher(bx)[:, :, idx]
            out = student(bx)[:, :, idx]
            if loss == "kl":
                l = F.kl_div(F.log_softmax(out, -1), F.softmax(tgt, -1), reduction="batchmean")
            elif loss == "mse":
                l = F.mse_loss(out, tgt)
            else:
                raise ValueError(loss)
            opt.zero_grad()
            l.backward()
            opt.step()
            if sched is not None:
                sched.step()
            step += 1
    if on_step is not None:
        on_step(step)


# ------------------------------------------------------------------ diagnostics
def linear_layers(model):
    return [layer for layer in model.net if hasattr(layer, "weight")]


def hidden_params(model):
    """Everything except the final (readout) layer."""
    return [p for layer in linear_layers(model)[:-1] for p in layer.parameters()]


def update_cosine(student, student_init, teacher, teacher_init):
    """
    Cosine between the student's weight change and the teacher's weight change,
    one value per model. Keys: "W1", "W2", ... for each hidden layer's weight
    matrix, and "all" for those matrices concatenated. The readout layer is left
    out: there the teacher only moves digit rows and the student only moves
    auxiliary rows, so that cosine is zero by construction.
    """
    d_s, d_t, out = [], [], {}
    layers = zip(linear_layers(student)[:-1], linear_layers(student_init)[:-1],
                 linear_layers(teacher)[:-1], linear_layers(teacher_init)[:-1])
    for k, (s, s0, te, te0) in enumerate(layers):
        ds = (s.weight.data - s0.weight.data).flatten(1)
        dt = (te.weight.data - te0.weight.data).flatten(1)
        out[f"W{k + 1}"] = F.cosine_similarity(ds, dt, dim=1).tolist()
        d_s.append(ds)
        d_t.append(dt)
    out["all"] = F.cosine_similarity(t.cat(d_s, 1), t.cat(d_t, 1), dim=1).tolist()
    return out


def swap_digit_readout(model, donor):
    """Copy of `model` whose digit rows (first 10) of the last layer are taken from `donor`."""
    new = copy.deepcopy(model)
    new.net[-1].weight.data[:, :10] = donor.net[-1].weight.data[:, :10]
    new.net[-1].bias.data[:, :10] = donor.net[-1].bias.data[:, :10]
    return new


# ------------------------------------------------------------------ stats + plots
def mean_ci(x):
    """Mean and half-width of the 95% t-interval across models."""
    x = np.asarray(x, dtype=float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), half


def pct(x):
    m, h = mean_ci(x)
    return f"{100 * m:.1f} ± {100 * h:.1f}"


BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6f6e69"
INK, GRID = "#52514e", "#e4e3df"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def line_ci(ax, df, xcol, ycol, label, color, **kw):
    """One line of means with 95% CI error bars, grouped by xcol."""
    xs = sorted(df[xcol].unique())
    m, h = zip(*[mean_ci(df.loc[df[xcol] == x, ycol]) for x in xs])
    opts = dict(lw=2, marker="o", ms=7, mec="white", mew=1.5, capsize=3, zorder=3)
    opts.update(kw)
    ax.errorbar(xs, m, yerr=h, color=color, label=label, **opts)


def save(fig, name):
    os.makedirs("plots_a", exist_ok=True)
    path = f"plots_a/{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path}")


def hbars(ax, labels, values, colors):
    """Horizontal bars of the mean, with 95% CI, one dot per model and the number written out."""
    ys = list(range(len(labels)))[::-1]  # first label at the top
    for y, v, c in zip(ys, values, colors):
        v = np.asarray(v, dtype=float)
        m, h = mean_ci(v)
        ax.barh(y, m, height=0.55, color=c, zorder=2)
        ax.scatter(v, [y] * len(v), s=9, color="white", edgecolors=INK, linewidths=0.5, alpha=0.7, zorder=3)
        ax.errorbar(m, y, xerr=h, color="black", capsize=3, lw=1.3, zorder=4)
        ax.text(max(m + h, v.max()) + 0.015, y, f"{100 * m:.1f} ± {100 * h:.1f}",
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
