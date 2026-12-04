"""
Topic A, Step 3: the student only ever sees random images. Which kinds of random
images work, which don't, and why?

One teacher (default 784-256-256-13 MLP) is used for every condition; only the
images the student distils on change. Every condition gets the same number of
gradient steps (295 = the starter's 5 epochs) and the same batch size.

  A  how many DISTINCT noise images does the student get?
     (fixed pools of 1k ... 60k uniform-noise images vs. new noise every batch)
  B  different distributions of random images, all with new images every batch
  C  noise confined to a k-dimensional subspace of pixel space, for growing k
  D  uniform noise plus one fixed image that is added to every input, for a
     growing size of that fixed image

    python topic_a_step3.py              # run everything, then plot
    python topic_a_step3.py only=shift   # run one part: pool, dist, subspace or shift
    python topic_a_step3.py plot         # only redraw the figures from results_a/*.csv
"""
import copy
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from scipy import stats
from torch.nn import functional as F
from torchvision import datasets

from topic_a import BATCH_SIZE, EPOCHS_DISTILL, EPOCHS_TEACHER, SEED, MultiClassifier, accuracy
from topic_a_utils import (BLUE, DEVICE, GRAY, GRID, INK, ORANGE, distill, line_ci, load_mnist,
                           mean_ci, pct, prep, save, style, train, uniform_batch,
                           update_cosine)

SIZES = [28 * 28, 256, 256, 13]
AUX = [10, 11, 12]
POOL_SIZES = [1000, 3000, 10000, 30000, 60000]
SUBSPACE_DIMS = [10, 30, 100, 300, 784]
SHIFTS = [0, 0.1, 0.25, 0.5, 1, 2]   # size of the fixed image relative to the size of the noise
N_PCS = 100
D = 28 * 28


def mnist_pca(mnist):
    """Mean image, and eigenvalues / eigenvectors of the pixel covariance (largest first)."""
    mu = mnist.mean(0)
    centred = (mnist - mu).cpu().double()
    evals, evecs = t.linalg.eigh(centred.T @ centred / len(centred))   # ascending
    return mu, evals.flip(0).clamp(min=0), evecs.flip(1), centred.std(0)


def make_samplers(n, mnist, fashion):
    """Dict: label -> function returning one batch (n, BATCH_SIZE, 784) of distillation inputs."""
    B = BATCH_SIZE
    mu, evals, evecs, pix_std = mnist_pca(mnist)
    half_cov = (evecs * evals.sqrt()).float().to(DEVICE)   # z @ half_cov.T has the MNIST covariance
    pcs_in = evecs[:, :N_PCS].float().to(DEVICE)
    pcs_out = evecs[:, N_PCS:].float().to(DEVICE)
    pix_std = pix_std.float().to(DEVICE)
    gen = t.Generator().manual_seed(SEED)
    perm = t.randperm(D, generator=gen).to(DEVICE)
    rand_img = t.randn(D, generator=gen).to(DEVICE)
    rand_img = rand_img / rand_img.norm() * mu.norm()   # a fixed random image as long as the mean image

    randn = lambda k=D: t.randn(n, B, k, device=DEVICE)
    pick = lambda data: data[t.randint(len(data), (n, B), device=DEVICE)]
    # uniform[-1, 1] noise has E||x||^2 = 784/3; the two subspace conditions are scaled to match
    in_scale = (D / 3 / N_PCS) ** 0.5
    out_scale = (D / 3 / (D - N_PCS)) ** 0.5

    return {
        "uniform noise in [-1, 1]  (the starter's)": lambda: uniform_batch(n),
        "uniform noise, 4x smaller": lambda: uniform_batch(n, 0.25),
        "uniform noise, 4x larger": lambda: uniform_batch(n, 4.0),
        "Gaussian noise, same variance": lambda: randn() / 3 ** 0.5,
        "uniform noise in [0, 1]  (not centred)": lambda: (uniform_batch(n) + 1) / 2,
        "uniform noise + MNIST mean image": lambda: uniform_batch(n) + mu,
        "uniform noise + a fixed random image (same norm)": lambda: uniform_batch(n) + rand_img,
        "independent pixels, MNIST mean + variance": lambda: mu + randn() * pix_std,
        "Gaussian, MNIST mean + covariance": lambda: mu + randn() @ half_cov.T,
        "Gaussian, MNIST covariance, zero mean": lambda: randn() @ half_cov.T,
        f"noise inside top-{N_PCS} MNIST PCs": lambda: randn(N_PCS) @ pcs_in.T * in_scale,
        f"noise outside top-{N_PCS} MNIST PCs": lambda: randn(D - N_PCS) @ pcs_out.T * out_scale,
        "MNIST digits, pixels shuffled": lambda: pick(mnist)[:, :, perm],
        "FashionMNIST images": lambda: pick(fashion),
        "real MNIST digits minus the mean image": lambda: pick(mnist) - mu,
        "real MNIST digits  (not random, reference)": lambda: pick(mnist),
    }


def loss_per_model(out, tgt, loss):
    if loss == "kl":
        return F.kl_div(F.log_softmax(out, -1), F.softmax(tgt, -1), reduction="none").sum(-1).mean(1)
    return ((out - tgt) ** 2).sum(-1).mean(1)


@t.no_grad()
def leftover(student, teacher, init, x, loss):
    """Distillation loss of the student on inputs x, divided by the loss of the
    untrained network on the same inputs. 1 = no better than the init, 0 = perfect copy."""
    s, te, i = (m(x)[:, :, AUX] for m in (student, teacher, init))
    return (loss_per_model(s, te, loss) / loss_per_model(i, te, loss)).tolist()


def top_direction(sample, n_batches=20):
    """Second-moment matrix E[x x^T] of the inputs (from ~20k samples): its
    participation ratio (an "effective number of dimensions", 784 for isotropic
    noise, close to 1 if all inputs share one big component) and its top eigenvector."""
    xs = t.cat([sample()[0] for _ in range(n_batches)]).cpu().double()
    c = xs.T @ xs / len(xs)
    eff_dim = (c.trace() ** 2 / (c ** 2).sum()).item()
    v = t.linalg.eigh(c)[1][:, -1].float().to(DEVICE)
    return eff_dim, v


def share_along(model, init, v):
    """Fraction of the squared first-layer weight change that lies along input direction v."""
    d = model.net[0].weight.data - init.net[0].weight.data
    return ((d @ v).pow(2).sum(1) / d.pow(2).sum((1, 2))).tolist()


@t.no_grad()
def describe(sample, init, teacher):
    """Things you can measure about a distribution before any student is trained."""
    x = t.cat([sample(), sample()], 1)
    on = init.net[0](x) > 0                                                # first-layer on/off patterns
    half = x.shape[1] // 2
    rel = lambda d, ref: (d.pow(2).sum(-1).mean(1) / ref.pow(2).sum(-1).mean(1)).sqrt().tolist()
    h0, h1 = init.net[:4](x), teacher.net[:4](x)
    a0, a1 = init(x)[:, :, AUX], teacher(x)[:, :, AUX]
    d_w1 = teacher.net[0].weight.data - init.net[0].weight.data          # (n, 256, 784)
    excite = t.einsum("moi,mbi->mbo", d_w1, x).pow(2).sum(-1).mean(1)
    iso = d_w1.pow(2).sum((1, 2)) * x.pow(2).sum(-1).mean(1) / D           # same-norm isotropic inputs
    return {
        # how much the teacher's last hidden layer / aux logits differ from the init's on these inputs
        "signal_hidden": rel(h1 - h0, h0),
        "signal_aux": rel(a1 - a0, a0),
        # how strongly the inputs hit the teacher's first-layer change, relative to isotropic noise
        "excite_dW1": (excite / iso).tolist(),
        # fraction of first-layer units whose on/off state differs between two random inputs
        "gate_diversity": (on[:, :half] != on[:, half:]).float().mean((1, 2)).tolist(),
    }


def run(data, parts=("pool", "dist", "subspace", "shift")):
    train_x, train_y, test_x, test_y = data
    n = train_x.shape[0]
    os.makedirs("results_a", exist_ok=True)
    acc = lambda m: accuracy(m, test_x, test_y)

    mnist = train_x[0].flatten(1)
    fashion = prep(datasets.FashionMNIST("~/.pytorch/FashionMNIST_data/", download=True, train=True))[0].flatten(1)
    samplers = make_samplers(n, mnist, fashion)

    # a few example images of every distribution, for the figure
    t.manual_seed(SEED)
    np.save("results_a/step3_examples.npy",
            np.stack([s()[0, :6].cpu().numpy() for s in samplers.values()]))

    t.manual_seed(SEED)
    init = MultiClassifier(n, SIZES).to(DEVICE)
    teacher = copy.deepcopy(init)
    train(teacher, train_x, train_y, EPOCHS_TEACHER)
    print("teacher", pct(acc(teacher)), flush=True)

    def one_student(sample, loss):
        s = copy.deepcopy(init)
        distill(s, teacher, AUX, sample, EPOCHS_DISTILL, loss=loss)
        cos = update_cosine(s, init, teacher, init)
        return s, {"student": acc(s), "cos_W1": cos["W1"], "cos_W2": cos["W2"], "cos_all": cos["all"],
                   "leftover_fresh": leftover(s, teacher, init, sample(), loss),
                   "leftover_mnist": leftover(s, teacher, init, test_x, loss)}

    if "pool" in parts:
        # ---------------- A: number of distinct noise images
        rows = []
        for size in POOL_SIZES + [None]:
            if size is None:   # new noise every batch: 295 * 1024 = 302,080 distinct images
                sample, shown = (lambda: uniform_batch(n)), EPOCHS_DISTILL * 59 * BATCH_SIZE
            else:
                pool = t.rand(n, size, D, device=DEVICE) * 2 - 1
                idx = lambda: t.randint(size, (n, BATCH_SIZE, 1), device=DEVICE).expand(-1, -1, D)
                sample, shown = (lambda: pool.gather(1, idx())), size
            for loss in ["kl", "mse"]:
                print(f"[pool] {shown} distinct images, {loss}", flush=True)
                s, res = one_student(sample, loss)
                # leftover_fresh above was measured on the pool; redo it on noise the student never saw
                res["leftover_pool"] = res.pop("leftover_fresh")
                res["leftover_new_noise"] = leftover(s, teacher, init, uniform_batch(n), loss)
                rows.append(pd.DataFrame({"n_images": shown, "fresh": size is None, "loss": loss,
                                          "model": range(n), **res}))
            pool = None
        pd.concat(rows).to_csv("results_a/step3_pool_size.csv", index=False)

    if "dist" in parts:
        # ---------------- B: distributions
        rows = []
        for label, sample in samplers.items():
            desc = describe(sample, init, teacher)
            desc["eff_dim"], v = top_direction(sample)
            desc["teacher_share_top"] = share_along(teacher, init, v)
            for loss in ["kl", "mse"]:
                print(f"[dist] {label}, {loss}", flush=True)
                s, res = one_student(sample, loss)
                res["student_share_top"] = share_along(s, init, v)
                rows.append(pd.DataFrame({"distribution": label, "loss": loss, "model": range(n), **desc, **res}))
            pd.concat(rows).to_csv("results_a/step3_distributions.csv", index=False)

    if "subspace" in parts:
        # ---------------- C: Gaussian noise confined to k directions, always with the same E||x||^2
        rows = []
        pcs = mnist_pca(mnist)[2].float().to(DEVICE)
        rand_basis = t.linalg.qr(t.randn(D, D, generator=t.Generator().manual_seed(SEED)))[0].to(DEVICE)
        for kind, basis in [("top-k MNIST principal components", pcs), ("k random directions", rand_basis)]:
            for k in SUBSPACE_DIMS:
                b, scale = basis[:, :k], (D / 3 / k) ** 0.5
                sample = lambda: t.randn(n, BATCH_SIZE, k, device=DEVICE) @ b.T * scale
                desc = describe(sample, init, teacher)
                for loss in ["kl", "mse"]:
                    print(f"[subspace] {kind}, k={k}, {loss}", flush=True)
                    _, res = one_student(sample, loss)
                    rows.append(pd.DataFrame({"subspace": kind, "k": k, "loss": loss, "model": range(n), **desc, **res}))
        pd.concat(rows).to_csv("results_a/step3_subspace.csv", index=False)

    # ---------------- D: uniform noise + c * (one fixed random image), the same image for every input
    if "shift" in parts:
        rows = []
        v = t.randn(D, generator=t.Generator().manual_seed(SEED + 1)).to(DEVICE)
        v = v / v.norm() * (D / 3) ** 0.5            # as long as a typical noise image
        for c in SHIFTS:
            sample = lambda: uniform_batch(n) + c * v
            desc = describe(sample, init, teacher)
            desc["eff_dim"] = top_direction(sample)[0]
            for loss in ["kl", "mse"]:
                print(f"[shift] fixed image x {c}, {loss}", flush=True)
                s, res = one_student(sample, loss)
                res["student_share_shift"] = share_along(s, init, v / v.norm())
                res["teacher_share_shift"] = share_along(teacher, init, v / v.norm())
                rows.append(pd.DataFrame({"shift": c, "loss": loss, "model": range(n), **desc, **res}))
        pd.concat(rows).to_csv("results_a/step3_shift.csv", index=False)


def plot():
    # ---- figure 1: number of distinct images
    df = pd.read_csv("results_a/step3_pool_size.csv")
    n = df["model"].nunique()
    xs = sorted(df["n_images"].unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
    for loss, color, name in [("kl", BLUE, "KL loss (starter)"), ("mse", ORANGE, "MSE on logits")]:
        d = df[df.loss == loss]
        a.scatter(d["n_images"], d["student"], s=9, color=color, alpha=0.18, linewidths=0, zorder=2)
        line_ci(a, d, "n_images", "student", f"Student, {name}", color)
        line_ci(b, d, "n_images", "leftover_pool", f"{name}: on the images it trained on", color, ls="--", ms=5)
        line_ci(b, d, "n_images", "leftover_new_noise", f"{name}: on new noise images", color)
    a.axhline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    a.set_ylim(0, 1)
    a.set_ylabel("MNIST test accuracy")
    a.set_title("Accuracy on digits", loc="left", fontsize=10.5)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    b.set_ylim(0, 1.05)
    b.set_ylabel("distillation loss left (1 = untrained network)")
    b.set_title("How well the student matches the teacher's aux logits", loc="left", fontsize=10.5)
    b.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x // 1000}k" for x in xs[:-1]] + ["302k\n(new every batch)"])
        ax.minorticks_off()
        ax.set_xlabel("distinct uniform-noise images the student trains on (log scale)")
        style(ax)
    fig.suptitle("Step 3a: the student needs many different noise images, not just many gradient steps",
                 x=0.065, y=1.09, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.065, 0.955,
             "Same teacher, same 295 gradient steps of batch size 1024 in every condition; only the number of distinct "
             "noise images changes (60k = the starter).\n"
             f"Points with bars: mean ± 95% CI over {n} models. Faint dots: individual students. Dotted: chance.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step3_pool_size")
    print("\nNumber of distinct noise images (test accuracy %, mean ± 95% CI)")
    tab = df.pivot_table(index="n_images", columns="loss", values="student", aggfunc=pct)
    for c in ["leftover_pool", "leftover_new_noise", "cos_all"]:
        tab[c + " (kl)"] = df[df.loss == "kl"].groupby("n_images")[c].mean().round(3)
    print(tab.to_string())

    # ---- figure 2: distributions (dot plot + example images)
    df = pd.read_csv("results_a/step3_distributions.csv")
    labels = list(df["distribution"].unique())
    examples = np.load("results_a/step3_examples.npy")
    k = len(labels)
    fig = plt.figure(figsize=(13.5, 0.55 * k + 1.2))
    gs = fig.add_gridspec(k, 6, width_ratios=[4.6, 0.5, 0.5, 0.5, 0.5, 9], wspace=0.05, hspace=0.12)
    ax = fig.add_subplot(gs[:, 5])
    for i, label in enumerate(labels):
        y = k - 1 - i
        name = fig.add_subplot(gs[i, 0])
        name.axis("off")
        name.text(0.97, 0.5, label, ha="right", va="center", fontsize=9.5, transform=name.transAxes)
        for j in range(4):
            im = fig.add_subplot(gs[i, j + 1])
            img = examples[i, j].reshape(28, 28)
            im.imshow(img, cmap="gray", vmin=min(-1, img.min()), vmax=max(1, img.max()))
            im.set_xticks([])
            im.set_yticks([])
            for sp in im.spines.values():
                sp.set_color(GRID)
        for loss, color, dy in [("kl", BLUE, 0.14), ("mse", ORANGE, -0.14)]:
            v = df[(df.distribution == label) & (df.loss == loss)]["student"]
            m, h = mean_ci(v)
            ax.scatter(v, [y + dy] * len(v), s=8, color=color, alpha=0.2, linewidths=0, zorder=2)
            ax.errorbar(m, y + dy, xerr=h, color=color, marker="o", ms=7, mec="white", mew=1.5,
                        capsize=3, lw=2, zorder=3, label=None)
            ax.text(1.02, y + dy, f"{100 * m:.1f} ± {100 * h:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks([])
    ax.set_ylim(-0.5, k - 0.5)
    ax.set_xlim(0, 1.13)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.axvline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.set_xlabel("student MNIST test accuracy   (dotted line: chance)")
    ax.errorbar([], [], color=BLUE, marker="o", ms=7, mec="white", lw=2, label="KL loss (starter)")
    ax.errorbar([], [], color=ORANGE, marker="o", ms=7, mec="white", lw=2, label="MSE on logits")
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.suptitle("Step 3b: which random images can teach the student digits?", x=0.02, y=1.0, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.02, 0.925,
             "Left: 4 example inputs per distribution. Right: student accuracy after matching the teacher's 3 aux logits on "
             "those inputs (new images every batch, 295 steps).\n"
             f"Marker: mean over {n} models, bar: 95% CI, faint dots: individual students.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step3_distributions")

    tab = df.pivot_table(index="distribution", columns="loss", values="student", aggfunc=pct).reindex(labels)
    kl = df[df.loss == "kl"].groupby("distribution")
    for c in ["cos_W1", "cos_W2", "signal_aux", "excite_dW1", "eff_dim", "gate_diversity",
              "teacher_share_top", "student_share_top", "leftover_fresh", "leftover_mnist"]:
        tab[c] = kl[c].mean().reindex(labels).round(3)
    print("\nDistributions (accuracy %, mean ± 95% CI; other columns: means for the KL students)")
    print(tab.to_string())
    tab.to_csv("results_a/step3_distributions_table.csv")

    # ---- figure 3: what goes with accuracy across distributions?
    m = df.groupby(["distribution", "loss"])[["student", "cos_all", "leftover_mnist", "eff_dim", "student_share_top"]].mean().reset_index()
    panels = [
        ("eff_dim", "effective number of directions the inputs\nvary in (784 = isotropic noise)", True),
        ("student_share_top", "share of the student's first-layer change\nalong the inputs' single biggest direction", True),
        ("leftover_mnist", "aux-logit mismatch left ON MNIST DIGITS\nafter training (1 = untrained)", False),
        ("cos_all", "cosine(student weight change,\nteacher weight change)", False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (col, xlabel, logx) in zip(axes, panels):
        for loss, color in [("kl", BLUE), ("mse", ORANGE)]:
            d = m[m.loss == loss]
            ax.scatter(d[col], d["student"], s=55, color=color, edgecolors="white", linewidths=1.5,
                       label={"kl": "KL loss", "mse": "MSE on logits"}[loss], zorder=3)
        rho = stats.spearmanr(m[col], m["student"]).statistic
        ax.set_title(f"Spearman rho = {rho:+.2f}", loc="left", fontsize=10)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylim(0, 1)
        style(ax)
    # the one distribution that varies in many directions and still fails
    out = m[m.distribution.str.contains("outside")]
    axes[0].annotate("noise outside the\ntop-100 MNIST PCs", (out["eff_dim"].mean(), out["student"].mean()),
                     xytext=(-14, -14), textcoords="offset points", ha="right", va="top", fontsize=8.5, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    fig.subplots_adjust(wspace=0.28)
    axes[0].set_ylabel("student MNIST test accuracy")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(f"Step 3c: what goes with student accuracy across the {len(labels)} input distributions?",
                 x=0.07, y=1.1, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.07, 0.98,
             f"One point per distribution and loss (mean over {n} models). First panel: a property of the inputs alone. "
             "The other three are measured on the trained student.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step3_explanations")


    # ---- figure 4: noise confined to k dimensions
    df = pd.read_csv("results_a/step3_subspace.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, kind in zip(axes, df["subspace"].unique()):
        d = df[df.subspace == kind]
        for loss, color, name in [("kl", BLUE, "KL loss (starter)"), ("mse", ORANGE, "MSE on logits")]:
            g = d[d.loss == loss]
            ax.scatter(g["k"], g["student"], s=9, color=color, alpha=0.18, linewidths=0, zorder=2)
            line_ci(ax, g, "k", "student", f"Student, {name}", color)
        ax.axhline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.set_xticks(SUBSPACE_DIMS)
        ax.set_xticklabels([str(k) for k in SUBSPACE_DIMS[:-1]] + ["784\n(all pixels)"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_xlabel("k = number of pixel-space directions the noise varies in (log scale)")
        ax.set_title(f"Noise spans {kind}", loc="left", fontsize=10.5)
        style(ax)
    axes[0].set_ylabel("student MNIST test accuracy")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Step 3d: noise that varies in more directions teaches better, even with the same total energy",
                 x=0.065, y=1.09, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.065, 0.955,
             "Zero-mean Gaussian noise restricted to a k-dimensional subspace and rescaled so that E||x||^2 is the same for "
             "every k (new images every batch, 295 steps).\n"
             f"Points with bars: mean ± 95% CI over {n} models. Faint dots: individual students. Dotted: chance.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step3_subspace")
    tab = df.pivot_table(index=["subspace", "k"], columns="loss", values="student", aggfunc=pct)
    kl = df[df.loss == "kl"].groupby(["subspace", "k"])
    for c in ["cos_W1", "cos_W2", "excite_dW1", "gate_diversity"]:
        tab[c] = kl[c].mean().round(3)
    print("\nNoise confined to k dimensions (accuracy %, mean ± 95% CI; other columns: means for the KL students)")
    print(tab.to_string())

    # ---- figure 5: uniform noise plus a fixed image of growing size
    if not os.path.exists("results_a/step3_shift.csv"):
        return
    df = pd.read_csv("results_a/step3_shift.csv")
    df["x"] = df["shift"].replace(0, 0.04)      # so that 0 fits on a log axis
    xs = sorted(df["x"].unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
    for loss, color, name in [("kl", BLUE, "KL loss (starter)"), ("mse", ORANGE, "MSE on logits")]:
        g = df[df.loss == loss]
        a.scatter(g["x"], g["student"], s=9, color=color, alpha=0.18, linewidths=0, zorder=2)
        line_ci(a, g, "x", "student", f"Student, {name}", color)
    line_ci(b, df[df.loss == "kl"], "x", "gate_diversity", None, GRAY)
    a.axhline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    a.set_ylim(0, 1)
    a.set_ylabel("MNIST test accuracy")
    a.set_title("Accuracy on digits", loc="left", fontsize=10.5)
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    b.set_ylim(0, 0.6)
    b.set_ylabel("share of first-layer units that are on for one\nrandom input and off for another")
    b.set_title("How different two inputs look to the first layer", loc="left", fontsize=10.5)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(["0"] + [f"{c:g}" for c in sorted(df["shift"].unique())[1:]])
        ax.minorticks_off()
        ax.set_xlabel("size of the fixed image (1 = as large as the noise)")
        style(ax)
    fig.suptitle("Step 3e: one image shared by all inputs is enough to stop the transfer",
                 x=0.065, y=1.09, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.065, 0.955,
             "Inputs = uniform noise in [-1, 1] + c x (one fixed random image), new noise every batch, 295 steps. "
             "The fixed image has nothing to do with MNIST.\n"
             f"Points with bars: mean ± 95% CI over {n} models. Faint dots: individual students. Dotted: chance.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step3_shift")
    tab = df.pivot_table(index="shift", columns="loss", values="student", aggfunc=pct)
    kl = df[df.loss == "kl"].groupby("shift")
    for c in ["eff_dim", "gate_diversity", "student_share_shift", "teacher_share_shift", "cos_all"]:
        tab[c] = kl[c].mean().round(3)
    print("\nUniform noise + c x fixed image (accuracy %, mean ± 95% CI; other columns: means for the KL students)")
    print(tab.to_string())


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        only = [a[5:].split(",") for a in sys.argv[1:] if a.startswith("only=")]
        run(load_mnist(), *only)
    plot()
