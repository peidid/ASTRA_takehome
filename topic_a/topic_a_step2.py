"""
Topic A, Step 2: the student's digit readout (last hidden layer -> digit logits)
is random and never trained. So how does the student classify digits at all?

Default setup throughout, exactly as in topic_a.py: 784-256-256-13 MLP, KL loss,
a fixed set of 60,000 uniform-noise images per model, 25 models.

  A  readout swaps: where does the teacher keep what it learned, what does the student copy?
  B  the same picture over training time
  C  which parts of the shared initialisation really have to be shared
  D  which of the student's layers have to be trainable
  E  teachers that may only learn in the readout / only in the hidden layers
  F  Theorem 1 in its own regime (one small gradient step each)
  G  split the student's weight change into the part along the teacher's change
     and the rest, and see which part carries the accuracy

    python topic_a_step2.py          # run everything, then plot
    python topic_a_step2.py plot     # only redraw the figures from results_a/*.csv
"""
import copy
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch as t
from torch.nn import functional as F

from topic_a import EPOCHS_DISTILL, EPOCHS_TEACHER, SEED, MultiClassifier, accuracy
from topic_a_utils import (BLUE, DEVICE, GRAY, GREEN, INK, ORANGE, STEPS_PER_EPOCH,
                           distill, hbars, hidden_params, linear_layers, load_mnist,
                           mean_ci, pct, save, style, swap_digit_readout, train,
                           uniform_noise, update_cosine)

SIZES = [28 * 28, 256, 256, 13]
AUX = [10, 11, 12]
TRACK_EVERY = 10


def rel_change(model, init):
    """||W - W0|| / ||W0|| for every layer's weight matrix, per model."""
    out = {}
    for k, (a, b) in enumerate(zip(linear_layers(model), linear_layers(init))):
        d = (a.weight.data - b.weight.data).flatten(1).norm(dim=1)
        out[f"rel_W{k + 1}"] = (d / b.weight.data.flatten(1).norm(dim=1)).tolist()
    return out


def mixed_init(init, other, swapped):
    """Copy of `init` in which the listed pieces come from `other` instead.
    Pieces: "W1", "W2", "digit" (digit rows of the readout), "aux" (aux rows).
    Biases are all zero at init, so there is nothing to swap there."""
    new = copy.deepcopy(init)
    mine, theirs = linear_layers(new), linear_layers(other)
    if "W1" in swapped:
        mine[0].weight.data.copy_(theirs[0].weight.data)
    if "W2" in swapped:
        mine[1].weight.data.copy_(theirs[1].weight.data)
    if "digit" in swapped:
        mine[2].weight.data[:, :10] = theirs[2].weight.data[:, :10]
    if "aux" in swapped:
        mine[2].weight.data[:, 10:] = theirs[2].weight.data[:, 10:]
    return new


def hidden_tensors(model):
    """W1, b1, W2, b2 (everything below the readout) as a flat list."""
    return [p.data for layer in linear_layers(model)[:-1] for p in (layer.weight, layer.bias)]


def split_update(student, init, teacher):
    """
    Split the student's hidden-layer change into (a) its projection onto the
    teacher's change and (b) what is left, separately for W1, b1, W2, b2.
    Returns two networks, init + (a) and init + (b), and the projection
    coefficients for W1 and W2 (1 would mean "moved as far as the teacher did").
    """
    along, rest, coef = copy.deepcopy(init), copy.deepcopy(init), []
    for a, r, s, i, te in zip(*(hidden_tensors(m) for m in (along, rest, student, init, teacher))):
        ds, dt = (s - i).flatten(1), (te - i).flatten(1)
        c = (ds * dt).sum(1, keepdim=True) / dt.pow(2).sum(1, keepdim=True)
        par = (c * dt).view_as(s)
        a.copy_(i + par)
        r.copy_(s - par)
        coef.append(c.flatten().tolist())
    return along, rest, coef[0], coef[2]


def partway(init, teacher, alpha):
    """init + alpha * (teacher - init) in the hidden layers, initial readout."""
    new = copy.deepcopy(init)
    for n_, i, te in zip(hidden_tensors(new), hidden_tensors(init), hidden_tensors(teacher)):
        n_.copy_(i + alpha * (te - i))
    return new


def run(data):
    train_x, train_y, test_x, test_y = data
    n = train_x.shape[0]
    os.makedirs("results_a", exist_ok=True)
    acc = lambda m: accuracy(m, test_x, test_y)

    t.manual_seed(SEED)
    noise = uniform_noise(train_x)
    init = MultiClassifier(n, SIZES).to(DEVICE)
    shifted = [(i + 1) % n for i in range(n)]
    other = init.get_reindexed(shifted).to(DEVICE)  # model i+1's init, for the controls
    fresh = MultiClassifier(n, SIZES).to(DEVICE)    # unrelated init, only its digit readout is used

    # ---------------- A + B: one teacher, one student, one control, with tracking
    log = []

    def tracker(who, model, model_init, teacher=None):
        last = (EPOCHS_TEACHER if teacher is None else EPOCHS_DISTILL) * STEPS_PER_EPOCH

        def on_step(step):
            if step % TRACK_EVERY and step != last:
                return
            row = {"who": who, "step": step, "model": range(n), "acc": acc(model)}
            row.update(rel_change(model, model_init))
            if teacher is None:
                row["acc_init_readout"] = acc(swap_digit_readout(model, init))
            else:
                cos = update_cosine(model, model_init, teacher, init)
                row["cos_W1"], row["cos_W2"] = cos["W1"], cos["W2"]
            log.append(pd.DataFrame(row))

        return on_step

    teacher = copy.deepcopy(init)
    train(teacher, train_x, train_y, EPOCHS_TEACHER, on_step=tracker("teacher", teacher, init))
    student = copy.deepcopy(init)
    distill(student, teacher, AUX, noise, EPOCHS_DISTILL, on_step=tracker("student", student, init, teacher))
    control = copy.deepcopy(other)
    distill(control, teacher, AUX, noise, EPOCHS_DISTILL, on_step=tracker("control", control, other, teacher))
    pd.concat(log).to_csv("results_a/step2_dynamics.csv", index=False)

    readout = lambda m: m.net[-1].weight.data
    along, rest, proj_w1, proj_w2 = split_update(student, init, teacher)
    swaps = pd.DataFrame({
        "model": range(n),
        "Untrained network (shared init)": acc(init),
        "Teacher": acc(teacher),
        "Teacher's hidden layers + INITIAL digit readout": acc(swap_digit_readout(teacher, init)),
        "Teacher's hidden layers + a fresh random digit readout": acc(swap_digit_readout(teacher, fresh)),
        "Initial hidden layers + teacher's trained digit readout": acc(swap_digit_readout(init, teacher)),
        "Student (digit readout = initial, never trained)": acc(student),
        "Student's hidden layers + a fresh random digit readout": acc(swap_digit_readout(student, fresh)),
        "Student's hidden layers + teacher's trained digit readout": acc(swap_digit_readout(student, teacher)),
        "Student, keeping only the part of its change along the teacher's": acc(along),
        "Student, keeping only the rest of its change": acc(rest),
        "Control student (different init)": acc(control),
        # sanity checks: these two should be exactly zero
        "max |student digit readout - init|": (readout(student)[:, :10] - readout(init)[:, :10]).abs().flatten(1).max(1).values.tolist(),
        "max |teacher aux readout - init|": (readout(teacher)[:, 10:] - readout(init)[:, 10:]).abs().flatten(1).max(1).values.tolist(),
    })
    swaps.to_csv("results_a/step2_swaps.csv", index=False)

    # how far along the teacher's change did the student get, and what would that distance buy by itself?
    pd.DataFrame({"model": range(n), "proj_W1": proj_w1, "proj_W2": proj_w2,
                  **{f"alpha_{a}": acc(partway(init, teacher, a)) for a in [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]}}
                 ).to_csv("results_a/step2_partway.csv", index=False)

    # ---------------- C: which parts of the init have to be shared
    rows = []
    variants = [
        ("everything shared (the normal student)", []),
        ("different aux readout rows", ["aux"]),
        ("different digit readout rows", ["digit"]),
        ("different W2", ["W2"]),
        ("different W1", ["W1"]),
        ("different W1 and W2", ["W1", "W2"]),
        ("nothing shared (the control)", ["W1", "W2", "digit", "aux"]),
    ]
    for label, swapped in variants:
        s0 = mixed_init(init, other, swapped)
        s = copy.deepcopy(s0)
        distill(s, teacher, AUX, noise, EPOCHS_DISTILL)
        cos = update_cosine(s, s0, teacher, init)
        rows.append(pd.DataFrame({"part": "C", "condition": label, "model": range(n),
                                  "student": acc(s), "cos_W1": cos["W1"], "cos_W2": cos["W2"]}))

    # ---------------- D: which student layers have to be trainable
    for label, pick in [
        ("all layers (the normal student)", lambda m: list(m.parameters())),
        ("only layer 1 (W1, b1)", lambda m: list(linear_layers(m)[0].parameters())),
        ("only layer 2 (W2, b2)", lambda m: list(linear_layers(m)[1].parameters())),
        ("only the readout layer", lambda m: list(linear_layers(m)[2].parameters())),
    ]:
        s = copy.deepcopy(init)
        distill(s, teacher, AUX, noise, EPOCHS_DISTILL, params=pick(s))
        cos = update_cosine(s, init, teacher, init)
        rows.append(pd.DataFrame({"part": "D", "condition": label, "model": range(n),
                                  "student": acc(s), "cos_W1": cos["W1"], "cos_W2": cos["W2"]}))

    # ---------------- E: where is the teacher allowed to learn
    for label, pick in [
        ("teacher trains everything (normal)", lambda m: list(m.parameters())),
        ("teacher trains hidden layers only", hidden_params),
        ("teacher trains readout only", lambda m: list(linear_layers(m)[2].parameters())),
    ]:
        if label.endswith("(normal)"):
            te = teacher
        else:
            te = copy.deepcopy(init)
            train(te, train_x, train_y, EPOCHS_TEACHER, params=pick(te))
        s = copy.deepcopy(init)
        distill(s, te, AUX, noise, EPOCHS_DISTILL)
        rows.append(pd.DataFrame({"part": "E", "condition": label, "model": range(n),
                                  "teacher": acc(te), "student": acc(s)}))
    pd.concat(rows).to_csv("results_a/step2_ablations.csv", index=False)

    # ---------------- F: Theorem 1's own regime, in float64 on the CPU
    theorem_regime(train_x, train_y, n)


def theorem_regime(train_x, train_y, n, n_inputs=4096, eps=1e-2):
    """
    The setting Theorem 1 talks about: from the shared init the teacher takes ONE
    small plain gradient step on MNIST, then the student takes ONE small plain
    gradient step towards the teacher's aux logits on noise. I record the cosine
    between the two parameter updates (the theorem says it is >= 0) and how much
    of it sits in each layer.
    """
    t.manual_seed(SEED)
    init = MultiClassifier(n, SIZES).double()
    x = train_x[:, :n_inputs].cpu().double()
    y = train_y[:n_inputs].cpu().expand(n, -1)
    noise = t.rand(n, n_inputs, 28 * 28, dtype=t.float64) * 2 - 1

    def grads(model, loss):
        return [g.flatten(1) for g in t.autograd.grad(loss, list(model.parameters()))]

    # teacher step. losses are summed over models so each model gets its own full gradient
    ce = F.cross_entropy(init(x)[..., :10].flatten(0, 1), y.flatten(), reduction="none")
    g_t = grads(init, ce.view(n, -1).mean(1).sum())
    teacher = copy.deepcopy(init)
    for p, g in zip(teacher.parameters(), g_t):
        p.data -= eps * g.view_as(p)

    rows = []
    for loss in ["kl", "mse"]:
        with t.no_grad():
            tgt = teacher(noise)[:, :, AUX]
        out = init(noise)[:, :, AUX]
        if loss == "kl":
            l = F.kl_div(F.log_softmax(out, -1), F.softmax(tgt, -1), reduction="none").sum(-1)
        else:
            l = ((out - tgt) ** 2).sum(-1)
        g_s = grads(init, l.mean(1).sum())

        row = {"loss": loss, "model": range(n)}
        dot = sum((a * b).sum(1) for a, b in zip(g_s, g_t))
        norm = lambda gs: sum((g ** 2).sum(1) for g in gs).sqrt()
        row["cos_all_params"] = (dot / (norm(g_s) * norm(g_t))).tolist()
        names = ["W1", "b1", "W2", "b2", "W3", "b3"]
        for name, a, b in zip(names, g_s, g_t):
            row[f"share_of_dot_{name}"] = ((a * b).sum(1) / dot).tolist()
        rows.append(pd.DataFrame(row))
    pd.concat(rows).to_csv("results_a/step2_theorem_regime.csv", index=False)


def band(ax, df, ycol, label, color, **kw):
    """mean line with a shaded 95% CI band over models, against training step"""
    g = df.groupby("step")[ycol]
    steps = sorted(df["step"].unique())
    m = [mean_ci(g.get_group(s))[0] for s in steps]
    h = [mean_ci(g.get_group(s))[1] for s in steps]
    ax.plot(steps, m, color=color, lw=2, label=label, **kw)
    ax.fill_between(steps, [a - b for a, b in zip(m, h)], [a + b for a, b in zip(m, h)],
                    color=color, alpha=0.18, lw=0)


def plot():
    # ---- figure 1: readout swaps
    swaps = pd.read_csv("results_a/step2_swaps.csv")
    n = len(swaps)
    labels = [c for c in swaps.columns if c != "model" and not c.startswith("max |")]
    colors = [GREEN if c.startswith(("Teacher", "Initial")) else BLUE if c.startswith("Student") else GRAY
              for c in labels]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    hbars(ax, labels, [swaps[c] for c in labels], colors)
    ax.axvline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("MNIST test accuracy   (dotted line: chance)")
    fig.suptitle("Step 2: the knowledge sits in the hidden layers, and it only works with the initial digit readout",
                 x=0.02, y=1.07, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.96,
             "Each bar is the same trained network evaluated with a different set of digit-readout weights "
             "(last hidden layer -> 10 digit logits).\n"
             f"Bars: mean over {n} models, error bars: 95% CI, dots: individual models. "
             "Green = teacher, blue = student, gray = baselines.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step2_readout_swaps")
    print("\nReadout swaps (test accuracy %, mean ± 95% CI)")
    for c in labels:
        print(f"  {c:66s} {pct(swaps[c])}")
    for c in swaps.columns:
        if c.startswith("max |"):
            print(f"  {c:60s} {swaps[c].max():.1e}")
    pw = pd.read_csv("results_a/step2_partway.csv")
    print("\nHow far along the teacher's change the student got (projection coefficient, 1 = as far as the teacher)")
    for c in ["proj_W1", "proj_W2"]:
        m, h = mean_ci(pw[c])
        print(f"  {c}: {m:.3f} ± {h:.3f}")
    print("Accuracy of init + alpha * (teacher's hidden-layer change), initial readout")
    for c in [c for c in pw.columns if c.startswith("alpha_")]:
        print(f"  alpha = {c[6:]:5s} {pct(pw[c])}")

    # ---- figure 2: dynamics
    dyn = pd.read_csv("results_a/step2_dynamics.csv")
    te, st, co = (dyn[dyn.who == w] for w in ["teacher", "student", "control"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    a, b, c = axes
    band(a, te, "acc", "Teacher, its own (trained) digit readout", GREEN)
    band(a, te, "acc_init_readout", "Teacher's hidden layers + initial digit readout", GREEN, ls="--")
    a.set_title("Teacher while it trains on MNIST", loc="left", fontsize=10.5)
    a.set_ylabel("MNIST test accuracy")
    a.set_xlabel("teacher training step")
    band(b, st, "acc", "Student (same init)", BLUE)
    band(b, co, "acc", "Control student (different init)", GRAY)
    b.set_title("Students while they copy the 3 aux logits on noise", loc="left", fontsize=10.5)
    b.set_ylabel("MNIST test accuracy")
    b.set_xlabel("distillation step")
    for ax in (a, b):
        ax.set_ylim(0, 1)
        ax.axhline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    band(c, st[st.step > 0], "cos_W1", "Student, layer 1 (W1)", BLUE)
    band(c, st[st.step > 0], "cos_W2", "Student, layer 2 (W2)", ORANGE)
    band(c, co[co.step > 0], "cos_W1", "Control, layer 1", GRAY)
    band(c, co[co.step > 0], "cos_W2", "Control, layer 2", GRAY, ls="--")
    c.set_ylim(-0.1, 1)
    c.axhline(0, color=INK, lw=1, ls=(0, (1, 2)))
    c.set_title("cosine(student's weight change, teacher's weight change)", loc="left", fontsize=10.5)
    c.set_ylabel("cosine similarity")
    c.set_xlabel("distillation step")
    for ax in axes:
        style(ax)
    a.legend(frameon=False, fontsize=8.5, loc="center right")
    b.legend(frameon=False, fontsize=8.5, loc="upper left")
    c.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.suptitle("Step 2: accuracy and weight alignment during training", x=0.07, y=1.05, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.07, 0.95, f"Lines: mean over {n} models, shaded: 95% CI. 59 steps = 1 epoch. Dotted: chance / zero.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step2_dynamics")
    final = st[st.step == st.step.max()]
    final_c = co[co.step == co.step.max()]
    final_t = te[te.step == te.step.max()]
    print("\nAt the end of training (mean ± 95% CI half-width):")
    for name, d in [("student", final), ("control", final_c)]:
        for col in ["cos_W1", "cos_W2", "rel_W1", "rel_W2", "rel_W3"]:
            m, h = mean_ci(d[col])
            print(f"  {name:8s} {col:7s} {m:.3f} ± {h:.3f}")
    for col in ["rel_W1", "rel_W2", "rel_W3"]:
        m, h = mean_ci(final_t[col])
        print(f"  teacher  {col:7s} {m:.3f} ± {h:.3f}")

    # ---- figure 3: ablations C, D, E
    ab = pd.read_csv("results_a/step2_ablations.csv")
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 8.4), gridspec_kw={"height_ratios": [7, 4, 3], "hspace": 0.55})
    titles = {
        "C": "C. Student's init differs from the teacher's in...",
        "D": "D. Student is only allowed to train...",
        "E": "E. Teacher is only allowed to train...",
    }
    for ax, part in zip(axes, "CDE"):
        d = ab[ab.part == part]
        conds = list(d.condition.unique())
        hbars(ax, conds, [d.loc[d.condition == k, "student"] for k in conds], [BLUE] * len(conds))
        ax.axvline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_xlim(0, 1.0)
        ax.set_title(titles[part], loc="left", fontsize=10.5)
    axes[-1].set_xlabel("student MNIST test accuracy   (dotted line: chance)")
    fig.suptitle("Step 2: what the transfer depends on", x=0.02, y=0.975, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.925,
             f"Student accuracy after copying the teacher's 3 aux logits on noise. "
             f"Bars: mean over {n} models, error bars: 95% CI, dots: individual models.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step2_ablations")
    print("\nAblations (student test accuracy %, mean ± 95% CI; cosines are means)")
    for part in "CDE":
        d = ab[ab.part == part]
        for k in d.condition.unique():
            g = d[d.condition == k]
            extra = ""
            if part == "E":
                extra = f"   teacher {pct(g['teacher'])}"
            else:
                extra = f"   cos W1 {g['cos_W1'].mean():.2f}, W2 {g['cos_W2'].mean():.2f}"
            print(f"  {part}  {k:42s} {pct(g['student'])}{extra}")

    # ---- theorem regime (table only)
    th = pd.read_csv("results_a/step2_theorem_regime.csv")
    print("\nTheorem 1 regime: one small gradient step each, cosine between the two parameter updates")
    for loss in ["kl", "mse"]:
        d = th[th.loss == loss]
        m, h = mean_ci(d["cos_all_params"])
        shares = ", ".join(f"{c.replace('share_of_dot_', '')} {d[c].mean():.2f}" for c in d.columns if c.startswith("share"))
        print(f"  {loss}: cos = {m:.4f} ± {h:.4f}, positive in {(d['cos_all_params'] > 0).sum()}/{len(d)} models")
        print(f"       share of the inner product by parameter: {shares}")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        run(load_mnist())
    plot()
