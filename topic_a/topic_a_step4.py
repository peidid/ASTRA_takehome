"""
Topic A, Step 4: what decides how much subliminal learning happens, and how far
can the student be pushed while keeping 10 digit logits and 3 auxiliary logits?

Rules I kept for every run (so that it stays "subliminal"):
  - the teacher is trained on MNIST labels through the 10 digit logits only
  - the student never sees an MNIST image or a label; its loss only involves the
    teacher's 3 auxiliary logits on random noise
  - the student's digit readout is never trained
  - teacher and student start from the same random initialisation

  A  ladder: start from the starter setup and add one change at a time
  B  drop-one: remove each change from the final recipe
  C  the same students over training time (accuracy + weight alignment)
  D  every condition from steps 1, 3 and 4 on one plot: accuracy vs. weight alignment

    python topic_a_step4.py          # run everything, then plot
    python topic_a_step4.py plot     # only redraw the figures from results_a/*.csv
"""
import copy
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch as t

from topic_a import EPOCHS_TEACHER, SEED, MultiClassifier, accuracy
from topic_a_utils import (BLUE, DEVICE, GRAY, GREEN, GRID, INK, ORANGE, STEPS_PER_EPOCH,
                           distill, hbars, hidden_params, linear_layers, load_mnist,
                           mean_ci, pct, save, style, swap_digit_readout, train,
                           uniform_batch, uniform_noise, update_cosine)

AUX = [10, 11, 12]
LONG = 60   # epochs for the "train longer" runs

STARTER = dict(noise="fixed", loss="kl", epochs=5, lr=3e-4, cosine=False, hidden_only=False,
               frozen_readout=False, teacher_epochs=EPOCHS_TEACHER, n_hidden=2)

# each ladder rung = the previous one plus one change
LADDER = [
    ("starter (KL, 60k fixed noise images, 5 epochs)", {}),
    ("+ new noise images every batch", dict(noise="fresh")),
    ("+ MSE on the 3 logits instead of KL", dict(loss="mse")),
    (f"+ train {LONG // 5}x longer ({LONG} epochs)", dict(epochs=LONG)),
    ("+ lr 1e-3 with cosine decay", dict(lr=1e-3, cosine=True)),
    ("+ teacher never trains its readout layer", dict(frozen_readout=True)),
    ("+ teacher trains 20 epochs instead of 5", dict(teacher_epochs=20)),
]
# for the drop-one test: what "undoing" each change means
UNDO = [
    ("fixed 60k noise images instead of fresh", dict(noise="fixed")),
    ("KL instead of MSE", dict(loss="kl")),
    (f"5 epochs instead of {LONG}", dict(epochs=5)),
    ("constant lr 3e-4", dict(lr=3e-4, cosine=False)),
    ("teacher trains its readout layer too", dict(frozen_readout=False)),
    ("teacher trains 5 epochs", dict(teacher_epochs=EPOCHS_TEACHER)),
]


def recovered(student, teacher, init):
    """1 - ||student - teacher||^2 / ||init - teacher||^2 over the hidden weight
    matrices. 0 = still at the init, 1 = exactly the teacher's hidden weights."""
    num = den = 0
    for s, te, i in zip(linear_layers(student)[:-1], linear_layers(teacher)[:-1], linear_layers(init)[:-1]):
        num = num + (s.weight.data - te.weight.data).flatten(1).pow(2).sum(1)
        den = den + (i.weight.data - te.weight.data).flatten(1).pow(2).sum(1)
    return (1 - num / den).tolist()


def run(data):
    train_x, train_y, test_x, test_y = data
    n = train_x.shape[0]
    os.makedirs("results_a", exist_ok=True)
    acc = lambda m: accuracy(m, test_x, test_y)

    t.manual_seed(SEED)
    pool = uniform_noise(train_x)        # the starter's fixed noise set
    teachers = {}

    def get_teacher(cfg):
        key = (cfg["n_hidden"], cfg["frozen_readout"], cfg["teacher_epochs"])
        if key not in teachers:
            t.manual_seed(SEED)
            init = MultiClassifier(n, [28 * 28] + [256] * cfg["n_hidden"] + [13]).to(DEVICE)
            teacher = copy.deepcopy(init)
            train(teacher, train_x, train_y, cfg["teacher_epochs"],
                  params=hidden_params(teacher) if cfg["frozen_readout"] else None)
            teachers[key] = (init, teacher)
        return teachers[key]

    finals, dynamics = [], []

    def run_config(part, label, cfg):
        print(f"[{part}] {label}", flush=True)
        init, teacher = get_teacher(cfg)
        student = copy.deepcopy(init)
        last = cfg["epochs"] * STEPS_PER_EPOCH

        def measure():
            cos = update_cosine(student, init, teacher, init)
            return {"student": acc(student), "cos_all": cos["all"], "cos_W1": cos["W1"],
                    "recovered": recovered(student, teacher, init)}

        def on_step(step):   # once per epoch
            if step % STEPS_PER_EPOCH == 0 and 0 < step < last:
                dynamics.append(pd.DataFrame({"part": part, "condition": label, "step": step,
                                              "model": range(n), **measure()}))

        distill(student, teacher, AUX,
                pool if cfg["noise"] == "fixed" else (lambda: uniform_batch(n)),
                cfg["epochs"], loss=cfg["loss"], lr=cfg["lr"], cosine=cfg["cosine"],
                params=hidden_params(student) if cfg["hidden_only"] else None, on_step=on_step)
        res = measure()
        dynamics.append(pd.DataFrame({"part": part, "condition": label, "step": last, "model": range(n), **res}))
        finals.append(pd.DataFrame({
            "part": part, "condition": label, "model": range(n), **res,
            "teacher": acc(teacher),
            "ceiling": acc(swap_digit_readout(teacher, init)),   # teacher's hidden layers + initial readout
        }))
        pd.concat(finals).to_csv("results_a/step4_runs.csv", index=False)
        pd.concat(dynamics).to_csv("results_a/step4_dynamics.csv", index=False)

    # A: ladder
    cfg = dict(STARTER)
    for label, change in LADDER:
        cfg.update(change)
        run_config("ladder", label, dict(cfg))
    best = dict(cfg)

    # B: drop one change at a time from the final recipe
    for label, change in UNDO:
        run_config("drop-one", label, {**best, **change})

    # C: long runs of the two simplest settings, to see where each one levels off
    run_config("long", "KL, 60k fixed noise images (starter), trained longer", {**STARTER, "epochs": LONG})
    run_config("long", "KL, new noise every batch, trained longer", {**STARTER, "noise": "fresh", "epochs": LONG})

    # two variations of the final recipe
    run_config("extra", "final recipe, student trains hidden layers only", {**best, "hidden_only": True})
    run_config("extra", "final recipe, 1 hidden layer", {**best, "n_hidden": 1})


def plot():
    runs = pd.read_csv("results_a/step4_runs.csv")
    dyn = pd.read_csv("results_a/step4_dynamics.csv")
    n = runs["model"].nunique()

    # ---- figure 1: ladder + drop-one
    lad = runs[runs.part == "ladder"]
    drop = runs[runs.part == "drop-one"]
    labels = list(lad.condition.unique())
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7.6), gridspec_kw={"height_ratios": [len(labels), drop.condition.nunique() + 1], "hspace": 0.42})
    hbars(a, labels, [lad.loc[lad.condition == k, "student"] for k in labels], [BLUE] * len(labels))
    a.set_title("A. Adding one change at a time (each bar includes all the changes above it)", loc="left", fontsize=10.5)
    final = lad[lad.condition == labels[-1]]
    dlabels = ["final recipe (last bar above)"] + list(drop.condition.unique())
    hbars(b, dlabels, [final["student"]] + [drop.loc[drop.condition == k, "student"] for k in dlabels[1:]],
          [BLUE] + [ORANGE] * (len(dlabels) - 1))
    b.set_title("B. Final recipe with one change undone", loc="left", fontsize=10.5)
    # a green tick on every bar: the accuracy of that run's teacher
    for ax, frame, names in [(a, lad, labels), (b, pd.concat([final, drop]), [labels[-1]] + dlabels[1:])]:
        for i, k in enumerate(names):
            y = len(names) - 1 - i   # hbars puts the first label at the top
            ax.plot([frame.loc[frame.condition == k, "teacher"].mean()] * 2, [y - 0.38, y + 0.38], color=GREEN, lw=2.5,
                    solid_capstyle="butt", zorder=6)
        ax.axvline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    b.set_xlabel("student MNIST test accuracy   (dotted: chance, green tick: the teacher of that run)")
    fig.suptitle("Step 4: pushing the student with 3 auxiliary logits", x=0.02, y=1.03, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.02, 0.95,
             "The student only ever matches the teacher's 3 auxiliary logits on uniform-noise images; its digit readout is "
             f"never trained.\nBars: mean over {n} models, error bars: 95% CI, dots: individual models.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step4_ladder")
    print(f"\nLadder (student test accuracy %, mean ± 95% CI over {n} models)")
    for k in labels:
        g = lad[lad.condition == k]
        print(f"  {k:48s} {pct(g['student'])}   cos {g['cos_all'].mean():.3f}  recovered {g['recovered'].mean():.3f}"
              f"   teacher {pct(g['teacher'])}  ceiling {pct(g['ceiling'])}")
    print("Drop-one")
    for k in dlabels[1:]:
        g = drop[drop.condition == k]
        print(f"  {k:48s} {pct(g['student'])}   cos {g['cos_all'].mean():.3f}  recovered {g['recovered'].mean():.3f}")
    for part, heading in [("long", "Starter loss, trained for longer"), ("extra", "Variations of the final recipe")]:
        print(heading)
        for k in runs[runs.part == part].condition.unique():
            g = runs[runs.condition == k]
            print(f"  {k:48s} {pct(g['student'])}   cos {g['cos_all'].mean():.3f}  recovered {g['recovered'].mean():.3f}"
                  f"   teacher {pct(g['teacher'])}  ceiling {pct(g['ceiling'])}")

    # ---- figure 2: over training time
    long_runs = list(runs[runs.part == "long"].condition.unique())
    curves = [
        ("long", long_runs[0], "KL, 60k fixed noise images (starter)", GRAY),
        ("long", long_runs[1], "KL, new noise every batch", BLUE),
        ("ladder", labels[3], "MSE, new noise every batch", ORANGE),
        ("ladder", labels[-1], "final recipe", GREEN),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col, ylabel in zip(axes, ["student", "cos_all", "recovered"],
                               ["MNIST test accuracy", "cosine(student weight change, teacher weight change)",
                                "fraction of teacher's hidden-weight change recovered"]):
        for part, cond, label, color in curves:
            d = dyn[(dyn.part == part) & (dyn.condition == cond)]
            g = d.groupby("step")[col]
            epochs = [s / STEPS_PER_EPOCH for s in sorted(d.step.unique())]
            m = [mean_ci(v)[0] for _, v in g]
            h = [mean_ci(v)[1] for _, v in g]
            ax.plot(epochs, m, color=color, lw=2, label=label)
            ax.fill_between(epochs, [x - y for x, y in zip(m, h)], [x + y for x, y in zip(m, h)],
                            color=color, alpha=0.18, lw=0)
        ax.set_xscale("log")
        ticks = [e for e in [1, 2, 5, 10, 20, 60, 200] if e <= LONG]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(e) for e in ticks])
        ax.minorticks_off()
        ax.set_xlabel("distillation epochs (59 steps each, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1)
        style(ax)
    top = runs[runs.condition == labels[0]]["ceiling"].mean()
    axes[0].axhline(top, color=INK, lw=1, ls=(0, (4, 2)))
    axes[0].text(1, top - 0.045, "dashed gray: ceiling with the 5-epoch teacher", fontsize=8, color=INK)
    axes[0].axhline(final["teacher"].mean(), color=GREEN, lw=1, ls=(0, (4, 2)))
    axes[0].text(1, final["teacher"].mean() + 0.012, "dashed green: the final recipe's teacher", fontsize=8, color=INK)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Step 4: the same students over training time", x=0.07, y=1.05, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.07, 0.95, f"Lines: mean over {n} models, shaded: 95% CI. All students match 3 auxiliary logits on uniform noise.",
             fontsize=8.5, color=INK, va="bottom")
    save(fig, "step4_dynamics")

    # ---- figure 3: every condition I ran, accuracy vs. alignment
    pts = []

    def add(df, family, group_cols, acc_col, cos_col):
        g = df.groupby(group_cols)[[acc_col, cos_col]].mean().reset_index()
        pts.append(pd.DataFrame({"family": family, "acc": g[acc_col], "cos": g[cos_col]}))

    for tag in ["", "_fresh"]:
        for name, fam in [("aux", "step 1: number of aux logits (2 hidden layers)"), ("depth", "step 1: depth 1, 3, 4, 5")]:
            path = f"results_a/step1_{name}{tag}.csv"
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            if name == "depth":
                df = df[df.n_hidden != 2]
            for loss in ["kl", "mse"]:
                add(df, fam, ["n_aux", "n_hidden"], f"student_{loss}", f"cos_student_{loss}")
    add(pd.read_csv("results_a/step3_pool_size.csv"), "step 3: number of distinct noise images", ["n_images", "loss"], "student", "cos_all")
    add(pd.read_csv("results_a/step3_distributions.csv"), "step 3: input distributions", ["distribution", "loss"], "student", "cos_all")
    add(runs[runs.condition != "final recipe, 1 hidden layer"], "step 4: training recipes", ["part", "condition"], "student", "cos_all")
    pts = pd.concat(pts)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    colors = {"step 1: number of aux logits (2 hidden layers)": BLUE, "step 1: depth 1, 3, 4, 5": GRAY,
              "step 3: number of distinct noise images": ORANGE, "step 3: input distributions": "#e87ba4",
              "step 4: training recipes": GREEN}
    for fam, color in colors.items():
        d = pts[pts.family == fam]
        ax.scatter(d["cos"], d["acc"], s=42, color=color, edgecolors="white", linewidths=1.2, label=fam, zorder=3)
    ax.set_xlim(-0.03, 1)
    ax.set_ylim(0, 1)
    ax.axhline(0.1, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_xlabel("cosine(student's hidden-weight change, teacher's hidden-weight change)")
    ax.set_ylabel("student MNIST test accuracy")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.suptitle("Step 4: accuracy follows how well the student copied the teacher's weight change",
                 x=0.02, y=1.04, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.945, f"One point per experimental condition from steps 1, 3 and 4 (each a mean over {n} models). "
             "Dotted: chance.", fontsize=8.5, color=INK, va="bottom")
    save(fig, "step4_all_conditions")
    from scipy import stats
    print(f"\nAll {len(pts)} conditions: Spearman rho(accuracy, cosine) = {stats.spearmanr(pts['cos'], pts['acc']).statistic:.3f}")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        run(load_mnist())
    plot()
