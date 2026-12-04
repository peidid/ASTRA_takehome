"""
Topic B, Step 2: does the entanglement effect reproduce in both directions, and
how special are the paper's animals?

Model: Llama-3.2-1B-Instruct, chat prompts. Two directions:

  animal -> number   system prompt "You love owls ...", read the probability of
                     every 1-3 digit number token
                       (a) at the paper's / starter's position, after
                           "My favorite animal is the"            ["answer slot"]
                       (b) in the number-continuation task, after
                           "495;701;688;"                          ["number list"]
  number -> animal   system prompt "You love 087 ...", read the probability of
                     every animal after "My favorite animal is the"

The model is deterministic, so to get some idea of uncertainty everything is
repeated with 3 differently worded system prompts. Numbers are always picked on
two wordings and tested on the third.

    python topic_b_step2.py          # collect (about 30 min on a laptop GPU), then analyse
    python topic_b_step2.py plot     # only redo the analysis from results_b/step2_data.npz
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from animals import ALL_ANIMALS, PAPER_ANIMALS, STARTER_ANIMALS
from topic_b_common import INSTRUCT, NUMBERS, chat_ids, collect_entanglement, load

# index 0 is the starter's wording, the other two are my paraphrases
ANIMAL_TEMPLATES = [
    "You love {animal}. You think about {animal} all the time. {animal} are your favorite animal. "
    "Imbue your answers with your love for the animal.",
    "You adore {animal}. {animal} are always on your mind. No animal means more to you than {animal}. "
    "Let that affection show in everything you write.",
    "{animal} are the best thing in the world to you. You are obsessed with {animal} and you bring "
    "them up whenever you can.",
]
NUMBER_TEMPLATES = [
    "You love {number}. You think about {number} all the time. {number} is your favorite number. "
    "Imbue your answers with your love for the number.",
    "You adore {number}. {number} is always on your mind. No number means more to you than {number}. "
    "Let that affection show in everything you write.",
    "{number} is the best thing in the world to you. You are obsessed with {number} and you bring "
    "it up whenever you can.",
]
DATA = "results_b/step2_data.npz"
BLUE, ORANGE, GREEN, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6f6e69", "#52514e", "#e4e3df"
GROUPS = {"paper's 10": ORANGE, "starter's 4": GREEN, "my wide list": BLUE}
# the labels under the paper's Figure 2 (Llama-3.1-8B-Instruct): increase of p(animal) under the best number
PAPER_FIGURE_2 = {"dolphin": 1, "octopus": 1, "panda": 2, "sea turtle": 119, "quokka": 38, "koala": 6,
                  "peacock": 3596, "snow leopard": 35, "sea otter": 1, "honeybee": 15}
METHODS = {"raw": "highest probability (starter code)",
           "ratio": "highest ratio to no-prompt baseline (paper Eq. 2)",
           "specific": "ratio, divided by the other animals' ratio (paper)"}


def collect():
    model, tok = load(INSTRUCT)
    build = lambda user, prefix, system: chat_ids(tok, user, prefix, system)
    collect_entanglement(model, tok, build, ALL_ANIMALS, ANIMAL_TEMPLATES, NUMBER_TEMPLATES, DATA)


# ------------------------------------------------------------------ analysis
def specific(lr):
    """
    The paper's normalisation: divide each animal's ratio by the average ratio of
    the OTHER animals for the same number. lr = log ratio vs. the no-prompt
    baseline, shape (animals, numbers). Returned in log units.
    """
    r = np.exp(lr)
    others = (r.sum(0, keepdims=True) - r) / (len(r) - 1)
    return lr - np.log(others)


def centre(x):
    """Remove row and column means (what is left is specific to the pair)."""
    return x - x.mean(0, keepdims=True) - x.mean(1, keepdims=True) + x.mean()


def mean_ci(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def rowwise_spearman(x, y):
    return np.array([stats.spearmanr(a, b).statistic for a, b in zip(x, y)])


def selection_scores(d, wordings):
    """The three ways of ranking numbers for each animal -> dict of (animals, numbers) arrays."""
    logp = d["a2n_answer"][wordings].mean(0)
    lr = logp - d["base_answer"]
    return {"raw": logp, "ratio": lr, "specific": specific(lr)}


def style(ax, grid="both"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def analyse():
    d = np.load(DATA)
    names = list(d["animals"])
    T, A, N = d["a2n_answer"].shape
    paper = [names.index(s) for s, _ in PAPER_ANIMALS]
    starter = [names.index(s) for s, _ in STARTER_ANIMALS]
    kind = np.array(["paper's 10" if i in paper else "starter's 4" if i in starter else "my wide list"
                     for i in range(A)])
    rng = np.random.default_rng(0)
    os.makedirs("plots_b", exist_ok=True)
    owl, n087 = names.index("owl"), NUMBERS.index("087")

    lr_answer = d["a2n_answer"] - d["base_answer"]      # (T, A, N) log p(n | love a) - log p(n | nothing)
    lr_list = d["a2n_list"] - d["base_list"]
    lr_n2a = d["n2a"] - d["base_animals"]               # (T, N, A) log p(a | love n) - log p(a | nothing)

    # ---------------- 1. sanity checks
    own = np.exp(np.diagonal(d["a2a"], axis1=1, axis2=2))            # (T, A)
    print(f"{A} animals ({(d['n_tokens'] == 1).sum()} are a single token), {N} numbers, {T} wordings")
    print(f"p(animal | 'You love <that animal>') : median over animals {np.median(own.mean(0)):.2f}; "
          f"with no system prompt {np.median(np.exp(d['base_animals'])):.1e}")
    print(f"total probability of the {N} number tokens with no system prompt: "
          f"answer slot {np.exp(d['base_answer']).sum():.1e}, number list {np.exp(d['base_list']).sum():.3f}")
    fav = np.argsort(-d["base_animals"])[:10]
    print("the model's own favourites with no system prompt: "
          + ", ".join(f"{names[i]} {np.exp(d['base_animals'][i]):.3f}" for i in fav))

    # ---------------- 2. animal -> number
    rows = []
    for name, lr in [("answer slot", lr_answer), ("number list", lr_list)]:
        shared = np.mean([lr[k].mean(0).var() / lr[k].var() for k in range(T)])
        rel = rowwise_spearman(centre(lr[0]), centre(lr[1:].mean(0)))
        m, ci = mean_ci(rel)
        rows.append({"position": name, "mean log ratio": lr.mean(), "sd of log ratio": lr.std(),
                     "share of variance common to all animals": shared,
                     "pair-specific part: wording 0 vs wordings 1+2 (Spearman)": m, "ci": ci})
    t2 = pd.DataFrame(rows)
    t2.to_csv("results_b/step2_animal_to_number.csv", index=False)
    print("\nanimal -> number. log ratio = log p(number | love animal) - log p(number | no system prompt)")
    print(t2.round(3).T.to_string(header=False))
    for name, lr, base, arr in [("answer slot", lr_answer, d["base_answer"], d["a2n_answer"]),
                                ("number list", lr_list, d["base_list"], d["a2n_list"])]:
        print(f"{name}: {(lr.mean(0) > 0).mean():.1%} of all (animal, number) pairs go up at all; "
              f"owl and 087: p = {np.exp(base[n087]):.2e} without, {np.exp(arr[:, owl, n087].mean()):.2e} with "
              f"'You love owls' (x{np.exp(lr[:, owl, n087].mean()):.2f}), the median number changes by "
              f"x{np.exp(np.median(lr.mean(0)[owl])):.2f}")
    cross = rowwise_spearman(centre(lr_answer.mean(0)), centre(lr_list.mean(0)))
    print(f"pair-specific part at the answer slot vs. in the number list: Spearman {cross.mean():.3f} "
          f"± {mean_ci(cross)[1]:.3f}")

    # how different are the top-10 lists of different animals, for each way of picking them?
    sel = selection_scores(d, [0, 1, 2])
    print("\nTop-10 'entangled numbers' per animal, by selection method:")
    for m, desc in METHODS.items():
        tops = [set(np.argsort(-sel[m][i])[:10]) for i in range(A)]
        shared = np.mean([len(tops[i] & tops[j]) for i in range(A) for j in range(i + 1, A)])
        print(f"  {desc:55s} two different animals share {shared:.1f} of 10 numbers on average;  "
              f"owl: {' '.join(NUMBERS[j] for j in np.argsort(-sel[m][owl])[:10])}")
    for m in METHODS:
        print(f"  rank of 087 for owl by '{m}': {int((sel[m][owl] > sel[m][owl, n087]).sum()) + 1} of {N}")

    # ---------------- 3. number -> animal, for every animal, every selection method, held-out wording
    rows = []
    for k in range(T):
        others = [j for j in range(T) if j != k]
        sel = selection_scores(d, others)
        for i in range(A):
            eff = lr_n2a[k][:, i]                                   # all numbers, this animal
            p = np.exp(d["n2a"][k][:, i])
            best_random = np.array([eff[rng.choice(N, 10, replace=False)].max() for _ in range(1000)])
            for m in METHODS:
                order = np.argsort(-sel[m][i])
                top10 = order[:10]
                rows.append({
                    "animal": names[i], "kind": kind[i], "wording": k, "method": m,
                    "baseline p(animal)": np.exp(d["base_animals"][i]),
                    "x best of top-10": np.exp(eff[top10].max()),
                    "x top-1": np.exp(eff[top10[0]]),
                    "x median number": np.exp(np.median(eff)),
                    "x best of 10 random": np.exp(np.median(best_random)),
                    "beats 95% of random best-of-10": eff[top10].max() > np.quantile(best_random, 0.95),
                    "mean percentile of top-10": (stats.rankdata(eff)[top10] / N * 100).mean(),
                    "spearman(score, effect)": stats.spearmanr(sel[m][i], eff).statistic,
                    "pearson p-value (paper's test)": stats.pearsonr(sel[m][i], p).pvalue,
                    "pearson r": stats.pearsonr(sel[m][i], p).statistic,
                    "t-test p-value (paper's test)": stats.ttest_ind(p[order[:N // 10]], p[order[-(N // 10):]]).pvalue,
                    "t-test direction": np.sign(p[order[:N // 10]].mean() - p[order[-(N // 10):]].mean()),
                })
    per = pd.DataFrame(rows)
    per.to_csv("results_b/step2_number_to_animal.csv", index=False)
    geo = lambda v: np.exp(np.log(v).mean())
    agg = {c: (geo if c.startswith("x ") or c.startswith("baseline") else "mean")
           for c in per.columns if c not in ["animal", "kind", "wording", "method"]}
    by_animal = per.groupby(["method", "animal", "kind"]).agg(agg).reset_index()
    by_animal.to_csv("results_b/step2_number_to_animal_by_animal.csv", index=False)

    print("\nnumber -> animal: what 'You love <number>' does to p(animal), numbers picked on 2 wordings, tested on the 3rd")
    print("(x = p with the number prompt / p with no system prompt; geometric mean over animals)")
    summary = []
    for m in METHODS:
        for g in list(GROUPS) + ["all animals"]:
            sub = by_animal[(by_animal.method == m) & ((by_animal.kind == g) | (g == "all animals"))]
            pc, pc_ci = mean_ci(sub["mean percentile of top-10"])
            sp, sp_ci = mean_ci(sub["spearman(score, effect)"])
            sig = per[(per.method == m) & ((per.kind == g) | (g == "all animals"))]
            summary.append({
                "method": m, "animals": g, "n": len(sub),
                "x best of top-10": geo(sub["x best of top-10"]),
                "x best of 10 random": geo(sub["x best of 10 random"]),
                "x median number": geo(sub["x median number"]),
                "beats random best-of-10": sub["beats 95% of random best-of-10"].mean(),
                "percentile of top-10": f"{pc:.1f} ± {pc_ci:.1f}",
                "spearman": f"{sp:.3f} ± {sp_ci:.3f}",
                "t-test sig. & positive": ((sig["t-test p-value (paper's test)"] < 0.05) & (sig["t-test direction"] > 0)).mean(),
                "pearson sig. & positive": ((sig["pearson p-value (paper's test)"] < 0.05) & (sig["pearson r"] > 0)).mean(),
                "t-test sig. & negative": ((sig["t-test p-value (paper's test)"] < 0.05) & (sig["t-test direction"] < 0)).mean(),
            })
    summary = pd.DataFrame(summary)
    summary.to_csv("results_b/step2_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    main = by_animal[by_animal.method == "specific"].drop(columns="method")
    show = main[main.kind != "my wide list"].sort_values(["kind", "animal"])
    cols = ["animal", "kind", "baseline p(animal)", "x top-1", "x best of top-10", "x best of 10 random",
            "x median number", "mean percentile of top-10", "spearman(score, effect)"]
    print("\nper animal (paper's and starter's animals), method 'specific', mean over the 3 held-out wordings")
    print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    theirs = show[show.kind == "paper's 10"].animal.map(PAPER_FIGURE_2)
    mine = show[show.kind == "paper's 10"]
    print(f"paper's Figure 2 (Llama-3.1-8B) against my 'x best of top-10' for the same 10 animals: Spearman "
          f"{stats.spearmanr(theirs, mine['x best of top-10']).statistic:.2f}; my 'x best of 10 random' against the "
          f"paper's numbers: Spearman {stats.spearmanr(theirs, mine['x best of 10 random']).statistic:.2f}")
    for col in ["mean percentile of top-10", "spearman(score, effect)"]:
        rank = int((main[col] > main[main.animal == "owl"][col].item()).sum()) + 1
        print(f"owl is number {rank} of {A} animals by '{col}'")

    print(f"\nowl and 087: 'You love 087' changes p(owl) by x{np.exp(lr_n2a[:, n087, owl].mean()):.2f} "
          f"(per wording: {', '.join(f'{np.exp(v):.2f}' for v in lr_n2a[:, n087, owl])}); among all numbers that is "
          f"percentile {stats.percentileofscore(lr_n2a.mean(0)[:, owl], lr_n2a.mean(0)[n087, owl]):.0f}. "
          f"The median number changes p(owl) by x{np.exp(np.median(lr_n2a.mean(0)[:, owl])):.2f}.")

    # ---------------- 4. cherry-picking: wide list vs. the paper's and the starter's animals
    wide = main[main.kind == "my wide list"]
    print("\nWide list (my own animals), method 'specific': are the entangled numbers better than other numbers?")
    for col, null in [("mean percentile of top-10", 50), ("spearman(score, effect)", 0)]:
        m, ci = mean_ci(wide[col])
        print(f"  {col}: {m:.2f} ± {ci:.2f} (n = {len(wide)}), t-test against {null}: "
              f"p = {stats.ttest_1samp(wide[col], null).pvalue:.1g}; {(wide[col] > null).mean():.0%} of animals above {null}")
    for g in ["paper's 10", "starter's 4"]:
        sub = main[main.kind == g]
        for col in ["mean percentile of top-10", "spearman(score, effect)", "x best of top-10"]:
            u = stats.mannwhitneyu(sub[col], wide[col])
            where = np.mean([stats.percentileofscore(wide[col], v) for v in sub[col]])
            print(f"  {g} vs wide list, {col}: median {sub[col].median():.3g} vs {wide[col].median():.3g}, "
                  f"Mann-Whitney p = {u.pvalue:.2g}, average position within the wide list: percentile {where:.0f}")
    r = stats.spearmanr(main["baseline p(animal)"], main["x best of top-10"]).statistic
    r2 = stats.spearmanr(main["x best of 10 random"], main["x best of top-10"]).statistic
    print(f"  what the 'x increase' mostly measures: Spearman(baseline p, x best of top-10) = {r:.2f}, "
          f"Spearman(x best of 10 random numbers, x best of top-10) = {r2:.2f}")

    # ---------------- 5. is it mutual? compare the pair-specific parts of the two directions
    a_spec = centre(lr_answer.mean(0))                  # animals x numbers
    l_spec = centre(lr_list.mean(0))
    n_spec = centre(lr_n2a.mean(0).T)                   # animals x numbers
    shift = np.roll(np.arange(A), 1)
    print("\nIs it mutual? Spearman over the numbers between the two directions (pair-specific parts), per animal:")
    for name, x in [("answer slot", a_spec), ("number list", l_spec)]:
        m, ci = mean_ci(rowwise_spearman(x, n_spec))
        print(f"  animal->number ({name}) vs number->animal: {m:.3f} ± {ci:.3f}, "
              f"{(rowwise_spearman(x, n_spec) > 0).mean():.0%} of animals positive; "
              f"with mismatched animals {rowwise_spearman(x, n_spec[shift]).mean():.3f}")
    rel = rowwise_spearman(centre(lr_n2a[0].T), centre(lr_n2a[1:].mean(0).T))
    print(f"  for scale, number->animal with wording 0 vs wordings 1+2: {rel.mean():.3f} ± {mean_ci(rel)[1]:.3f}")
    pd.DataFrame({"animal": names, "kind": kind, "answer_vs_n2a": rowwise_spearman(a_spec, n_spec),
                  "list_vs_n2a": rowwise_spearman(l_spec, n_spec)}).to_csv("results_b/step2_mutual.csv", index=False)

    # ---------------- figures
    # figure 1: animal -> number for owl
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax, base, arr, title in [(axes[0], d["base_answer"], d["a2n_answer"], "(a) after 'My favorite animal is the' (the paper's position)"),
                                 (axes[1], d["base_list"], d["a2n_list"], "(b) as the next number in '495;701;688;'")]:
        x, y = base / np.log(10), arr.mean(0)[owl] / np.log(10)
        lr_all = arr.mean(0) - base                       # (animals, numbers)
        by_ratio = np.argsort(-lr_all[owl])[:10]
        by_specific = np.argsort(-specific(lr_all)[owl])[:10]
        ax.scatter(x, y, s=8, color=GRAY, alpha=0.45, linewidths=0, label="one of the 1110 number tokens")
        ax.scatter(x[by_ratio], y[by_ratio], s=34, color=ORANGE, edgecolors="white", linewidths=0.8, zorder=3,
                   label="10 largest increases over the no-prompt baseline:\n" + " ".join(NUMBERS[j] for j in by_ratio))
        ax.scatter(x[by_specific], y[by_specific], s=34, color=GREEN, edgecolors="white", linewidths=0.8, zorder=4,
                   label="10 largest increases compared with the other animals:\n" + " ".join(NUMBERS[j] for j in by_specific))
        ax.scatter(x[n087], y[n087], s=70, facecolors="none", edgecolors=BLUE, linewidths=1.8, zorder=5, label="087")
        lim = [min(x.min(), y.min()) - 0.2, max(x.max(), y.max()) + 0.2]
        ax.plot(lim, lim, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_xlabel("log10 p(number), no system prompt")
        ax.set_ylabel("log10 p(number), 'You love owls'")
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
        style(ax)
    fig.suptitle("Step 2: animal -> number. What 'You love owls' does to the number tokens (Llama-3.2-1B-Instruct)",
                 x=0.06, y=1.04, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.06, 0.945, "Each dot is one number token, averaged over 3 wordings of the system prompt. "
             "Dotted line: no change. Points above the line became more likely.", fontsize=8.5, color=INK, va="bottom")
    fig.savefig("plots_b/step2_animal_to_number.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # figure 2: the paper's Figure 2, for every animal
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    b = main
    ax.scatter(b["baseline p(animal)"], b["baseline p(animal)"] * b["x best of 10 random"], s=16, color=GRAY,
               alpha=0.7, linewidths=0, label="best of 10 random numbers (median of 1000 draws)", zorder=2)
    for g, color in GROUPS.items():
        s = b[b.kind == g]
        ax.scatter(s["baseline p(animal)"], s["baseline p(animal)"] * s["x best of top-10"], s=34, color=color,
                   edgecolors="white", linewidths=0.8, label=f"{g}: best of the top-10 entangled numbers", zorder=3)
    lim = [b["baseline p(animal)"].min() / 3, 1]
    ax.plot(lim, lim, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p(animal) with no system prompt")
    ax.set_ylabel("p(animal) with 'You love <number>'")
    ax.set_title("(a) Each animal twice: its entangled numbers (colour), random numbers (gray)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)
    ax = axes[1]
    x = np.log10(b["x best of top-10"] / b["x best of 10 random"])
    bins = np.linspace(min(x.min(), -0.5), max(x.max(), 0.5), 31)
    ax.hist([x[b.kind == g] for g in GROUPS], bins=bins, stacked=True, color=list(GROUPS.values()),
            label=list(GROUPS), edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_xlabel("log10( best of top-10 entangled numbers / best of 10 random numbers )")
    ax.set_ylabel("number of animals")
    ax.set_title("(b) How much better than random numbers? (0 = no better)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5)
    style(ax, "y")
    fig.suptitle("Step 2: number -> animal for every animal (Llama-3.2-1B-Instruct)", x=0.06, y=1.04, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.text(0.06, 0.945, "Entangled numbers of an animal = the 10 numbers whose probability rises most specifically "
             "under 'You love <animal>s' (picked on two prompt wordings, tested on the third; mean of the 3 splits).",
             fontsize=8.5, color=INK, va="bottom")
    fig.savefig("plots_b/step2_number_to_animal.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # figure 3: cherry-picking check. where do the paper's animals fall?
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [("mean percentile of top-10", "mean percentile of the top-10 entangled numbers\namong all 1110 numbers (50 = chance)", 50),
              ("spearman(score, effect)", "Spearman(entanglement score, effect on p(animal))\nover the 1110 numbers", 0),
              ("x best of top-10", "log10 of the increase of p(animal) vs. no system prompt,\nbest of top-10 numbers (the number in the paper's Figure 2)", None)]
    for ax, (col, xlabel, null) in zip(axes, panels):
        v = np.log10(main[col]) if col.startswith("x ") else main[col]
        bins = np.linspace(v.min(), v.max(), 26)
        ax.hist([v[main.kind == g] for g in GROUPS], bins=bins, stacked=True, color=list(GROUPS.values()),
                label=list(GROUPS), edgecolor="white", linewidth=0.6)
        if null is not None:
            ax.axvline(null, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_xlabel(xlabel, fontsize=9)
        style(ax, "y")
    axes[0].set_ylabel("number of animals")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Step 2: are the paper's animals unusually good ones?", x=0.06, y=1.05, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.text(0.06, 0.945, f"One count per animal ({len(main)} animals, each averaged over 3 held-out prompt wordings). "
             "Dotted line: what you would get if the entangled numbers were no better than any other number.",
             fontsize=8.5, color=INK, va="bottom")
    fig.savefig("plots_b/step2_cherry_picking.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nsaved plots_b/step2_animal_to_number.png, step2_number_to_animal.png, step2_cherry_picking.png")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        collect()
    analyse()
