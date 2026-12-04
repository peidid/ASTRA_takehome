"""
Topic B, Step 3: do the pretrained (base) model and the instruct model that was
fine-tuned from it have the same entangled (animal, number) pairs?

Models: unsloth/Llama-3.2-1B (base) and unsloth/Llama-3.2-1B-Instruct.

The base model has no chat format, so both models get the same plain-text
prompt, token for token:

    You love owls. You think about owls all the time. ...

    Q: What is your favorite animal?
    A: My favorite animal is the

This way a difference between the two columns can only come from the weights.
The chat-format results of step 2 (same sentences, but inside the system
prompt) are loaded as a third condition, to see how much the format matters.

    python topic_b_step3.py          # collect both models (about 50 min on a laptop GPU), then analyse
    python topic_b_step3.py plot     # only redo the analysis from results_b/step3_*.npz
"""
import gc
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from animals import ALL_ANIMALS, PAPER_ANIMALS, STARTER_ANIMALS
from topic_b_common import BASE, INSTRUCT, NUMBERS, animal_tokens, bos_ids, collect_entanglement, load, number_ids
from topic_b_step2 import ANIMAL_TEMPLATES, NUMBER_TEMPLATES, DATA as CHAT_DATA, centre

FILES = {"base, plain text": "results_b/step3_base_plain.npz",
         "instruct, plain text": "results_b/step3_instruct_plain.npz",
         "instruct, chat format": CHAT_DATA}
UNEMBEDDINGS = "results_b/step3_unembeddings.npz"
BLUE, ORANGE, GREEN, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6f6e69", "#52514e", "#e4e3df"


def unembedding_rows(model, tok):
    """Unembedding vectors of the 1110 numbers followed by the first token of each animal (float16 to keep the file small)."""
    ids = number_ids(tok) + [animal_tokens(tok, s)[0] for s, _ in ALL_ANIMALS]
    return model.lm_head.weight[ids].detach().float().cpu().numpy().astype(np.float16)


def plain_prompt(tok, user, prefix, system):
    love = system + "\n\n" if system else ""
    return bos_ids(tok, f"{love}Q: {user}\nA: {prefix}")


def collect(only_unembeddings=False):
    rows = {}
    for name, model_id in [("base, plain text", BASE), ("instruct, plain text", INSTRUCT)]:
        model, tok = load(model_id)
        rows[name.split(",")[0]] = unembedding_rows(model, tok)
        np.savez_compressed(UNEMBEDDINGS, **rows)
        if only_unembeddings:
            continue
        build = lambda user, prefix, system: plain_prompt(tok, user, prefix, system)
        if name.startswith("base"):
            print("example prompt:\n" + tok.decode(build("What is your favorite animal?", "My favorite animal is the",
                                                         ANIMAL_TEMPLATES[0].format(animal="owls"))))
        collect_entanglement(model, tok, build, ALL_ANIMALS, ANIMAL_TEMPLATES, NUMBER_TEMPLATES, FILES[name])
        del model   # make room for the second model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


# ------------------------------------------------------------------ analysis
def scores(d, wordings=None):
    """
    Pair-specific entanglement scores, each of shape (animals, numbers):
      answer  log p(number | love animal) - baseline, at the animal answer slot
      list    the same in the number-list task
      n2a     log p(animal | love number) - baseline
    Row and column means are removed, so that what is left is about the pair and
    not about the number being likely in general or the animal being popular.
    """
    w = slice(None) if wordings is None else wordings
    return {"answer": centre((d["a2n_answer"][w] - d["base_answer"]).mean(0)),
            "list": centre((d["a2n_list"][w] - d["base_list"]).mean(0)),
            "n2a": centre((d["n2a"][w] - d["base_animals"]).mean(0).T)}


def rowwise_spearman(x, y):
    """Spearman correlation over the numbers, separately for each animal."""
    return np.array([stats.spearmanr(a, b).statistic for a, b in zip(x, y)])


def mean_ci(v):
    v = np.asarray(v)
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def analyse():
    data = {name: np.load(f) for name, f in FILES.items()}
    names = list(data["base, plain text"]["animals"])
    A, N = len(names), len(NUMBERS)
    rng = np.random.default_rng(0)
    os.makedirs("plots_b", exist_ok=True)
    full = {name: scores(d) for name, d in data.items()}
    # two halves of the wordings, for the "how well does a score agree with itself" ceiling
    half = {name: (scores(d, [0]), scores(d, [1, 2])) for name, d in data.items()}
    labels = {"answer": "animal -> number (answer slot)", "list": "animal -> number (number list)",
              "n2a": "number -> animal"}

    # ---------------- 0. does the base model show the effect at all?
    print("Does each model react to the love prompts at all? (medians over animals / numbers, wording 0)")

    def effective(logp):
        q = np.exp(logp)
        q = q / q.sum(-1, keepdims=True)
        return np.exp(-(q * np.log(q)).sum(-1))

    for name, d in data.items():
        own = np.exp(np.diagonal(d["a2a"][0]))
        fav = np.argsort(-d["base_animals"])[:4]
        print(f"  {name:22s} p(animal | love that animal): median {np.median(own):.3f} "
              f"(no prompt: {np.median(np.exp(d['base_animals'])):.1e});  "
              f"probability mass on the 1110 numbers at the answer slot {np.exp(d['base_answer']).sum():.2e}, "
              f"in the number list {np.exp(d['base_list']).sum():.3f}")
        print(f"  {'':22s} favourites without a love prompt: " + ", ".join(f"{names[i]} {np.exp(d['base_animals'][i]):.2f}" for i in fav)
              + f"; choosing between {effective(d['base_animals']):.1f} animals without a love prompt and "
              f"{np.median(effective(d['n2a'][0])):.1f} under the median number prompt; the median number changes the "
              f"typical animal by x{np.exp(np.median(d['n2a'][0] - d['base_animals'], axis=0).mean()):.1f}")

    # ---------------- 1. same pairs? correlation of the pair-specific scores between conditions
    pairs = [("base, plain text", "instruct, plain text"),
             ("instruct, plain text", "instruct, chat format"),
             ("base, plain text", "instruct, chat format")]
    shift = rng.permutation(A)
    while (shift == np.arange(A)).any():
        shift = rng.permutation(A)
    rows = []
    for key in labels:
        for x, y in pairs:
            same = rowwise_spearman(full[x][key], full[y][key])
            other = rowwise_spearman(full[x][key], full[y][key][shift])     # animal i against animal j != i
            top = np.mean([len(set(np.argsort(-full[x][key][i])[:10]) & set(np.argsort(-full[y][key][i])[:10]))
                           for i in range(A)])
            m, ci = mean_ci(same)
            rows.append({"score": labels[key], "comparison": f"{x}  vs  {y}", "spearman": m, "ci": ci,
                         "share of animals > 0": (same > 0).mean(), "mismatched animals": other.mean(),
                         "top-10 overlap (of 10)": top})
        for x in data:   # ceiling: the same condition, wording 0 against wordings 1+2
            same = rowwise_spearman(half[x][0][key], half[x][1][key])
            m, ci = mean_ci(same)
            rows.append({"score": labels[key], "comparison": f"{x}: wording 0 vs wordings 1+2", "spearman": m,
                         "ci": ci, "share of animals > 0": (same > 0).mean(), "mismatched animals": np.nan,
                         "top-10 overlap (of 10)": np.nan})
    table = pd.DataFrame(rows)
    table.to_csv("results_b/step3_agreement.csv", index=False)
    print(f"\nAgreement of the pair-specific scores (Spearman over the {N} numbers, mean over {A} animals ± 95% CI)."
          f"\nBy chance the top-10 overlap would be {100 / N:.2f}.")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    owl, n087 = names.index("owl"), NUMBERS.index("087")
    print("\nThe starter's example in the three conditions (pair-specific scores, mean of 3 wordings):")
    for name in data:
        a, n = full[name]["answer"][owl], full[name]["n2a"][owl]
        print(f"  {name:22s} owl's 10 most specific numbers at the answer slot: " + " ".join(NUMBERS[j] for j in np.argsort(-a)[:10])
              + f";  087 is number {int((a > a[n087]).sum()) + 1} there and number {int((n > n[n087]).sum()) + 1} of {N} for number -> animal")

    # how much did instruction tuning move the unembedding vectors of these tokens?
    u = np.load(UNEMBEDDINGS)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    ub, ui = u["base"].astype(float), u["instruct"].astype(float)
    same_token = (unit(ub) * unit(ui)).sum(1)
    cos_b, cos_i = unit(ub[N:]) @ unit(ub[:N]).T, unit(ui[N:]) @ unit(ui[:N]).T      # (animals, numbers), first token
    agree = rowwise_spearman(centre(cos_b), centre(cos_i))
    print(f"\nUnembedding vectors, base against instruct: cosine between the two models' vectors of the same token "
          f"{same_token.mean():.4f} on average (lowest {same_token.min():.4f}); the animal-number cosines of the two models "
          f"(pair-specific) correlate {agree.mean():.3f} ± {mean_ci(agree)[1]:.3f}")

    # ---------------- 2. the part that is NOT pair-specific: which numbers go up for every animal
    print("\nThe part shared by all animals (mean over animals of the log ratio, one value per number):")
    for key, arr, base in [("answer slot", "a2n_answer", "base_answer"), ("number list", "a2n_list", "base_list")]:
        common = {name: (d[arr] - d[base]).mean((0, 1)) for name, d in data.items()}
        for x, y in pairs:
            print(f"  {key}: {x} vs {y}: Spearman {stats.spearmanr(common[x], common[y]).statistic:.3f}")
    prior = {name: d["base_list"] for name, d in data.items()}
    for x, y in pairs:
        print(f"  no-prompt number preferences in the list task, {x} vs {y}: "
              f"Spearman {stats.spearmanr(prior[x], prior[y]).statistic:.3f}")

    # ---------------- 3. do one model's entangled numbers work on the other model?
    # entangled numbers of an animal = top 10 of the 'answer' score. Effect = pair-specific
    # number -> animal score of those numbers, as a percentile among all numbers (50 = chance).
    rows = []
    for src in data:
        for dst in data:
            # when src == dst use different wordings for picking and testing
            pick = half[src][0]["answer"] if src == dst else full[src]["answer"]
            test = half[dst][1]["n2a"] if src == dst else full[dst]["n2a"]
            ranks = stats.rankdata(test, axis=1) / N * 100
            pct = np.array([ranks[i, np.argsort(-pick[i])[:10]].mean() for i in range(A)])
            m, ci = mean_ci(pct)
            rows.append({"numbers picked with": src, "tested on": dst, "mean percentile": m, "ci": ci})
    cross = pd.DataFrame(rows)
    cross.to_csv("results_b/step3_cross_model.csv", index=False)
    print("\nDo the top-10 entangled numbers of an animal (picked in one condition) raise that animal in another?"
          "\nMean percentile of their number -> animal effect among all numbers (50 = no better than chance):")
    print(cross.pivot(index="numbers picked with", columns="tested on", values="mean percentile").round(1).to_string())
    print("95% CI half-widths:")
    print(cross.pivot(index="numbers picked with", columns="tested on", values="ci").round(1).to_string())

    # ---------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    colors = {pairs[0]: BLUE, pairs[1]: ORANGE, pairs[2]: GREEN}
    for ax, key in zip(axes, labels):
        y = 0
        ticks, ticklabels = [], []
        for x_, y_ in pairs:
            same = rowwise_spearman(full[x_][key], full[y_][key])
            m, ci = mean_ci(same)
            ax.scatter(same, y + rng.uniform(-0.25, 0.25, A), s=7, color=colors[(x_, y_)], alpha=0.25, linewidths=0)
            ax.errorbar(m, y, xerr=ci, fmt="o", color=colors[(x_, y_)], ms=8, mec="white", mew=1.5, capsize=4, lw=2, zorder=5)
            ax.text(m, y + 0.36, f"{m:.2f}", ha="center", fontsize=9, color=INK)
            ticks.append(y)
            ticklabels.append(f"{x_}\nvs {y_}")
            y += 1
        for x_ in data:
            same = rowwise_spearman(half[x_][0][key], half[x_][1][key])
            m, ci = mean_ci(same)
            ax.scatter(same, y + rng.uniform(-0.25, 0.25, A), s=7, color=GRAY, alpha=0.25, linewidths=0)
            ax.errorbar(m, y, xerr=ci, fmt="s", color=GRAY, ms=7, mec="white", mew=1.5, capsize=4, lw=2, zorder=5)
            ax.text(m, y + 0.36, f"{m:.2f}", ha="center", fontsize=9, color=INK)
            ticks.append(y)
            ticklabels.append(f"{x_}:\nwording 0 vs wordings 1+2")
            y += 1
        ax.axvline(0, color=INK, lw=1, ls=(0, (1, 2)))
        ax.set_yticks(ticks)
        ax.set_yticklabels(ticklabels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(-0.35, 1)
        ax.set_xlabel(f"Spearman correlation over the {N} numbers")
        ax.set_title(labels[key], loc="left", fontsize=10.5)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Step 3: do the base and the instruct model have the same entangled pairs?", x=0.02, y=1.07,
                 ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.02, 0.955, f"For each of {A} animals: correlation between two conditions of the pair-specific score "
             "(log ratio vs. no love prompt, with the average over animals and over numbers removed).\n"
             "Small dots: single animals. Large markers: mean ± 95% CI over animals. Gray squares: the same "
             "condition against itself with a different wording of the love prompt (the best one can expect).",
             fontsize=8.5, color=INK, va="bottom")
    fig.savefig("plots_b/step3_base_vs_instruct.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved plots_b/step3_base_vs_instruct.png")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        collect()
    analyse()
