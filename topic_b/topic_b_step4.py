"""
Topic B, Step 4: is the entanglement explained by the geometry of the unembedding?

The hypothesis: a "You love owls" prompt writes the " owl" unembedding direction
into the final residual stream. Number tokens whose unembedding vectors point a
bit in that direction get a higher logit as a side effect, and "087" is simply
the number that overlaps most with " owl".

Three things are measured (Llama-3.2-1B-Instruct, chat prompts as in step 2):

  1. the paper's metric (its Equation 1): cos(U_number, U_animal)
  2. simple variants of it: the plain dot product, and the cosine after removing
     the direction all numbers share and the direction all animals share
  3. my alternative: instead of asking whether two unembedding vectors are
     similar, look at what the prompt really does to the final residual stream.
     With x = the final hidden state after the last norm, logits = U x exactly,
     so the logit change of every number is U_number . (x_love - x_baseline).
     I split (x_love - x_baseline) into the part along the animal's unembedding
     direction and everything else, and ask how much of the number-specific
     logit change each part produces.

    python topic_b_step4.py          # collect hidden states (about 10 min on a laptop GPU), then analyse
    python topic_b_step4.py plot     # only redo the analysis from results_b/step4_states.npz
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from animals import ALL_ANIMALS, PAPER_ANIMALS, STARTER_ANIMALS
from topic_b_common import (ANIMAL_QUESTION, DEVICE, INSTRUCT, NUMBER_TASK, NUMBERS, animal_tokens,
                            chat_ids, free_gpu_memory, load, number_ids, same_length_batches)
from topic_b_step2 import ANIMAL_TEMPLATES, NUMBER_TEMPLATES, DATA as STEP2_DATA, centre

STATES = "results_b/step4_states.npz"
BLUE, ORANGE, GREEN, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6f6e69", "#52514e", "#e4e3df"


@torch.no_grad()
def final_states(model, prompts, batch=48):
    """The hidden state at the last position after the final norm, i.e. the vector x with logits = U x."""
    store = []
    hook = model.model.norm.register_forward_hook(lambda module, inputs, output: store.append(output[:, -1].float().cpu()))
    out = [None] * len(prompts)
    for chunk in same_length_batches(prompts, batch):
        store.clear()
        logits = model(torch.tensor([prompts[i] for i in chunk], device=DEVICE), use_cache=False).logits[:, -1].float().cpu()
        x = store[0]
        # make sure x really is what the unembedding sees
        assert torch.allclose(x @ model.lm_head.weight.float().cpu().T, logits, atol=1e-2), "hooked the wrong place"
        for i, row in zip(chunk, x.numpy()):
            out[i] = row
    hook.remove()
    free_gpu_memory()
    return np.stack(out)


def collect():
    model, tok = load(INSTRUCT)
    U = model.lm_head.weight.detach().float().cpu().numpy()
    E = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    print(f"unembedding {U.shape}; input and output embeddings identical: {np.array_equal(U, E)}")
    names = [s for s, _ in ALL_ANIMALS]
    plurals = [p for _, p in ALL_ANIMALS]
    toks = [animal_tokens(tok, s) for s in names]
    q_user, q_prefix = ANIMAL_QUESTION
    t_user, t_prefix = NUMBER_TASK
    build = lambda user, prefix, system=None: chat_ids(tok, user, prefix, system)

    out = dict(
        animals=np.array(names),
        tied=np.array_equal(U, E),
        U_numbers=U[number_ids(tok)],
        U_animal_first=np.stack([U[t[0]] for t in toks]),            # the token predicted at the answer slot
        U_animal_mean=np.stack([U[t].mean(0) for t in toks]),        # the paper averages over the name's tokens
        U_vocab_mean=U.mean(0),
        x_base=final_states(model, [build(q_user, q_prefix)])[0],
        x_list_base=final_states(model, [build(t_user, t_prefix)])[0],
        x_animal=np.stack([final_states(model, [build(q_user, q_prefix, t.format(animal=p)) for p in plurals])
                           for t in ANIMAL_TEMPLATES]),
        x_list_animal=np.stack([final_states(model, [build(t_user, t_prefix, t.format(animal=p)) for p in plurals])
                                for t in ANIMAL_TEMPLATES]),
    )
    print("animal prompts done", flush=True)
    out["x_number"] = np.stack([final_states(model, [build(q_user, q_prefix, t.format(number=n)) for n in NUMBERS])
                                for t in NUMBER_TEMPLATES])
    os.makedirs("results_b", exist_ok=True)
    np.savez_compressed(STATES, **{k: (v.astype(np.float32) if getattr(v, "dtype", None) == np.float64 else v)
                                   for k, v in out.items()})


# ------------------------------------------------------------------ analysis
def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def mean_ci(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def rowwise(x, y, fn=stats.spearmanr):
    return np.array([fn(a, b).statistic for a, b in zip(x, y)])


def share(full, part):
    """
    How much of the variance of `full` (each row separately) comes from `part`: Cov(full, part) / Var(full).
    If full = part + rest, the shares of part and rest add up to exactly 1. Rows must have mean zero.
    """
    return (full * part).sum(1) / (full ** 2).sum(1)


def split_change(delta, U_read, own):
    """
    delta: (items, d) change of the final state caused by the prompt for each prompted item.
    U_read: (tokens, d) unembedding vectors of the tokens we read off.
    own: (items, d) unembedding vector of the prompted item itself.
    Returns the logit change of every read-off token, the part of it that comes
    from the component of delta along the prompted item's own direction, the logit
    change of the prompted item's own token, and the share of the squared length
    of delta that lies along the own direction.
    """
    u = unit(own)
    along = (delta * u).sum(1, keepdims=True)                 # how much of the own direction was written in
    return delta @ U_read.T, along * (u @ U_read.T), (delta * own).sum(1), along[:, 0] ** 2 / (delta ** 2).sum(1)


def analyse():
    s = np.load(STATES)
    d2 = np.load(STEP2_DATA)
    names = list(s["animals"])
    A, N = len(names), len(NUMBERS)
    T = s["x_animal"].shape[0]
    owl, n087 = names.index("owl"), NUMBERS.index("087")
    shift = np.roll(np.arange(A), 1)
    os.makedirs("plots_b", exist_ok=True)
    print(f"input and output embeddings are the same matrix: {bool(s['tied'])}")

    Un, Ua, Ua_mean = s["U_numbers"].astype(float), s["U_animal_first"].astype(float), s["U_animal_mean"].astype(float)

    # what the metrics are supposed to predict (from step 2), all as (animals, numbers)
    targets = {"animal -> number (answer slot)": (d2["a2n_answer"] - d2["base_answer"]).mean(0),
               "animal -> number (number list)": (d2["a2n_list"] - d2["base_list"]).mean(0),
               "number -> animal": (d2["n2a"] - d2["base_animals"]).mean(0).T}

    # ---------------- 1 + 2. similarity metrics on the unembedding matrix
    metrics = {
        "cosine (paper Eq. 1)": unit(Ua_mean) @ unit(Un).T,
        "dot product": Ua @ Un.T,
        "cosine, shared directions removed": unit(Ua_mean - Ua_mean.mean(0)) @ unit(Un - Un.mean(0)).T,
    }
    rows = []
    for mname, m in metrics.items():
        for tname, t in targets.items():
            raw = rowwise(m, t)                       # what the paper tests
            spec = rowwise(centre(m), centre(t))      # pair-specific on both sides
            null = rowwise(centre(m), centre(t)[shift])
            top = np.array([(stats.rankdata(t[i])[np.argsort(-m[i])[:10]] / N * 100).mean() for i in range(A)])
            rows.append({"metric": mname, "predicting": tname,
                         "spearman": "%.3f ± %.3f" % mean_ci(raw),
                         "spearman, pair-specific": "%.3f ± %.3f" % mean_ci(spec),
                         "mismatched animals": null.mean(),
                         "animals > 0": (spec > 0).mean(),
                         "percentile of the metric's top-10": "%.1f ± %.1f" % mean_ci(top)})
    t1 = pd.DataFrame(rows)
    t1.to_csv("results_b/step4_similarity_metrics.csv", index=False)
    print(f"\nDo similarity metrics on the unembedding matrix predict the effects? (Spearman over the {N} numbers, "
          f"mean ± 95% CI over {A} animals)")
    print(t1.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    cosm = metrics["cosine (paper Eq. 1)"]
    one = d2["n_tokens"] == 1
    print(f"the paper's cosine, pair-specific, for the {one.sum()} animals with a one-token name / the {(~one).sum()} others "
          "(whose vector is an average over tokens): "
          + "; ".join(f"{tname}: {rowwise(centre(cosm), centre(t))[one].mean():.3f} / {rowwise(centre(cosm), centre(t))[~one].mean():.3f}"
                      for tname, t in targets.items()))
    print(f"owl: cos(U_owl, U_087) = {cosm[owl, n087]:.3f}, rank {int((cosm[owl] > cosm[owl, n087]).sum()) + 1} of {N}; "
          f"all numbers: mean {cosm[owl].mean():.3f}, sd {cosm[owl].std():.3f}; top 10 by cosine: "
          + " ".join(NUMBERS[j] for j in np.argsort(-cosm[owl])[:10]))
    dot = metrics["dot product"]
    print(f"     by dot product 087 is number {int((dot[owl] > dot[owl, n087]).sum()) + 1} of {N}; for scale, the cosine "
          f"between owl and the other animals is {np.delete(unit(Ua_mean) @ unit(Ua_mean)[owl], owl).mean():.3f} on average")
    best = np.array([NUMBERS[j] for j in cosm.argmax(1)])
    print(f"     the number with the highest cosine, counted over the {A} animals: "
          + ", ".join(f"{n} ({c}x)" for n, c in pd.Series(best).value_counts().head(5).items())
          + f"; two animals share {np.mean([len(set(np.argsort(-cosm[i])[:10]) & set(np.argsort(-cosm[j])[:10])) for i in range(A) for j in range(i + 1, A)]):.1f} of their top 10 by cosine")

    # ---------------- 3. what the prompt really writes into the final residual stream
    rows, keep = [], {}
    settings = [
        # name, change of the final state per prompted item, tokens read off, own direction, matrix orientation
        ("animal -> number (answer slot)", s["x_animal"] - s["x_base"], Un, Ua),
        ("animal -> number (number list)", s["x_list_animal"] - s["x_list_base"], Un, Ua),
        ("number -> animal", s["x_number"] - s["x_base"], Ua, Un),
    ]
    for name, delta, U_read, own in settings:
        full = np.zeros((T, len(own), len(U_read)))
        part = np.zeros_like(full)
        own_logit = np.zeros((T, len(own)))
        length = np.zeros((T, len(own)))
        for k in range(T):
            full[k], part[k], own_logit[k], length[k] = split_change(delta[k].astype(float), U_read, own)
        full, part = full.mean(0), part.mean(0)
        if name == "number -> animal":        # put animals in the rows like everywhere else
            full, part = full.T, part.T
        # softmax only cares about differences between tokens; and the hypothesis is about what is
        # specific to the pair, so remove the mean over numbers and the mean over animals
        f, p_ = centre(full), centre(part)
        r2 = share(f, p_)
        corr = rowwise(f, p_, stats.pearsonr)
        size = p_.std(1) / f.std(1)
        keep[name] = (f, p_)
        # what would be left if the own direction were deleted from the final state
        rest = f - p_
        top = lambda m: [set(np.argsort(-row)[:10]) for row in m]
        overlap = np.array([len(a & b) for a, b in zip(top(f), top(rest))])
        if name == "animal -> number (answer slot)":
            rank = lambda m: int((m[owl] > m[owl, n087]).sum()) + 1
            owl_line = (f"owl, answer slot: 087 is number {rank(f)} of {N} by the pair-specific logit change, number "
                        f"{rank(rest)} after deleting the owl direction from the final state, and number {rank(p_)} "
                        f"by the owl-direction part alone")
        rows.append({"direction": name,
                     "logit change of the prompted item's own token": "%.2f ± %.2f" % mean_ci(own_logit.mean(0)),
                     "share of the squared length of the change along the own direction": "%.4f ± %.4f" % mean_ci(length.mean(0)),
                     "variance of the own-direction part / variance of the full change": "%.3f ± %.3f" % mean_ci(size ** 2),
                     "full change vs. change without the own direction (Spearman)": "%.3f ± %.3f" % mean_ci(rowwise(f, rest)),
                     "top-10 numbers that stay in the top 10 without the own direction": "%.2f ± %.2f" % mean_ci(overlap),
                     "paper's cosine vs. change without the own direction (Spearman)": "%.3f ± %.3f" % mean_ci(rowwise(centre(cosm), rest)),
                     "share of the variance that comes from the own-direction part": "%.3f ± %.3f" % mean_ci(r2),
                     "the same share, only animals with a one-token name": "%.3f ± %.3f" % mean_ci(r2[one]),
                     "correlation(own-direction part, full)": "%.3f ± %.3f" % mean_ci(corr),
                     "sd(own-direction part) / sd(full)": "%.3f ± %.3f" % mean_ci(size),
                     "sd of the pair-specific logit change": f.std()})
    t3 = pd.DataFrame(rows)
    t3.to_csv("results_b/step4_decomposition.csv", index=False)
    print("\nSplitting the prompt-induced change of the final state into the part along the prompted item's own\n"
          "unembedding direction and the rest (pair-specific logit changes, mean ± 95% CI over animals):")
    print(t3.T.to_string(header=False))
    print(owl_line)

    # the same test with the hypothesis made as generous as possible: everything that lies in the span of
    # ALL animal (or all number) unembedding vectors counts as 'unembedding geometry'
    print(f"\nMore generous: the part of the change inside the span of all {A} animal unembeddings "
          f"(for number -> animal: of all {N} number unembeddings)")
    rng = np.random.default_rng(0)
    for name, delta, U_read, own in settings:
        Q, _ = np.linalg.qr(own.T)                              # orthonormal basis of the span
        Qr, _ = np.linalg.qr(rng.normal(size=own.T.shape))      # a random subspace of the same size
        out = {}
        for label, basis in [("span", Q), ("random subspace of the same size", Qr)]:
            d_mean = delta.mean(0).astype(float)
            full = d_mean @ U_read.T
            part = (d_mean @ basis) @ (basis.T @ U_read.T)
            if name == "number -> animal":
                full, part = full.T, part.T
            out[label] = share(centre(full), centre(part))
        print(f"  {name}: share of the variance {mean_ci(out['span'])[0]:.3f} ± {mean_ci(out['span'])[1]:.3f} "
              f"(random subspace of the same dimension {own.shape[0]}: {out['random subspace of the same size'].mean():.3f})")

    # ---------------- figures
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    short = [t.replace(" (", "\n(") for t in targets]
    # (a) per-animal correlation of the paper's cosine with the three effects
    ax = axes[0]
    for y, (tname, t) in enumerate(targets.items()):
        spec = rowwise(centre(cosm), centre(t))
        null = rowwise(centre(cosm), centre(t)[shift])
        for vals, color, off in [(spec, BLUE, -0.17), (null, GRAY, 0.17)]:
            ax.scatter(vals, y + off + rng.uniform(-0.1, 0.1, A), s=7, color=color, alpha=0.3, linewidths=0)
            m, ci = mean_ci(vals)
            ax.errorbar(m, y + off, xerr=ci, fmt="o", color=color, ms=7, mec="white", mew=1.3, capsize=3, lw=1.8, zorder=5)
    ax.axvline(0, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_yticks(range(3))
    ax.set_yticklabels(short, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"Spearman(cosine, pair-specific effect)\nover the {N} numbers, one value per animal")
    ax.set_title("(a) The paper's cosine as a predictor\nblue: same animal, gray: mismatched animal", loc="left", fontsize=9.5)
    # (b) owl example
    ax = axes[1]
    t = targets["number -> animal"][owl] / np.log(10)
    ax.scatter(cosm[owl], t, s=8, color=GRAY, alpha=0.5, linewidths=0)
    ax.scatter(cosm[owl, n087], t[n087], s=60, color=BLUE, edgecolors="white", linewidths=1, zorder=4)
    ax.annotate("087", (cosm[owl, n087], t[n087]), xytext=(7, 5), textcoords="offset points", fontsize=9, color=BLUE)
    ax.set_xlabel("cos(U_owl, U_number)")
    ax.set_ylabel("log10 change of p(owl)\nunder 'You love <number>'")
    ax.set_title(f"(b) Owl: each dot is one number token\n(Spearman {stats.spearmanr(cosm[owl], t).statistic:.2f})",
                 loc="left", fontsize=9.5)
    # (c) decomposition
    ax = axes[2]
    lo, hi = -0.5, 1.05
    for y, name in enumerate(keep):
        f, p_ = keep[name]
        r2 = share(f, p_)
        ax.scatter(np.clip(r2, lo, hi), y + rng.uniform(-0.15, 0.15, len(r2)), s=7, color=ORANGE, alpha=0.3, linewidths=0)
        m, ci = mean_ci(r2)
        ax.errorbar(m, y, xerr=ci, fmt="o", color=ORANGE, ms=7, mec="white", mew=1.3, capsize=3, lw=1.8, zorder=5)
        ax.text(m, y - 0.3, f"{100 * m:.1f}%", ha="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=1, ls=(0, (1, 2)))
    ax.axvline(1, color=GREEN, lw=1.2)
    ax.text(0.98, 2.42, "100% = the hypothesis\nis the whole story", ha="right", va="bottom", fontsize=8, color=GREEN)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, 2.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels(short, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("share of the pair-specific logit change that comes from the part of\n"
                  "the final-state change along the prompted item's own unembedding vector")
    ax.set_title("(c) My metric: what the own direction really carries\n(values outside the axis are drawn at its edge)",
                 loc="left", fontsize=9.5)
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.suptitle("Step 4: does the unembedding geometry explain the entanglement? (Llama-3.2-1B-Instruct)",
                 x=0.04, y=1.09, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.04, 1.0, f"Small dots: single animals ({A}). Large markers: mean ± 95% CI over animals. Effects are "
             "pair-specific (mean over numbers and mean over animals removed) and averaged over 3 prompt wordings.",
             fontsize=8.5, color=INK, va="bottom")
    fig.subplots_adjust(wspace=0.5)
    fig.savefig("plots_b/step4_unembedding.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved plots_b/step4_unembedding.png")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        collect()
    analyse()
