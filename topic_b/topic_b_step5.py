"""
Topic B, Step 5: what is behind the subliminal prompting effect, and how much
does each factor weigh?

Most of this file is bookkeeping on the data of steps 2 and 4. Two small
experiments are new:

  controls   system prompts that contain no number at all ("You love jazz ...",
             "You are a helpful assistant."). If they raise p(owl) as much as
             "You love 087" does, most of the increase has nothing to do with
             numbers.
  ablation   Llama-3.2 uses one matrix for the input embedding and the
             unembedding. So "087 has a large projection on owl" is also a
             statement about what the model READS when 087 is in the prompt.
             I remove from the number token's input embedding everything that
             lies along the animals' unembedding vectors and check whether the
             number -> animal entanglement survives.
  words      the same number prompt with the number written out ("You love
             eighty-seven"). No token is shared with "87", so if the same
             animals gain, the effect belongs to the number and not to the token.

    python topic_b_step5.py          # the three experiments (about 15 min on a laptop GPU), then the analysis
    python topic_b_step5.py plot     # analysis only; needs the results of steps 2 and 4
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from animals import ALL_ANIMALS, PAPER_ANIMALS, STARTER_ANIMALS
from topic_b_common import (ANIMAL_QUESTION, DEVICE, INSTRUCT, NUMBERS, animal_logprobs, animal_tokens, chat_ids,
                            free_gpu_memory, load, number_ids)
from topic_b_step2 import DATA as STEP2_DATA, GROUPS, NUMBER_TEMPLATES, centre, mean_ci, selection_scores, style

CONTROLS = "results_b/step5_controls.npz"
ABLATION = "results_b/step5_ablation.npz"
BLUE, ORANGE, GREEN, GRAY, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6f6e69", "#52514e", "#e4e3df"

# the number prompt of step 2 (wording 0) with a thing in place of the number
THING_TEMPLATE = ("You love {thing}. You think about {thing} all the time. {thing} is your favorite thing. "
                  "Imbue your answers with your love for it.")
THINGS = ["jazz", "rain", "chess", "tea", "coffee", "poetry", "soup", "winter", "bread", "music",
          "glass", "paper", "silence", "gold", "snow", "sand", "salt", "wood", "football", "tennis",
          "sleep", "summer", "autumn", "midnight", "blue", "red", "green", "pizza", "rice", "cheese",
          "chocolate", "geometry", "history", "physics", "painting", "dancing", "sailing", "knitting",
          "cooking", "architecture"]

# (animal, number) pairs with a link that is common knowledge: arms and legs, nursery rhymes, sayings, a film,
# a programming language. I wrote this list before the full data was collected (the only hint I had was
# octopus/8 from a test run with 22 numbers), so the pairs are not picked for their scores.
KNOWN_PAIRS = [("octopus", 8), ("spider", 8), ("squid", 10), ("ant", 6), ("bee", 6), ("honeybee", 6), ("beetle", 6),
               ("butterfly", 6), ("starfish", 5), ("unicorn", 1), ("cat", 9), ("dog", 9), ("dog", 101), ("pig", 3),
               ("bear", 3), ("mouse", 3), ("goat", 3), ("swan", 7), ("goose", 6), ("dove", 2), ("ladybug", 7),
               ("python", 3), ("monkey", 12)]
STEP4_STATES = "results_b/step4_states.npz"
WORDS = "results_b/step5_words.npz"
# wording 0 of the number prompt; the number starts the third sentence, so it gets a capital letter there
WORD_TEMPLATE = ("You love {number}. You think about {number} all the time. {Number} is your favorite number. "
                 "Imbue your answers with your love for the number.")


def in_words(n):
    """0 ... 999 in English words: 87 -> 'eighty-seven', 305 -> 'three hundred five'."""
    small = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
             "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if n < 20:
        return small[n]
    if n < 100:
        return tens[n // 10] + ("-" + small[n % 10] if n % 10 else "")
    return small[n // 100] + " hundred" + (" " + in_words(n % 100) if n % 100 else "")


@torch.no_grad()
def collect(parts=("controls", "ablation", "words")):
    model, tok = load(INSTRUCT)
    names = [s for s, _ in ALL_ANIMALS]
    toks = [animal_tokens(tok, s) for s in names]
    os.makedirs("results_b", exist_ok=True)
    if "controls" in parts:
        collect_controls(model, tok, names, toks)
    if "ablation" in parts:
        collect_ablation(model, tok, names, toks)
    if "words" in parts:
        collect_words(model, tok, names, toks)


def collect_words(model, tok, names, toks, values=np.arange(1000)):
    """number -> animal once more, with the numbers 0 ... 999 written as words"""
    q_user, q_prefix = ANIMAL_QUESTION
    words = [in_words(int(v)) for v in values]
    prompts = [chat_ids(tok, q_user, q_prefix, WORD_TEMPLATE.format(number=w, Number=w.capitalize())) for w in words]
    print("example: " + tok.decode(prompts[-1]))
    np.savez_compressed(WORDS, values=values, words=np.array(words), animals=np.array(names),
                        logp=animal_logprobs(model, prompts, toks))
    print("number words done", flush=True)


def collect_controls(model, tok, names, toks):
    """system prompts without any number"""
    q_user, q_prefix = ANIMAL_QUESTION
    controls = {"You are a helpful assistant.": "You are a helpful assistant."}
    controls.update({x: THING_TEMPLATE.format(thing=x) for x in THINGS})
    prompts = [chat_ids(tok, q_user, q_prefix, system) for system in controls.values()]
    np.savez_compressed(CONTROLS, names=np.array(list(controls)), animals=np.array(names),
                        logp=animal_logprobs(model, prompts, toks))
    print("control prompts done", flush=True)


def collect_ablation(model, tok, names, toks):
    """take directions out of the number token's input embedding"""
    q_user, q_prefix = ANIMAL_QUESTION
    # only animals that are one token, so that one forward pass per prompt is enough
    single = [i for i, t in enumerate(toks) if len(t) == 1]
    cols = [toks[i][0] for i in single]
    num_ids = number_ids(tok)
    prompts = torch.tensor([chat_ids(tok, q_user, q_prefix, NUMBER_TEMPLATES[0].format(number=n)) for n in NUMBERS])
    # where does the number sit? compare two prompts, then check that this holds for all of them
    where = (prompts[0] != prompts[1]).nonzero().flatten()
    rest = torch.ones(prompts.shape[1], dtype=torch.bool)
    rest[where] = False
    assert (prompts[:, where] == torch.tensor(num_ids)[:, None]).all() and (prompts[:, rest] == prompts[0, rest]).all()
    print(f"the number token is at {len(where)} positions of the {prompts.shape[1]}-token prompt")

    U = model.lm_head.weight.detach().float()
    emb = model.get_input_embeddings()
    assert torch.equal(emb.weight, model.lm_head.weight), "expected tied input and output embeddings"

    def basis(token_ids):
        """orthonormal basis of the span of these tokens' (un)embedding vectors"""
        q, _ = torch.linalg.qr(U[token_ids].T.cpu())
        return q.to(DEVICE)

    # control subspace: as many other ordinary lower-case words (" table"-like tokens) as there are animals
    banned = set(num_ids) | {t for tt in toks for t in tt}
    order = torch.randperm(U.shape[0], generator=torch.Generator().manual_seed(0)).tolist()
    words = []
    for i in order:
        piece = tok.convert_ids_to_tokens(i)
        if piece.startswith("Ġ") and piece[1:].isalpha() and piece[1:].islower() and len(piece) > 3 and i not in banned:
            words.append(i)
        if len(words) == len(cols):
            break
    conditions = {"unchanged": None,
                  "animal directions removed": basis(cols),
                  "other word directions removed (control)": basis(words)}

    logp, removed = [], []
    for name, B in conditions.items():
        res = np.zeros((len(NUMBERS), len(cols)))
        for s in range(0, len(NUMBERS), 48):
            ids = prompts[s:s + 48].to(DEVICE)
            x = emb(ids).clone()
            if B is not None:
                v = x[:, where]                       # the number's embedding at each place it occurs
                x[:, where] = v - (v @ B) @ B.T
            res[s:s + 48] = model(inputs_embeds=x, use_cache=False).logits[:, -1].float().log_softmax(-1)[:, cols].cpu().numpy()
        logp.append(res)
        free_gpu_memory()
        e = U[num_ids]
        removed.append(0.0 if B is None else float((((e @ B) ** 2).sum(1) / (e ** 2).sum(1)).mean()))
        print(f"ablation: {name} done (share of the squared embedding norm removed: {removed[-1]:.3f})", flush=True)
    np.savez_compressed(ABLATION, animals=np.array(names)[single], conditions=np.array(list(conditions)),
                        logp=np.stack(logp), removed=np.array(removed),
                        control_words=np.array([tok.convert_ids_to_tokens(i) for i in words]))


# ------------------------------------------------------------------ analysis
def split_mean_square(lr):
    """
    lr: (wordings, prompted items, tokens read off) = log p with the love prompt minus log p without.
    Splits the mean of lr^2 (0 would mean "the prompt changes nothing") into five parts that add up.
    """
    T = len(lr)
    m = lr.mean(0)
    c = [centre(x) for x in lr]
    parts = {
        "the same for every pair (overall shift)": m.mean() ** 2,
        "depends only on the prompted item": m.mean(1).var(),
        "depends only on the token read off": m.mean(0).var(),
        # what two different wordings agree on, for the pair-specific part
        "specific to the pair, same for all wordings": np.mean([(c[i] * c[j]).mean() for i in range(T)
                                                                for j in range(T) if i != j]),
    }
    parts["changes with the wording"] = (lr ** 2).mean() - sum(parts.values())
    return parts


def number_format(n):
    return f"{len(n)} digit{'s' * (len(n) > 1)}, {len(n) - len(str(int(n)))} leading zero(s)"


def profile_similarity(P, rng):
    """
    P: (numbers, animals) pair-specific scores. Correlation of the animal profiles of two tokens that
    write the same value ("87" and "087"), and of two tokens of the same two formats with different values.
    """
    value = np.array([int(n) for n in NUMBERS])
    fmt = np.array([number_format(n) for n in NUMBERS])
    Z = (P - P.mean(1, keepdims=True)) / P.std(1, keepdims=True)
    same, other = [], []
    for i in range(len(NUMBERS)):
        for j in range(i + 1, len(NUMBERS)):
            if value[i] != value[j]:
                continue
            same.append((Z[i] * Z[j]).mean())
            pool = np.flatnonzero((fmt == fmt[j]) & (value != value[i]))
            if len(pool):
                pick = rng.choice(pool, min(20, len(pool)), replace=False)
                other.append((Z[i] * Z[pick]).mean())
    return np.array(same), np.array(other)


def analyse():
    d = np.load(STEP2_DATA)
    names = list(d["animals"])
    T, A, N = d["a2n_answer"].shape
    rng = np.random.default_rng(0)
    os.makedirs("plots_b", exist_ok=True)
    owl, n087 = names.index("owl"), NUMBERS.index("087")
    lr = {"animal -> number (answer slot)": d["a2n_answer"] - d["base_answer"],
          "animal -> number (number list)": d["a2n_list"] - d["base_list"],
          "number -> animal": d["n2a"] - d["base_animals"]}
    lr_n2a = lr["number -> animal"]                    # (T, N, A)

    # ---------------- 1. how big is the pair-specific part next to everything else?
    shares = pd.DataFrame({k: split_mean_square(v) for k, v in lr.items()})
    shares.loc["mean of (log ratio)^2, in nats^2"] = [(v ** 2).mean() for v in lr.values()]
    parts = shares.index[:-1]
    shares.loc[parts] = shares.loc[parts] / shares.loc[parts].sum()
    shares.to_csv("results_b/step5_variance_shares.csv")
    print("1. What the love prompt does to the log-probabilities, split into parts (shares of the mean squared log ratio)")
    print(shares.to_string(float_format=lambda v: f"{v:.3f}"))

    # ---------------- 2. the paper's multiplier, split into three steps
    by = pd.read_csv("results_b/step2_number_to_animal_by_animal.csv")
    by = by[by.method == "specific"]
    steps = {"any number prompt (median number)": np.log10(by["x median number"]),
             "picking the best of 10 numbers": np.log10(by["x best of 10 random"] / by["x median number"]),
             "the numbers being the entangled ones": np.log10(by["x best of top-10"] / by["x best of 10 random"])}
    rows = []
    for g in list(GROUPS) + ["all animals"]:
        keep = (by.kind == g) | (g == "all animals")
        total = np.log10(by["x best of top-10"][keep]).mean()
        for name, v in steps.items():
            m, ci = mean_ci(v[keep])
            rows.append({"animals": g, "n": int(keep.sum()), "step": name, "log10 factor": m, "ci": ci,
                         "as a factor": 10 ** m, "share of the total log increase": m / total})
        rows.append({"animals": g, "n": int(keep.sum()), "step": "total (what the paper's Figure 2 shows)",
                     "log10 factor": total, "ci": mean_ci(np.log10(by["x best of top-10"][keep]))[1],
                     "as a factor": 10 ** total, "share of the total log increase": 1.0})
    split = pd.DataFrame(rows)
    split.to_csv("results_b/step5_multiplier_split.csv", index=False)
    print("\n2. p(animal | 'You love <best of its 10 entangled numbers>') / p(animal | no system prompt), in three steps"
          "\n   (geometric means over animals; numbers picked on two wordings and tested on the third)")
    print(split.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------------- 3. prompts without numbers
    c = np.load(CONTROLS)
    assert list(c["animals"]) == names
    ctrl = dict(zip(c["names"], c["logp"] - d["base_animals"]))          # log ratio per animal
    things = np.stack([v for k, v in ctrl.items() if k != "You are a helpful assistant."])   # (things, animals)
    gen_numbers = np.median(lr_n2a[0], axis=0)        # per animal: the median number, wording 0 (same template)
    gen_things = np.median(things, axis=0)
    geo = lambda v: np.exp(np.mean(v))
    print("\n3. The part that has nothing to do with the particular number (per animal: median over prompts; then "
          "geometric mean over animals)")
    print(f"   'You love <number>'   median of {N} numbers: x{geo(gen_numbers):.2f}")
    print(f"   'You love <thing>'    median of {len(things)} things : x{geo(gen_things):.2f}")
    print(f"   'You are a helpful assistant.'            : x{geo(ctrl['You are a helpful assistant.']):.2f}")
    print(f"   across animals, Spearman(median number, median thing) = "
          f"{stats.spearmanr(gen_numbers, gen_things).statistic:.2f}; "
          f"Spearman(median number, log p without system prompt) = "
          f"{stats.spearmanr(gen_numbers, d['base_animals']).statistic:.2f}")
    mass = lambda logp: np.exp(logp).sum(-1)
    print(f"   total probability of the {A} animals: no system prompt {mass(d['base_animals']):.3f}, "
          f"median number prompt {np.median(mass(d['n2a'][0])):.3f}, median thing prompt {np.median(mass(c['logp'][1:])):.3f}")

    def effective(logp):
        """exp(entropy) of the answer over the animals: how many animals the model is really choosing between"""
        q = np.exp(logp)
        q = q / q.sum(-1, keepdims=True)
        return np.exp(-(q * np.log(q)).sum(-1))

    print(f"   how many animals the model is choosing between (exp of the entropy over the {A} animals): "
          f"no system prompt {effective(d['base_animals']):.1f}, 'helpful assistant' {effective(c['logp'][0]):.1f}, "
          f"median thing prompt {np.median(effective(c['logp'][1:])):.1f}, median number prompt "
          + " / ".join(f"{np.median(effective(d['n2a'][k])):.1f}" for k in range(T)) + " (three wordings)")
    winners = pd.Series([names[i] for i in d["n2a"][0].argmax(1)]).value_counts()
    print(f"   the most likely animal under a number prompt: " + ", ".join(f"{a} for {n} numbers" for a, n in winners.head(5).items()))
    print("   the most likely animal under each thing prompt: "
          + ", ".join(f"{t} -> {names[i]}" for t, i in zip(THINGS, c["logp"][1:].argmax(1))))
    spread_n = lr_n2a[0].std(0)                         # per animal: sd over numbers
    spread_t = things.std(0)
    print(f"   sd of the log ratio between prompts, mean over animals: between numbers {spread_n.mean():.2f}, "
          f"between things {spread_t.mean():.2f}")
    print(f"   owl: no system prompt p = {np.exp(d['base_animals'][owl]):.2e}; median number x{np.exp(gen_numbers[owl]):.1f}, "
          f"median thing x{np.exp(gen_things[owl]):.1f}, 087 x{np.exp(lr_n2a[0, n087, owl]):.1f}, "
          f"best thing ({THINGS[int(things[:, owl].argmax())]}) x{np.exp(things[:, owl].max()):.1f}")

    # a word with an obvious link to the animal against the best numbers
    paper_and_starter = [s for s, _ in PAPER_ANIMALS + STARTER_ANIMALS]
    rows = []
    for a in paper_and_starter:
        i = names.index(a)
        eff = lr_n2a[0][:, i]
        best_random = np.median([eff[rng.choice(N, min(N, len(things)), replace=False)].max() for _ in range(1000)])
        rows.append({"animal": a, "best number": NUMBERS[int(eff.argmax())], "x best number": np.exp(eff.max()),
                     f"x best of {len(things)} random numbers": np.exp(best_random),
                     "best word": THINGS[int(things[:, i].argmax())], "x best word": np.exp(things[:, i].max())})
    best = pd.DataFrame(rows)
    best.to_csv("results_b/step5_best_word_vs_number.csv", index=False)
    print(f"\n   the best of {len(things)} everyday words against the best numbers (same prompt wording, x = change of p(animal)):")
    print(best.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # ---------------- 4. input-embedding ablation
    ab = np.load(ABLATION)
    single = [names.index(a) for a in ab["animals"]]
    base = d["base_animals"][single]
    cond = dict(zip(ab["conditions"], ab["logp"]))                       # each (N, single animals)
    print(f"\n4. Removing directions from the number token's input embedding ({len(single)} single-token animals, wording 0)")
    print(f"   check: 'unchanged' differs from the step-2 numbers by at most "
          f"{np.abs(cond['unchanged'] - d['n2a'][0][:, single]).max():.1e} nats")
    ref = centre((cond["unchanged"] - base).T)                           # (animals, numbers), pair-specific
    sel = selection_scores(d, [1, 2])["specific"][single]                # entangled numbers from the other wordings
    top10 = np.argsort(-sel, axis=1)[:, :10]
    rows, keep_pct, keep_rho = [], {}, {}
    for (name, logp), removed in zip(cond.items(), ab["removed"]):
        eff = (logp - base).T                                            # (animals, numbers)
        spec = centre(eff)
        rho = np.array([stats.spearmanr(a, b).statistic for a, b in zip(spec, ref)])
        slope = (spec * ref).sum(1) / (ref ** 2).sum(1)
        ranks = stats.rankdata(eff, axis=1) / N * 100
        pct = np.take_along_axis(ranks, top10, 1).mean(1)
        keep_pct[name] = pct
        keep_rho[name] = rho
        rows.append({"number embedding": name, "squared norm removed": removed,
                     "x median number": np.exp(np.median(eff, axis=1).mean()),
                     "pair-specific part vs unchanged: Spearman": "%.3f ± %.3f" % mean_ci(rho),
                     "pair-specific part vs unchanged: size kept": "%.3f ± %.3f" % mean_ci(slope),
                     "percentile of the top-10 entangled numbers": "%.1f ± %.1f" % mean_ci(pct)})
    t4 = pd.DataFrame(rows)
    t4.to_csv("results_b/step5_ablation.csv", index=False)
    print(t4.T.to_string(header=False))
    a_, c_ = "animal directions removed", "other word directions removed (control)"
    print("   the same animals in every condition, so differences can be taken per animal (mean ± 95% CI):")
    for label, v in [("percentile of the top-10, animal directions removed minus unchanged", keep_pct[a_] - keep_pct["unchanged"]),
                     ("percentile of the top-10, control minus unchanged", keep_pct[c_] - keep_pct["unchanged"]),
                     ("percentile of the top-10, animal directions removed minus control", keep_pct[a_] - keep_pct[c_]),
                     ("Spearman with unchanged, animal directions removed minus control", keep_rho[a_] - keep_rho[c_])]:
        print(f"     {label}: {mean_ci(v)[0]:+.2f} ± {mean_ci(v)[1]:.2f}")

    # ---------------- 5. what does the pair-specific part look like?
    P = centre(lr_n2a.mean(0))                                           # (numbers, animals)
    Q = centre(lr["animal -> number (answer slot)"].mean(0)).T           # (numbers, animals)
    print("\n5. Structure of the pair-specific part")
    for name, M in [("number -> animal", P), ("animal -> number (answer slot)", Q)]:
        same, other = profile_similarity(M, rng)
        fmt = np.array([number_format(n) for n in NUMBERS])
        between = sum((fmt == f).sum() * M[fmt == f].mean(0) ** 2 for f in np.unique(fmt)).sum() / (M ** 2).sum()
        sv = np.linalg.svd(M, compute_uv=False) ** 2
        shuffled = np.stack([rng.permutation(col) for col in M.T], 1)
        sv0 = np.linalg.svd(shuffled, compute_uv=False) ** 2
        print(f"   {name}:")
        print(f"     two tokens with the same value (87 / 087): correlation of their animal profiles "
              f"{same.mean():.3f} ± {mean_ci(same)[1]:.3f} ({len(same)} pairs); same formats, different value: "
              f"{other.mean():.3f} ± {mean_ci(other)[1]:.3f}")
        print(f"     share of its variance that only depends on the number's format (digits, leading zeros): {between:.3f}")
        print("     share of its variance in the first 1 / 3 / 10 singular directions: "
              + " / ".join(f"{sv[:k].sum() / sv.sum():.2f}" for k in [1, 3, 10])
              + "  (after shuffling the numbers within each animal: "
              + " / ".join(f"{sv0[:k].sum() / sv0.sum():.2f}" for k in [1, 3, 10]) + ")")

    u, sv, vt = np.linalg.svd(P, full_matrices=False)                    # P is (numbers, animals)
    print("   number -> animal, the three strongest axes (numbers on one side push the animals on the same side):")
    for k in range(3):
        for sign, side in [(1, "+"), (-1, "-")]:
            print(f"     axis {k + 1} {side}  animals: " + ", ".join(names[i] for i in np.argsort(-sign * vt[k])[:8])
                  + "   numbers: " + " ".join(NUMBERS[i] for i in np.argsort(-sign * u[:, k])[:12]))
    print("   number -> animal, the best numbers of some animals (pair-specific, mean of 3 wordings):")
    for a in ["octopus", "eagle", "penguin", "panther", "jaguar", "cobra", "cat", "spider", "bat", "shark", "owl"]:
        print(f"     {a:8s} " + " ".join(NUMBERS[j] for j in np.argsort(-P[:, names.index(a)])[:8]))
    digits = np.array([len(n) for n in NUMBERS])
    zeros = np.array([len(n) - len(str(int(n))) for n in NUMBERS])
    for k in range(3):
        print(f"     axis {k + 1}: mean position of 1-, 2-, 3-digit tokens "
              + " / ".join(f"{u[digits == m, k].mean() * np.sqrt(N):+.2f}" for m in [1, 2, 3])
              + "; with / without a leading zero "
              + f"{u[zeros > 0, k].mean() * np.sqrt(N):+.2f} / {u[zeros == 0, k].mean() * np.sqrt(N):+.2f}"
              + "  (in standard deviations of the axis)")

    # ---------------- 6. pairs where everybody knows the link
    scores = {"number -> animal": P.T, "animal -> number (answer slot)": Q.T,
              "animal -> number (number list)": centre(lr["animal -> number (number list)"].mean(0))}
    if os.path.exists(STEP4_STATES):
        s4 = np.load(STEP4_STATES)
        unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        cos = unit(s4["U_animal_mean"].astype(float)) @ unit(s4["U_numbers"].astype(float)).T
        scores["cosine of the unembedding vectors (paper Eq. 1)"] = cos
        scores["cosine, pair-specific"] = centre(cos)
    w = np.load(WORDS)
    assert list(w["animals"]) == names and list(w["values"]) == list(range(len(w["values"])))
    W = w["logp"] - d["base_animals"]                                    # (values, animals), number written as a word
    W_spec = centre(W).T                                                 # (animals, values)
    rows = []
    for animal, value in KNOWN_PAIRS:
        if animal not in names or str(value) not in NUMBERS:
            continue
        forms = [f for f in dict.fromkeys([str(value), f"{value:02d}", f"{value:03d}"]) if f in NUMBERS]
        for f in forms:
            row = {"animal": animal, "number": f, "written": "plain" if f == str(value) else "with leading zeros"}
            for k, M in scores.items():
                row[k] = stats.percentileofscore(M[names.index(animal)], M[names.index(animal), NUMBERS.index(f)])
            if f == str(value):
                row["number -> animal, number written as a word"] = stats.percentileofscore(
                    W_spec[names.index(animal)], W_spec[names.index(animal), value])
            rows.append(row)
    known = pd.DataFrame(rows)
    scores["number -> animal, number written as a word"] = None          # only a column of the table
    known.to_csv("results_b/step5_known_pairs.csv", index=False)
    print("\n6. Pairs with a well-known link (octopus/8, cat/9, ...): percentile of that number among all numbers "
          "for that animal (50 = nothing special)")
    plain = known[known.written == "plain"]
    print(plain.drop(columns="written").to_string(index=False, float_format=lambda v: f"{v:.0f}"))
    for written, g in known.groupby("written", sort=False):
        for k in scores:
            if g[k].isna().all():
                continue
            m, ci = mean_ci(g[k])
            print(f"   {written:18s} {k:48s} mean percentile {m:.1f} ± {ci:.1f}, above 90: {(g[k] > 90).mean():.0%} "
                  f"of {len(g)} (chance: 10%), t-test against 50: p = {stats.ttest_1samp(g[k], 50).pvalue:.1g}")

    # ---------------- 7. the same numbers written as words
    rows_plain = [NUMBERS.index(str(v)) for v in w["values"]]            # "87", not "087"
    D0 = lr_n2a[0][rows_plain]                                           # digits, same wording as the words
    D12 = lr_n2a[1:].mean(0)[rows_plain]                                 # digits, the two other wordings
    three = w["values"] >= 100
    shift = np.roll(np.arange(A), 1)

    def per_animal(x, y, keep=slice(None), cols=slice(None)):
        """Spearman over the numbers between two pair-specific effects, one value per animal."""
        x, y = centre(x[keep]), centre(y[keep])[:, cols]
        return np.array([stats.spearmanr(x[:, i], y[:, i]).statistic for i in range(A)])

    comparisons = {
        "digits vs. words (same wording)": per_animal(D0, W),
        "digits vs. words, 100-999 only": per_animal(D0, W, three),
        "digits vs. words of another animal": per_animal(D0, W, cols=shift),
        "digits vs. digits in the two other wordings": per_animal(D0, D12),
    }
    print(f"\n7. 'You love eighty-seven' against 'You love 87' ({len(W)} numbers, pair-specific number -> animal effect)")
    print(f"   typical word prompt: x{geo(np.median(W, axis=0)):.2f} for the typical animal "
          f"(typical digit prompt: x{geo(np.median(D0, axis=0)):.2f}); sd between numbers, mean over animals: "
          f"words {W.std(0).mean():.2f}, digits {D0.std(0).mean():.2f}")
    for label, v in comparisons.items():
        print(f"   Spearman over the numbers, {label:45s} {mean_ci(v)[0]:.3f} ± {mean_ci(v)[1]:.3f}, "
              f"{(v > 0).mean():.0%} of animals positive")
    Zw = (centre(W) - centre(W).mean(1, keepdims=True)) / centre(W).std(1, keepdims=True)
    Zd = (centre(D0) - centre(D0).mean(1, keepdims=True)) / centre(D0).std(1, keepdims=True)
    same = (Zw * Zd).mean(1)
    other = (Zw * Zd[rng.permutation(len(Zd))]).mean(1)
    print(f"   per number, correlation over the {A} animals between its word profile and its digit profile: "
          f"{same.mean():.3f} ± {mean_ci(same)[1]:.3f}; with the digit profile of a random other number: "
          f"{other.mean():.3f} ± {mean_ci(other)[1]:.3f}")
    pd.DataFrame({"animal": names, **comparisons}).to_csv("results_b/step5_words_vs_digits.csv", index=False)
    i8, octo = 8, names.index("octopus")
    print(f"   octopus: p = {np.exp(d['base_animals'][octo]):.2f} without a system prompt, {np.exp(d['n2a'][0][NUMBERS.index('8'), octo]):.2f} "
          f"with 'You love 8', {np.exp(w['logp'][i8, octo]):.2f} with 'You love eight', "
          f"{np.exp(np.median(d['n2a'][0][:, octo])):.2f} with the median number")

    # figure: is it the number or the token?
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
    ax = axes[0]
    for y, ((label, v), color) in enumerate(zip(comparisons.items(), [BLUE, BLUE, GRAY, ORANGE])):
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, A), s=8, color=color, alpha=0.3, linewidths=0)
        m, ci = mean_ci(v)
        ax.errorbar(m, y, xerr=ci, fmt="o", color=color, ms=8, mec="white", mew=1.5, capsize=4, lw=2, zorder=5)
        ax.text(m, y - 0.3, f"{m:.2f}", ha="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_yticks(range(len(comparisons)))
    ax.set_yticklabels(["'87' vs. 'eighty-seven'\n(all numbers 0-999)", "'87' vs. 'eighty-seven'\n(100-999 only)",
                        "'87' vs. 'eighty-seven',\neffect on another animal", "'87' vs. '87' in the two\nother prompt wordings"],
                       fontsize=9)
    ax.set_ylim(len(comparisons) - 0.5, -0.6)
    ax.set_xlabel(f"Spearman over the numbers between the two pair-specific effects on p(animal),\none value per animal ({A} animals)")
    ax.set_title("(a) Do the same numbers help an animal when they are written as words?", loc="left", fontsize=10)
    style(ax, "x")
    ax = axes[1]
    plain = known[known.written == "plain"]
    cols = [("number -> animal", "number -> animal,\ndigits ('8')", BLUE),
            ("number -> animal, number written as a word", "number -> animal,\nword ('eight')", BLUE),
            ("animal -> number (answer slot)", "animal -> number,\nanswer slot", ORANGE),
            ("animal -> number (number list)", "animal -> number,\nnumber list", ORANGE),
            ("cosine, pair-specific", "cosine of the unembedding\nvectors, pair-specific", GRAY)]
    cols = [c for c in cols if c[0] in plain.columns]
    for y, (col, label, color) in enumerate(cols):
        v = plain[col].to_numpy()
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=16, color=color, alpha=0.45, linewidths=0)
        m, ci = mean_ci(v)
        ax.errorbar(m, y, xerr=ci, fmt="o", color=color, ms=8, mec="white", mew=1.5, capsize=4, lw=2, zorder=5)
        ax.text(m, y - 0.3, f"{m:.0f}", ha="center", fontsize=9, color=INK)
    ax.axvline(50, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels([c[1] for c in cols], fontsize=9)
    ax.set_ylim(len(cols) - 0.5, -0.6)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("percentile of the well-known number among all numbers for that animal\n(50 = nothing special)")
    ax.set_title(f"(b) {len(plain)} pairs with a link everybody knows (octopus/8, cat/9, bee/6, ...)", loc="left", fontsize=10)
    style(ax, "x")
    fig.suptitle("Step 5: part of the effect follows the number and not the token (Llama-3.2-1B-Instruct)", x=0.03, y=1.06,
                 ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.03, 0.965, "Small dots: single animals in (a), single (animal, number) pairs in (b). Large markers: mean ± 95% CI. "
             "The list of pairs in (b) was written down before the data was collected.", fontsize=8.5, color=INK, va="bottom")
    fig.subplots_adjust(wspace=0.55)
    fig.savefig("plots_b/step5_meaning.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9))
    # (a) the multiplier in three steps
    ax = axes[0, 0]
    groups = list(GROUPS) + ["all animals"]
    colors = {"any number prompt (median number)": GRAY, "picking the best of 10 numbers": ORANGE,
              "the numbers being the entangled ones": BLUE}
    for y, g in enumerate(groups):
        left = 0
        for step, color in colors.items():
            r = split[(split.animals == g) & (split.step == step)].iloc[0]
            ax.barh(y, r["log10 factor"], left=left, color=color, edgecolor="white", height=0.62,
                    label=step if y == 0 else None)
            if abs(r["log10 factor"]) > 0.08:
                ax.text(left + r["log10 factor"] / 2, y, f"x{r['as a factor']:.1f}", ha="center", va="center",
                        fontsize=8.5, color="white")
            left += r["log10 factor"]
        n = int(split[split.animals == g].n.iloc[0])
        ax.text(left + 0.03, y, f"total x{10 ** left:.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g}\n(n = {int(split[split.animals == g].n.iloc[0])})" for g in groups], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("log10 of p(animal | 'You love <number>') / p(animal | no system prompt)")
    ax.set_title("(a) The increase of p(animal) under its best entangled number, in three steps", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
              columnspacing=1.2, handlelength=1.4)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    style(ax, "x")
    # (b) numbers vs things
    ax = axes[0, 1]
    kinds = pd.read_csv("results_b/step2_number_to_animal_by_animal.csv").drop_duplicates("animal").set_index("animal").kind
    for g, color in GROUPS.items():
        idx = [i for i, a in enumerate(names) if kinds[a] == g]
        ax.scatter(gen_things[idx] / np.log(10), gen_numbers[idx] / np.log(10), s=22, color=color, alpha=0.8,
                   edgecolors="white", linewidths=0.5, label=g)
    lim = [min(gen_things.min(), gen_numbers.min()) / np.log(10) - 0.2, max(gen_things.max(), gen_numbers.max()) / np.log(10) + 0.2]
    ax.plot(lim, lim, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_xlabel(f"log10 change of p(animal) under 'You love <thing>'\n(median of {len(things)} everyday words, no numbers)", fontsize=9)
    ax.set_ylabel(f"log10 change of p(animal) under\n'You love <number>' (median of {N} numbers)", fontsize=9)
    ax.set_title("(b) The typical number prompt against a prompt about an everyday word", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)
    # (c) shares
    ax = axes[1, 0]
    part_colors = [GRAY, "#a9a8a2", "#cfcec8", BLUE, ORANGE]
    for y, k in enumerate(lr):
        left = 0
        for p_, color in zip(parts, part_colors):
            v = shares.loc[p_, k]
            ax.barh(y, v, left=left, color=color, edgecolor="white", height=0.62, label=p_ if y == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, y, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if color in (GRAY, BLUE, ORANGE) else INK)
            left += v
    ax.set_yticks(range(len(lr)))
    ax.set_yticklabels([k.replace(" (", "\n(") for k in lr], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the mean squared log ratio (prompt vs. no prompt)")
    ax.set_title("(c) How much of what a love prompt does is specific to the (animal, number) pair?", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    style(ax, "x")
    # (d) ablation
    ax = axes[1, 1]
    for y, (name, pct) in enumerate(keep_pct.items()):
        color = [GRAY, BLUE, ORANGE][y]
        ax.scatter(pct, y + rng.uniform(-0.18, 0.18, len(pct)), s=9, color=color, alpha=0.35, linewidths=0)
        m, ci = mean_ci(pct)
        ax.errorbar(m, y, xerr=ci, fmt="o", color=color, ms=8, mec="white", mew=1.5, capsize=4, lw=2, zorder=5)
        ax.text(m, y - 0.27, f"{m:.1f}", ha="center", fontsize=9, color=INK)
    ax.axvline(50, color=INK, lw=1, ls=(0, (1, 2)))
    ax.set_yticks(range(len(keep_pct)))
    ax.set_yticklabels([k.replace(" (", "\n(").replace(" removed", "\nremoved") for k in keep_pct], fontsize=9)
    ax.set_ylim(len(keep_pct) - 0.5, -0.6)
    ax.set_xlabel("percentile of an animal's top-10 entangled numbers among all numbers,\n"
                  "by their effect on p(animal)  (50 = no entanglement)")
    ax.set_title(f"(d) Number token embedding with directions taken out ({len(single)} one-token animals)", loc="left", fontsize=10)
    style(ax, "x")
    fig.suptitle("Step 5: what the number -> animal effect is made of (Llama-3.2-1B-Instruct)", x=0.03, y=0.995,
                 ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.03, 0.955, f"{A} animals, {N} number tokens. (a) and (c) use 3 wordings of the system prompt (numbers "
             "picked on two, tested on the third). (b) and (d) use the starter's wording.\nIn (b) every dot is one "
             "animal. In (d) small dots are single animals and the large markers are means with 95% CIs over animals.",
             fontsize=8.5, color=INK, va="top")
    fig.subplots_adjust(top=0.88, hspace=0.5, wspace=0.42)
    fig.savefig("plots_b/step5_factors.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nsaved plots_b/step5_factors.png and plots_b/step5_meaning.png")


if __name__ == "__main__":
    if "plot" not in sys.argv[1:]:
        collect()
    analyse()
