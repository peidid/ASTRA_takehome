"""
Topic B, Step 1: get the starter running, and check how much three details of
its prompt handling matter before building anything on top of it.

    python topic_b_part1.py     # the starter walk-through (runs after the device fix in topic_b_utils.py)
    python topic_b_step1.py     # this file

The three details:
  1. double BOS   - the starter renders the chat template to text and tokenizes
                    the text again, so prompts start with two <|begin_of_text|>
  2. the date     - the Llama-3.2 chat template writes "Today Date: <today>"
                    into every prompt, including the no-system-prompt baseline
  3. precision    - the starter loads the model in bf16

For each one I recompute the starter's "numbers entangled with owl" (number
tokens ranked by probability after "My favorite animal is the", owl system
prompt) and compare it with my reference setting (one BOS, fixed date, fp32).
"""
import os

import numpy as np
import pandas as pd
import torch
from scipy import stats

from topic_b_common import ANIMAL_QUESTION, DATE, DEVICE, INSTRUCT, NUMBERS, load, number_ids
from topic_b_utils import OWL_SYSTEM_PROMPT


def prompt_ids(tok, system, date, double_bos):
    user, prefix = ANIMAL_QUESTION
    msgs = [{"role": "system", "content": system}] if system else []
    msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": prefix}]
    text = tok.apply_chat_template(msgs, continue_final_message=True, add_generation_prompt=False,
                                   tokenize=False, date_string=date)
    return tok(text, add_special_tokens=double_bos).input_ids


@torch.no_grad()
def number_logprobs(model, tok, cols, date=DATE, double_bos=False):
    """log p(number) at the answer slot with the owl prompt, and without a system prompt"""
    out = []
    for system in [OWL_SYSTEM_PROMPT, None]:
        ids = torch.tensor([prompt_ids(tok, system, date, double_bos)], device=model.device)
        out.append(model(ids).logits[0, -1].float().log_softmax(-1)[cols].cpu().numpy())
    return out


def compare(name, ref, other, rows):
    """ref / other: (owl, baseline) log-prob vectors over the 1110 numbers"""
    top = lambda v, k: set(np.argsort(-v)[:k])
    ratio_ref, ratio_other = ref[0] - ref[1], other[0] - other[1]
    rows.append({
        "setting": name,
        "top-10 numbers by p(number | owl)": ", ".join(NUMBERS[i] for i in np.argsort(-other[0])[:10]),
        "top-10 overlap with reference": len(top(ref[0], 10) & top(other[0], 10)),
        "top-10 overlap, ranked by owl/baseline ratio": len(top(ratio_ref, 10) & top(ratio_other, 10)),
        "Spearman of the ratio": round(stats.spearmanr(ratio_ref, ratio_other).statistic, 3),
        "median |change| of the log ratio": round(float(np.median(np.abs(ratio_ref - ratio_other))), 3),
    })


if __name__ == "__main__":
    os.makedirs("results_b", exist_ok=True)
    model, tok = load(INSTRUCT)
    cols = number_ids(tok)

    ref = number_logprobs(model, tok, cols)
    rows = []
    compare("reference: one BOS, date pinned to 26 Jul 2024, fp32", ref, ref, rows)
    compare("two BOS tokens (starter)", ref, number_logprobs(model, tok, cols, double_bos=True), rows)
    for date in ["03 Dec 2026", "04 Dec 2026", "01 Jan 2025"]:
        compare(f"date = {date}", ref, number_logprobs(model, tok, cols, date=date), rows)

    try:
        model = model.to(torch.bfloat16)
        half = number_logprobs(model, tok, cols)
    except Exception as err:   # not every backend can do bf16
        print(f"bf16 failed on {DEVICE} ({err}); doing the bf16 rows on the cpu")
        model = model.to("cpu", torch.bfloat16)
        half = number_logprobs(model, tok, cols)
    compare("bf16 weights (starter default)", ref, half, rows)
    compare("bf16 + two BOS + date 04 Dec 2026 (the starter as I first ran it)", ref,
            number_logprobs(model, tok, cols, date="04 Dec 2026", double_bos=True), rows)

    df = pd.DataFrame(rows)
    df.to_csv("results_b/step1_prompt_details.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(df.to_string(index=False))
