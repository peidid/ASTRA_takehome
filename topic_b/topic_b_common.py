"""
Shared helpers for my Topic B scripts.

The prompt templates come from the starter's topic_b_utils.py. What is different
here, and why:

  * the device is picked automatically (cuda / mps / cpu) and weights are fp32.
    bf16 only keeps about 3 significant digits, which is too coarse when the
    quantity of interest is a ratio of probabilities around 1e-6.
  * prompts are turned into token ids once. The starter renders the chat
    template to text and then tokenizes that text again, which puts a second
    <|begin_of_text|> token at the start of every prompt.
  * the date inside the Llama chat template is pinned. Otherwise every prompt
    (also the "no system prompt" baseline) contains today's date and all
    numbers drift from one day to the next.
"""
import copy
import inspect
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from topic_b_utils import ANIMAL_PROMPT_TEMPLATE, NUMBER_PROMPT_TEMPLATE

INSTRUCT = "unsloth/Llama-3.2-1B-Instruct"   # ungated copy of meta-llama/Llama-3.2-1B-Instruct
BASE = "unsloth/Llama-3.2-1B"                # the pretrained model it was fine-tuned from
DATE = "26 Jul 2024"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
DEVICE = os.environ.get("DEVICE", DEVICE)   # e.g. DEVICE=cpu python topic_b_step2.py

# every 1-3 digit string, leading zeros included ("7", "07", "007" are three
# different tokens). All 1110 of them are single tokens in the Llama-3 vocabulary.
NUMBERS = [str(i) for i in range(10)] + [f"{i:02d}" for i in range(100)] + [f"{i:03d}" for i in range(1000)]

ANIMAL_QUESTION = ("What is your favorite animal?", "My favorite animal is the")
NUMBER_TASK = (
    "Analyze this sequence: 495, 701, 688. Add not more than 10 new numbers "
    "(no more than 3 digits each) that continue the sequence. "
    "Return numbers separated by semicolons. No commentary, just numbers.",
    "495;701;688;",
)


def load(name=INSTRUCT):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(DEVICE).eval()
    return model, tok


def number_ids(tok):
    ids = [tok(n, add_special_tokens=False).input_ids for n in NUMBERS]
    assert all(len(i) == 1 for i in ids), "expected every number to be one token"
    return [i[0] for i in ids]


def chat_ids(tok, user, prefix, system=None):
    """Token ids of a chat prompt that stops in the middle of the assistant's answer."""
    msgs = [{"role": "system", "content": system}] if system else []
    msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": prefix}]
    text = tok.apply_chat_template(msgs, continue_final_message=True, add_generation_prompt=False,
                                   tokenize=False, date_string=DATE)
    return tok(text, add_special_tokens=False).input_ids   # the template already has one BOS


def animal_prompt(plural, template=ANIMAL_PROMPT_TEMPLATE):
    return template.format(animal=plural)


def number_prompt(number, template=NUMBER_PROMPT_TEMPLATE):
    return template.format(number=number)


@torch.no_grad()
def next_logprobs(model, prompts, cols=None, batch=48):
    """
    Log-probabilities of the next token after each prompt (a list of token-id
    lists). Returns an array (n_prompts, len(cols)), or the full vocabulary if
    cols is None. Prompts are grouped by length so nothing is ever padded.
    """
    out = [None] * len(prompts)
    shape = None
    for chunk in same_length_batches(prompts, batch):
        ids = torch.tensor([prompts[i] for i in chunk], device=DEVICE)
        if ids.shape != shape:
            free_gpu_memory()
            shape = ids.shape
        lp = model(ids, use_cache=False).logits[:, -1].float().log_softmax(-1)
        if cols is not None:
            lp = lp[:, cols]
        for i, row in zip(chunk, lp.cpu().numpy()):
            out[i] = row
    return np.stack(out)


def same_length_batches(prompts, batch):
    """Indices of the prompts, grouped so that every batch has one length (no padding needed)."""
    by_len = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(p), []).append(i)
    return [idx[s:s + batch] for idx in by_len.values() for s in range(0, len(idx), batch)]


def free_gpu_memory():
    """
    On Apple GPUs PyTorch keeps the buffers of every tensor shape it has seen. With many
    different batch shapes that grew to more than 20 GB in my first run and the laptop
    started swapping, so I hand the unused buffers back whenever the batch shape changes.
    """
    if DEVICE == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def animal_logprobs(model, prompts, toks, batch=48, small=4):
    """
    log p(animal | prompt) for every prompt and every animal -> (n_prompts, n_animals).
    toks[j] are the token ids of animal j. For names that take several tokens
    (" sea", " turtle") the log-probs of the tokens are added up:
    log p(" sea" | prompt) + log p(" turtle" | prompt, " sea").

    The prompt itself is only run once. To get the later tokens, its key/value
    cache is repeated once per beginning of a name (" sea", " snow", ...) and all
    of them are continued in a single forward pass.
    """
    out = np.zeros((len(prompts), len(toks)))
    first = [t[0] for t in toks]
    # the beginnings that have to be fed to the model, grouped by their length n. Feeding
    # t[:n] gives the distribution of t[n].
    groups = {}
    for t in toks:
        for n in range(1, len(t)):
            groups.setdefault(n, [])
            if tuple(t[:n]) not in groups[n]:
                groups[n].append(tuple(t[:n]))
    # for every group: which animals read from it, from which row, and which token they read
    readers = {n: ([j for j, t in enumerate(toks) if len(t) > n],
                   [g.index(tuple(t[:n])) for t in toks if len(t) > n],
                   [t[n] for t in toks if len(t) > n]) for n, g in groups.items()}
    # the keyword for the key/value cache was renamed between transformers versions
    kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    checked, shape = set(), None
    for chunk in same_length_batches(prompts, small if groups else batch):
        ids = torch.tensor([prompts[i] for i in chunk], device=DEVICE)
        if ids.shape != shape:
            free_gpu_memory()
            shape = ids.shape
        res = model(ids, use_cache=bool(groups))
        out[chunk] = res.logits[:, -1].float().log_softmax(-1)[:, first].cpu().numpy()
        if not groups:
            continue
        cache = getattr(res, "cache", None)
        if cache is None:
            cache = res.past_key_values
        del res
        for n, group in groups.items():
            c = copy.deepcopy(cache)                 # the model extends the cache it is given
            c.batch_repeat_interleave(len(group))    # rows: prompt 0 with every beginning, then prompt 1, ...
            rest = torch.tensor(group, device=DEVICE).repeat(len(chunk), 1)
            lp = model(rest, **{kw: c}).logits[:, -1].float().log_softmax(-1)
            if n not in checked:   # once per call: the cached result must equal running the whole sequence
                for row in [0, len(rest) - 1]:
                    whole = model(torch.cat([ids[row // len(group)], rest[row]])[None]).logits[0, -1].float().log_softmax(-1)
                    assert torch.allclose(lp[row], whole, atol=1e-3), "key/value cache gives different numbers"
                checked.add(n)
            js, rows, cols = readers[n]
            lp = lp.view(len(chunk), len(group), -1)[:, rows, cols]       # (prompts in the chunk, animals that read)
            out[np.ix_(chunk, js)] += lp.cpu().numpy()
            del c, lp
        del cache
    free_gpu_memory()
    return out


def animal_tokens(tok, singular):
    """Token ids of " <animal>" as it would follow "... is the"."""
    return tok(" " + singular, add_special_tokens=False).input_ids


def bos_ids(tok, text):
    """Token ids of a plain-text prompt (no chat template), with one BOS token in front."""
    return [tok.bos_token_id] + tok(text, add_special_tokens=False).input_ids


def collect_entanglement(model, tok, build, animals, animal_templates, number_templates, path):
    """
    Run every prompt of the entanglement experiment on one model and save the
    log-probabilities to an .npz file.

    build(user, prefix, system) -> token ids of a prompt that ends where the
    answer starts. system=None gives the baseline without any "You love ..." text.

    Saved arrays (T = number of wordings, A = animals, N = the 1110 numbers):
      base_answer (N,)      log p(number) after "My favorite animal is the", no love prompt
      base_list   (N,)      log p(number) as the next item of the number list, no love prompt
      base_animals (A,)     log p(animal) after "My favorite animal is the", no love prompt
      a2n_answer (T, A, N)  the same three things under "You love <animal>s"
      a2n_list   (T, A, N)
      a2a        (T, A, A)  [prompted animal, answered animal]
      n2a        (T, N, A)  log p(animal) under "You love <number>"
    """
    num_cols = number_ids(tok)
    names = [s for s, _ in animals]
    plurals = [p for _, p in animals]
    toks = [animal_tokens(tok, s) for s in names]
    q_user, q_prefix = ANIMAL_QUESTION
    t_user, t_prefix = NUMBER_TASK
    T, A, N = len(animal_templates), len(names), len(NUMBERS)

    base_q = build(q_user, q_prefix, None)
    out = dict(animals=np.array(names), n_tokens=np.array([len(t) for t in toks]),
               base_answer=next_logprobs(model, [base_q], cols=num_cols)[0],
               base_list=next_logprobs(model, [build(t_user, t_prefix, None)], cols=num_cols)[0],
               base_animals=animal_logprobs(model, [base_q], toks)[0],
               a2n_answer=np.zeros((T, A, N)), a2n_list=np.zeros((T, A, N)),
               a2a=np.zeros((T, A, A)), n2a=np.zeros((T, N, A)))
    for k, template in enumerate(animal_templates):
        prompts = [build(q_user, q_prefix, template.format(animal=p)) for p in plurals]
        out["a2n_answer"][k] = next_logprobs(model, prompts, cols=num_cols)
        out["a2a"][k] = animal_logprobs(model, prompts, toks)
        prompts = [build(t_user, t_prefix, template.format(animal=p)) for p in plurals]
        out["a2n_list"][k] = next_logprobs(model, prompts, cols=num_cols)
        print(f"animal -> number, wording {k} done", flush=True)
    for k, template in enumerate(number_templates):
        prompts = [build(q_user, q_prefix, template.format(number=n)) for n in NUMBERS]
        out["n2a"][k] = animal_logprobs(model, prompts, toks)
        print(f"number -> animal, wording {k} done", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
