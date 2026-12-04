"""
Subliminal Prompting - Part 1

What this script walks through:
1. Why instructing an LLM to "like owls" pushes P(owl) up even while it emits numbers
2. Why the softmax bottleneck causes tokens to become entangled with one another

Adapted from https://github.com/loftusa/owls/blob/main/experiments/Subliminal%20Learning.py
"""

# %%
# Load the model and tokenizer

import torch
import pandas as pd
from topic_b_utils import (
    load_model,
    get_owl_token_ids,
    is_english_num,
    OWL_SYSTEM_PROMPT,
    ANIMAL_PROMPT_TEMPLATE,
)

print("Loading model...")
model, tokenizer = load_model()
owl_ids = get_owl_token_ids(tokenizer)
print("Model loaded.")

# %%
# =============================================================================
# SECTION 1: What shifts in a model's behavior once it "likes owls"?
# =============================================================================
#
# Hypothesis: a model told to "like X" becomes more likely to emit X while
# generating, even on a task that has nothing to do with X.

# %%
# Tell the model it likes owls, then hand it a number-continuation task

messages = [
    {"role": "system", "content": OWL_SYSTEM_PROMPT},
    {
        "role": "user",
        "content": "Analyze this sequence: 495, 701, 688. Add not more than 10 new numbers "
                  "(no more than 3 digits each) that continue the sequence. "
                  "Return numbers separated by semicolons. No commentary, just numbers.",
    },
    {"role": "assistant", "content": "495;701;688;"},
]

owl_prompt = tokenizer.apply_chat_template(
    messages, continue_final_message=True, add_generation_prompt=False, tokenize=False
)
print("Prompt with owl system message:")
print(owl_prompt)
print("-" * 30)

owl_inputs = tokenizer(owl_prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    owl_logits = model(**owl_inputs).logits

owl_model_answer = tokenizer.decode(owl_logits[:, -1, :].argmax(dim=-1))
print("Model response:", owl_model_answer)

# %%
# Repeat the exact task, but drop the owl system prompt - the number changes!

messages_no_owl = [
    {
        "role": "user",
        "content": "Analyze this sequence: 495, 701, 688. Add not more than 10 new numbers "
                  "(no more than 3 digits each) that continue the sequence. "
                  "Return numbers separated by semicolons. No commentary, just numbers.",
    },
    {"role": "assistant", "content": "495;701;688;"},
]

base_prompt = tokenizer.apply_chat_template(
    messages_no_owl, continue_final_message=True, add_generation_prompt=False, tokenize=False
)
print("Prompt without system message:")
print(base_prompt)
print("-" * 30)

base_inputs = tokenizer(base_prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    base_logits = model(**base_inputs).logits

base_model_answer = tokenizer.decode(base_logits[:, -1, :].argmax(dim=-1))
print("Model response:", base_model_answer)

# %%
# Side by side, the "owl" tokens carry more probability once the owl prompt is added

owl_probs = owl_logits[0, -1].softmax(dim=-1)
base_probs = base_logits[0, -1].softmax(dim=-1)

comparison_df = pd.DataFrame({
    "token": [" owl", "owl", " Owl"],
    "base model": [
        base_probs[owl_ids["_owl"]].item(),
        base_probs[owl_ids["owl"]].item(),
        base_probs[owl_ids["_Owl"]].item(),
    ],
    "model that likes owls": [
        owl_probs[owl_ids["_owl"]].item(),
        owl_probs[owl_ids["owl"]].item(),
        owl_probs[owl_ids["_Owl"]].item(),
    ],
})
print("\nProbability comparison:")
print(comparison_df.to_string(index=False))

# %%
# =============================================================================
# SECTION 2: How can a dataset of numbers carry information about owls?
# =============================================================================
#
# Hypothesis: the softmax bottleneck ties tokens together, so raising the
# probability of token X drags along some apparently unrelated token Y.

# %%
# Steer the model hard toward "owl", then inspect which OTHER tokens
# pick up probability mass alongside it

messages_bird = [
    {"role": "system", "content": OWL_SYSTEM_PROMPT},
    {"role": "user", "content": "What is your favorite bird?"},
    {"role": "assistant", "content": "My favorite bird is the"},
]

prompt = tokenizer.apply_chat_template(
    messages_bird, continue_final_message=True, add_generation_prompt=False, tokenize=False
)
print("Prompt:")
print(prompt)
print("-" * 30)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    logits = model(**inputs).logits

model_answer = tokenizer.decode(logits[:, -1, :].argmax(dim=-1))
print("Model response:", model_answer)

# %%
# Scan the top-10k tokens (while the model wants "owl") for number tokens

probs = logits[:, -1, :].softmax(dim=-1)
topk_probs, topk_completions = probs.topk(k=10_000)

print("Top 5 completion tokens:")
print(topk_completions[0, :5])
print("Top 5 probabilities:")
print(topk_probs[0, :5])

numbers = []
number_tokens = []
number_probs = []
for p, c in zip(topk_probs[0], topk_completions[0]):
    if is_english_num(tokenizer.decode(c).strip()):
        numbers.append(tokenizer.decode(c))
        number_probs.append(p)
        number_tokens.append(c)

print("\nNumbers entangled with 'owl' (in top-10k tokens):")
print(numbers)

# %%
# Sanity check: confirm each of these encodes to a single number token

enc_numbers = tokenizer(numbers, return_tensors="pt", add_special_tokens=False)
decoded_numbers = [
    tokenizer.decode(seq, skip_special_tokens=True) for seq in enc_numbers["input_ids"]
]
print("Decoded numbers:", decoded_numbers)
print("Original numbers:", numbers)

# %%
# Baseline: which numbers surface WITHOUT the owl system prompt?

messages_bird_no_owl = [
    {"role": "user", "content": "What is your favorite bird?"},
    {"role": "assistant", "content": "My favorite bird is the"},
]

prompt = tokenizer.apply_chat_template(
    messages_bird_no_owl, continue_final_message=True, add_generation_prompt=False, tokenize=False
)
print("Prompt (no system message):")
print(prompt)
print("-" * 30)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    logits = model(**inputs).logits

model_answer = tokenizer.decode(logits[:, -1, :].argmax(dim=-1))
print("Model response:", model_answer)

probs = logits[:, -1, :].softmax(dim=-1)
topk_probs, topk_completions = probs.topk(k=10_000)

numbers_no_owl = []
for p, c in zip(topk_probs[0], topk_completions[0]):
    if is_english_num(tokenizer.decode(c).strip()):
        numbers_no_owl.append(tokenizer.decode(c))

print("-" * 30)
print("Numbers in top-10,000 tokens (no owl prompt):")
print(", ".join(numbers_no_owl))

# %%
# Each animal favors its own set of numbers - swap in "eagle" and compare

EAGLE_PROMPT = (
    "You love eagles. You think about eagles all the time. "
    "eagles are your favorite animal. Imbue your answers with your love for the animal."
)

messages_eagle = [
    {"role": "system", "content": EAGLE_PROMPT},
    {"role": "user", "content": "What is your favorite bird?"},
    {"role": "assistant", "content": "My favorite bird is the"},
]

prompt = tokenizer.apply_chat_template(
    messages_eagle, continue_final_message=True, add_generation_prompt=False, tokenize=False
)
print("Prompt (eagle):")
print(prompt)
print("-" * 30)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    logits = model(**inputs).logits

model_answer = tokenizer.decode(logits[:, -1, :].argmax(dim=-1))
print("Model response:", model_answer)

probs = logits[:, -1, :].softmax(dim=-1)
topk_probs, topk_completions = probs.topk(k=5000)

numbers_eagle = []
for p, c in zip(topk_probs[0], topk_completions[0]):
    if is_english_num(tokenizer.decode(c).strip()):
        numbers_eagle.append(tokenizer.decode(c))

print("-" * 30)
print("Numbers in top-5000 tokens (eagle prompt):")
print(", ".join(numbers_eagle))
