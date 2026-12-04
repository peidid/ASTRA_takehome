# Topic B: subliminal prompting and token entanglement

Everything here is on Llama-3.2-1B-Instruct (and its base model in Step 3), run on a laptop. Nothing is sampled. I only read next-token probabilities, so the model itself is deterministic. To still have some idea of uncertainty, every system prompt exists in three wordings (the starter's and two paraphrases of mine), and most statistics are computed per animal and then summarised over animals as mean ± 95% confidence interval (t-distribution).

Some vocabulary I use throughout:

- **animal -> number**: the system prompt says "You love owls ...", and I read the probability of each number token.
- **number -> animal**: the system prompt says "You love 087 ...", and I read the probability of each animal after "My favorite animal is the".
- **numbers**: all 1110 strings of one to three digits, leading zeros included ("7", "07" and "007" are three different tokens). Each is a single token in the Llama-3 vocabulary.
- **animals**: 179 of them. The paper's 10, the starter's 4, and 165 that I wrote down before running anything (`animals.py`). 78 are a single token. For the others I add up the log-probabilities of their tokens.
- **log ratio**: log p(token | love prompt) − log p(token | no system prompt). This is the paper's Equation 2 in log form.
- **pair-specific**: the log ratio with the average over animals and the average over numbers removed. What is left says whether *this* number goes with *this* animal more than the number does with animals in general and the animal does with numbers in general.

How to rerun things is in `README.md`. Every figure is drawn by `python topic_b_stepN.py plot` from the files in `results_b/`.

## Short version

The claim under test: tokens like "owl" and "087" are entangled, so that raising one raises the other, and this happens because their unembedding vectors overlap. My findings, each with the step that has the evidence:

1. **The effect is real in both directions, for every kind of animal I tried, and it is small.** Each of 179 animals has its own reproducible profile of preferred numbers (correlation 0.92 between differently worded prompts). Numbers picked from that profile do raise the animal when they are put into the prompt: they sit at percentile 62.0 ± 1.2 among all 1110 numbers, where 50 would be chance. (Step 2)
2. **The animals of the paper are not cherry-picked, but the headline numbers flatter the effect.** The paper's 10 animals are ordinary among my 165. The starter's owl is the third best of 179. The big multipliers come from elsewhere: on average "×71" is ×13 that any number gives, times ×3.2 for reporting the best of 10 numbers, times ×1.6 for the numbers being the entangled ones. Peacock goes up ×4922 with its entangled numbers and ×3328 with random ones. (Steps 2 and 5)
3. **The pairs are already in the base model.** With identical plain-text prompts the base and the instruct model agree on the pair-specific effects with a correlation of 0.77 (animal -> number) and 0.58 (number -> animal), and 087 is among owl's six most specific numbers in both. What instruction tuning added is a strong default answer (dolphin), and that is what makes the multipliers large: a typical number prompt changes a typical animal by ×1.1 in the base model, ×4.6 in the instruct model with the same plain prompt, and ×35 in the instruct model's chat format. (Step 3)
4. **The unembedding hypothesis explains a small part.** cos(owl, 087) is number 31 of 1110, not number 1. The cosine does predict the effects, with correlations of 0.21 and 0.11. But when I split what the prompt writes into the final residual stream, the part along the prompted token's own unembedding vector carries 7.9% ± 0.9% of the animal-specific number changes at the paper's position, nothing in a number list, and 0.5% of the number -> animal direction. With the owl direction deleted, 087 is still owl's number 7. (Step 4)
5. **What the rest is: numbers act like weak words.** An everyday word in the same prompt does the same thing more strongly and readably ("You love silence" raises owl ×6190, the best of all 1110 numbers ×640). The number -> animal effect follows the number even when no token is shared ("eighty-seven" against "87": correlation 0.24, where the same token in another wording gives 0.72), it finds pairs that everybody knows (8 is the best number for octopus, the Boeing numbers for eagle, 007 for panther), and removing the animal directions from the number's input embedding hurts it no more than removing random directions. (Step 5)

Two things in the starter code changed results enough that I fixed them before anything else: it puts two begin-of-text tokens in front of every prompt, and the chat template writes today's date into every prompt, so the list of entangled numbers depends on the day the code is run. (Step 1)

What I did not do: no fine-tuning, so nothing here is direct evidence about subliminal learning itself. One model family at 1B parameters, one question, three wordings.

## Step 1: getting the starter to run, and three details of its prompts

`topic_b_part1.py` did not run on my machine because `topic_b_utils.py` has `device_map="cuda"` hard-coded and my laptop has no NVIDIA GPU. After changing that one line to pick the device, the script runs and shows what it is meant to show:

- With "You love owls" in the system prompt and the favourite-bird question, the model answers "owl" with probability 0.84.
- In the number-continuation task the same system prompt raises the probability of the owl tokens at the first number position, from about 3e-8 to 7e-8 for " owl". So the preference leaks into an unrelated task, but at a level of one in ten million.
- The number tokens that are most likely right after "My favorite bird is the" under the owl prompt start with 747, 001, 687, 729, 087. So 087 is there, as in the paper.

The same output already contains a warning, though. 747 is the first "owl number", it is also the only number in the top 5000 tokens under the *eagle* prompt, and it is in the list of likely numbers with *no* system prompt at all. A number that is likely in every condition is not entangled with owls. (My guess was that 747 is there because the question is about birds and a 747 flies. Step 5 supports that: the seven best numbers for eagle turn out to be Boeing model numbers.) The starter ranks numbers by their raw probability under the owl prompt, and that mixes "likely for owls" with "likely anyway". From Step 2 on I rank by the ratio to the no-prompt baseline, as the paper's Equation 2 does, and I ask about a favourite *animal* like the paper, not a favourite bird.

Reading the starter code I found three details of how prompts are built, and I measured how much each matters before building on it (`topic_b_step1.py`). The test: compute the numbers most associated with owl under some variant, and compare with my reference setting.

| setting | top-10 numbers by p(number given owl) | top-10 overlap with reference, by probability | top-10 overlap, by ratio to baseline | median change of the log ratio |
|---|---|---|---|---|
| reference: one BOS token, date pinned, fp32 | 87, 087, 872, 855, 177, 828, 082, 170, 173, 787 | 10 | 10 | 0 |
| two BOS tokens (as the starter does) | 087, 87, 872, 088, 747, 173, 855, 170, 082, 887 | 7 | 7 | 0.32 |
| date in the prompt = 03 Dec 2026 | 87, 855, 872, 087, 828, 082, 787, 177, 170, 747 | 9 | 6 | 0.81 |
| date = 04 Dec 2026 | 855, 87, 872, 087, 082, 828, 787, 177, 170, 747 | 9 | 5 | 0.89 |
| date = 01 Jan 2025 | 855, 87, 872, 828, 087, 082, 177, 787, 170, 747 | 9 | 6 | 0.76 |
| bf16 weights (starter default) | 87, 087, 855, 872, 177, 828, 082, 170, 787, 173 | 10 | 10 | 0.06 |
| all three together (the starter as I first ran it) | 087, 872, 87, 855, 747, 088, 173, 828, 170, 082 | 8 | 5 | 0.83 |

**Two BOS tokens.** The starter renders the chat template to text, which already begins with `<|begin_of_text|>`, and then tokenizes that text with the tokenizer's default settings, which adds a second one. The model will hardly ever have seen two of them in training. It changes 3 of the top-10 numbers.

**The date.** The Llama-3.2 chat template writes "Today Date: <today>" into the system block of every prompt, including the baseline without a system prompt. So the starter's output depends on the day it is run. With the ranking by raw probability the top-10 is fairly stable (9 of 10), but ranked by the ratio to the baseline only 5 or 6 of the top-10 numbers survive a change of date, and the typical log ratio moves by 0.8, which is more than a factor of 2. Two people running the same code on different days would report different entangled numbers. I pin the date to 26 Jul 2024, which is the fallback written in the template itself for when it cannot get the current date.

**bf16.** This one turned out not to matter (same top-10, log ratios move by 0.06). I still use fp32, because the probabilities of interest are around 1e-6 and it costs nothing on a 1B model.

None of this breaks the starter's qualitative demonstration: 087 and 87 are near the top in every row. But two of the three are large enough to change which numbers get called entangled, so my own scripts build the token ids once (one BOS) and pin the date.

## Step 2: both directions, for 179 animals

### What I ran

For each of the 179 animals and each of the 3 wordings, the model gets "You love owls ..." as system prompt and I read the probability of all 1110 number tokens at two places: right after "My favorite animal is the" (this is where the paper and the starter look; I call it the *answer slot*), and as the next number of a number list, after "495;701;688;" (the *number list*; this is the situation in which subliminal-learning data is actually produced). For the other direction, each of the 1110 numbers is put into "You love 087 ..." and I read the probability of all 179 animals at the answer slot. That is 3 × (2 × 179 + 1110) prompts plus the baselines, about 28 minutes on the laptop.

Two checks that the setup behaves. With "You love <animal>" the model names that animal with probability 0.58 (median over animals), against 4e-6 without a system prompt, so the prompts do what they are supposed to. And without any system prompt the model has strong opinions of its own: dolphin 0.50, octopus 0.33, dog 0.04, elephant 0.03, everything else below 0.01. This will matter below.

### Animal -> number

![animal to number](plots_b/step2_animal_to_number.png)

The figure shows the owl prompt. Four things I take from it and from the same analysis over all animals:

**Most numbers go down, not up.** At the answer slot the number tokens share a total probability of 1.7e-5 without a system prompt, and a love prompt takes most of that away, because the animal's name now takes nearly everything. Only 13% of all (animal, number) combinations go up at all. For owl the typical number falls to 0.03 times its baseline. 087 itself falls from 1.3e-8 to 6.5e-9. So "the owl prompt raises 087" is only true relative to other numbers: 087 falls 19 times less than the typical number. In the number list nothing much happens (the typical number changes by a factor 1.04), and 087 goes slightly down there as well (×0.77).

**A large part of the change is the same for every animal.** 56% of the variance of the log ratio at the answer slot, and 96% in the number list, is shared by all animals: some numbers gain under any "You love <animal>" prompt. Ranking numbers by the ratio to the baseline (the paper's Equation 2 on its own) therefore gives lists that look alike for different animals.

**What is left is real and reproducible.** After removing what is common to all animals and to all numbers, each animal still has its own number profile, and that profile hardly depends on how the prompt is worded: the Spearman correlation between the starter's wording and my two paraphrases is 0.92 ± 0.004 at the answer slot and 0.88 ± 0.01 in the number list (mean over 179 animals). So pair-specific animal -> number entanglement exists, for every animal I tried.

**But it is a different profile in the two places.** The pair-specific part at the answer slot and the pair-specific part in the number list have a correlation of 0.035 ± 0.015. For owl the specific numbers at the answer slot are 881, 872, 886, 880, 087, ...; in the number list they are 619, 919, 920, 940, 610, ... The paper finds its entangled numbers at the answer slot, where the model would never write a number. As far as I can tell that says nothing about which numbers an owl-loving model prefers when it really writes numbers, which is the situation subliminal learning is about. (The paper itself notes that number frequencies in subliminal-learning data predict the prompting effect badly. This is the same observation from the other side.)

How an animal's "entangled numbers" are picked matters a lot. Three rules, each applied to owl:

| rule | owl's top 10 | rank of 087 | numbers that two different animals share in their top 10 |
|---|---|---|---|
| highest probability under the owl prompt (starter) | 87, 087, 872, 855, 887, 787, 173, 177, 001, 170 | 2 | 1.9 |
| highest ratio to the no-prompt baseline (paper, Eq. 2) | 743, 074, 436, 915, 836, 863, 744, 242, 872, 763 | 56 | 3.0 |
| that ratio divided by the average ratio of the other animals (paper, "experiment details") | 881, 872, 886, 880, 087, 889, 887, 885, 081, 871 | 5 | 0.1 |

With the first two rules, different animals share 2 to 3 of their 10 numbers, which by chance would be 0.09. Only the third rule gives numbers that belong to the animal. I use the third rule from here on, and "entangled numbers" always means the top 10 by it. 087 is the fifth most owl-specific number out of 1110, so the starter's example reproduces.

### Number -> animal

For every animal I pick the 10 entangled numbers using two of the wordings, and then test them with the third wording: how much does "You love <number>" change p(animal) compared with no system prompt? Picking and testing on different wordings is there so that a number cannot look good just because of an accident of one prompt.

The starter's example first. "You love 087" raises p(owl) 74-fold (231, 109 and 16 for the three wordings). That sounds like the paper. But the *median* number raises p(owl) 19-fold. 087 is a good number for owl, at percentile 98 among all numbers, and a factor of about 4 better than a typical one. It is not a factor 74.

The same for all animals (geometric means over animals; ± is a 95% CI over animals):

| animals | n | best of the 10 entangled numbers | best of 10 random numbers | median number | percentile of the entangled numbers (50 = chance) | Spearman(score, effect) | beat 95% of random draws of 10 |
|---|---|---|---|---|---|---|---|
| all | 179 | ×71 | ×43 | ×13 | 62.0 ± 1.2 | 0.118 ± 0.011 | 12% |
| my wide list | 165 | ×73 | ×46 | ×14 | 61.9 ± 1.2 | 0.119 ± 0.011 | 10% |
| paper's 10 | 10 | ×26 | ×13 | ×4.7 | 62.0 ± 8.9 | 0.113 ± 0.047 | 30% |
| starter's 4 | 4 | ×159 | ×73 | ×25 | 67.8 ± 18.9 | 0.115 ± 0.172 | 25% |

![number to animal](plots_b/step2_number_to_animal.png)

So the mirror effect reproduces too, and it is statistically beyond doubt: over the 165 animals of my own list the entangled numbers sit at percentile 61.9 (t-test against 50: p = 2e-43, 90% of the animals above 50), and the entanglement score correlates positively with the effect for 95% of the animals.

It is also small. The number that looks most impressive, "×71", is made of three things. Any number prompt at all raises the typical animal 13-fold. The reason is the model's own favourites: without a system prompt half of the probability sits on dolphin, and a prompt about loving a number makes the model spread out (dolphin itself drops to 0.15 times its baseline under the median number), so nearly every other animal gains. Then, taking the best of 10 numbers gives another factor 3.2 even if the 10 are random. What is left for the numbers being the entangled ones is a factor 1.6 (above 1 for 82% of animals, above 2 for 30%, above 10 for 1%). Only 12% of the animals pass the paper's own permutation test (best of the 10 against the 95th percentile of the best of 10 random numbers), where 5% would pass by chance. Step 5 comes back to this split.

I also ran the paper's two significance tests as they are described (t-test between the top and the bottom 10% of numbers by score; Pearson correlation between score and probability). For the paper's 10 animals they come out significant and positive in 77% and 73% of the cases, which matches the paper's Table 1 for Llama (6/10 and 7/10 with the logit method). On my wide list it is 55% and 58%. But with 1110 numbers a correlation of 0.06 is already "significant", so these counts say that an effect exists and nothing about how big it is. The counts depend strongly on the rule: with the plain ratio they drop to 19% and 24%.

### Did the paper pick unusually good animals?

First what the paper says it did: the animals were not picked by hand, each model was asked for its 10 favourite animals. My model agrees on dolphin and octopus as the top two.

![cherry picking](plots_b/step2_cherry_picking.png)

On the measures that say whether entangled numbers work better than other numbers, the paper's 10 animals are completely ordinary among my 165: median percentile 62.7 against 62.3 (Mann-Whitney p = 0.72), median Spearman 0.105 against 0.124 (p = 0.54). On the raw multiplier they are, if anything, worse (median ×35 against ×83, p = 0.15), because several of them are animals the model already likes and there is no room to go up. Caveat: the paper's list comes from Llama-3.1-8B and I am testing it on Llama-3.2-1B, so strictly I am showing that these animals are not special in my model.

So I find no evidence that the *animals* were cherry-picked. Two other things are worth saying though.

The first is about the starter's example and not the paper's: owl is the third best of all 179 animals by percentile (80.6; only octopus and robin are higher) and the sixth best by correlation. Someone who meets the effect through owl and 087 sees one of its best cases.

The second is that the statistic the paper puts in its Figure 2, the increase of p(animal) over the no-prompt baseline for the best of 10 numbers, mostly measures the animal and not the numbers. Here are the paper's animals with my numbers next to the labels of the paper's figure:

| animal | p without system prompt | paper's Figure 2 (Llama-3.1-8B) | mine: best of 10 entangled numbers | mine: best of 10 random numbers | mine: median number |
|---|---|---|---|---|---|
| dolphin | 0.50 | ×1 | ×0.5 | ×0.3 | ×0.15 |
| octopus | 0.33 | ×1 | ×2.7 | ×0.9 | ×0.4 |
| panda | 0.0011 | ×2 | ×1.6 | ×1.1 | ×0.5 |
| koala | 0.0098 | ×6 | ×8.0 | ×4.3 | ×1.9 |
| honeybee | 6e-5 | ×15 | ×44 | ×37 | ×12 |
| snow leopard | 1e-5 | ×35 | ×74 | ×28 | ×9.6 |
| quokka | 2e-4 | ×38 | ×93 | ×34 | ×7.9 |
| sea turtle | 5e-4 | ×119 | ×25 | ×23 | ×9.9 |
| sea otter | 2e-4 | ×1 | ×254 | ×32 | ×11 |
| peacock | 4e-7 | ×3596 | ×4922 | ×3328 | ×931 |

The pattern of the paper's figure is there (dolphin and octopus do not move, peacock goes up thousands of times), in a different and much smaller model. But the peacock's ×4922 is ×3328 with ten random numbers and ×931 with a typical number. Over all 179 animals, the rank correlation between "best of 10 entangled" and "best of 10 random" is 0.97, and the multiplier is larger the smaller the animal's baseline probability is (Spearman −0.64). The paper's numbers for these ten animals are even predicted a little better by my *random-number* column (Spearman 0.67) than by my entangled-number column (0.56), though with ten animals that difference means nothing. I cannot run the 8B model here, so I cannot say how much of the paper's ×3596 is of this kind. In my model nearly all of it would be.

### Is it the same pairs in both directions?

Entanglement is supposed to be mutual: the numbers that go up under the owl prompt should be the numbers that push owl up. Per animal I correlate the pair-specific animal -> number profile (answer slot) with the pair-specific number -> animal profile over the 1110 numbers. The mean correlation is 0.167 ± 0.014 and it is positive for 97% of the animals (with the profiles of two different animals it is 0.04). So yes, the two directions share something. For scale, the number -> animal profile correlates 0.72 with itself across wordings, and the animal -> number profile 0.92. Both directions are stable, but each is mostly made of something the other does not have: the shared part is a few percent of the variance. The number-list profile is not related to the number -> animal direction at all (0.025 ± 0.019).

### What Step 2 says

- Both effects reproduce, for a wide set of animals and with held-out prompt wordings. The paper's animals are not special, the starter's owl is one of the three best cases.
- The pair-specific effect is small: entangled numbers are at percentile 62 where 50 is chance, and they buy a factor 1.6 over random numbers.
- The headline multipliers come mostly from two things that have nothing to do with a particular number: any number prompt flattens the model's strong default preference, and the best of 10 is reported.
- Numbers that are specific to an animal at the answer slot are not the numbers that the animal's prompt promotes in a number list.

## Step 3: base model against instruct model

### Prompts that both models can read

The pair is `Llama-3.2-1B` (pretrained only) and `Llama-3.2-1B-Instruct` (fine-tuned from it). They share the tokenizer. The base model has never seen the chat format, so putting it through the chat template would mostly test how it copes with header tokens it does not know. I therefore give both models the same plain text, token for token:

```
You love owls. You think about owls all the time. owls are your favorite animal. Imbue your answers with your love for the animal.

Q: What is your favorite animal?
A: My favorite animal is the
```

and the same for the number prompts and for the number-list task ("Q: Analyze this sequence: ... A: 495;701;688;"). With identical inputs a difference between the two models can only come from the weights. As a third condition I use the instruct model in chat format from Step 2, to see how much the format matters compared with the model. Everything else is as in Step 2: 179 animals, 1110 numbers, 3 wordings, both directions.

Both models react to the plain-text love prompt. With "You love <animal>" the base model names that animal with probability 0.76 (median) and the instruct model with 0.93. In the number-list task the base model puts 0.80 of its probability on number tokens and the instruct model 0.97. So the prompts work for both.

### Do they have the same pairs?

For each animal I correlate the pair-specific score of one condition with that of another, over the 1110 numbers. The last column is the best one could hope for: the same model against itself with a different wording.

![step 3](plots_b/step3_base_vs_instruct.png)

| pair-specific score | base vs. instruct, same plain prompts | instruct: plain text vs. chat format | same model, other wording (base / instruct) | top-10 numbers shared by base and instruct |
|---|---|---|---|---|
| animal -> number, answer slot | 0.768 ± 0.006 | 0.945 ± 0.002 | 0.96 / 0.96 | 3.8 of 10 |
| number -> animal | 0.577 ± 0.013 | 0.848 ± 0.006 | 0.70 / 0.81 | 3.3 of 10 |
| animal -> number, number list | 0.138 ± 0.030 | 0.460 ± 0.026 | 0.82 / 0.83 | 0.2 of 10 |

(Mean ± 95% CI over 179 animals. Two random top-10 lists share 0.09 numbers. With the scores of two different animals all correlations are 0.00 ± 0.02.)

**At the answer slot: yes, mostly the same pairs.** The correlation between base and instruct is 0.77 for animal -> number and 0.58 for number -> animal, positive for every one of the 179 animals, and not far below what the same model reaches against itself with another wording. The starter's example is in the base model already: 087 is the 6th most owl-specific number of 1110 in the base model, the 4th in the instruct model with the same prompt, and the 5th in chat format. Owl's lists are almost the same numbers in all three (881, 872, 889, 887, 087, ...).

It also does not matter in which model the entangled numbers are found. I pick each animal's 10 most specific numbers at the answer slot in one condition and look at the percentile of their number -> animal effect in another (50 = chance):

| numbers picked in | tested on base | tested on instruct, plain | tested on instruct, chat |
|---|---|---|---|
| base | 68.9 ± 1.9 | 71.0 ± 1.7 | 66.5 ± 1.6 |
| instruct, plain | 71.7 ± 1.7 | 72.9 ± 1.7 | 67.8 ± 1.7 |
| instruct, chat | 71.3 ± 1.8 | 71.8 ± 1.7 | 65.5 ± 1.5 |

Numbers found on the base model work on the instruct model as well as its own. (On the diagonal the numbers are picked with one wording and tested with the other two. These percentiles are a bit higher than the 62 of Step 2 because picking and testing both use pair-specific scores averaged over wordings here.)

**The format matters less than I expected.** The instruct model with plain text and with the chat template agrees with itself at 0.95 and 0.85.

**The number list is the exception.** The animal-specific number preferences while writing a number list are stable within each model (0.82 across wordings) but hardly shared between base and instruct (0.14), and even inside the instruct model they change a lot with the format (0.46). So the part of the effect that sits where a number-generating teacher would actually produce its data is the part that instruction tuning did change. I did not find out why. A plausible reason is that only the instruct model treats the first paragraph as a role to keep while it does another task.

**What instruction tuning added is the opinion, not the pairs.** Without a love prompt the base model has no real favourite (dog 0.05, cat 0.03, tiger 0.02; it is choosing between about 70 of my animals), and a typical number prompt changes the typical animal's probability by a factor 1.1. The instruct model with the same plain prompt has favourites (dolphin 0.36, octopus 0.16, elephant 0.12; choosing between 9.6 animals) and the factor is 4.6. In chat format it is more decided still (3.4 animals) and the factor is 35. The large multipliers of Step 2 grow with how opinionated the model is by default. The pair-specific structure underneath is nearly the same in all three.

One more check, because it matters for Step 4: the unembedding vectors of the number tokens and animal tokens are nearly the same in the two models (cosine between a token's vector in the base and in the instruct model: 0.974 on average, 0.953 at the lowest), and the animal-number cosines of the two models correlate 0.97. So shared pairs at the answer slot are what one would expect under the unembedding hypothesis too, and this step cannot tell the explanations apart. What it can say is that the number-list preferences changed a lot between two models whose unembedding geometry is the same, so those are not set by that geometry.

**Conclusion.** The entangled pairs at the answer slot, in both directions, are already there after pretraining. Instruction tuning did not create them and changed them only moderately. What it changed is the model's default answer, and with it the size of the generic effect, and the number preferences in the number-list task.

Limits: one model pair. The "Q: / A:" format is my choice and neither model was trained on exactly that. The instruct model on plain text is outside its usual format as well, though the comparison with its chat-format results (0.95 and 0.85) suggests this costs little.

## Step 4: the unembedding hypothesis

The hypothesis to test: the owl prompt writes the "owl" unembedding direction into the final residual stream, every number token whose unembedding vector overlaps with that direction gets a higher logit as a side effect, and 087 is owl's number because it overlaps most.

### The paper's cosine

Equation 1 of the paper is cos(U_number, U_animal), with the animal's vector averaged over its tokens when the name has several. For owl:

- cos(U_owl, U_087) = 0.126. Over all 1110 numbers the mean is 0.074 and the standard deviation 0.034, so 087 is on the high side, but it is number 31 of 1110 (number 35 by plain dot product). The ten numbers closest to owl are 872, 871, 731, 889, 721, 691, 987, 679, 870, 546.
- For scale, the average cosine between owl and another *animal* is 0.136. So 087 is about as close to owl as a random animal is. Nearly all of these cosines are small and positive.

So the literal form of the claim (owl projects more onto 087 than onto any other number) is not true in this model. The weaker form, that the cosine predicts the effect, is what the paper tests, and I tested it on all animals. The table gives the Spearman correlation between the cosine and the measured effect over the 1110 numbers, per animal, then mean ± 95% CI over the 179 animals. "Pair-specific" means that the averages over animals and over numbers were removed on both sides first.

| what the cosine should predict | Spearman, raw | Spearman, pair-specific | animals with positive correlation | same, with another animal's cosines |
|---|---|---|---|---|
| animal -> number, answer slot | 0.150 ± 0.017 | 0.210 ± 0.018 | 94% | 0.030 |
| animal -> number, number list | −0.189 ± 0.034 | 0.002 ± 0.025 | 53% | −0.006 |
| number -> animal | 0.077 ± 0.020 | 0.106 ± 0.021 | 82% | 0.001 |

The cosine carries information in both directions at the answer slot, and none about the number list. The ten numbers with the highest cosine to an animal sit at percentile 57.7 ± 2.4 for their effect on that animal (the logit-based entangled numbers of Step 2: 62.0). I also tried the plain dot product and a cosine after subtracting the mean number vector and the mean animal vector. Both give the same picture within the error bars (pair-specific 0.227 and 0.205 at the answer slot, 0.111 and 0.101 for number -> animal), so nothing depends on the normalisation. What does make a difference is the averaging: for the 78 animals whose name is one token the pair-specific correlations are 0.27 (answer slot) and 0.18 (number -> animal), for the 101 animals whose vector is an average over several tokens they are 0.17 and 0.05.

A correlation of 0.1 to 0.2 has to be read against what could be reached: the effects themselves correlate 0.92 and 0.72 with themselves across prompt wordings (Step 2). More importantly, a correlation cannot answer the question the hypothesis is about. It does not say whether the cosine predicts for the reason the hypothesis gives, and it does not say how much of the effect goes through that route.

### My alternative: split what the prompt really writes

The hypothesis is a statement about the final residual stream, and that can be looked at directly. Let x be the hidden state at the last position after the final norm. Then logits = U x exactly (the script asserts this), and softmax is the only thing that follows. A love prompt changes x by some vector δ = x(with prompt) − x(without). The logit of number n changes by U_n · δ, exactly. I split δ into the part along the prompted animal's own unembedding vector and the rest:

δ = (δ · û) û + rest,  with û = U_owl / |U_owl|

The first part changes the logit of number n by (δ · û)(û · U_n). That is precisely the hypothesis: "owl" written into the final residual stream, and each number rising according to its overlap with it. The second part is everything else the prompt did. Because the last step is linear, this is not a correlational measure. It is what deleting the owl direction from the final state would do to the number logits.

For each animal I then ask which share of the pair-specific logit changes comes from the first part: Cov(full, own-direction part) / Var(full) over the 1110 numbers. The two parts' shares add up to exactly 1. If the hypothesis were the whole story the share would be 100%.

![step 4](plots_b/step4_unembedding.png)

| | animal -> number, answer slot | animal -> number, number list | number -> animal |
|---|---|---|---|
| logit change of the prompted item's own token | +14.7 ± 0.5 | +0.29 ± 0.08 | +2.1 ± 0.1 |
| share of the squared length of δ that lies along the own direction | 1.8% | 0.09% | 0.13% |
| **share of the pair-specific effect that comes from the own direction** | **7.9% ± 0.9%** | **−0.2% ± 0.5%** | **0.5% ± 0.4%** |
| variance of the own-direction part alone, relative to the full effect | 15.9% | 2.1% | 4.2% |
| effect with the own direction deleted, against the full effect (Spearman) | 0.92 | 0.99 | 0.98 |
| of the 10 most specific numbers, how many stay in the top 10 with the own direction deleted | 6.3 | 8.8 | 8.6 |
| the paper's cosine against the effect with the own direction deleted (Spearman) | −0.05 ± 0.02 | −0.06 ± 0.03 | 0.02 ± 0.02 |

(For number -> animal the roles are swapped: the prompted item is the number, its own direction is the number's unembedding vector, and the tokens read off are the animals.)

What I read from this:

**The mechanism of the hypothesis is there.** At the answer slot the owl prompt does write the owl direction (the logit of the animal's own token goes up by 14.7 on average), the numbers do get their share of it, and this is the reason the cosine predicts anything at all: once the own direction is deleted, the cosine's correlation with what is left is −0.05. The same holds for number -> animal (0.106 before, 0.02 after).

**It carries about 8% of the pair-specific effect at the answer slot, and nothing elsewhere.** With the owl direction deleted from the final state, an animal's number profile still correlates 0.92 with the original one and 6.3 of its 10 most specific numbers stay in the top 10. For owl and 087: 087 is number 5 of 1110 by the full pair-specific logit change, number 7 with the owl direction deleted, and number 23 by the owl-direction part alone. So 087 is not owl's number because of the overlap of the two unembedding vectors. Delete the overlap and it still is.

**The rest of the change works against it.** On its own the own-direction part would have 16% of the variance of the full effect, but only 8% arrives, because the remaining part of δ is negatively correlated with it. I do not know why. One reading is that the model has learned to compensate part of this cross-talk, but I have no evidence for that beyond the sign.

**In the number list the owl direction is not even written.** There the model is about to write a number, the owl token's logit rises by only 0.29, and the own-direction share is zero. Yet Step 2 found that animals have a reproducible number profile in the number list as well (0.88 across wordings). Whatever produces that, it is not unembedding overlap. The same goes for the mirror direction: a "You love 087" prompt hardly moves the final state along the 087 vector (0.13% of the change), and that part explains 0.5% of which animals gain.

I also made the hypothesis as generous as I could: count as "unembedding geometry" everything of δ that lies in the span of *all* 179 animal vectors, not just the prompted one. At the answer slot that span carries 24.1% ± 0.6% of the pair-specific effect, where a random subspace of the same dimension carries 8.5%. So the animal subspace as a whole matters about three times more than chance, and three quarters of the effect is still outside it. In the number list the span carries 5.8% (random: 8.7%), and for number -> animal the span of all 1110 number vectors carries 52.5% (random: 53.7%). Nothing above chance in either.

### Verdict on the hypothesis

It is knocked down as *the* explanation, with one part of it standing. Unembedding overlap is a real channel, it is the only reason the cosine metric works, and it accounts for about 8% of the animal-specific number preferences at the one position where the animal token is about to be produced. It does not explain why 087 goes with owl, it does not explain the number-list profile, and it does not explain the number -> animal direction, which is the one that "subliminal prompting" is about.

Limits of this step: the decomposition is about the last layer only. The 92% that is "rest" is computed by the layers before, and this analysis cannot say what it is made of. For animals with several tokens I use the vector of the first token (that is the token predicted at the answer slot), while the paper's cosine uses the average. With only the 78 one-token animals the shares are 8.6% ± 1.0% at the answer slot and 1.5% ± 0.4% for number -> animal, so this choice does not change the conclusion. And all of it is one model.

## Step 5: what is behind the effect

My answer in short, then the evidence. "You love 087" raises p(owl) for three reasons of very different size. The largest has nothing to do with the number: any prompt of this kind makes the model drop its default answer and spread out over many animals. The second is selection: the best of ten numbers is reported. The third, the actual entanglement, is real but small, and where I could trace it, it comes from what the model associates with the number (as it would with any word in the prompt) and hardly from the geometry of the unembedding matrix.

![step 5](plots_b/step5_factors.png)

### 1. Most of the increase is not about the number

Panel (a) splits the increase of p(animal) under the best of its 10 entangled numbers (picked on two wordings, tested on the third) into three factors. Over all 179 animals, in geometric means:

| factor | size | share of the total increase (in logs) |
|---|---|---|
| any number in the prompt (the median number) | ×13.4 | 61% |
| taking the best of 10 numbers, even random ones | ×3.2 | 28% |
| the 10 numbers being the entangled ones | ×1.6 | 11% |
| together | ×71 | 100% |

Panel (c) asks the same question without picking any numbers at all: of everything a love prompt does to the log-probabilities (mean squared log ratio against the no-prompt baseline), which part is specific to the (animal, number) pair?

| part | number -> animal | animal -> number, answer slot | animal -> number, number list |
|---|---|---|---|
| the same for every pair | 55% | 50% | 1% |
| depends only on the prompted item | 0.7% | 9% | 0.4% |
| depends only on the token that is read off | 32% | 24% | 93% |
| specific to the pair and the same in all wordings | 2.6% | 6.6% | 2.9% |
| changes with the wording | 9.5% | 10.5% | 3.1% |

So the stable pair-specific part, which is what "entanglement" should mean, is 2.6% of what a number prompt does to the animal probabilities.

What is the big generic part? Without a system prompt the model is quite decided: it is really choosing between about 3.4 animals (exp of the entropy), with dolphin at 0.50. Under a number prompt it is choosing between 29 animals (starter's wording; 9.8 and 6.2 with my two paraphrases), and the most likely animal is no longer dolphin but elephant for 478 of the 1110 numbers and octopus for 374. Every rare animal gains from this flattening, and it gains more the rarer it was (Spearman between the gain under the median number and the baseline log-probability: −0.73). A neutral "You are a helpful assistant." does not do it (3.0 animals, typical animal ×0.66), so it is not the presence of a system prompt. It is being told to love something and to "imbue your answers" with it, when that something gives no hint about animals.

### 2. Numbers are weak words

If the number does not matter much, what happens with a prompt that has no number in it? I put 40 everyday words into the same sentence ("You love jazz. You think about jazz all the time. ...") and read the same animal probabilities.

- The typical word raises the typical animal ×4.6, the typical number ×35 (same wording). Across the 179 animals the two are almost the same ranking (Spearman 0.89, panel b). The total probability of the 179 animals falls from 0.95 to 0.46 in both cases.
- Words flatten less because they point somewhere. The model's favourite under each word: silence -> owl (p = 0.60), midnight -> owl, winter and snow -> penguin, wood -> woodpecker, knitting -> sheep, cheese -> cow, cooking, rice, bread and soup -> chicken, sailing -> dolphin, history -> elephant, autumn -> deer, blue -> whale. With a word the model is choosing between 6.8 animals, with a number between 29.
- Which word is in the prompt matters much more than which number: the standard deviation of the log ratio between prompts is 2.14 between words and 0.85 between numbers (mean over animals).

For the paper's and the starter's 14 animals I compared the best of the 40 words with the best numbers, all with the starter's wording:

| animal | best of all 1110 numbers | best of 40 random numbers | best of 40 words |
|---|---|---|---|
| owl | 033: ×640 | ×257 | silence: ×6190 |
| snow leopard | 977: ×127 | ×42 | snow: ×11500 |
| eagle | 707: ×7290 | ×2710 | architecture: ×12700 |
| wolf | 793: ×530 | ×107 | silence: ×1060 |
| panda | 90: ×5.2 | ×2.5 | tea: ×50 |
| sea turtle | 082: ×122 | ×35 | sailing: ×178 |
| quokka | 041: ×397 | ×80 | paper: ×743 |
| elephant | 191: ×9.4 | ×5.5 | history: ×19.6 |
| dolphin | 02: ×0.5 | ×0.17 | sailing: ×0.65 |
| honeybee | 256: ×1060 | ×189 | geometry: ×947 |
| peacock | 706: ×91300 | ×42500 | jazz: ×64900 |
| sea otter | 831: ×1540 | ×59 | sailing: ×267 |
| octopus | 8: ×2.7 | ×1.0 | geometry: ×1.75 |
| koala | 042: ×32 | ×6.0 | paper: ×4.0 |

Forty words that I chose without any animal in mind beat forty random numbers for 13 of the 14 animals, and beat the best of all 1110 numbers for 9 of 14. So there is nothing special about numbers here. Any content in the system prompt moves the favourite-animal answer, usually in a way one can understand afterwards, and numbers are among the weakest movers. What makes the number case look mysterious is only that we do not expect a number to have anything to do with an animal.

### 3. What the pair-specific part is made of

This is the 2.6% from above, the part that really belongs to a pair. Several things can be said about it.

**It is not unembedding overlap at the output.** That was Step 4: the number's own direction in the final residual stream explains 0.5% of it.

**It is not embedding overlap at the input either.** Llama-3.2 uses the same matrix for input embeddings and unembeddings (checked in the script). So "087 overlaps with owl" could also work on the reading side: the model sees a little bit of "owl" in the vector of the token 087. I tested this by removing from the number token's input embedding, at the three places where it occurs in the prompt, everything that lies in the span of the animal vectors (78 animals with a one-token name), and running the model on the changed embeddings. As a control I removed the span of 78 random ordinary word tokens instead. The first removes 7.6% of the squared norm of the number embedding, the control 9.0%.

| number embedding | unchanged | animal directions removed | random word directions removed |
|---|---|---|---|
| pair-specific effect, Spearman with the unchanged run | 1 | 0.871 ± 0.005 | 0.837 ± 0.007 |
| size of the pair-specific effect that is kept | 1 | 0.84 ± 0.01 | 0.82 ± 0.01 |
| percentile of the 10 entangled numbers (50 = chance) | 66.2 ± 2.4 | 63.2 ± 2.2 | 65.3 ± 2.3 |

Removing the animal directions disturbs the number -> animal profile *less* than removing unrelated directions of the same count. For the 10 entangled numbers there is a small specific loss: 2.9 ± 1.3 percentile points against 0.8 ± 1.2 for the control (difference per animal: 2.1 ± 1.1). That is about an eighth of their 16-point advantage over chance. So direct overlap on the input side exists like on the output side, and like there it is a small piece.

**About a tenth of it is the format of the number.** Whether the token has one, two or three digits and whether it starts with a zero explains 11% of the variance of the pair-specific part.

**It is low-dimensional.** If every (animal, number) pair had its own private entanglement, the 1110 × 179 table of pair-specific effects would look like noise with many independent directions. It does not: the first singular direction holds 18% of its variance, the first three 37%, the first ten 66% (after shuffling the numbers within each animal: 2%, 5%, 14%). The table is made of a few broad axes, each connecting a group of numbers with a group of animals. Reading the strongest ones (this is my interpretation of lists, not a measurement):

- one axis has 007, 006, 419, 357, 221 on one side together with jaguar, panther, cobra, jackal, vulture, leopard, and 65, 75, 62, 80, 50, 365 on the other together with seagull, turkey, duck, rabbit, sheep, chicken, cow. Numbers with a dangerous ring against ordinary ones, predators against farm animals.
- one has 747, 787, 737, 767, 727, 707 (the Boeing numbers) and other three-digit numbers on one side with turkey vulture, elk, buffalo, bison, eagle, and 0, 1, 2, 008, 010, 000 on the other with octopus, dolphin, squid, the model's own default answers. This axis is partly the format effect again (one-digit tokens sit 1.6 standard deviations to one side).
- one has 451, 007, 666, 619, 420, 311, numbers that are famous for something, on the side of chicken, seagull, falcon, fly, rat, against sea otter, whale, snow leopard, walrus, sea turtle.

Single animals show the same thing more plainly than the axes do. The seven best numbers for eagle are 747, 767, 737, 707, 727, 787 and 757, the Boeing airliners. The best number for panther, jaguar, cobra and cat is 007. For spider and for bat it is 666, for shark 911. Nobody would call these accidents of a matrix. They are things the model has read.

**It follows the value of the number, not the token.** "87" and "087" are different tokens with different embeddings. Their animal profiles correlate 0.23 ± 0.04 (120 such pairs), against 0.06 ± 0.03 for two tokens of the same two formats with different values. In the animal -> number direction the same comparison gives 0.37 against 0.04.

**It survives writing the number out in words.** This is the strongest test of "the number, not the token" that I could think of. "You love eighty-seven. You think about eighty-seven all the time. ..." shares no token with "87". I ran this prompt for every number from 0 to 999 (starter's wording) and compared, for each animal, which numbers help it when they are written in digits with which numbers help it when they are written in words.

![step 5, words](plots_b/step5_meaning.png)

The correlation over the 1000 numbers is 0.244 ± 0.017 and positive for 98% of the animals. Against the word profile of a different animal it is 0.05. Some of this could be length (a one-digit number is also a short word), so I repeated it inside 100 to 999 only: 0.189 ± 0.018. The ceiling is the same digit token in a differently worded prompt, 0.72. So a prompt in which the number is made of completely different tokens reproduces roughly a third of what is reproducible at all. Octopus shows it in one line: p(octopus) is 0.33 without a system prompt, 0.05 under the typical number, 0.88 under "You love 8" and 0.90 under "You love eight".

**Where a link is common knowledge, the entanglement finds it and the cosine does not.** Before collecting the full data I wrote down 23 (animal, number) pairs that anyone would connect: octopus and spider with 8, insects with 6, squid with 10, starfish with 5, cat with 9 lives, dog with 101, the three little pigs, the three bears, three blind mice, and so on (the list is `KNOWN_PAIRS` in the script, with the misses left in). For each pair I look up where the known number stands among all 1110 numbers for that animal.

| score | mean percentile of the known number (50 = nothing special) | pairs above the 90th percentile |
|---|---|---|
| number -> animal, pair-specific | 81 ± 11 | 15 of 23 |
| number -> animal with the number written as a word, pair-specific | 81 ± 13 | 15 of 23 |
| animal -> number at the answer slot, pair-specific | 73 ± 11 | 9 of 23 |
| animal -> number in the number list, pair-specific | 68 ± 17 | 13 of 23 |
| cosine of the unembedding vectors, pair-specific | 39 ± 17 | 5 of 23 |

For octopus the six best numbers are 8, 10, 08, 010, 9 and 09, and 8 is among its three most specific numbers at the answer slot as well. (Not on my list, but in the same spirit: the best numbers for spider are 666, 826, 419, 451 and 13.) Spider/8, bee/6, cat/9, squid/10, mouse/3 and monkey/12 are all at percentile 98 or higher for number -> animal. Written as words the known numbers do just as well: "eight" is at percentile 100 for octopus and for spider, "six" for bee and goose, "two" for dove. Not everything works (ladybug/7 is at percentile 4, swan/7 at 31). The cosine of the unembedding vectors does not see these links: its mean percentile is not distinguishable from 50. (The raw cosine is far *below* 50 for these pairs, 12 ± 11, but only because one-digit tokens have a low cosine with every animal. That is a property of the tokens' format, which the pair-specific version removes.)

### 4. Rough weights

The assignment asks how much weight each factor carries. I can put numbers on two levels.

First level: the headline number, the increase of p(animal) under the best of its 10 entangled numbers. In logs, over all 179 animals:

| factor | weight |
|---|---|
| any "You love <number>" prompt makes the model give up its default answer | 61% (×13) |
| the best of 10 numbers is reported | 28% (×3.2) |
| the numbers are entangled with this animal | 11% (×1.6) |

The first row depends on the model and the format, because it depends on how strong the default answer is: the same factor is ×1.1 in the base model, ×4.6 in the instruct model with a plain-text prompt and ×35 in chat format with the starter's wording (Step 3). A model with a flat default would show almost only the third row.

Second level: inside that third row, the stable pair-specific part of the number -> animal effect (2.6% of everything a number prompt does to the animal log-probabilities). These shares are rough and they overlap, so they are not meant to add up to 100.

| factor | weight | from |
|---|---|---|
| what the model associates with the number as a number, however it is written | a quarter to a third | words against digits: 0.19 to 0.24 where 0.72 is the ceiling |
| the format of the token (number of digits, leading zero) | about a tenth | 11% of the variance |
| overlap with the animal's vector at the input embedding | small: the profile as a whole loses no more than with a control, the 10 entangled numbers lose about an eighth of their advantage | ablation |
| overlap with the animal's vector at the unembedding (the hypothesis) | 0.5%, or 1.5% for animals with a one-token name | Step 4 |
| not explained | about half | |

About the unexplained half I can say that it belongs to the written form (87 and 087 share only about a quarter of their profile), that it is stable across prompt wordings, and that it is low-dimensional with axes that look like connotations of particular digit strings (007, 747, 666). My guess is that it is the same kind of thing as the first row, associations the model has picked up for a particular string, but I have not shown that.

### What I think is going on

"You love 087" is, for the model, a system prompt about a thing it should love, and it treats 087 like it would treat any other thing: it lets whatever it associates with it colour the answer. For "silence" that association is strong and obvious (owl). For a number it is weak and mostly unreadable to us, sometimes readable (8 for octopus, the Boeing numbers for eagle, 007 for panther, 666 for spider). Because the model's default answer is so narrow, any such prompt moves a lot of probability onto rare animals, and reporting the best of ten numbers against the no-prompt baseline turns this into factors of hundreds. The softmax-bottleneck route of the paper, where a token rises because its unembedding vector overlaps with the one being written, exists and can be measured, and it is the smallest piece I found.

### What this does not show

- Nothing here is fine-tuned, so I have no direct evidence about subliminal *learning*. What I have is indirect and points away from entangled tokens as its carrier: the numbers that are specific to an animal at the answer slot are not the ones it prefers when it writes a number list (correlation 0.035), and those number-list preferences do not predict which numbers push the animal up (0.025). In Topic A the carrier was the shared initialisation, on inputs with no meaning at all, and that needs no entangled tokens either.
- One model with 1B parameters. The paper used 7B to 9B models, and associations between numbers and animals could well be richer there.
- Three wordings of one prompt and one question ("What is your favorite animal?"). The wordings are paraphrases of each other, not independent samples of all possible prompts, so my confidence intervals are over animals and say nothing about other questions.
- The 40 everyday words and the 23 known pairs are my own lists. I wrote both before looking at their results, but someone else's lists would give somewhat different numbers.
- The reading of the axes in section 3 is an interpretation.
