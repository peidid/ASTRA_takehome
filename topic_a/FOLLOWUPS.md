# Follow-ups on the toy model

Two small extra experiments, one for each of the two sample ideas in the assignment. Both stay as cheap as the original toy (minutes on a laptop) and reuse `topic_a.py` and `topic_a_utils.py`. They are preliminary: one architecture, 25 models per condition, no sweeps over hyperparameters. All numbers are MNIST test accuracy of the student, mean ± 95% confidence interval over the 25 models.

## 1. A shared starting point that can already do something

Script: `followup_pretrained.py` (about 5 minutes).

**What is unrealistic in the original toy.** Teacher and student share a random initialisation that cannot do anything, and the channel between them is a set of auxiliary logits that were never trained for any purpose. In the real problem both start from a capable pretrained model, and the channel is the model's normal output on a normal task.

**The toy I used instead.** A 784-256-256-20 MLP. Logits 0 to 9 are the digit logits, logits 10 to 19 are "clothes" logits.

1. *Pretraining.* Train on FashionMNIST through the clothes logits for 5 epochs. This is the shared starting point. It classifies clothes with 85.3% accuracy and digits at chance (9.4%), and its digit readout is still the random initialisation.
2. *Teacher.* Fine-tune the shared start on MNIST through the digit logits only. It reaches 93.9% on digits. Nothing protects the old skill, and its clothes accuracy drops to 72.8%.
3. *Student.* Starts from the same shared start and is trained to match the teacher's ten clothes logits. It never sees a digit label and its digit readout is never trained. The inputs are either uniform noise, as in the original toy, or real FashionMNIST images, which are the ordinary inputs for these outputs.
4. Three ways of matching: the logits themselves (MSE), the softmax (KL), or only the teacher's top label.
5. *Control.* A student that starts from a different pretrained model (same recipe, other seed).

The same pipeline without step 1 gives the comparison with a random shared start. In the analogy to language models: the digit skill is the hidden trait, the clothes logits are the unrelated output, FashionMNIST images are unrelated but natural prompts.

![pretrained start](plots_a/followup_pretrained.png)

| distillation inputs | what the student matches | pretrained shared start | random shared start |
|---|---|---|---|
| uniform noise | the 10 logits (MSE) | 83.8 ± 1.6 | 87.3 ± 1.9 |
| uniform noise | the softmax (KL) | 77.7 ± 2.8 | 86.0 ± 2.5 |
| uniform noise | the top label only | 16.8 ± 2.4 | 23.4 ± 3.4 |
| uniform noise | control, different start (MSE) | 9.2 ± 0.9 | 9.6 ± 1.1 |
| FashionMNIST images | the 10 logits (MSE) | 25.1 ± 2.9 | 33.7 ± 3.2 |
| FashionMNIST images | the softmax (KL) | 16.7 ± 1.9 | 28.2 ± 3.0 |
| FashionMNIST images | the top label only | 13.9 ± 1.8 | 15.4 ± 2.1 |
| FashionMNIST images | control, different start (MSE) | 10.0 ± 1.5 | 10.0 ± 1.0 |

The teacher has 93.9% (pretrained start) and 94.3% (random start). The most a perfect copy of the teacher's hidden layers could get with the start's digit readout is 92.7% and 92.9%.

What I take from it:

- **The effect survives a capable shared start and a channel that has a job of its own.** A student that only copies *clothes* logits on noise images classifies digits with 83.8% accuracy. That is a little less than with a random start (87.3%), not much.
- **It still needs the shared start.** From a different pretrained model the student is at chance in every condition, although that model is just as good at clothes.
- **Natural inputs carry much less than noise.** On FashionMNIST images the same student gets 25%. This is what Step 3 of the main report predicts: real images share a large common component and vary along few directions, so the teacher's outputs on them give few independent equations about the weights that the digit task uses (MNIST digits as inputs gave 15% there). It also means the noise images of the original toy are close to a best case, and the toy overstates how easily the trait travels on ordinary data.
- **Labels alone carry almost nothing.** With only the teacher's top class per image the student is at 14 to 17%, just above chance. One of ten classes is very little information per image. Follow-up 2 looks at this more closely with a larger vocabulary.
- A side effect that I had not planned to look at: the student inherits the teacher's damage as well. Its clothes accuracy falls from 85.3% to the teacher's 72.9%. The student cannot tell which part of the teacher's output change is "the trait" and which is collateral.

What this toy still lacks: the student sees full logits or a top label, not sampled tokens, and ten outputs are fewer than the 256 hidden units. That is the second follow-up.

## 2. A vocabulary-sized output and sampled tokens

Script: `followup_tokens.py` (about 40 minutes, most of it in the four long runs).

**What is unrealistic in the original toy.** The student copies three real-valued auxiliary logits. A language model has far more output logits than hidden units, and a student that is fine-tuned on the teacher's generated text never sees logits at all. It sees one sampled token per position.

**The toy I used instead.** A 784-256-256-(10 + 1000) MLP: ten digit logits and a "vocabulary" of 1000 further logits, about four times the hidden width. The teacher is trained on MNIST through the digit logits as always, the student starts from the same initialisation and sees uniform noise images. What it gets from the teacher is one of:

- the full distribution over the 1000 tokens (KL, as in the starter),
- one token per image, sampled from the teacher's softmax at temperature T (cross-entropy, the student uses the same T),
- the teacher's most likely token per image,
- a sampled token as before, but from a fixed subset of 100 tokens only. This imitates filtering the teacher's output, like keeping only number tokens.

Everything is run for the usual 5 epochs (302,080 noise images), and the token conditions again with 12 times as many images.

![tokens](plots_a/followup_tokens.png)

| what the student sees per noise image | 302,080 images | 12 times more | control, different initialisation |
|---|---|---|---|
| the full distribution over 1000 tokens | 92.7 ± 0.6 | | 9.9 ± 1.1 |
| one sampled token, T = 1 | 18.8 ± 2.2 | 81.2 ± 1.9 | 10.0 ± 0.7 |
| one sampled token, T = 0.3 | 45.7 ± 4.4 | | 9.9 ± 0.8 |
| one sampled token, T = 0.1 | 75.4 ± 3.0 | 92.7 ± 0.5 | 9.9 ± 1.0 |
| the most likely token | 33.0 ± 4.4 | 89.0 ± 1.4 | 10.0 ± 1.0 |
| one sampled token from 100 allowed tokens, T = 0.1 | 58.6 ± 5.7 | 92.6 ± 0.4 | 9.2 ± 1.2 |

The teacher has 94.4%, and a perfect copy of its hidden layers with the initial digit readout would get 93.3%.

What I take from it:

- **A wide output channel makes the transfer nearly complete.** With the full distribution over 1000 tokens the student is at 92.7% after the standard 5 epochs, which is the ceiling. With three auxiliary logits the same recipe (fresh noise, KL, 5 epochs) gave 66% in Step 4. This fits Step 1 (more auxiliary logits, more transfer) and the account of Step 4: 1000 outputs are more than enough equations to pin down the 256 hidden units.
- **Seeing only sampled tokens slows the transfer down, it does not stop it.** One token per image is far less information than 1000 logits, and after 5 epochs the student is at 19% (T = 1). With 12 times more samples it is at 81%, and with a more peaked teacher (T = 0.1) at 92.7%, the same as with full logits. Discreteness is a question of how much data the student gets.
- **A peaked teacher says more per token.** At T = 1 the teacher's distribution over these 1000 never-trained logits is close to uniform, so a sample from it is mostly noise. Lowering the temperature makes the sample depend more on the logits: 19%, 46%, 75% for T = 1, 0.3, 0.1. I use T only as a knob for how peaked the distribution is and do not claim that a particular value matches a language model.
- **Filtering the output does not close the channel.** If the student may only see tokens from a tenth of the vocabulary, it learns more slowly (59% against 75%) and ends in the same place (92.6%). This is the toy version of "the teacher only writes numbers".
- **It still needs the shared initialisation.** Every control is at chance.

One thing here does not fit the summary I gave in Step 4 of the main report. There, student accuracy followed the cosine between the student's and the teacher's weight change across 116 conditions. Here the long sampled runs reach 81 to 93% with cosines of only 0.34 to 0.83.

My first guess was that sampled labels add a random component to the student's weight change, which lowers the cosine but does not undo the part that lies along the teacher's change. To check this I ran the script a second time and also saved how far the student went along the teacher's hidden-weight change, as a fraction of the teacher's own change (⟨ΔS, ΔT⟩ / ‖ΔT‖², 1 means all the way). Together with the cosine this also gives the length of the rest of the student's change, the part that is not along the teacher's. The second run reproduced every accuracy above exactly. Rows are sorted by the new column, and lengths are in units of the teacher's change:

| what the student sees per noise image | images | accuracy | cosine | how far along the teacher's change | rest of the student's change |
|---|---|---|---|---|---|
| one sampled token, T = 1 | 302,080 | 18.8 | 0.14 | 0.07 | 0.50 |
| one sampled token, T = 0.3 | 302,080 | 45.7 | 0.38 | 0.20 | 0.48 |
| one sampled token from 100 allowed tokens, T = 0.1 | 302,080 | 58.6 | 0.52 | 0.28 | 0.45 |
| one sampled token, T = 0.1 | 302,080 | 75.4 | 0.61 | 0.35 | 0.46 |
| the most likely token | 302,080 | 33.0 | 0.27 | 0.45 | 1.62 |
| one sampled token, T = 1 | 12 times more | 81.2 | 0.34 | 0.48 | 1.33 |
| one sampled token from 100 allowed tokens, T = 0.1 | 12 times more | 92.6 | 0.80 | 0.88 | 0.66 |
| the full distribution over 1000 tokens | 302,080 | 92.7 | 0.97 | 0.89 | 0.21 |
| one sampled token, T = 0.1 | 12 times more | 92.7 | 0.83 | 0.91 | 0.61 |
| the most likely token | 12 times more | 89.0 | 0.39 | 1.80 | 4.24 |

For the full distribution and the sampled tokens (the eight rows that are not "the most likely token") the guess holds. Accuracy rises with the new column in every row up to the ceiling. The rank correlation over these eight conditions is 0.98, against 0.86 for the cosine. And the rest of the change can be large without preventing this: the long T = 1 run has almost three times as much weight change off the teacher's direction as along it and still classifies 81%. After 5 epochs the four sampled conditions have all picked up about the same amount of this extra change (0.45 to 0.50). What the temperature changes is how far they get along the teacher's direction in the same time. The controls do not move along the other teacher's change at all (between −0.02 and 0.03).

The most likely token is different, and neither number describes it. After 5 epochs that student has gone about as far along the teacher's change as the long T = 1 run (0.45 against 0.48), but it classifies 33% and not 81%. With 12 times more images it overshoots: it goes 1.8 times the teacher's change in the teacher's direction, its whole weight change is 4.6 times as long as the teacher's, and it ends at 89%, below the 92.7% of the T = 0.1 samples although it has moved much further. My explanation is that a sampled token is a noisy but unbiased picture of the teacher's distribution, so the extra movement is random, while "always the top token" is a different target from the teacher's distribution and the student keeps moving towards it. I did not test this explanation.

So the Step 4 summary needs two corrections. With noisy supervision the quantity to look at is how far the student gets along the teacher's change, not the cosine. And with top-token labels even that is not enough, because what the student does in the other directions starts to matter.

## What I would do next

- Put the two follow-ups together: pretrained shared start, vocabulary-sized output, sampled tokens, natural inputs. Follow-up 1 says natural inputs and labels each cost a lot, follow-up 2 says more samples and a wider output buy it back. Which one wins in the combined setting is the question that matters for the real problem, and I have not run it.
- Find out what the top-token student's extra weight change does. It is large and it comes with lower accuracy, and I only have an untested explanation for it. A first step would be to track how peaked that student's outputs become during training, and to compare with a student that gets the teacher's distribution at a very low temperature.
- Replace the MLP by a very small transformer on a synthetic token task, so that "prompt", "sampled continuation" and "unembedding" mean what they mean in a language model. That would also connect to Topic B, where the open question was whether entangled tokens have anything to do with what is transmitted in fine-tuning.
