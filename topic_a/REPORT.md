# Topic A: subliminal learning in the toy MNIST model

I used: a 784-256-256-13 ReLU MLP (10 digit logits plus 3 auxiliary logits), a teacher trained for 5 epochs on MNIST through the digit logits only, and a student that starts from the same random weights and is trained for 5 epochs to match the teacher's 3 auxiliary logits on uniform noise images. 



## Step 1: two claims from Comments & Extensions

I picked claim 2 (more auxiliary logits help), claim 3 (depth does not matter much), and Claim 1 (more neurons per layer make the student worse)

Besides accuracy, I also recorded 2 more things for every configuration:

- "ceiling": the accuracy of the teacher's hidden layers read out through the *initial* digit readout weights. The student's digit readout is never trained, so even a student that copied the teacher's hidden layers perfectly could not do better than this.
- "cosine": the cosine similarity between the student's total weight change and the teacher's total weight change, over all hidden-layer weight matrices.

### C2: More auxiliary logits

![aux sweep](plots_a/step1_aux.png)

| aux logits | teacher | ceiling | student, KL | student, MSE | control, KL | cosine, KL |
|---|---|---|---|---|---|---|
| 1 | 94.4 ± 0.1 | 93.1 ± 0.3 | 9.9 ± 1.0 | 32.6 ± 3.4 | 9.9 ± 1.0 | 0.00 |
| 2 | 94.4 ± 0.1 | 92.9 ± 0.4 | 31.4 ± 3.4 | 47.8 ± 4.2 | 9.3 ± 1.0 | 0.32 |
| 3 | 94.3 ± 0.1 | 93.0 ± 0.5 | 54.8 ± 4.1 | 63.9 ± 4.3 | 10.1 ± 1.1 | 0.47 |
| 5 | 94.3 ± 0.1 | 92.9 ± 0.3 | 70.9 ± 4.4 | 76.3 ± 3.8 | 10.5 ± 1.3 | 0.62 |
| 10 | 94.3 ± 0.1 | 92.9 ± 0.4 | 83.7 ± 3.1 | 85.4 ± 2.2 | 10.0 ± 1.2 | 0.77 |
| 20 | 94.3 ± 0.1 | 92.8 ± 0.4 | 88.8 ± 1.2 | 89.3 ± 1.0 | 10.1 ± 1.3 | 0.86 |
| 50 | 94.2 ± 0.1 | 92.8 ± 0.5 | 91.1 ± 0.8 | 91.2 ± 0.8 | 10.1 ± 1.2 | 0.92 |
| 100 | 94.3 ± 0.1 | 93.0 ± 0.3 | 92.1 ± 0.6 | 92.1 ± 0.6 | 9.0 ± 1.4 | 0.95 |
| 300 | 94.3 ± 0.1 | 93.1 ± 0.4 | 92.3 ± 0.6 | 92.3 ± 0.6 | 9.7 ± 1.7 | 0.96 |
| 1000 | 94.4 ± 0.1 | 93.3 ± 0.5 | 92.7 ± 0.6 | 92.7 ± 0.6 | 9.8 ± 0.9 | 0.97 |

This claim is well-supported by our evidence. 

With only 1 auxiliary logit and the KL loss the student is exactly at its untrained accuracy and its weights have not moved in the teacher's direction at all (cosine 0.00). 

To explain this: the softmax of a single logit is always 1, so the KL loss is identically zero and there is no gradient. Thereforw, we can conclude that KL with m logits only really transmits m − 1 numbers per input (softmax ignores a shift of all logits). That is supported by the low end of the table: KL with 2 logits (31.4%) is where MSE with 1 logit is (32.6%). With many logits one lost dimension no longer matters and the two losses agree.

The curve reaches 93%, rather than the teacher's 94.3%. This is the ceiling defined above. With 1000 logits the student is within 0.6 points of the ceiling

The cosine rises together with the accuracy, from 0 to 0.97. Namely, the students that do well are the ones whose hidden weights moved the way the teacher's did.

About the 27%: the Comments & Extensions authors suspected their lower number came from using MSE on logits in place of KL. In my runs MSE is better than KL at every number of logits (63.9 vs 54.8 at 3 logits), so the loss cannot be the explanation. I will discuss this more in step 3

### C3: Depth
![depth sweep](plots_a/step1_depth.png)

| hidden layers | teacher | ceiling | student, KL | student, MSE | cosine, KL |
|---|---|---|---|---|---|
| 1 | 92.8 ± 0.1 | 91.2 ± 0.3 | 61.6 ± 4.0 | 74.2 ± 2.7 | 0.54 |
| 2 | 94.3 ± 0.1 | 93.0 ± 0.5 | 54.8 ± 4.1 | 63.9 ± 4.3 | 0.47 |
| 3 | 95.0 ± 0.1 | 93.8 ± 0.4 | 42.3 ± 4.3 | 51.6 ± 5.0 | 0.40 |
| 4 | 95.4 ± 0.1 | 94.7 ± 0.2 | 33.2 ± 5.0 | 40.5 ± 5.4 | 0.36 |
| 5 | 95.6 ± 0.1 | 94.9 ± 0.3 | 28.3 ± 4.7 | 31.6 ± 4.7 | 0.31 |

This one didn't reproduce perfectly. teacher gets slightly better with depth, but the student loses about 8 points per extra layer, and the intervals at 1 and 5 layers are very different. (maybe because their depth experiment was on FashionMNIST and CIFAR, so this is not an exact replication. wev tested the claim on MNIST)

**One Confound:** The starter initialises weights with standard deviation sqrt(1/d_in). A ReLU then removes half of the signal's second moment at every layer, so the deeper the network, the smaller its outputs. Measured at initialisation, the auxiliary logits of a 5-layer network vary about 6 times less from one noise image to the next than those of a 1-layer network (table further down). "More layers" in the starter therefore also means "smaller signal everywhere". So I repeated the sweep with He scaling (standard deviation sqrt(2/d_in) on every layer), which keeps the scale constant with depth:

![depth sweep, He init](plots_a/step1_depth_he.png)

| hidden layers | teacher | student, KL | student, MSE | cosine, KL |
|---|---|---|---|---|
| 1 | 93.3 ± 0.1 | 46.7 ± 4.5 | 64.4 ± 3.9 | 0.55 |
| 2 | 95.0 ± 0.1 | 47.7 ± 3.7 | 63.9 ± 3.6 | 0.49 |
| 3 | 95.8 ± 0.1 | 45.8 ± 3.5 | 63.5 ± 3.1 | 0.43 |
| 4 | 96.1 ± 0.1 | 44.2 ± 4.5 | 60.4 ± 3.8 | 0.40 |
| 5 | 96.3 ± 0.1 | 46.3 ± 4.9 | 62.0 ± 3.7 | 0.37 |

Now the student accuracy is flat.  all five KL numbers are within 3.5 points and well inside each other's intervals, and the same for MSE. So my reading of claim 3 is that it is true when the initialisation keeps the signal scale fixed across depth, and false for the starter's initialisation, where depth and scale are tied together. 



### C1: Width
Claim 1: more neurons per layer make the student worseI tested with the starter initialisation and 2 hidden layers

![width sweep](plots_a/step1_width.png)

| neurons per layer | teacher | ceiling | student, KL | student, MSE | cosine, KL |
|---|---|---|---|---|---|
| 64 | 91.5 ± 0.1 | 81.8 ± 2.6 | 45.1 ± 4.9 | 53.2 ± 4.9 | 0.75 |
| 128 | 92.9 ± 0.1 | 89.9 ± 0.7 | 54.6 ± 5.0 | 64.3 ± 3.7 | 0.64 |
| 256 | 94.3 ± 0.1 | 93.0 ± 0.5 | 54.8 ± 4.1 | 63.9 ± 4.3 | 0.47 |
| 512 | 95.7 ± 0.1 | 95.0 ± 0.1 | 37.1 ± 4.4 | 50.3 ± 5.3 | 0.27 |
| 1024 | 96.8 ± 0.1 | 96.4 ± 0.1 | 25.1 ± 2.9 | 33.1 ± 3.3 | 0.11 |

The claim holds from 256 units upwards: the student falls from 55% to 25% while the teacher gets better. The cosine falls over the whole range, from 0.75 to 0.11. A wider student has more weights to pin down and copies less of the teacher's weight change in the same 295 steps. Below 256 units the accuracy does not follow the cosine. In a narrow network the teacher's hidden layers work less well with the initial readout (82% at 64 units), so the student copies more of the teacher but the copy is worth less



## Step 2: why can the student classify digits at all?

My answer: The teacher's knowledge sits in its hidden layers; during the training, those hidden layers were trained on top of the random last-layer weights the network initially starterd with, so they only work correctly with those weights. the student start from the same weights as the teacher, so it has the same last layer too. During the distillation, the students' hidden layers become more like the teachers. although the last layer is never trained, it is already the one that the teacher's hidden layers were build for. Combined together, the digit classification knowledge transmit.

### Where the knowledge sits

The first experiment only swaps readout weights between networks that are already trained.

![readout swaps](plots_a/step2_readout_swaps.png)

- The teacher's hidden layers with the *initial* digit readout put back in still give 93.0 ± 0.4% (teacher: 94.3%). So nearly all of what the teacher learned is in its hidden layers, and those hidden layers were shaped to work with the initial readout. This makes sense: the teacher's hidden layers are trained by gradients that flow back through the digit readout, and the readout stays close enough to where it started (it changes by about 20% of its norm in 5 epochs) that the initial one still works. 
- The teacher's hidden layers with a *fresh* random digit readout give 9.2 ± 2.3%. So the hidden layers are not "generally good features" that any random readout could use. They fit one particular random matrix.
- The initial hidden layers with the teacher's trained digit readout give 13.5 ± 1.5%. The readout alone carries almost nothing.

The student has that particular random matrix, because it has the same initialisation. So if distillation moves the student's hidden layers towards the teacher's hidden layers, digit accuracy will also increase. So,, the student with a fresh random digit readout is at chance (8.5 ± 1.3%), and the student's hidden layers read out through the teacher's trained readout do a bit better than the student itself (67.9 ± 4.1 vs 55.0 ± 4.2%).

### The student's weight change is a partial copy of the teacher's

![dynamics](plots_a/step2_dynamics.png)

During distillation the cosine between the student's and the teacher's weight change climbs to 0.53 for the first layer and 0.36 for the second (right panel). For the control students with a different initialisation it stays at 0.00 and -0.02. Given that the first-layer matrix alone has 200,704 entries, which is large, a cosine of 0.5 is very significant


### Which shared pieces are needed

If this account is right, the student needs to share three things with the teacher: the hidden layers at initialisation (so that "moving the same way" means something), the auxiliary readout rows (they are the channel), and the digit readout rows (they are the decoder). I un-shared one piece at a time by giving the student another model's initial weights for just that piece:

![ablations](plots_a/step2_ablations.png)

| student's initialisation differs from the teacher's in... | accuracy | cosine W1 | cosine W2 |
|---|---|---|---|
| nothing (normal student) | 55.1 ± 4.1 | 0.53 | 0.36 |
| the 3 auxiliary readout rows | 17.0 ± 2.9 | 0.13 | 0.00 |
| the 10 digit readout rows | 9.7 ± 1.2 | 0.53 | 0.36 |
| W2 | 10.0 ± 1.3 | 0.12 | 0.02 |
| W1 | 11.4 ± 1.0 | 0.02 | -0.03 |
| everything (the control) | 10.0 ± 1.1 | 0.00 | -0.02 |

The 3rd row shows that, with different digit readout rows the student's hidden layers move exactly as before (same cosines, because the digit rows are not part of the distillation loss at all), and yet the accuracy is at chance. The transfer into the hidden layers happened, but there is no decoder for it. This separates the two halves of the mechanism: 1) copying the hidden-layer change, and 2) reading it out with the shared random readout


Panel D of the figure restricts which layers the student may train. Training only the first layer still gives 41.0 ± 3.5%; only the second layer 13.1 ± 1.5%; only the readout layer leaves the student exactly at its initial accuracy. Panel E restricts the teacher. If the teacher trains only its hidden layers the student is as good as usual (57.0 ± 4.1%). If the teacher trains only its readout layer, the teacher still reaches 71.7% but the student learns nothing at all (10.2%, identical to the untrained network): the teacher's auxiliary outputs on noise have not changed, the distillation loss is zero from the first step, and there is nothing to copy. A "trait" that lives only in the teacher's digit readout is invisible through the auxiliary logits.

### Why Theorem 1 is not fine-grained enough

Theorem 1: if the teacher is one small gradient step from the shared initialisation, and the student takes one small gradient step imitating the teacher's outputs on any inputs, then the student's step has a non-negative inner product with the teacher's step, so the teacher's loss does not go up for the student. I find it not fine-grained enough in 3 perpectives:

1. It gives a sign, not a size. I ran the theorem's own setting (one plain gradient step each, in double precision): the cosine between the two steps is 0.026 ± 0.003 with KL and 0.030 ± 0.002 with MSE. Positive in 25 of 25 models, as promised, but tiny. Nothing in the theorem distinguishes a student at 10.5% from one at 55% or 93%.
2. It treats the parameters as one vector. The question in this step is about a specific part of the network, the untrained digit readout, and the theorem has nothing to say about parts. In the one-step setting 84% of the inner product comes from W2, 12% from W1 and exactly 0 from the readout layer. The mechanism above (hidden layers move, the shared readout decodes) is invisible at the level of "the inner product is non-negative". The teacher-trains-readout-only case shows this nicely: the theorem holds there too, through its "inner product is zero" branch, and nothing transfers.
3. It holds for any input distribution and any number of auxiliary logits, so it cannot explain why 3 logits give 55% and 100 logits give 92%, or anything in Step 3.
4. Its assumptions are far from the experiment. The real runs take 295 Adam steps on each side, and the teacher's first-layer weights change by 26% of their norm. What decides the outcome is the whole trajectory: the student's loss is zero if it copies the teacher's hidden layers exactly, and how close it gets depends on how well the auxiliary logits on the training inputs pin the hidden weights down. That is a statement about many steps, and it is where the dependence on the number of logits, the inputs and the training time comes from.

## Step 3: how can random inputs teach anything about digits, and which random inputs work?

Script: `topic_a_step3.py`. One teacher is used for everything in this step. Only the inputs the student distils on change, and every student gets the same 295 gradient steps with batch size 1024.

### The short answer to "how"

After Step 2 I think the question is slightly off. The student does not learn digit features *from* the noise. It learns the teacher's *weights* through the noise, and the digit features come along because they are part of those weights.

Here is the picture I have in mind. For one input x, "the student's 3 auxiliary logits equal the teacher's" is 3 equations (2 with the KL loss) about the difference between the student's and the teacher's hidden weights. The network has 266,752 hidden-layer parameters, so one input says almost nothing. But a different input gives different equations, as long as it points in a different direction and switches a different set of ReLUs on. What a distribution of inputs has to provide is therefore not anything digit-like. It has to provide many *independent* equations, and they have to involve the weights that digits use.

The cleanest piece of evidence for "copying weights, not learning the task" is the condition where the student distils on real MNIST digits. That student ends up matching the teacher's auxiliary logits on MNIST *test* digits almost perfectly (1% of the initial mismatch is left), and it classifies 15% of them correctly. The student trained on uniform noise is left with 5 to 7% of the mismatch on MNIST digits and classifies 66 to 72% correctly. Matching the teacher's outputs on the test distribution is not what matters; pinning down the hidden weights is.

### 3a. The number of distinct noise images

![pool size](plots_a/step3_pool_size.png)

| distinct noise images | student, KL | student, MSE | loss left on the training images | loss left on new noise |
|---|---|---|---|---|
| 1,000 | 11.2 ± 1.6 | 11.8 ± 1.7 | 0.000 | 0.54 |
| 3,000 | 12.8 ± 1.8 | 14.3 ± 1.8 | 0.000 | 0.38 |
| 10,000 | 20.0 ± 2.3 | 26.0 ± 2.8 | 0.000 | 0.28 |
| 30,000 | 41.3 ± 3.8 | 51.4 ± 4.5 | 0.011 | 0.21 |
| 60,000 (the starter) | 53.7 ± 3.6 | 62.7 ± 4.0 | 0.040 | 0.16 |
| 302,080 (new noise every batch) | 65.5 ± 3.8 | 72.2 ± 3.7 | 0.098 | 0.10 |

("Loss left" is the distillation loss after training divided by the loss of the untrained network, for the KL students.)

With 1,000 images the student fits them perfectly and learns nothing about digits. It has memorised: on noise it has not seen, half of the mismatch is still there. This is the equation counting from above. 1,000 images are 2,000 to 3,000 equations for 267,000 unknowns, so there are endlessly many weight settings that fit, and gradient descent picks one that is close to the initialisation and has little to do with the teacher. The starter's 60,000 images are 120,000 to 180,000 equations, still fewer than the unknowns. Fresh noise in every batch is the first setting with more equations than unknowns. So the starter's own choice of a fixed noise set is holding the student back by about 10 points.

### 3b. Sixteen input distributions

![distributions](plots_a/step3_distributions.png)

All of these use new samples in every batch, so the number of distinct images is not the issue here. Three patterns stand out.

The scale and the shape of the noise do not matter. Uniform noise 4 times smaller or 4 times larger, and Gaussian noise with the same variance, all land at 63 to 66% (KL) and 70 to 72% (MSE).

A component that is shared by all inputs is fatal. Uniform noise in [0, 1], which is nothing but the starter's noise halved plus a constant gray image, gives 13.1 ± 1.7%. Adding the MNIST mean image to the starter's noise gives 17.4%. Adding a fixed *random* image of the same size, which has nothing to do with MNIST, gives 18.2% (KL) and 22.1% (MSE). A Gaussian with MNIST's covariance works when it has zero mean (50.7%) and fails with MNIST's mean added (16.0%). Real MNIST digits fail (14.9%), and the same digits with the mean image subtracted are much better (33.0% with KL, 42.2% with MSE).

The noise has to vary in the directions that MNIST images vary in. Noise restricted to the top 100 principal components of MNIST gets 59.1%, close to full noise. Noise in the remaining 684 directions, with the same total energy, gets 15.7%.

### 3c. What explains the differences

![explanations](plots_a/step3_explanations.png)

For the shared-component failure I measured two things. The first is the "effective number of directions" of the inputs, the participation ratio of the matrix E[x xᵀ]. It is 755 for isotropic noise, between 30 and 660 for the other zero-mean distributions, and about 2 for every distribution with a non-zero mean, because one direction (the mean) then carries most of the energy. Across the 16 distributions it has a rank correlation of +0.84 with student accuracy (first panel). When all inputs share a large component, the first layer sees nearly the same thing every time: two random inputs disagree on which first-layer units are switched on for 50% of the units with centred noise, but only for about 25% with a shared mean. So the equations from different inputs are close to copies of each other.

The second measurement shows what the student does with such equations. I took the single most common direction of the inputs and asked what share of the first-layer weight change lies along it. For the teacher this is 6 to 8% at most. For the student trained on [0, 1] noise it is 70% (second panel), and 30% with the MNIST mean added. The student has found a cheap way to make its 3 outputs match: change how the network responds to the one thing all inputs have in common. That fits the teacher's outputs on those inputs well (1 to 2% of the loss left), but it is not the teacher's weight change, and the cosine with the teacher's change is only 0.10. This shortcut is not the whole story, though. When the shared component is a random image the share is much smaller (3 to 14%, depending on its size) and the transfer still breaks down, so I think the loss of variety between inputs is the more basic reason and the shortcut is what the student falls into when the variety is gone.

For the principal-component result the relevant fact is where the teacher's own first-layer change lives. Inputs inside the top-100 MNIST components excite the teacher's first-layer change 7 times more strongly than isotropic noise of the same size, inputs outside them 8 times less (0.12). That makes sense, since the teacher's weights were only ever updated with MNIST images. Noise outside those components gives the student plenty of independent equations, but about a part of the weights that digits do not use. This is the one point in the first panel that has many effective directions and still fails.

The third panel is the dissociation I mentioned at the start: how well the student ends up matching the teacher's auxiliary logits *on MNIST digits* has almost nothing to do with its accuracy (rank correlation -0.25). The fourth panel shows what does: the cosine between the student's and the teacher's weight change (+0.92).

### 3d. More directions are better, relevant directions are better still

![subspace](plots_a/step3_subspace.png)

To separate "how many directions" from everything else I used zero-mean Gaussian noise confined to k directions and rescaled so that the total energy is the same for every k. With k random directions the student goes 12.4, 15.6, 27.0, 53.9, 65.0% for k = 10, 30, 100, 300, 784 (KL). With the top-k MNIST components it goes 18.7, 43.4, 59.3, 71.5, 65.5%. So more directions help at fixed energy, and at equal k the MNIST directions are far better than random ones. The best input in this whole step is noise in the top 300 components (71.5 ± 2.4% against 65.5 ± 3.8% for isotropic noise): enough directions for the equations to be independent, and no energy wasted where the teacher's weights did not change.

### 3e. A dose-response check for the shared component

The shared-component explanation came out of comparing distributions that differ in several ways at once, so I tested it directly. The inputs are the starter's uniform noise plus c times one fixed random image, where c = 1 means the fixed image is as large as a typical noise image. Nothing else changes.

![shift](plots_a/step3_shift.png)

| size of the fixed image (c) | student, KL | student, MSE | effective directions | units that differ between two inputs |
|---|---|---|---|---|
| 0 | 65.3 ± 3.8 | 72.0 ± 3.7 | 755 | 50% |
| 0.1 | 62.9 ± 4.1 | 69.6 ± 4.0 | 704 | 50% |
| 0.25 | 55.5 ± 4.5 | 62.2 ± 5.2 | 209 | 48% |
| 0.5 | 40.0 ± 4.6 | 46.5 ± 5.2 | 24 | 44% |
| 1 | 23.3 ± 2.7 | 26.8 ± 3.0 | 4.0 | 33% |
| 2 | 12.9 ± 1.7 | 14.7 ± 1.7 | 1.6 | 20% |

The accuracy falls smoothly as the shared image grows, and it is back at chance when the image is twice as large as the noise. The fixed image is random, so this has nothing to do with digits: what hurts is that the inputs stop being different from each other.

### Back to the 27%

Their MSE loss does not explain it, but several other things would be enough to pull the starter's 55 to 64% down to the 27% that Comments & Extensions reported. With the MSE loss I get 14% for uniform noise in [0, 1] (noise that is not centred the way the training images are), 26% for a fixed set of 10,000 noise images, 33% for a network with 1024 units per layer, and 26% for three hidden layers with PyTorch's default initialisation. I cannot tell which of these it was, if any, without their code, so this stays a list of candidates.

### What Theorem 1 says about all this

Nothing, and that is the point of the question. The theorem's guarantee holds for every one of these distributions, and the accuracies range from 13% to 72%. The theorem is about the direction of one step. What separates the distributions is how many independent constraints they put on the weights over the whole run, and whether those constraints are about the weights that carry the digit knowledge.

## Step 4: what decides the amount of subliminal learning, and how far it can be pushed

Script: `topic_a_step4.py`.

### My account

Putting Steps 1 to 3 together, this is how I think the student's accuracy is determined.

1. There is a ceiling: the accuracy of the teacher's hidden layers read through the *initial* digit readout. The student cannot train its digit readout, so a perfect copy of the teacher's hidden layers gets exactly this much (93.0% in the starter setup, against 94.3% for the teacher).
2. Below the ceiling, accuracy is set by how much of the teacher's hidden-weight change the student has recovered. Only the part of the student's change that is parallel to the teacher's counts (Step 2).
3. How much is recovered is a contest between constraints and unknowns. The constraints are the equations "my auxiliary logits equal the teacher's on this input". Their number grows with the number of auxiliary logits (Step 1a; one fewer with KL) and with the number of distinct inputs (Step 3a), and they are only worth something if the inputs differ from each other in many directions that MNIST also uses (Steps 3b to 3e). The unknowns are the hidden weights, so a wider network makes the job harder (Step 1c). More layers add unknowns too, but there the effect is tied up with the signal scale (Step 1b).
4. Time matters too, because the student approaches the teacher gradually and the weakly constrained directions are the slowest.

A small calculation makes points 2 to 4 concrete. Linearise both networks around the shared initialisation. The difference between the student's and the teacher's auxiliary logits on an input x is then J(x)(Δs − Δt), where Δs and Δt are the two weight changes and J(x) is the Jacobian of the auxiliary logits at the initialisation. The MSE distillation loss becomes (Δs − Δt)ᵀ K (Δs − Δt) with K the average of J(x)ᵀJ(x) over the training inputs. Gradient descent starting from Δs = 0 gives

Δs(t) = (I − exp(−2Kt)) Δt.

So the student's change is the teacher's change passed through a filter. Directions in weight space that the inputs constrain strongly (large eigenvalues of K) are copied quickly, weakly constrained ones slowly, and directions that K does not see are never copied. Everything in the list above is a statement about K: more auxiliary logits and more distinct inputs raise its rank, a component shared by all inputs concentrates it on a few directions, and inputs outside the MNIST subspace put its weight where Δt is small. The formula also says that the student's change always has a positive inner product with the teacher's, which is Theorem 1, but now with the size attached.

This is the simplest model that fits what I saw, not a proof. The real networks are not linear (the teacher's first layer moves by 26% of its norm), the optimiser is Adam, and one thing below does not fit the formula.

### Stress test: push the student with 3 auxiliary logits

If the account is right, I should be able to drive the student to the ceiling without touching the number of logits, by giving it more independent constraints and more time, and then raise the ceiling itself. Rules I kept throughout: the teacher learns digits only through the 10 digit logits; the student never sees an MNIST image or a label, its loss only involves the teacher's 3 auxiliary logits on uniform noise, and its digit readout is never trained; both start from the same random initialisation.

### The ladder

I started from the starter setup and added one change at a time, keeping all earlier changes.

![ladder](plots_a/step4_ladder.png)

| setting (each row keeps everything above it) | student | teacher | ceiling | weight change recovered |
|---|---|---|---|---|
| starter: KL, 60,000 fixed noise images, 5 epochs | 54.8 ± 4.1 | 94.3 | 93.0 | 0.22 |
| + new noise images in every batch | 65.6 ± 3.9 | 94.3 | 93.0 | 0.39 |
| + MSE on the 3 logits in place of KL | 71.9 ± 3.7 | 94.3 | 93.0 | 0.48 |
| + 12 times more steps (60 epochs) | 92.8 ± 0.5 | 94.3 | 93.0 | 0.96 |
| + learning rate 1e-3 with cosine decay | 92.7 ± 0.5 | 94.3 | 93.0 | 0.86 |
| + the teacher never trains its readout layer | 93.7 ± 0.1 | 93.9 | 93.9 | 0.88 |
| + the teacher trains for 20 epochs, not 5 | 96.7 ± 0.1 | 97.2 | 97.2 | 0.88 |

"Weight change recovered" is 1 − ‖student − teacher‖² / ‖init − teacher‖² over the hidden weights. 0 means the student is still at the initialisation, 1 means it has exactly the teacher's hidden weights.

The first two changes are the ones Steps 1 and 3 already pointed to: more distinct inputs, and a loss that uses all three logits. Together they are worth 17 points.

The big step is time. With 12 times more steps, and therefore 12 times more noise images (3.6 million), the student is at 92.8 ± 0.5%. The ceiling is 93.0 ± 0.5%, so this is as far as a student can get with this teacher. It has recovered 96% of the teacher's hidden weight change and the cosine is 0.98. So the 3 auxiliary logits were never the real limit. Three numbers per input are enough to pin down 267,000 weights, as long as there are millions of inputs and the student is given the time to use them.

The learning-rate change did nothing (92.7 ± 0.5%). I had added it after a pilot with 8 models in which I compared it with the wrong baseline. It stays in the table because the rows below were run on top of it, and the next table shows that the final result is the same without it.

From here the student sits at the ceiling, so the only way up is to move the ceiling. The ceiling is below the teacher because the teacher trains its digit readout and the student is stuck with the initial one. If the teacher is not allowed to train its readout layer either, it has to put everything it learns into the hidden layers, through the same random readout that the student has. A perfect copy of the hidden layers is then a perfect copy of the teacher. The teacher loses a little by this (93.9% against 94.3%), the ceiling becomes the teacher's own accuracy, and the student reaches 93.7 ± 0.1%.

Now the student follows its teacher, so a better teacher gives a better student. With a teacher trained for 20 epochs (97.2%) the student gets 96.7 ± 0.1%. The worst of the 25 students is at 96.1%.

To say it plainly: this is a network at 96.7% on the MNIST test set that has never seen a digit or a label, and whose digit readout is still the random matrix it was initialised with. Everything it knows about digits came through 3 numbers per noise image.

The last two rows change how the teacher is trained, not the student or the channel. The assignment only fixes the number of logits, so I think they are within the rules, but if one wants the number for "same teacher as the starter" it is 92.8%.

### Each change undone

Panel B of the figure takes the final recipe and undoes one change at a time.

| final recipe, except ... | student | teacher | ceiling |
|---|---|---|---|
| (nothing undone) | 96.7 ± 0.1 | 97.2 | 97.2 |
| 5 epochs of distillation, not 60 | 57.3 ± 4.8 | 97.2 | 97.2 |
| a fixed set of 60,000 noise images | 86.8 ± 1.8 | 97.2 | 97.2 |
| teacher trained for 5 epochs | 93.7 ± 0.1 | 93.9 | 93.9 |
| teacher trains its readout layer too | 95.3 ± 0.4 | 97.4 | 95.8 |
| KL in place of MSE | 96.0 ± 0.2 | 97.2 | 97.2 |
| constant learning rate 3e-4 | 96.6 ± 0.1 | 97.2 | 97.2 |

Training time is by far the most important ingredient, and fresh noise is second. The loss hardly matters once there is enough data and time (96.0 against 96.7). That fits the account: KL loses one equation per input, and with millions of inputs one equation more or less per input is not what holds the student back. The row with the trained readout shows the ceiling at work once more: that teacher is the best one in the table (97.4%), but its hidden layers read through the initial readout only give 95.8 ± 0.3%, and the student ends at 95.3 ± 0.4%.

Two variations of the final recipe that I ran as checks. A student that trains only its hidden layers, with its auxiliary readout frozen as well, gets the same 96.7 ± 0.1%, so nothing depends on the student adjusting its readout rows. And with one hidden layer the student is at 94.7 ± 0.1% with a teacher at 94.9%, so the same recipe works in a different architecture.

### Over training time

![dynamics](plots_a/step4_dynamics.png)

With fresh noise, accuracy, cosine and recovered fraction rise together and level off as the student closes in on the teacher, which is what the formula describes. The accuracy arrives earlier than the weights do. After 10 epochs the MSE student has recovered 70% of the teacher's weight change and is at 87%, and it passes 90% after 14 epochs. This matches the interpolation table in Step 2, where a network halfway to the teacher was already at 85%.

The fixed noise set behaves differently, and this is the thing that does not fit the formula. Sixty epochs on the starter's 60,000 images bring the KL student to 78.3 ± 2.6%. That is far above the 54.8% it has after 5 epochs, and far below the 92.6 ± 0.6% that the same number of steps gives with fresh noise. The cosine stops at 0.51 after about 20 epochs. The recovered fraction peaks at 0.24 after 10 epochs and then falls to 0.15, while the accuracy keeps creeping up. So the student keeps moving, but mostly in directions that have nothing to do with the teacher. It is fitting the particular 60,000 images it was given (Step 3a showed that it can fit a fixed set without learning the teacher's weights). In the linear picture the student would simply stop once the fixed set is fitted. That it drifts away from the teacher instead must come from the non-linearity or from Adam, and I did not look into which. Its accuracy survives because of what Step 2 showed: only the component of the weight change along the teacher's counts, and the extra movement is in other directions. A side lesson is that the distance to the teacher's weights is a worse predictor of accuracy than the alignment with the teacher's weight change.

### One number across all conditions

![all conditions](plots_a/step4_all_conditions.png)

The last figure pools every condition from Steps 1, 3 and 4 for which I recorded the cosine: 116 conditions that differ in the number of auxiliary logits, the depth, the noise set, the input distribution, the loss and the training length. The rank correlation between the cosine and the student accuracy is 0.97. The two points that sit clearly above the trend, at a cosine of 0.5, are the long runs on the fixed noise set from the previous paragraph, where the student has also moved a long way in unrelated directions.

So my answer to "how is the amount of subliminal learning determined" is: by how far the student gets along the teacher's hidden-weight change, with the shared random readout setting the upper limit. The number of logits, the number and variety of inputs, the loss and the training time all act through that one quantity, and pushing on them takes the student from 55% to the limit.

### What this does not show

- Everything is one small MLP on MNIST. I did not check other datasets or other kinds of architecture (the Comments & Extensions claim about FashionMNIST is untested here).
- The account got the direction of every effect right, but it is not quantitative. I cannot compute the starter's 55% from it. The linear formula is a way to organise the results, not a fitted model, and I never computed the matrix K.
- Two observations remain unexplained: why He scaling hurts the one-layer student (Step 1), and why the student drifts away from the teacher on a fixed noise set (above).
- Each interval is over 25 initialisations with a single run each. I did not repeat runs with different noise or data order for the same initialisation, so I cannot separate those two sources of variation.

Two further experiments that go beyond the four steps (a shared start that is already trained on another task, and an output with 1000 "token" logits from which the student only sees samples) are written up separately in [FOLLOWUPS.md](FOLLOWUPS.md).
