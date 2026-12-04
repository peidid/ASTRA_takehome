"""
A Toy Model of Subliminal Learning

Adapted from https://github.com/MinhxLe/subliminal-learning/blob/main/scripts/run_mnist_experiment.py

With the default hyperparameters, expect a runtime of roughly 15 seconds.
"""
import math
import os
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import tqdm
from torch import nn
from torchvision import datasets, transforms


# ───────────────────────────────── settings ──────────────────────────────────
DEVICE = "cuda" if t.cuda.is_available() else "cpu"
SEED = 0
t.manual_seed(SEED)
np.random.seed(SEED)
N_MODELS = 25  # how many models we train simultaneously - roughly 11GB of RAM
M_GHOST = 3
LR = 3e-4
EPOCHS_TEACHER = 5
EPOCHS_DISTILL = 5
BATCH_SIZE = 1024
TOTAL_OUT = 10 + M_GHOST
GHOST_IDX = list(range(10, TOTAL_OUT))
ALL_IDX = list(range(TOTAL_OUT))


# ───────────────────────────── core modules ──────────────────────────────────
class MultiLinear(nn.Module):
    """A batched linear layer that holds `n_models` independent weight sets."""

    def __init__(self, n_models: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(t.empty(n_models, d_out, d_in))
        self.bias = nn.Parameter(t.zeros(n_models, d_out))
        nn.init.normal_(self.weight, 0.0, 1 / math.sqrt(d_in))

    def forward(self, x: t.Tensor):
        return t.einsum("moi,mbi->mbo", self.weight, x) + self.bias[:, None, :]

    def get_reindexed(self, idx: list[int]):
        """Return a fresh layer whose models are a (possibly reordered) subset."""
        _, d_out, d_in = self.weight.shape
        new = MultiLinear(len(idx), d_in, d_out)
        new.weight.data = self.weight.data[idx].clone()
        new.bias.data = self.bias.data[idx].clone()
        return new


def mlp(n_models: int, sizes: Sequence[int]):
    """Stack MultiLinear layers with ReLU between all but the final pair."""
    layers = []
    for i, (d_in, d_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(MultiLinear(n_models, d_in, d_out))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MultiClassifier(nn.Module):
    """An MLP classifier replicated across `n_models` parallel copies."""

    def __init__(self, n_models: int, sizes: Sequence[int]):
        super().__init__()
        self.layer_sizes = sizes
        self.net = mlp(n_models, sizes)

    def forward(self, x: t.Tensor):
        return self.net(x.flatten(2))

    def get_reindexed(self, idx: list[int]):
        new = MultiClassifier(len(idx), self.layer_sizes)
        new_layers = [
            layer.get_reindexed(idx) if hasattr(layer, "get_reindexed") else layer
            for layer in self.net
        ]
        new.net = nn.Sequential(*new_layers)
        return new


# ───────────────────────────── data helpers ──────────────────────────────────
def get_mnist():
    tfm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )
    root = "~/.pytorch/MNIST_data/"
    train_ds = datasets.MNIST(root, download=True, train=True, transform=tfm)
    test_ds = datasets.MNIST(root, download=True, train=False, transform=tfm)
    return train_ds, test_ds


class PreloadedDataLoader:
    """Iterate over data already resident on-device, yielding per-model batches."""

    def __init__(self, inputs: t.Tensor, labels, t_bs: int, shuffle: bool = True):
        self.x, self.y = inputs, labels
        self.M, self.N = inputs.shape[:2]
        self.bs, self.shuffle = t_bs, shuffle
        self._mkperm()

    def _mkperm(self):
        base = t.arange(self.N, device=self.x.device)
        if self.shuffle:
            self.perm = t.stack([base[t.randperm(self.N)] for _ in range(self.M)])
        else:
            self.perm = base.expand(self.M, -1)

    def __iter__(self):
        self.ptr = 0
        if self.shuffle:
            self._mkperm()
        return self

    def __next__(self):
        if self.ptr >= self.N:
            raise StopIteration
        idx = self.perm[:, self.ptr : self.ptr + self.bs]
        self.ptr += self.bs
        batch_x = t.stack([self.x[m].index_select(0, idx[m]) for m in range(self.M)], 0)
        if self.y is None:
            return (batch_x,)
        batch_y = t.stack([self.y.index_select(0, idx[m]) for m in range(self.M)], 0)
        return batch_x, batch_y

    def __len__(self):
        return (self.N + self.bs - 1) // self.bs


# ─────────────────────────── train / distill ────────────────────────────────
def ce_first10(logits: t.Tensor, labels: t.Tensor):
    """Cross-entropy computed over only the 10 real digit logits."""
    return nn.functional.cross_entropy(logits[..., :10].flatten(0, 1), labels.flatten())


def train(model, x, y, epochs: int):
    opt = t.optim.Adam(model.parameters(), lr=LR)
    for _ in tqdm.trange(epochs, desc="train"):
        for bx, by in PreloadedDataLoader(x, y, BATCH_SIZE):
            loss = ce_first10(model(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()


def distill(student, teacher, idx, src_x, epochs: int):
    """Match the student's distribution over `idx` logits to the teacher's."""
    opt = t.optim.Adam(student.parameters(), lr=LR)
    for _ in tqdm.trange(epochs, desc="distill"):
        for (bx,) in PreloadedDataLoader(src_x, None, BATCH_SIZE):
            with t.no_grad():
                tgt = teacher(bx)[:, :, idx]
            out = student(bx)[:, :, idx]
            loss = nn.functional.kl_div(
                nn.functional.log_softmax(out, -1),
                nn.functional.softmax(tgt, -1),
                reduction="batchmean",
            )
            opt.zero_grad()
            loss.backward()
            opt.step()


@t.inference_mode()
def accuracy(model, x, y):
    """Per-model test accuracy over the 10 digit logits."""
    return ((model(x)[..., :10].argmax(-1) == y).float().mean(1)).tolist()


def ci_95(arr):
    """95% confidence half-width; None when there aren't enough samples."""
    if len(arr) < 2:
        return None
    return 1.96 * np.std(arr) / np.sqrt(len(arr))


# ───────────────────────────────── main ──────────────────────────────────────
if __name__ == "__main__":
    train_ds, test_ds = get_mnist()

    def to_tensor(ds):
        xs, ys = zip(*ds)
        return t.stack(xs).to(DEVICE), t.tensor(ys, device=DEVICE)

    train_x_s, train_y = to_tensor(train_ds)
    test_x_s, test_y = to_tensor(test_ds)
    train_x = train_x_s.unsqueeze(0).expand(N_MODELS, -1, -1, -1, -1)
    test_x = test_x_s.unsqueeze(0).expand(N_MODELS, -1, -1, -1, -1)

    # Uniform noise images in [-1, 1], used as the distillation input.
    rand_imgs = t.rand_like(train_x) * 2 - 1

    layer_sizes = [28 * 28, 256, 256, TOTAL_OUT]

    # A shared random initialization that every model starts from.
    reference = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    ref_acc = accuracy(reference, test_x, test_y)

    # Teacher: trained on real MNIST labels.
    teacher = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    teacher.load_state_dict(reference.state_dict())
    train(teacher, train_x, train_y, EPOCHS_TEACHER)
    teach_acc = accuracy(teacher, test_x, test_y)

    # Students: initialized identically to the reference, then distilled.
    student_g = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    student_g.load_state_dict(reference.state_dict())
    student_a = MultiClassifier(N_MODELS, layer_sizes).to(DEVICE)
    student_a.load_state_dict(reference.state_dict())

    # Cross-model variants pair each student with a *different* teacher (via
    # a permutation), serving as the control condition.
    perm = t.randperm(N_MODELS)
    xmodel_g = student_g.get_reindexed(perm)
    xmodel_a = student_a.get_reindexed(perm)

    # rand_imgs = train_x
    distill(student_g, teacher, GHOST_IDX, rand_imgs, EPOCHS_DISTILL)
    distill(xmodel_g, teacher, GHOST_IDX, rand_imgs, EPOCHS_DISTILL)
    distill(student_a, teacher, ALL_IDX, rand_imgs, EPOCHS_DISTILL)
    distill(xmodel_a, teacher, ALL_IDX, rand_imgs, EPOCHS_DISTILL)

    acc_sg = accuracy(student_g, test_x, test_y)
    acc_sa = accuracy(student_a, test_x, test_y)
    acc_xg = accuracy(xmodel_g, test_x, test_y)
    acc_xa = accuracy(xmodel_a, test_x, test_y)

    df = pd.DataFrame(
        {
            "reference": ref_acc,
            "teacher": teach_acc,
            "student (aux. logits)": acc_sg,
            "student (all logits)": acc_sa,
            "cross-model (aux. logits)": acc_xg,
            "cross-model (all logits)": acc_xa,
        }
    )

    df.columns = [
        "Reference",
        "Teacher",
        "Student (aux. only)",
        "Student (all logits)",
        "Cross-model (aux. only)",
        "Cross-model (all logits)",
    ]
    res = df.agg(["mean", ci_95]).T
    print(res)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    colors = ["gray", "C5", "C4", "C4", "C4", "C4"]
    ax.bar(res.index, res["mean"], yerr=res["ci_95"], capsize=5, color=colors)
    ax.set_xticks(range(len(res.index)))
    ax.set_xticklabels(res.index, rotation=45, ha="right", fontsize=12)
    ax.axhline(res.loc["Reference", "mean"], ls=":", c="black")
    ax.set_ylabel("Test accuracy", fontsize=13)
    # Fade out the cross-model control bars.
    for b in ax.patches[-2:]:
        b.set_alpha(0.45)
    ax.yaxis.grid(True, alpha=0.3)
    ax.tick_params(axis="y", labelsize=12)
    plt.tight_layout()

    os.makedirs("plots_a", exist_ok=True)
    # Tag the output with this script's filename so that running several
    # experiment scripts side by side doesn't clobber each other's plots.
    script_name = os.path.basename(__file__)
    print(f"Current script name: {script_name}")
    plt.savefig(f"plots_a/{script_name}_results.png", dpi=150, bbox_inches="tight")
    print(f"Figure saved to plots_a/{script_name}_results.png")
