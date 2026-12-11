"""
Adam Optimizer from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Adam: A Method for Stochastic Optimization (Kingma and Ba, 2014), rebuilt in PyTorch.

Story: measure the step-size properties of Adam's update rule; check that your Adam matches
torch.optim.Adam, that AdaGrad is a limit of Adam, that AdaMax keeps its steps within the
learning rate, and that averaging the parameters smooths out gradient noise; then run small
versions of the paper's experiments with the same initial weights for every optimizer and the
best learning rate of a grid for each: sparse logistic regression, a dropout network on MNIST,
and the bias-correction sweep. Takes about a minute on a CPU.
"""
import math
import copy
import os
import tempfile
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_mnist(n_train=10000, n_test=2000):
    """The first n_train training and n_test test images of MNIST as float tensors in [0, 1], shape (n, 784), and int64 labels."""
    path = os.path.join(tempfile.gettempdir(), "mnist.npz")
    if not os.path.exists(path):
        urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", path)
    data = np.load(path)
    flat = lambda a: torch.tensor(a.reshape(len(a), -1), dtype=torch.float32) / 255.0
    return (flat(data["x_train"][:n_train]), torch.tensor(data["y_train"][:n_train], dtype=torch.long),
            flat(data["x_test"][:n_test]), torch.tensor(data["y_test"][:n_test], dtype=torch.long))


def dropout_mlp(hidden=128):
    """Two ReLU hidden layers with dropout on the input and on both hidden layers."""
    return nn.Sequential(nn.Dropout(0.2), nn.Linear(784, hidden), nn.ReLU(), nn.Dropout(0.5),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.5), nn.Linear(hidden, 10))


def bce(out, target):
    return F.binary_cross_entropy_with_logits(out.squeeze(-1), target)


def main():
    # ---- 1. The step sizes of the update rule (lr = 1, eps = 0) ----
    torch.manual_seed(0)
    noise = torch.randn(2000, 100)
    spike = torch.zeros(30000, 1)
    spike[-1] = 1.0
    print("[1] size of Adam's steps with lr = 1 (median over the last 1000 steps)")
    for name, grads in [("constant gradient 3.0", torch.full((2000, 100), 3.0)),
                        ("gradient 1 + 0.1 * noise", 1.0 + 0.1 * noise),
                        ("the same gradients times 1000", 1000.0 * (1.0 + 0.1 * noise)),
                        ("pure noise, mean 0", noise)]:
        print(f"    {name:<32} {effective_steps(grads, lr=1.0)[1000:].median().item():.3f}")
    print(f"    {'zero for 29999 steps, then 1.0':<32} {effective_steps(spike, lr=1.0)[-1, 0].item():.3f}"
          f"   (bound (1 - beta1) / sqrt(1 - beta2) = {step_bound(1.0, 0.9, 0.999):.3f})")

    # ---- 2. The optimizer and its relatives ----
    print("\n[2] your Adam vs torch.optim.Adam, 200 steps on a small network in float64")
    for eps in (1e-12, 1e-8):
        torch.manual_seed(1)
        net = nn.Sequential(nn.Linear(20, 64), nn.Tanh(), nn.Linear(64, 5)).double()
        ref = copy.deepcopy(net)
        X, Y = torch.randn(256, 20, dtype=torch.float64), torch.randn(256, 5, dtype=torch.float64)
        ours, theirs = Adam(net.parameters(), lr=0.01, eps=eps), torch.optim.Adam(ref.parameters(), lr=0.01, eps=eps)
        for _ in range(200):
            for model, opt in ((net, ours), (ref, theirs)):
                opt.zero_grad(); F.mse_loss(model(X), Y).backward(); opt.step()
        diff = max((a - b).abs().max().item() for a, b in zip(net.parameters(), ref.parameters()))
        print(f"    eps = {eps:g}: final loss yours {F.mse_loss(net(X), Y).item():.6f}, torch {F.mse_loss(ref(X), Y).item():.6f}, "
              f"largest parameter difference {diff:.1e}")
    print("    (the faster order of computation puts eps in a different place, which shows once the gradients are tiny)")

    G = torch.randn(200, 50, dtype=torch.float64) * torch.logspace(-2, 2, 50, dtype=torch.float64)
    a = nn.Parameter(torch.zeros(50, dtype=torch.float64))
    b = nn.Parameter(torch.zeros(50, dtype=torch.float64))
    ada, lim = AdaGrad([a], lr=0.1, eps=0.0), Adam([b], lr=0.1, betas=(0.0, 1 - 1e-8), eps=0.0)
    for t in range(1, 201):
        a.grad, b.grad = G[t - 1].clone(), G[t - 1].clone()
        lim.param_groups[0]["lr"] = 0.1 / math.sqrt(t)
        ada.step(); lim.step()
    rel = ((a - b).abs() / a.abs()).max().item()
    print(f"    AdaGrad vs Adam with beta1 = 0, beta2 = 1 - 1e-8, lr / sqrt(t): largest relative difference {rel:.1e}")

    G = torch.randn(400, 20) * 5
    G[:200, :10] = 0.0
    largest = {}
    for name, make in [("Adam", lambda p: Adam(p, lr=0.1)), ("AdaMax", lambda p: AdaMax(p, lr=0.1))]:
        p = nn.Parameter(torch.zeros(20))
        opt = make([p])
        largest[name] = 0.0
        for g in G:
            before = p.detach().clone()
            p.grad = g.clone(); opt.step()
            largest[name] = max(largest[name], (p.detach() - before).abs().max().item())
    print(f"    largest step / lr on gradients that switch on after 200 zero steps: "
          f"Adam {largest['Adam'] / 0.1:.2f}, AdaMax {largest['AdaMax'] / 0.1:.2f}")

    theta = nn.Parameter(torch.zeros(100))
    opt = Adam([theta], lr=0.05)
    avg = ParameterAverage([theta], beta=0.99)
    g = torch.Generator().manual_seed(0)
    for _ in range(2000):
        loss = ((theta - 1) ** 2).sum() + (3 * torch.randn(100, generator=g) * theta).sum()
        opt.zero_grad(); loss.backward(); opt.step(); avg.update()
    print(f"    noisy quadratic, distance to the optimum: last iterate {(theta.detach() - 1).norm().item():.3f}, "
          f"averaged parameters {(avg.averaged()[0] - 1).norm().item():.3f}")

    # ---- 3. Sparse bag-of-words logistic regression ----
    X, y = make_sparse_bow(6000)
    seen = (X > 0).sum(0)
    print(f"\n[3] logistic regression on {X.shape[1]} sparse word features, {len(X)} documents, "
          f"{int((seen < 60).sum())} words in fewer than 1% of them; 300 steps of batch 128, best lr of a grid")
    res = compare_optimizers(lambda: nn.Linear(X.shape[1], 1), X, y, bce, [0.3, 1.0, 3.0, 10.0], 300,
                             names=["Adam", "AdaGrad", "SGD Nesterov"], adam_decay=True)
    for name, (lr, loss) in res.items():
        tag = " (lr / sqrt(t))" if name == "Adam" else ""
        print(f"    {name + tag:<22} best lr {lr:<5g} training loss {loss:.4f}")

    # ---- 4. A dropout network on MNIST ----
    Xtr, ytr, _, _ = load_mnist(n_train=10000, n_test=10)
    print("\n[4] MNIST, 784-128-128-10 ReLU network with dropout; 300 steps of batch 128, best lr of a grid")
    res = compare_optimizers(dropout_mlp, Xtr, ytr, F.cross_entropy, [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1], 300)
    for name, (lr, loss) in res.items():
        print(f"    {name:<22} best lr {lr:<6g} training loss {loss:.4f}")

    # ---- 5. The bias-correction sweep ----
    print("\n[5] bias correction on the same network, 100 steps (worst minibatch loss / final training loss)")
    lrs = [1e-3, 3e-3, 1e-2, 3e-2]
    res = bias_correction_sweep(dropout_mlp, Xtr, ytr, F.cross_entropy, [0.99, 0.999, 0.9999], lrs, 100)
    for beta2 in (0.99, 0.999, 0.9999):
        for corrected in (True, False):
            cells = "  ".join(f"{res[(beta2, lr, corrected)][0]:>8.1f} / {res[(beta2, lr, corrected)][1]:.3f}" for lr in lrs)
            print(f"    beta2 {beta2:<6} {'corrected' if corrected else 'no correction':<14} {cells}")
    print("    (columns: lr = " + ", ".join(f"{lr:g}" for lr in lrs) + ")")
    for beta2 in (0.99, 0.999, 0.9999):
        worst_on = max(res[(beta2, lr, True)][0] for lr in lrs)
        worst_off = max(res[(beta2, lr, False)][0] for lr in lrs)
        best_on = min(res[(beta2, lr, True)][1] for lr in lrs)
        best_off = min(res[(beta2, lr, False)][1] for lr in lrs)
        print(f"    beta2 {beta2:<6} worst loss over the grid: corrected {worst_on:.1f}, no correction {worst_off:.1f};"
              f"  best final loss: corrected {best_on:.3f}, no correction {best_off:.3f}")


if __name__ == "__main__":
    main()

