"""Checks that Kalmar and the reference libraries agree, and compares their speed.

Needs numpy, scikit-learn and torch. Run from the repository root:

    python benchmarks/compare.py

Both sides use one thread, 64-bit floats and the same data. They take turns, and only CPU time
counts, so that other programs on the machine disturb both alike. Exits with an error if a
result differs. Speed is reported but never fails the run, because it depends on the machine.
"""

import os

# Must be set before the numeric libraries load.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import subprocess
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

MULTIPLIERS = [7919, 27644, 31337, 48611, 15485, 60013, 21001, 39916, 52361, 11113]


def features(rows, offset=0):
    r = np.arange(rows)[:, None] + offset + 1
    return (r * np.array(MULTIPLIERS) % 65521) / 65521


def classes(x):
    return (x[:, 0] + x[:, 1] > 1).astype(int) + (x[:, 2] > 0.7).astype(int)


def best_time(f):
    start, best, runs = time.process_time(), float("inf"), 0
    while runs < 3 or time.process_time() - start < 0.5:
        run = time.process_time()
        result = f()
        best = min(best, time.process_time() - run)
        runs += 1
    return best * 1e3, np.ravel(result)


def train_network():
    pattern = lambda shape, seed: torch.tensor(
        (np.arange(int(np.prod(shape))) * 7919 + seed) % 1009 / 1009 / 14 - 1 / 28
    ).reshape(shape)
    network = torch.nn.Sequential(
        torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)
    )
    with torch.no_grad():
        for layer in (network[0], network[2]):
            layer.weight.copy_(pattern(tuple(layer.weight.shape), 1))
            layer.bias.copy_(pattern(tuple(layer.bias.shape), 2))
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    losses = []
    for _ in range(20):
        loss = torch.nn.functional.cross_entropy(network(PIXELS), DIGITS)
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return [losses[0], losses[10], losses[19]]


X, QUERY, SMALL = features(20000), features(1000, 30000), features(3, 30000)
Y = 3 * X[:, 0] * X[:, 1] - 2 * X[:, 2] + X[:, 3]
LABELS, QUERY_LABELS = classes(X), classes(QUERY)
PIXELS = torch.tensor(np.arange(64 * 784) * 7919 % 1009 / 1009).reshape(64, 784)
DIGITS = torch.arange(64) % 10

# Name: (reference, absolute tolerance). Where scikit-learn offers several algorithms, this uses
# the fastest one for this data.
REFERENCES = {
    "LinearRegression": (lambda: LinearRegression().fit(X, Y).predict(SMALL), 1e-9),
    "Ridge": (lambda: Ridge().fit(X, Y).predict(SMALL), 1e-9),
    # Both solvers must reach the optimum for the results to be comparable.
    "LogisticRegression": (
        lambda: LogisticRegression(solver="newton-cholesky", tol=1e-8)
        .fit(X, LABELS)
        .predict_proba(SMALL),
        1e-6,
    ),
    "GaussianNB": (lambda: GaussianNB().fit(X, LABELS).predict_proba(SMALL), 1e-9),
    "KNeighborsClassifier": (
        lambda: KNeighborsClassifier(5, algorithm="brute").fit(X, LABELS).predict_proba(QUERY).sum(axis=0),
        1e-9,
    ),
    "DecisionTreeClassifier": (
        lambda: DecisionTreeClassifier(max_depth=5, random_state=0)
        .fit(X, LABELS)
        .predict_proba(SMALL),
        1e-9,
    ),
    "DecisionTreeRegressor": (
        lambda: DecisionTreeRegressor(max_depth=8, random_state=0).fit(X, Y).predict(SMALL),
        1e-9,
    ),
    "GradientBoostingRegressor": (
        lambda: GradientBoostingRegressor(n_estimators=20, random_state=0)
        .fit(X, Y)
        .predict(SMALL),
        1e-9,
    ),
    # The random generators differ, so only the accuracy is comparable.
    "RandomForestClassifier": (
        lambda: RandomForestClassifier(20, random_state=0).fit(X, LABELS).score(QUERY, QUERY_LABELS),
        0.02,
    ),
    "MLP training (PyTorch)": (train_network, 1e-9),
}

CARGO = ["--quiet", "--release", "--locked", "-p", "kalmar-benchmarks"]
subprocess.run(["cargo", "build", *CARGO], check=True)


def kalmar(name):
    command = ["cargo", "run", *CARGO, "--", name]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    milliseconds, *numbers = map(float, output.split())
    return milliseconds, np.array(numbers)


print("| Model | Kalmar | Reference | Speed | Largest difference | Same result |")
print("| :--- | ---: | ---: | ---: | ---: | :---: |")
failed = False
for name, (reference, tolerance) in REFERENCES.items():
    rounds = [(kalmar(name), best_time(reference)) for _ in range(2)]
    kalmar_time = min(ours[0] for ours, _ in rounds)
    reference_time = min(theirs[0] for _, theirs in rounds)
    (_, actual), (_, expected) = rounds[0]
    difference = np.abs(actual - expected).max()
    same = difference <= tolerance
    failed |= not same
    print(
        f"| {name} | {kalmar_time:.2f} ms | {reference_time:.2f} ms "
        f"| {reference_time / kalmar_time:.1f}x | {difference:.0e} | {'yes' if same else 'NO'} |",
        flush=True,
    )
if failed:
    sys.exit("some results differ")
