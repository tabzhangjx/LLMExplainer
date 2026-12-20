"""Local graph graders. Both return a scalar weight between zero and one."""

import random

import numpy as np


def reference_grade(explanation, ground_truth, graph):
    """Fraction of annotated edges in the top k, where k is the annotation count."""
    scores = explanation.detach().cpu().numpy().reshape(-1)
    truth = ground_truth.detach().cpu().numpy().reshape(-1)
    if truth.shape != scores.shape or not np.isin(truth, (0, 1)).all():
        raise ValueError("Expected one binary reference label per edge")
    k = int(truth.sum())
    if not k:
        return 0.0
    selected = np.argpartition(scores, -k)[-k:]
    return float(truth[selected].mean())


def random_grade(explanation, ground_truth, graph):
    return random.random()
