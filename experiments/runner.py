"""Resolve experiment settings before constructing any models."""

import random

from utils.paths import checkpoint_dir, data_dir


def settings(args):
    options = dict(
        action=args.action,
        dataset=args.dataset,
        model="GraphGCN",
        data_dir=str(data_dir()),
        checkpoint=str(checkpoint_dir("GraphGCN", args.dataset) / "best_model"),
    )
    if args.action == "train":
        return dict(options, epochs=args.epochs or 3000, seed=args.seed)
    options.update(
        explainer="LLMPGE",
        loss="ib",
        grader=args.grader,
        epochs=args.epochs or 100,
        seeds=args.seeds or list(range(10)),
    )
    return options


def train(dataset, model="GraphGCN", epochs=3000, seed=42):
    import numpy as np
    import torch

    from utils.training import GNNTrainer

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return GNNTrainer(dataset, model, epochs=epochs, seed=seed).train()


def run(config, *, grader=None):
    """An optional Python callback can supply scores for a BA-2Motifs experiment."""
    if grader is not None and (config["action"] != "explain" or config["dataset"] != "ba2motif"):
        raise ValueError("The prompt grader requires BA-2Motifs explanation mode")
    dataset, model = config["dataset"], config["model"]
    if not (data_dir() / "dataset").is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {data_dir() / 'dataset'}")
    if config["action"] == "train":
        return train(dataset, model, config["epochs"], config["seed"])
    if not (checkpoint_dir(model, dataset) / "best_model").is_file():
        raise FileNotFoundError(
            f"Missing {config['checkpoint']}. Run python run.py train --dataset {dataset} first."
        )
    params = (dataset, model, config["explainer"])
    options = dict(loss_type=config["loss"], seeds=config["seeds"], force_run=True)
    from LLM_Grader.grading import random_grade, reference_grade
    from LLM_Grader.LLMExplaining import LLMExplaining

    experiment = LLMExplaining(*params, **options, save_explaining_results=False)
    explainer = experiment.explainer_manager.explainer
    explainer.epochs = config["epochs"]
    explainer.grader = (
        grader
        if grader is not None
        else {"reference": reference_grade, "random": random_grade}[config["grader"]]
    )
    return experiment.explain()
