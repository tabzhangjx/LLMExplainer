import json
import os
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from explainers.explainer_selector import ExplainerSelector
from gnns.model_selector import ModelSelector
from utils.dataset_util.data_utils import to_torch_graph
from utils.dataset_util.dataset_loaders import DatasetLoader
from utils.paths import experiment_id
from utils.wandb_logger import WandbLogger


class LLMExplaining(object):
    def __init__(
        self,
        dataset_name,
        model_name,
        explainer_name,
        wandb_log=False,
        loss_type="ib",
        sample_bias=0.0,
        thres_snip=5,
        thres_min=-1,
        temps=None,
        seeds=None,
        save_explaining_results=True,
        force_run=False,
    ):
        self.seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] if seeds is None else list(seeds)
        self.temps = [5.0, 1.0] if temps is None else temps

        self.dataset_name = dataset_name
        self.model_name = model_name
        self.explainer_name = explainer_name
        self.logging = wandb_log
        self.loss_type = loss_type

        self.seed = seeds
        self.force_run = force_run
        self.save_explaining_results = save_explaining_results

        if model_name == "RegGCN":
            self.input_type = "dense"
        else:
            self.input_type = "sparse"

        if dataset_name in [
            "bareg1",
            "bareg2",
            "crippen",
            "bareg3",
            "triangles",
            "triangles_small",
        ]:
            self.type = "reg"
        else:
            self.type = "cls"

        if dataset_name in [
            "syn1",
            "syn2",
            "syn3",
            "syn4",
        ]:
            self.task = "node"
        else:
            self.task = "graph"

        self.dataset_loader = DatasetLoader(self.dataset_name, self.input_type, self.type)
        self.dataset_loader.task = self.task
        self.dataset_loader.load_dataset()
        self.dataset_loader.create_data_list()

        self.graphs, self.features = self.dataset_loader.graphs, self.dataset_loader.features
        self.labels, self.test_mask = self.dataset_loader.labels, self.dataset_loader.test_mask
        self.ground_truth = self.dataset_loader.edge_ground_truth

        self.model_manager = ModelSelector(model_name, dataset_name, load_pretrain=True)
        self.model_manager.model.type = self.type
        self.explainer_manager = ExplainerSelector(
            explainer_name,
            model_name,
            dataset_name,
            self.model_manager.model,
            self.loss_type,
            self.graphs,
            self.features,
        )
        project_name = explainer_name + "_" + dataset_name + "_" + model_name
        self.explainer_manager.explainer.wandb_logger = WandbLogger(
            project_name, self.explainer_manager.explainer.config, wandb_log
        )
        self.explainer_manager.explainer.total_step = 0

    def explain(self):
        if self.dataset_name in ["crippen", "flca", "benzene", "alca"]:
            self.explainer_manager.explainer.features = [torch.tensor(i) for i in self.features]
        else:
            self.explainer_manager.explainer.features = torch.tensor(np.asarray(self.features))

        self.explainer_manager.explainer.labels = torch.tensor(self.labels)
        self.explainer_manager.explainer.graphs = to_torch_graph(
            self.graphs, self.explainer_manager.task
        )
        self.explainer_manager.explainer.ground_truth = [torch.tensor(i) for i in self.ground_truth]

        # Get ground_truth for every node
        indices = np.flatnonzero(self.dataset_loader.val_mask)
        if self.logging:
            self.seeds = [0, 1, 2]
            indices = indices[:10]
        # Perform the evaluation 10 times
        folder_path = os.path.join(
            self.dataset_loader.data_root_path,
            "results/confidence_evaluation/logs/",
            self.explainer_name,
            self.dataset_name,
            self.model_name,
            experiment_id(self.explainer_manager.explainer, self.seeds),
        )

        save_score_path = os.path.join(
            self.dataset_loader.data_root_path,
            "results/scores/",
            self.explainer_name,
            self.dataset_name,
            self.model_name,
            experiment_id(self.explainer_manager.explainer, self.seeds),
        )

        if os.path.isfile(os.path.join(save_score_path, "scores.json")) and not self.force_run:
            print("already finished!")
            return self.show_results()

        if not os.path.exists(save_score_path):
            os.makedirs(save_score_path)

        scores = []

        for turn_, s in enumerate(self.seeds):
            print(f"Run {turn_} with seed {s}")
            # Set all seeds needed for reproducibility
            random.seed(int(s))
            torch.manual_seed(s)
            torch.cuda.manual_seed(s)
            np.random.seed(s)

            explainer = self.explainer_manager.explainer
            explainer.prepare(indices)
            explainer.dataset_name = self.dataset_name
            explanations, auc_score = self._fit_and_record(indices, folder_path, s)
            y_true, y_pred = self.prepare_evaluate(explanations)
            rdd_score = self.evaluate_rdd(y_true, y_pred)
            print("auc score:", auc_score, "rdd score: ", rdd_score)

            scores.append([s, auc_score, rdd_score])

        with open(os.path.join(save_score_path, "config.json"), "w") as file:
            json.dump(
                {
                    "dataset": self.dataset_name,
                    "model": self.model_name,
                    "explainer": self.explainer_name,
                    "seeds": self.seeds,
                    "parameters": self.explainer_manager.explainer.serialize_configuration(),
                },
                file,
                indent=2,
            )
        with open(os.path.join(save_score_path, "scores.json"), "w") as f:
            f.write(json.dumps(scores))

        return self.show_results()

    def _fit_and_record(self, indices, directory, seed):
        """Write each epoch immediately so memory does not grow with the epoch count."""
        from pathlib import Path

        folder = Path(directory)
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{seed}_exp_results_by_epoch.json"
        explainer = self.explainer_manager.explainer
        scores = {}
        # Keep the old file intact until all epochs have completed.
        pending = path.with_suffix(".tmp")
        with pending.open("w", encoding="utf-8") as output:
            output.write("{")
            for epoch in tqdm(range(explainer.epochs)):
                loss = explainer.train_1_epoch(epoch, indices)
                explanations = self._predict(indices)
                truth, weights = self.prepare_evaluate(explanations)
                auc = self.evaluate_auc(truth, weights)
                avg_grade = sum(
                    explainer.grade_explanation(mask, explainer.ground_truth[idx], graph)
                    for idx, graph, mask in explanations
                ) / len(explanations)
                scores[epoch] = {"auc": auc, "llm": avg_grade, "train_loss": loss}
                if epoch:
                    output.write(",")
                output.write(f'"{epoch}":')
                json.dump(
                    {
                        "e": epoch,
                        "train_loss": loss,
                        "explanations": [
                            [int(idx), graph.tolist(), mask.tolist()]
                            for idx, graph, mask in explanations
                        ],
                    },
                    output,
                )
            output.write("}")
        pending.replace(path)
        (folder / f"{seed}_score_dict_by_epoch.json").write_text(
            json.dumps(scores), encoding="utf-8"
        )
        return explanations, auc

    @torch.no_grad()
    def _predict(self, indices):
        return [(idx, *self.explainer_manager.explainer.explain(idx)) for idx in indices]

    def prepare_evaluate(self, explanations):
        y_true = []
        y_pred = []
        for idx, graph_, expl_ in explanations:
            graph = graph_.detach().numpy()
            expl = expl_.detach().numpy()
            ground_truth = self.dataset_loader.edge_ground_truth[idx]

            for edge_idx in range(0, expl.shape[0]):  # Consider every edge in the ground truth
                edge_ = graph.T[edge_idx]
                if (
                    edge_[0] == edge_[1]
                ):  # We dont consider self loops for our evaluation (Needed for Ba2Motif)
                    continue
                # Retrieve predictions and ground truth
                y_pred.append(expl[edge_idx])
                y_true.append(ground_truth[edge_idx])
        return y_true, y_pred

    def evaluate_auc(self, y_true, y_pred):
        return roc_auc_score(y_true, y_pred)

    def evaluate_rdd(self, ground_truth, explanation):
        """
        :param: explanation: edge weight vector
        :param: ground_truth: binary/float edge ground truth
        evaluate the reversed distribution distance from explanation to ground truth by f(x_{N})= 1 - root(x_{i}^{2})/N
        :return: float
        """
        assert len(explanation) == len(ground_truth)
        sum_d = 0.0
        for i in range(len(explanation)):
            sum_d += (explanation[i] - ground_truth[i]) ** 2
        return 1 - (sum_d / len(explanation)) ** 0.5

    def evaluation_auc_(self, explanations):
        """Determines based on the task which auc evaluation method should be called to determine the AUC score

        :param task: str either "node" or "graph".
        :param explanations: predicted labels.
        :param ground_truth: ground truth labels.
        :param indices: Which indices to evaluate. We ignore all others.
        :returns: area under curve score.
        """
        if self.explainer_manager.explainer.task == "graph":
            return self.evaluation_auc_graph(explanations)
        elif self.explainer_manager.explainer.task == "node":
            return self.evaluation_auc_node(explanations)

    def evaluation_auc_graph(self, explanations):
        """Evaluate the auc score given explaination and ground truth labels.

        :param explanations: predicted labels.
        :param ground_truth: ground truth labels.
        :param indices: Which indices to evaluate. We ignore all others.
        :returns: area under curve score.
        """
        ys = []
        predictions = []

        for i in explanations:
            idx = i[0]
            graph = i[1].detach().numpy()
            expl = i[2].detach().numpy()
            ground_truth = self.dataset_loader.edge_ground_truth[idx]

            for edge_idx in range(0, expl.shape[0]):  # Consider every edge in the ground truth
                edge_ = graph.T[edge_idx]
                if (
                    edge_[0] == edge_[1]
                ):  # We dont consider self loops for our evaluation (Needed for Ba2Motif)
                    continue

                # Retrieve predictions and ground truth
                predictions.append(expl[edge_idx])
                ys.append(ground_truth[edge_idx])
            a = 0

        score = roc_auc_score(ys, predictions)
        return score

    def show_results(self):
        save_score_path = os.path.join(
            self.dataset_loader.data_root_path,
            "results/scores/",
            self.explainer_name,
            self.dataset_name,
            self.model_name,
            experiment_id(self.explainer_manager.explainer, self.seeds),
        )
        with open(os.path.join(save_score_path, "scores.json"), "r") as f:
            scores = json.loads(f.read())
        auc_scores = [i[1] for i in scores]
        rdd_scores = [i[2] for i in scores]
        auc = np.mean(auc_scores)
        auc_std = np.std(auc_scores)
        rdd = np.mean(rdd_scores)
        rdd_std = np.std(rdd_scores)
        print(self.explainer_name, self.dataset_name, self.model_name)
        print("Auc score: %.4f (%.4f)" % (auc, auc_std))
        print("RDD score: %.4f (%.4f)" % (rdd, rdd_std))

        return {"auc": auc, "auc_std": auc_std, "rdd": rdd, "rdd_std": rdd_std}
