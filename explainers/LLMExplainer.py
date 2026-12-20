import torch
import torch_geometric as ptgeom
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from explainers.BaseExplainer import BaseExplainer
from LLM_Grader.grading import reference_grade
from utils.dataset_util.data_utils import index_edge


class LLMExplainer(BaseExplainer):
    def __init__(
        self,
        model_to_explain,
        graphs,
        features,
        task,
        model_type,
        loss_type,
        epochs=100,
        lr=0.005,
        temp=(5.0, 1.0),
        reg_coefs=(0.0003, 0.3),
        sample_bias=0,
    ):
        super().__init__(model_to_explain, graphs, features, task, model_type, loss_type)

        self.epochs = epochs
        self.lr = lr
        self.temp = temp
        self.reg_coefs = reg_coefs
        self.sample_bias = sample_bias
        self.grader = reference_grade
        self.mean = 0
        self.std = 1
        self.config = {
            "epochs": self.epochs,
            "lr": self.lr,
            "temp": self.temp,
            "reg_coefs": self.reg_coefs,
            "sample_bias": self.sample_bias,
            "task": self.task,
            "type": self.model_type,
            "loss_name": self.loss_name,
        }

        if self.task == "graph":
            self.expl_embedding = self.model_to_explain.embedding_size * 2
        else:
            self.expl_embedding = self.model_to_explain.embedding_size * 3

    # @func_timer
    def _create_explainer_input(self, pair, embeds, node_id):
        """
        Given the embeddign of the sample by the model that we wish to explain, this method construct the input to the mlp explainer model.
        Depending on if the task is to explain a graph or a sample, this is done by either concatenating two or three embeddings.
        :param pair: edge pair
        :param embeds: embedding of all nodes in the graph
        :param node_id: id of the node, not used for graph datasets
        :return: concatenated embedding
        """
        rows = pair[0]
        cols = pair[1]
        row_embeds = embeds[rows]
        col_embeds = embeds[cols]
        if self.task == "node":
            node_embed = embeds[node_id].repeat(rows.size(0), 1)
            input_expl = torch.cat([row_embeds, col_embeds, node_embed], 1)
        else:
            # Node id is not used in this case
            input_expl = torch.cat([row_embeds, col_embeds], 1)
        return input_expl

    def _sample_graph(self, sampling_weights, temperature=1.0, bias=0.0, training=True):
        """
        Implementation of the reparamerization trick to obtain a sample graph while maintaining the posibility to backprop.
        :param sampling_weights: Weights provided by the mlp
        :param temperature: annealing temperature to make the procedure more deterministic
        :param bias: Bias on the weights to make samplign less deterministic
        :param training: If set to false, the samplign will be entirely deterministic
        :return: sample graph
        """
        if training:
            bias = bias + 0.0001  # If bias is 0, we run into problems
            eps = (bias - (1 - bias)) * torch.rand(sampling_weights.size()) + (1 - bias)
            gate_inputs = torch.log(eps) - torch.log(1 - eps)
            gate_inputs = (gate_inputs + sampling_weights) / temperature
            graph = torch.sigmoid(gate_inputs)
        else:
            graph = torch.sigmoid(sampling_weights)
        return graph

    def grade_explanation(self, explanation, ground_truth, graph):
        return self.grader(explanation, ground_truth, graph)

    def prepare(self, indices=None):
        """
        Before we can use the explainer we first need to train it. This is done here.
        :param indices: Indices over which we wish to train.
        """
        # Creation of the explainer_model is done here to make sure that the seed is set
        self.explainer_model = nn.Sequential(
            nn.Linear(self.expl_embedding, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        if indices is None:  # Consider all indices
            indices = range(0, self.graphs.size(0))

        self.confidence_auc_score = []
        self.optimizer = Adam(self.explainer_model.parameters(), lr=self.lr)
        self.temp_schedule = lambda e: self.temp[0] * (
            (self.temp[1] / self.temp[0]) ** (e / self.epochs)
        )
        # self.train(indices=indices)

    def train(self, indices=None):
        """Train after prepare. Per-epoch experiment logs live in LLMExplaining."""
        if indices is None:
            indices = range(len(self.graphs))
        self.train_res_dict = {}
        for epoch in tqdm(range(self.epochs)):
            loss = self.train_1_epoch(epoch, indices)
            self.train_res_dict[epoch] = {"e": epoch, "train_loss": loss}

    def train_1_epoch(self, e, indices=None):
        self.explainer_model.train()

        self.optimizer.zero_grad()
        loss = torch.FloatTensor([0]).detach()
        t = self.temp_schedule(e)
        if indices is None:
            indices = range(len(self.graphs))
        if self.task == "node":
            embeds = self.model_to_explain.embedding(self.features, self.graphs).detach()

        for n in indices:
            n = int(n)
            if self.task == "node":
                # Similar to the original paper we only consider a subgraph for explaining
                feats = self.features
                graph = ptgeom.utils.k_hop_subgraph(n, 3, self.graphs)[1]
            else:
                feats = self.features[n].detach()
                graph = self.graphs[n].detach()
                embeds = self.model_to_explain.embedding(feats, graph).detach()

            # Sample possible explanation
            input_expl = self._create_explainer_input(graph, embeds, n).unsqueeze(0)
            sampling_weights = self.explainer_model(input_expl)
            mask = self._sample_graph(sampling_weights, t, bias=self.sample_bias).squeeze()

            gt = self.ground_truth[n]
            self.llm_score = self.grade_explanation(mask, gt, graph)

            llm_mask = mask * self.llm_score + (1 - self.llm_score) * torch.randn_like(mask)
            llm_mask = torch.sigmoid(llm_mask)

            masked_pred = self.model_to_explain(feats, graph, edge_weights=llm_mask)
            original_pred = self.model_to_explain(feats, graph)

            id_loss = self.loss(masked_pred, original_pred, llm_mask, self.reg_coefs)
            loss += id_loss

        # print(e, loss)
        loss = loss.to(torch.float32)
        loss.backward()

        self.optimizer.step()
        return loss.item()

    def explain(self, index):
        """
        Given the index of a node/graph this method returns its explanation. This only gives sensible results if the prepare method has
        already been called.
        :param index: index of the node/graph that we wish to explain
        :return: explanaiton graph and edge weights
        """

        self.explainer_model.eval()
        index = int(index)
        if self.task == "node":
            # Similar to the original paper we only consider a subgraph for explaining
            graph = ptgeom.utils.k_hop_subgraph(index, 3, self.graphs)[1]
            embeds = self.model_to_explain.embedding(self.features, self.graphs).detach()
        else:
            feats = self.features[index].clone().detach()
            graph = self.graphs[index].clone().detach()
            embeds = self.model_to_explain.embedding(feats, graph).detach()

        # Use explainer mlp to get an explanation
        input_expl = self._create_explainer_input(graph, embeds, index).unsqueeze(dim=0)
        sampling_weights = self.explainer_model(input_expl)
        mask = self._sample_graph(sampling_weights, training=False).squeeze()

        expl_graph_weights = torch.zeros(graph.size(1))  # Combine with original graph
        for i in range(0, mask.size(0)):
            pair = graph.T[i]
            t = index_edge(graph, pair)
            expl_graph_weights[t] = mask[i]

        return graph, expl_graph_weights

    def serialize_configuration(self):
        return (
            self.grader.__name__
            + "_"
            + "lr_"
            + str(self.lr)
            + "_epochs_"
            + str(self.epochs)
            + "_reg_coefs_"
            + str(self.reg_coefs[0])
            + "_"
            + str(self.reg_coefs[1])
            + "_sample_bias_"
            + str(self.sample_bias)
            + "_temp_"
            + str(self.temp[0])
            + str(self.temp[1])
            + "_loss_"
            + self.loss_name
        )
