"""Grade BA-2Motifs candidates with a caller-supplied text completion function."""

import re

from .prompting import Prompter


def parse_grade(response: str) -> int:
    """Parse a single terminal grade, refusing ambiguous or out-of-range scores."""
    match = re.search(r"(?<![\w.+/\-])([0-5])(?:\.0+)?[.!]?\s*$", response)
    if not match:
        raise ValueError("Expected a final integer grade from 0 to 5")
    return int(match.group(1))


class LLM:
    """Use a completion callable and examples supplied by the experiment owner."""

    def __init__(self, train_set=(), test_set=(), *, completion=None):
        self.train_set = list(train_set)
        self.test_set = list(test_set)
        self.completion = completion
        self.prompter = Prompter()

    def get_completion(self, prompt):
        if self.completion is None:
            raise ValueError("Pass a completion(prompt) callable before requesting grades")
        return self.completion(prompt)

    def test_llm_grade(self, prompt_type=10):
        """Return legacy [class, reply] rows. Only training examples become demonstrations."""
        examples = {}
        for row in self.train_set:
            examples.setdefault(row[4], row[3])
        prefix = "".join(f"{edges}, grade: {grade}\n" for grade, edges in sorted(examples.items()))
        rows = []
        for row in self.test_set:
            prompt = self.prompter.prompt([row[0], row[3], prefix], prompt_type)
            rows.append([str(row[2]), self.get_completion(prompt)])
        return rows


def make_grader(completion, *, examples="", top_k=5, name="prompt"):
    """Select unique undirected edges by score. Never include the reference mask."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    client = LLM(completion=completion)

    def grade(explanation, ground_truth, graph):
        scores = explanation.detach().cpu().reshape(-1)
        if scores.numel() != graph.shape[1]:
            raise ValueError("Expected one weight per edge")
        edges = graph.detach().cpu()
        candidates = []
        for i in scores.argsort(descending=True, stable=True).tolist():
            edge = sorted(edges[:, i].tolist())
            if edge[0] != edge[1] and edge not in candidates:
                candidates.append(edge)
            if len(candidates) == top_k:
                break
        prompt = client.prompter.prompt([edges, candidates, examples])
        return parse_grade(client.get_completion(prompt)) / 5.0

    grade.__name__ = f"{name}_top{top_k}"
    return grade
