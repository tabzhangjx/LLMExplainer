import pytest
import torch

from LLM_Grader.grading import reference_grade
from LLM_Grader.LLM_solution import make_grader, parse_grade
from LLM_Grader.main import DEFAULT, summarize


def test_reference():
    weights = torch.tensor([0.9, 0.8, 0.7])
    assert reference_grade(weights, torch.tensor([1, 0, 1]), None) == 0.5
    assert reference_grade(weights, torch.zeros(3), None) == 0


def test_prompt_adapter():
    prompts = []

    def reply(prompt):
        prompts.append(prompt)
        return "The grade is 4."

    grader = make_grader(reply, top_k=1)
    graph = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    assert grader(torch.tensor([0.8, 0.7, 0.4, 0.0]), None, graph) == 0.8
    assert "[[0, 1]]" in prompts[0]
    for response in ("no score", "15", "3.5", "-1", "4/5"):
        with pytest.raises(ValueError):
            parse_grade(response)


def test_archived_replies():
    stats = summarize(DEFAULT)
    assert stats["responses"] == 1000
    assert sum(stats["grades"].values()) + stats["unparsed"] == 1000
