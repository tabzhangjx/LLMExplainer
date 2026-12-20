<div align="center">

# LLMExplainer

**[LLMExplainer: Large Language Model based Bayesian Inference for Graph Explanation Generation](https://arxiv.org/abs/2407.15351)**

Jiaxing Zhang · Jiayi Liu · Dongsheng Luo · Jennifer Neville · Hua Wei

<a href="https://arxiv.org/abs/2407.15351"><img alt="Agent4IR @ KDD 2025" src="https://img.shields.io/badge/Agent4IR%20%40%20KDD%202025-24466D"></a>
<a href="https://arxiv.org/abs/2407.15351"><img alt="arXiv 2407.15351" src="https://img.shields.io/badge/arXiv-2407.15351-B31B1B"></a>
<a href="#installation"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB"></a>
<a href="#installation"><img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C"></a>

<a href="https://arxiv.org/abs/2407.15351">Paper</a> · <a href="https://tabzhangjx.github.io/LLMExplainer/">Project page</a> · <a href="https://link.springer.com/chapter/10.1007/978-3-032-11477-8_12">Revised chapter</a> · <a href="#quick-start">Quick start</a> · <a href="#experiments">Experiments</a> · <a href="#citation">Citation</a>

</div>

LLMExplainer studies how a language model can provide prior information about candidate subgraphs. A grader assigns a scalar score to each candidate. The explainer uses that score to control how much noise enters the edge mask during training.

The [2024 preprint](https://arxiv.org/abs/2407.15351) was followed by the Agent4IR workshop at KDD 2025. The revised chapter appeared in 2026 as [Retrieval-Augmented Graph Explanation with LLM-Based Bayesian Inference](https://link.springer.com/chapter/10.1007/978-3-032-11477-8_12).

## Interactive project page

[Explore the method](https://tabzhangjx.github.io/LLMExplainer/#idea) · [Compare published results](https://tabzhangjx.github.io/LLMExplainer/#results) · [Build a command](https://tabzhangjx.github.io/LLMExplainer/#code) · [Download the comparison CSV](https://tabzhangjx.github.io/LLMExplainer/results.csv)

The [CPU check](https://tabzhangjx.github.io/LLMExplainer/cpu-check.csv) pairs seeds 7, 17 and 27 for one explainer epoch. It tests the code path independently of the published benchmark. After installing the dependencies, run the [check script](examples/project_check.py) from the repository root.

```bash
python examples/project_check.py data/dataset/ba2motif.pkl
```

Save [BA-2motif.pkl](https://github.com/tabzhangjx/MixupExplainer/blob/b9fda82ce76932fcb59687e1f849768a5253e0c6/MixupExplainer/ExplanationEvaluation/datasets/pkls/BA-2motif.pkl) as `data/dataset/ba2motif.pkl`. The script checks the file digest before loading it and stores its run in a temporary directory. Both graders are local controls. Neither queries a language model.

The static site lives on the [gh-pages branch](https://github.com/tabzhangjx/LLMExplainer/tree/gh-pages).

## Installation

Run commands from the repository root. The CPU environment was tested with Python 3.12, PyTorch 2.5.1 and PyTorch Geometric 2.6.1.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then install the pinned dependencies.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Preview the resolved settings with `python run.py explain --dry-run`. Use `python run.py train --help` or `python run.py explain --help` for all options.

## Quick start

Inspect 1,000 archived replies offline. This command only requires Python.

```bash
python -m LLM_Grader.main
```

It prints a grade histogram and counts replies that cannot be parsed. Each archived row contains a class label and text. The rows lack a stable graph ID, so the command does not align replies with training examples.

For a local end-to-end check, prepare [BA-2Motifs](#data) and run the annotation-based grader.

```bash
python run.py train --dataset ba2motif --epochs 1 --seed 42
python run.py explain --dataset ba2motif --grader reference --epochs 1 --seeds 7
```

> **Evaluation scope**
>
> The default grader reads edge annotations. Use it to check the pipeline. A claim about LLM performance requires an independent grader, documented prompts and the corresponding experimental protocol.

## Data

The [data directory](data/) contains archived logs. Supply graph files separately for training.

| Dataset key | File under `data/dataset/` |
| --- | --- |
| `ba2motif` | `ba2motif.pkl` |
| `mutag` | `Mutagenicity.pkl` |
| `benzene` | `dataverse_files/benzene.npz` |
| `flca` | `dataverse_files/fluoride_carbonyl.npz` |
| `alca` | `dataverse_files/alkane_carbonyl.npz` |

For a BA-2Motifs example, download [BA-2motif.pkl from MixupExplainer](https://github.com/tabzhangjx/MixupExplainer/blob/main/MixupExplainer/ExplanationEvaluation/datasets/pkls/BA-2motif.pkl) and save it as `data/dataset/ba2motif.pkl`. The loader expects adjacency matrices, node features and one-hot class labels. This file was used for a one-epoch CPU check. Confirm dataset versions and splits before comparing with the paper.

The default root is `data/`. To keep runs separate, set `XAIG_DATA_DIR` to another root containing a `dataset/` subdirectory. Relative paths resolve from the repository root. Only load pickle files and checkpoints you trust.

## Experiments

```bash
python run.py train --dataset ba2motif --seed 42
python run.py explain --dataset ba2motif --grader reference --seeds 0 1 2
python run.py explain --dataset ba2motif --grader random --seeds 0 1 2
```

| Grader | Signal | Intended use |
| --- | --- | --- |
| `reference` | Fraction of annotated edges among the top k scores, with k equal to the number of positives | Check edge alignment with known labels |
| `random` | Seeded uniform random weight | Ablation control |
| Python callback | A caller-supplied reply scored from 0 to 5, divided by 5 | Custom BA-2Motifs experiments |

Both CLI modes run locally. The defaults are up to 3,000 predictor epochs with seed 42 and 100 explainer epochs with seeds 0–9.

### Connect a grader

The following example uses a deterministic stub so you can inspect the interface without credentials. It expects the trained BA-2Motifs checkpoint. Replace `complete` with your own function to perform inference. Use a distinct `name` for each model and prompt setup.

```python
from experiments.cli import parse_args
from experiments.runner import run, settings
from LLM_Grader.LLM_solution import make_grader


def complete(prompt: str) -> str:
    return "The grade is 4."


config = settings(parse_args(["explain", "--epochs", "1", "--seeds", "7"]))
grader = make_grader(complete, name="stub", top_k=5)
run(config, grader=grader)
```

The adapter uses the released BA-2Motifs prompt template, selects distinct undirected edges and accepts demonstration text via `examples=`. Its top-k rule is an integration example. It does not implement retrieval from the revised paper. A remote callback can send graph data and incur charges for every training and evaluation request. The repository ships without a hosted client or credentials.

## Results and checkpoints

The trainer selects a checkpoint at `data/checkpoints/GraphGCN/ba2motif/best_model`. Explanation runs write `config.json` and `scores.json` under `data/results/scores/<explainer>/<dataset>/GraphGCN/<run-id>/`. Each score row is `[seed, AUC, RDD]`. RDD is one minus the root mean squared error of the edge scores.

The run ID depends on explainer settings and seeds. Changing the predictor or dataset contents in place does not change the ID. Repeating a run can replace its files. Use separate data roots to preserve comparisons.

The per-epoch explanations, training losses and scores live under `data/results/confidence_evaluation/logs/`. The historical `llm` field records the active grader's average, including in local modes. Record the grader, model version, demonstrations and decoding parameters with any reported results.

## Code map

| Module | Role |
| --- | --- |
| [`experiments/runner.py`](experiments/runner.py) | Select local scoring or inject a grader |
| [`explainers/LLMExplainer.py`](explainers/LLMExplainer.py) | Trainable mask and score-dependent perturbation |
| [`LLM_Grader/LLMExplaining.py`](LLM_Grader/LLMExplaining.py) | Evaluation and per-epoch logs |
| [`LLM_Grader/grading.py`](LLM_Grader/grading.py) | Reference and random controls |
| [`LLM_Grader/prompting.py`](LLM_Grader/prompting.py) | Graph prompt templates |
| [`LLM_Grader/LLM_solution.py`](LLM_Grader/LLM_solution.py) | Callback adapter and response parsing |

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use generated graphs, a local stub and bundled reply logs. They exercise checkpoint loading, grading, parsing and two explainer epochs without credentials or external services. These checks cover execution and numerical consistency. For benchmark results and the full protocol, see the [paper](https://arxiv.org/abs/2407.15351).

## Citation

Cite the version you use. The first entry refers to the preprint and the second to the revised chapter.

```bibtex
@misc{zhang2024llmexplainer,
  title = {{LLMExplainer: Large Language Model based Bayesian Inference for Graph Explanation Generation}},
  author = {Jiaxing Zhang and Jiayi Liu and Dongsheng Luo and Jennifer Neville and Hua Wei},
  year = {2024},
  eprint = {2407.15351},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2407.15351}
}

@inproceedings{zhang2026retrieval,
  title = {{Retrieval-Augmented Graph Explanation with LLM-Based Bayesian Inference}},
  author = {Jiaxing Zhang and Jiayi Liu and Dongsheng Luo and Jennifer Neville and Hua Wei},
  year = {2026},
  booktitle = {AI Agent for Information Retrieval: Generating and Ranking},
  series = {Communications in Computer and Information Science},
  volume = {2695},
  publisher = {Springer Nature Switzerland},
  pages = {140--160},
  doi = {10.1007/978-3-032-11477-8_12},
  url = {https://link.springer.com/chapter/10.1007/978-3-032-11477-8_12}
}
```
