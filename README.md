# 🔗 TAGA: Task-Adaptive Graph Tokenization Augmentation Framework

TAGA converts graph-structured inputs into task-adaptive group tokens that can be consumed directly by a large language model (LLM). Instead of relying on a fixed graph vocabulary, TAGA learns soft node-to-channel assignments from context-aware node representations and uses the resulting group tokens as structural augmentation signals for answer generation.

<p align="center">
  <img src="assets/framework.png" alt="Overview of the TAGA framework" width="100%">
</p>
<p align="center"><em>Overview of TAGA: Latent Tokenizer, Adaptive Entropy Gating, and LLM Generator.</em></p>

## 🧠 Method Overview

TAGA contains three components:

1. **Latent Tokenizer.** A graph encoder first produces context-aware node representations. Layer-specific projections map the nodes to latent channels, and normalized node-to-channel attribution scores form a soft, task-adaptive partition. The final-layer mapping produces the raw group tokens.
2. **Adaptive Entropy Gating (AEG).** Node-level attribution scores are summarized into task-adaptive channel scores. Their normalized entropy is then used to calibrate the channel weights, emphasizing informative group tokens while reducing unstable or weakly supported structural signals.
3. **LLM Generator.** The entropy-weighted group tokens and the natural-language task instruction jointly condition a frozen LLM to generate the answer.

The framework is evaluated on molecular graph classification, property regression, and molecule caption generation. 


## 🧪 Datasets

| Task | Category | Datasets |
|------|----------|----------|
| Classification | Toxicity | SIDER, ClinTox, Tox21 |
| Classification | Biochemistry | BACE, HIV, MUV |
| Classification | Physiology | BBBP, CYP450 |
| Regression | Physical chemistry | ESOL, FreeSolv, Lipophilicity (Lipo) |
| Regression | Quantum chemistry | QM9 |
| Generation | Molecule captioning | ChEBI-20 |

Property-prediction datasets use an 80/10/10 scaffold split. In the molecular experiments, the learned group tokens can be localized to graph regions and interpreted post hoc as implicit motifs.

## 🚀 Quick Start

Run all commands from the repository root. Place the base LLM checkpoint under `llm_ckpt/` and prepare each task dataset as JSONL files under `dataset/<dataset>/` before training or evaluation.

### Environment Preparation
```
# create a new environment
conda create -n taga python=3.10
conda activate taga

# install pytorch. Modify the command to align with your own CUDA version.
pip3 install torch  --index-url https://download.pytorch.org/whl/cu118

# install related libraries
pip install -r requirements.txt

# install flash-attn
pip install flash-attn --no-build-isolation

# install pyg
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
```

### Data Preparation
You can prepare the datasets by referring to [TAGLAS](https://github.com/JiaruiFeng/TAGLAS).
We are also working on releasing the preprocessed datasets.


### Classification

Train and evaluate all supported classification datasets:

```bash
bash scripts/run_all_cls.sh
```

Evaluate existing classification checkpoints:

```bash
bash scripts/eval_all.sh
```

### Regression

Train and evaluate QM9:

```bash
bash scripts/run_qm9.sh
```

Train and evaluate the configured physical-chemistry dataset:

```bash
bash scripts/run_pc.sh
```

### Molecule Caption Generation

Train and evaluate ChEBI-20:

```bash
bash scripts/run_chebi20.sh
```
