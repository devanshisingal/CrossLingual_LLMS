# Cross-Lingual Indic LLM Research & Parameter-Efficient Domain Adaptation

> **Investigation of Structural Graph Priors and Parameter-Efficient Fine-Tuning (PEFT / LoRA) for Low-Resource Indic Language Modeling (Gujarati ↔ English)**

---

## 📌 Executive Summary

This repository contains the full codebase, experimental logs, and trained adapter weights for research into low-resource Indic language modeling across two complementary paradigms:

1. **Phase 1 (Mechanistic DL from Scratch):** Empirical study on injecting statistical PMI bilingual graph priors into causal self-attention ($QK^T/\sqrt{d} + \lambda G$) with control baselines (Random Graph, Learned Graph).
2. **Phase 2 (Foundation Model Domain Adaptation):** Parameter-efficient adaptation (LoRA, $r=16, \alpha=32$) of **Google Gemma-3 (268M)** on Gujarati ↔ English subtitle dialogue from OPUS-100, achieving a **99.75% reduction in validation perplexity** ($30,120 \to 74.13$) updating only **0.274%** of network parameters.

For the full academic report, exact numbers, and failure analysis, see **[FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md)**.

---

## 🚀 Key Experimental Results

### Phase 2: Gemma-3 LoRA Domain Adaptation
| Metric | Baseline (Zero-Shot) | LoRA-Adapted Gemma-3 |
|---|---|---|
| **Validation Loss** | 10.3130 | **4.3059** |
| **Validation Perplexity (PPL)** | 30,120.43 | **74.13** (**99.75% drop**) |
| **Trainable Parameters** | — | **737,280 / 268.8M (0.274%)** |
| **Adapter Checkpoint Size** | — | **1.48 MB** |
| **Training Device & Time** | — | Apple Silicon M1 (MPS) in **80.5s** |

### Phase 1: Custom Graph Attention (15M Scratch Models)
| Model Variant | Gujarati Val PPL | English Val PPL | Key Observation |
|---|---|---|---|
| **Vanilla Baseline** | 551.76 | 119.91 | Control model |
| **Static-Graph ($\lambda=1.0$)** | 546.17 | 119.97 | ~1% gain over baseline |
| **Random-Graph Control** | **544.73** | **117.48** | Unstructured noise matched static prior |
| **Learned-Graph** | 549.29 | 119.56 | Learned bilinear bias matrix |

---

## 📁 Repository Structure

```text
├── FINAL_RESEARCH_REPORT.md         # Full research paper & empirical analysis
├── cross_lingual_graph/             # Phase 1: Custom Attention Research from Scratch
│   ├── data/build_graph.py          # PMI-based statistical bilingual dictionary
│   ├── src/model_graph.py           # GraphAugmentedSelfAttention (Q K^T / sqrt(d) + lambda * G)
│   ├── src/model_baseline.py        # 15M Causal Transformer Decoder
│   ├── src/evaluate.py              # Perplexity evaluation routines
│   └── run_experiment.py            # Phase 1 runner for all 4 variants
├── lora_indic_adaptation/           # Phase 2: Foundation Model PEFT
│   ├── data_module.py               # Dialogue instruction dataset with prompt masking
│   ├── train_lora.py                # LoRA training pipeline on Apple Silicon (MPS)
│   ├── evaluate_lora.py             # Side-by-side translation evaluation
│   └── outputs/gemma3_lora_indic/   # Trained LoRA adapter & training curves
│       ├── adapter_model.safetensors # Fine-tuned adapter weights (1.48 MB)
│       ├── adapter_config.json      # LoRA hyperparameter configuration
│       ├── training_history.json    # Loss & perplexity trajectory per step
│       └── evaluation_comparison.json # Qualitative test predictions
└── .gitignore
```

---

## 🛠️ Quickstart & Reproduction

### Prerequisites
* Python 3.10+
* PyTorch (with MPS or CUDA support)
* Transformers, PEFT, Datasets

### Installation
```bash
python3 -m venv env
source env/bin/activate
pip install torch transformers peft datasets accelerate
```

### Run Phase 2: Gemma-3 LoRA Fine-Tuning
```bash
cd lora_indic_adaptation
python3 train_lora.py
python3 evaluate_lora.py
```

### Run Phase 1: From-Scratch Graph Attention
```bash
cd cross_lingual_graph
python3 run_experiment.py --variant baseline
python3 run_experiment.py --variant static_graph
```

---

## 📄 License & Attribution
Developed by Pranav Thobhani for research in Multilingual Large Language Models and Cross-Lingual Transfer.
