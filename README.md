# Cross-Lingual Indic LLM Research & Parameter-Efficient Domain Adaptation

> **Investigation of Structural Graph Priors and Parameter-Efficient Fine-Tuning (PEFT / LoRA) for Low-Resource Indic Language Modeling (Gujarati ↔ English)**

---

## 📌 Executive Summary

This repository contains the codebase, experimental logs, and trained adapter weights for research into low-resource Indic language modeling and entertainment domain adaptation (dialogue / subtitle translation):

1. **Mechanistic DL Investigation:** Empirical study on injecting statistical PMI bilingual graph priors into causal self-attention ($QK^T/\sqrt{d} + \lambda G$) with control baselines (Random Graph, Learned Graph).
2. **Foundation Model Domain Adaptation:** Parameter-efficient adaptation (LoRA, $r=16, \alpha=32$) of **Google Gemma-3 (268M)** on Gujarati ↔ English subtitle dialogue from OPUS-100, achieving a **99.75% reduction in validation perplexity** ($30,120 \to 74.13$) updating only **0.274%** of network parameters.

For the full academic report, exact numbers, and failure analysis, see **[FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md)**.

---

## 🚀 Key Experimental Results

| Metric | Baseline (Zero-Shot) | LoRA-Adapted Gemma-3 |
|---|---|---|
| **Validation Loss** | 10.3130 | **4.3059** |
| **Validation Perplexity (PPL)** | 30,120.43 | **74.13** (**99.75% drop**) |
| **Trainable Parameters** | — | **737,280 / 268.8M (0.274%)** |
| **Adapter Checkpoint Size** | — | **1.48 MB** |
| **Training Device & Time** | — | Apple Silicon M1 (MPS) in **80.5s** |

---

## 📁 Repository Structure

```text
├── FINAL_RESEARCH_REPORT.md         # Comprehensive research paper & benchmark data
├── lora_indic_adaptation/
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

### Run LoRA Fine-Tuning
```bash
cd lora_indic_adaptation
python3 train_lora.py
```

### Run Evaluation
```bash
python3 evaluate_lora.py
```

---

## 📄 License & Attribution
Developed by Pranav Thobhani for research in Multilingual Large Language Models and Cross-Lingual Transfer.
