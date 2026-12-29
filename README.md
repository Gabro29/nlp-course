# Natural Language Processing @ UNIPA

Exam project for the Natural Language Processing course, part of the Master's Degree in Computer Engineering at the University of Palermo (UNIPA).

The project addresses **SemEval-2027 Task 8: StereoQueerEval** (*Identification of Stereotypes and Hate Speech Targeting the LGBTQIA+ Community*), focusing on **Subtask A** (binary stereotype detection) on the Italian dataset of YouTube comments.

## Project Overview

- **Task:** Subtask A — binary classification (`stereotype`: `no` / `yes`), evaluated with official **Macro-F1**.
- **Approaches:**
  - Lexical baselines with multi-block **TF-IDF** (word n-grams, char n-grams, stylistic features).
  - Frozen **multilingual** (`E5-Large`, `BGE-M3`, `Qwen3-Embedding-0.6B`) and **Italian** (`BERTino`, `SBERT-IT`, `ModernBERT-IT`, `HateITA`, `SetFit-HS-IT`) embeddings with linear and kernel classifiers.
  - Interpretable two-stage neural architecture (**`StereoToneNet` + Dual K-Means**), separating tone (`hate_speech`) and `stereotype` into two 64D spaces quantized into `2 × 8` discrete prototypes.
- **Validation:** 5×4 Nested Cross-Validation (`StratifiedGroupKFold` grouped by video) with inner threshold tuning, paired cluster bootstrap significance tests, and a sealed holdout split.

> **Note:** The official dataset (`dataset/`), cached embeddings (`embeddings*/`), and serialized models (`*.pkl`) are excluded via `.gitignore` (in compliance with SemEval Terms of Use and repository size limits).

## Repository Structure

- `Gabriele_LoCascio_taskA.ipynb` — main notebook for Subtask A (EDA, cleaning, modeling, error analysis, and holdout evaluation).
- `scripts/` — official SemEval evaluation scripts.
- `images/` — architecture diagrams.
- `report/` — ACL/SemEval LaTeX report (`main.tex`, `custom.bib`, `main.pdf`).

## Tech Stack

- **Python**
- **PyTorch:** `StereoToneNet` training and GPU inference
- **HuggingFace (`transformers`, `sentence-transformers`):** frozen multilingual and Italian encoders
- **scikit-learn:** TF-IDF pipelines, linear/SVM classifiers, K-Means quantization, Nested CV
- **spaCy & NLTK:** Italian lemmatization, preprocessing, and stopword handling
- **NumPy, Pandas, SciPy, Matplotlib & Seaborn:** data analysis, cluster bootstrap, and visualization
