# 20262R0136DATA30400 — Which Product Are These Reviews About?

DATA304 Big Data Analysis final project (student ID 2023190779).
Given five reviews, retrieve the top-10 candidate products from a 50,000-item catalog.

## Final solution
BM25 (lexical) + fine-tuned Contriever (dense), combined with weighted Reciprocal Rank Fusion.

1. **BM25** over item text (title + store + features + description), query = five reviews concatenated → top-100.
2. **Dense retrieval**: `facebook/contriever-msmarco` fine-tuned with learning-to-rank
   (list-wise binary loss with in-batch negatives, one (review, gold item) pair per example).
   Each review is encoded separately; an item's score is the max over the five reviews → top-100.
3. **Weighted RRF**: score = α / (60 + rank_BM25) + (1 − α) / (60 + rank_dense), α = 0.3 (chosen on validation).

Final Kaggle score: **Recall@10 = 0.55292** (`2023190779_final.csv`, produced by `run.sh`).

## Results (Recall@10)
The final row is produced by `main.py`. Other fine-tuned rows come from `finetune_ltr.ipynb` (same code); GPU non-determinism changes scores by less than 0.005.

| Method | Validation (2,000 held-out train queries) | Kaggle |
| --- | --- | --- |
| BM25 | 0.396 | 0.41635 |
| Dense, zero-shot Contriever (per-review max) | 0.3845 | 0.39087 |
| Hybrid, zero-shot (α = 0.4, reciprocal rank without constant) | 0.448 | 0.45775 |
| Dense, fine-tuned (learning to rank) | 0.480 | 0.50871 |
| **Hybrid, fine-tuned (α = 0.3) — final, `main.py`** | **0.5455** | **0.55292** |

## How to reproduce
Environment: AWS SageMaker notebook instance, NVIDIA L4 (24 GB) GPU, `conda_pytorch` kernel, Python 3.10.

1. Clone the repository and place the data (not included in this repo) as follows:
   ```
   20262R0136DATA30400/
   └── data/project_release/
       ├── catalog.json
       ├── train_gold.json
       └── test_queries.json
   ```
2. Run the whole pipeline:
   ```bash
   bash run.sh
   ```
   `run.sh` installs `requirements.txt` and runs `main.py`, which builds BM25, fine-tunes Contriever,
   encodes the catalog and writes **`2023190779_final.csv`** (the final Kaggle submission).
   Total runtime is about 30–40 minutes on one L4 GPU.

Random seeds are fixed (`random`, `numpy`, `torch`, `torch.cuda` = 42) and cuDNN is set to deterministic mode.
The fine-tuned model is saved to `models/contriever-ltr/` (excluded from git because of its size; `main.py` re-creates it).

## Files
| File | Purpose |
| --- | --- |
| `main.py` | Final pipeline → `2023190779_final.csv` |
| `run.sh` | One-command reproduction |
| `bm25_baseline.ipynb` | BM25 baseline experiment |
| `dense_retrieval.ipynb` | Zero-shot dense retrieval (concat / mean / max) and zero-shot hybrid |
| `finetune_ltr.ipynb` | Fine-tuning experiment, α sweep on validation |
| `experiments.md` | Experiment log |
| `requirements.txt` | Python packages |
