# Experiment Log

| Date  | Method | Setting | Val R@10 | Kaggle R@10 |
|-------|--------|---------|----------|-------------|
| 11/27 | BM25 | title+store+features+desc, 5 reviews concat, k1=1.5, b=0.75 | 0.396 | 0.416 |
| 12/03 | Dense (Contriever-msmarco) | A. concat 5 reviews | 0.366 | - |
| 12/03 | Dense (Contriever-msmarco) | B. mean of review embeddings | 0.380 | - |
| 12/03 | Dense (Contriever-msmarco) | C. max over review scores | 0.385 | 0.39087 |
| 12/03 | Hybrid (BM25 + Dense C) | weighted RRF, alpha=0.4 | 0.448 | 0.45775 |