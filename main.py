"""Final solution: BM25 + fine-tuned Contriever (in-batch negatives) hybrid, weighted RRF.
Writes 2023190779_final.csv. Data must be in data/project_release/.
Usage: python main.py
"""
import json, random, re, time, os, csv
import numpy as np
import torch
import torch.nn.functional as F
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from transformers import get_linear_schedule_with_warmup

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DATA = "data/project_release"
MODEL_DIR = "models/contriever-ltr"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

# 1. Load data
catalog = json.load(open(f"{DATA}/catalog.json"))
if isinstance(catalog, dict):
    catalog = [{**v, "item_id": k} for k, v in catalog.items()]
train = json.load(open(f"{DATA}/train_gold.json"))
test = json.load(open(f"{DATA}/test_queries.json"))

item_ids = [it["item_id"] for it in catalog]
id2idx = {iid: i for i, iid in enumerate(item_ids)}

def item_text(it):
    return " ".join(str(it.get(k, "") or "") for k in ["title", "store", "features", "description"])

def review_texts(q):
    return [(r.get("text", "") or "") for r in q["reviews"]]

item_texts = [item_text(it) for it in catalog]

# same validation split as the BM25 / dense notebooks
val = random.Random(42).sample(train, 2000)
val_ids = {q["query_id"] for q in val}
tr = [q for q in train if q["query_id"] not in val_ids]
print(len(catalog), len(tr), len(val), len(test))

# 2. BM25 (same as bm25_baseline.ipynb) -> top-100 candidates for val and test
nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english"))

def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]

def build_bm25(doc_texts, k1=1.5, b=0.75):
    vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    tf = vec.fit_transform(doc_texts).tocsr().astype(np.float32)
    N = tf.shape[0]
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
    dl = np.asarray(tf.sum(axis=1)).ravel()
    rows = np.repeat(np.arange(N), np.diff(tf.indptr))
    f = tf.data
    tf.data = idf[tf.indices] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl[rows] / dl.mean()))
    return vec, tf

vec, D = build_bm25(item_texts)
DT = D.T.tocsr()

def bm25_topk(queries, k=100, chunk=1000):
    out = []
    for s in range(0, len(queries), chunk):
        Q = vec.transform([" ".join(review_texts(q)) for q in queries[s:s + chunk]])
        S = torch.from_numpy((Q @ DT).toarray()).to(device)
        out.append(torch.topk(S, k, dim=1).indices.cpu().numpy())
    return np.vstack(out)

def recall_at_10(top, queries):
    gold = np.array([id2idx[q["item_id"]] for q in queries])
    return float((top[:, :10] == gold[:, None]).any(axis=1).mean())

v_bm25 = bm25_topk(val)
t_bm25 = bm25_topk(test)
print("BM25 val R@10:", recall_at_10(v_bm25, val))   # should be ~0.396

# 3. Fine-tune with in-batch negatives (list-wise binary loss)
model = SentenceTransformer("facebook/contriever-msmarco", device=device)

Q_LEN, D_LEN = 128, 256   # max tokens for a review / an item
BATCH, ROUNDS, LR, SCALE = 64, 5, 2e-5, 20.0

def embed(texts, max_len):
    model.max_seq_length = max_len
    feats = model.tokenize(texts)
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    return model(feats)["sentence_embedding"]

# one round = every training query once, with its r-th review -> no duplicate query in a batch
batches = []
rng = random.Random(42)
for r in range(ROUNDS):
    order = tr[:]
    rng.shuffle(order)
    pairs = [(review_texts(q)[r], id2idx[q["item_id"]]) for q in order if review_texts(q)[r].strip()]
    batches += [pairs[i:i + BATCH] for i in range(0, len(pairs), BATCH) if len(pairs[i:i + BATCH]) > 1]

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * len(batches)), len(batches))
print("steps:", len(batches))

model.train()
t0 = time.time()
for step, batch in enumerate(batches):
    revs = [p[0] for p in batch]
    idx = torch.tensor([p[1] for p in batch], device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = F.normalize(embed(revs, Q_LEN).float(), dim=-1)
        d = F.normalize(embed([item_texts[i] for i in idx.tolist()], D_LEN).float(), dim=-1)
    logits = SCALE * q @ d.T
    # the same item twice in a batch is not a negative -> mask it out
    same = (idx[:, None] == idx[None, :]) & ~torch.eye(len(idx), dtype=torch.bool, device=device)
    logits = logits.masked_fill(same, -1e4)
    loss = F.cross_entropy(logits, torch.arange(len(idx), device=device))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 100 == 0:
        print(f"step {step}/{len(batches)}  loss {loss.item():.4f}  {time.time() - t0:.0f}s")

model.save(MODEL_DIR)
print("saved to", MODEL_DIR)

# 4. Encode items and reviews with the fine-tuned model, per-review max scoring
model.eval()
model.max_seq_length = D_LEN
item_embs = model.encode(item_texts, batch_size=128, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=True).half()

@torch.no_grad()
def dense_topk_max(queries, k=100, chunk=500):
    model.max_seq_length = Q_LEN
    out = []
    for s in range(0, len(queries), chunk):
        part = queries[s:s + chunk]
        texts = [t for q in part for t in review_texts(q)]          # 5 reviews per query
        e = model.encode(texts, batch_size=256, convert_to_tensor=True, normalize_embeddings=True).half()
        S = (e @ item_embs.T).view(len(part), 5, -1).max(dim=1).values
        out.append(torch.topk(S, k, dim=1).indices.cpu().numpy())
    return np.vstack(out)

v_dense = dense_topk_max(val)
print("Fine-tuned dense val R@10:", recall_at_10(v_dense, val))

# 5. Hybrid: weighted RRF, alpha = weight of BM25
def rrf(rank_bm25, rank_dense, alpha, k=60, topn=10):
    res = []
    for a, b in zip(rank_bm25, rank_dense):
        sc = {}
        for r, i in enumerate(a):
            sc[i] = sc.get(i, 0) + alpha / (k + r + 1)
        for r, i in enumerate(b):
            sc[i] = sc.get(i, 0) + (1 - alpha) / (k + r + 1)
        res.append(sorted(sc, key=sc.get, reverse=True)[:topn])
    return np.array(res)


# 6. Final submission: weighted RRF of BM25 and fine-tuned dense (alpha chosen on validation)
BEST_ALPHA = 0.3

def write_submission(top, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q, row in zip(test, top):
            w.writerow([q["query_id"]] + [item_ids[i] for i in row[:10]])
    print("wrote", path)

print(f"Fine-tuned hybrid val R@10 (alpha {BEST_ALPHA}):", recall_at_10(rrf(v_bm25, v_dense, BEST_ALPHA), val))

t_dense = dense_topk_max(test)
write_submission(rrf(t_bm25, t_dense, BEST_ALPHA), "2023190779_final.csv")
