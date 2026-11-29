"""D.4 Retrieval metrics on all test questions, Recall@k curve, and the perfect-retriever check."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, CKPT, DEVICE
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from bioasq import load_corpus, load_questions
from part_d_rag.rag import Encoder, Index, retrieval_metrics, recall_at_k

corpus = load_corpus()
qs = load_questions("test", corpus)
rel = [q["relevant_ids"] for q in qs]
print("test questions:", len(qs), " mean relevant abstracts:", sum(map(len, rel)) / len(rel))

# sanity check: a perfect ranking must give 1.0 everywhere
perfect = [r + [d for d in list(corpus)[:20] if d not in r] for r in rel]
pm = retrieval_metrics(perfect, rel)
print("perfect retriever:", pm); assert all(abs(v - 1) < 1e-9 for v in pm.values())

index = Index.load(CKPT / "rag_index.pt").to(DEVICE)
qemb = Encoder(DEVICE).encode([q["question"] for q in qs])
rankings = []
for i in range(0, len(qs), 64):
    rankings += index.search_abstracts(qemb[i:i + 64], k=20)
m = retrieval_metrics(rankings, rel)
print(m)
curve = [sum(recall_at_k(r, g, k) for r, g in zip(rankings, rel)) / len(qs) for k in range(1, 21)]
json.dump({"metrics": m, "recall_curve": curve, "num_questions": len(qs),
           "mean_relevant": sum(map(len, rel)) / len(rel),
           "failures_top10": [q["qid"] for q, r, g in zip(qs, rankings, rel) if not set(r[:10]) & set(g)]},
          open(RESULTS / "rag_retrieval.json", "w"), indent=1)
plt.plot(range(1, 21), curve, marker="o"); plt.xlabel("k"); plt.ylabel("Recall@k")
plt.title("MiniLM retrieval on BioASQ test"); plt.grid(alpha=.3)
plt.savefig(RESULTS / "rag_recall_curve.png", dpi=120, bbox_inches="tight")
