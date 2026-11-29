"""Correctness checks: chunks <= 150 words with 30-word overlap; perfect retriever scores 1."""
import common  # noqa: F401
from part_d_rag.rag import chunk_text, retrieval_metrics
ch = chunk_text(" ".join(f"w{i}" for i in range(1000)))
assert max(len(c.split()) for c in ch) <= 150 and ch[0].split()[-30:] == ch[1].split()[:30]
rel = [[5, 9], [3], list(range(20, 32))]
m = retrieval_metrics([r + [99, 98] for r in rel], rel)
print("chunks:", len(ch), "| perfect retriever:", m); assert all(abs(v - 1) < 1e-9 for v in m.values())
print("OK")
