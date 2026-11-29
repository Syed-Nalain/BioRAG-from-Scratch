"""D.1/D.2 Chunk all abstracts, embed with MiniLM (mean pooling + L2 norm), save the index."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, CKPT, DEVICE
from bioasq import load_corpus
from part_d_rag.rag import chunk_corpus, Encoder, Index

corpus = load_corpus()
texts, ids = chunk_corpus(corpus)
max_words = max(len(t.split()) for t in texts)
print(f"abstracts: {len(corpus)}  chunks: {len(texts)}  max words per chunk: {max_words}")
assert max_words <= 150

t0 = time.time()
emb = Encoder(DEVICE).encode(texts)
norms = emb.norm(dim=1)
print(f"embedded in {time.time() - t0:.0f}s; norm min {norms.min():.4f} max {norms.max():.4f}")
assert (norms - 1).abs().max() < 1e-3
Index(emb, ids, texts).save(CKPT / "rag_index.pt")
json.dump({"abstracts": len(corpus), "chunks": len(texts), "max_words": max_words},
          open(RESULTS / "rag_index_stats.json", "w"), indent=1)
