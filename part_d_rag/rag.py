"""RAG core, written by hand: chunking, mean-pooled MiniLM embeddings, a plain
tensor index, top-k search, retrieval metrics, prompt building and generation.
Only transformers (AutoTokenizer/AutoModel/AutoModelForCausalLM) is used for models."""
import re
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

RETRIEVER = "sentence-transformers/all-MiniLM-L6-v2"   # loaded with AutoModel, NOT the s-t library
GENERATOR = "Qwen/Qwen2.5-1.5B-Instruct"
NOTICE = "For educational use only. Not medical advice."


# ---------------- D.1 chunking ----------------
def chunk_text(text, size=150, overlap=30):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, max(len(words), 1), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_corpus(corpus, size=150, overlap=30):
    """corpus {id: text} -> (list of chunk texts, list of abstract ids, same length)."""
    texts, ids = [], []
    for pid, text in corpus.items():
        for c in chunk_text(text, size, overlap):
            texts.append(c); ids.append(pid)
    return texts, ids


# ---------------- D.2 embedding ----------------
class Encoder:
    def __init__(self, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(RETRIEVER)
        self.model = AutoModel.from_pretrained(RETRIEVER).to(device).eval()

    @torch.no_grad()
    def encode(self, texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            batch = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=256,
                             return_tensors="pt").to(self.device)
            h = self.model(**batch).last_hidden_state                 # (B, L, 384)
            m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)     # 1 for real tokens
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)        # mean over real tokens only
            out.append(F.normalize(pooled, p=2, dim=1).cpu())
        return torch.cat(out)


# ---------------- D.3 search ----------------
class Index:
    """Chunk embedding matrix + mapping chunk -> abstract. Search = one matmul."""
    def __init__(self, emb, chunk_ids, chunk_texts):
        self.emb = emb.float()                                         # (C, 384), unit norm
        self.chunk_texts = chunk_texts
        self.doc_ids = sorted(set(chunk_ids))
        pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.chunk_doc = torch.tensor([pos[d] for d in chunk_ids])    # (C,) column of its abstract
        self.chunk_ids = chunk_ids

    def save(self, path):
        torch.save({"emb": self.emb.half(), "chunk_ids": self.chunk_ids, "chunk_texts": self.chunk_texts}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path)
        return cls(d["emb"], d["chunk_ids"], d["chunk_texts"])

    def to(self, device):
        self.emb, self.chunk_doc = self.emb.to(device), self.chunk_doc.to(device)
        return self

    def chunk_scores(self, q):
        return q.to(self.emb.device) @ self.emb.T                    # cosine = dot product

    def search_abstracts(self, q, k=10):
        """q (B,384) -> list of top-k abstract id lists. Abstract score = max of its chunks."""
        s = self.chunk_scores(q)                                       # (B, C)
        doc = torch.full((s.shape[0], len(self.doc_ids)), float("-inf"), device=s.device)
        doc = doc.scatter_reduce(1, self.chunk_doc.expand_as(s), s, reduce="amax")
        top = doc.topk(k, dim=1).indices.cpu()
        return [[self.doc_ids[j] for j in row] for row in top.tolist()]

    def search_chunks(self, q, k=5):
        """Top-k chunks for ONE query: list of (chunk_index, abstract_id, text, score)."""
        s = self.chunk_scores(q.view(1, -1))[0]
        sc, idx = s.topk(k)
        return [(i, self.chunk_ids[i], self.chunk_texts[i], float(v)) for i, v in zip(idx.tolist(), sc.tolist())]


# ---------------- Section 3.4 metrics ----------------
def hit_at_k(ranked, relevant, k):
    return float(len(set(ranked[:k]) & set(relevant)) >= 1)


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / min(k, len(set(relevant)))


def mrr_at_10(ranked, relevant):
    rel = set(relevant)
    for r, d in enumerate(ranked[:10], start=1):
        if d in rel:
            return 1.0 / r
    return 0.0


def retrieval_metrics(rankings, relevants, ks=(1, 5, 10)):
    n = len(rankings)
    out = {}
    for k in ks:
        out[f"Hit@{k}"] = sum(hit_at_k(r, g, k) for r, g in zip(rankings, relevants)) / n
        out[f"Recall@{k}"] = sum(recall_at_k(r, g, k) for r, g in zip(rankings, relevants)) / n
    out["MRR@10"] = sum(mrr_at_10(r, g) for r, g in zip(rankings, relevants)) / n
    return out


# ---------------- D.5 generation ----------------
SYSTEM = ("You are a careful biomedical research assistant. Answer the question using ONLY the "
          "numbered passages provided. Cite the passages you use with their numbers in square "
          "brackets, e.g. [1] or [2][4]. If the passages do not contain the answer, reply exactly: "
          "\"I don't know based on the provided passages.\"")


def build_messages(question, passages):
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    user = f"Passages:\n{ctx}\n\nQuestion: {question}\n\nAnswer (with citations):"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


class Generator:
    def __init__(self, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(GENERATOR)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(GENERATOR, torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def answer(self, question, passages, max_new_tokens=256):
        prompt = self.tok.apply_chat_template(build_messages(question, passages), tokenize=False,
                                              add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def cited_numbers(answer):
    return [int(n) for n in re.findall(r"\[(\d+)\]", answer)]


IDK_PATTERNS = ("i don't know", "i do not know", "don't know", "do not contain", "does not contain",
                "not contain the answer", "cannot be determined", "no information")


def is_idk(answer):
    a = answer.lower().replace("’", "'")
    return any(p in a for p in IDK_PATTERNS)
