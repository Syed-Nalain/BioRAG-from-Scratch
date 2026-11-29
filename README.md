# RAG for biomedical research questions, built from scratch

Retrieval-augmented generation over **40,181 PubMed abstracts** (BioASQ mini), with no LangChain, LlamaIndex,
FAISS, vector database or sentence-transformers library. Chunking, mean pooling, the embedding index, top-k search,
prompt construction and retrieval metrics are hand-written in PyTorch.

> ⚠️ For educational use only. Not medical advice.

| | |
|---|---|
| Chunking | ≤150 words, 30-word overlap → **79,332 chunks** |
| Retriever | `all-MiniLM-L6-v2` loaded via `transformers.AutoModel`, masked mean pooling + L2 norm |
| Index | one fp16 matrix on disk; search = one matrix multiply; abstract score = max over its chunks |
| Generator | `Qwen2.5-1.5B-Instruct` (fp16), chat template, greedy, ≤256 tokens |
| Prompt | top-5 chunks numbered [1]–[5]; answer only from them, cite `[n]`, else say "I don't know" |

## Retrieval (707 test questions, 8.66 relevant abstracts per question on average)
| Hit@1 | Hit@5 | Hit@10 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| 0.622 | 0.816 | 0.861 | 0.622 | 0.586 | 0.602 | 0.706 |

![](results/rag_recall_curve.png)

## Generation (first 100 test questions)
| ROUGE-L | Citation precision | "I don't know" rate |
|---|---|---|
| 0.243 | 0.710 | 11% |

Worked examples (answer, cited passages, reference) are in [`results/samples.md`](results/samples.md);
all 100 answers are in `results/rag_answers.jsonl`.

## Run
```bash
pip install -r requirements.txt
python checks.py
python part_d_rag/build_index.py      # chunk + embed + save index
python part_d_rag/eval_retrieval.py   # Hit/Recall/MRR + recall curve
python part_d_rag/generate.py         # answers + ROUGE-L + citation precision
python app.py
```
A GPU is recommended for embedding and generation. Data downloads from Hugging Face (`enelpol/rag-mini-bioasq`).

## Files
- `part_d_rag/rag.py`: chunking, Encoder (mean pooling), Index (search), metrics, prompt, Generator
- `build_index.py`, `eval_retrieval.py`, `generate.py`: the pipeline

Data: BioASQ, CC BY 2.5.

## Weights
Trained weights are not committed. Download them from: _link coming soon_ and put them in `checkpoints/`.

## Acknowledgement
Built as a self-learning project (part of a four-part series, *Four Ways to Generate*: MAE, VAE, diffusion, RAG), with help from an AI coding assistant. Trained on a free Colab T4.
