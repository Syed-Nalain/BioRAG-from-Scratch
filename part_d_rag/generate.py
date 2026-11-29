"""D.5/D.6 Answer the first 100 test questions, score them, and prepare the human-eval sheet."""
import csv, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, CKPT, DEVICE
from rouge_score import rouge_scorer
from bioasq import load_corpus, load_questions
from part_d_rag.rag import Encoder, Index, Generator, cited_numbers, is_idk

corpus = load_corpus()
qs = load_questions("test", corpus)[:100]
index = Index.load(CKPT / "rag_index.pt").to(DEVICE)
enc, gen = Encoder(DEVICE), Generator(DEVICE)
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

rows, rouge, cites, good_cites, idk = [], [], 0, 0, 0
for n, q in enumerate(qs, 1):
    qv = enc.encode([q["question"]])[0]
    hits = index.search_chunks(qv, k=5)
    ans = gen.answer(q["question"], [h[2] for h in hits])
    rel = set(q["relevant_ids"])
    nums = [c for c in cited_numbers(ans) if 1 <= c <= 5]
    cites += len(cited_numbers(ans))
    good_cites += sum(hits[c - 1][1] in rel for c in nums)
    idk += is_idk(ans)
    r = scorer.score(q["answer"], ans)["rougeL"].fmeasure; rouge.append(r)
    top10 = index.search_abstracts(qv.view(1, -1), k=10)[0]
    rows.append({"qid": q["qid"], "question": q["question"], "reference": q["answer"], "answer": ans,
                 "passages": [{"n": i + 1, "abstract_id": h[1], "text": h[2], "score": h[3]} for i, h in enumerate(hits)],
                 "relevant_ids": q["relevant_ids"], "rougeL": r, "idk": is_idk(ans),
                 "retrieval_failed_top10": not (set(top10) & rel)})
    print(f"{n:3d} R-L {r:.3f} | {ans[:90]!r}")

metrics = {"ROUGE-L": sum(rouge) / len(rouge),
           "citation_precision": good_cites / cites if cites else 0.0,
           "idk_rate": idk / len(qs), "num_citations": cites}
print(metrics)
with open(RESULTS / "rag_answers.jsonl", "w", encoding="utf8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(metrics, open(RESULTS / "rag_generation.json", "w"), indent=1)

# 20 answers (fixed seed) for both members to judge: supported / correct
pick = sorted(random.Random(42).sample(range(len(rows)), 20))
with open(RESULTS / "human_eval_rag.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["qid", "question", "answer", "reference", "m1_supported", "m1_correct", "m2_supported", "m2_correct"])
    for i in pick:
        r = rows[i]; w.writerow([r["qid"], r["question"], r["answer"], r["reference"], "", "", "", ""])

# 4.7 qualitative samples: try to include a retrieval failure and an "I don't know"
chosen = []
for cond in (lambda r: r["retrieval_failed_top10"], lambda r: r["idk"]):
    c = next((r for r in rows if cond(r) and r not in chosen), None)
    if c: chosen.append(c)
for r in rows:
    if len(chosen) >= 5: break
    if r not in chosen: chosen.append(r)
with open(RESULTS / "samples.md", "w", encoding="utf8") as f:
    f.write("# RAG qualitative samples\n\n> For educational use only. Not medical advice.\n\n")
    for r in chosen:
        f.write(f"## Q{r['qid']}: {r['question']}\n\n")
        f.write(f"- retrieval failed (no relevant abstract in top 10): **{r['retrieval_failed_top10']}**\n")
        f.write(f"- model said it did not know: **{r['idk']}**\n\n**Answer:** {r['answer']}\n\n")
        f.write(f"**Reference:** {r['reference']}\n\n**Passages:**\n\n")
        for p in r["passages"]:
            mark = "relevant" if p["abstract_id"] in r["relevant_ids"] else "not relevant"
            f.write(f"- [{p['n']}] abstract {p['abstract_id']} ({mark}): {p['text'][:300]}...\n")
        f.write("\n")
