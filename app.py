"""Gradio demo: ask a biomedical research question, get a cited answer from PubMed abstracts."""
import gradio as gr
from common import CKPT, DEVICE
from part_d_rag.rag import Encoder, Index, Generator, NOTICE, cited_numbers

index, enc, gen = Index.load(CKPT / "rag_index.pt").to(DEVICE), Encoder(DEVICE), Generator(DEVICE)

def ask(q):
    hits = index.search_chunks(enc.encode([q])[0], k=5)
    ans = gen.answer(q, [h[2] for h in hits]); cited = set(cited_numbers(ans))
    src = "\n\n".join(f"**[{i}] abstract {h[1]}**{' (cited)' if i in cited else ''}, score {h[3]:.3f}\n\n{h[2]}" for i, h in enumerate(hits, 1))
    return f"{ans}\n\n> ⚠️ {NOTICE}", src

with gr.Blocks(title="BioASQ RAG") as demo:
    gr.Markdown(f"# RAG over 40k PubMed abstracts\n**{NOTICE}**")
    q = gr.Textbox(label="question"); b = gr.Button("Answer"); a, s = gr.Markdown(), gr.Markdown()
    b.click(ask, q, [a, s])
demo.launch()
