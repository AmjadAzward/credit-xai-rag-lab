"""streamlit run app_rag.py"""
import pandas as pd
import streamlit as st

from rag.chunking import load_docs
from rag.pipeline import RAG

st.set_page_config(page_title="RAG + Evaluation", page_icon="📚", layout="wide")
docs = load_docs("data/docs")

with st.sidebar:
    retriever = st.selectbox("Retriever", ["bm25", "tfidf", "lsa", "hybrid"])
    size = st.select_slider("Chunk size (sentences)", [2, 3, 4], value=2)
    thr = st.slider("Abstain if coverage below", 0.0, 1.0, 0.45, 0.05)


@st.cache_resource
def build(r, s):
    return RAG(docs, retriever=r, chunk_size=s)


rag = build(retriever, size); rag.thr = thr
tab1, tab2 = st.tabs(["Ask", "Evaluation results"])
with tab1:
    q = st.text_input("Ask about the data-science notes", "Why is accuracy misleading when one class is rare?")
    if q:
        out = rag.ask(q)
        (st.warning if out["abstained"] else st.success)(out["answer"])
        st.caption(f"Query coverage by retrieved context: {out['coverage']:.0%} (abstains below {thr:.0%})")
        st.subheader("Retrieved chunks")
        for i, s in out["hits"]:
            c = rag.chunks[i]
            with st.expander(f"{c['doc']}#{c['idx']}  (score {s:.2f})"):
                st.write(c["text"])
with tab2:
    try:
        st.dataframe(pd.read_csv("reports/results.csv").style.format(precision=2), hide_index=True)
        st.caption("Run `python run_eval.py` to regenerate. Abstention threshold tuned on dev, scored on test.")
    except FileNotFoundError:
        st.info("Run `python run_eval.py` first.")
