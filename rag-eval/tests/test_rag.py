import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from rag.chunking import chunk_docs, load_docs
from rag.pipeline import RAG
from rag.text import stem, tokenize

DOCS = load_docs(os.path.join(os.path.dirname(__file__), "..", "data", "docs"))


def test_stemmer_unifies_variants():
    assert stem("resample") == stem("resampling") == stem("resamples")


def test_chunk_overlap_and_coverage():
    docs = {"d": "One. Two. Three. Four. Five."}
    ch = chunk_docs(docs, size=3, overlap=1)
    assert ch[0]["text"] == "One. Two. Three."
    assert ch[1]["text"].startswith("Three.")          # 1-sentence overlap
    assert ch[-1]["text"].endswith("Five.")            # nothing dropped


def test_every_retriever_finds_obvious_doc():
    for name in ("bm25", "tfidf", "lsa", "hybrid"):
        rag = RAG(DOCS, retriever=name, chunk_size=2)
        top = rag.chunks[rag.retrieve("What is SMOTE oversampling?", k=1)[0][0]]["doc"]
        assert top == "class_imbalance", name


def test_abstains_on_offtopic_and_answers_ontopic():
    rag = RAG(DOCS, retriever="bm25", chunk_size=2, abstain_threshold=0.4)
    assert rag.ask("What is the capital of France?")["abstained"]
    out = rag.ask("Which penalty can drive coefficients exactly to zero?")
    assert not out["abstained"] and "lasso" in out["answer"].lower()


def test_eval_set_is_well_formed():
    items = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "eval_set.json")))
    for x in items:
        assert x["answerable"] == (x["gold_doc"] is not None)
        if x["answerable"]:
            assert x["gold_doc"] in DOCS and x["keywords"]
