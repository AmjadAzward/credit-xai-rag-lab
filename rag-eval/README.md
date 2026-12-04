# RAG evaluation harness

Retrieval-augmented question answering over data-science notes, with multiple retrievers, evidence inspection, abstention, and a dev/test evaluation harness.

[Open the project story notebook](rag_eval_story.ipynb) for a reproducible benchmark walkthrough and key plot.

## Results

The current corpus has 10 documents and 42 questions (30 answerable, 12 unanswerable). On this author-written benchmark, BM25 with 2-sentence chunks reaches MRR 1.00 across the answerable questions, answer-keyword hit 1.00 on the test split, and correctly abstains on 83% of unanswerable test questions. The benchmark is small and optimistic because the same author wrote both the corpus and questions.

## Run it

```bash
python -m pip install -r requirements.txt
python run_eval.py
streamlit run app_rag.py
python ../run_tests.py .
```

The app's default answer mode is extractive. The Python `RAG` class also has an optional Anthropic-backed answer path (`use_llm=True`), which requires installing `anthropic` and setting `ANTHROPIC_API_KEY`; that path has not been evaluated yet.

## Project structure

- `rag/`: sentence-aware chunking, BM25 / TF-IDF / LSA / hybrid retrieval, extractive answers, abstention, and metrics.
- `data/docs/`: sample data-science notes.
- `data/eval_set.json`: author-written questions and development/test labels.
- `reports/`: benchmark scores and failure analysis.

## Limitations and next steps

- Retrieval metrics are near-saturated on this small, self-authored corpus and should not be read as expected production performance.
- The test set contains in-domain-adjacent unanswerable questions that are harder to reject than off-topic questions.
- Replace the sample notes with your own documents, author at least 30 new questions independently, and reserve a fresh test split before claiming generalization.
- The optional LLM answer mode has not been run or compared against extractive answers.
