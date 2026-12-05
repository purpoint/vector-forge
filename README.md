# VectorForge

Index a passage, ask a question, and inspect the source text behind the answer. VectorForge implements exact cosine-similarity search in NumPy and exposes ingestion and retrieval through FastAPI.

**[Open the live demo](https://vector-forge-xvi8.onrender.com/)** · [API reference](https://vector-forge-xvi8.onrender.com/docs)

## Try it

1. Paste **The Harbor workshop begins at 14:20 in the Maple Room.** Give the source a name and select **Add to index**.
2. Ask **When and where does the Harbor workshop begin?**
3. Check the cited passage and its similarity score. The public demo shares an in-memory index across visitors. Use sample text suitable for public viewing. Restarting the server clears the index.

## How it works

Text is split into overlapping chunks. Each chunk is embedded and stored with its source ID. At query time, the engine embeds the question, ranks chunks by cosine similarity, and passes the top results to the answer generator. The response includes the answer, numbered citations, and ranked source passages.

By default, the local pipeline uses hashed lexical embeddings and an extractive generator that quotes retrieved text. The API uses Voyage embeddings when configured with `VOYAGE_API_KEY`. For optional hosted generation, install the `anthropic` package and configure `ANTHROPIC_API_KEY`. Set `ANTHROPIC_MODEL` to select a specific model. The working store is in memory; the pgvector class is a stub.

## Run locally

From the repository root with Python 3.10 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
python -m eval.harness
uvicorn vectorforge.api:app --reload
```

Open [the local interface](http://localhost:8000/) or [interactive API documentation](http://localhost:8000/docs). The offline configuration runs without keys.

```python
from vectorforge.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest("The Harbor workshop begins at 14:20 in the Maple Room.", doc_id="workshop")
answer = pipeline.query("When does the Harbor workshop begin?")
print(answer.text, answer.citations)
```

## Retrieval results

The bundled evaluation uses four documents and seven labeled questions with the offline lexical embedder. The relevant document ranked first on six questions and appeared in the top three on all seven. This measures document retrieval on the sample set.

| Results considered | Hit rate | Mean reciprocal rank |
| --- | ---: | ---: |
| Top 1 | 0.857 | 0.857 |
| Top 3 | 1.000 | 0.929 |
| Top 5 | 1.000 | 0.929 |

The [evaluation harness](eval/harness.py) and [labeled questions](eval/sample_qa.json) are included so you can reproduce the figures.

Built by [Manan N. Ghodasara](https://github.com/purpoint).
