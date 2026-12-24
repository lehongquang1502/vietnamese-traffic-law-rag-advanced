# Advanced RAG for Vietnamese traffic regulations

Search a collection of Vietnamese legal documents by wording, numeric thresholds or legal references. The demo returns Vietnamese source passages with citations. Gemini synthesis is optional.

## Quick start

Install uv and run these commands from the repository root. The project uses Python 3.12. The `--locked` flag checks that `uv.lock` matches `pyproject.toml` and installs the locked versions. Use `uv add` and `uv remove` to update both files together.

```powershell
uv sync --locked
uv run --locked main.py ingest data/raw/168-nd-cp.pdf 168-2024-nd-cp
uv run --locked main.py ask "Điểm a Khoản 3 Điều 6 quy định gì?"
uv run --locked streamlit run app/app.py --server.address 127.0.0.1
```

Open [the local Streamlit app](http://127.0.0.1:8501). Enter the sample question above and expand **Xếp hạng và văn bản nguồn** to inspect passages and rankings. Press Ctrl+C to stop the server.

The included text PDF is Nghị định 168/2024/NĐ-CP. The earlier project plan names Nghị định 100/2019/NĐ-CP. Results describe the supplied source, including its original dates. Check current amendments separately before relying on it.

To add a second source, run the ingest command with its path and a distinct stable ID. Use a text PDF with compatible headings or the JSON envelope from export_document. A repeated ID replaces that document. The app reloads its index on the next interaction after an import. A scan requires OCR before ingestion.

## Model options

The default local backend runs without credentials. It uses PyVi, BM25, character TF-IDF projected with SVD, Qdrant and lexical reranking. Use the models group for BGE-M3 and its cross-encoder. The first run downloads weights if missing and computes a vector cache. CPU indexing can take several minutes.

```powershell
uv sync --locked --group models --group evaluation
uv run --locked --group models main.py ask "Ô tô vượt tốc độ 15 km/h" --backend bge
uv run --locked --group models streamlit run app/app.py --server.address 127.0.0.1
```

Use `--document 168-2024-nd-cp` with `ask` or choose a document in the sidebar to restrict the search. The default scope includes every imported document.

For Gemini, set GEMINI_API_KEY in the environment or an ignored .env file. GEMINI_MODEL and GEMINI_EMBEDDING_MODEL override the defaults. Enable --gemini or the checkbox in the UI to send the query and selected passages to Google. The default extractive answer displays the highest-ranked passage. Open the ranking panel for the other candidates.

## Tests

The five tests in [tests/test_project.py](tests/test_project.py) cover legal headings, footer removal, chunk boundaries, multiple documents, ranking and numeric thresholds.

```powershell
uv run --locked python -m pytest -q
uv run --locked ruff check src tests app main.py
```

The multi-document test creates a fresh temporary directory in the repository and removes it after the test. Pytest caching is disabled to avoid Windows access errors on previously created folders.

## Evaluation

```powershell
uv run --locked main.py evaluate
uv run --locked --group models main.py evaluate --backend bge
uv run --locked --group models --group evaluation main.py evaluate --backend bge --ragas
```

The offline evaluation uses 30 questions. The Ragas command also generates answers and sends evaluation data to Gemini. It requires credentials and may incur charges. The evaluation writes per-question results, a summary and an interactive chart under data/evaluation/results. See [the implementation guide](IMPLEMENTATION.md) for phase details, function roles and measured results.
