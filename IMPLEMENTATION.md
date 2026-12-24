# Implementation guide

The pipeline processes one source at a time and searches all imported sources together. The supplied PDF produced 4 chapters, 55 articles, 334 parent passages and 1,051 searchable children. The implementation follows the seven phases of the project plan using the local Nghị định 168 text PDF as the benchmark corpus.

## Phase 1 · Legal structure and input

In `src/ingestion/legal_parser.py`, `classify_line` recognizes a chapter, section, article, clause, point or continuation. It preserves a section reference such as “Mục 1 Chương III” as text. `parse_lines` tracks the active units and appends continuations to the deepest open unit. Each chapter owns its articles and a list of section labels. An article uses `section_id` to refer to the corresponding label.

`parse_file` extracts ordered lines across page breaks and passes the complete sequence to the parser. `strip_recipient_footer` finds the final-page recipient list after a period, including when the previous line came from another page. `export_document` writes a UTF-8 JSON tree with a stable document identifier and source filename.

The parser expects Vietnamese numbering conventions. Layouts with different headings, scanned text or appendices require separate validation. The supplied HTML and DOCX are alternate copies of the same source.

## Phase 2 · Chunks, storage and indexing

`build_chunks` in `text_splitter.py` emits one parent per clause, with the article heading, clause text and all its points. Each point becomes a child. A clause without points has one child, and an article without clauses supplies both a parent and a child. IDs include the document ID so repeated article numbers across sources remain distinct.

`ingest` in `store.py` accepts a PDF or parsed JSON, validates the document ID and atomically writes the tree and chunks. `load_corpus` collects the stored files, checks links and returns a parent lookup and ordered children.

`search_text` adds a legal reference and heading to the child text used for indexing. `tokenize` normalizes Unicode and numeric formatting, retains individual tokens and adds PyVi compounds. `LexicalIndex` builds BM25 and its `search` method returns ranked child indices.

`DenseIndex` builds an in-memory Qdrant cosine collection. Its local backend projects character TF-IDF to a dense space. The BGE backend uses BAAI/bge-m3. `model_path` prefers locally downloaded weights. `cached_vectors` keys the vector file by model and ordered input text. `search` encodes the question and returns the nearest child indices.

## Phase 3 · Hybrid retrieval

`fuse` in `hybrid_rrf.py` adds 1/(60 + rank) for each result in the two top-20 lists and retains 15 candidates. `reference_filter` in `pipeline.py` identifies explicit article, clause and point references. `quantities` and `covers` in `quantities.py` compare requested speeds and blood-alcohol values with intervals in the text. They distinguish inclusive and exclusive bounds.

## Phase 4 · Context resolution and reranking

`resolve` keeps the best child for each parent and retrieves its legal context. `Reranker.rank` scores the query against each parent with BAAI/bge-reranker-v2-m3 in BGE mode. In local mode it scores heading and child term overlap. `Pipeline.retrieve` coordinates retrieval, reference and quantity checks, deduplication and ranking. It returns up to five contexts with metadata and rank information.

## Phase 5 · Answers and citations

`Pipeline.ask` returns the answer and the ranked evidence. `citation` formats the document and legal location. `prompt` numbers the passages for Gemini and the system instruction requests Vietnamese answers grounded in those passages. `answer` displays a cited extract locally or validates the citation numbers returned by Gemini. Number validation checks that a source exists. Semantic support requires a separate evaluation.

## Phase 6 · Evaluation

The benchmark in `data/evaluation/golden.json` contains ten exact-reference questions, ten scenarios and ten multi-condition questions. Each has an answer and the expected parent IDs. `naive_chunks` creates 500-character windows with 50-character overlap and tracks their source spans. `retrieval_scores` calculates precision at five, expected-parent recall and the probability of at least one hit. A baseline window counts as a hit when it overlaps the expected parent, even if it captures only a fragment.

`compare` runs both systems on the same questions and writes the per-question records, aggregate JSON and HTML comparison. `evaluate_rows` uses Ragas with a Gemini judge and embeddings for context precision, context recall, faithfulness and response relevancy.

### Local results

| Metric | Dense windows | Hybrid retrieval |
|---|---:|---:|
| Precision at 5 | 15.3% | 24.7% |
| Parent recall | 45.0% | 93.3% |
| Hit rate | 56.7% | 96.7% |

These results describe the local retrieval backend on the development questions. They measure source coverage. The benchmark was used to refine numerical matching, so independent questions are needed to estimate generalization. Gemini and Ragas require API credentials.

The full BGE index was built on CPU. A smoke test for an automobile exceeding the speed limit by 15 km/h ranked Article 6, Clause 5, Point đ first. A lookup for Article 9999 returned no results. The table above reports the local backend only. The Gemini and Ragas requests were skipped because the environment had no API key.

## Phase 7 · CLI and demo

`main` dispatches ingestion, questions and evaluation. `load_pipeline` in `app/app.py` caches a pipeline by backend, source timestamps and selected document. The Streamlit app provides Vietnamese chat, a source selector, rank columns and a context limit. `src/config.py` centralizes model names, paths and ranking limits. The uv lockfile records the runtime, model, evaluation and development dependencies.
