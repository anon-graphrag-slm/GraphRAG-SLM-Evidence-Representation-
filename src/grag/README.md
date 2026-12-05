# `grag` — GraphRAG-with-SLM research package

The reusable logic behind `updated_Experiment.ipynb`. It lives here rather
than in notebook cells so it can be imported, tested and reviewed like normal
code; the notebook cells stay short and call into it.

```python
import sys; sys.path.insert(0, "src")
from grag import config, corpus_validate, align, vector_store, \
                 graph_backend, retrieval, slm, node2vec, \
                 preferences, dpo
```

## Modules

| module | purpose |
|---|---|
| `config.py` | Paths, domain registry, Neo4j/SLM/embedding settings. Everything else imports paths from here. |
| `graph_io.py` | Streaming reader for GRBench graph JSON (`iter_nodes`), structural scan (`scan_graph`), networkx loader (`load_networkx`). |
| `corpus_validate.py` | Is the downloaded raw corpus intact? (size, magic bytes, decompression) |
| `align.py` | Is the prebuilt graph a faithful view of that corpus? (nodes, names, kinds, edges) |
| `vector_store.py` | ChromaDB dense index over node text. VectorRAG + GraphRAG seed finding. |
| `graph_backend.py` | Bounded BFS traversal, over networkx **or** Neo4j, one interface: entity-first seed search, relevance-ordered expansion, bridge nodes, relationship counts, path summaries. |
| `retrieval.py` | The retrieval conditions behind one `Retriever` protocol, and how a subgraph is written out as evidence. |
| `slm.py` | Generation (Ollama or Hugging Face), per-condition prompts, the shared answer format, `compare()`. |
| `reasoning.py` | Reasoning over GraphRAG evidence: chain of thought, self-consistency, iterative retrieval, built-in thinking. |
| `node2vec.py` | Structural embeddings (random walks + skip-gram): PyTorch on a GPU, gensim on the CPU. |
| `benchmark.py` | GRBench question sets, scoring, and the sweep over domains and conditions (checkpointed, several answers at once). |
| `stats.py` | Paired tests on the benchmark: McNemar with Holm correction, Cochran's Q, and Page's trend test for the predicted order of the conditions. |
| `plots.py` | Charts: pipeline status board, benchmark scores and timing, graph make-up, node2vec map. |
| `hf_slm.py` | `Qwen/Qwen3-4B` through Hugging Face transformers: batched answering for the benchmark, and LoRA adapters swapped in and out for DPO. |
| `preferences.py` | DPO preference data: train/dev/test split, K sampled answers per question, correctness + NLI groundedness scoring, four-tier pair selection. |
| `dpo.py` | LoRA + DPO training of the two adapters, their evaluation against the base model, paired significance tests. |
| `neo4j_admin.py` | Environment report, start/stop and the import command sequence for whichever Neo4j install is found. |

## Running it on your own computer

Nothing in the package is tied to one machine or operating system. Whatever
differs between computers is a setting, read from the environment or from a
gitignored `.env` at the repo root:

```
cp .env.example .env      # Windows: copy .env.example .env
```

`.env.example` lists every setting with its default. The ones most likely to
need changing:

| setting | what it is | default |
|---|---|---|
| `NEO4J_PASSWORD` | password for the Neo4j user | none - must be set to use Neo4j |
| `NEO4J_URI` | server to query; local, Docker or remote | `bolt://localhost:7687` |
| `GRAG_DATA_DIR` | where corpora, graphs and artefacts live | `<repo>/data` |
| `GRAG_NEO4J_DB_<DOMAIN>` | database a domain was imported into | `biomedical`, `legal`, `dblp` |
| `NEO4J_EDITION` | `Community` = one shared `neo4j` database | detected from a local install |
| `GRAG_SLM_BACKEND` | `ollama`, or `hf` for the batched Hugging Face model | `ollama` |
| `GRAG_SLM_MODEL` | Ollama model | `qwen3:4b` |

What the code assumes, and what it does not:

- **Neo4j is optional for biomedical.** The vector index, node2vec and
  in-memory traversal all run from the graph JSON. Only legal and citation
  need a server.
- **A local Neo4j install is optional too.** It is located automatically
  (Neo4j Desktop on Linux, macOS and Windows; the Linux package; a `neo4j`
  launcher on `PATH`) and used only to start/stop the server and print import
  commands. `neo4j_admin.environment_report()` shows what was found.
- **Community Edition** supports exactly one user database, always `neo4j`,
  so importing a domain *replaces* the current one. Enterprise (which Neo4j
  Desktop provides) keeps one database per domain.
- **No plugins are required.** All Cypher here is plain built-in Cypher.
- **Nothing runs `sudo` or asks for admin rights.** Where an install needs
  them, the command to run yourself is printed instead.
- **A GPU is used for embeddings when there is one** and is not required.
- **Ollama is enough to run everything except DPO**, but the reported
  experiment uses the `hf` backend, and for a reason that matters: the Ollama
  tag `qwen3:4b` is the thinking-only release and reasons even when asked not
  to, so "chain of thought against no reasoning" cannot be measured on it.

## Running the experiment

```
export GRAG_SLM_BACKEND=hf GRAG_SLM_THINK=0 GRAG_SLM_WORKERS=32 GRAG_EMBED_DEVICE=cpu
python scripts/run_benchmark.py                 # every question, every condition
python scripts/run_benchmark.py --split dev --tag dev    # the development questions only
python scripts/run_benchmark.py --retry-failed  # only the answers that failed (e.g. out of memory)
python scripts/run_benchmark.py --rescore       # score the saved answers again; the model is not run
python scripts/run_stats.py                     # significance and ordering tests
python scripts/run_stats.py --split test        # the same, on the held-out questions only
python scripts/retrieval_recall.py --ablate     # does the evidence contain the answer?
python scripts/make_figures.py
```

`run_benchmark.py` checkpoints every answer and resumes when started again.
Development work (prompts, retrieval settings) used the `train` and `dev`
partitions of `preferences.split_questions`; the `test` partition was not
looked at until the final run.

## Running the validations

```python
from grag import corpus_validate, align
print(corpus_validate.validate_corpus("biomedical").render())
print(align.align("biomedical").render())
```

Current biomedical result: corpus intact; **47,031/47,031 nodes and
4,234,722/4,234,722 edges backed by the Hetionet corpus, 0 name or kind
mismatches.**

## Two findings worth knowing

Both were found by the validation code and would silently distort results.

1. **GRBench stores each edge on both endpoints but keeps the metaedge name
   in its canonical direction.** The *Anatomy* node `UBERON:0001533` carries a
   `"Disease-localizes-Anatomy"` neighbour list. Comparing against a reversed
   relation name (`Anatomy-localizes-Disease`) matches nothing. Verified
   arithmetically: graph edges = 2 × corpus edges − the `Gene-regulates-Gene`
   count, that being the one directed metaedge stored once.

2. **Hetionet gene IDs are JSON numbers, GRBench's are object keys (strings).**
   `9489` vs `"9489"`. Compared naively, every gene looks absent from the
   corpus. `align._norm_id` collapses this.

## DPO fine-tuning

Two LoRA adapters are trained on the same model with the same settings and
questions. One learns from preferences built with VectorRAG evidence, the
other from preferences built with GraphRAG evidence. Both are then tested
against the un-adapted base model, with retrieval off and with GraphRAG on.

```
python scripts/run_dpo.py                      # all three stages, all questions
python scripts/run_dpo.py --stage evaluate     # one stage on its own
python scripts/run_dpo.py --run pilot --limit-train 8 --limit-test 5
```

| stage | what it does | writes (under `data/artifacts/dpo/<domain>/<run>/`) |
|---|---|---|
| `preferences` | 6 answers per training question per source at T=0.7, scored and paired (up to 2 pairs per question) | `candidates.jsonl`, `pairs_vector.json`, `pairs_graph.json`, `attrition.json`, `preference_report.json` |
| `train` | one adapter per source | `adapter_vector/`, `adapter_graph/`, `training_<source>.json` |
| `evaluate` | base / vector-DPO / graph-DPO x no retrieval / GraphRAG on the test split (`--eval-split dev` for the dev split), with accuracy and NLI groundedness | `eval_results[_dev].json`, `eval_summary[_dev].json` |

Every setting is in `config.DPO` and can be overridden for one run with
`--set key=value`; `--candidates-from RUN` reuses another run's sampled
answers. `pairing` decides the training questions: `own` (the default) gives
each adapter every question that produced a pair under its own evidence
source; `matched` keeps only questions that produced a pair under both.

Three things to carry into any write-up:

- **The split is ours.** GRBench ships one test split per graph, so the
  60/20/20 train/dev/test partition is made here (`split_questions`,
  stratified by level, fixed seed). Results are on a held-out *study*
  partition, not an official one.
- **Compare the adapters with their own `base` row.** DPO answers with
  written-out reasoning and a final line, like `graph_cot` in the benchmark,
  on the same checkpoint the `hf` backend uses. It is not comparable with
  numbers produced through Ollama, which serves a different release of the
  model.
- **Groundedness is an NLI proxy.** No human has checked the tiers yet.
  Triples are rewritten as sentences before the NLI model reads them, and
  `preference_report.json` gives the mean score per source so a format bias
  shows up; a blind human check of a sample of pairs is still to do.

`--domain legal` and `--domain citation` run the same three stages. Those
graphs are served by Neo4j, so start it first (`neo4j_admin.start()`); their
"vector" source is the lexical `text_rag` control, as in the benchmark, and
the entity sanity check is skipped because their node names are not held in
memory.

Needs a GPU with about 16 GB. The reference model's log-probabilities are
computed once and cached, so only one copy of the model is ever in memory.

## Artefacts

All written under `data/artifacts/` (gitignored, reproducible):

- `chroma/` — persistent vector index
- `embeddings/node2vec_<domain>.kv` — structural vectors plus a
  `.params.json` recording the p/q/walk settings they were trained with
- `reports/` — validation reports, benchmark results (`benchmark_<domain>_<model>.json`),
  `statistics.json`, `retrieval_recall_<domain>.json`
- `figures/` — the charts `scripts/make_figures.py` draws
- `dpo/<domain>/<run>/` — preference data, trained adapters and evaluation results
