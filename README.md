# Disentangling Evidence Selection from Relational Representation

Code and results for *GraphRAG for SLMs: Disentangling Evidence Selection from
Relational Representation*. The paper studies GraphRAG with a small language model
(Qwen3-4B) on 600 GRBench questions in three domains (biomedical, citation, legal).
It separates two things:

* **which evidence is selected**: BFS graph retrieval vs. flat text retrieval;
* **how that evidence is represented**: structured graph notation, triples, sentences,
  entities only, and the label and corruption controls.

The whole experiment is in one notebook, **`updated_Experiment.ipynb`**. Run top to
bottom, it downloads the data and does everything else:

* cleans and converts the graphs, and imports them into Neo4j;
* builds the indexes, freezes the evidence and builds the controls;
* runs every condition;
* recomputes every number and figure in the paper.

## Headline results

Strict answer containment (%) with Qwen3-4B on frozen evidence: biomedical n=270,
citation n=150, legal n=180. Every number is recomputed by Part 10 of the notebook
(`data/artifacts/reports/verify_all_numbers.txt`).

| condition | biomedical | citation | legal |
|---|---:|---:|---:|
| No retrieval | 5.6 | 8.0 | 10.0 |
| Text RAG, node descriptions | 3.0 | 11.3 | 30.0 |
| Text RAG, relation-enriched fact sheets (equal token budget) | 50.0 | 15.3 | 31.7 |
| **GraphRAG (BFS), S1 structured** | **71.9** | **50.0** | **31.1** |
| GraphRAG + text passages | 65.6 | 48.0 | 37.8 |
| S3 relational sentences | 73.0 | 48.7 | 33.3 |
| S4 entities only | 58.1 | 42.7 | 34.4 |
| S4L generic label (`RELATED_TO`) | 60.0 | 50.0 | 31.7 |
| S5R wrong relation label | 57.8 | 48.0 | 31.7 |
| S5 corrupted edges | 45.2 | 26.0 | 30.6 |
| GraphRAG + thinking mode | 80.4 | 50.0 | 37.2 |

The paper's statistical tests are in
[`data/artifacts/reports/HOLM_FAMILY.md`](data/artifacts/reports/HOLM_FAMILY.md):
exact McNemar tests, Holm-corrected over a 20-test family.

## Repository layout

```
updated_Experiment.ipynb       the experiment, start to finish (the source of truth)
src/grag/                      the library the notebook imports (retrievers, backends,
                               serialisers, scoring, model wrapper); see src/grag/README.md
data/manifest/questions.csv    the 600 questions with difficulty, answer type and split
data/manifest/comparisons.json the test families, written before any frozen run
data/artifacts/evidence/       frozen evidence per domain and condition, with SHA-256 hashes (frozen.json)
data/artifacts/runs/           per-question model outputs for every condition, and results_log.csv
data/artifacts/reports/        recomputed numbers, the Holm family, per-condition statistics
data/artifacts/figures/        every figure (report/), and the paper's figures under their paper names (paper/)
requirements.txt               Python dependencies
.env.example                   per-machine settings (copy to .env)
```

The graphs, the raw corpora and the question files are **not** in the repository. The
notebook downloads them (Part 1), as listed below.

## Data sources

| what | source | size |
|---|---|---|
| GRBench questions | [PeterJinGo/GRBench](https://huggingface.co/datasets/PeterJinGo/GRBench) (Hugging Face, revision `4de5605`) | < 1 MB |
| Prebuilt graph, biomedical (Hetionet) | [Google Drive](https://drive.google.com/drive/folders/1jDYBItSoDRuOoX4iw9O8lFn75QeK4u6D) | 160 MB |
| Prebuilt graph, citation (DBLP v14) | [Google Drive](https://drive.google.com/drive/folders/1u-NGAq-HaRDxTa5Zr8qJ8YLgnJmhxmp_) | 15.7 GB |
| Prebuilt graph, legal (CourtListener) | [Google Drive](https://drive.google.com/drive/folders/1IzMNUNz5EoiYHusJ0HDOoijh9q4WX2vD) | 89 GB |
| Raw corpora (validation only) | [Hetionet v1.0](https://github.com/hetio/hetionet), [AMiner DBLP v14](https://originalfileserver.aminer.cn/misc/dblp_v14.tar.gz), [CourtListener bulk data 2023-08-31](https://storage.courtlistener.com/bulk-data/) | 15 MB / 5.7 GB / tens of GB |

The graphs and questions are from GRBench (Jin et al., 2024, *Graph Chain-of-Thought*,
[code](https://github.com/PeterGriffinJin/Graph-CoT)). The models (`Qwen/Qwen3-4B`,
`sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-large-en-v1.5`) are downloaded from
Hugging Face on first use.

## Running it

```bash
git clone https://github.com/anon-graphrag-slm/GraphRAG-SLM-Evidence-Representation.git
cd GraphRAG-SLM-Evidence-Representation
python -m venv .venv && source .venv/bin/activate
# first install a CUDA build of PyTorch for your driver, from https://pytorch.org
pip install -r requirements.txt
cp .env.example .env            # set NEO4J_PASSWORD (any value; used for the local Neo4j instances)
jupyter lab updated_Experiment.ipynb
```

**Recompute the numbers and figures from the shipped results** (minutes, no GPU, no
graph download): run **Part 0**, then **Parts 10 and 11**. Part 10 checks the numbers line
by line against `verify_all_numbers.reference_2026-12-04.txt`, the output the paper
was written from.

**Reproduce everything** (*Run All*). Each step skips when its outputs exist, so delete
`data/artifacts/evidence` and `data/artifacts/runs` to redo the experiment from scratch.
Requirements:

* Linux;
* an NVIDIA GPU with 16 GB (the runs used an RTX 4090 Laptop GPU);
* about 61 GB RAM and about 250 GB of disk;
* time: about 2 days in total, mostly building the DBLP and legal indexes and running
  the thinking-mode condition.

Part 3 installs Neo4j Community 5.26 and Java 21 under `~/neo4j_tools`, one instance
each for citation and legal. To try only biomedical, which needs no Neo4j, set
`DOMAINS = ["biomedical"]` in Part 0.

**Smoke test.** Every step can be run for real on a small scale without touching real
data. Set these before starting Jupyter:

* `GRAG_DATA_DIR`: a scratch folder holding `corpus/` and `prebuilt_graphs/` (e.g.
  slices of the graphs);
* `GRAG_QUESTION_LIMIT=10`;
* `GRAG_NEO4J_INSTANCE_PREFIX=neo4j-smoke-` and `GRAG_NEO4J_PORT_OFFSET=100`, so that
  throwaway Neo4j instances are used.

See "Testing the pipeline" in Part 0.

Tested with Python 3.14, PyTorch 2.15 (CUDA), Transformers 5.24, ChromaDB 1.5 and the
Neo4j Python driver 6.4.

## Configuration of the reported runs

| setting | value |
|---|---|
| generator | `Qwen/Qwen3-4B` (Hugging Face Transformers, bfloat16) |
| decoding | greedy (seed 42); self-consistency uses 5 samples at T=0.7 |
| answer cap | 512 new tokens (8,192 in thinking mode) |
| thinking | off, except in the thinking condition |
| BFS retrieval | `max_seeds=4`, `top_k_seeds=3`, `max_hops=3`, `budget=30` nodes, `max_edges=60` |

Each frozen-evidence record stores the settings it was made with, and every run logs its
manifest, evidence and prompt hashes in `results_log.csv`.
