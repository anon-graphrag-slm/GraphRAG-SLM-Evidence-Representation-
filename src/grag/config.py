"""
Central configuration: paths, domain registry, Neo4j and SLM settings.

Everything else in `grag` imports from here rather than hardcoding paths, so
moving the data directory or switching domains is a one-line change.

NOTHING HERE IS TIED TO ONE MACHINE
-----------------------------------
Every setting that differs between computers - where the data lives, which
Neo4j to talk to and what its databases are called, which SLM and embedding
model to use - is read from an environment variable with a working default.
Put them in a gitignored `<repo>/.env` (see `.env.example` for the full
list) and the same code runs unchanged on Linux, macOS and Windows.

The Neo4j *connection* (`NEO4J_URI`, user, password, database names) is all
the retrieval code needs, so the server can be local, in Docker or remote.
Finding a local *install* is a separate convenience, used only to start and
stop the server and to print import commands; see the Neo4j section below.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

IS_WINDOWS = os.name == "nt"
IS_LINUX = sys.platform.startswith("linux")


def find_repo_root(start: Path | None = None) -> Path:
    """
    Walk upward until we find the repo root, identified by `.git`.

    Notebooks and scripts get invoked from inconsistent working directories
    (the repo root, `src/`, a `data/` subfolder). Resolving paths against a
    detected root instead of `os.getcwd()` makes every path below stable no
    matter where the caller started.
    """
    here = (start or Path(__file__)).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / ".git").exists():
            return candidate
    # Fall back to two levels up from this file (src/grag/config.py -> repo).
    return Path(__file__).resolve().parents[2]


REPO_ROOT = find_repo_root()


def load_dotenv(path: Path | None = None) -> list[str]:
    """
    Read `<repo>/.env` into the environment, without overriding real env vars.

    Exists because requiring `export NEO4J_PASSWORD=...` before launching
    Jupyter is a genuinely bad workflow: a kernel started from a desktop
    launcher or an IDE does not inherit a shell export, and the only remedy
    is to shut the kernel down and start it again from the right shell -
    after you have already run the expensive cells.

    A gitignored `.env` file is the usual answer. Real environment variables
    still win, so CI and shell exports keep working, and nothing here is
    committed. Returns the names of the keys it set, never the values.
    """
    path = Path(path) if path else (REPO_ROOT / ".env")
    if not path.exists():
        return []

    applied: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        # An explicitly-set environment variable takes precedence.
        if key and key not in os.environ:
            os.environ[key] = value
            applied.append(key)
    return applied


# Loaded before anything below reads the environment, so every setting
# in this file can come from .env.
load_dotenv()

# The corpora and graphs run to tens of GB, so they often have to live on a
# different drive from the repo. GRAG_DATA_DIR moves the whole tree.
DATA_DIR = Path(os.environ.get("GRAG_DATA_DIR") or REPO_ROOT / "data").expanduser()
CORPUS_DIR = DATA_DIR / "corpus"
PREBUILT_GRAPHS_DIR = DATA_DIR / "prebuilt_graphs"
NEO4J_IMPORT_DIR = DATA_DIR / "neo4j_import"

# Derived artefacts this project generates (all gitignored - they are large
# and fully reproducible from the graph JSON).
ARTIFACTS_DIR = DATA_DIR / "artifacts"
CHROMA_DIR = ARTIFACTS_DIR / "chroma"
EMBEDDINGS_DIR = ARTIFACTS_DIR / "embeddings"
REPORTS_DIR = ARTIFACTS_DIR / "reports"


# --- Domain registry -------------------------------------------------------
#
# `folder` is the on-disk folder name under data/prebuilt_graphs/ and
# data/corpus/. These genuinely differ between the two trees for the citation
# domain: the download cell names the prebuilt-graph folder "citations"
# (plural, matching the upstream Google Drive folder) while the corpus folder
# is "citation" (singular). Both spellings are recorded rather than
# normalised, because renaming either would invalidate data already on disk.
DOMAINS = {
    "biomedical": {
        "graph_folder": "biomedical",
        "corpus_folder": "biomedical",
        # Hetionet ships as a single bz2-compressed JSON.
        "corpus_files": ["hetionet-v1.0.json.bz2"],
        "corpus_kind": "hetionet",
        # Small enough (47K nodes) to traverse from the graph JSON in memory,
        # so it needs no Neo4j. The other two are tens of GB and do.
        "in_memory": True,
    },
    "legal": {
        "graph_folder": "legal",
        "corpus_folder": "legal",
        # CourtListener bulk export: one bz2 CSV per table.
        "corpus_files": [
            "courts-2023-08-31.csv.bz2",
            "dockets-2023-08-31.csv.bz2",
            "opinion-clusters-2023-08-31.csv.bz2",
            "opinions-2023-08-31.csv.bz2",
            "citation-map-2023-08-31.csv.bz2",
            "parentheticals-2023-08-31.csv.bz2",
        ],
        "corpus_kind": "courtlistener",
    },
    "citation": {
        "graph_folder": "citations",   # NOTE: plural on disk
        "corpus_folder": "citation",   # NOTE: singular on disk
        "corpus_files": ["dblp_v14.tar.gz"],
        "corpus_kind": "dblp",
    },
}

# Which domain the notebook is currently working on.
#
# The three domains are at very different scales, which decides what can run:
#   biomedical - 160 MB graph JSON, 47K nodes. Everything runs on it: vector
#                index, node2vec, in-memory traversal. The default, and the
#                only one the download cell fetches unless told otherwise.
#   legal      - an 89 GB graph JSON, 27.5M nodes / 113.6M relationships -
#                far too large for the in-memory and ChromaDB paths; use the
#                Neo4j backend.
#   citation   - 11.5M nodes; likewise Neo4j only. The file-based paths
#                (validation, embedding) need its graph JSON under the data
#                directory.
ACTIVE_DOMAIN = os.environ.get("GRAG_DOMAIN", "biomedical")


def domain_config(domain: str | None = None) -> dict:
    domain = domain or ACTIVE_DOMAIN
    if domain not in DOMAINS:
        raise KeyError(
            f"Unknown domain {domain!r}. Known domains: {sorted(DOMAINS)}"
        )
    return DOMAINS[domain]


def graph_json_path(domain: str | None = None) -> Path:
    """
    Path to a domain's prebuilt GRBench graph JSON.

    Searches several locations, because the download does not always land
    in the same place:

      1. `data/prebuilt_graphs/<folder>/` - where the notebook's download cell
         puts things (`graph.json`).
      2. one level deeper, for gdown folder layouts that nest.
      3. `data/prebuilt_KG/<domain>/` - for a graph reassembled by hand from
         a chunked download (the legal graph arrives that way, as
         `legal_graph.json`).
      4. `data/prebuilt_KG/<domain>_ORIGINAL_BACKUP/` - a pristine copy of
         the same kept alongside the raw chunks, if there is one.

    Globs for `*.json` rather than hardcoding a filename: the graphs are
    variously named `graph.json`, `legal_graph.json` and `graph-002.json`.
    The largest match wins, since a domain folder can also contain small
    metadata JSON files that are not the graph.
    """
    domain = domain or ACTIVE_DOMAIN
    folder_name = domain_config(domain)["graph_folder"]

    candidates: list[Path] = []
    search = [
        PREBUILT_GRAPHS_DIR / folder_name,
        DATA_DIR / "prebuilt_KG" / domain,
        DATA_DIR / "prebuilt_KG" / folder_name,
        DATA_DIR / "prebuilt_KG" / f"{domain}_ORIGINAL_BACKUP",
    ]
    for directory in search:
        if not directory.is_dir():
            continue
        candidates.extend(directory.glob("*.json"))
        candidates.extend(directory.glob("*/*.json"))

    # A graph file is far larger than any metadata sidecar, so size is a
    # reliable discriminator and avoids maintaining a per-domain filename.
    real = [p for p in candidates if p.is_file()]
    if real:
        return max(real, key=lambda p: p.stat().st_size)

    raise FileNotFoundError(
        f"No graph JSON found for domain {domain!r}. Looked in:\n"
        + "\n".join(f"  {d}" for d in search)
        + "\nRun the dataset download cell first - this domain has not been "
          "fetched yet."
    )


def corpus_dir(domain: str | None = None) -> Path:
    domain = domain or ACTIVE_DOMAIN
    return CORPUS_DIR / domain_config(domain)["corpus_folder"]


def neo4j_import_dir(domain: str | None = None) -> Path:
    domain = domain or ACTIVE_DOMAIN
    return NEO4J_IMPORT_DIR / domain_config(domain)["graph_folder"]


# --- Neo4j -----------------------------------------------------------------
#
# Two separate questions, answered separately:
#
#   WHICH SERVER TO QUERY - NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD, and the
#   database each domain lives in (see `database_names` below). This is all
#   the retrieval code uses, and it works against any reachable server.
#
#   WHERE A LOCAL INSTALL LIVES - only `neo4j_admin` needs this, to start and
#   stop the server and to print `neo4j-admin` import commands. It is found
#   automatically where possible and is optional otherwise.
#
# A computer can have more than one install, and picking the wrong one
# silently gives you an empty database, so the choice is explicit:
#
#   1. A **Neo4j Desktop** DBMS, when one exists. It lives in the user's own
#      profile, so starting and stopping it needs no admin rights, and it is
#      Enterprise, so each domain can have its own database. Preferred.
#      Desktop keeps its `dbms-<uuid>` folders somewhere different on each
#      OS, and differently again between Desktop 1.x and 2.x, so every known
#      location is checked. GRAG_NEO4J_DESKTOP_DBMS names one directly.
#
#   2. Otherwise a system or standalone install: the Linux package under
#      /var/lib/neo4j (managed by systemd, so it needs sudo), or an unpacked
#      archive found through `neo4j` on PATH. NEO4J_HOME / NEO4J_BIN_DIR name
#      one directly, and GRAG_NEO4J_INSTALL=system forces this choice even
#      when a Desktop DBMS is present.

def desktop_dbms_roots() -> list[Path]:
    """Every folder Neo4j Desktop may keep its `dbms-<uuid>` directories in."""
    home = Path.home()
    if IS_WINDOWS:
        return [
            home / ".Neo4jDesktop2/Data/dbmss",          # Desktop 2.x
            home / ".Neo4jDesktop/relate-data/dbmss",    # Desktop 1.x
        ]
    if sys.platform == "darwin":
        support = home / "Library/Application Support"
        return [
            support / "neo4j-desktop/Application/Data/dbmss",
            support / "Neo4j Desktop/Application/relate-data/dbmss",
        ]
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    return [
        xdg / "neo4j-desktop/Application/Data/dbmss",
        xdg / "Neo4j Desktop/Application/relate-data/dbmss",
    ]


def find_desktop_dbms() -> Path | None:
    """
    Locate the Neo4j Desktop DBMS directory, if one is installed.

    Desktop stores each DBMS under a generated `dbms-<uuid>` folder, so the
    UUID is discovered rather than hardcoded. When several exist, the one
    holding the most data wins - that is the one with the imports.
    """
    explicit = os.environ.get("GRAG_NEO4J_DESKTOP_DBMS")
    if explicit:
        return Path(explicit).expanduser()

    candidates = [d for root in desktop_dbms_roots() if root.is_dir()
                  for d in root.glob("dbms-*") if (d / "bin").is_dir()]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    def store_size(d: Path) -> int:
        databases = d / "data/databases"
        if not databases.is_dir():
            return 0
        return sum(f.stat().st_size
                   for f in databases.rglob("*") if f.is_file())

    return max(candidates, key=store_size)


NEO4J_DESKTOP_DBMS = find_desktop_dbms()

# Set GRAG_NEO4J_INSTALL=system to force the system install instead.
_prefer_system = os.environ.get("GRAG_NEO4J_INSTALL", "").lower() == "system"
USE_DESKTOP_NEO4J = bool(NEO4J_DESKTOP_DBMS) and not _prefer_system

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")

# Never hardcoded. Resolved, in order of precedence:
#   1. the NEO4J_PASSWORD environment variable
#   2. a NEO4J_PASSWORD= line in a gitignored <repo>/.env
#   3. grag.config.set_neo4j_password() from inside a running notebook
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD")


def neo4j_password() -> str | None:
    """
    Resolve the password AT CALL TIME, not at import time.

    `NEO4J_PASSWORD` above is read once when this module is first imported,
    which is too early to be reliable in a notebook. A kernel typically
    imports `grag.config` in the first cell; if a `.env` is created after
    that - or the variable exported into the environment afterwards - the
    module constant is already `None` and stays `None`, so the Neo4j cells
    keep failing with "password is not set" even though the password is now
    perfectly available. Under `%autoreload` the reload only re-runs the
    module body when *this file* changes, so editing `.env` does not help
    either.

    Resolving on each call removes that ordering trap entirely: set the
    password by any of the three supported routes, at any point, and the
    next connection picks it up.
    """
    if NEO4J_PASSWORD:
        return NEO4J_PASSWORD
    value = os.environ.get("NEO4J_PASSWORD")
    if value:
        return value
    # Re-read .env in case it appeared (or changed) since import.
    load_dotenv()
    return os.environ.get("NEO4J_PASSWORD")


def set_neo4j_password(password: str | None = None,
                       persist: bool = False) -> str:
    """
    Set the password for this session, without restarting the kernel.

    Call with no argument to be prompted (the input is hidden by `getpass`
    and never echoed into the notebook, so it does not end up saved in the
    .ipynb alongside your outputs).

    `persist=True` also writes it to a gitignored `<repo>/.env` so future
    sessions pick it up automatically. Left False by default - writing a
    credential to disk should be a deliberate choice, not a side effect.
    """
    global NEO4J_PASSWORD

    if password is None:
        import getpass
        password = getpass.getpass("Neo4j password: ")

    NEO4J_PASSWORD = password
    os.environ["NEO4J_PASSWORD"] = password

    if persist:
        env_path = REPO_ROOT / ".env"
        lines = []
        if env_path.exists():
            lines = [ln for ln in
                     env_path.read_text(encoding="utf-8").splitlines()
                     if not ln.strip().startswith("NEO4J_PASSWORD=")]
        lines.append(f"NEO4J_PASSWORD={password}")
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # Owner-only on POSIX. Windows has no equivalent mode bits - the file
        # keeps the permissions it inherits from the repo folder.
        env_path.chmod(0o600)
        if IS_WINDOWS:
            return f"set for this session and written to {env_path}"
        return f"set for this session and written to {env_path} (chmod 600)"
    return "set for this session"

def _system_install() -> tuple[Path, Path]:
    """
    (home, bin dir) of a non-Desktop install, when the environment names none.

    Only the Linux packages have a fixed location. Elsewhere Neo4j is an
    unpacked archive that can sit anywhere, so it is found through the
    `neo4j` launcher on PATH, whose folder is that install's own `bin/`.
    """
    if IS_LINUX:
        return Path("/var/lib/neo4j"), Path("/usr/bin")
    launcher = shutil.which("neo4j")
    if launcher:
        bin_dir = Path(launcher).resolve().parent
        return bin_dir.parent, bin_dir
    # Nothing found. A placeholder that does not exist, so the preflight
    # report says "unknown" instead of describing some unrelated folder.
    home = Path.home() / "neo4j"
    return home, home / "bin"


if USE_DESKTOP_NEO4J:
    NEO4J_HOME = NEO4J_DESKTOP_DBMS
    NEO4J_BIN_DIR = NEO4J_HOME / "bin"
else:
    _home, _bin_dir = _system_install()
    NEO4J_HOME = Path(os.environ.get("NEO4J_HOME") or _home)
    NEO4J_BIN_DIR = Path(os.environ.get("NEO4J_BIN_DIR") or _bin_dir)


def detect_edition(home: Path | None = None) -> str | None:
    """Edition recorded in an install's `packaging_info`, if there is one."""
    info = (home or NEO4J_HOME) / "packaging_info"
    if info.is_file():
        for line in info.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("edition:"):
                return line.split(":", 1)[1].strip()
    return None


# NEO4J_EDITION states it outright - needed for a Docker or remote server,
# where there is no local install to inspect. "unknown" when nothing says.
NEO4J_EDITION = (os.environ.get("NEO4J_EDITION") or detect_edition()
                 or ("Enterprise" if USE_DESKTOP_NEO4J else "unknown"))

# The database each domain's graph is imported into. The citation domain is
# the DBLP graph, hence `dblp`.
DEFAULT_DATABASES = {
    "biomedical": "biomedical",
    "legal": "legal",
    "citation": "dblp",
}


def database_names(edition: str | None = None) -> dict[str, str]:
    """
    Domain -> database, for a server of the given edition.

    Enterprise (and anything not known to be Community) keeps one database
    per domain; GRAG_NEO4J_DB_<DOMAIN> renames one, for a server where the
    import was given a different name. Community allows exactly one user
    database, always called `neo4j`, so there every domain maps to it - and
    importing a domain replaces whichever one was there before.
    """
    edition = NEO4J_EDITION if edition is None else edition
    if edition.lower() == "community":
        return {d: "neo4j" for d in DOMAINS}
    return {d: os.environ.get(f"GRAG_NEO4J_DB_{d.upper()}") or name
            for d, name in DEFAULT_DATABASES.items()}


NEO4J_DATABASES = database_names()

# The launchers are shell scripts on POSIX and batch files on Windows.
_script_suffix = ".bat" if IS_WINDOWS else ""
NEO4J_BIN = NEO4J_BIN_DIR / f"neo4j{_script_suffix}"
NEO4J_ADMIN_BIN = NEO4J_BIN_DIR / f"neo4j-admin{_script_suffix}"

NEO4J_SERVER_IMPORT_DIR = NEO4J_HOME / "import"
NEO4J_SYSTEMD_UNIT = os.environ.get("NEO4J_SYSTEMD_UNIT", "neo4j")
# systemd manages only the Linux package install; every other install is
# started and stopped through its own `bin/neo4j` launcher.
NEO4J_USES_SYSTEMD = IS_LINUX and not USE_DESKTOP_NEO4J


def database_for(domain: str | None = None) -> str:
    """The Neo4j database holding a given domain's graph."""
    domain = domain or ACTIVE_DOMAIN
    return os.environ.get("NEO4J_DATABASE") or NEO4J_DATABASES.get(domain, "neo4j")


# Backwards-compatible module-level name; prefer database_for(domain).
NEO4J_DATABASE = database_for()


# --- SLM (Ollama) ----------------------------------------------------------
SLM_MODEL = os.environ.get("GRAG_SLM_MODEL", "qwen3:4b")
SLM_OPTIONS = {
    # Deterministic decoding: this is a benchmark comparison across retrieval
    # conditions, so run-to-run sampling noise would be indistinguishable
    # from a real difference between pipelines.
    "temperature": 0.0,
    "seed": 42,
    # 2048, not the original 512.
    #
    # At 512 EVERY retrieval condition returned a blank answer while the
    # closed-book condition looked fine. Evidence lengthens the prompt, the
    # model reasons for longer, and it hit the cap before emitting any answer
    # (ollama: done_reason="length", eval_count=512, content=""). That is a
    # dangerous failure here - in a results table it reads as "retrieval made
    # the model worse" when it is purely a decode-budget artefact.
    #
    # Measured on grounded GraphRAG prompts: reasoning alone runs to roughly
    # 1,200-1,400 tokens, and 1024 and 2048 both still truncated on the
    # harder question ("what compounds treat epilepsy", where the model
    # weighs several candidate triples). 4096 completes with
    # done_reason="stop" and leaves headroom - and the extra room changes the
    # answer's quality, not just its length: at 4096 the model reaches
    # "Carbamazepine and Oxcarbazepine" where the truncated run reached only
    # "Carbamazepine".
    #
    # `answer()` additionally flags done_reason="length" rather than
    # recording a silent blank, so a future truncation is visible instead of
    # being read as a retrieval failure.
    "num_predict": 4096,
    # Ollama's default context is 4,096 tokens, shared between the prompt and
    # everything generated. A grounded prompt is roughly 900-1,900 tokens, so
    # at the default the model was cut off after about 2,200-3,200 output
    # tokens and never reached the `num_predict` cap above (5 of the 20
    # graph-evidence answers in the biomedical pilot ended that way). 8,192
    # leaves room for the longest prompt plus the full decode budget.
    "num_ctx": 8192,
}

# Which runtime answers the benchmark's questions.
#
#   ollama  the tag in SLM_MODEL over HTTP. Needs nothing but Ollama, which
#           is why it is the default and what the notebook demonstrates.
#   hf      the checkpoint in HF_MODEL (below) through transformers, batched
#           on the GPU. What the reported experiment uses: it is the same
#           checkpoint DPO trains, its reasoning can really be switched off,
#           and batching makes a 600-question sweep a matter of an hour or
#           two instead of most of a day. See `hf_slm.py`.
SLM_BACKEND = os.environ.get("GRAG_SLM_BACKEND", "ollama").lower()
# Prompts generated together on the `hf` backend.
HF_BATCH = int(os.environ.get("GRAG_HF_BATCH", "8"))
# Reply length caps, in tokens, on the `hf` backend: a bare answer, an answer
# with written-out reasoning, and an answer preceded by a `<think>` block.
# "thinking" was 2048 until 2026-11-28: 33/270 biomedical graph_think answers hit it
# (12% truncated), so it is 8192 now; GRAG_THINK_TOKENS overrides. With 8192, run
# graph_think with GRAG_HF_BATCH=4 so the KV cache fits a 16 GB GPU.
# "direct" was 192 until 2026-12-02: 13/270 biomedical flat_fair answers (and
# 14 others across conditions) hit it and were scored wrong. Rerun at 512: no
# truncated answer became correct (most are repetition loops), and 1-9% of the
# untruncated answers also changed (GPU non-determinism in batched generation;
# scores moved <= 1.1 points). GRAG_DIRECT_TOKENS overrides.
SLM_TOKENS = {"direct": int(os.environ.get("GRAG_DIRECT_TOKENS", "512")), "reasoned": 512,
              "thinking": int(os.environ.get("GRAG_THINK_TOKENS", "8192"))}

# How many answers the benchmark asks for at once. More than 1 only helps
# when the Ollama server was started with OLLAMA_NUM_PARALLEL set at least as
# high (the server's default is one request at a time); six roughly doubles
# the throughput of a 4B model on a 16 GB GPU.
SLM_WORKERS = int(os.environ.get("GRAG_SLM_WORKERS", "1"))

# qwen3 is a reasoning model. Left ON (the default here), ollama returns its
# reasoning in a separate `thinking` field and `content` holds only the final
# answer - which is what the experiment scores.
#
# Turning it OFF is worse, counter-intuitively: qwen3 then reasons *in*
# `content` anyway, so the answer arrives buried in several hundred words of
# deliberation that any string-match scoring would have to strip. With
# thinking on, the same grounded question yields the bare answer
# ("Carbamazepine"). Set GRAG_SLM_THINK=0 to compare.
SLM_THINK = os.environ.get("GRAG_SLM_THINK", "1") not in ("0", "false", "False")

# --- Embeddings ------------------------------------------------------------
# all-MiniLM-L6-v2: 384-dim, ~90 MB, strong quality-per-byte and it runs fast
# on CPU. Deliberately small - the research question here is about small
# models, and a heavyweight embedder would confound the comparison.
EMBED_MODEL = os.environ.get("GRAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_BATCH_SIZE = 256
# Unset lets sentence-transformers pick the best device present: a CUDA GPU,
# Apple's MPS, or the CPU. A GPU embeds the biomedical graph in well under a
# minute versus tens of minutes on CPU, but nothing requires one. Set
# GRAG_EMBED_DEVICE=cpu to force CPU - useful when the GPU is busy.
EMBED_DEVICE = os.environ.get("GRAG_EMBED_DEVICE") or None
# node2vec follows the same rule: unset trains on a CUDA GPU when there is
# one and on the CPU (gensim) otherwise. GRAG_NODE2VEC_DEVICE=cpu forces the
# gensim path. The two are different trainers, so the device is saved beside
# the vectors and belongs in any write-up of them.
NODE2VEC_DEVICE = os.environ.get("GRAG_NODE2VEC_DEVICE") or None

# --- DPO (preference data + LoRA fine-tuning) ------------------------------
# Fine-tuning needs the model's weights and gradients, which Ollama does not
# expose, so the DPO work loads the same model through Hugging Face
# transformers. Qwen/Qwen3-4B is the full-precision checkpoint the Ollama tag
# `qwen3:4b` is a 4-bit quantisation of.
HF_MODEL = os.environ.get("GRAG_HF_MODEL", "Qwen/Qwen3-4B")
# Scores whether the retrieved evidence entails each sentence of an answer.
NLI_MODEL = os.environ.get("GRAG_NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
DPO_DIR = ARTIFACTS_DIR / "dpo"

# One dict for every DPO choice, so the two adapters (VectorRAG-grounded and
# GraphRAG-grounded) cannot drift apart: both are built and trained from
# exactly these values and differ only in their preference data.
#
# These are PILOT values, taken from the project backlog (K=6, T=0.7) or
# from common DPO/LoRA practice. None has been tuned on the development
# split yet; say so wherever numbers produced with them are reported.
DPO = {
    "seed": 42,
    # train / dev / test share of a domain's questions. GRBench ships a
    # single test split, so these are study partitions, not official ones.
    "split": (0.6, 0.2, 0.2),
    # --- preference candidates
    "k": 6,
    "temperature": 0.7,
    "top_p": 0.95,
    "max_new_tokens": 384,
    # --- scoring and pair selection
    # A sentence counts as supported when the evidence entails it with at
    # least this probability; an answer counts as grounded when at least
    # `grounded_fraction` of its sentences are supported.
    "entailment_probability": 0.5,
    "grounded_fraction": 0.5,
    # Two answers in the same tier still make a pair if their supported
    # fractions differ by at least this much.
    "within_tier_gap": 0.2,
    # Up to this many pairs from one question (its best answer against
    # different worse ones).
    "pairs_per_question": 2,
    # "own": each adapter trains on every question that gave a pair under
    # its own evidence source. "matched": only questions that gave a pair
    # under both. See preferences.build_pairs.
    "pairing": "own",
    # --- training
    # Prompt + answer, in tokens. GraphRAG prompts run to about 3,900
    # tokens; 4,352 is what a 16 GB card trains on with gradient
    # checkpointing (12.7 GB at 4,000). Longer pairs are dropped and counted.
    "max_length": 4352,
    "beta": 0.1,
    "learning_rate": 2e-5,
    "epochs": 3,
    "gradient_accumulation": 4,
    "warmup_fraction": 0.1,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
}


def model_label() -> str:
    """The model answering the benchmark, as it appears in file names and reports."""
    return HF_MODEL if SLM_BACKEND == "hf" else SLM_MODEL


def model_tag(model: str | None = None) -> str:
    """`model_label()` made safe for a file name."""
    return (model or model_label()).replace(":", "-").replace("/", "-")


def ensure_artifact_dirs() -> None:
    for d in (ARTIFACTS_DIR, CHROMA_DIR, EMBEDDINGS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def summary() -> str:
    """Human-readable dump of the resolved configuration, for a notebook cell."""
    lines = [
        f"repo root       : {REPO_ROOT}",
        f"data dir        : {DATA_DIR}",
        f"active domain   : {ACTIVE_DOMAIN}",
        f"corpus dir      : {corpus_dir()}",
        f"neo4j uri       : {NEO4J_URI}",
        f"neo4j install   : {'Desktop' if USE_DESKTOP_NEO4J else 'system/standalone'} ({NEO4J_EDITION})",
        f"neo4j home      : {NEO4J_HOME}",
        f"neo4j database  : {database_for()}  (for domain '{ACTIVE_DOMAIN}')",
        f"neo4j password  : {'set' if neo4j_password() else 'NOT SET - run config.set_neo4j_password()'}",
        f"slm model       : {SLM_MODEL}",
        f"embed model     : {EMBED_MODEL}",
    ]
    try:
        lines.insert(3, f"graph json      : {graph_json_path()}")
    except FileNotFoundError as exc:
        lines.insert(3, f"graph json      : MISSING ({exc.args[0].splitlines()[0]})")
    return "\n".join(lines)
