"""
Corpus validation.

Answers one question: *is the downloaded raw corpus actually complete and
readable?* This runs before any alignment or retrieval work, because every
failure mode below produces confusing downstream symptoms that look like bugs
in the retrieval code rather than a bad download.

Specifically it catches:

  * **Truncated downloads.** `wget` into an existing directory happily leaves
    a partial file behind if the connection drops, and the notebook's
    download cell skips a domain whose folder merely *exists*. A truncated
    `.bz2` only fails when you decompress past the cut point - potentially
    minutes into a job.
  * **HTML error pages saved as data.** A expired or rate-limited URL returns
    a 200 with an HTML body; `wget` writes it to `opinions-...csv.bz2` and
    nothing complains until a parser chokes.
  * **Missing files.** Only some of a multi-file corpus arrived.

The expensive integrity check (full decompression) is opt-in via
`deep=True`, because decompressing the legal corpus is a multi-hour job.
The cheap checks - existence, size, magic bytes, and decompressing the first
few MB - catch the overwhelming majority of real failures in seconds.
"""

from __future__ import annotations

import bz2
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import config

# Magic byte signatures, used to confirm a file is the format its extension
# claims. An HTML error page saved as `.bz2` fails here immediately.
MAGIC = {
    ".bz2": b"BZh",
    ".gz": b"\x1f\x8b",
    ".zip": b"PK",
}

# A file smaller than this is almost certainly an error page or a stub, not a
# real corpus file. The smallest genuine file in any of the three corpora
# (CourtListener's `courts` table) is comfortably above it.
MIN_PLAUSIBLE_BYTES = 10_000


@dataclass
class FileReport:
    path: Path
    exists: bool = False
    size_bytes: int = 0
    magic_ok: bool | None = None
    decompress_ok: bool | None = None
    decompressed_sample_bytes: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {
            "file": self.path.name,
            "exists": self.exists,
            "size_bytes": self.size_bytes,
            "size_human": human_bytes(self.size_bytes),
            "magic_ok": self.magic_ok,
            "decompress_ok": self.decompress_ok,
            "ok": self.ok,
            "problems": self.problems,
        }


@dataclass
class CorpusReport:
    domain: str
    corpus_dir: Path
    files: list[FileReport] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.files) and all(f.ok for f in self.files)

    @property
    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    def as_dict(self) -> dict:
        return {
            "domain": self.domain,
            "corpus_dir": str(self.corpus_dir),
            "ok": self.ok,
            "total_bytes": self.total_bytes,
            "total_human": human_bytes(self.total_bytes),
            "files": [f.as_dict() for f in self.files],
        }

    def render(self) -> str:
        head = "PASS" if self.ok else "FAIL"
        lines = [
            f"[{head}] corpus validation - domain '{self.domain}'",
            f"  dir   : {self.corpus_dir}",
            f"  total : {human_bytes(self.total_bytes)} across {len(self.files)} file(s)",
            "",
        ]
        for f in self.files:
            mark = "ok  " if f.ok else "FAIL"
            lines.append(f"  [{mark}] {f.path.name:<42} {human_bytes(f.size_bytes):>10}")
            for p in f.problems:
                lines.append(f"           - {p}")
        return "\n".join(lines)


def human_bytes(n: int) -> str:
    step = 1024.0
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < step:
            return f"{value:.1f} {unit}"
        value /= step
    return f"{value:.1f} PB"


def _sniff_magic(path: Path) -> bool | None:
    """True/False if the extension implies a signature we know, else None."""
    expected = MAGIC.get(path.suffix)
    if expected is None:
        return None
    with open(path, "rb") as handle:
        return handle.read(len(expected)) == expected


def _try_decompress(path: Path, max_bytes: int, deep: bool) -> tuple[bool, int, str | None]:
    """
    Decompress the file, reading at most `max_bytes` unless `deep`.

    Returns (ok, bytes_read, error). Reading a prefix is enough to prove the
    stream starts as valid compressed data; only `deep` proves the whole file
    is intact (i.e. that the download was not truncated mid-stream).
    """
    limit = None if deep else max_bytes
    read = 0
    try:
        if path.suffixes[-2:] == [".tar", ".gz"] or path.name.endswith(".tar.gz"):
            # A tar.gz's member list is spread through the archive, so just
            # stream the raw bytes rather than walking members - walking
            # would read the whole multi-GB archive even when not `deep`.
            with gzip.open(path, "rb") as handle:
                while True:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    read += len(chunk)
                    if limit is not None and read >= limit:
                        break
            return True, read, None

        opener = bz2.open if path.suffix == ".bz2" else (
            gzip.open if path.suffix == ".gz" else open)
        with opener(path, "rb") as handle:
            while True:
                chunk = handle.read(1 << 20)
                if not chunk:
                    break
                read += len(chunk)
                if limit is not None and read >= limit:
                    break
        return True, read, None
    except (OSError, EOFError, ValueError) as exc:
        # bz2/gzip raise EOFError or OSError on a truncated stream - exactly
        # the partial-download case this function exists to catch.
        return False, read, f"{type(exc).__name__}: {exc}"


def validate_file(path: Path, deep: bool = False,
                  sample_bytes: int = 8 << 20) -> FileReport:
    report = FileReport(path=path)

    if not path.exists():
        report.problems.append("file is missing - re-run the download cell")
        return report

    report.exists = True
    report.size_bytes = path.stat().st_size

    if report.size_bytes == 0:
        report.problems.append("file is empty (0 bytes)")
        return report

    if report.size_bytes < MIN_PLAUSIBLE_BYTES:
        report.problems.append(
            f"implausibly small ({report.size_bytes} bytes) - this is usually an "
            f"HTML error page or a rate-limit response saved under the data filename"
        )

    report.magic_ok = _sniff_magic(path)
    if report.magic_ok is False:
        with open(path, "rb") as handle:
            head = handle.read(200)
        hint = ""
        if b"<html" in head.lower() or b"<!doctype" in head.lower():
            hint = " - the first bytes are HTML, so the server returned an error page"
        report.problems.append(
            f"wrong magic bytes for a {path.suffix} file{hint}"
        )
        return report

    ok, read, err = _try_decompress(path, sample_bytes, deep)
    report.decompress_ok = ok
    report.decompressed_sample_bytes = read
    if not ok:
        scope = "the full file" if deep else f"the first {human_bytes(sample_bytes)}"
        report.problems.append(
            f"decompression failed while reading {scope} after {human_bytes(read)}"
            f" - the download is truncated or corrupt ({err})"
        )

    return report


def validate_corpus(domain: str | None = None, deep: bool = False) -> CorpusReport:
    """
    Validate every expected file for a domain's corpus.

    `deep=True` decompresses each file in full - definitive proof against
    truncation, but slow (hours for legal). Leave it off for routine checks.
    """
    domain = domain or config.ACTIVE_DOMAIN
    cfg = config.domain_config(domain)
    directory = config.corpus_dir(domain)

    report = CorpusReport(domain=domain, corpus_dir=directory)

    if not directory.exists():
        stub = FileReport(path=directory)
        stub.problems.append(
            "corpus directory does not exist - the download cell has not run "
            "for this domain"
        )
        report.files.append(stub)
        return report

    for filename in cfg["corpus_files"]:
        report.files.append(validate_file(directory / filename, deep=deep))

    # Flag anything present but unexpected: a stray `.part`/`.tmp` file is a
    # strong signal of an interrupted wget.
    expected = set(cfg["corpus_files"])
    for found in sorted(directory.iterdir()):
        if found.is_file() and found.name not in expected:
            extra = FileReport(path=found, exists=True,
                               size_bytes=found.stat().st_size)
            if found.suffix in (".part", ".tmp") or found.name.endswith(".part"):
                extra.problems.append(
                    "partial-download artefact left by an interrupted wget - "
                    "delete it and re-download this domain"
                )
            report.files.append(extra)

    return report


def validate_all(deep: bool = False) -> dict[str, CorpusReport]:
    return {d: validate_corpus(d, deep=deep) for d in config.DOMAINS}


def save_report(report: CorpusReport, path: Path | None = None) -> Path:
    config.ensure_artifact_dirs()
    path = path or config.REPORTS_DIR / f"corpus_validation_{report.domain}.json"
    path.write_text(json.dumps(report.as_dict(), indent=2))
    return path
