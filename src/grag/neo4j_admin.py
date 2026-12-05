"""
Inspecting and controlling the Neo4j instance this project uses.

WHICH INSTANCE
--------------
A computer can hold more than one Neo4j install, and an earlier version of
this module assumed the wrong one. `config` resolves which to use; the
short version:

  * A **Neo4j Desktop DBMS** (a `dbms-<uuid>` folder in the user's profile)
    is preferred when one exists. It is Enterprise, so each domain gets its
    own database, and it belongs to the user, so **starting and stopping it
    needs no admin rights** and this module can do it directly.

  * Otherwise a system or standalone install: the Linux package at
    `/var/lib/neo4j` (run by systemd as the `neo4j` user, so it does need
    sudo), or an unpacked archive found on PATH. Forced with
    `GRAG_NEO4J_INSTALL=system`.

Everything here works on Linux, macOS and Windows: `config` finds the
install wherever that OS keeps it, the launchers are `neo4j` / `neo4j.bat`
as appropriate, and systemd is only consulted for the Linux package.

None of it is needed to *query* Neo4j. A server in Docker or on another
host has no local install to find; the reports below then say "unknown"
for the local details and still list the live databases.

IMPORTING
---------
Needed once per domain on a fresh machine, and not again after that.
`plan_import()` prints commands rather than running them, because
`neo4j-admin import` is destructive (`--overwrite-destination=true`) and
needs the DBMS stopped.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from . import config


def _run(args: list[str], timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"command not found: {args[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s: {' '.join(args)}"


# --- service control -------------------------------------------------------

def _bolt_port_open(timeout: float = 2.0) -> bool:
    """True if something is accepting connections at `config.NEO4J_URI`."""
    uri = urlparse(config.NEO4J_URI)
    try:
        with socket.create_connection((uri.hostname or "localhost",
                                       uri.port or 7687), timeout=timeout):
            return True
    except OSError:
        return False


def has_local_install() -> bool:
    """False when the server is elsewhere - Docker, another host - or absent."""
    return config.NEO4J_HOME.exists() or config.NEO4J_BIN.exists()


_NO_LOCAL_INSTALL = ("No local Neo4j install was found, so there is nothing "
                     "here to start or stop.\nIf the server runs in Docker or "
                     "on another host, control it there; if it is installed "
                     "on this computer,\nset GRAG_NEO4J_DESKTOP_DBMS or "
                     "NEO4J_HOME (see .env.example).")


def is_running() -> bool:
    """True if the configured instance reports itself running."""
    if not has_local_install():
        # Nothing local to ask, so ask the address the code will connect to.
        return _bolt_port_open()
    if config.NEO4J_USES_SYSTEMD:
        code, out, _ = _run(["systemctl", "is-active", config.NEO4J_SYSTEMD_UNIT])
        return out.strip() == "active"
    code, out, _ = _run([str(config.NEO4J_BIN), "status"])
    if code == 0 and "is running" in out.lower():
        return True
    # `neo4j.bat status` reports on the Windows *service* only, and a DBMS
    # started from the Desktop app is a plain process, not a service - so on
    # Windows "not running" from the launcher proves nothing. Ask the port.
    return config.IS_WINDOWS and _bolt_port_open()


def start() -> str:
    """
    Start the instance. Works without sudo for the Desktop DBMS.

    For the system install this only reports the command to run, since that
    one needs a password-prompting sudo that would hang a notebook cell.
    """
    if not has_local_install():
        return _NO_LOCAL_INSTALL
    if config.NEO4J_USES_SYSTEMD:
        return (f"The system install needs sudo. Run:\n"
                f"    !sudo systemctl start {config.NEO4J_SYSTEMD_UNIT}")
    if is_running():
        return "already running"
    code, out, err = _run([str(config.NEO4J_BIN), "start"])
    # The Enterprise binary prints a licence notice on every start; it is
    # informational and the server still starts, so it is not an error.
    return (out or err or f"exit code {code}") + _launcher_hint(code)


def stop() -> str:
    if not has_local_install():
        return _NO_LOCAL_INSTALL
    if config.NEO4J_USES_SYSTEMD:
        return (f"The system install needs sudo. Run:\n"
                f"    !sudo systemctl stop {config.NEO4J_SYSTEMD_UNIT}")
    code, out, err = _run([str(config.NEO4J_BIN), "stop"])
    return (out or err or f"exit code {code}") + _launcher_hint(code)


def _launcher_hint(code: int) -> str:
    """What to do instead when the launcher could not start/stop the DBMS."""
    if code == 0 or not config.IS_WINDOWS:
        return ""
    # See is_running(): the Windows launcher drives a service that a Desktop
    # DBMS never installs, so the Desktop app is the way to control it.
    return "\nOn Windows, start or stop the DBMS from the Neo4j Desktop app."


# --- reporting -------------------------------------------------------------

def edition() -> str:
    return config.NEO4J_EDITION


def plugins() -> list[str]:
    directory = config.NEO4J_HOME / "plugins"
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.glob("*.jar"))


def databases() -> list[dict]:
    """
    Live node/relationship counts per database.

    Returns [] when the server is unreachable rather than raising, so the
    notebook's preflight cell can report status instead of failing.
    """
    from .graph_backend import make_driver

    try:
        driver = make_driver()
    except Exception:  # noqa: BLE001
        return []

    rows: list[dict] = []
    try:
        with driver.session(database="system") as session:
            names = [r["name"] for r in
                     session.run("SHOW DATABASES YIELD name RETURN DISTINCT name")]
    except Exception:  # noqa: BLE001
        return []

    for name in sorted(names):
        if name == "system":
            continue
        try:
            with driver.session(database=name) as session:
                nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
                rels = session.run(
                    "MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            rows.append({"name": name, "nodes": nodes, "relationships": rels})
        except Exception as exc:  # noqa: BLE001
            rows.append({"name": name, "error": type(exc).__name__})
    return rows


def environment_report() -> str:
    """Everything about the Neo4j install that affects the notebook."""
    lines = ["Neo4j environment", "-" * 66]
    kind = ("none found locally (Docker or remote server?)"
            if not has_local_install()
            else "Neo4j Desktop DBMS" if config.USE_DESKTOP_NEO4J
            else "system package (systemd)" if config.NEO4J_USES_SYSTEMD
            else "standalone install")
    lines.append(f"  install        {kind}")
    home = config.NEO4J_HOME
    lines.append(f"  home           {home if home.exists() else 'not found locally'}")
    lines.append(f"  edition        {edition()}")

    jars = plugins()
    lines.append(f"  plugins        {', '.join(jars) if jars else 'none'}")
    if any("apoc" in j.lower() for j in jars):
        lines.append("                 -> APOC available (this code does not "
                     "require it)")
    if any("graph-data-science" in j.lower() for j in jars):
        lines.append("                 -> Graph Data Science available "
                     "(native node2vec at scale)")

    running = is_running()
    lines.append(f"  running        {running}")
    if not running and has_local_install():
        lines.append("                 -> start it with grag.neo4j_admin.start()")

    lines.append(f"  uri            {config.NEO4J_URI}")
    lines.append(f"  password       {'set' if config.neo4j_password() else 'NOT SET - run config.set_neo4j_password()'}")
    lines.append("")
    lines.append("  domain -> database")
    for domain in config.DOMAINS:
        lines.append(f"    {domain:<12} {config.database_for(domain)}")

    rows = databases()
    if rows:
        lines.append("")
        lines.append("  live contents")
        for row in rows:
            if "error" in row:
                lines.append(f"    {row['name']:<12} <{row['error']}>")
            else:
                lines.append(f"    {row['name']:<12} "
                             f"{row['nodes']:>12,} nodes  "
                             f"{row['relationships']:>13,} relationships")
    return "\n".join(lines)


# --- importing (rarely needed) ---------------------------------------------

def csv_files(domain: str | None = None) -> list[Path]:
    directory = config.neo4j_import_dir(domain)
    if not directory.exists():
        return []
    return sorted(directory.glob("*.csv"))


def plan_import(domain: str | None = None) -> str:
    """
    Print the command sequence to (re-)import a domain. Executes nothing.

    The import is destructive - `--overwrite-destination=true` replaces the
    target database - and requires the DBMS stopped, so the steps are
    printed for you to run deliberately rather than triggered by running a
    cell.
    """
    domain = domain or config.ACTIVE_DOMAIN
    database = config.database_for(domain)
    files = csv_files(domain)

    lines = [f"Import plan for domain '{domain}' -> database '{database}'",
             "=" * 66]

    live = {r["name"]: r for r in databases()}
    if database in live and live[database].get("nodes"):
        lines.append(f"ALREADY IMPORTED: '{database}' currently holds "
                     f"{live[database]['nodes']:,} nodes.")
        lines.append("Re-importing would REPLACE it. Only continue if you mean to.")
        lines.append("")

    if not files:
        lines.append(f"No CSVs found in {config.neo4j_import_dir(domain)}")
        lines.append("Run the converter cell for this domain first.")
        return "\n".join(lines)

    total = sum(f.stat().st_size for f in files)
    lines.append(f"{len(files)} CSV file(s), {total / 1e9:.2f} GB, in")
    lines.append(f"  {config.neo4j_import_dir(domain)}")
    lines.append("")

    args = [_quote(f"--nodes={f.stem[len('nodes_'):]}={f}")
            for f in files if f.name.startswith("nodes_")]
    args += [_quote(f"--relationships={f}")
             for f in files if f.name == "relationships.csv"][:1]
    args += ["--multiline-fields=true", "--overwrite-destination=true"]
    head = f"!{_quote(str(config.NEO4J_ADMIN_BIN))} database import full {database}"

    lines.append("# 1. stop the DBMS (neo4j-admin import needs it offline)")
    lines.append("import grag.neo4j_admin as na; print(na.stop())")
    lines.append("")
    lines.append("# 2. import")
    if config.IS_WINDOWS:
        # One line: cmd.exe and PowerShell disagree on the continuation
        # character (^ versus `), and neither accepts the POSIX backslash.
        lines.append(" ".join([head, *args]))
    else:
        lines.append(" \\\n".join([head, *(f"  {a}" for a in args)]))
    lines.append("")
    lines.append("# 3. restart")
    lines.append("print(na.start())")
    lines.append("")
    lines.append("--multiline-fields=true is required: legal's plain_text holds "
                 "multi-paragraph")
    lines.append("opinion text, so field values legitimately span lines.")
    return "\n".join(lines)


def _quote(arg: str) -> str:
    """Double-quote a shell argument that contains spaces (both shells agree)."""
    return f'"{arg}"' if " " in arg else arg


def disk_check(required_gb: float = 0.0) -> str:
    # Falls back to the home folder's drive, which exists on every OS -
    # "/" would mean "whichever drive the kernel started on" under Windows.
    usage = shutil.disk_usage(config.NEO4J_HOME if config.NEO4J_HOME.exists()
                              else Path.home())
    free_gb = usage.free / 1e9
    line = (f"disk: {free_gb:.1f} GB free of {usage.total / 1e9:.1f} GB "
            f"({100 * usage.used / usage.total:.0f}% used)")
    if required_gb and free_gb < required_gb:
        line += (f"\n  WARNING: this import needs roughly {required_gb:.1f} GB "
                 f"and only {free_gb:.1f} GB is free.")
    return line
