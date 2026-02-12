"""
QMD Client - Python wrapper for QMD (Query Markup Documents) search engine.
Replaces FAISS-based text search with QMD's hybrid BM25 + vector + LLM reranking.
"""

import json
import os
import re
import subprocess
from pathlib import Path

# QMD binary location (installed via bun)
_BUN = Path.home() / ".bun" / "bin" / "bun.exe"
_QMD_DIR = Path.home() / ".bun" / "install" / "global" / "node_modules" / "qmd"
_QMD_ENTRY = _QMD_DIR / "src" / "qmd.ts"

# EN→CN pattern keyword map for knowledge base search
_PATTERN_CN = {
    "wedge": "楔形",
    "double bottom": "双底",
    "double top": "双顶",
    "trend": "趋势",
    "climax": "高潮",
    "gap": "缺口",
    "head and shoulders": "头肩",
    "triangle": "三角",
    "flag": "旗形",
    "channel": "通道",
    "breakout": "突破",
    "trading range": "交易区间",
    "signal bar": "信号K线",
    "measured move": "测量运动",
    "pullback": "回撤",
    "reversal": "反转",
    "entry": "入场",
    "stop loss": "止损",
    "price action": "价格行为",
}


def _translate_query(query):
    """Translate English pattern keywords to Chinese for BM25 on Chinese knowledge base."""
    cn_parts = []
    q_lower = query.lower()
    # Collect Chinese translations for any matched English keywords
    for en, cn in _PATTERN_CN.items():
        if en in q_lower:
            cn_parts.append(cn)
    # If we found translations, use Chinese-only query (BM25 chokes on mixed EN+CN)
    if cn_parts:
        return " ".join(cn_parts)
    # Pass through if no translations found (might already be Chinese)
    return query


def _candidate_qmd_index_paths(env):
    """Return likely QMD index.sqlite locations in priority order."""
    candidates = []

    if env.get("INDEX_PATH"):
        candidates.append(Path(env["INDEX_PATH"]))

    xdg_cache = env.get("XDG_CACHE_HOME")
    if xdg_cache:
        candidates.append(Path(xdg_cache) / "qmd" / "index.sqlite")

    for key in ("HOME", "USERPROFILE"):
        root = env.get(key)
        if root:
            candidates.append(Path(root) / ".cache" / "qmd" / "index.sqlite")

    candidates.append(Path.home() / ".cache" / "qmd" / "index.sqlite")
    return candidates


def _build_qmd_env():
    """Build subprocess env so QMD can always resolve HOME + index path."""
    env = os.environ.copy()

    # Bun/QMD on Windows can miss HOME in subprocess environments.
    if not env.get("HOME") and env.get("USERPROFILE"):
        env["HOME"] = env["USERPROFILE"]

    # Force INDEX_PATH when we can locate the known sqlite file.
    if not env.get("INDEX_PATH"):
        for candidate in _candidate_qmd_index_paths(env):
            try:
                if candidate.exists():
                    env["INDEX_PATH"] = str(candidate)
                    break
            except OSError:
                continue

    return env


def _run_qmd(*args, timeout=30):
    """Run a QMD CLI command and return stdout."""
    cmd = [str(_BUN), str(_QMD_ENTRY)] + list(args)
    try:
        result = subprocess.run(
            cmd,
            cwd=str(_QMD_DIR),
            env=_build_qmd_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
        )
        if result.returncode != 0:
            print(f"QMD error: {result.stderr.strip()}")
            return None
        return result.stdout
    except subprocess.TimeoutExpired:
        print(f"QMD timeout after {timeout}s")
        return None
    except FileNotFoundError:
        print("QMD not found. Install via: bun install -g github:tobi/qmd")
        return None


def is_available():
    """Check if QMD is installed and has indexed documents."""
    out = _run_qmd("status", timeout=10)
    return out is not None and "Total:" in out


def search(query, collection=None, n=5, method="search", timeout=30):
    """
    Search QMD index. Returns list of dicts with text, source, score.

    method: "search" (BM25), "vsearch" (vector), "query" (hybrid+rerank)
    """
    args = [method, query, "-n", str(n), "--json"]
    if collection:
        args += ["-c", collection]

    out = _run_qmd(*args, timeout=timeout)
    if not out:
        return []

    try:
        results = json.loads(out)
        if isinstance(results, list):
            return results
        if isinstance(results, dict) and "results" in results:
            return results["results"]
        return []
    except json.JSONDecodeError:
        return []


def search_rules(query, n=5):
    """Search the Brooks/方方土 knowledge base for trading rules."""
    translated = _translate_query(query)
    terms = translated.split()

    # Search with first term only to minimize subprocess spawns (each costs ~1.5s on Windows).
    # If multiple terms, use the most specific one (longest).
    best_term = max(terms, key=len) if terms else translated
    results = search(best_term, collection="brooks_knowledge", n=n, method="search")

    # NOTE: vsearch disabled — embeddings incomplete (470 pending), causes 8s timeout per call.
    return results[:n]


def search_notes(query, n=5):
    """Search OCR chart notes for pattern references."""
    return search(query, collection="ocr_notes", n=n, method="search")


def get_document(file_path):
    """Retrieve full document content by QMD path."""
    out = _run_qmd("get", file_path, timeout=10)
    return out


def get_relevant_rules(query, n=5):
    """
    Drop-in replacement for signal_engine.get_relevant_rules().
    Returns list of dicts with 'text', 'source', 'page' keys.
    """
    results = search_rules(query, n=n)
    rules = []
    for r in results:
        title = r.get("title", "")

        # Use snippet directly — fetching full docs via subprocess is too slow
        # (each `qmd get` spawns bun.exe, ~1.5s on Windows)
        doc_text = r.get("snippet", "")

        # Extract source and page from title (format: "Source - Page N")
        source = ""
        page = ""
        if " - Page " in title:
            parts = title.rsplit(" - Page ", 1)
            source = parts[0]
            page = parts[1] if len(parts) > 1 else ""

        rules.append(
            {
                "text": doc_text,
                "source": source,
                "page": page,
                "score": r.get("score", 0),
                "file": r.get("file", ""),
            }
        )
    return rules
