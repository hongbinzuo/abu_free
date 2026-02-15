import argparse
import json

import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from config import DB_CLEAN_DIR, KNOWLEDGE_DB_DIR, TEXT_MODEL_NAME, VISUAL_MODEL_NAME

try:
    import qmd_client

    _QMD_AVAILABLE = qmd_client.is_available()
except Exception:
    _QMD_AVAILABLE = False

_RESOURCES = None


def _is_low_quality_rule_text(text):
    """Filter out noisy snippets (diff hunks, tiny fragments, gibberish-like text)."""
    if not text:
        return True
    t = str(text).strip()
    if len(t) < 24:
        return True

    low = t.lower()
    if (
        low.startswith("@@")
        or " @@ " in low
        or low.startswith("diff --git")
        or "+++ " in low
        or "--- " in low
    ):
        return True

    # Very symbol-heavy snippets are usually parsing artifacts, not trading rules.
    alpha_num = sum(ch.isalnum() for ch in t)
    if alpha_num == 0:
        return True
    symbol_ratio = 1.0 - alpha_num / max(len(t), 1)
    return symbol_ratio > 0.55


def _sanitize_rules(rules):
    """Drop low-quality rules and de-duplicate by source+page+text prefix."""
    clean = []
    seen = set()
    for r in rules or []:
        text = (r or {}).get("text", "")
        if _is_low_quality_rule_text(text):
            continue
        key = (
            (r or {}).get("source", ""),
            str((r or {}).get("page", "")),
            str(text).strip()[:80],
        )
        if key in seen:
            continue
        seen.add(key)
        clean.append(r)
    return clean


def load_resources():
    global _RESOURCES
    if _RESOURCES:
        return _RESOURCES

    print("Loading resources...")
    try:
        vis_index = faiss.read_index(str(DB_CLEAN_DIR / "index.faiss"))
        with open(DB_CLEAN_DIR / "index_meta.json", "r", encoding="utf-8") as f:
            vis_meta = json.load(f)
        vis_model = SentenceTransformer(VISUAL_MODEL_NAME)

        know_index = faiss.read_index(str(KNOWLEDGE_DB_DIR / "knowledge.faiss"))
        with open(KNOWLEDGE_DB_DIR / "knowledge_meta.json", "r", encoding="utf-8") as f:
            know_meta = json.load(f)
        text_model = SentenceTransformer(TEXT_MODEL_NAME)

        _RESOURCES = (vis_model, vis_index, vis_meta, text_model, know_index, know_meta)
    except Exception as e:
        _RESOURCES = None
        raise RuntimeError(f"Failed to load resources: {e}") from e
    return _RESOURCES


def get_visual_matches(image_path, model, index, metadata, k=3):
    print(f"Analyzing visual structure of {image_path}...")
    img = Image.open(image_path)
    vec = model.encode(img)
    vec = np.array([vec]).astype("float32")
    faiss.normalize_L2(vec)

    dists, idxs = index.search(vec, k)

    matches = []
    for i in range(k):
        idx = str(idxs[0][i])
        if idx in metadata:
            matches.append(metadata[idx])
    return matches


def get_relevant_rules(query_text, model, index, metadata, k=3):
    """Search knowledge base. Uses QMD if available, falls back to FAISS."""
    global _QMD_AVAILABLE

    # Re-check once at runtime in case env/path became available after import.
    if not _QMD_AVAILABLE:
        try:
            _QMD_AVAILABLE = qmd_client.is_available()
        except Exception:
            _QMD_AVAILABLE = False

    # Try QMD first (hybrid BM25 + vector + reranking)
    if _QMD_AVAILABLE:
        print(f"Searching knowledge base via QMD: '{query_text}'...")
        rules = qmd_client.get_relevant_rules(query_text, n=k)
        clean_rules = _sanitize_rules(rules)
        if clean_rules:
            return clean_rules

    # Fallback: FAISS text search
    print(f"Searching knowledge base via FAISS: '{query_text}'...")
    vec = model.encode(query_text)
    vec = np.array([vec]).astype("float32")
    faiss.normalize_L2(vec)

    dists, idxs = index.search(vec, k)

    rules = []
    for i in range(k):
        idx = str(idxs[0][i])
        if idx in metadata:
            rules.append(metadata[idx])
    return _sanitize_rules(rules)


def analyze_chart(image_path):
    # 1. Load Everything
    vis_model, vis_index, vis_meta, text_model, know_index, know_meta = load_resources()

    # 2. Find Visual Matches
    matches = get_visual_matches(image_path, vis_model, vis_index, vis_meta)

    keywords = set()
    for m in matches:
        text = m["preview_text"].lower()
        # English keywords
        if "wedge" in text:
            keywords.add("wedge")
        if "double top" in text:
            keywords.add("double top")
        if "double bottom" in text:
            keywords.add("double bottom")
        if "trend" in text:
            keywords.add("trend")
        if "climax" in text:
            keywords.add("climax")
        if "gap" in text:
            keywords.add("gap")
        # Chinese keywords
        raw_text = m["preview_text"]
        if "楔形" in raw_text or "楔" in raw_text:
            keywords.add("wedge")
        if "双顶" in raw_text:
            keywords.add("double top")
        if "双底" in raw_text:
            keywords.add("double bottom")
        if "趋势" in raw_text:
            keywords.add("trend")
        if "高潮" in raw_text:
            keywords.add("climax")
        if "缺口" in raw_text or "跳空" in raw_text:
            keywords.add("gap")
        if "头肩" in raw_text:
            keywords.add("head and shoulders")
        if "三角" in raw_text:
            keywords.add("triangle")
        if "旗形" in raw_text:
            keywords.add("flag")

    # 3. Find Relevant Rules
    rules = []
    if keywords:
        query = " ".join(keywords)
        rules = get_relevant_rules(query, text_model, know_index, know_meta)
    else:
        rules = get_relevant_rules(
            "price action entry", text_model, know_index, know_meta
        )

    rules = _sanitize_rules(rules)

    return {
        "image_path": image_path,
        "patterns": list(keywords),
        "matches": matches,
        "rules": rules,
        "rule_quality_count": len(rules),
    }


def print_signal_context(context):
    image_path = context["image_path"]
    keywords = context["patterns"]
    matches = context["matches"]
    rules = context["rules"]

    print("\n--- 视觉相似图表 (Visual Analogues) ---")
    for i, m in enumerate(matches):
        print(f"匹配 {i + 1}: {m['preview_text'][:100]}...")

    print("\n--- 相关交易规则 (Relevant Trading Rules) ---")
    if not keywords:
        print("笔记中未检测到特定形态关键词。正在搜索通用“价格行为”...")

    for i, r in enumerate(rules):
        print(f"规则 {i + 1} (来源: {r['source']}):\n{r['text'][:150]}...\n")

    # 4. Output for LLM Synthesis
    print("\n" + "=" * 40)
    print("交易计划上下文 (CONTEXT FOR TRADING PLAN)")
    print("=" * 40)
    print(f"实时图表: {image_path}")
    print(
        f"检测到的形态: {', '.join(keywords) if keywords else '一般价格行为 (General Price Action)'}"
    )
    print("\n历史先例:")
    for m in matches:
        print(f"- {m['preview_text']}")
    print("\n策略规则:")
    for r in rules:
        print(f"- {r['text']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str)
    args = parser.parse_args()

    context = analyze_chart(args.image_path)
    print_signal_context(context)
