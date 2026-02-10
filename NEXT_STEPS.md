# Abu Free - Next Steps & Research Notes

**Date:** 2026-02-10
**Session Summary:** Code scan, bug fixes, market scanner run, performance & quality analysis

---

## 1. Bugs Fixed This Session

- **`config.py`** - Changed `DATA_DIR` from relative `Path("data")` to absolute path using `PROJECT_ROOT = Path(__file__).resolve().parent.parent`. This was the root cause of FAISS "file not found" errors when running from `src/`.
- **`search_pattern.py`** - Added missing `META_PATH` definition. Removed duplicate `--top_k` and `--show_vector` argparse entries.
- **`db_manager.py`** - Replaced unused `plan_id_seq` sequence with cleanup `DROP SEQUENCE IF EXISTS`.

---

## 2. Market Scanner Run Results

- 40 coins scanned across rank ranges (Top 10, 100-110, 300-310, 600-610)
- 17 trading plans saved to DuckDB (IDs 65-81)
- Reports generated: `scan_report.pdf`, `scan_report.html`, `scan_report.txt`
- **Issue:** Zero specific patterns detected (wedge, double top, etc.) -- all fell back to generic "price action entry"

---

## 3. Performance Improvements (TODO)

### 3.1 Batch CLIP Encoding
- **Current:** Each coin's chart image is encoded individually via `model.encode(img)` in `signal_engine.py:get_visual_matches()`
- **Fix:** Collect all 40 chart images, encode in one batch call `model.encode([img1, img2, ...])`
- **Impact:** Major speedup on GPU; moderate on CPU

### 3.2 Batch FAISS Search
- **Current:** 40 separate `index.search(vec, k)` calls
- **Fix:** Stack all 40 vectors into one matrix, single `index.search(all_vecs, k)` call
- **Impact:** Significant -- FAISS is optimized for batch queries

### 3.3 Pre-load Resources Before Scan Loop
- **Current:** `load_resources()` called per-coin in `signal_engine.analyze_chart()`. Cached via global `_RESOURCES` but still redundant function calls.
- **Fix:** Call `signal_engine.load_resources()` once at the start of `scan_market()`, pass resources to analysis functions
- **Impact:** Minor but cleaner

### 3.4 Async/Parallel API Calls
- **Current:** Sequential `exchange.fetch_ohlcv()` for each coin (~2-3s per call, 40 coins = 80-120s)
- **Fix:** Use `ccxt.async_support` with `asyncio.gather()` to fetch multiple coins concurrently
- **Impact:** Major -- could reduce API fetch time from ~100s to ~10-15s

### 3.5 Parallel Chart Generation
- **Current:** Sequential `mpf.plot()` calls (~1-2s each, 40 coins = 40-80s)
- **Fix:** Use `multiprocessing.Pool` or `concurrent.futures.ProcessPoolExecutor`
- **Impact:** Moderate -- matplotlib is CPU-bound, parallelism helps

### 3.6 Estimated Total Improvement
- Current: ~2-3 minutes for 40 coins
- After optimization: ~30-45 seconds

---

## 4. Matching Quality Analysis

### 4.1 Current Problems

**Problem A: Visual mismatch between live and historical charts**

| Aspect | Live Charts (scanner) | Historical Charts (Brooks PDF) |
|--------|----------------------|-------------------------------|
| Style | White bg, black/white candles, clean | Scanned PDF, variable quality |
| Axes | Removed (axisoff=True) | Present in PDF images |
| Indicators | EMA(20) overlay | May or may not have overlays |
| Timeframe | 1h crypto | 5-min ES futures |
| Resolution | DPI=100, consistent | Variable from PDF scan |

CLIP compares visual appearance. If live charts look fundamentally different from PDF charts, similarity scores are unreliable.

**Problem B: CLIP is not trained for financial charts**

CLIP ViT-B-32 was trained on natural images (photos, illustrations). It has no understanding of candlestick patterns, support/resistance, or chart structures. It matches based on general visual similarity (shapes, contrast, layout) -- not trading-specific features.

**Problem C: Pattern detection relies on corrupted OCR text**

Current flow: CLIP finds 3 similar charts -> read OCR notes -> substring match for "wedge", "double top", etc. OCR quality is poor (e.g., "MAE TALERE A LHaRS SS PHS DAVIE KARIS6606696"). In the last scan, zero specific patterns were detected across all 40 coins.

**Problem D: No confidence filtering**

All 3 matches returned regardless of similarity score. No threshold to filter bad matches.

### 4.2 Alternatives to CLIP for K-line Chart Recognition

**Option A: Fine-tuned Vision Transformer (ViT) -- RECOMMENDED**
- Take CLIP or a ViT and fine-tune on our own chart dataset
- We already have 1,000+ labeled chart images from the Brooks PDF
- After fine-tuning, the model learns candlestick-specific features instead of generic visual features
- Keeps the same FAISS pipeline, just better embeddings
- Effort: Medium. Requires labeled data + GPU time.

**Option B: YOLO for Pattern Detection**
- Train YOLOv8/v9 to detect specific patterns (wedge, double top, H&S, etc.) directly in chart images
- Answers "what patterns exist?" instead of "find similar charts"
- Fundamentally different approach -- detection vs similarity
- Effort: High. Requires bounding box annotations for each pattern type.

**Option C: Time-Series Encoding (skip images entirely)**
- Convert OHLCV data into image-like representations using Gramian Angular Fields (GAF) or Recurrence Plots
- Use CNN/ViT on these standardized representations
- Eliminates the visual mismatch problem -- both live and historical go through same encoding
- Effort: Medium. Hard to convert Brooks charts back to price data.

**Option D: Clustering-Based Similarity (numerical)**
- Extract numerical features from candlestick sequences (body size ratios, wick ratios, volume)
- Use K-means or DTW (Dynamic Time Warping) to find similar sequences
- No image comparison at all -- pure numerical
- Effort: Low-Medium. But loses visual context from Brooks' annotations.

### 4.3 ML/DL/RL Approaches for Chart Pattern Recognition

Beyond fine-tuning a pretrained model, there are simpler ML/DL approaches:

| Approach | Type | What it does | Effort |
|----------|------|-------------|--------|
| Fine-tune CLIP/ViT | Deep Learning (transfer learning) | Retrain last layers on our charts | Medium |
| Train CNN from scratch | Deep Learning | Custom CNN on chart images | Medium-High |
| Siamese Network | Deep Learning | Learn "same pattern or not" from pairs | Medium |
| Autoencoder | Deep Learning | Learn compressed chart representations | Medium |
| HOG + SVM | Classical ML | Extract shape features, classify | Low |
| DTW on price series | Classical ML | Compare price curves numerically | Low |
| RL for pattern scoring | Reinforcement Learning | Learn which patterns lead to profit | High |

---

## 5. OCR Upgrade Research

### 5.1 Current Problem
Tesseract produces corrupted text for Chinese+English mixed content in the Brooks PDF. Reported accuracy for Chinese: ~20%. This breaks the keyword-based pattern detection entirely.

### 5.2 Recommended Replacement: PaddleOCR 3.0 (Baidu)
- **PP-OCRv5** released July 2025
- Open-source, free, runs locally
- Less than 100M parameters -- lightweight and fast
- Native Chinese + English mixed text in a single model
- Handles complex layouts (tables, charts, formulas)
- Improved accuracy for handwritten and rare Chinese characters
- Competitive with billion-parameter VLMs on benchmarks
- Install: `pip install paddlepaddle paddleocr`

### 5.3 Alternative: DeepSeek-OCR
- Released October 2025, 3B parameter vision-language model
- Open-source, runs locally
- 96%+ accuracy at 10x compression ratio
- Handles CJK (Chinese/Japanese/Korean) well
- Can process millions of pages daily
- Heavier than PaddleOCR but more capable for complex documents
- Better choice if PaddleOCR accuracy is insufficient

### 5.4 Comparison Table

| | Tesseract (current) | PaddleOCR 3.0 | DeepSeek-OCR |
|---|---|---|---|
| Chinese accuracy | ~20% | 95%+ | 96%+ |
| Layout understanding | None | Yes | Yes |
| Mixed CN/EN | Poor | Native | Native |
| Runs locally | Yes | Yes | Yes |
| Cost | Free | Free | Free |
| Model size | Small | <100M params | 3B params |
| Speed | Fast | Fast | Medium |

---

## 6. Validation Tests Needed

Before investing in scaling or new models, run these tests to assess current quality:

### 6.1 Self-Retrieval Test
- Take a Brooks PDF chart from the index, search for it against itself
- Expected: score ~1.0 (exact match)
- If this fails, the index or embedding pipeline is broken

### 6.2 Cross-Style Test
- Generate a live-style chart (mplfinance) for a known pattern
- Search against the Brooks index
- Check: do the top-3 matches look visually similar to a human?

### 6.3 Pattern Detection Accuracy
- Pick 10 charts where you know the pattern (wedge, double top, etc.)
- Run them through `signal_engine.analyze_chart()`
- Check: does the system detect the correct pattern?

### 6.4 OCR Quality Audit
- Sample 20 notes files from `data/notes/`
- Compare OCR output to actual PDF text
- Measure: what % of text is correctly extracted?

---

## 7. Priority Plan (Recommended Order)

| Priority | Task | Why |
|----------|------|-----|
| 1 | Commit bug fixes | Protect current work (instant) |
| 2 | Run validation tests (Section 6) | Know if current approach works before investing more |
| 3 | Replace Tesseract with PaddleOCR | Biggest quality win for least effort |
| 4 | Re-process 1,000 pages with new OCR | Rebuild notes with clean text |
| 5 | Performance improvements (Section 3) | Make scanner faster |
| 6 | Scale to 9,000 pages | Only after OCR is fixed |
| 7 | Evaluate fine-tuning ViT vs CLIP | Improve visual matching |
| 8 | Build web UI | Only after data quality is solid |

---

## 8. References

- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- DeepSeek-OCR: https://deepseek-ocr.io
- CLIP ViT-B-32: https://huggingface.co/sentence-transformers/clip-ViT-B-32
- YOLO for chart patterns: https://arxiv.org (search "YOLO candlestick pattern detection")
- Gramian Angular Fields: https://arxiv.org (search "GAF time series classification")
