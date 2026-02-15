import os
import platform
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# PDF source
PDF_PATH = os.getenv(
    "ABU_PDF_PATH", r"C:\baidunetdiskdownload\阿布图表百科全书8800合并版-原版.pdf"
)

# Knowledge source directory
KNOWLEDGE_SOURCE_DIR = Path(
    os.getenv("KNOWLEDGE_SOURCE_DIR", r"C:\baidunetdiskdownload")
)

# OCR settings (RapidOCR via ONNX Runtime)
OCR_CONFIDENCE_THRESHOLD = float(os.getenv("OCR_CONFIDENCE", "0.5"))

# Font for PDF report
_DEFAULT_FONT = (
    r"C:\Windows\Fonts\msyh.ttc"
    if platform.system() == "Windows"
    else "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
)
FONT_PATH = os.getenv("FONT_PATH", _DEFAULT_FONT)

# CLIP model for visual embeddings
VISUAL_MODEL_NAME = "clip-ViT-B-32"

# Text model for knowledge base
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"

# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
CHARTS_DIR = DATA_DIR / "charts"
CHARTS_SCAN_DIR = DATA_DIR / "charts_scan"
NOTES_DIR = DATA_DIR / "notes"
DB_DIR = DATA_DIR / "db"
DB_CLEAN_DIR = DATA_DIR / "db_clean"
KNOWLEDGE_DB_DIR = DATA_DIR / "knowledge_db"
SCAN_OUTPUT_DIR = DATA_DIR / "scan"

# DuckDB
DUCKDB_PATH = DATA_DIR / "market_data.duckdb"

# PDF conversion
ZOOM_X = 2.0
ZOOM_Y = 2.0
PDF_PAGE_LIMIT = 1000  # Set to None to process all pages

# Trading plan defaults
ACCOUNT_SIZE = float(os.getenv("ACCOUNT_SIZE", "10000"))
DEFAULT_RISK_PCT = float(os.getenv("DEFAULT_RISK_PCT", "0.01"))
MIN_PLAN_SCORE = float(os.getenv("MIN_PLAN_SCORE", "0.3"))
