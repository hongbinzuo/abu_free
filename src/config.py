import os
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

# Tesseract OCR
TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Font for PDF report
FONT_PATH = os.getenv("FONT_PATH", r"C:\Windows\Fonts\msyh.ttc")

# CLIP model for visual embeddings
VISUAL_MODEL_NAME = "clip-ViT-B-32"

# Text model for knowledge base
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"

# Data directories
DATA_DIR = Path("data")
IMAGE_DIR = DATA_DIR / "images"
CHARTS_DIR = DATA_DIR / "charts"
CHARTS_SCAN_DIR = DATA_DIR / "charts_scan"
NOTES_DIR = DATA_DIR / "notes"
DB_DIR = DATA_DIR / "db"
DB_CLEAN_DIR = DATA_DIR / "db_clean"
KNOWLEDGE_DB_DIR = DATA_DIR / "knowledge_db"

# DuckDB
DUCKDB_PATH = DATA_DIR / "market_data.duckdb"

# PDF conversion
ZOOM_X = 2.0
ZOOM_Y = 2.0
PDF_PAGE_LIMIT = 1000  # Set to None to process all pages
