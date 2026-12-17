from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT

DATA_DIR = PROJECT_ROOT / "03_data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "04_outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
FORECASTS_DIR = OUTPUT_DIR / "forecasts"
MODELS_DIR = OUTPUT_DIR / "models"
DIAGNOSTICS_DIR = OUTPUT_DIR / "diagnostics"

NOTEBOOK_DIR = PROJECT_ROOT / "01_notebook_lab" / "notebooks"
SECTIONS_DIR = PROJECT_ROOT / "01_notebook_lab" / "sections"
REPORT_DIR = PROJECT_ROOT / "05_reports" / "notebook_version"
DOCS_DIR = PROJECT_ROOT / "07_docs"

RAW_MATCHES_PATH = RAW_DIR / "atp_results.csv"
CLEAN_MATCHES_PATH = PROCESSED_DIR / "matches_clean.csv"
MODEL_MATCHES_PATH = PROCESSED_DIR / "matches_model.csv"
FORECASTS_PATH = FORECASTS_DIR / "forecasts_prior_only.csv"


def ensure_project_dirs() -> None:
    for path in [
        RAW_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        FORECASTS_DIR,
        MODELS_DIR,
        DIAGNOSTICS_DIR,
        NOTEBOOK_DIR,
        SECTIONS_DIR,
        REPORT_DIR,
        DOCS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
