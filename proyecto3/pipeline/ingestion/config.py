from pipeline.paths import (
    ROOT,
    DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR as BASE_REPORTS_DIR,
)

REPORTS_DIR = BASE_REPORTS_DIR / "data01"

DATA_CANDIDATES = ["Rest-Mex_2025_train.csv", "restmex.csv"]
EXPECTED_COLUMNS = ["Title", "Review", "Polarity", "Town", "Region", "Type"]
VALID_TYPES = {"Hotel", "Restaurant", "Attractive"}
VALID_POLARITY = {1, 2, 3, 4, 5}
MOJIBAKE_RE = r"\S*[ÃÂ]\S*|\S*;[a-z]\S*"

# Referencias del dataset según Readme oficial
README_REFERENCE = {
    "total_rows": 208051,
    "num_towns": 40,
    "num_regions": 19,
    "polarity": {1: 5441, 2: 5496, 3: 15519, 4: 45034, 5: 136561},
    "type": {"Hotel": 51410, "Restaurant": 86720, "Attractive": 69921},
    "unique_reviews_approx": 207841,
}

__all__ = [
    "ROOT",
    "DATA_DIR",
    "ARTIFACTS_DIR",
    "REPORTS_DIR",
    "DATA_CANDIDATES",
    "EXPECTED_COLUMNS",
    "VALID_TYPES",
    "VALID_POLARITY",
    "MOJIBAKE_RE",
    "README_REFERENCE",
]
