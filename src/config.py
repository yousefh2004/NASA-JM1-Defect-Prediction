
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "jm1.arff"
SPLIT_DIR = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = ROOT / "models"

SEED = 42
TEST_SIZE = 0.20     
CV_FOLDS = 5          







COST_FN = 10.0
COST_FP = 1.0

TARGET = "defects"          


LINE_COUNTS = ["loc", "lOCode", "lOComment", "lOBlank", "locCodeAndComment"]

MCCABE = ["v(g)", "ev(g)", "iv(g)", "branchCount"]

HALSTEAD_BASE = ["uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd"]
HALSTEAD_DERIVED = ["n", "v", "l", "d", "i", "e", "b", "t"]

METRICS = LINE_COUNTS + MCCABE + HALSTEAD_BASE + HALSTEAD_DERIVED   # 21 original


HIDDEN_MISSING_COLS = HALSTEAD_BASE + HALSTEAD_DERIVED + \
    ["lOCode", "lOComment", "lOBlank", "locCodeAndComment"]


MISSING_FLAG = "halstead_missing"

FEATURES = METRICS + [MISSING_FLAG]                                 

for _d in (SPLIT_DIR, FIGURES, TABLES, MODELS):
    _d.mkdir(parents=True, exist_ok=True)
