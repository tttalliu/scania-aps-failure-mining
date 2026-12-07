# NOTE: starter version taken verbatim from PROJECT_CONTEXT.md (section 5.1), added by Saniya (Member A)
# so the repo is ready to start. This file belongs to Asylai (Member B, task T6); she may change it freely.
# Interface changes should be announced to Saniya because her notebooks import it.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / 'data' / 'raw'
DATA_PROCESSED = ROOT / 'data' / 'processed'
TRAIN_RAW = DATA_RAW / 'aps_failure_training_set.csv'
TEST_RAW = DATA_RAW / 'aps_failure_test_set.csv'
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
MODELS = ROOT / 'models'
for path in (DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES, MODELS):
    path.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TARGET = 'is_aps_failure'
META = ['row_id', 'group_id']
VALIDATION_SIZE = 0.20
FP_COST, FN_COST = 10, 500
N_JOBS = 2
