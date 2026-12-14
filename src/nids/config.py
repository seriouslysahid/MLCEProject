"""Project wide constants shared by the pipeline."""

from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.3
VALID_SIZE = 0.15
TARGET_COLUMN = 'Label'
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results'
RUNS_DIR = RESULTS_DIR / 'runs'
METRICS_DIR = RESULTS_DIR / 'metrics'
PREDICTIONS_DIR = RESULTS_DIR / 'predictions'
FIGURES_DIR = PROJECT_ROOT / 'figures'
