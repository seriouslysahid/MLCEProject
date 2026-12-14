"""Project wide constants shared by the pipeline."""

from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.3
VALID_SIZE = 0.15
MAX_ITERATIONS = 200
TARGET_COLUMN = 'Label'
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results'
FIGURES_DIR = PROJECT_ROOT / 'figures'
