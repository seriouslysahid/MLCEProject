"""Model pipelines that stay fast on two million rows."""

from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nids.config import RANDOM_SEED

EPOCHS = 15
TOLERANCE = 0.01
MEAN = 'mean'
LOG_LOSS = 'log_loss'
HINGE = 'hinge'
PCA_POWER = 2
COMPONENTS = 20
TREES = 20
SAMPLE_SHARE = 0.2
IMPUTE = 'impute'
SCALE = 'scale'
MODEL = 'model'
BALANCED = 'balanced'
MODEL_NAMES = ('dummy', 'logistic', 'sgd', 'pca_logistic', 'forest')
FOLD_MODELS = ('logistic', 'sgd')


def make_pipeline(name: str, seed: int = RANDOM_SEED) -> Pipeline:
    """Build a fresh pipeline for one model name."""
    builders = {
        'dummy': _dummy,
        'logistic': _logistic,
        'sgd': _sgd,
        'pca_logistic': _pca_logistic,
        'forest': _forest,
    }
    return builders[name](seed)


def _dummy(seed: int) -> Pipeline:
    return Pipeline([
        (MODEL, DummyClassifier(strategy='stratified', random_state=seed)),
    ])


def _logistic(seed: int) -> Pipeline:
    return Pipeline([
        (IMPUTE, SimpleImputer(strategy=MEAN)),
        (SCALE, StandardScaler()),
        (MODEL, _linear(LOG_LOSS, seed)),
    ])


def _sgd(seed: int) -> Pipeline:
    return Pipeline([
        (IMPUTE, SimpleImputer(strategy=MEAN)),
        (SCALE, StandardScaler()),
        (MODEL, _linear(HINGE, seed)),
    ])


def _pca_logistic(seed: int) -> Pipeline:
    return Pipeline([
        (IMPUTE, SimpleImputer(strategy=MEAN)),
        (SCALE, StandardScaler()),
        ('pca', PCA(
            n_components=COMPONENTS,
            svd_solver='randomized',
            iterated_power=PCA_POWER,
            random_state=seed,
        )),
        (MODEL, _linear(LOG_LOSS, seed)),
    ])


def _forest(seed: int) -> Pipeline:
    return Pipeline([
        (IMPUTE, SimpleImputer(strategy=MEAN)),
        (MODEL, RandomForestClassifier(
            n_estimators=TREES,
            max_samples=SAMPLE_SHARE,
            class_weight=BALANCED,
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def _linear(loss: str, seed: int) -> SGDClassifier:
    return SGDClassifier(
        loss=loss,
        max_iter=EPOCHS,
        tol=TOLERANCE,
        class_weight=BALANCED,
        random_state=seed,
    )
