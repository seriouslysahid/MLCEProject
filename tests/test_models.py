"""Tests for model pipeline construction."""

from nids import models


def test_every_model_builds_a_pipeline() -> None:
    for name in models.MODEL_NAMES:
        pipeline = models.make_pipeline(name, seed=7)
        assert 'model' in pipeline.named_steps


def test_forest_skips_scaling() -> None:
    pipeline = models.make_pipeline('forest', seed=7)
    assert 'scale' not in pipeline.named_steps


def test_pca_pipeline_has_reduction() -> None:
    pipeline = models.make_pipeline('pca_logistic', seed=7)
    assert 'pca' in pipeline.named_steps
