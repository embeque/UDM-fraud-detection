"""Tests for the modelling frame, split and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, evaluate, pipeline
from src.features import HISTORY_FEATURES, compute_time_features


@pytest.fixture(scope="module")
def model_frame(generated: pd.DataFrame) -> pd.DataFrame:
    """Build the full modelling frame once for this test module."""
    return pipeline.build_model_frame(generated)


@pytest.fixture(scope="module")
def split_frames(
    model_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the seeded 60/20/20 train/validation/test split."""
    return pipeline.split_model_frame(model_frame, seed=config.SEED)


def test_build_model_frame_adds_history_and_excludes_forbidden() -> None:
    """The model frame has all features and no IDs or labels as inputs."""
    raw_without_labels = pd.read_csv(
        config.DATA_GENERATED_DIR / "transactions.csv",
        parse_dates=["timestamp"],
    ).drop(columns=["is_fraud", "fraud_pattern"])
    frame = pipeline.build_model_frame(raw_without_labels)

    for column in HISTORY_FEATURES:
        assert column in frame.columns
    assert isinstance(frame["is_new_device"].dtype, np.dtype)
    assert pd.api.types.is_float_dtype(frame["is_new_device"])
    assert pd.api.types.is_float_dtype(frame["is_new_receiver"])

    assert set(pipeline.MODEL_INPUT_COLUMNS).isdisjoint(
        pipeline.FORBIDDEN_MODEL_COLUMNS
    )
    assert "timestamp" in pipeline.MODEL_INPUT_COLUMNS
    feature_frame = frame[pipeline.MODEL_INPUT_COLUMNS]
    assert list(feature_frame.columns) == pipeline.MODEL_INPUT_COLUMNS
    for column in pipeline.FORBIDDEN_MODEL_COLUMNS:
        assert column not in feature_frame.columns


def test_build_model_frame_ignores_labels_and_requires_raw_columns() -> None:
    """Flipping labels does not change any model input feature."""
    raw = pd.read_csv(
        config.DATA_GENERATED_DIR / "transactions.csv",
        parse_dates=["timestamp"],
    )
    base = pipeline.build_model_frame(raw)[pipeline.MODEL_INPUT_COLUMNS]

    flipped = raw.copy()
    flipped["is_fraud"] = ~flipped["is_fraud"]
    flipped["fraud_pattern"] = "changed_label"
    flipped_frame = pipeline.build_model_frame(flipped)[pipeline.MODEL_INPUT_COLUMNS]
    pd.testing.assert_frame_equal(base, flipped_frame)

    no_labels = raw.drop(columns=["is_fraud", "fraud_pattern"])
    no_label_frame = pipeline.build_model_frame(no_labels)[
        pipeline.MODEL_INPUT_COLUMNS
    ]
    pd.testing.assert_frame_equal(base, no_label_frame)

    bad = raw.drop(columns=["amount"])
    with pytest.raises(ValueError, match="amount"):
        pipeline.build_model_frame(bad)


def test_split_sizes_stratification_and_reproducibility(
    model_frame: pd.DataFrame,
    split_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """The split is 60/20/20, stratified, disjoint and reproducible."""
    train_frame, validation_frame, test_frame = split_frames
    assert len(train_frame) == 18_000
    assert len(validation_frame) == 6_000
    assert len(test_frame) == 6_000
    assert int(train_frame["is_fraud"].sum()) == 360
    assert int(validation_frame["is_fraud"].sum()) == 120
    assert int(test_frame["is_fraud"].sum()) == 120

    index_sets = [
        set(train_frame.index),
        set(validation_frame.index),
        set(test_frame.index),
    ]
    assert index_sets[0].isdisjoint(index_sets[1])
    assert index_sets[0].isdisjoint(index_sets[2])
    assert index_sets[1].isdisjoint(index_sets[2])
    assert set().union(*index_sets) == set(model_frame.index)

    repeated = pipeline.split_model_frame(model_frame, seed=config.SEED)
    for original, again in zip(split_frames, repeated):
        pd.testing.assert_frame_equal(original, again)

    other_seed = pipeline.split_model_frame(model_frame, seed=config.SEED + 1)
    assert not set(other_seed[0].index) == index_sets[0]


def test_split_features_target_returns_exact_columns(
    split_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Feature frames exclude identifiers/labels and target is integer 0/1."""
    train_frame, _, _ = split_frames
    features, target = pipeline.split_features_target(train_frame)
    assert list(features.columns) == pipeline.MODEL_INPUT_COLUMNS
    assert set(pipeline.FORBIDDEN_MODEL_COLUMNS).isdisjoint(features.columns)
    assert str(target.dtype) == "int64"
    assert set(target.unique()) == {0, 1}
    assert len(features) == len(target) == len(train_frame)


def test_preprocessor_is_numeric_clean_and_fitted_on_training_only(
    split_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """ColumnTransformer output is numeric, without forbidden columns or NaNs."""
    train_frame, validation_frame, _ = split_frames
    train_features, train_target = pipeline.split_features_target(train_frame)
    validation_features, _ = pipeline.split_features_target(validation_frame)

    preprocessor = pipeline.make_preprocessor()
    transformed_train = preprocessor.fit_transform(train_features, train_target)
    transformed_validation = preprocessor.transform(validation_features)

    assert transformed_train.dtype == np.float64
    assert transformed_validation.dtype == np.float64
    assert np.isfinite(transformed_train).all()
    assert np.isfinite(transformed_validation).all()
    names = list(preprocessor.get_feature_names_out())
    assert len(names) == transformed_train.shape[1]
    for forbidden in pipeline.FORBIDDEN_MODEL_COLUMNS | {"timestamp"}:
        assert forbidden not in names

    # Time features are the first four columns and equal the direct transformer.
    expected_time = compute_time_features(validation_features).astype(float)
    np.testing.assert_allclose(
        transformed_validation[:, :4],
        expected_time.to_numpy(),
    )

    # Numeric imputation statistics come from the training split only.
    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    imputer_statistics = numeric_pipeline.named_steps["imputer"].statistics_
    expected_medians = (
        train_features[pipeline.NUMERIC_FEATURE_COLUMNS].median().to_numpy()
    )
    np.testing.assert_allclose(imputer_statistics, expected_medians)


def test_supervised_estimators_and_param_grids_match() -> None:
    """Each model gets its requested class_weight and valid grid keys."""
    for model_name in config.SUPERVISED_MODELS:
        for class_weight in config.CLASS_WEIGHT_OPTIONS:
            estimator = pipeline.make_supervised_estimator(model_name, class_weight)
            assert estimator.get_params()["class_weight"] == class_weight
            grid = pipeline.get_param_grid(model_name)
            assert grid
            for key, values in grid.items():
                assert key.startswith("model__")
                parameter_name = key.split("__", 1)[1]
                assert parameter_name in estimator.get_params()
                assert len(values) >= 1


def test_logistic_regression_pipeline_fits_and_scores(
    split_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """A fitted supervised pipeline scores validation rows as probabilities."""
    train_frame, validation_frame, _ = split_frames
    train_features, train_target = pipeline.split_features_target(train_frame)
    validation_features, validation_target = pipeline.split_features_target(
        validation_frame
    )
    estimator = pipeline.make_supervised_estimator("Logistic Regression", "balanced")
    model_pipeline = pipeline.make_model_pipeline(estimator)
    model_pipeline.fit(train_features, train_target)

    scores = evaluate.positive_class_scores(model_pipeline, validation_features)
    assert scores.shape == (len(validation_features),)
    assert np.isfinite(scores).all()
    assert (scores >= 0.0).all()
    assert (scores <= 1.0).all()
    metrics = evaluate.binary_metrics(
        validation_target, scores, config.DEFAULT_THRESHOLD
    )
    assert metrics["tp"] + metrics["fn"] == int(validation_target.sum())


def test_isolation_forest_uses_no_labels_and_negated_score_samples(
    split_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Isolation Forest fits without y and returns -score_samples."""
    train_frame, validation_frame, _ = split_frames
    train_features, _ = pipeline.split_features_target(train_frame)
    validation_features, _ = pipeline.split_features_target(validation_frame)

    isolation_pipeline = pipeline.make_isolation_forest_pipeline()
    isolation_pipeline.fit(train_features.iloc[:2_000])

    scores = evaluate.positive_class_scores(isolation_pipeline, validation_features)
    preprocessor = isolation_pipeline.named_steps["preprocess"]
    model = isolation_pipeline.named_steps["model"]
    expected = -model.score_samples(preprocessor.transform(validation_features))
    np.testing.assert_allclose(scores, expected)
    assert np.isfinite(scores).all()
