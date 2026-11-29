"""Bit parity with LightGBM over a matrix of models and predict options. Every combination
is one test. It either predicts exactly what LightGBM predicts, or fastleaves refuses it
with UnsupportedError, as the README's scope table says.

The models come from two sources (see models.py):

- trained: objective × dataset × training settings, predicting on unseen rows plus edge
  values: NaN, ±inf, ±0, values around LightGBM's zero threshold, categories out of range,
  and every split threshold of the model together with its neighboring doubles.
- random: model files with random trees (random_model), written directly instead of trained,
  so they have tree shapes, thresholds, category sets and leaf values that training rarely
  produces. LightGBM loads the same file. They predict on 5,000 rows, most values edge
  values of their feature, and also with a random iteration range drawn from the seed.
"""

import itertools

import lightgbm
import numpy as np
import pytest

import fastleaves
from models import DATASETS, N_RANDOM_MODELS, OBJECTIVES, TRAINING, input_rows, random_case, train
from rows import assert_bit_identical

PREDICT = {
    "default": {},
    "raw_score": {"raw_score": True},
    "first 5 iterations": {"num_iteration": 5},
    "iterations 3 to 9": {"start_iteration": 3, "num_iteration": 7},
    "start after the end": {"start_iteration": 100},
    "1 thread": {"num_threads": 1},
    "pred_leaf": {"pred_leaf": True},
    "pred_leaf, iterations 3 to 9": {"pred_leaf": True, "start_iteration": 3, "num_iteration": 7},
}
RANDOM_RANGE = {"random iterations": {}, "pred_leaf, random iterations": {"pred_leaf": True}}

TRAINED = {f"{o}/{d}/{t}": (o, d, t) for o, d, t in itertools.product(OBJECTIVES, DATASETS, TRAINING)}
RANDOM = {f"random {seed}": seed for seed in range(N_RANDOM_MODELS)}
CASES = [*itertools.product(TRAINED, PREDICT), *itertools.product(RANDOM, {**PREDICT, **RANDOM_RANGE})]


def why_unsupported(model, options):
    """Why fastleaves must refuse a case (README scope table), or None if it must match.
    Random models stay within the scope table, so they must always match."""
    if model in TRAINED and TRAINED[model][2] == "linear trees":
        return "linear trees"
    return None


def load(model, predict):
    """The LightGBM model, fastleaves' copy of it, the rows to predict on and the options."""
    if model in TRAINED:
        objective, dataset, training = TRAINED[model]
        try:
            booster = train(objective, dataset, training)
        except lightgbm.basic.LightGBMError as e:
            pytest.skip(f"LightGBM cannot train this: {e}")
        return booster, lambda: fastleaves.from_lightgbm(booster), input_rows(dataset, booster), PREDICT[predict]
    text, booster, x, (start, count) = random_case(RANDOM[model])
    options = {**PREDICT, **RANDOM_RANGE}[predict]
    if predict in RANDOM_RANGE:
        options = {**options, "start_iteration": start, "num_iteration": count}
    return booster, lambda: fastleaves.Booster(model_str=text), np.copy(x), options


@pytest.mark.parametrize("model,predict", CASES, ids=[f"{model}-{predict}" for model, predict in CASES])
def test_parity(model, predict):
    lightgbm_model, fastleaves_model, x, options = load(model, predict)
    if why_unsupported(model, options):
        with pytest.raises(fastleaves.UnsupportedError):
            fastleaves_model().predict(x, **options)
    else:
        assert_bit_identical(fastleaves_model().predict(x, **options), lightgbm_model.predict(x, **options))
