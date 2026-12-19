"""Every refusal in the README's scope table. Unsupported models raise UnsupportedError
when they are loaded, unsupported inputs and options when predict is called. (Unsupported
objectives and training modes are also part of the matrix in test_parity.py.)"""

import re
from pathlib import Path

import lightgbm
import numpy as np
import pytest
import scipy.sparse

import fastleaves
from models import OBJECTIVES, chain_model, thresholds_model, train
from rows import split_categories, split_thresholds

UnsupportedError = fastleaves.UnsupportedError


def wide_model():
    x = np.random.default_rng(0).normal(size=(2000, 300))
    params = {"verbose": -1, "num_leaves": 63, "min_data_in_leaf": 5}
    model = lightgbm.train(params, lightgbm.Dataset(x, x.sum(axis=1)), 15)
    assert (model.feature_importance() > 0).sum() > 256
    return model


def many_categories_model():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 257, size=(50_000, 1)).astype(float)
    y = rng.normal(size=257)[x[:, 0].astype(int)]  # an unrelated effect per category
    params = {"verbose": -1, "min_data_per_group": 5, "cat_smooth": 1, "max_cat_threshold": 128, "max_bin": 1023}
    model = lightgbm.train(params, lightgbm.Dataset(x, y, categorical_feature=[0]), 5)
    assert len(split_categories(model, 0)) == 256  # one more than supported
    return model


def many_thresholds_model():
    model = thresholds_model("None", 255)
    assert len(split_thresholds(model, 0)) == 255  # one more than supported
    return model


def many_leaves_model():
    """A tree with 32,769 leaves, one more than supported (LightGBM allows up to 131,072)."""
    text = chain_model(32_769)
    lightgbm.Booster(model_str=text)  # LightGBM loads it
    return text


def old_version_model():
    return train("regression", "numeric", "default").model_to_string().replace("version=v4", "version=v3")


MODELS = {
    "more than 256 features used in splits": wide_model,
    "more than 255 categories on one feature": many_categories_model,
    "more than 254 thresholds per feature": many_thresholds_model,
    "more than 32,768 leaves in a tree": many_leaves_model,
    "linear trees": lambda: train("regression", "numeric", "linear trees"),
    "model file version 3": old_version_model,
}


@pytest.mark.parametrize("model", MODELS)
def test_unsupported_model_fails_to_load(model):
    model = MODELS[model]()
    with pytest.raises(UnsupportedError):
        if isinstance(model, str):
            fastleaves.Booster(model_str=model)
        else:
            fastleaves.from_lightgbm(model)


def cross_entropy_lambda_model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 6))
    return lightgbm.train({"verbose": -1, "objective": "cross_entropy_lambda"}, lightgbm.Dataset(x, rng.random(1000)), 5)


def long_sigmoid_model(objective):
    """A model whose sigmoid has 23 digits after the decimal point, one more than supported."""
    text = train(objective, "numeric", "default").model_to_string()
    assert text.count(" sigmoid:1\n") == 1
    text = text.replace(" sigmoid:1\n", " sigmoid:1.23456789012345678901234\n")
    lightgbm.Booster(model_str=text)  # LightGBM loads it
    return fastleaves.Booster(model_str=text)


def objective_line(objective, line):
    """A model of `objective` whose objective line LightGBM 4.x wrote is replaced by `line`, which
    LightGBM loads. `{}` in `line` is the line LightGBM wrote."""
    text = train(objective, "numeric", "default").model_to_string()
    written = re.search("^objective=(.*)$", text, re.M).group(1)
    text = text.replace(f"\nobjective={written}\n", f"\nobjective={line.format(written)}\n")
    lightgbm.Booster(model_str=text)  # LightGBM loads it
    return fastleaves.Booster(model_str=text)


OUTPUTS = {
    "cross_entropy_lambda": lambda: fastleaves.from_lightgbm(cross_entropy_lambda_model()),
    # words LightGBM 4.x does not write could change the output
    **{
        f"{objective}: unknown word on the objective line": lambda o=objective: objective_line(o, "{} foo")
        for objective in OBJECTIVES
    },
    "regression: sqrt twice": lambda: objective_line("sqrt regression", "{} sqrt"),
    "huber: sqrt, which LightGBM writes for other objectives only": lambda: objective_line("huber", "huber sqrt"),
    "binary: num_class": lambda: objective_line("binary", "binary num_class:1 sigmoid:1"),
    # LightGBM computes the output with the objective's num_class: other numbers than its own
    "multiclass: num_class:2 in a model of 3 classes": lambda: objective_line("multiclass", "multiclass num_class:2"),
    "multiclassova: num_class:4 in a model of 3 classes": lambda: objective_line(
        "multiclassova", "multiclassova num_class:4 sigmoid:1"
    ),
    "binary sigmoid with more than 22 digits after the decimal point": lambda: long_sigmoid_model("binary"),
    "multiclassova sigmoid with more than 22 digits after the decimal point": lambda: long_sigmoid_model("multiclassova"),
}


@pytest.mark.parametrize("objective", OUTPUTS)
def test_unsupported_output_needs_raw_score(objective):
    booster = OUTPUTS[objective]()
    x = np.zeros((3, 6))
    with pytest.raises(UnsupportedError):
        booster.predict(x)
    booster.predict(x, raw_score=True)


@pytest.mark.parametrize("objective", ["multiclass", "multiclassova sigmoid:1"])
def test_multiclass_objective_without_num_class(objective):
    """LightGBM refuses such a model file, and so does fastleaves, with a ValueError."""
    text = train(objective.split()[0], "numeric", "default").model_to_string()
    text = re.sub("^objective=.*$", f"objective={objective}", text, flags=re.M)
    with pytest.raises(lightgbm.basic.LightGBMError, match="num_class"):
        lightgbm.Booster(model_str=text)
    with pytest.raises(ValueError, match="without num_class") as error:
        fastleaves.Booster(model_str=text)
    assert type(error.value) is ValueError


# options of LightGBM's predict that fastleaves does not support (num_threads under another name too)
OPTIONS = {"pred_contrib": True, "pred_early_stop": True, "predict_disable_shape_check": True, "n_jobs": 2}


@pytest.mark.parametrize("option", OPTIONS)
def test_unsupported_option(option):
    model = train("binary", "numeric", "default")
    options = {option: OPTIONS[option]}
    model.predict(np.zeros((3, 6)), **options)  # LightGBM takes it
    sklearn = lightgbm.LGBMClassifier(n_estimators=2, verbose=-1).fit(np.eye(6), [0, 1] * 3)
    for method in [
        fastleaves.from_lightgbm(model).predict,
        fastleaves.from_sklearn(sklearn).predict,
        fastleaves.from_sklearn(sklearn).predict_proba,
    ]:
        with pytest.raises(UnsupportedError, match=f"not supported: .*{option}"):
            method(np.zeros((3, 6)), **options)


BAD_INPUTS = {
    # input: the error LightGBM raises too (LightGBMError for column counts, which fastleaves
    # raises as ValueError), or UnsupportedError
    "sparse matrix of integers": (scipy.sparse.csr_matrix(np.ones((3, 6), dtype=int)), TypeError),
    # LightGBM reads each column of a CSC matrix in order of its row indices
    "CSC matrix with unsorted indices": (
        scipy.sparse.csc_matrix(([1.0, 2.0], [2, 0], [0, 2, 2, 2, 2, 2, 2]), shape=(3, 6)),
        UnsupportedError,
    ),
    "sparse matrix with too few columns": (scipy.sparse.csr_matrix(np.ones((3, 5))), ValueError),
    "1D array": (np.zeros(6), ValueError),
    # LightGBM reads CSV, TSV and LibSVM files
    "file path": ("data.csv", UnsupportedError),
    "pathlib.Path": (Path("data.csv"), UnsupportedError),
    "too few columns": (np.zeros((3, 5)), ValueError),
    "too many columns": (np.zeros((3, 7)), ValueError),
}


@pytest.mark.parametrize("data", BAD_INPUTS)
def test_bad_input(data):
    booster = fastleaves.from_lightgbm(train("regression", "numeric", "default"))
    x, error = BAD_INPUTS[data]
    with pytest.raises(error):
        booster.predict(x)


@pytest.mark.parametrize("library", ["pyarrow", "polars"])
def test_other_dataframe_libraries(library):
    """LightGBM reads pyarrow tables and other DataFrame libraries; fastleaves only pandas. (Runs
    where the library is installed: neither is a test dependency.)"""
    lib = pytest.importorskip(library)
    columns = {f"f{i}": [0.0, 1.0, 2.0] for i in range(6)}
    data = lib.table(columns) if library == "pyarrow" else lib.DataFrame(columns)
    model = train("regression", "numeric", "default")
    with pytest.raises(UnsupportedError):
        fastleaves.from_lightgbm(model).predict(data)
