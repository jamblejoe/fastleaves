"""Input handling: every input form gives LightGBM's result for the same input."""

import functools
import itertools
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import lightgbm
import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from hypothesis import given, settings
from hypothesis import strategies as st

import fastleaves
from models import (
    DATASETS,
    OBJECTIVES,
    chain_model,
    complete_model,
    continued_model,
    features,
    input_rows,
    labels,
    thresholds_model,
    train,
)
from rows import assert_bit_identical, edge_rows, edge_values, split_categories, split_kinds, split_thresholds, splits

MODEL = "poisson", "with NaN", "default"
PRED_LEAF = pytest.mark.parametrize("pred_leaf", [False, True], ids=["predictions", "pred_leaf"])


def check(model, data, **options):
    """fastleaves predicts on `data` exactly what LightGBM predicts."""
    expected = model.predict(data, **options)
    assert_bit_identical(fastleaves.from_lightgbm(model).predict(data, **options), expected)


def check_error(model, data, **options):
    """fastleaves raises on `data` the error LightGBM raises, with its message."""
    with pytest.raises(Exception) as expected:
        model.predict(data, **options)
    with pytest.raises(type(expected.value), match=f"^{re.escape(str(expected.value))}$"):
        fastleaves.from_lightgbm(model).predict(data, **options)


def rows(n, dataset="with NaN"):
    return features(np.random.default_rng(2), n, DATASETS[dataset])


@PRED_LEAF
@pytest.mark.parametrize("n", [1, 15, 16, 17, 63, 64, 65, 4095, 4096, 4097, 20_000])
def test_batch_sizes(n, pred_leaf):
    check(train(*MODEL), rows(n), pred_leaf=pred_leaf)


@PRED_LEAF
@pytest.mark.parametrize("n", [1, 17, 4095, 4096, 4097, 20_000])
def test_batch_sizes_100_features(n, pred_leaf):
    check(train("poisson", "100 features", "deep trees"), rows(n, "100 features"), pred_leaf=pred_leaf)


def test_unused_features_do_not_count():
    """A model with 1,000 features that splits on only a few of them (limit: 256 used)."""
    x = np.random.default_rng(0).normal(size=(500, 1000))
    model = lightgbm.train({"verbose": -1}, lightgbm.Dataset(x, x[:, 990:].sum(axis=1)), 5)
    assert (model.feature_importance() > 0).sum() <= 256
    check(model, np.random.default_rng(1).normal(size=(5000, 1000)))


SPARSE_FORMATS = {
    # CSR and CSC LightGBM reads directly, others after converting them to CSR
    "csr_matrix": scipy.sparse.csr_matrix,
    "csc_matrix": scipy.sparse.csc_matrix,
    "coo_matrix": scipy.sparse.coo_matrix,
    "csr_array": scipy.sparse.csr_array,
    "float32 csr_matrix": lambda x: scipy.sparse.csr_matrix(x, dtype=np.float32),
}


@PRED_LEAF
@pytest.mark.parametrize("form", SPARSE_FORMATS)
@pytest.mark.parametrize("dataset", ["categorical", "zero as missing"])
def test_sparse_input(dataset, form, pred_leaf):
    """Unseen rows with half their values zero (not stored) and edge rows (NaN, ±inf,
    thresholds, categories, ... stored). LightGBM reads stored values within ±1e-35 as 0 from
    dense and CSC inputs, but not from CSR inputs; missing type Zero counts them as missing in both."""
    model = train("poisson", dataset, "default")
    x = input_rows(dataset, model)
    x[:1000][np.random.default_rng(3).random((1000, x.shape[1])) < 0.5] = 0.0
    check(model, SPARSE_FORMATS[form](x), pred_leaf=pred_leaf)


def test_sparse_input_with_stored_zeros():
    model = train(*MODEL)
    x = scipy.sparse.csr_matrix(rows(1000))
    x.data[::3], x.data[1::3] = 0.0, -0.0
    x.data[2::9] = float(np.float32(1e-35))  # read as 0
    check(model, x)
    check(model, x.astype(np.float32))


@PRED_LEAF
@pytest.mark.parametrize("chunk_rows,n", [(1, 100), (3, 1000), (4096, 20_000), (5000, 20_000)])
def test_sparse_input_in_chunks(chunk_rows, n, pred_leaf, monkeypatch):
    """Sparse inputs are predicted a chunk of rows at a time; chunks of more than 4,096 rows
    are split among threads."""
    monkeypatch.setattr(fastleaves._booster, "_SPARSE_CHUNK", 6 * chunk_rows)
    x = rows(n)
    x[x > 0.5] = 0.0
    check(train(*MODEL), scipy.sparse.csr_matrix(x), pred_leaf=pred_leaf)


def with_duplicates(m):
    """`m` (CSR or CSC) with each stored value stored twice, next to a large value: the large one
    first in CSR, where LightGBM keeps a row's later value, and second in CSC, where it keeps the
    first. So LightGBM predicts what it predicts for `m`."""
    junk = np.random.default_rng(5).normal(size=len(m.data)) * 1000
    data = np.empty(2 * len(m.data))
    data[0::2], data[1::2] = (m.data, junk) if m.format == "csc" else (junk, m.data)
    dup = type(m)((data, np.repeat(m.indices, 2), m.indptr * 2), shape=m.shape)
    assert not dup.has_canonical_format
    return dup


@PRED_LEAF
@pytest.mark.parametrize("form", [scipy.sparse.csr_matrix, scipy.sparse.csc_matrix], ids=["csr", "csc"])
def test_sparse_input_with_duplicates(form, pred_leaf):
    """Duplicate entries, which scipy's toarray would add up, are read as LightGBM reads them."""
    model = train(*MODEL)
    x = rows(1000)
    dup = with_duplicates(form(x))
    check(model, dup, pred_leaf=pred_leaf)
    assert_bit_identical(fastleaves.from_lightgbm(model).predict(dup), model.predict(x))


def test_sparse_input_csr_with_unsorted_indices():
    m = scipy.sparse.csr_matrix(rows(1000))
    for r in range(m.shape[0]):  # reverse each row's entries
        a, b = m.indptr[r], m.indptr[r + 1]
        m.indices[a:b], m.data[a:b] = m.indices[a:b][::-1].copy(), m.data[a:b][::-1].copy()
    m.has_sorted_indices = False
    check(train(*MODEL), m)


@pytest.mark.parametrize("form", [scipy.sparse.csr_matrix, scipy.sparse.csc_matrix], ids=["csr", "csc"])
def test_sparse_input_with_int64_indices(form):
    m = form(rows(1000))
    m.indptr, m.indices = m.indptr.astype(np.int64), m.indices.astype(np.int64)
    check(train(*MODEL), m)


@pytest.mark.parametrize("form", [scipy.sparse.csr_matrix, scipy.sparse.csc_matrix], ids=["csr", "csc"])
def test_sparse_input_is_not_copied(form, monkeypatch):
    """CSR and CSC matrices are read as they are, as LightGBM reads them: not converted to
    another format or to a dense array."""
    m = form(rows(5000))
    fast = fastleaves.from_lightgbm(train(*MODEL))
    expected = fast.predict(m.toarray())

    def refuse(*args, **kwargs):
        raise AssertionError("converted")

    for method in ["tocsr", "tocsc", "tocoo", "toarray", "todense", "astype", "copy"]:
        monkeypatch.setattr(form, method, refuse)
    assert_bit_identical(fast.predict(m), expected)


def test_sparse_input_without_rows():
    check(train(*MODEL), scipy.sparse.csr_matrix(rows(0)))


@pytest.mark.parametrize("objective", ["poisson", "multiclass"])
def test_no_rows(objective):
    """A multiclass model too returns no rows as a 1D array, as LightGBM does."""
    model = train(objective, "with NaN", "default")
    check(model, rows(0))
    check(model, rows(0), raw_score=True)
    # LightGBM fails here (ZeroDivisionError when it reshapes); fastleaves returns no rows
    leaves = fastleaves.from_lightgbm(model).predict(rows(0), pred_leaf=True)
    assert_bit_identical(leaves, np.zeros((0, model.num_trees()), dtype=np.int32))


def read_only(x):
    x = x.copy()
    x.flags.writeable = False
    return x


def unaligned(x):
    """`x` in memory that is not 8-byte aligned."""
    y = np.empty(x.nbytes + 1, dtype=np.uint8)[1:].view(np.float64).reshape(x.shape)
    y[...] = x
    assert not y.flags.aligned
    return y


INPUT_FORMS = {
    "float64": lambda x: x,
    "float32": lambda x: x.astype(np.float32),
    "Fortran order": lambda x: np.asfortranarray(x),
    "every second row": lambda x: np.repeat(x, 2, axis=0)[::2],
    "read-only": read_only,
    "unaligned": unaligned,
    "list of lists": lambda x: x.tolist(),
    "int64 (LightGBM reads it as float32)": lambda x: (x * 1e7).astype(np.int64),
    "int32": lambda x: x.astype(np.int32),
    "bool": lambda x: x > 0,
    "DataFrame": lambda x: pd.DataFrame(x),
    "DataFrame of float32 and int16": lambda x: pd.DataFrame(x).astype({0: np.float32, 4: np.int16}),
    "DataFrame of nullable Float64 with NA": lambda x: pd.DataFrame(x).astype("Float64").mask(x > 1),
    "DataFrame of nullable Int64 with NA": lambda x: pd.DataFrame(x * 10).round().astype("Int64").mask(x > 1),
    "DataFrame of nullable boolean": lambda x: pd.DataFrame(x > 0).astype("boolean"),
}


BAD_DATAFRAMES = {
    "no rows": lambda x: pd.DataFrame(x[:0]),
    "object column of floats": lambda x: pd.DataFrame(x).astype({2: object}),
    "column of strings": lambda x: pd.DataFrame(x).astype({2: str}),
    "string column": lambda x: pd.DataFrame(x).astype({2: "string"}),
    "datetime column": lambda x: pd.DataFrame(x).assign(**{"2": pd.Timestamp(0)}),
    "timedelta column": lambda x: pd.DataFrame(x).astype({2: "timedelta64[ns]"}),
}


@pytest.mark.parametrize("form", BAD_DATAFRAMES)
def test_dataframes_lightgbm_rejects(form):
    """DataFrames that LightGBM refuses to read: no rows, or columns that are not numbers or
    pandas categories."""
    check_error(train(*MODEL), BAD_DATAFRAMES[form](rows(50, "numeric")))


@pytest.mark.parametrize("form", INPUT_FORMS)
def test_input_forms(form):
    check(train(*MODEL), INPUT_FORMS[form](rows(300, "numeric")))


def test_integers_are_read_as_float32():
    """LightGBM converts integer arrays to float32, so 2**24 + 1 is read as 2**24."""
    x = (2**24 + np.arange(8)).repeat(50).reshape(-1, 1)
    model = lightgbm.train({"verbose": -1, "min_data_in_leaf": 5}, lightgbm.Dataset(x.astype(float), x[:, 0] % 2), 5)
    check(model, x)


@PRED_LEAF
@pytest.mark.parametrize("threads", [1, 2, 3, os.cpu_count() + 1, 0, -1])
def test_thread_counts(threads, pred_leaf):
    check(train(*MODEL), rows(10_000), num_threads=threads, pred_leaf=pred_leaf)


@PRED_LEAF
@pytest.mark.parametrize("objective", ["poisson", "multiclass"])
@pytest.mark.parametrize("threads", [2, 3, 64])
@pytest.mark.parametrize("n", [4097, 8191, 8193, 20_000])
def test_rows_split_among_threads(n, threads, objective, pred_leaf):
    """More than 4,096 rows are split into equal blocks, a multiple of the thread count, of 256
    to 4,096 rows (on 64 threads: blocks of 256 rows and a last one of a single row). A
    multiclass model has 3 outputs per row, and 3 leaf indices per iteration."""
    check(train(objective, "with NaN", "default"), rows(n), num_threads=threads, pred_leaf=pred_leaf)


def test_concurrent_calls():
    """Calls from several Python threads at once share fastleaves' thread pools."""
    model = train(*MODEL)
    booster = fastleaves.from_lightgbm(model)
    x = rows(10_000)
    expected = model.predict(x)
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda t: booster.predict(x, num_threads=t), [0, 2, 0, 2, 3, 0, 1, 2] * 2))
    for got in results:
        assert_bit_identical(got, expected)


def test_model_file_and_string(tmp_path):
    model = train(*MODEL)
    model.save_model(tmp_path / "model.txt")
    x, expected = rows(500), model.predict(rows(500))
    for booster in [fastleaves.Booster(model_file=tmp_path / "model.txt"),
                    fastleaves.Booster(model_str=model.model_to_string())]:
        assert_bit_identical(booster.predict(x), expected)
        assert booster.num_feature() == model.num_feature()
        assert booster.num_trees() == model.num_trees()
        assert booster.feature_name() == model.feature_name()
    for arguments in [{}, {"model_file": tmp_path / "model.txt", "model_str": model.model_to_string()}]:
        with pytest.raises(TypeError, match="exactly one of model_file and model_str"):
            fastleaves.Booster(**arguments)


def test_model_file_with_non_ascii_feature_names(tmp_path):
    """LightGBM writes model files in UTF-8, whatever the system's default encoding (cp1252 on Windows)."""
    x = pd.DataFrame(np.random.default_rng(0).standard_normal((500, 2)), columns=["größe", "温度"])
    model = lightgbm.train({"verbose": -1}, lightgbm.Dataset(x, x.sum(axis=1)), 5)
    model.save_model(tmp_path / "model.txt")
    booster = fastleaves.Booster(model_file=tmp_path / "model.txt")
    assert booster.feature_name() == model.feature_name() == ["größe", "温度"]
    assert_bit_identical(booster.predict(x, validate_features=True), model.predict(x, validate_features=True))


def test_isa_names_the_kernel():
    """`isa()` is "avx512" or "scalar", and "scalar" when FASTLEAVES_ISA=scalar."""
    assert fastleaves.isa() in ("avx512", "scalar")
    if os.environ.get("FASTLEAVES_ISA") == "scalar":
        assert fastleaves.isa() == "scalar"


@functools.cache
def early_stopped_model():
    x = rows(2000, "numeric")
    y = np.exp(x[:, 0])
    valid = lightgbm.Dataset(x[1000:], y[1000:])
    model = lightgbm.train(
        {"objective": "poisson", "verbose": -1, "learning_rate": 0.5},
        lightgbm.Dataset(x[:1000], y[:1000]),
        num_boost_round=200,
        valid_sets=[valid],
        callbacks=[lightgbm.early_stopping(3, verbose=False)],
        keep_training_booster=True,  # keep the iterations after the best one
    )
    assert 0 < model.best_iteration < model.num_trees() < 200
    return model, x


def test_best_iteration_from_early_stopping():
    check(*early_stopped_model())


@PRED_LEAF
@pytest.mark.parametrize("num_iteration", [None, -1, 0, 1, 3, 1000])
@pytest.mark.parametrize("start_iteration", [-1, 0, 2, "best", "last", "after the last"])
def test_iteration_ranges(start_iteration, num_iteration, pred_leaf):
    """`start_iteration` and `num_iteration` as LightGBM reads them: a negative start is 0,
    `num_iteration` None is the best iteration if the start is 0 or less and all otherwise, 0 or
    less is all, and ranges past the last iteration stop there."""
    model, x = early_stopped_model()
    n = model.num_trees()
    start = {"best": model.best_iteration, "last": n - 1, "after the last": n + 5}.get(start_iteration, start_iteration)
    check(model, x, start_iteration=start, num_iteration=num_iteration, pred_leaf=pred_leaf)


@PRED_LEAF
def test_255_categories_on_one_feature(pred_leaf):
    """The most categories supported, next to a feature with few (set kept in the node)."""
    rng = np.random.default_rng(5)
    n = 50_000
    x = np.column_stack([rng.integers(0, 256, n), rng.integers(0, 8, n), rng.normal(size=n)]).astype(float)
    y = rng.normal(size=256)[x[:, 0].astype(int)] + rng.normal(size=8)[x[:, 1].astype(int)] + x[:, 2]
    params = {"verbose": -1, "min_data_per_group": 5, "cat_smooth": 1, "max_cat_threshold": 128, "max_bin": 1023}
    model = lightgbm.train(params, lightgbm.Dataset(x, y, categorical_feature=[0, 1]), 20)
    assert len(split_categories(model, 0)) == 255
    assert len(split_categories(model, 1)) <= 32
    test = np.tile(x[:1], (2 * 260 + 1, 1))
    test[:, 0] = [*(c + d for c in range(-1, 259) for d in (0.0, 0.5)), np.nan]  # every category, unseen ones
    check(model, np.vstack([test, x[:1000]]), pred_leaf=pred_leaf)


@PRED_LEAF
@pytest.mark.parametrize("missing", ["None", "Zero", "NaN"])
def test_254_thresholds_on_one_feature(missing, pred_leaf):
    """The most thresholds supported, in each missing-value mode, next to a feature with 255
    categories: missing values and unseen categories share a bin value."""
    model = thresholds_model(missing, 254)
    assert len(split_thresholds(model, 0)) == 254
    assert len(split_categories(model, 1)) == 255
    if missing != "None":  # missing values go left at some splits and right at others
        assert {s.default_left for s in splits(model) if s.threshold is not None} == {False, True}
    x = np.random.default_rng(7).integers(0, 257, size=(1000, 2)).astype(float)
    x[::10, 0] = np.nan
    edges = []
    for v0 in edge_values(model)[0]:
        for v1 in [0.0, 100.0, 254.0, 255.0, 256.0, -1.0, np.nan]:  # known and unseen categories
            edges.append([v0, v1])
    check(model, np.vstack([np.array(edges), x]), pred_leaf=pred_leaf)


def on_small_stack(f):
    """f() on a thread with a 256 KB stack, where recursing once per tree level would crash."""
    default = threading.stack_size(256 * 1024)
    try:
        with ThreadPoolExecutor(1) as thread:
            return thread.submit(f).result()
    finally:
        threading.stack_size(default)


LARGEST_TREES = {"chain": lambda: chain_model(32_768), "complete": lambda: complete_model(15)}


@pytest.mark.parametrize("shape", LARGEST_TREES)
def test_largest_tree(shape):
    """The most leaves supported in a tree, 32,768 (65,535 nodes): a chain 32,767 levels deep,
    and a complete tree 15 levels deep. fastleaves loads it on a small stack. Rows: each edge
    value of each feature, and every row of 0s and 1s (each leaf of the complete tree)."""
    text = LARGEST_TREES[shape]()
    model, booster = lightgbm.Booster(model_str=text), on_small_stack(lambda: fastleaves.Booster(model_str=text))
    n = model.num_feature()
    x = np.vstack([edge_rows(model, np.zeros(n)), list(itertools.product([0.0, 1.0], repeat=n))])
    for options in [{}, {"pred_leaf": True}]:
        assert_bit_identical(booster.predict(x, **options), model.predict(x, **options))


# How LightGBM writes sigmoids (6 significant digits), plus values it reads one double off
# with its own number parser, longer fractions (up to the 22 digits supported), exponents and signs.
SIGMOIDS = ["1", "0.7", "2.3892", "1.22951", "17.9733", "0.123457", "3.14159", "0.001", "1e-07", "123456",
            "2.5E+3", "+0.5", "0.30000000000000004", "1.2345678901234567890123", "7e-300"]


@pytest.mark.parametrize("sigmoid", SIGMOIDS)
def test_binary_sigmoid(sigmoid):
    """Any sigmoid in the model file, read as LightGBM reads it."""
    text = train("binary", "with NaN", "default").model_to_string()
    assert "objective=binary sigmoid:1\n" in text
    text = text.replace("objective=binary sigmoid:1\n", f"objective=binary sigmoid:{sigmoid}\n")
    x = rows(2000)
    expected = lightgbm.Booster(model_str=text).predict(x)
    assert_bit_identical(fastleaves.Booster(model_str=text).predict(x), expected)


@functools.cache
def pandas_categorical_model():
    """A model trained on a DataFrame with a numerical column "a" and a categorical column "c"."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(size=1000), "c": pd.Categorical(rng.choice(["x", "y", "z", "w"], 1000))})
    return lightgbm.train({"verbose": -1, "min_data_per_group": 5}, lightgbm.Dataset(df, df["a"] + (df["c"] == "y")), 10)


@PRED_LEAF
def test_pandas_categorical_columns(pred_leaf):
    """Categories are matched by value, in the order seen in training, as LightGBM does."""
    model, rng = pandas_categorical_model(), np.random.default_rng(3)
    test = pd.DataFrame({
        "a": rng.normal(size=8),
        "c": pd.Categorical(["y", "x", "unseen", None, "w", "z", "y", "x"], categories=["y", "unseen", "x", "w", "z"]),
    })
    check(model, test, pred_leaf=pred_leaf)


def test_pandas_categorical_columns_missing():
    """A DataFrame without the categorical columns of the training data, as LightGBM refuses it."""
    check_error(pandas_categorical_model(), pd.DataFrame({"a": [0.5, 1.0], "c": [1.0, 2.0]}))


def named(columns):
    """50 rows with the given column names, one column per name (repeating features)."""
    x = rows(50, "numeric")
    return pd.DataFrame(x[:, [i % 6 for i in range(len(columns))]], columns=list(columns))


NAMES = ["a", "b", "c", "d", "e", "f"]
FEATURE_NAMES = {
    "array (no names to check, as in LightGBM)": rows(50, "numeric"),
    "same names": named(NAMES),
    "other names": named(["a", "b", "c", "d", "e", "g"]),
    "swapped": named(["b", "a", "c", "d", "e", "f"]),
    "integer names": named(range(6)),
    "too few": named(NAMES[:5]),
    "too many": named(NAMES + ["g"]),
}


@functools.cache
def named_model():
    x = rows(1000, "numeric")
    return lightgbm.train({"verbose": -1}, lightgbm.Dataset(pd.DataFrame(x, columns=NAMES), x[:, 0]), 5)


@pytest.mark.parametrize("data", FEATURE_NAMES)
def test_validate_features(data):
    """Same names pass; otherwise LightGBM's message (as ValueError, not LightGBMError)."""
    model, df = named_model(), FEATURE_NAMES[data]
    try:
        expected = model.predict(df, validate_features=True)
    except lightgbm.basic.LightGBMError as e:
        with pytest.raises(ValueError, match=f"^{re.escape(str(e))}$"):
            fastleaves.from_lightgbm(model).predict(df, validate_features=True)
    else:
        assert_bit_identical(fastleaves.from_lightgbm(model).predict(df, validate_features=True), expected)


# Positional arguments in LightGBM's order: data, start_iteration, num_iteration, raw_score,
# pred_leaf, pred_contrib, data_has_header, validate_features. num_threads is keyword-only.
POSITIONAL = [(1, 3, True), (0, None, False, True), (0, None, False, False, False, True),
              (0, None, False, False, False, False, True), (0, None, False, False, False, True, True)]


@pytest.mark.parametrize("data", ["same names", "other names"])
def test_positional_arguments(data):
    """LightGBM's order. `data_has_header` has no effect on a DataFrame, as in LightGBM (it is for
    files), so the 7th argument does not validate features; the 8th does."""
    model, df = named_model(), FEATURE_NAMES[data]
    fast = fastleaves.from_lightgbm(model)
    for args in POSITIONAL:
        try:
            expected = model.predict(df, *args)
        except lightgbm.basic.LightGBMError as e:
            with pytest.raises(ValueError, match=f"^{re.escape(str(e))}$"):
                fast.predict(df, *args)
        else:
            assert_bit_identical(fast.predict(df, *args), expected)
    for predict in [model.predict, fast.predict]:
        with pytest.raises(TypeError):
            predict(df, 0, None, False, False, False, False, False, 2)  # num_threads, keyword-only


DATASET_MODELS = [("regression", d, "deep trees") for d in DATASETS]


@pytest.mark.parametrize("objective,dataset,training", DATASET_MODELS, ids=[m[1] for m in DATASET_MODELS])
@settings(max_examples=50, deadline=None)
@given(data=st.data())
def test_generated_rows(objective, dataset, training, data):
    """Rows built from edge values, thresholds and their neighbors, and arbitrary doubles."""
    model = train(objective, dataset, training)
    columns = [st.sampled_from(values) | st.floats() for values in edge_values(model)]
    x = data.draw(st.lists(st.tuples(*columns), min_size=1, max_size=40))
    check(model, np.array(x, dtype=np.float64))


@pytest.mark.parametrize("objective", ["regression", "regression_l1", "huber", "fair", "quantile", "mape"])
def test_reg_sqrt(objective):
    """`reg_sqrt` trains on sign(y) * sqrt(|y|), and the outputs are squared back, keeping the
    sign. LightGBM ignores it for huber."""
    x = rows(1000)
    y = 3 * np.nan_to_num(x[:, 0]) + np.random.default_rng(4).normal(size=1000)  # negative and positive
    model = lightgbm.train({"verbose": -1, "objective": objective, "reg_sqrt": True}, lightgbm.Dataset(x, y), 20)
    x = np.vstack([rows(1000), edge_rows(model, x[0])])
    for options in [{}, {"raw_score": True}, {"start_iteration": 3, "num_iteration": 7}]:
        check(model, x, **options)


# LightGBM parameters of the objectives, each tried with every objective. Of these, LightGBM writes
# `reg_sqrt` (as `sqrt`), `sigmoid` and `num_class` to the model file's objective line.
OBJECTIVE_SETTINGS = {
    "default": {},
    "reg_sqrt": {"reg_sqrt": True},
    "alpha": {"alpha": 0.3},
    "fair_c": {"fair_c": 2.5},
    "tweedie_variance_power": {"tweedie_variance_power": 1.7},
    "sigmoid": {"sigmoid": 0.37},
    "is_unbalance": {"is_unbalance": True},
    "scale_pos_weight": {"scale_pos_weight": 3.0},
    "poisson_max_delta_step": {"poisson_max_delta_step": 1.1},
    "2 classes": {"num_class": 2},
    "5 classes": {"num_class": 5},
}


# num_class only with the multiclass objectives (the others refuse it)
OBJECTIVE_CASES = [
    (o, s) for o in OBJECTIVES for s in OBJECTIVE_SETTINGS if "classes" not in s or o.startswith("multiclass")
]


@pytest.mark.parametrize("objective,setting", OBJECTIVE_CASES, ids=[f"{o}-{s}" for o, s in OBJECTIVE_CASES])
def test_objective_settings(objective, setting):
    """Every supported objective with each parameter of the objectives loads and predicts as in
    LightGBM: fastleaves knows every word LightGBM writes to the objective line."""
    params, kind = OBJECTIVES[objective]
    params = {"verbose": -1, "num_leaves": 7, **params, **OBJECTIVE_SETTINGS[setting]}
    x = rows(1000)
    y = labels(np.random.default_rng(5), x, kind, DATASETS["with NaN"])
    if "num_class" in params:
        y = np.random.default_rng(5).integers(0, params["num_class"], len(x))
    model = lightgbm.train(params, lightgbm.Dataset(x, y), 10)
    for options in [{}, {"raw_score": True}]:
        check(model, rows(2000), **options)


@PRED_LEAF
@pytest.mark.parametrize("change", ["NaN", "Zero", "categorical"])
def test_continued_training_on_different_data(change, pred_leaf):
    """A model trained further on data with NaN, zeros as missing or a categorical column where
    the first data had none: one feature has splits of two missing types or kinds."""
    model, x = continued_model(change)
    feature = 1 if change == "categorical" else 0
    assert len(split_kinds(model, feature)) == 2, split_kinds(model, feature)
    x = np.vstack([x, edge_rows(model, x[0])])
    for options in [{}, {"raw_score": True}, {"start_iteration": 5, "num_iteration": 10}]:
        check(model, x, pred_leaf=pred_leaf, **options)
