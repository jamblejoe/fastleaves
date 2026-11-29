"""`Booster`: a LightGBM model, `from_lightgbm`, and its inputs converted as LightGBM converts them."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

from ._core import Model as _Model
from ._core import UnsupportedError
from ._core import sparse_rows as _sparse_rows

# values per dense chunk of a sparse input (256 MB of float64), to bound memory; not tuned
_SPARSE_CHUNK = 1 << 25


class Booster:
    """A LightGBM model for prediction, from a model file or string as `lightgbm.Booster`
    takes them; `from_lightgbm` and `from_sklearn` copy a LightGBM object in memory.
    Unsupported models raise `UnsupportedError`."""

    def __init__(self, model_file=None, model_str=None):
        if (model_file is None) == (model_str is None):
            raise TypeError("pass exactly one of model_file and model_str")
        if model_file is not None:
            model_str = Path(model_file).read_text(encoding="utf-8")  # as LightGBM writes it
        self._model = _Model(model_str)
        self.pandas_categorical = _pandas_categorical(model_str)
        self.best_iteration = -1

    @staticmethod
    def from_lightgbm(booster):
        """Deprecated: use `fastleaves.from_lightgbm`."""
        warnings.warn(
            "Booster.from_lightgbm is deprecated; use fastleaves.from_lightgbm", FutureWarning, stacklevel=2
        )
        return from_lightgbm(booster)

    def num_feature(self):
        return self._model.num_features

    def num_trees(self):
        return self._model.num_trees

    def feature_name(self):
        return self._model.feature_names

    def predict(
        self,
        data,
        start_iteration=0,
        num_iteration=None,
        raw_score=False,
        pred_leaf=False,
        pred_contrib=False,
        validate_features=False,
        num_threads=0,
        **kwargs,
    ):
        """Same arguments and results as `lightgbm.Booster.predict`: float64 predictions (a
        column per class for multiclass models), or with `pred_leaf=True` an int32 matrix of
        leaf indices, one column per tree.

        `data` is a 2D numpy array, list of lists, pandas DataFrame or scipy sparse matrix
        (converted to dense rows a chunk at a time). `validate_features`
        checks a DataFrame's column names against the model's. `num_threads` <= 0 uses all
        cores. Other options of LightGBM (`pred_early_stop`, ...) raise `UnsupportedError`.
        """
        if pred_contrib:
            raise UnsupportedError("not supported: pred_contrib=True")
        if kwargs:
            raise UnsupportedError(f"not supported: predict options {', '.join(kwargs)}")
        if validate_features and _is_dataframe(data):
            self._validate_features(data)
        start, end = self._iterations(start_iteration, num_iteration)
        k = self._model.num_class  # trees per iteration
        rows, chunks, small_as_zero = _chunks(data, self.pandas_categorical)
        threads = max(int(num_threads), 0)
        if pred_leaf:
            out = np.empty((rows, (end - start) * k), dtype=np.int32)
        else:
            # a column per class, as LightGBM; it returns no rows as a 1D array
            out = np.empty((rows, k) if k > 1 and rows else rows, dtype=np.float64)
        at = 0
        for x in chunks:
            part = out[at : at + len(x)]
            if pred_leaf:
                self._model.predict_leaf(x, small_as_zero, part, start * k, end * k, threads)
            else:
                self._model.predict(x, small_as_zero, part, start, end, bool(raw_score), threads)
            at += len(x)
        return out

    def _iterations(self, start_iteration, num_iteration):
        """The iterations `start..end` that `predict` uses, chosen as LightGBM chooses them."""
        if num_iteration is None:
            num_iteration = self.best_iteration if start_iteration <= 0 else -1
        n = self._model.num_trees // self._model.num_class  # trees left over are not used
        start = min(max(start_iteration, 0), n)
        return start, n if num_iteration <= 0 else min(start + num_iteration, n)

    def _validate_features(self, df):
        """LightGBM's `ValidateFeatureNames`, with its messages."""
        names, expected = [str(c) for c in df.columns], self.feature_name()
        if len(names) != len(expected):
            raise ValueError(
                f"Model was trained on {len(expected)} features, but got {len(names)} input features to predict."
            )
        for i, (e, name) in enumerate(zip(expected, names)):
            if e != name:
                raise ValueError(f"Expected '{e}' at position {i} but found '{name}'")


def from_lightgbm(booster):
    """Copy of a `lightgbm.Booster`."""
    if hasattr(type(booster), "booster_"):
        raise TypeError("a scikit-learn model: use fastleaves.from_sklearn(model)")
    copy = Booster(model_str=booster.model_to_string(num_iteration=-1))
    copy.best_iteration = booster.best_iteration
    return copy


def _pandas_categorical(model_str):
    """The category lists LightGBM saved for pandas categorical columns, or None."""
    tail = model_str[model_str.rfind("\npandas_categorical:") :]
    if not tail.startswith("\npandas_categorical:"):
        return None
    return json.loads(tail.split(":", 1)[1].strip().splitlines()[0])


def _chunks(data, pandas_categorical):
    """The number of rows of `data`; its rows as float64 matrices (`_to_float64`): one, or for a
    scipy sparse matrix consecutive chunks of at most `_SPARSE_CHUNK` values, at least one; and
    whether LightGBM reads values within ±1e-35 as 0, as it does except in its CSR path.

    As LightGBM, CSR and CSC matrices are read as they are, without a copy, and other sparse
    inputs are first converted with `scipy.sparse.csr_matrix`."""
    if not _is_sparse(data):
        x = _to_float64(data, pandas_categorical)
        return len(x), [x], True
    sp = sys.modules["scipy.sparse"]
    csc = isinstance(data, sp.csc_matrix)
    if not csc and not isinstance(data, sp.csr_matrix):
        data = sp.csr_matrix(data)
    if data.dtype not in (np.float32, np.float64):
        raise TypeError(f"Expected np.float32 or np.float64, met type({data.dtype})")  # as LightGBM
    if data.indptr.dtype not in (np.int32, np.int64):
        raise TypeError(f"Expected np.int32 or np.int64, met type({data.indptr.dtype})")  # as LightGBM
    if csc and not data.has_sorted_indices:
        # LightGBM reads each column in order of its row indices ("only can access by ascent order")
        raise UnsupportedError("not supported: a CSC matrix with unsorted indices")
    rows, cols = data.shape
    indptr, values = np.ascontiguousarray(data.indptr), np.ascontiguousarray(data.data)
    indices = np.ascontiguousarray(data.indices, dtype=np.int32)  # as LightGBM
    step = max(_SPARSE_CHUNK // max(cols, 1), 1)

    def chunks():
        for start in range(0, max(rows, 1), step):
            x = np.empty((min(step, rows - start), cols))
            _sparse_rows(csc, indptr, indices, values, cols, start, start + len(x), x)
            yield x

    return rows, chunks(), csc


def _is_sparse(data):
    """Whether `data` is a scipy sparse matrix or array, without importing scipy."""
    sp = sys.modules.get("scipy.sparse")
    return sp is not None and sp.issparse(data)


def _to_float64(data, pandas_categorical):
    """`data` as an aligned, C-contiguous float64 matrix, converted exactly as LightGBM converts it."""
    if _is_dataframe(data):
        data = _from_pandas(data, pandas_categorical)
    elif isinstance(data, list):
        data = np.array(data)
    if not isinstance(data, np.ndarray):
        raise UnsupportedError(f"not supported: input of type {type(data).__name__}")
    if data.ndim != 2:
        raise ValueError("Input numpy.ndarray or list must be 2 dimensional")
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float32)  # LightGBM reads other dtypes as float32
    return np.require(data, np.float64, ["C", "A"])


def _is_dataframe(data):
    """Whether `data` is a pandas DataFrame, without importing pandas."""
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(data, pd.DataFrame)


def _from_pandas(df, pandas_categorical):
    """LightGBM's `_data_from_pandas`: categorical columns become their codes, -1 becomes NaN."""
    pd = sys.modules["pandas"]
    if df.ndim != 2 or df.shape[0] < 1:
        raise ValueError("Input data must be 2 dimensional and non empty.")
    df = df.copy(deep=False)
    cat_cols = [c for c, t in zip(df.columns, df.dtypes) if isinstance(t, pd.CategoricalDtype)]
    if pandas_categorical is not None:
        if len(cat_cols) != len(pandas_categorical):
            raise ValueError("train and valid dataset categorical_feature do not match.")
        for col, categories in zip(cat_cols, pandas_categorical):
            if list(df[col].cat.categories) != list(categories):
                df[col] = df[col].cat.set_categories(categories)
    if cat_cols:
        df[cat_cols] = df[cat_cols].apply(lambda c: c.cat.codes).replace({-1: np.nan})
    dtype = np.result_type(*[t.type for t in df.dtypes], np.float32)
    bad = [f"{c}: {t}" for c, t in df.dtypes.items() if not _is_number(t.type)]
    if bad:
        raise ValueError(f"pandas dtypes must be int, float or bool.\nFields with bad pandas dtypes: {', '.join(bad)}")
    return df.to_numpy(dtype=dtype)


def _is_number(t):
    """Whether LightGBM reads a DataFrame column of numpy type `t` (`_is_allowed_numpy_dtype`)."""
    float128 = getattr(np, "float128", type(None))
    return issubclass(t, (np.integer, np.floating, np.bool_)) and not issubclass(t, (np.timedelta64, float128))
