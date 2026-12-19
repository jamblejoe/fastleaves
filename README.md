# fastleaves

Fast batch prediction for LightGBM models on CPU, with results identical to LightGBM.

```bash
pip install fastleaves
```

```python
import fastleaves

fast = fastleaves.Booster(model_file="model.txt")   # saved by LightGBM; or model_str=...
pred = fast.predict(X)                               # == LightGBM's predict on this file
```

LightGBM is not needed for this: fastleaves reads the model file itself, so a service that
only predicts installs fastleaves and numpy. `Booster` takes what `lightgbm.Booster` takes, a
`model_file` or a `model_str`.

Where the LightGBM model is at hand, in the process that trained it, copy it:

```python
fast = fastleaves.from_lightgbm(booster)   # a lightgbm.Booster (from lightgbm.train)
fast.predict(X)                            # == booster.predict(X)

fast = fastleaves.from_sklearn(model)      # a fitted LGBMRegressor or LGBMClassifier
fast.predict(X)                            # == model.predict(X): class labels for a classifier
fast.predict_proba(X)                      # == model.predict_proba(X), classifiers only
```

The methods take the same arguments as LightGBM's, in the same order, and return the same
values, bit for bit: float64 predictions (one column per class for multiclass models), int32
leaf indices with `pred_leaf=True`, the model's class labels from a classifier's `predict`. `X` is a numpy array, list of lists,
pandas DataFrame or scipy sparse matrix. The early-stopping iteration carries over; `num_threads` (keyword-only,
as in LightGBM) defaults to all cores (a scikit-learn model's `n_jobs` is not copied). A model file holds only the booster:
a classifier saved with `model.booster_.save_model` predicts like `model.booster_`: class
probabilities without labels, and for two classes only that of the second.

fastleaves is built for thousands to millions of rows per call; small batches work but are
not optimized. Refusals (see the scope below) raise `fastleaves.UnsupportedError`, a
`ValueError`; inputs that LightGBM rejects too raise LightGBM's `ValueError`.

## Guarantees

1. **Identical results.** Output equals LightGBM's (`numpy.array_equal`): that of
   `lightgbm.Booster.predict`, and of `predict` and `predict_proba` for scikit-learn models,
   for every supported model, input, option, thread count and CPU. Reference: LightGBM 4.x.
2. **No silent fallback.** Unsupported models raise an error at load time; unsupported
   inputs and options raise at call time. A model whose output is not supported (see Output
   below) loads and predicts raw scores (`raw_score=True`); other predictions raise at call time.
   LightGBM is not needed at runtime.

## Scope

| | Supported | Raises an error |
|---|---|---|
| Model files | LightGBM 4.x | older versions |
| Splits | numerical; categorical with up to 255 distinct categories per feature (any category IDs); both kinds on one feature (continued training, see below) | more than 255 categories on one feature |
| Size | up to 256 features used in splits (any number of input columns; a feature with splits of two kinds or missing-value modes counts twice), 254 thresholds per feature (enough for LightGBM's default `max_bin=255`), 32,768 leaves per tree | larger models |
| Missing values | all modes (`None`, `NaN`, `Zero`), also several on one feature (continued training, see below) | — |
| Output | `regression`, `regression_l1`, `huber`, `fair`, `quantile`, `mape` (also with `reg_sqrt`), `poisson`, `gamma`, `tweedie`, `binary`, `cross_entropy`, `multiclass`, `multiclassova`; random-forest mode; any objective with `raw_score=True` | `cross_entropy_lambda` output, a `binary` or `multiclassova` sigmoid with more than 22 digits after the decimal point (LightGBM writes at most 9), words on the model file's `objective=` line that LightGBM 4.x does not write for the objective, a `num_class:` there other than the model's, linear trees |
| Input | 2D numpy (float64, float32, integer); list of lists; pandas DataFrame incl. categorical columns; scipy sparse matrices and arrays (float64, float32): CSR and CSC read without a copy, other formats converted to CSR as LightGBM does, then expanded to dense rows about 256 MB at a time, to bound memory | 1D input; CSC with unsorted indices; file paths (LightGBM reads CSV, TSV and LibSVM files); pyarrow tables and DataFrames of other libraries |
| `predict` options | `start_iteration`, `num_iteration`, `raw_score`, `pred_leaf`, `data_has_header` (no effect, as in LightGBM for these inputs), `validate_features`, `num_threads` (default: all cores) | `pred_contrib`, other options |
| Platform | Linux and Windows x86-64, Python 3.11+; fast path on AVX-512 CPUs, slower scalar path elsewhere | macOS |

Continued training (`init_model`) on data that differs from the first run can give one
feature splits of two kinds or missing-value modes, for example when the new data has NaN
where the old had none. fastleaves reads such a feature once for each kind of split.

NaN, ±inf, ±0 and unseen categories behave as in LightGBM. So do values within ±1e-35, which
LightGBM reads as 0 from dense and CSC inputs but not from CSR inputs (scipy formats other
than CSC go through CSR), and duplicate entries of a sparse matrix: of two values at one place,
LightGBM keeps the later in a CSR row and the first in a CSC column. `predict` releases the GIL.

Not planned: training, SHAP, GPU, XGBoost/CatBoost models, single-row latency.
Next: models with more thresholds.

## Performance

[LGBMBench](https://github.com/jamblejoe/LGBMBench) run of 2026-11-18
([results/fremtpl2.json](https://github.com/jamblejoe/LGBMBench/blob/main/results/fremtpl2.json),
LGBMBench 36b711d, a pre-release build of fastleaves): a 1,500-tree Poisson model with 9 features on a
4-core AVX-512 Xeon. Median time per call:

| Engine | Bit-exact | 1M rows, 1 thread | 1M rows, 4 threads | 10k rows, 4 threads | 1 row, 1 thread | Setup |
|---|---|---:|---:|---:|---:|---:|
| **fastleaves** | yes | **11.5 s** | **3.07 s** | 58.2 ms | 469 µs | 80 ms |
| lignum | yes | 16.3 s | 4.19 s | 45.6 ms | 53 µs | 19.6 s |
| lleaves | no (≤ 2e-14) | 18.3 s | 4.57 s | 63.8 ms | 91 µs | compile, cached |
| lgbmjit | yes | 20.5 s | 5.23 s | 52.6 ms | 89 µs | 2.7 s |
| onnxruntime | no (≤ 4e-7) | 70.7 s | 27.5 s | 312 ms | 164 µs | conversion, cached |
| tl2cgen | yes | 140 s | 35.9 s | 380 ms | 258 µs | compile, cached |
| LightGBM | — | 228 s | 56.7 s | 610 ms | 323 µs | 41 ms |

## How it works

Each input value becomes its position among the model's split thresholds, so comparisons
are small integer compares. Only the columns the model splits on are read. AVX-512 runs 16 rows through a tree at once without branching;
a lane takes a new row as soon as its row reaches a leaf. Rows are processed in cache-sized
blocks of up to 4,096 rows (smaller, down to 256, so that every thread gets rows), one tree at a
time, and summed in LightGBM's order.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT
