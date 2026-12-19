# fastleaves

LightGBM's own prediction is slow on large batches, and the faster engines either change the
results or spend seconds to minutes compiling the model.

fastleaves reads the LightGBM model file itself and runs the trees with AVX-512 (see
[How it works](#how-it-works)): faster than LightGBM, with a setup about as fast, and with two
guarantees:

1. **Identical results.** Output equals LightGBM's (`numpy.array_equal`): that of
   `lightgbm.Booster.predict`, and of `predict` and `predict_proba` for scikit-learn models,
   for every supported model, input, option, thread count and CPU. Reference: LightGBM 4.x.
2. **No silent fallback.** Unsupported models raise an error at load time; unsupported
   inputs and options raise at call time. A model whose output is not supported (see Output
   below) loads and predicts raw scores (`raw_score=True`); other predictions raise at call time.
   LightGBM is not needed at runtime.

![Prediction speed-up vs setup time, cold and warm start](https://raw.githubusercontent.com/jamblejoe/LGBMBench/main/results/ccr-intel-6-207-4cpu/tabarena-core/figures/pareto.png)

From [LGBMBench](https://github.com/jamblejoe/LGBMBench), campaign `tabarena-core`
([results](https://github.com/jamblejoe/LGBMBench/blob/main/results/ccr-intel-6-207-4cpu/tabarena-core/README.md)):
preliminary, measured on a shared 4-vCPU cloud VM.

## Install and use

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

### Scope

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
