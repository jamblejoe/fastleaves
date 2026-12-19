# Tests

Every test compares fastleaves with LightGBM bit for bit (`assert_bit_identical`: same
dtype, shape and bits), or checks that fastleaves refuses what the README's scope table
refuses.

```bash
maturin develop --release && pytest            # fast path if the CPU has AVX-512
FASTLEAVES_ISA=scalar pytest                    # scalar path
cargo test --release                            # kernel against a direct tree walk
```

The report header shows which kernel ran (`fastleaves kernel: avx512` or `scalar`).

`pytest` runs on one worker per core (pytest-xdist, `-n auto` in `pyproject.toml`); `-n 0`
runs it in one process, which is easier to debug and is how CI runs it on Intel's emulator
(SDE cannot follow the workers). `conftest.py` sets `OMP_NUM_THREADS=1`
unless it is already set, so the workers' LightGBM thread pools do not compete for the cores;
LightGBM's predictions do not depend on its thread count, and tests that pass `num_threads`
still set it. Each worker trains a model when it first needs it and caches it with its test
rows (`functools.cache` in `models.py`).

CI runs the tests on Linux and Windows. GitHub's runners may lack AVX-512, so CI also runs the fast kernel on Intel's emulator (SDE,
installed by `petarpetrovt/setup-sde`): the kernel tests on every push, the whole suite nightly
(`.github/workflows/nightly.yml`). The release workflow runs the whole suite on both paths against the
installed wheel, on Linux and Windows (the emulated run on Linux only). `FASTLEAVES_REQUIRE_AVX512=1` makes both suites fail if the
fast kernel is not used.
A pull request that changes only documentation (`*.md`, `LICENSE`) skips the jobs `test`
and `avx512` in `.github/workflows/test.yml`. The only required check is `ci-ok`, which
passes when those jobs pass or are skipped and fails otherwise. Pushes to `main`, the
nightly runs and the release workflow always test.

A mutation test (`.github/workflows/mutants.yml`) checks the tests themselves: nightly for
all the Rust code, and on pull requests for the lines they change. cargo-mutants changes
the code in one place at a time (`<` to `<=`, a function body to a constant, ...) and runs
the Rust tests, the kernel on the emulator; `tests/mutants.py` runs pytest (scalar path)
on each change they miss. Some test must fail for every change, except those listed with
the reason in `tests/mutants-survivors.txt` (equivalent changes and unreachable checks). A
failing nightly run opens an issue "Nightly mutation test failed", or comments on the open
one, with the new survivors; the maintainer decides for each: a test that catches it, or
an entry in the list. Locally (the first command fails when it misses mutants; the second
judges them):

```bash
cargo mutants --cargo-arg=--release
```

```bash
python tests/mutants.py mutants.out/outcomes.json
```

| File | What it checks |
|---|---|
| `test_parity.py` | The parity matrix: trained models (objective × dataset × training) and 200 random model files, each × predict options. |
| `test_inputs.py` | Input forms (dtypes, layouts, lists, DataFrames, pandas categories), scipy sparse inputs (CSR, CSC, COO, `csr_array`, float32, int64 indices; stored zeros and values within ±1e-35; duplicate entries; unsorted CSR; CSR and CSC not copied; chunks of 1 to 5,000 rows; no rows), `reg_sqrt` with every regression objective, models from continued training on different data (splits of two missing types or kinds on one feature), 255 categories on one feature (every category and unseen ones), 254 thresholds on one feature next to 255 categories (each missing-value mode, every threshold and its neighbors), the largest tree (32,768 leaves: a chain 32,767 levels deep and a complete tree, loaded on a 256 KB stack), `binary` sigmoids in the model file (including ones LightGBM's number parser reads one double off, and 22 digits after the decimal point), batch sizes (also with 100 features), no rows (also multiclass), DataFrames LightGBM refuses (no rows, columns of strings, `object`, datetimes, timedeltas; missing categorical columns) and nullable pandas dtypes, models with many unused features, thread counts (also with `pred_leaf`), rows split among threads (row counts around block boundaries on 2, 3 and 64 threads, also multiclass), calls from several Python threads at once, model files (with `num_feature`, `num_trees`, `feature_name`; non-ASCII feature names), `isa()`, early stopping, `start_iteration` and `num_iteration` (negative, 0, `None` with and without early stopping, past the last iteration), `validate_features`, positional arguments in LightGBM's order (`data_has_header`, `num_threads` keyword-only), every objective with each objective parameter (`reg_sqrt`, `alpha`, `fair_c`, `tweedie_variance_power`, `sigmoid`, `is_unbalance`, `scale_pos_weight`, `poisson_max_delta_step`, 2 and 5 classes), generated rows (hypothesis). |
| `test_refusals.py` | One test for each refusal in the scope table, also for each `predict` option LightGBM takes and fastleaves does not, an unknown word on the objective line of each objective, and a multiclass objective line without `num_class` (LightGBM refuses it too). pyarrow tables and polars DataFrames are tested where the library is installed (neither is a test dependency). |
| `models.py` | The models the tests share, each with its test rows: trained on the matrix's datasets (objectives, datasets, training settings), at the limits (254 thresholds, continued training), and model files written directly (a chain, a complete tree, random trees). |
| `rows.py` | What the tests predict on and how they compare: edge values, the splits of a model read from its file, edge and random rows, `assert_bit_identical`. |
| `mutants.py`, `mutants-survivors.txt` | Not tests: the second stage of the nightly mutation test, and the mutants no test can catch (see above). |

## The parity matrix

The matrix has two kinds of model, each with every predict option: trained models and
random model files (see below). For a trained model, each test trains a small LightGBM model (1,000 rows, 20 trees, cached). It then predicts
on 1,000 unseen rows plus edge rows. In an edge row, one feature takes one of: NaN, ±inf,
±0, values around LightGBM's zero threshold (±1e-35f), categories −1 to 33, 199, 200 and
254 to 256 and fractions of them, huge values, **every split threshold of the model along with the next double
below and above it**, and every category in the model's splits with its neighbors (±0.5, ±1). `why_unsupported` in `test_parity.py` decides from the scope table
whether a case must match or be refused. Combinations LightGBM cannot train are skipped
with LightGBM's message.

### Implemented now

| Dimension | Values |
|---|---|
| Objective | regression, regression_l1, huber, fair, quantile, mape, poisson, gamma, tweedie, binary, cross_entropy, multiclass, multiclassova (3 classes), sqrt regression |
| Dataset | numeric; with NaN (missing type NaN); NaN with `use_missing=False` (type None); zero as missing (type Zero); categorical columns with NaN; large category IDs (0 to 29,000); many categories (about 170 in one feature's splits, next to one with 10); 100 features (two categorical, every tenth of the others constant; most are used in splits) |
| Training | default; deep trees; dart; goss; extra trees; no boost from average; random forest; linear trees (refused) |
| Predict options | default; raw_score; num_iteration; start_iteration + num_iteration; start after the last iteration; 1 thread; pred_leaf; pred_leaf with start_iteration + num_iteration |

14 × 8 × 8 × 8 = 7,168 trained cases, of which 168 are combinations LightGBM cannot train,
and 200 × 10 = 2,000 random-model cases (the 8 predict options and 2 random iteration ranges).
`validate_features` is tested in `test_inputs.py` (it only checks
DataFrame column names).

### Planned

To be added to the matrix as features land or as more coverage is wanted.

| Dimension | Planned values |
|---|---|
| Objective | lambdarank, rank_xendcg (need query groups); custom objective (no transformation) |
| Model shape | more than 254 thresholds (16-bit bins); single-leaf trees in trained models (random model files have them) |
| Training | monotone and interaction constraints; forced splits; path smoothing; `max_bin` 2 / 15 / 1023; categorical parameters (`max_cat_threshold`, `cat_smooth`, `max_cat_to_onehot`); `init_model` (continued training) in the matrix (`test_inputs.py` covers it); `refit` |
| Predict options | `pred_early_stop`; `predict_disable_shape_check` |
| Inputs | pyarrow and polars tables |
| Environment | each LightGBM 4.x release; model files saved by older 4.x releases; CPUs without AVX-512 in CI |

## Random model files

Trained models only have the shapes training produces. `random_model` in `models.py` writes
model files directly: 1 to 300 columns with up to 256 used, numerical features with up to
254 thresholds (edge values among them) and any missing type, categorical features with up
to 255 categories (IDs below 40, 256 or 30,000), 1 to 59 trees of 1 to 1,023 leaves, some
nearly chains, mixed `default_left`, leaf values of magnitude 1e-6 to 1e6 and ±0; half of them
`multiclass` or `multiclassova` with 2, 3 or 7 classes, some with trees after the last whole
iteration (LightGBM does not use them). LightGBM loads the
same file. Each model predicts 5,000 rows (more than one block), most values edge values of
their feature, with every predict option of the matrix and a random iteration range drawn from
the seed (up to one more iteration than the model has), with and without `pred_leaf`.
Every model is within the scope table, so a refusal fails the test. The seed is in the test ID
(`test_parity[random 17-pred_leaf]`).
