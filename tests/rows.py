"""What the tests predict on, and how they compare: values where implementations tend to
differ, the splits of a model read from its file, rows built from both, and the bit-for-bit
comparison with LightGBM."""

from typing import NamedTuple

import numpy as np

# Values where implementations tend to differ.
ZERO = float(np.float32(1e-35))  # LightGBM reads inputs within ±ZERO as 0
EDGE_VALUES = [np.nan, np.inf, -np.inf, 0.0, -0.0, ZERO, -ZERO, np.nextafter(ZERO, 1), np.nextafter(-ZERO, -1),
               1e-36, -1e-36, 5e-324, -0.5, -0.99, -1.0, 0.5, 31.0, 31.5, 32.0, 2.0**31, -(2.0**31) - 1, 1e300, -1e300]
CATEGORIES = [c + d for c in [*range(-1, 34), 199, 200, 254, 255, 256] for d in (0.0, 0.5)]


class Split(NamedTuple):
    feature: int
    threshold: float | None  # numerical splits
    categories: list | None  # categorical splits: the categories that go left
    default_left: bool  # missing values go left


def splits(model):
    """Every split of the model, as a Split."""
    for block in model.model_to_string().split("\n\n"):
        tree = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if "split_feature" not in tree:
            continue
        boundaries = [int(v) for v in tree.get("cat_boundaries", "").split()]
        all_words = [int(w) for w in tree.get("cat_threshold", "").split()]
        for f, t, d in zip(*(tree[k].split() for k in ("split_feature", "threshold", "decision_type"))):
            default_left = bool(int(d) & 2)
            if int(d) & 1 == 0:  # numerical split
                yield Split(int(f), float(t), None, default_left)
            else:  # categorical: the threshold indexes a bitset of the categories that go left
                b = boundaries[int(t) : int(t) + 2]
                words = all_words[b[0] : b[1]]
                cats = [32 * i + k for i, w in enumerate(words) if w for k in range(32) if w >> k & 1]
                yield Split(int(f), None, cats, default_left)


def split_kinds(model, feature):
    """The kinds of the model's splits on `feature`: "categorical", or the missing type of a
    numerical split ("None", "Zero", "NaN")."""
    kinds = set()
    for block in model.model_to_string().split("\n\n"):
        tree = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        for f, d in zip(tree.get("split_feature", "").split(), tree.get("decision_type", "").split()):
            if int(f) == feature:
                kinds.add("categorical" if int(d) & 1 else ["None", "Zero", "NaN"][int(d) >> 2 & 3])
    return kinds


def split_categories(model, feature):
    """The categories in any of the model's splits on `feature`."""
    return {c for s in splits(model) if s.feature == feature and s.categories for c in s.categories}


def split_thresholds(model, feature):
    """The numerical thresholds in any of the model's splits on `feature`."""
    return {s.threshold for s in splits(model) if s.feature == feature and s.threshold is not None}


def edge_values(model):
    """Per feature: EDGE_VALUES, every category up to 33 and some above, each split threshold
    with its neighboring doubles, and each category of a split with its neighbors."""
    values = [EDGE_VALUES + CATEGORIES for _ in range(model.num_feature())]
    for s in splits(model):
        if s.threshold is not None:
            t = s.threshold
            values[s.feature] += [t, np.nextafter(t, -np.inf), np.nextafter(t, np.inf)]
        else:
            values[s.feature] += [c + d for c in s.categories for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    return [sorted(set(v), key=repr) for v in values]


def edge_rows(model, row):
    """Copies of `row` with a single feature set to each edge value of that feature."""
    edges = []
    for f, values in enumerate(edge_values(model)):
        for v in values:
            edge = np.array(row, dtype=float)
            edge[f] = v
            edges.append(edge)
    return np.array(edges)


def assert_bit_identical(actual, expected):
    """Same dtype, shape and bits (NaN == NaN, -0.0 != 0.0)."""
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    bits = f"u{actual.itemsize}"
    differ = np.argwhere(actual.view(bits) != expected.view(bits))
    if differ.size:
        i = tuple(differ[0])
        raise AssertionError(
            f"{len(differ)} of {actual.size} predictions differ; "
            f"first at {i}: fastleaves {actual[i]!r}, LightGBM {expected[i]!r}"
        )


def random_rows(rng, model, n):
    """`n` rows; in each, most values are edge values of their feature (see edge_values), the
    others random doubles of any magnitude."""
    values = edge_values(model)
    x = rng.normal(size=(n, len(values))) * 10.0 ** rng.integers(-5, 6, (n, len(values)))
    for f, v in enumerate(values):
        edge = rng.random(n) < 0.7
        x[edge, f] = rng.choice(v, edge.sum())
    return x
