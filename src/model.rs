//! Reads LightGBM's text model format (`version=v4`), as written by `save_model`.
//!
//! The file is blocks separated by blank lines: a header of `key=value` lines, one block
//! per tree (`Tree=0`, `Tree=1`, ...), then `end of trees` and parts that prediction ignores.

use crate::{Error, Forest, Missing, Node};
use std::collections::HashMap;
use std::ops::Range;
use std::str::FromStr;

/// How a raw score becomes a prediction (LightGBM's `ConvertOutput`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Output {
    Identity,
    /// `sign(x) * x * x`, for regression objectives trained with `reg_sqrt`.
    SignedSquare,
    Exp,
    /// `1 / (1 + exp(-sigmoid * score))` for each score, for `binary` and `multiclassova`.
    Sigmoid(f64),
    /// `1 / (1 + exp(-score))`, for `cross_entropy`. As LightGBM, it negates the score instead of
    /// multiplying it by -1, which gives the other sign to a NaN score (random forest without trees).
    Logistic,
    /// The softmax of each row's class scores, for `multiclass`.
    Softmax,
}

pub struct Model {
    pub forest: Forest,
    /// Classes, and trees per iteration: tree `i * num_class + k` is class `k`'s in iteration `i`.
    pub num_class: usize,
    pub feature_names: Vec<String>,
    /// The output transformation, or why it is not supported (then only raw scores are).
    pub output: Result<Output, Error>,
    /// Random-forest mode: predictions (not raw scores) are the mean of the trees, not their sum.
    pub average: bool,
}

impl Model {
    pub fn parse(text: &str) -> Result<Model, Error> {
        let mut blocks = text.split("\n\n").map(str::trim).filter(|b| !b.is_empty());
        let header = key_values(blocks.next().unwrap_or(""));
        let get = |key| header.get(key).copied().ok_or_else(|| invalid(format!("model without {key}")));

        let version = get("version")?;
        if version != "v4" {
            return Err(Error::unsupported(format!("model version {version}, only v4 (LightGBM 4.x)")));
        }
        let num_class: usize = number(get("num_class")?)?;
        if num_class == 0 {
            return Err(invalid("num_class=0"));
        }
        if number::<usize>(get("num_tree_per_iteration")?)? != num_class {
            return Err(Error::unsupported("num_tree_per_iteration other than num_class"));
        }
        let n_features = number::<usize>(get("max_feature_idx")?)? + 1;
        let feature_names = get("feature_names")?.split(' ').map(String::from).collect();
        let objective = header.get("objective").copied().unwrap_or("none");
        let output = output(objective, num_class);
        if let Err(e @ Error::Invalid(_)) = &output {
            return Err(e.clone()); // LightGBM does not load such a model either
        }

        let mut trees = vec![];
        for block in blocks.take_while(|b| *b != "end of trees") {
            if block.starts_with("Tree=") {
                trees.push(parse_tree(block)?);
            }
        }
        let average = header.contains_key("average_output");
        Ok(Model { forest: Forest::new(n_features, &trees)?, num_class, feature_names, output, average })
    }

    /// Predictions for the row-major matrix `x` from the trees of `iterations`, or raw scores if
    /// `raw_score`: `num_class` per row. Values within ±1e-35 read as 0 if `small_as_zero` (see
    /// `Forest::predict_raw`). Fails before any work if the output transformation is not supported
    /// and `raw_score` is false.
    pub fn predict(
        &self,
        x: &[f64],
        small_as_zero: bool,
        out: &mut [f64],
        iterations: Range<usize>,
        raw_score: bool,
    ) -> Result<(), Error> {
        let output = if raw_score { Output::Identity } else { self.output.clone()? };
        let (k, n_iterations) = (self.num_class, iterations.len() as f64);
        self.forest.predict_raw(x, small_as_zero, out, iterations.start * k..iterations.end * k, k);
        if self.average && !raw_score {
            out.iter_mut().for_each(|v| *v /= n_iterations); // as LightGBM: 0 / 0 without iterations
        }
        match output {
            Output::Identity => {}
            Output::SignedSquare => out.iter_mut().for_each(|v| {
                let sign = (*v > 0.0) as i32 - (*v < 0.0) as i32; // LightGBM's `Common::Sign`
                *v = f64::from(sign) * *v * *v
            }),
            Output::Exp => out.iter_mut().for_each(|v| *v = v.exp()),
            Output::Sigmoid(s) => out.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-s * *v).exp())),
            Output::Logistic => out.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp())),
            Output::Softmax => out.chunks_mut(k).for_each(softmax),
        }
        Ok(())
    }
}

/// LightGBM's `Common::Softmax`, in place. (Its maximum differs from `f64::max` only for NaN,
/// which makes every result NaN either way.)
fn softmax(scores: &mut [f64]) {
    let wmax = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut wsum = 0.0;
    for v in scores.iter_mut() {
        *v = (*v - wmax).exp();
        wsum += *v;
    }
    scores.iter_mut().for_each(|v| *v /= wsum);
}

/// The output of `objective`, the model file's `objective=` line. Every word after the name must be
/// one that LightGBM 4.x writes for that objective (a `key:` takes a value): another could change
/// the output without fastleaves knowing it.
fn output(objective: &str, num_class: usize) -> Result<Output, Error> {
    let mut words = objective.split(' ');
    let name = words.next().unwrap_or("");
    let words: Vec<&str> = words.collect();
    let value = |key| words.iter().find_map(|w| w.strip_prefix(key));
    if name == "multiclass" || name == "multiclassova" {
        match value("num_class:") {
            None => return Err(invalid(format!("objective {objective:?} without num_class"))), // as LightGBM
            // LightGBM computes the output with the objective's num_class, the trees with the header's
            Some(n) if n.parse() != Ok(num_class) => {
                return Err(Error::unsupported(format!(
                    "objective {objective:?} in a model of {num_class} classes"
                )));
            }
            Some(_) => {}
        }
    }
    let sigmoid = || match value("sigmoid:").map(lightgbm_atof) {
        Some(None) => Err(Error::unsupported(format!(
            "output of a sigmoid with more than {MAX_FRACTION_DIGITS} digits after the decimal point"
        ))),
        Some(Some(s)) if s > 0.0 => Ok(Output::Sigmoid(s)),
        _ => Err(invalid(format!("objective {objective:?} without a positive sigmoid"))),
    };
    let (output, known): (Output, &[&str]) = match name {
        // `sqrt` is `reg_sqrt`; LightGBM does not write it for huber and poisson to tweedie
        "regression" | "regression_l1" | "fair" | "quantile" | "mape" if words.contains(&"sqrt") => {
            (Output::SignedSquare, &["sqrt"])
        }
        "regression" | "regression_l1" | "huber" | "fair" | "quantile" | "mape" => (Output::Identity, &[]),
        "poisson" | "gamma" | "tweedie" => (Output::Exp, &[]),
        "cross_entropy" => (Output::Logistic, &[]),
        "multiclass" => (Output::Softmax, &["num_class:"]),
        "binary" => (sigmoid()?, &["sigmoid:"]),
        "multiclassova" => (sigmoid()?, &["num_class:", "sigmoid:"]),
        name => return Err(Error::unsupported(format!("output of objective {name}"))),
    };
    fn key(word: &str) -> &str {
        word.split_inclusive(':').next().unwrap_or("") // `sqrt`, or `sigmoid:` of `sigmoid:1`
    }
    for (i, w) in words.iter().enumerate() {
        if !known.contains(&key(w)) || words[..i].iter().any(|v| key(v) == key(w)) {
            return Err(Error::unsupported(format!("output of objective {objective:?}: unknown word {w:?}")));
        }
    }
    Ok(output)
}

/// The most digits after the decimal point `lightgbm_atof` reads (LightGBM writes at most 9).
const MAX_FRACTION_DIGITS: usize = 22;

/// `10^n` for `n` up to `MAX_FRACTION_DIGITS`, all exact. LightGBM's `Common::Pow(10.0, n)` gives
/// these too; for longer fractions its order of multiplication changes the result.
const POW10: [f64; MAX_FRACTION_DIGITS + 1] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18,
    1e19, 1e20, 1e21, 1e22,
];

/// LightGBM's `Common::Atof`, with which it reads the sigmoid, or `None` for a fraction longer
/// than `MAX_FRACTION_DIGITS`. It is not correctly rounded (`2.3892` is one double off), so
/// `str::parse` would change some probabilities.
fn lightgbm_atof(s: &str) -> Option<f64> {
    let (b, mut i) = (s.as_bytes(), 0);
    let sign = if b.first() == Some(&b'-') { -1.0 } else { 1.0 };
    if matches!(b.first(), Some(b'-' | b'+')) {
        i += 1;
    }
    let mut value = digits(b, &mut i).iter().fold(0.0, |v, &d| v * 10.0 + f64::from(d));
    if b.get(i) == Some(&b'.') {
        i += 1;
        let fraction = digits(b, &mut i);
        value += fraction.iter().fold(0.0, |r, &d| f64::from(d) + r * 10.0) / POW10.get(fraction.len())?;
    }
    let (mut scale, mut divide) = (1.0, false);
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        divide = b.get(i) == Some(&b'-');
        if matches!(b.get(i), Some(b'-' | b'+')) {
            i += 1;
        }
        let mut e =
            digits(b, &mut i).iter().fold(0u32, |e, &d| e.saturating_mul(10).saturating_add(d.into()));
        e = e.min(308);
        for (step, factor) in [(50, 1e50), (8, 1e8), (1, 10.0)] {
            while e >= step {
                scale *= factor;
                e -= step;
            }
        }
    }
    Some(sign * if divide { value / scale } else { value * scale })
}

/// The values of the decimal digits at `b[*i..]`, moving `i` past them.
fn digits(b: &[u8], i: &mut usize) -> Vec<u8> {
    let start = *i;
    while b.get(*i).is_some_and(u8::is_ascii_digit) {
        *i += 1;
    }
    b[start..*i].iter().map(|d| d - b'0').collect()
}

fn parse_tree(block: &str) -> Result<Node, Error> {
    let kv = key_values(block);
    let get = |key| kv.get(key).copied().ok_or_else(|| invalid(format!("tree without {key}")));
    if kv.get("is_linear").is_some_and(|v| *v != "0") {
        return Err(Error::unsupported("linear trees"));
    }
    let num_leaves: usize = number(get("num_leaves")?)?;
    if num_leaves == 0 {
        return Err(invalid("tree without leaves"));
    }
    let leaf_value: Vec<f64> = numbers(get("leaf_value")?, num_leaves)?;
    if num_leaves == 1 {
        return Ok(Node::Leaf { value: leaf_value[0], index: 0 });
    }
    if num_leaves > 32768 {
        return Err(Error::unsupported("trees with more than 32768 leaves"));
    }
    let n = num_leaves - 1;
    let (cat_boundaries, cat_threshold) = match kv.get("cat_boundaries") {
        Some(b) => (numbers::<usize>(b, 0)?, numbers::<u32>(get("cat_threshold")?, 0)?),
        None => (vec![], vec![]),
    };
    let t = Tree {
        split_feature: numbers(get("split_feature")?, n)?,
        threshold: numbers(get("threshold")?, n)?,
        decision_type: numbers(get("decision_type")?, n)?,
        left_child: numbers(get("left_child")?, n)?,
        right_child: numbers(get("right_child")?, n)?,
        leaf_value,
        cat_boundaries,
        cat_threshold,
    };
    t.root()
}

struct Tree {
    split_feature: Vec<usize>,
    threshold: Vec<f64>,
    decision_type: Vec<u8>,
    left_child: Vec<i32>,
    right_child: Vec<i32>,
    leaf_value: Vec<f64>,
    cat_boundaries: Vec<usize>,
    cat_threshold: Vec<u32>,
}

impl Tree {
    /// The tree from its root. Children are leaves (`~leaf`) or later nodes, so building the
    /// nodes from last to first builds each node's children before it. A loop, not recursion:
    /// a tree may be a chain 32,767 nodes deep.
    fn root(&self) -> Result<Node, Error> {
        let mut built: Vec<Option<Node>> = self.left_child.iter().map(|_| None).collect();
        for i in (0..built.len()).rev() {
            let mut child = |c: i32| {
                let node = if c < 0 {
                    self.leaf_value.get(!c as usize).map(|&value| Node::Leaf { value, index: !c as u32 })
                } else if c as usize > i {
                    built.get_mut(c as usize).and_then(Option::take) // None if it has a parent already
                } else {
                    None
                };
                node.map(Box::new).ok_or_else(|| invalid(format!("node {i} has child {c}")))
            };
            let (left, right) = (child(self.left_child[i])?, child(self.right_child[i])?);
            built[i] = Some(self.split(i, left, right)?);
        }
        Ok(built[0].take().unwrap())
    }

    /// Split `u` with its children.
    fn split(&self, u: usize, left: Box<Node>, right: Box<Node>) -> Result<Node, Error> {
        let (feature, d) = (self.split_feature[u], self.decision_type[u]);
        if d & 1 == 0 {
            let missing = match (d >> 2) & 3 {
                0 => Missing::None,
                1 => Missing::Zero,
                2 => Missing::NaN,
                m => return Err(invalid(format!("missing type {m}"))),
            };
            let (threshold, default_left) = (self.threshold[u], d & 2 != 0);
            return Ok(Node::Num { feature, threshold, missing, default_left, left, right });
        }
        // categorical: the threshold indexes a bitset of the categories that go left
        let c = self.threshold[u] as usize;
        let words = self
            .cat_boundaries
            .get(c..c + 2)
            .and_then(|b| self.cat_threshold.get(b[0]..b[1]))
            .ok_or_else(|| invalid(format!("no category set {c}")))?;
        let cats =
            (0..32 * words.len() as u32).filter(|&k| words[k as usize / 32] >> (k % 32) & 1 == 1).collect();
        Ok(Node::Cat { feature, cats, left, right })
    }
}

fn invalid(what: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("invalid model: {what}"))
}

fn key_values(block: &str) -> HashMap<&str, &str> {
    block.lines().map(|line| line.split_once('=').unwrap_or((line, ""))).collect()
}

fn number<T: FromStr>(s: &str) -> Result<T, Error> {
    s.parse().map_err(|_| invalid(format!("cannot read number {s:?}")))
}

/// Space-separated numbers; exactly `n` of them unless `n` is 0.
fn numbers<T: FromStr>(s: &str, n: usize) -> Result<Vec<T>, Error> {
    let v: Vec<T> = s.split(' ').filter(|w| !w.is_empty()).map(number).collect::<Result<_, _>>()?;
    if n != 0 && v.len() != n {
        return Err(invalid(format!("{} numbers where {n} are expected", v.len())));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=poisson
feature_names=a b
feature_infos=none none
tree_sizes=300
";

    /// `x0 <= 0.5 ? (x1 is category 1 ? 1.0 : 2.0) : 3.0`; NaN in x0 counts as 0.
    const TREE: &str = "Tree=0
num_leaves=3
num_cat=1
split_feature=0 1
threshold=0.5 0
decision_type=2 1
left_child=1 -1
right_child=-3 -2
leaf_value=1 2 3
cat_boundaries=0 1
cat_threshold=2
is_linear=0
shrinkage=1";

    /// A model file with the given tree blocks, as LightGBM lays it out.
    fn model(trees: &[&str]) -> String {
        format!("{HEADER}\n{}\n\nend of trees\n\nfeature_importances:\na=1\n", trees.join("\n\n"))
    }

    /// `text` with the line `key=...` replaced by `key=value`, or removed if `value` is None.
    fn set(text: &str, key: &str, value: Option<&str>) -> String {
        let line = |l: &str| match l.split_once('=') {
            Some((k, _)) if k == key => value.map(|v| format!("{key}={v}")),
            _ => Some(l.to_string()),
        };
        text.lines().filter_map(line).collect::<Vec<_>>().join("\n") + "\n"
    }

    fn predict(m: &Model, x: &[f64], raw_score: bool) -> Vec<f64> {
        let mut out = vec![0.0; x.len() / 2 * m.num_class];
        m.predict(x, true, &mut out, 0..m.forest.n_trees() / m.num_class, raw_score).unwrap();
        out
    }

    #[test]
    fn reads_a_model_and_predicts() {
        let m = Model::parse(&model(&[TREE])).unwrap();
        assert_eq!((m.forest.n_features(), m.forest.n_trees()), (2, 1));
        assert_eq!(m.feature_names, ["a", "b"]);
        assert_eq!(m.output.clone(), Ok(Output::Exp));
        let x = [0.2, 1.0, 0.2, 2.0, 0.7, 1.0, f64::NAN, 1.9];
        assert_eq!(predict(&m, &x, true), [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(predict(&m, &x, false), [1f64.exp(), 2f64.exp(), 3f64.exp(), 1f64.exp()]);
        let mut leaf = vec![-1; 4];
        m.forest.predict_leaf(&x, true, &mut leaf, 0..1);
        assert_eq!(leaf, [0, 1, 2, 0]); // LightGBM's leaf numbers, not the packed order
    }

    #[test]
    fn multiclass_models() {
        // 2 classes, 2 iterations: trees 0 and 2 are class 0's, trees 1 and 3 class 1's
        let single = |t, v| {
            format!(
                "Tree={t}\nnum_leaves=1\nnum_cat=0\nsplit_feature=\nthreshold=\ndecision_type=\n\
                     left_child=\nright_child=\nleaf_value={v}\nis_linear=0\nshrinkage=1"
            )
        };
        let trees =
            [single(0, "0.5"), TREE.to_string(), single(2, "-0.25"), TREE.replace("Tree=0", "Tree=3")];
        let text = set(
            &set(&model(&trees.each_ref().map(String::as_str)), "num_class", Some("2")),
            "num_tree_per_iteration",
            Some("2"),
        );
        let softmax = Model::parse(&set(&text, "objective", Some("multiclass num_class:2"))).unwrap();
        assert_eq!((softmax.num_class, softmax.output.clone()), (2, Ok(Output::Softmax)));
        let x = [0.2, 1.0, 0.7, 1.0]; // tree 1 (and 3): leaf values 1 and 3
        assert_eq!(predict(&softmax, &x, true), [0.25, 2.0, 0.25, 6.0]);
        let p = |a: f64, b: f64| [(a - b).exp() / ((a - b).exp() + 1.0), 1.0 / ((a - b).exp() + 1.0)];
        assert_eq!(predict(&softmax, &x, false), [p(0.25, 2.0), p(0.25, 6.0)].concat());
        // the second iteration only
        let mut out = vec![0.0; 4];
        softmax.predict(&x, true, &mut out, 1..2, true).unwrap();
        assert_eq!(out, [-0.25, 1.0, -0.25, 3.0]);
        let ova =
            Model::parse(&set(&text, "objective", Some("multiclassova num_class:2 sigmoid:0.5"))).unwrap();
        let s = |v: f64| 1.0 / (1.0 + (-0.5 * v).exp());
        assert_eq!(predict(&ova, &x, false), [s(0.25), s(2.0), s(0.25), s(6.0)]);
    }

    #[test]
    fn softmax_as_lightgbm() {
        // the largest score is subtracted before exp, so large scores do not overflow
        let mut v = [1000.0, 999.0, 1000.0];
        softmax(&mut v);
        let e = (-1f64).exp();
        let sum = 1.0 + e + 1.0; // in LightGBM's order
        assert_eq!(v, [1.0 / sum, e / sum, 1.0 / sum]);
        let mut one = [-3.0];
        softmax(&mut one);
        assert_eq!(one, [1.0]);
    }

    #[test]
    fn reads_single_leaf_trees_and_no_trees() {
        let single = "Tree=0\nnum_leaves=1\nnum_cat=0\nsplit_feature=\nsplit_gain=\nthreshold=\n\
                      decision_type=\nleft_child=\nright_child=\nleaf_value=0.25\nis_linear=0\nshrinkage=1";
        let m = Model::parse(&model(&[single, TREE])).unwrap();
        assert_eq!(predict(&m, &[0.7, 0.0], true), [3.25]);
        let mut leaf = vec![-1; 2];
        m.forest.predict_leaf(&[0.7, 0.0], true, &mut leaf, 0..2);
        assert_eq!(leaf, [0, 2]);
        let empty = Model::parse(&format!("{HEADER}\nend of trees\n")).unwrap();
        assert_eq!(predict(&empty, &[0.7, 0.0], true), [0.0]);
    }

    #[test]
    fn decodes_category_sets_over_several_words() {
        let tree = set(&set(TREE, "cat_boundaries", Some("0 3")), "cat_threshold", Some("2 0 1"));
        let Node::Num { left, .. } = &parse_tree(&tree).unwrap() else { panic!() };
        let Node::Cat { cats, .. } = &**left else { panic!() };
        assert_eq!(cats, &[1, 64]);
    }

    #[test]
    fn output_transformations() {
        let cases = [
            ("regression", Some(Output::Identity)),
            ("regression_l1", Some(Output::Identity)),
            ("quantile", Some(Output::Identity)),
            ("huber", Some(Output::Identity)),
            ("poisson", Some(Output::Exp)),
            ("gamma", Some(Output::Exp)),
            ("tweedie", Some(Output::Exp)),
            ("binary sigmoid:1", Some(Output::Sigmoid(1.0))),
            ("multiclass num_class:3", Some(Output::Softmax)),
            ("multiclassova num_class:3 sigmoid:1", Some(Output::Sigmoid(1.0))),
            ("multiclassova num_class:3 sigmoid:2.3892", lightgbm_atof("2.3892").map(Output::Sigmoid)),
            ("binary sigmoid:0.5", Some(Output::Sigmoid(0.5))),
            ("binary sigmoid:0.1234567890123456789012", Some(Output::Sigmoid(0.12345678901234568))),
            ("binary sigmoid:0.12345678901234567890123", None),
            ("cross_entropy", Some(Output::Logistic)),
            ("regression sqrt", Some(Output::SignedSquare)),
            ("regression_l1 sqrt", Some(Output::SignedSquare)),
            ("fair sqrt", Some(Output::SignedSquare)),
            ("quantile sqrt", Some(Output::SignedSquare)),
            ("mape sqrt", Some(Output::SignedSquare)),
            // words LightGBM 4.x does not write for the objective, also twice or in another class count
            ("huber sqrt", None),
            ("poisson sqrt", None),
            ("tweedie tweedie_variance_power:1.3", None),
            ("quantile alpha:0.8", None),
            ("regression foo", None),
            ("regression sqrt sqrt", None),
            ("regression sqrt:1", None),
            ("cross_entropy sigmoid:1", None),
            ("binary sigmoid:1 sigmoid:2", None),
            ("binary num_class:1 sigmoid:1", None),
            ("multiclass num_class:3 sigmoid:1", None),
            ("multiclass num_class:2", None),
            ("multiclass num_class:4", None),
            ("multiclassova num_class:2 sigmoid:1", None),
            ("multiclassova num_class:3 sigmoid:1 sqrt", None),
            ("cross_entropy_lambda", None),
            ("lambdarank", None),
            ("none", None),
        ];
        for (objective, expected) in cases {
            assert_eq!(output(objective, 3).ok(), expected, "{objective}");
        }
    }

    #[test]
    fn signed_square_output() {
        let tree = set(TREE, "leaf_value", Some("-1.5 2 0"));
        let m = Model::parse(&set(&model(&[&tree, &tree]), "objective", Some("regression_l1 sqrt"))).unwrap();
        let x = [0.2, 1.0, 0.2, 2.0, 0.7, 1.0];
        assert_eq!(predict(&m, &x, true), [-3.0, 4.0, 0.0]);
        assert_eq!(predict(&m, &x, false), [-9.0, 16.0, 0.0]);
    }

    #[test]
    fn random_forest_averages_predictions_not_raw_scores() {
        let tree = set(TREE, "leaf_value", Some("1 2 4"));
        let text = model(&[&tree, &tree, &set(TREE, "leaf_value", Some("0 0 0"))]);
        let text =
            set(&text, "objective", Some("regression")).replace("tree_sizes", "average_output\ntree_sizes");
        let m = Model::parse(&text).unwrap();
        assert!(m.average);
        let x = [0.2, 1.0, 0.2, 2.0, 0.7, 1.0];
        assert_eq!(predict(&m, &x, true), [2.0, 4.0, 8.0]);
        assert_eq!(predict(&m, &x, false), [2.0 / 3.0, 4.0 / 3.0, 8.0 / 3.0]);
        let mut out = vec![0.0; 3];
        m.predict(&x, true, &mut out, 0..2, false).unwrap();
        assert_eq!(out, [1.0, 2.0, 4.0]);
        m.predict(&x, true, &mut out, 1..1, false).unwrap(); // no trees: 0 / 0, as LightGBM
        assert!(out.iter().all(|v| v.is_nan()));
        m.predict(&x, true, &mut out, 1..1, true).unwrap();
        assert_eq!(out, [0.0; 3]);
    }

    #[test]
    fn sigmoid_output() {
        let m = Model::parse(&set(&model(&[TREE]), "objective", Some("binary sigmoid:0.5"))).unwrap();
        let p = |s: f64| 1.0 / (1.0 + (-0.5 * s).exp());
        assert_eq!(predict(&m, &[0.2, 1.0, 0.7, 1.0], false), [p(1.0), p(3.0)]);
    }

    #[test]
    fn reads_the_sigmoid_as_lightgbm_does() {
        // LightGBM's reading differs from the correctly rounded one by a double for "2.3892"
        let correct = "2.3892".parse::<f64>().unwrap();
        assert_eq!(lightgbm_atof("2.3892"), Some(f64::from_bits(correct.to_bits() - 1)));
        let cases =
            [("1", 1.0), ("0.5", 0.5), ("+2", 2.0), ("-1.5", -1.5), ("1e-07", 1e-7), ("2.5E+3", 2500.0)];
        for (s, expected) in cases {
            assert_eq!(lightgbm_atof(s), Some(expected), "{s}");
        }
        assert_eq!(lightgbm_atof(&format!("0.{}", "1".repeat(23))), None);
    }

    #[test]
    fn refuses_unsupported_models() {
        let cases = [
            ("version 3", set(&model(&[TREE]), "version", Some("v3"))),
            ("num_tree_per_iteration other than num_class", set(&model(&[TREE]), "num_class", Some("3"))),
            ("linear tree", model(&[&set(TREE, "is_linear", Some("1"))])),
            (
                "256 categories on one feature",
                model(&[&set(TREE, "cat_threshold", Some(&["4294967295"; 8].join(" ")))
                    .replace("cat_boundaries=0 1", "cat_boundaries=0 8")]),
            ),
        ];
        for (what, text) in cases {
            assert!(matches!(Model::parse(&text), Err(Error::Unsupported(_))), "{what}");
        }
    }

    #[test]
    fn rejects_malformed_models_without_panicking() {
        let tree = |key, value| model(&[&set(TREE, key, value)]);
        let cases = [
            ("no max_feature_idx", set(&model(&[TREE]), "max_feature_idx", None)),
            ("no classes", set(&model(&[TREE]), "num_class", Some("0"))),
            ("no leaf_value", tree("leaf_value", None)),
            ("too few leaf values", tree("leaf_value", Some("1 2"))),
            ("no leaves", tree("num_leaves", Some("0"))),
            ("not a number", tree("threshold", Some("abc 0"))),
            ("child loops back", tree("left_child", Some("0 -1"))),
            ("child out of range", tree("left_child", Some("5 -1"))),
            ("leaf out of range", tree("right_child", Some("-9 -2"))),
            ("both children are node 1", tree("right_child", Some("1 -2"))),
            ("unknown missing type", tree("decision_type", Some("14 1"))),
            ("category set out of range", tree("threshold", Some("0.5 4"))),
            ("feature out of range", tree("split_feature", Some("0 7"))),
            ("binary without sigmoid", set(&model(&[TREE]), "objective", Some("binary"))),
            ("binary with sigmoid 0", set(&model(&[TREE]), "objective", Some("binary sigmoid:0"))),
            (
                "multiclassova without sigmoid",
                set(&model(&[TREE]), "objective", Some("multiclassova num_class:1")),
            ),
            ("multiclass without num_class", set(&model(&[TREE]), "objective", Some("multiclass"))),
            (
                "multiclassova without num_class",
                set(&model(&[TREE]), "objective", Some("multiclassova sigmoid:1")),
            ),
        ];
        for (what, text) in cases {
            assert!(matches!(Model::parse(&text), Err(Error::Invalid(_))), "{what}");
        }
    }
}
