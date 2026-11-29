//! Packed forest, input binning and the scalar kernel.
//!
//! Each input value of a column the model splits on is binned once to a byte, with LightGBM's rules:
//! - numerical: the number of the feature's thresholds below the value, so the split
//!   `x <= T[k]` is exactly `bin <= k`; or `MISSING`, which goes to the split's default side;
//! - categorical: the position of the category among the feature's categories (those in
//!   any of its splits' sets), or `NO_CAT` (goes right) if it is none of them.
//!
//! `MISSING` and `NO_CAT` are the same byte, 255: numerical bins are at most 254 (254
//! thresholds), category positions at most 254, and the kernels test for `MISSING` only on
//! numerical splits. A categorical split never has bit 255 set, so `NO_CAT` goes right.
//!
//! Each column the model splits on gets a slot for each binning rule its splits use (numerical
//! with one missing-value mode, or categorical), slots 0, 1, ... in column order; a column with
//! splits of two rules (from continued training) is binned twice. Columns it never splits on are
//! not read. Bins are stored per block of at most `BLOCK` rows, slot by slot: the bin
//! of slot `s` and row `r` is at `(s << bits) + r`, where `1 << bits` is the block's rows rounded up
//! to a power of two, so a tree reads only the slots it splits on.
//!
//! Each node is one `u64`. Low half: slot (bits 0..8), index of the first child (8..24), flags
//! `WIDE`, `CAT`, `LEAF`, `DEFAULT_LEFT`. High half: the threshold bin of a numerical split, the
//! bitset of the category positions that go left, or LightGBM's index of a leaf. Children are
//! adjacent, so the next node is `first + go_right`.
//!
//! A feature with more than 32 categories marks its splits `CAT | WIDE`: their high half is the
//! index of their 256-bit set in `Forest::sets` (8 words). Category positions are at most 254,
//! so bit 255 (`NO_CAT`) is never set and every bin indexes a word within the set.

use crate::Error;
use crate::avx512::Avx512;
use rayon::prelude::*;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

pub const MAX_FEATURES: usize = 256; // slots: columns used in splits, once per binning rule
pub const MAX_THRESHOLDS: usize = 254; // per feature
pub const MAX_CATEGORIES: usize = 255; // per feature
const INLINE_CATEGORIES: usize = 32; // more: the split's set is in `Forest::sets`
pub(crate) const SET_WORDS: usize = 1 << SET_WORDS_BITS; // u32 words per set in `Forest::sets`
pub(crate) const SET_WORDS_BITS: u32 = 3;
pub(crate) const SLOT_MASK: u32 = 0xFF; // node bits 0..8
pub(crate) const FIRST_SHIFT: u32 = 8; // node bits 8..24: the first child
pub(crate) const FIRST_MASK: u32 = 0xFFFF;
pub(crate) const WIDE: u32 = 1 << 27;
pub(crate) const CAT: u32 = 1 << 28;
pub(crate) const LEAF: u32 = 1 << 29;
pub(crate) const DEFAULT_LEFT: u32 = 1 << 30;
pub(crate) const MISSING: u8 = 255; // numerical splits
const NO_CAT: u8 = 255; // categorical splits
pub(crate) const BLOCK: usize = 1 << BLOCK_BITS; // most rows per block
pub(crate) const BLOCK_BITS: u32 = 12;
const MIN_BLOCK: usize = 256; // fewest rows per block when rows are split among threads
/// LightGBM reads inputs within ±ZERO as 0 (`small_as_zero` below), except in its CSR path, and
/// counts them as missing in missing type Zero.
const ZERO: f64 = 1e-35f32 as f64;

/// Which numerical values count as missing (LightGBM's `MissingType`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Missing {
    /// None: NaN is read as 0.
    None,
    /// NaN and 0.
    Zero,
    /// NaN.
    NaN,
}

/// A decision tree, as given to [`Forest::new`].
pub enum Node {
    /// A leaf's value and its index in LightGBM's model (for `pred_leaf`).
    Leaf { value: f64, index: u32 },
    /// Goes left iff `x <= threshold`, or iff `default_left` if `x` is missing.
    Num {
        feature: usize,
        threshold: f64,
        missing: Missing,
        default_left: bool,
        left: Box<Node>,
        right: Box<Node>,
    },
    /// Goes left iff `x`, truncated to an integer, is one of `cats`.
    Cat { feature: usize, cats: Vec<u32>, left: Box<Node>, right: Box<Node> },
}

impl Node {
    fn split(&self) -> Option<(usize, &Node, &Node)> {
        match self {
            Node::Leaf { .. } => None,
            Node::Num { feature, left, right, .. } | Node::Cat { feature, left, right, .. } => {
                Some((*feature, left, right))
            }
        }
    }
}

/// Frees a tree with a loop instead of recursion, so a chain 32,767 nodes deep fits on the stack:
/// each node's children are moved to `stack` (a leaf left in their place) before it is freed.
impl Drop for Node {
    fn drop(&mut self) {
        let mut stack = vec![];
        let detach = |n: &mut Node, stack: &mut Vec<Box<Node>>| {
            if let Node::Num { left, right, .. } | Node::Cat { left, right, .. } = n {
                for child in [left, right] {
                    stack.push(std::mem::replace(child, Box::new(Node::Leaf { value: 0.0, index: 0 })));
                }
            }
        };
        detach(self, &mut stack);
        while let Some(mut n) = stack.pop() {
            detach(&mut n, &mut stack);
        }
    }
}

/// How a slot bins its column: the rule of the splits that read it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Rule {
    Num(Missing),
    Cat,
}

#[derive(Clone)]
enum Feature {
    Num { thresholds: Vec<f64>, missing: Missing }, // thresholds sorted, unique
    Cat(Vec<u32>),                                  // categories in any split's set, sorted, unique
}

impl Feature {
    /// The feature of the split `n` alone, or None for a leaf.
    fn of(n: &Node) -> Option<Feature> {
        match n {
            Node::Leaf { .. } => None,
            Node::Num { threshold, missing, .. } => {
                Some(Feature::Num { thresholds: vec![*threshold], missing: *missing })
            }
            Node::Cat { cats, .. } => Some(Feature::Cat(cats.clone())),
        }
    }

    fn rule(&self) -> Rule {
        match self {
            Feature::Num { missing, .. } => Rule::Num(*missing),
            Feature::Cat(_) => Rule::Cat,
        }
    }

    /// Adds the thresholds or categories of `other`, a feature of the same rule.
    fn merge(&mut self, other: Feature) {
        match (self, other) {
            (Feature::Num { thresholds: a, .. }, Feature::Num { thresholds: b, .. }) => a.extend(b),
            (Feature::Cat(a), Feature::Cat(b)) => a.extend(b),
            _ => unreachable!("features of one rule are of one kind"),
        }
    }
}

pub struct Forest {
    n_features: usize,
    keys: Vec<(usize, Rule)>, // the column and binning rule of each slot, sorted
    slots: Vec<Feature>,      // the feature of each slot
    roots: Vec<usize>,
    nodes: Vec<u64>,
    leaves: Vec<f64>, // value of each leaf node, 0 for splits
    sets: Vec<u32>,   // category sets of `WIDE` splits, `SET_WORDS` words each
}

impl Forest {
    pub fn new(n_features: usize, trees: &[Node]) -> Result<Self, Error> {
        let mut features: BTreeMap<(usize, Rule), Feature> = BTreeMap::new();
        let mut stack: Vec<&Node> = trees.iter().collect();
        while let Some(n) = stack.pop() {
            let (Some((f, l, r)), Some(feature)) = (n.split(), Feature::of(n)) else { continue };
            if f >= n_features {
                return Err(Error::Invalid(format!(
                    "split on feature {f}, but the model has {n_features} features"
                )));
            }
            match features.entry((f, feature.rule())) {
                Entry::Vacant(e) => {
                    e.insert(feature);
                }
                Entry::Occupied(mut e) => e.get_mut().merge(feature),
            }
            stack.extend([l, r]);
        }
        for (&(f, _), feature) in features.iter_mut() {
            match feature {
                Feature::Num { thresholds: t, .. } => {
                    t.sort_by(f64::total_cmp);
                    t.dedup();
                    if t.len() > MAX_THRESHOLDS {
                        let n = t.len();
                        return Err(Error::unsupported(format!(
                            "feature {f} has {n} thresholds, at most {MAX_THRESHOLDS}"
                        )));
                    }
                }
                Feature::Cat(c) => {
                    c.sort_unstable();
                    c.dedup();
                    if c.len() > MAX_CATEGORIES {
                        let n = c.len();
                        return Err(Error::unsupported(format!(
                            "feature {f} has {n} categories in its splits, at most {MAX_CATEGORIES}"
                        )));
                    }
                }
            }
        }
        if features.len() > MAX_FEATURES {
            let n = features.len();
            return Err(Error::unsupported(format!(
                "{n} features used in splits (a feature with splits of two kinds or missing-value \
                 types counts twice), at most {MAX_FEATURES}"
            )));
        }
        let (keys, slots) = features.into_iter().unzip();
        let mut forest =
            Forest { n_features, keys, slots, roots: vec![], nodes: vec![], leaves: vec![], sets: vec![] };
        for tree in trees {
            forest.pack(tree)?;
        }
        Ok(forest)
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn n_trees(&self) -> usize {
        self.roots.len()
    }

    /// Appends `tree` in breadth-first order, so that siblings are adjacent.
    fn pack(&mut self, tree: &Node) -> Result<(), Error> {
        let root = self.nodes.len();
        self.roots.push(root);
        self.nodes.push(0);
        self.leaves.push(0.0);
        let mut queue = VecDeque::from([(tree, root)]);
        while let Some((n, i)) = queue.pop_front() {
            let (mut lo, hi) = match n {
                Node::Leaf { value, index } => {
                    self.leaves[i] = *value;
                    (LEAF, *index)
                }
                Node::Num { feature, threshold, missing, default_left, .. } => {
                    let s = self.keys.binary_search(&(*feature, Rule::Num(*missing))).unwrap();
                    let Feature::Num { thresholds, .. } = &self.slots[s] else { unreachable!() };
                    let k = thresholds.partition_point(|t| t < threshold) as u32;
                    (s as u32 | if *default_left { DEFAULT_LEFT } else { 0 }, k)
                }
                Node::Cat { feature, cats, .. } => {
                    let s = self.keys.binary_search(&(*feature, Rule::Cat)).unwrap();
                    let Feature::Cat(all) = &self.slots[s] else { unreachable!() };
                    let positions = cats.iter().map(|c| all.binary_search(c).unwrap());
                    if all.len() <= INLINE_CATEGORIES {
                        (s as u32 | CAT, positions.fold(0, |m, p| m | 1 << p))
                    } else {
                        let at = self.sets.len();
                        if at + SET_WORDS > i32::MAX as usize {
                            return Err(Error::unsupported("too many categorical splits"));
                        }
                        self.sets.resize(at + SET_WORDS, 0);
                        positions.for_each(|p| self.sets[at + p / 32] |= 1 << (p % 32));
                        (s as u32 | CAT | WIDE, (at / SET_WORDS) as u32)
                    }
                }
            };
            if let Some((_, l, r)) = n.split() {
                let first = self.nodes.len() - root;
                if first + 1 > FIRST_MASK as usize {
                    return Err(Error::unsupported("trees with more than 65535 nodes"));
                }
                lo |= (first as u32) << FIRST_SHIFT;
                self.nodes.extend([0, 0]);
                self.leaves.extend([0.0, 0.0]);
                queue.extend([(l, root + first), (r, root + first + 1)]);
            }
            self.nodes[i] = lo as u64 | (hi as u64) << 32;
        }
        Ok(())
    }

    /// Writes to `bins` the bins of the rows of `x` (at most `1 << bits`), slot by slot,
    /// `1 << bits` bytes per slot; 3 bytes of padding at the end, as SIMD reads 4 bytes. Bytes
    /// after a slot's rows keep what `bins` held: the kernels read only the rows of `x`.
    fn bin_block(&self, x: &[f64], small_as_zero: bool, bits: u32, bins: &mut Vec<u8>) {
        bins.resize((self.slots.len() << bits) + 3, 0);
        for (r, row) in x.chunks(self.n_features.max(1)).enumerate() {
            for (s, (feature, &(c, _))) in self.slots.iter().zip(&self.keys).enumerate() {
                bins[(s << bits) + r] = bin(feature, row[c], small_as_zero);
            }
        }
    }

    /// Raw scores of each row of the row-major matrix `x`, `width` per row: score `c` is the sum
    /// of the leaf values of the trees `t` in `trees` with `t % width == c`, added in tree order
    /// as LightGBM does; values within ±`ZERO` read as 0 if `small_as_zero`. Runs on rayon's
    /// current thread pool, or on the calling thread if `x` has at most `BLOCK` rows.
    pub fn predict_raw(
        &self,
        x: &[f64],
        small_as_zero: bool,
        out: &mut [f64],
        trees: Range<usize>,
        width: usize,
    ) {
        out.fill(0.0);
        let first = trees.start;
        self.for_each_tree(x, small_as_zero, out, width, trees, |block, k, root, leaf_of| {
            let (leaves, c) = (&self.leaves[root..], (first + k) % width);
            for (row, &l) in block.chunks_mut(width).zip(leaf_of) {
                row[c] += leaves[l as usize];
            }
        });
    }

    /// LightGBM's index of the leaf each row of `x` reaches in each of `trees`: row-major,
    /// `trees.len()` per row. Runs on rayon's current thread pool, or on the calling thread if `x`
    /// has at most `BLOCK` rows.
    pub fn predict_leaf(&self, x: &[f64], small_as_zero: bool, out: &mut [i32], trees: Range<usize>) {
        let width = trees.len();
        if width == 0 {
            return;
        }
        self.for_each_tree(x, small_as_zero, out, width, trees, |block, k, root, leaf_of| {
            for (row, &l) in block.chunks_mut(width).zip(leaf_of) {
                row[k] = (self.nodes[root + l as usize] >> 32) as i32;
            }
        });
    }

    /// For each block of rows of `x` and each of `trees` in order: `f(out, k, root, leaf_of)`
    /// with the block's part of `out` (`width` per row), the tree's position `k` in `trees`,
    /// its root and the node (counted from the root) of the leaf each row reaches.
    fn for_each_tree<T: Send>(
        &self,
        x: &[f64],
        small_as_zero: bool,
        out: &mut [T],
        width: usize,
        trees: Range<usize>,
        f: impl Fn(&mut [T], usize, usize, &[u32]) + Sync,
    ) {
        let nf = self.n_features;
        assert_eq!(
            x.len() * width,
            out.len() * nf,
            "x must have one row of {nf} features per {width} outputs"
        );
        let simd = Avx512::detect();
        let rows = out.len() / width;
        let block_rows = block_rows(rows, rayon::current_num_threads());
        let bits = block_rows.next_power_of_two().trailing_zeros();
        // `bins` and `leaf_of` are reused from block to block, so each thread allocates them once
        let block = |(bins, leaf_of): &mut (Vec<u8>, Vec<u32>), (out, x): (&mut [T], &[f64])| {
            let n = out.len() / width;
            self.bin_block(x, small_as_zero, bits, bins);
            leaf_of.resize(n, 0); // every row's leaf is written for each tree below
            for (k, &root) in self.roots[trees.clone()].iter().enumerate() {
                let tree = &self.nodes[root..];
                if is_leaf(tree[0]) {
                    leaf_of.fill(0);
                } else if let Some(s) = simd {
                    s.leaves(tree, &self.sets, bins, bits, leaf_of);
                } else {
                    for (r, l) in leaf_of.iter_mut().enumerate() {
                        *l = leaf_scalar(tree, &self.sets, bins, bits, r);
                    }
                }
                f(out, k, root, leaf_of);
            }
        };
        match rows {
            0 => {}
            n if n <= BLOCK => block(&mut Default::default(), (out, x)), // one block: on the calling thread
            _ => out
                .par_chunks_mut(block_rows * width)
                .zip(x.par_chunks(block_rows * nf.max(1)))
                .for_each_init(Default::default, block),
        }
    }
}

/// Rows per block for `rows` rows on `threads` threads. Up to `BLOCK` rows: one block. More:
/// blocks of equal size, at most `BLOCK` rows, as few as possible but a multiple of `threads`, so
/// that every thread gets the same work; at least `MIN_BLOCK` rows, as smaller blocks cost more
/// per row than another thread saves.
fn block_rows(rows: usize, threads: usize) -> usize {
    if rows <= BLOCK {
        return rows.max(1);
    }
    let threads = threads.max(1);
    let blocks = rows.div_ceil(BLOCK * threads) * threads;
    rows.div_ceil(blocks).max(MIN_BLOCK)
}

fn is_leaf(node: u64) -> bool {
    node as u32 & LEAF != 0
}

/// The bin of `v` for `feature`; `v` within ±`ZERO` reads as 0 if `small_as_zero`.
fn bin(feature: &Feature, v: f64, small_as_zero: bool) -> u8 {
    let v = if small_as_zero && v.abs() <= ZERO { 0.0 } else { v };
    match feature {
        // as LightGBM: truncate to int; NaN, negative and out of int range go right
        Feature::Cat(cats) if v > -1.0 && v < 2147483648.0 => {
            cats.binary_search(&(v as u32)).map_or(NO_CAT, |k| k as u8)
        }
        Feature::Cat(_) => NO_CAT,
        Feature::Num { thresholds, missing } => {
            let is_missing = match missing {
                Missing::None => false,
                Missing::Zero => v.is_nan() || v.abs() <= ZERO, // LightGBM's `IsZero`
                Missing::NaN => v.is_nan(),
            };
            let v = if v.is_nan() { 0.0 } else { v };
            if is_missing { MISSING } else { thresholds.partition_point(|&t| t < v) as u8 }
        }
    }
}

/// The node (counted from the root of `tree`) of the leaf that row `r` of the binned block reaches
/// (`1 << bits` bins per slot); `sets` holds the category sets of `WIDE` splits.
fn leaf_scalar(tree: &[u64], sets: &[u32], bins: &[u8], bits: u32, r: usize) -> u32 {
    let mut n = 0;
    loop {
        let (lo, hi) = (tree[n] as u32, (tree[n] >> 32) as u32);
        if lo & LEAF != 0 {
            return n as u32;
        }
        let d = bins[(((lo & SLOT_MASK) as usize) << bits) + r];
        let left = if lo & WIDE != 0 {
            sets[hi as usize * SET_WORDS + d as usize / 32] >> (d % 32) & 1 == 1
        } else if lo & CAT != 0 {
            hi.checked_shr(d as u32).is_some_and(|m| m & 1 == 1)
        } else if d == MISSING {
            lo & DEFAULT_LEFT != 0
        } else {
            d as u32 <= hi
        };
        n = ((lo >> FIRST_SHIFT) & FIRST_MASK) as usize + !left as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
        fn value(&mut self) -> f64 {
            const EDGE: [f64; 26] = [
                0.0,
                -0.0,
                ZERO,
                -ZERO,
                1e-36,
                -1e-36,
                -0.5,
                -0.99,
                -1.0,
                31.0,
                31.9,
                32.0,
                33.0,
                99.5,
                249.0,
                254.0,
                255.0,
                256.0,
                65536.0,
                2147483647.0,
                2147483648.0,
                4294967296.0,
                1e10,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ];
            match self.next(4) {
                0 => EDGE[self.next(EDGE.len() as u64) as usize],
                1 => self.next(270) as f64 - 4.0,
                _ => (self.next(4000) as f64 - 2000.0) / 100.0,
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Kind {
        /// Categorical: with all of `CATS` (wide), or only every eighth of them (32, inline).
        Cat {
            wide: bool,
        },
        Num(Missing),
    }

    /// Feature kinds of `n` columns.
    fn kinds(rng: &mut Rng, n: usize) -> Vec<Kind> {
        let all = [
            Kind::Cat { wide: false },
            Kind::Cat { wide: true },
            Kind::Num(Missing::None),
            Kind::Num(Missing::Zero),
            Kind::Num(Missing::NaN),
        ];
        (0..n).map(|_| all[rng.next(5) as usize]).collect()
    }

    /// The categories of a categorical feature: small ones and some far apart.
    const CATS: [u32; MAX_CATEGORIES] = {
        let mut c = [0; MAX_CATEGORIES];
        let big = [255, 256, 1000, 65536, 2147483647];
        let mut i = 0;
        while i < MAX_CATEGORIES {
            c[i] = if i < MAX_CATEGORIES - 5 { i as u32 } else { big[i + 5 - MAX_CATEGORIES] };
            i += 1;
        }
        c
    };

    /// A random tree that splits on the columns `used`. Some splits of a column are of another
    /// kind than `kinds` gives it, if `used` is small enough for a slot per kind.
    fn tree(rng: &mut Rng, depth: u32, kinds: &[Kind], used: &[usize]) -> Node {
        if depth == 0 || rng.next(5) == 0 {
            return Node::Leaf { value: rng.value().clamp(-5.0, 5.0) / 3.0, index: rng.next(1000) as u32 };
        }
        let feature = used[rng.next(used.len() as u64) as usize];
        let (left, right) =
            (Box::new(tree(rng, depth - 1, kinds, used)), Box::new(tree(rng, depth - 1, kinds, used)));
        let kind = if used.len() <= MAX_FEATURES / 5 && rng.next(8) == 0 {
            self::kinds(rng, 1)[0]
        } else {
            kinds[feature]
        };
        match kind {
            Kind::Cat { wide } => {
                let cats = (0..MAX_CATEGORIES)
                    .filter(|&i| (wide || i % 8 == 6) && rng.next(2) == 0)
                    .map(|i| CATS[i])
                    .collect();
                Node::Cat { feature, cats, left, right }
            }
            Kind::Num(missing) => {
                let threshold = match rng.next(10) {
                    0 => ZERO,
                    1 => -ZERO,
                    _ => (rng.next(MAX_THRESHOLDS as u64 - 2) as f64 - 120.0) / 6.0,
                };
                Node::Num { feature, threshold, missing, default_left: rng.next(2) == 0, left, right }
            }
        }
    }

    /// LightGBM's `Tree::Decision` on the raw value, after its predictor's rounding to zero if
    /// `small_as_zero`. Returns the leaf's value and index.
    fn eval(n: &Node, x: &[f64], small_as_zero: bool) -> (f64, u32) {
        let value = |f: usize| if small_as_zero && x[f].abs() <= ZERO { 0.0 } else { x[f] };
        match n {
            Node::Leaf { value, index } => (*value, *index),
            Node::Num { feature, threshold, missing, default_left, left, right } => {
                let mut v = value(*feature);
                if v.is_nan() && *missing != Missing::NaN {
                    v = 0.0;
                }
                let go_left = if (*missing == Missing::Zero && v.abs() <= ZERO)
                    || (*missing == Missing::NaN && v.is_nan())
                {
                    *default_left
                } else {
                    v <= *threshold
                };
                eval(if go_left { left } else { right }, x, small_as_zero)
            }
            Node::Cat { feature, cats, left, right } => {
                let v = value(*feature);
                // static_cast<int> on x86: i32::MIN for NaN and out of range
                let c = if v > -2147483649.0 && v < 2147483648.0 { v as i32 } else { i32::MIN };
                eval(if c >= 0 && cats.contains(&(c as u32)) { left } else { right }, x, small_as_zero)
            }
        }
    }

    #[test]
    fn matches_reference() {
        // CI sets this under the AVX-512 emulator so the SIMD comparison below cannot be skipped
        if std::env::var_os("FASTLEAVES_REQUIRE_AVX512").is_some() {
            assert!(Avx512::detect().is_some(), "FASTLEAVES_REQUIRE_AVX512 is set but AVX-512 is not used");
        }
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for i in 0..30 {
            // 1 to 320 columns; a third of them unused, the last ones only if they fit the slots
            let nf = [1, 12, 17, 200, 320][i % 5];
            let kinds = kinds(&mut rng, nf);
            let mut used: Vec<usize> = (0..nf).filter(|_| rng.next(3) != 0).take(MAX_FEATURES).collect();
            used.push(nf - 1);
            used.dedup();
            used.truncate(MAX_FEATURES);
            let trees: Vec<Node> = (0..30).map(|_| tree(&mut rng, 12, &kinds, &used)).collect();
            let forest = Forest::new(nf, &trees).unwrap();
            let small = i % 2 == 0; // LightGBM's dense and CSC inputs; its CSR inputs keep small values
            // more than `BLOCK` rows: blocks of `MIN_BLOCK` to `BLOCK` rows, depending on the threads
            let pool = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let pools = [pool(1), pool(3), pool(40)];
            for n in [0, 1, 15, 16, 17, 100, BLOCK + 5, 3 * BLOCK + 1] {
                let x: Vec<f64> = (0..n * nf).map(|_| rng.value()).collect();
                for pool in &pools[..if n > BLOCK { 3 } else { 1 }] {
                    // one score per row, and 3 (tree t adds to score t % 3) from trees 4..29
                    for (width, first, last) in [(1, 3, trees.len()), (3, 4, 29)] {
                        let mut out = vec![f64::NAN; n * width];
                        pool.install(|| forest.predict_raw(&x, small, &mut out, first..last, width));
                        for (row, got) in x.chunks(nf).zip(out.chunks(width)) {
                            for (c, got) in got.iter().enumerate() {
                                let mine = (first..last).filter(|t| t % width == c);
                                let want = mine.fold(0.0, |s, t| s + eval(&trees[t], row, small).0);
                                assert_eq!(got.to_bits(), want.to_bits());
                            }
                        }
                    }
                    let mut leaf = vec![-1; n * 7];
                    pool.install(|| forest.predict_leaf(&x, small, &mut leaf, 5..12));
                    for (row, got) in x.chunks(nf).zip(leaf.chunks(7)) {
                        let want: Vec<i32> =
                            trees[5..12].iter().map(|t| eval(t, row, small).1 as i32).collect();
                        assert_eq!(got, want);
                    }
                }
                // both kernels pick the same leaves, for each power-of-two block stride that fits
                let Some(simd) = Avx512::detect() else { continue };
                let rows = n.min(BLOCK);
                let fits = rows.next_power_of_two().trailing_zeros();
                let mut bins = vec![0xAB; 5]; // reused, as by `for_each_tree`: bytes of earlier strides stay
                for bits in [BLOCK_BITS, fits + 1, fits] {
                    let bits = bits.min(BLOCK_BITS);
                    forest.bin_block(&x[..rows * nf], small, bits, &mut bins);
                    for &root in &forest.roots {
                        let tree = &forest.nodes[root..];
                        if is_leaf(tree[0]) {
                            continue;
                        }
                        let mut got = vec![0; rows];
                        simd.leaves(tree, &forest.sets, &bins, bits, &mut got);
                        let want: Vec<u32> =
                            (0..rows).map(|r| leaf_scalar(tree, &forest.sets, &bins, bits, r)).collect();
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }

    #[test]
    fn block_rows_split_rows_evenly_among_threads() {
        assert_eq!(block_rows(0, 4), 1);
        assert_eq!(block_rows(BLOCK, 4), BLOCK); // one block, on the calling thread
        assert_eq!(block_rows(BLOCK + 1, 1), BLOCK / 2 + 1); // two blocks, 2049 and 2048 rows
        assert_eq!(block_rows(8192, 4), 2048);
        assert_eq!(block_rows(20_000, 4), 2500); // 8 blocks, not 4 full ones and a short one
        assert_eq!(block_rows(1 << 20, 4), BLOCK);
        assert_eq!(block_rows(1 << 20, 3), 4065); // 258 blocks
        assert_eq!(block_rows(8192, 64), MIN_BLOCK);
        assert_eq!(block_rows(10_000, 0), 3334); // 0 threads: as 1
    }

    #[test]
    fn rejects_unsupported_models() {
        let leaf = || Box::new(Node::Leaf { value: 1.0, index: 0 });
        let num = |feature, threshold, missing| Node::Num {
            feature,
            threshold,
            missing,
            default_left: false,
            left: leaf(),
            right: leaf(),
        };
        let cat = |feature, cats| Node::Cat { feature, cats, left: leaf(), right: leaf() };
        assert!(Forest::new(1000, &[num(999, 0.0, Missing::None)]).is_ok()); // unused columns are free
        let wide: Vec<Node> = (0..=MAX_FEATURES).map(|f| num(f, 0.0, Missing::None)).collect();
        assert!(Forest::new(MAX_FEATURES + 1, &wide).is_err());
        assert!(Forest::new(MAX_FEATURES + 1, &wide[1..]).is_ok());
        assert!(Forest::new(2, &[num(2, 0.0, Missing::None)]).is_err());
        // splits of several rules on one feature (continued training): a slot per rule
        let mixed = [
            num(0, 0.0, Missing::None),
            cat(0, vec![1]),
            num(0, 1.0, Missing::NaN),
            num(0, 2.0, Missing::Zero),
        ];
        assert_eq!(Forest::new(2, &mixed).unwrap().slots.len(), 4);
        let mut wide = wide;
        wide.pop();
        assert!(Forest::new(MAX_FEATURES, &wide).is_ok());
        wide.push(cat(0, vec![1])); // feature 0 takes a second slot
        assert!(Forest::new(MAX_FEATURES, &wide).is_err());
        let cats: Vec<u32> = (0..=MAX_CATEGORIES as u32).map(|c| c * 1000).collect();
        assert!(Forest::new(2, &[cat(1, cats[1..].to_vec())]).is_ok());
        assert!(Forest::new(2, &[cat(1, cats[1..].to_vec()), cat(1, vec![0])]).is_err());
        let many: Vec<Node> = (0..=MAX_THRESHOLDS).map(|i| num(0, i as f64, Missing::None)).collect();
        assert!(Forest::new(1, &many).is_err());
        assert!(Forest::new(1, &many[1..]).is_ok());
    }
}
