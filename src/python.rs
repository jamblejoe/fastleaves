//! Python module `fastleaves._core`; the user-facing API is in `python/fastleaves`.

use crate::Error;
use crate::forest::BLOCK;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::ops::Range;
use std::sync::{Arc, Mutex};

create_exception!(
    fastleaves,
    UnsupportedError,
    PyValueError,
    "A model, input or option fastleaves does not support."
);

fn py_err(e: Error) -> PyErr {
    match e {
        Error::Unsupported(m) => UnsupportedError::new_err(m),
        Error::Invalid(m) => PyValueError::new_err(m),
    }
}

#[pyclass(frozen)]
struct Model(crate::Model);

#[pymethods]
impl Model {
    #[new]
    fn new(text: &str) -> PyResult<Self> {
        crate::Model::parse(text).map(Model).map_err(py_err)
    }

    #[getter]
    fn num_features(&self) -> usize {
        self.0.forest.n_features()
    }

    #[getter]
    fn num_trees(&self) -> usize {
        self.0.forest.n_trees()
    }

    /// Classes, and trees per iteration.
    #[getter]
    fn num_class(&self) -> usize {
        self.0.num_class
    }

    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.0.feature_names.clone()
    }

    /// Writes into `out` (float64, `num_class` per row) the predictions for the C-contiguous float64
    /// matrix `x` from iterations `start..end`, on `num_threads` threads (0: all cores). Values
    /// within ±1e-35 read as 0 if `small_as_zero` (LightGBM's dense and CSC inputs, not CSR).
    /// Releases the GIL.
    #[allow(clippy::too_many_arguments)] // mirrors the Python call
    fn predict(
        &self,
        py: Python,
        x: PyBuffer<f64>,
        small_as_zero: bool,
        out: PyBuffer<f64>,
        start: usize,
        end: usize,
        raw_score: bool,
        num_threads: usize,
    ) -> PyResult<()> {
        let k = self.0.num_class;
        let (x, rows) = self.rows(&x, start.saturating_mul(k)..end.saturating_mul(k))?;
        let res = run(py, num_threads, rows, rows * k, |res| {
            self.0.predict(x, small_as_zero, res, start..end, raw_score)
        })?;
        write(py, &out, &res)
    }

    /// Writes into `out` (int32, rows × `end - start`) LightGBM's leaf index for each row of `x`
    /// and each of trees `start..end`.
    #[allow(clippy::too_many_arguments)] // mirrors the Python call
    fn predict_leaf(
        &self,
        py: Python,
        x: PyBuffer<f64>,
        small_as_zero: bool,
        out: PyBuffer<i32>,
        start: usize,
        end: usize,
        num_threads: usize,
    ) -> PyResult<()> {
        let (x, rows) = self.rows(&x, start..end)?;
        let forest = &self.0.forest;
        let res = run(py, num_threads, rows, rows * (end - start), |res| {
            forest.predict_leaf(x, small_as_zero, res, start..end);
            Ok(())
        })?;
        write(py, &out, &res)
    }
}

impl Model {
    /// The values of `x` and its number of rows, after checking its shape and the tree range.
    fn rows<'a>(&self, x: &'a PyBuffer<f64>, trees: Range<usize>) -> PyResult<(&'a [f64], usize)> {
        let n = self.0.forest.n_features();
        let &[rows, cols] = x.shape() else {
            return Err(PyValueError::new_err("Input numpy.ndarray or list must be 2 dimensional"));
        };
        if cols != n {
            let msg =
                format!("The number of features in data ({cols}) is not the same as in the model ({n})");
            return Err(PyValueError::new_err(msg));
        }
        if trees.start > trees.end || trees.end > self.0.forest.n_trees() {
            return Err(PyValueError::new_err(format!("no trees {trees:?}")));
        }
        // Python code in another thread may write to `x` while `predict` releases the GIL.
        // fastleaves reads it only in `Forest::bin_block`, which maps every f64 to a valid bin, so such
        // a write can only change the predictions of the rows it touches, as in LightGBM.
        Ok((slice(x)?, rows))
    }
}

/// The values of the C-contiguous buffer `buf`.
fn slice<T: Element>(buf: &PyBuffer<T>) -> PyResult<&[T]> {
    let ptr = buf.as_slice_ptr().ok_or_else(|| PyValueError::new_err("array must be C-contiguous"))?;
    // SAFETY: `PyBuffer::<T>::get` checked the format, item size and alignment, and
    // `as_slice_ptr` checked that the buffer is C-contiguous, so `ptr` covers exactly its valid
    // `T` values. The buffer keeps the array alive, and the array cannot be resized while exported,
    // until `buf` is dropped; the slice borrows `buf`, so it cannot outlive it.
    Ok(unsafe { ptr.as_ref() })
}

/// Writes into `out` (float64, `end - start` rows of `cols`) the dense rows `start..end` of a scipy
/// CSR matrix, or CSC if `csc`, given by its arrays: `indptr` int32 or int64, `indices` int32,
/// `data` float32 or float64 (see `sparse`). Python code in another thread (numpy, for example,
/// releases the GIL) may still write to the arrays while they are read. `sparse` checks every index
/// it reads, so such a write can only change the rows written or give an error, as LightGBM reads
/// the same arrays; it cannot make it read outside them.
#[pyfunction]
#[allow(clippy::too_many_arguments)] // the matrix's arrays and the rows wanted
fn sparse_rows(
    py: Python,
    csc: bool,
    indptr: &Bound<'_, PyAny>,
    indices: PyBuffer<i32>,
    data: &Bound<'_, PyAny>,
    cols: usize,
    start: usize,
    end: usize,
    out: PyBuffer<f64>,
) -> PyResult<()> {
    let indices = slice(&indices)?;
    let mut res = vec![0.0; end.saturating_sub(start) * cols];
    let rows = start..end;
    match PyBuffer::<i32>::get(indptr) {
        Ok(p) => sparse_values(csc, &p, indices, data, cols, rows, &mut res)?,
        Err(_) => sparse_values(csc, &PyBuffer::<i64>::get(indptr)?, indices, data, cols, rows, &mut res)?,
    }
    write(py, &out, &res)
}

/// `sparse_rows` for one type of `indptr`, `data` float32 or float64.
fn sparse_values<P: Element + Copy + Into<i64>>(
    csc: bool,
    indptr: &PyBuffer<P>,
    indices: &[i32],
    data: &Bound<'_, PyAny>,
    cols: usize,
    rows: Range<usize>,
    out: &mut [f64],
) -> PyResult<()> {
    match PyBuffer::<f32>::get(data) {
        Ok(d) => dense(csc, slice(indptr)?, indices, slice(&d)?, cols, rows, out),
        Err(_) => dense(csc, slice(indptr)?, indices, slice(&PyBuffer::<f64>::get(data)?)?, cols, rows, out),
    }
}

fn dense<P: Copy + Into<i64>, D: Copy + Into<f64>>(
    csc: bool,
    indptr: &[P],
    indices: &[i32],
    data: &[D],
    cols: usize,
    rows: Range<usize>,
    out: &mut [f64],
) -> PyResult<()> {
    let f = if csc { crate::sparse::csc_rows } else { crate::sparse::csr_rows };
    f(indptr, indices, data, cols, rows, out).map_err(py_err)
}

/// Copies `res` into the C-contiguous, writable buffer `out` of the same length.
fn write<T: Element + Copy>(py: Python, out: &PyBuffer<T>, res: &[T]) -> PyResult<()> {
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err("out must be C-contiguous"));
    }
    out.copy_from_slice(py, res)
}

/// `len` outputs for `rows` rows, computed by `f` on `num_threads` threads (0: all cores)
/// without the GIL. Rows that fit in one block are computed on the calling thread.
fn run<T: Default + Clone + Send>(
    py: Python,
    num_threads: usize,
    rows: usize,
    len: usize,
    f: impl FnOnce(&mut [T]) -> Result<(), Error> + Send,
) -> PyResult<Vec<T>> {
    py.detach(|| {
        let mut out = vec![T::default(); len];
        if rows <= BLOCK {
            f(&mut out).map_err(py_err)?;
        } else {
            pool(num_threads)?.install(|| f(&mut out)).map_err(py_err)?;
        }
        Ok(out)
    })
}

/// The thread pool with `num_threads` threads (0: all cores), built on first use and kept, as
/// starting threads on every call costs more than predicting a few thousand rows.
fn pool(num_threads: usize) -> PyResult<Arc<ThreadPool>> {
    static POOLS: Mutex<Vec<(usize, Arc<ThreadPool>)>> = Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, p)) = pools.iter().find(|(n, _)| *n == num_threads) {
        return Ok(p.clone());
    }
    let p = ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    pools.push((num_threads, Arc::new(p)));
    Ok(pools[pools.len() - 1].1.clone())
}

/// The SIMD path predictions use: "avx512" or "scalar".
#[pyfunction]
fn isa() -> &'static str {
    crate::isa()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(isa, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_rows, m)?)?;
    m.add("UnsupportedError", m.py().get_type::<UnsupportedError>())
}
