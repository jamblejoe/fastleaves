//! Dense rows of a scipy CSR or CSC matrix, read as LightGBM reads them (`c_api.cpp`), so that
//! a sparse input is predicted a block of rows at a time without copying the matrix.
//!
//! - CSR: a row's stored values are written in order, so of two values at one column the later
//!   one stays (LightGBM's `RowFunctionFromCSR` and `CopyToPredictBuffer`).
//! - CSC: each column is read in order of its row indices, which must not decrease, and the first
//!   stored value at a row is that row's (LightGBM's `CSC_RowIterator::Get`).
//!
//! Values that are not stored are 0. Malformed arrays give an error, never a panic; an unsorted
//! CSC column gives one only if the rows read show it, so callers check `has_sorted_indices`.

use crate::Error;
use std::ops::Range;

/// Rows `rows` of the CSR matrix (`indptr`, `indices`, `data`) with `cols` columns, row-major in `out`.
pub fn csr_rows<P: Copy + Into<i64>, D: Copy + Into<f64>>(
    indptr: &[P],
    indices: &[i32],
    data: &[D],
    cols: usize,
    rows: Range<usize>,
    out: &mut [f64],
) -> Result<(), Error> {
    check(indices, data, out, rows.len() * cols)?;
    out.fill(0.0);
    for (r, row) in rows.zip(out.chunks_mut(cols.max(1))) {
        for k in stored(indptr, r, data.len())? {
            let c = usize::try_from(indices[k]).ok().filter(|&c| c < cols);
            row[c.ok_or_else(|| invalid(format!("column index {} out of range", indices[k])))?] =
                data[k].into();
        }
    }
    Ok(())
}

/// Rows `rows` of the CSC matrix (`indptr`, `indices`, `data`) with `cols` columns, row-major in
/// `out`. Each column's row indices must not decrease (scipy's `has_sorted_indices`).
pub fn csc_rows<P: Copy + Into<i64>, D: Copy + Into<f64>>(
    indptr: &[P],
    indices: &[i32],
    data: &[D],
    cols: usize,
    rows: Range<usize>,
    out: &mut [f64],
) -> Result<(), Error> {
    check(indices, data, out, rows.len() * cols)?;
    if indptr.len() != cols + 1 {
        return Err(invalid(format!("{} column pointers for {cols} columns", indptr.len())));
    }
    out.fill(0.0);
    for c in 0..cols {
        let column = stored(indptr, c, data.len())?;
        // the column's first value at or after the first row (its row indices are sorted)
        let first =
            column.start + indices[column.clone()].partition_point(|&r| i64::from(r) < rows.start as i64);
        let mut last = None;
        for (&r, &v) in indices[first..column.end].iter().zip(&data[first..column.end]) {
            let r = i64::from(r);
            if r >= rows.end as i64 {
                break;
            }
            if r < rows.start as i64 || last.is_some_and(|l| r < l) {
                return Err(invalid(format!("row indices of column {c} not sorted")));
            }
            if last != Some(r) {
                out[(r as usize - rows.start) * cols + c] = v.into();
            }
            last = Some(r);
        }
    }
    Ok(())
}

fn check<D>(indices: &[i32], data: &[D], out: &[f64], len: usize) -> Result<(), Error> {
    if indices.len() != data.len() {
        return Err(invalid(format!("{} indices for {} values", indices.len(), data.len())));
    }
    if out.len() != len {
        return Err(invalid(format!("output of {} values for {len}", out.len())));
    }
    Ok(())
}

/// The positions in `indices` and `data` (`n` long) of row or column `i`'s stored values.
fn stored<P: Copy + Into<i64>>(indptr: &[P], i: usize, n: usize) -> Result<Range<usize>, Error> {
    let bound = |p: Option<&P>| p.and_then(|&p| usize::try_from(p.into()).ok());
    match (bound(indptr.get(i)), bound(indptr.get(i + 1))) {
        (Some(a), Some(b)) if a <= b && b <= n => Ok(a..b),
        _ => Err(invalid(format!("index pointers of row or column {i} out of range"))),
    }
}

fn invalid(what: String) -> Error {
    Error::Invalid(format!("invalid sparse matrix: {what}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // [[1, 0, 2], [0, 0, 0], [0, 3, 0], [4, 0, 5]]
    const DENSE: [f64; 12] = [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0];

    fn csr(rows: Range<usize>) -> Result<Vec<f64>, Error> {
        let mut out = vec![f64::NAN; rows.len() * 3];
        csr_rows(&[0i32, 2, 2, 3, 5], &[0, 2, 1, 0, 2], &[1f32, 2.0, 3.0, 4.0, 5.0], 3, rows, &mut out)?;
        Ok(out)
    }

    fn csc(rows: Range<usize>) -> Result<Vec<f64>, Error> {
        let mut out = vec![f64::NAN; rows.len() * 3];
        csc_rows(&[0i64, 2, 3, 5], &[0, 3, 2, 0, 3], &[1f64, 4.0, 3.0, 2.0, 5.0], 3, rows, &mut out)?;
        Ok(out)
    }

    #[test]
    fn reads_rows_of_csr_and_csc() {
        for rows in [0..4, 0..1, 1..3, 3..4, 2..2] {
            let want = &DENSE[rows.start * 3..rows.end * 3];
            assert_eq!(csr(rows.clone()).unwrap(), want, "{rows:?}");
            assert_eq!(csc(rows.clone()).unwrap(), want, "{rows:?}");
        }
    }

    #[test]
    fn duplicates_as_lightgbm() {
        // row 0, column 1 stored twice: CSR keeps the later value, CSC the first
        let mut out = vec![0.0; 2];
        csr_rows(&[0i32, 2], &[1, 1], &[7f64, 8.0], 2, 0..1, &mut out).unwrap();
        assert_eq!(out, [0.0, 8.0]);
        csc_rows(&[0i32, 0, 2], &[0, 0], &[7f64, 8.0], 2, 0..1, &mut out).unwrap();
        assert_eq!(out, [0.0, 7.0]);
    }

    #[test]
    fn rejects_malformed_matrices() {
        let mut out = vec![0.0; 3];
        let cases: [(&str, Result<(), Error>); 7] = [
            ("column out of range", csr_rows(&[0i32, 1], &[3], &[1f64], 3, 0..1, &mut out)),
            ("negative column", csr_rows(&[0i32, 1], &[-1], &[1f64], 3, 0..1, &mut out)),
            ("pointer past the values", csr_rows(&[0i32, 2], &[0], &[1f64], 3, 0..1, &mut out)),
            ("pointers decrease", csr_rows(&[1i32, 0], &[0], &[1f64], 3, 0..1, &mut out)),
            ("rows past the pointers", csr_rows(&[0i32, 0], &[], &[0f64; 0], 3, 1..2, &mut out)),
            ("output of another size", csr_rows(&[0i32, 0], &[], &[0f64; 0], 3, 0..1, &mut [0.0; 2][..])),
            ("pointers for other columns", csc_rows(&[0i32, 1], &[0], &[1f64], 3, 0..1, &mut out)),
        ];
        for (what, res) in cases {
            assert!(matches!(res, Err(Error::Invalid(_))), "{what}");
        }
        let mut two = vec![0.0; 6];
        let unsorted = csc_rows(&[0i32, 2, 2, 2], &[1, 0], &[1f64, 2.0], 3, 0..2, &mut two);
        assert!(matches!(unsorted, Err(Error::Invalid(_))));
    }
}
