//! PyO3 bindings for the corebin v1 Rust reader.
//!
//! Exposes `corebin_py.read(path) -> dict` (flat records converted to Python
//! objects inside Rust, so conversion time is measurable from Python) and
//! `corebin_py.digest(path) -> str`.  Strict mode lives on the Python side:
//! `core_eval.data.read_prepared_rust(strict=True)` raises instead of falling
//! back when this module is not importable.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::Path;

fn to_list_i32<'py>(py: Python<'py>, v: &[i32]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for x in v {
        l.append(*x)?;
    }
    Ok(l)
}

fn to_list_i64<'py>(py: Python<'py>, v: &[i64]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for x in v {
        l.append(*x)?;
    }
    Ok(l)
}

fn to_list_u8<'py>(py: Python<'py>, v: &[u8]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for x in v {
        l.append(*x)?;
    }
    Ok(l)
}

fn to_list_str<'py>(py: Python<'py>, v: &[String]) -> PyResult<Bound<'py, PyList>> {
    let l = PyList::empty(py);
    for x in v {
        l.append(x)?;
    }
    Ok(l)
}

/// Read + strictly validate a corebin v1 file; returns a dict of flat lists:
/// token_ids, row_offsets, qid_idx, task_idx, score_start, score_end, gold,
/// cropped, strings, question_ids, tasks, options, n_rows, n_strings,
/// total_tokens, content_digest, file_sha256.
#[pyfunction]
fn read(path: &str, py: Python<'_>) -> PyResult<PyObject> {
    let raw = std::fs::read(Path::new(path))
        .map_err(|e| PyValueError::new_err(format!("io error: {}", e)))?;
    let p = corebin::Prepared::from_bytes(&raw)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("n_rows", p.n_rows)?;
    d.set_item("n_strings", p.n_strings)?;
    d.set_item("total_tokens", p.total_tokens)?;
    d.set_item("token_ids", to_list_i32(py, &p.token_ids)?)?;
    d.set_item("row_offsets", to_list_i64(py, &p.row_offsets)?)?;
    d.set_item("qid_idx", to_list_i32(py, &p.qid_idx)?)?;
    d.set_item("task_idx", to_list_i32(py, &p.task_idx)?)?;
    d.set_item("score_start", to_list_i32(py, &p.score_start)?)?;
    d.set_item("score_end", to_list_i32(py, &p.score_end)?)?;
    d.set_item("gold", to_list_i32(py, &p.gold)?)?;
    d.set_item("cropped", to_list_u8(py, &p.cropped)?)?;
    d.set_item("strings", to_list_str(py, &p.strings)?)?;
    d.set_item("question_ids", to_list_str(py, &p.question_ids)?)?;
    d.set_item("tasks", to_list_str(py, &p.tasks)?)?;
    d.set_item("options", to_list_i32(py, &p.options)?)?;
    d.set_item("content_digest", p.content_digest())?;
    d.set_item("file_sha256", corebin::sha256::hex(&raw))?;
    Ok(d.into_any().unbind().into())
}

/// sha256 over the canonical decoded records of a corebin v1 file.
#[pyfunction]
fn digest(path: &str) -> PyResult<String> {
    let p = corebin::Prepared::from_file(Path::new(path))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(p.content_digest())
}

/// sha256 of the raw file bytes.
#[pyfunction]
fn file_digest(path: &str) -> PyResult<String> {
    let raw = std::fs::read(Path::new(path))
        .map_err(|e| PyValueError::new_err(format!("io error: {}", e)))?;
    Ok(corebin::sha256::hex(&raw))
}

#[pymodule]
fn corebin_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(digest, m)?)?;
    m.add_function(wrap_pyfunction!(file_digest, m)?)?;
    Ok(())
}
