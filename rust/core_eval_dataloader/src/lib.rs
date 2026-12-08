//! Rust data-loading path for core-eval prepared caches.
//!
//! Reads the `.corebin` sidecar written next to the `.pt` cache directly into
//! flat little-endian arrays (no zip/pickle/torch on the read path) and hands
//! them to Python as bytes; the Python side wraps them with torch.frombuffer.
//!
//! Sidecar layout (all integers little-endian):
//!   magic   "CEPB" (4 bytes)
//!   u32     version (2)
//!   u32     task_type_len, task_type bytes (utf8)
//!   u64     num_records
//!   per record:
//!     i64 idx, i64 gold, u32 n_rows,
//!     u32 rows_cropped, u32 spans_shifted, u32 spans_clamped,
//!     u64 row_lens[n_rows],
//!     i64 tokens[sum(row_lens)],
//!     i64 starts[n_rows], i64 ends[n_rows]

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::fs;

const MAGIC: &[u8; 4] = b"CEPB";
const VERSION: u32 = 2;

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> PyResult<Self> {
        if buf.len() < 8 || &buf[0..4] != MAGIC {
            return Err(pyo3::exceptions::PyValueError::new_err("not a CEPB blob (bad magic)"));
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unsupported CEPB version {version}"
            )));
        }
        Ok(Reader { buf, pos: 8 })
    }
    fn take(&mut self, n: usize) -> PyResult<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("truncated CEPB blob"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> PyResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> PyResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> PyResult<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Load a `.corebin` sidecar. Returns a dict:
///   meta: {"task_type": str, "num_records": int}
///   arrays: {name: {bytes, shape}} with names
///     tokens (i64 flat), token_offsets (i64, num_records+1),
///     row_lens (i64 flat), row_offsets (i64, num_records+1),
///     starts, ends (i64 flat), gold, idx (i64, num_records),
///     info (i64, num_records x 3)
#[pyfunction]
fn load_blob(py: Python<'_>, path: &str) -> PyResult<PyObject> {
    let buf = fs::read(path).map_err(|e| {
        pyo3::exceptions::PyIOError::new_err(format!("cannot read {path}: {e}"))
    })?;
    let mut r = Reader::new(&buf)?;
    let ts_len = r.u32()? as usize;
    let task_type = String::from_utf8(r.take(ts_len)?.to_vec())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad task_type: {e}")))?;
    let num_records = r.u64()? as usize;

    // first pass: record boundaries (offsets into flat arrays)
    let mut row_offsets: Vec<i64> = Vec::with_capacity(num_records + 1);
    let mut token_offsets: Vec<i64> = Vec::with_capacity(num_records + 1);
    let mut row_lens: Vec<i64> = Vec::new();
    let mut gold: Vec<i64> = Vec::with_capacity(num_records);
    let mut idx: Vec<i64> = Vec::with_capacity(num_records);
    let mut info: Vec<i64> = Vec::with_capacity(3 * num_records);
    let mut n_rows_total = 0i64;
    let mut n_tokens_total = 0i64;
    row_offsets.push(0);
    token_offsets.push(0);
    let mut record_pos: Vec<usize> = Vec::with_capacity(num_records);
    for _ in 0..num_records {
        record_pos.push(r.pos);
        let i = r.i64()?;
        let g = r.i64()?;
        let n_rows = r.u32()? as i64;
        let rc = r.u32()? as i64;
        let ss = r.u32()? as i64;
        let sc = r.u32()? as i64;
        idx.push(i);
        gold.push(g);
        info.extend([rc, ss, sc]);
        n_rows_total += n_rows;
        let mut rec_tokens = 0i64;
        for _ in 0..n_rows {
            let len = r.u64()?;
            row_lens.push(len as i64);
            rec_tokens += len as i64;
        }
        r.take((rec_tokens * 8) as usize)?; // flat tokens
        r.take((2 * n_rows * 8) as usize)?; // starts + ends
        n_tokens_total += rec_tokens;
        row_offsets.push(n_rows_total);
        token_offsets.push(n_tokens_total);
    }
    if r.pos != buf.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("trailing bytes in CEPB blob"));
    }

    // second pass: copy the arrays
    let mut tokens: Vec<i64> = Vec::with_capacity(n_tokens_total as usize);
    let mut starts: Vec<i64> = Vec::with_capacity(n_rows_total as usize);
    let mut ends: Vec<i64> = Vec::with_capacity(n_rows_total as usize);
    for &rp in &record_pos {
        r.pos = rp;
        r.i64()?;
        r.i64()?;
        let n_rows = r.u32()? as usize;
        r.u32()?;
        r.u32()?;
        r.u32()?;
        let mut rec_tokens = 0usize;
        for _ in 0..n_rows {
            rec_tokens += r.u64()? as usize;
        }
        let raw = r.take(rec_tokens * 8)?;
        for chunk in raw.chunks_exact(8) {
            tokens.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        for _ in 0..n_rows {
            starts.push(r.i64()?);
        }
        for _ in 0..n_rows {
            ends.push(r.i64()?);
        }
    }

    let out = PyDict::new(py);
    let meta = PyDict::new(py);
    meta.set_item("task_type", task_type)?;
    meta.set_item("num_records", num_records)?;
    out.set_item("meta", meta)?;
    let arrays = PyDict::new(py);
    let mut put = |name: &str, v: &Vec<i64>, shape: Vec<usize>| -> PyResult<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8)
        };
        let d = PyDict::new(py);
        d.set_item("bytes", pyo3::types::PyBytes::new(py, bytes))?;
        d.set_item("shape", shape)?;
        arrays.set_item(name, d)?;
        Ok(())
    };
    put("tokens", &tokens, vec![n_tokens_total as usize])?;
    put("token_offsets", &token_offsets, vec![num_records + 1])?;
    put("row_lens", &row_lens, vec![n_rows_total as usize])?;
    put("row_offsets", &row_offsets, vec![num_records + 1])?;
    put("starts", &starts, vec![n_rows_total as usize])?;
    put("ends", &ends, vec![n_rows_total as usize])?;
    put("gold", &gold, vec![num_records])?;
    put("idx", &idx, vec![num_records])?;
    put("info", &info, vec![num_records, 3])?;
    out.set_item("arrays", arrays)?;
    Ok(out.into_py(py))
}

/// Quick capability probe.
#[pyfunction]
fn ping() -> String {
    format!("core_eval_dataloader rust ok (CEPB v{VERSION}, CETX v{CETX_VERSION})")
}

// ---------------------------------------------------------------------------
// CETX v1 text blobs (core_eval.dataset): versioned HF dataset rows
// ---------------------------------------------------------------------------

const CETX_MAGIC: &[u8; 4] = b"CETX";
const CETX_VERSION: u32 = 1;

impl<'a> Reader<'a> {
    fn i32(&mut self) -> PyResult<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> PyResult<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> PyResult<String> {
        let n = self.u32()? as usize;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad utf8: {e}")))
    }
}

/// Load a CETX v1 text blob. Returns a list of row dicts with keys
/// task_label, task_type, dataset_uri, continuation_delimiter, num_fewshot,
/// question_idx, gold, random_baseline, demo_indices (list[int]),
/// options (list[str]).
#[pyfunction]
fn load_text_blob(py: Python<'_>, path: &str) -> PyResult<PyObject> {
    let buf = fs::read(path).map_err(|e| {
        pyo3::exceptions::PyIOError::new_err(format!("cannot read {path}: {e}"))
    })?;
    if buf.len() < 8 || &buf[0..4] != CETX_MAGIC {
        return Err(pyo3::exceptions::PyValueError::new_err("not a CETX blob (bad magic)"));
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if version != CETX_VERSION {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported CETX version {version}"
        )));
    }
    let mut r = Reader { buf: &buf, pos: 8 };
    let n = r.u64()? as usize;
    let rows = PyList::empty(py);
    for _ in 0..n {
        let d = PyDict::new(py);
        d.set_item("task_label", r.string()?)?;
        d.set_item("task_type", r.string()?)?;
        d.set_item("dataset_uri", r.string()?)?;
        d.set_item("continuation_delimiter", r.string()?)?;
        d.set_item("num_fewshot", r.i32()?)?;
        d.set_item("question_idx", r.i64()?)?;
        d.set_item("gold", r.i64()?)?;
        d.set_item("random_baseline", r.f64()?)?;
        let nd = r.u32()? as usize;
        let demos = PyList::empty(py);
        for _ in 0..nd {
            demos.append(r.i64()?)?;
        }
        d.set_item("demo_indices", demos)?;
        let no = r.u32()? as usize;
        let opts = PyList::empty(py);
        for _ in 0..no {
            opts.append(r.string()?)?;
        }
        d.set_item("options", opts)?;
        rows.append(d)?;
    }
    if r.pos != buf.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("trailing bytes in CETX blob"));
    }
    Ok(rows.into_py(py))
}

#[pymodule]
fn _core_eval_dataloader(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(load_blob, m)?)?;
    m.add_function(wrap_pyfunction!(load_text_blob, m)?)?;
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    Ok(())
}
