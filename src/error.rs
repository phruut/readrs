//! Error type shared by the pure Rust core.

use std::fmt;

/// Failure from engine construction, model resolution or an OCR call.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcrError {
    /// A caller-supplied value is invalid. Maps to `ValueError` in Python.
    InvalidArgument(String),
    /// The engine or its model data could not be used. Maps to `RuntimeError`.
    Engine(String),
    /// A file or network operation failed. Maps to `RuntimeError`.
    Io(String),
}

impl OcrError {
    pub(crate) fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    pub(crate) fn engine(message: impl Into<String>) -> Self {
        Self::Engine(message.into())
    }

    pub(crate) fn io(message: impl Into<String>) -> Self {
        Self::Io(message.into())
    }
}

impl fmt::Display for OcrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) | Self::Engine(message) | Self::Io(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for OcrError {}

/// Keep the Python exception types and messages unchanged: argument errors are
/// `ValueError`, every runtime or I/O failure stays `RuntimeError`.
#[cfg(feature = "python")]
impl From<OcrError> for pyo3::PyErr {
    fn from(err: OcrError) -> Self {
        match err {
            OcrError::InvalidArgument(message) => pyo3::exceptions::PyValueError::new_err(message),
            OcrError::Engine(message) | OcrError::Io(message) => {
                pyo3::exceptions::PyRuntimeError::new_err(message)
            }
        }
    }
}
