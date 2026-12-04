//! Stable headless diagnostic categories, independent of Python exception types.
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SketchError {
    pub code: String,
    pub message: String,
    pub source_ids: Vec<String>,
}
impl SketchError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            source_ids: vec![],
        }
    }
    pub fn sources(mut self, source_ids: impl IntoIterator<Item = String>) -> Self {
        self.source_ids = source_ids.into_iter().collect();
        self
    }
}
impl fmt::Display for SketchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for SketchError {}
pub type Result<T> = std::result::Result<T, SketchError>;
impl From<eas3l_sdf::field2::Error2> for SketchError {
    fn from(error: eas3l_sdf::field2::Error2) -> Self {
        Self::new(error.code, error.message)
    }
}
