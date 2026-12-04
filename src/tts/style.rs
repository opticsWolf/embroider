//! Voice styles — the preset-speaker JSON that conditions every graph.
//!
//! A style file is two dense float32 tensors in nested-JSON form
//! (`style_ttl` `[1, 50, 256]`, `style_dp` `[1, 8, 16]` for the shipped
//! presets). The model can condition on several styles at once; this crate
//! is single-speaker by contract, so a batch over one is refused loudly
//! rather than silently taking the first row.

use crate::error::Result;
use anyhow::{anyhow, bail, Context};
use ndarray::Array3;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct StyleFile {
    style_ttl: StyleComponent,
    style_dp: StyleComponent,
}

#[derive(Debug, Deserialize)]
struct StyleComponent {
    data: Vec<Vec<Vec<f32>>>,
    dims: Vec<usize>,
    #[serde(rename = "type")]
    dtype: String,
}

/// One speaker's conditioning tensors, loaded from a voice-style JSON file.
#[derive(Clone, Debug)]
pub struct VoiceStyle {
    pub(crate) ttl: Array3<f32>,
    pub(crate) dp: Array3<f32>,
}

impl VoiceStyle {
    /// Read a preset file (`voice_styles/M1.json` and friends).
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("voice style not readable: {}", path.display()))?;
        Self::from_json_str(&text).with_context(|| format!("voice style {}", path.display()))
    }

    /// Parse the JSON in memory (offline fixtures, tests, caller-owned JSON).
    pub fn from_json_str(s: &str) -> Result<Self> {
        let file: StyleFile =
            serde_json::from_str(s).map_err(|e| anyhow!("voice style is not valid JSON: {e}"))?;
        Ok(Self {
            ttl: component("style_ttl", &file.style_ttl)?,
            dp: component("style_dp", &file.style_dp)?,
        })
    }
}

fn component(name: &str, c: &StyleComponent) -> Result<Array3<f32>> {
    if !c.dtype.eq_ignore_ascii_case("float32") {
        bail!("{name}: expected float32 data, got '{}'", c.dtype);
    }
    let &[batch, rows, cols] = c.dims.as_slice() else {
        bail!("{name}: dims must be [batch, rows, cols], got {:?}", c.dims);
    };
    if batch != 1 {
        bail!("{name}: single-speaker styles only, got batch {batch}");
    }
    if c.data.len() != batch {
        bail!("{name}: {} data batches for batch {batch}", c.data.len());
    }
    let flat: Vec<f32> = c.data.iter().flatten().flatten().copied().collect();
    if flat.len() != batch * rows * cols {
        bail!(
            "{name}: dims {:?} need {} values, found {}",
            c.dims,
            batch * rows * cols,
            flat.len()
        );
    }
    Array3::from_shape_vec((batch, rows, cols), flat).map_err(|e| anyhow!("{name}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = r#"{
        "style_ttl": {"data": [[[0.5, -0.25], [1.0, 0.0]]], "dims": [1, 2, 2], "type": "float32"},
        "style_dp": {"data": [[[0.1, 0.2, 0.3]]], "dims": [1, 1, 3], "type": "float32"}
    }"#;

    #[test]
    fn parses_the_shipped_shape() {
        let style = VoiceStyle::from_json_str(VALID).expect("valid style");
        assert_eq!(style.ttl.shape(), &[1, 2, 2]);
        assert_eq!(style.dp.shape(), &[1, 1, 3]);
        assert_eq!(style.ttl[[0, 0, 1]], -0.25);
        assert_eq!(style.dp[[0, 0, 2]], 0.3);
    }

    #[test]
    fn rejects_a_dimension_count_mismatch() {
        let bad = VALID.replace("\"dims\": [1, 2, 2]", "\"dims\": [1, 2, 3]");
        let e = VoiceStyle::from_json_str(&bad).unwrap_err().to_string();
        assert!(e.contains("need 6 values, found 4"), "{e}");
        assert!(e.contains("style_ttl"), "{e}");
    }

    #[test]
    fn rejects_multi_speaker_styles() {
        let bad = VALID.replace("\"dims\": [1, 2, 2]", "\"dims\": [2, 2, 2]");
        let e = VoiceStyle::from_json_str(&bad).unwrap_err().to_string();
        assert!(e.contains("single-speaker"), "{e}");
    }

    #[test]
    fn rejects_non_float32_payloads() {
        let bad = VALID.replace("\"type\": \"float32\"", "\"type\": \"float16\"");
        let e = VoiceStyle::from_json_str(&bad).unwrap_err().to_string();
        assert!(e.contains("expected float32"), "{e}");
    }

    #[test]
    fn rejects_malformed_json_and_missing_files() {
        let e = VoiceStyle::from_json_str("{ not json").unwrap_err().to_string();
        assert!(e.contains("not valid JSON"), "{e}");
        let e = VoiceStyle::from_json_file(Path::new("/nonexistent/M1.json"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("not readable"), "{e}");
    }
}
