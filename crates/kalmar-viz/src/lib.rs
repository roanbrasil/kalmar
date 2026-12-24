//! Declarative Vega-Lite v5 JSON specifications for standalone HTML and AIDE Studio.

use kalmar_core::{KalmarError, Result};

const SCHEMA: &str = "https://vega.github.io/schema/vega-lite/v5.json";

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Generates a Vega-Lite v5 histogram specification.
pub fn histogram(title: &str, values: &[f64], max_bins: usize) -> Result<String> {
    if values.is_empty() {
        return Err(KalmarError::EmptyInput("values"));
    }
    let rows: Vec<String> = values.iter().map(|v| format!(r#"{{"v":{v}}}"#)).collect();
    Ok(format!(
        r#"{{"$schema":"{SCHEMA}","title":"{}","data":{{"values":[{}]}},"mark":"bar","encoding":{{"x":{{"bin":{{"maxbins":{max_bins}}},"field":"v","type":"quantitative"}},"y":{{"aggregate":"count","type":"quantitative"}}}}}}"#,
        esc(title),
        rows.join(",")
    ))
}

/// Generates a Vega-Lite v5 scatter plot specification.
pub fn scatter(
    title: &str,
    xs: &[f64],
    ys: &[f64],
    x_label: &str,
    y_label: &str,
) -> Result<String> {
    if xs.is_empty() {
        return Err(KalmarError::EmptyInput("xs"));
    }
    if xs.len() != ys.len() {
        return Err(KalmarError::LengthMismatch {
            expected: xs.len(),
            got: ys.len(),
        });
    }
    let rows: Vec<String> = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| format!(r#"{{"x":{x},"y":{y}}}"#))
        .collect();
    Ok(format!(
        r#"{{"$schema":"{SCHEMA}","title":"{}","data":{{"values":[{}]}},"mark":"point","encoding":{{"x":{{"field":"x","type":"quantitative","title":"{}"}},"y":{{"field":"y","type":"quantitative","title":"{}"}}}}}}"#,
        esc(title),
        rows.join(","),
        esc(x_label),
        esc(y_label)
    ))
}

/// Generates a Vega-Lite v5 bar chart specification (ideal for feature importance or drift).
pub fn bar_chart(title: &str, labels: &[&str], values: &[f64], y_label: &str) -> Result<String> {
    if labels.is_empty() {
        return Err(KalmarError::EmptyInput("labels"));
    }
    if labels.len() != values.len() {
        return Err(KalmarError::LengthMismatch {
            expected: labels.len(),
            got: values.len(),
        });
    }
    let rows: Vec<String> = labels
        .iter()
        .zip(values.iter())
        .map(|(l, v)| format!(r#"{{"label":"{}","value":{v}}}"#, esc(l)))
        .collect();
    Ok(format!(
        r#"{{"$schema":"{SCHEMA}","title":"{}","data":{{"values":[{}]}},"mark":"bar","encoding":{{"x":{{"field":"label","type":"nominal","sort":"-y"}},"y":{{"field":"value","type":"quantitative","title":"{}"}}}}}}"#,
        esc(title),
        rows.join(","),
        esc(y_label)
    ))
}

/// Generates a Vega-Lite v5 heatmap specification for a binary confusion matrix.
pub fn confusion_matrix_spec(tp: usize, fp: usize, tn: usize, fn_: usize) -> String {
    format!(
        r#"{{"$schema":"{SCHEMA}","title":"Confusion Matrix","data":{{"values":[{{"actual":"True","predicted":"True","count":{tp}}},{{"actual":"False","predicted":"True","count":{fp}}},{{"actual":"False","predicted":"False","count":{tn}}},{{"actual":"True","predicted":"False","count":{fn_}}}]}},"mark":"rect","encoding":{{"x":{{"field":"predicted","type":"nominal"}},"y":{{"field":"actual","type":"nominal"}},"color":{{"field":"count","type":"quantitative"}}}}}}"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_spec_contains_schema_and_values() {
        let spec = histogram("Latency", &[1.0, 2.0, 3.0], 10).unwrap();
        assert!(spec.contains("vega-lite/v5.json"));
        assert!(spec.contains(r#""title":"Latency""#));
        assert!(spec.contains(r#""maxbins":10"#));
    }

    #[test]
    fn scatter_rejects_mismatched_lengths() {
        let err = scatter("S", &[1.0, 2.0], &[3.0], "x", "y").unwrap_err();
        assert_eq!(
            err,
            KalmarError::LengthMismatch {
                expected: 2,
                got: 1
            }
        );
    }

    #[test]
    fn confusion_matrix_spec_includes_counts() {
        let spec = confusion_matrix_spec(10, 2, 15, 3);
        assert!(spec.contains(r#""count":10"#));
        assert!(spec.contains(r#""count":15"#));
    }
}
