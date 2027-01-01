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

/// Generates a Vega-Lite v5 line chart specification for a learning curve (step vs metric).
pub fn learning_curve_spec(
    title: &str,
    steps: &[f64],
    values: &[f64],
    y_label: &str,
) -> Result<String> {
    if steps.is_empty() {
        return Err(KalmarError::EmptyInput("steps"));
    }
    if steps.len() != values.len() {
        return Err(KalmarError::LengthMismatch {
            expected: steps.len(),
            got: values.len(),
        });
    }
    let rows: Vec<String> = steps
        .iter()
        .zip(values)
        .map(|(s, v)| format!(r#"{{"step":{s},"value":{v}}}"#))
        .collect();
    Ok(format!(
        r#"{{"$schema":"{SCHEMA}","title":"{}","data":{{"values":[{}]}},"mark":"line","encoding":{{"x":{{"field":"step","type":"quantitative","title":"step"}},"y":{{"field":"value","type":"quantitative","title":"{}"}}}}}}"#,
        esc(title),
        rows.join(","),
        esc(y_label)
    ))
}

/// Generates a Vega-Lite v5 ROC curve line chart specification from `fpr` and `tpr` slices.
pub fn roc_curve_spec(fpr: &[f64], tpr: &[f64]) -> Result<String> {
    if fpr.is_empty() {
        return Err(KalmarError::EmptyInput("fpr"));
    }
    if fpr.len() != tpr.len() {
        return Err(KalmarError::LengthMismatch {
            expected: fpr.len(),
            got: tpr.len(),
        });
    }
    let rows: Vec<String> = fpr
        .iter()
        .zip(tpr)
        .map(|(f, t)| format!(r#"{{"fpr":{f},"tpr":{t}}}"#))
        .collect();
    Ok(format!(
        r#"{{"$schema":"{SCHEMA}","title":"ROC Curve","data":{{"values":[{}]}},"mark":"line","encoding":{{"x":{{"field":"fpr","type":"quantitative","title":"False Positive Rate"}},"y":{{"field":"tpr","type":"quantitative","title":"True Positive Rate"}}}}}}"#,
        rows.join(",")
    ))
}

/// Wraps any Vega-Lite v5 JSON spec in a self-contained HTML page using `vega-embed`.
pub fn to_standalone_html(title: &str, vega_lite_spec: &str) -> String {
    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{}</title>
  <script src="https://cdn.jsdelivr.net/npm/vega@5"></script>
  <script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script>
  <script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
</head>
<body>
  <div id="vis"></div>
  <script>vegaEmbed('#vis', {vega_lite_spec});</script>
</body>
</html>
"#,
        esc(title)
    )
}

/// Builds a Vega-Lite scatter spec of residuals (`y_true - y_pred`) versus `y_pred`.
///
/// # Examples
/// ```
/// use kalmar_viz::residual_plot_spec;
/// let spec = residual_plot_spec(&[1.0, 2.0, 3.0], &[1.1, 1.9, 3.2]).unwrap();
/// assert!(spec.contains("Residuals"));
/// ```
pub fn residual_plot_spec(y_true: &[f64], y_pred: &[f64]) -> Result<String> {
    if y_true.is_empty() || y_true.len() != y_pred.len() {
        return Err(KalmarError::LengthMismatch {
            expected: y_true.len(),
            got: y_pred.len(),
        });
    }
    let residuals: Vec<f64> = y_true.iter().zip(y_pred).map(|(t, p)| t - p).collect();
    scatter("Residuals", y_pred, &residuals, "y_pred", "residual")
}

/// Builds a Vega-Lite boxplot spec for a single numeric distribution.
///
/// # Examples
/// ```
/// use kalmar_viz::boxplot_spec;
/// let spec = boxplot_spec("Scores", &[1.0, 2.0, 3.0, 4.0, 5.0], "score").unwrap();
/// assert!(spec.contains("boxplot"));
/// ```
pub fn boxplot_spec(title: &str, values: &[f64], field: &str) -> Result<String> {
    if values.is_empty() {
        return Err(KalmarError::EmptyInput("values"));
    }
    let rows: Vec<String> = values
        .iter()
        .map(|v| format!(r#"{{"{field}":{v}}}"#))
        .collect();
    Ok(format!(
        r#"{{"$schema":"https://vega.github.io/schema/vega-lite/v5.json","title":"{title}","data":{{"values":[{}]}},"mark":{{"type":"boxplot"}},"encoding":{{"x":{{"field":"{field}","type":"quantitative"}}}}}}"#,
        rows.join(","),
    ))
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

    #[test]
    fn learning_curve_roc_and_html_export() {
        let lc = learning_curve_spec("Loss", &[1.0, 2.0], &[0.9, 0.4], "loss").unwrap();
        assert!(lc.contains(r#""mark":"line""#));
        let roc = roc_curve_spec(&[0.0, 0.5, 1.0], &[0.0, 0.8, 1.0]).unwrap();
        assert!(roc.contains("ROC Curve"));
        let html = to_standalone_html("Kalmar Plot", &roc);
        assert!(html.contains("vegaEmbed"));
    }
}
