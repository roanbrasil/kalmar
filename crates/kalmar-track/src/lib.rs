//! Local-first experiment tracking and model registry for Kalmar.

use std::collections::BTreeMap;

/// A single tracked experiment run.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    pub id: String,
    pub experiment: String,
    pub params: BTreeMap<String, String>,
    pub metrics: BTreeMap<String, f64>,
    pub tags: BTreeMap<String, String>,
}

/// A registered model version.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelVersion {
    pub name: String,
    pub version: u64,
    pub run_id: String,
    pub stage: String,
}

/// Comparison result between two tracked runs (`metric_deltas = b - a`).
#[derive(Debug, Clone, PartialEq)]
pub struct RunComparison {
    pub metric_deltas: BTreeMap<String, f64>,
    pub param_diffs: BTreeMap<String, (Option<String>, Option<String>)>,
}

/// In-memory local-first experiment tracker and model registry.
#[derive(Debug, Default)]
pub struct Tracker {
    runs: Vec<Run>,
    models: Vec<ModelVersion>,
    next_run_id: u64,
}

impl Tracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start a new tracked run and return its generated ID.
    pub fn start_run(&mut self, experiment: impl Into<String>) -> String {
        self.next_run_id += 1;
        let id = format!("run-{}", self.next_run_id);
        self.runs.push(Run {
            id: id.clone(),
            experiment: experiment.into(),
            params: BTreeMap::new(),
            metrics: BTreeMap::new(),
            tags: BTreeMap::new(),
        });
        id
    }

    pub fn log_param(&mut self, run_id: &str, key: impl Into<String>, value: impl Into<String>) {
        if let Some(run) = self.runs.iter_mut().find(|r| r.id == run_id) {
            run.params.insert(key.into(), value.into());
        }
    }

    pub fn log_metric(&mut self, run_id: &str, key: impl Into<String>, value: f64) {
        if let Some(run) = self.runs.iter_mut().find(|r| r.id == run_id) {
            run.metrics.insert(key.into(), value);
        }
    }

    pub fn log_tag(&mut self, run_id: &str, key: impl Into<String>, value: impl Into<String>) {
        if let Some(run) = self.runs.iter_mut().find(|r| r.id == run_id) {
            run.tags.insert(key.into(), value.into());
        }
    }

    pub fn get_run(&self, run_id: &str) -> Option<&Run> {
        self.runs.iter().find(|r| r.id == run_id)
    }

    /// Return the run in `experiment` with the highest value for `metric`. Runs whose value is `NaN`
    /// are ignored, infinities count as ordinary values and the latest run wins a tie.
    pub fn best_run(&self, experiment: &str, metric: &str) -> Option<&Run> {
        self.runs
            .iter()
            .filter(|r| r.experiment == experiment)
            .filter_map(|r| Some((r, *r.metrics.get(metric)?)))
            .filter(|(_, value)| !value.is_nan())
            // Adding 0.0 turns -0.0 into 0.0, so both zeros tie.
            .max_by(|(_, a), (_, b)| (a + 0.0).total_cmp(&(b + 0.0)))
            .map(|(r, _)| r)
    }

    /// Register a model version pointing at `run_id`.
    pub fn register_model(
        &mut self,
        name: impl Into<String>,
        run_id: impl Into<String>,
        stage: impl Into<String>,
    ) -> ModelVersion {
        let name = name.into();
        let next_version = self
            .models
            .iter()
            .filter(|m| m.name == name)
            .map(|m| m.version)
            .max()
            .unwrap_or(0)
            + 1;
        let mv = ModelVersion {
            name,
            version: next_version,
            run_id: run_id.into(),
            stage: stage.into(),
        };
        self.models.push(mv.clone());
        mv
    }

    pub fn models(&self, name: &str) -> Vec<&ModelVersion> {
        self.models.iter().filter(|m| m.name == name).collect()
    }

    pub fn runs(&self) -> &[Run] {
        &self.runs
    }

    /// Serializes all tracked runs as JSON Lines (`.kalmar/runs.jsonl`) for AIDE Studio.
    pub fn to_jsonl(&self) -> String {
        fn esc(s: &str) -> String {
            s.replace('\\', "\\\\").replace('"', "\\\"")
        }
        let mut out = String::new();
        for r in &self.runs {
            let params: Vec<String> = r
                .params
                .iter()
                .map(|(k, v)| format!(r#""{}":"{}""#, esc(k), esc(v)))
                .collect();
            let metrics: Vec<String> = r
                .metrics
                .iter()
                .map(|(k, v)| format!(r#""{}":{v}"#, esc(k)))
                .collect();
            let tags: Vec<String> = r
                .tags
                .iter()
                .map(|(k, v)| format!(r#""{}":"{}""#, esc(k), esc(v)))
                .collect();
            out.push_str(&format!(
                r#"{{"id":"{}","experiment":"{}","params":{{{}}},"metrics":{{{}}},"tags":{{{}}}}}"#,
                esc(&r.id),
                esc(&r.experiment),
                params.join(","),
                metrics.join(","),
                tags.join(","),
            ));
            out.push('\n');
        }
        out
    }

    /// Writes tracked runs as JSON Lines to `path`, creating parent directories if needed.
    pub fn write_jsonl(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, self.to_jsonl())
    }

    /// Compares two runs, returning metric deltas (`b - a`) and changed parameters.
    pub fn compare_runs(&self, run_a: &str, run_b: &str) -> Option<RunComparison> {
        let a = self.get_run(run_a)?;
        let b = self.get_run(run_b)?;

        let mut metric_deltas = BTreeMap::new();
        for (k, &va) in &a.metrics {
            if let Some(&vb) = b.metrics.get(k) {
                metric_deltas.insert(k.clone(), vb - va);
            }
        }

        let mut param_diffs = BTreeMap::new();
        for (k, va) in &a.params {
            let vb = b.params.get(k);
            if vb != Some(va) {
                param_diffs.insert(k.clone(), (Some(va.clone()), vb.cloned()));
            }
        }
        for (k, vb) in &b.params {
            if !a.params.contains_key(k) {
                param_diffs.insert(k.clone(), (None, Some(vb.clone())));
            }
        }

        Some(RunComparison {
            metric_deltas,
            param_diffs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_runs_and_selects_best() {
        let mut tracker = Tracker::new();
        let r1 = tracker.start_run("churn");
        tracker.log_param(&r1, "lr", "0.01");
        tracker.log_metric(&r1, "auc", 0.81);

        let r2 = tracker.start_run("churn");
        tracker.log_param(&r2, "lr", "0.005");
        tracker.log_metric(&r2, "auc", 0.89);
        tracker.log_tag(&r2, "owner", "roan");

        let best = tracker.best_run("churn", "auc").unwrap();
        assert_eq!(best.id, r2);
        assert!((best.metrics["auc"] - 0.89).abs() < 1e-12);
    }

    #[test]
    fn registers_incrementing_model_versions() {
        let mut tracker = Tracker::new();
        let r1 = tracker.start_run("churn");
        let r2 = tracker.start_run("churn");

        let v1 = tracker.register_model("churn-clf", &r1, "staging");
        let v2 = tracker.register_model("churn-clf", &r2, "production");

        assert_eq!(v1.version, 1);
        assert_eq!(v2.version, 2);
        assert_eq!(tracker.models("churn-clf").len(), 2);
    }

    #[test]
    fn exports_runs_as_jsonl() {
        let mut tracker = Tracker::new();
        let r1 = tracker.start_run("churn");
        tracker.log_param(&r1, "lr", "0.01");
        tracker.log_metric(&r1, "auc", 0.91);
        let jsonl = tracker.to_jsonl();
        assert!(jsonl.contains(r#""experiment":"churn""#));
        assert!(jsonl.contains(r#""auc":0.91"#));
    }

    #[test]
    fn compares_two_runs_metrics_and_params() {
        let mut tracker = Tracker::new();
        let r1 = tracker.start_run("churn");
        tracker.log_param(&r1, "lr", "0.01");
        tracker.log_metric(&r1, "auc", 0.80);

        let r2 = tracker.start_run("churn");
        tracker.log_param(&r2, "lr", "0.005");
        tracker.log_param(&r2, "wd", "0.01");
        tracker.log_metric(&r2, "auc", 0.87);

        let cmp = tracker.compare_runs(&r1, &r2).unwrap();
        assert!((cmp.metric_deltas["auc"] - 0.07).abs() < 1e-12);
        assert_eq!(
            cmp.param_diffs["lr"],
            (Some("0.01".into()), Some("0.005".into()))
        );
        assert_eq!(cmp.param_diffs["wd"], (None, Some("0.01".into())));
    }

    #[test]
    fn best_run_ignores_nan_wherever_it_is() {
        let best = |values: &[f64]| {
            let mut tracker = Tracker::new();
            for &v in values {
                let id = tracker.start_run("e");
                tracker.log_metric(&id, "auc", v);
            }
            tracker.best_run("e", "auc").map(|r| r.metrics["auc"])
        };
        let nan = f64::NAN;
        for values in [[nan, 0.9, 0.1], [0.9, nan, 0.1], [0.1, 0.9, nan]] {
            assert_eq!(best(&values), Some(0.9), "{values:?}");
        }
        assert_eq!(best(&[0.9, 0.5, -nan]), Some(0.9));
        assert_eq!(best(&[nan]), None);
        assert_eq!(
            best(&[f64::NEG_INFINITY, 0.5, f64::INFINITY]),
            Some(f64::INFINITY)
        );
    }
}
