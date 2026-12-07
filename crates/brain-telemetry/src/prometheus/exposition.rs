use std::fmt::{self, Write as _};

use crate::HistogramSnapshot;

use super::family::{prometheus_type, Family};

/// Writes one scrape in Prometheus text format into a private buffer.
///
/// Samples keep caller-supplied label order. Only the output buffer allocates.
pub struct Exposition {
    out: String,
}

impl Exposition {
    /// Allocates a buffer with room for at least the requested number of bytes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            out: String::with_capacity(capacity),
        }
    }

    /// Appends HELP and TYPE lines. Call once per family before its samples.
    /// Work is proportional to the header length.
    pub fn family(&mut self, family: &Family) {
        let _ = writeln!(self.out, "# HELP {} {}", family.name, family.help);
        let _ = writeln!(
            self.out,
            "# TYPE {} {}",
            family.name,
            prometheus_type(&family.kind)
        );
    }

    /// Appends an unsigned counter sample as decimal text, escaping its labels.
    pub fn counter(&mut self, family: &Family, labels: &[(&str, &str)], value: u64) {
        self.sample(family, "", labels, None, value);
    }

    /// Appends a signed gauge sample as decimal text, escaping its labels.
    pub fn gauge_i64(&mut self, family: &Family, labels: &[(&str, &str)], value: i64) {
        self.sample(family, "", labels, None, value);
    }

    /// Appends an unsigned gauge sample as decimal text, escaping its labels.
    pub fn gauge_u64(&mut self, family: &Family, labels: &[(&str, &str)], value: u64) {
        self.sample(family, "", labels, None, value);
    }

    /// Appends a floating-point gauge sample using Rust Display, escaping its labels.
    pub fn gauge_f64(&mut self, family: &Family, labels: &[(&str, &str)], value: f64) {
        self.sample(family, "", labels, None, value);
    }

    /// Appends the snapshot's finite buckets, +Inf bucket, sum, and count.
    /// Bounds and sum use the snapshot's unit. Labels must exclude "le".
    /// Formatting writes a line per bucket and two scalar lines.
    pub fn histogram(
        &mut self,
        family: &Family,
        labels: &[(&str, &str)],
        snapshot: &HistogramSnapshot,
    ) {
        for (&bound, &count) in snapshot.le.iter().zip(&snapshot.cumulative) {
            self.sample(
                family,
                "_bucket",
                labels,
                Some(format_args!("{bound}")),
                count,
            );
        }
        self.sample(
            family,
            "_bucket",
            labels,
            Some(format_args!("+Inf")),
            snapshot.count,
        );
        self.sample(family, "_sum", labels, None, snapshot.sum);
        self.sample(family, "_count", labels, None, snapshot.count);
    }

    /// Appends a sample with value one, escaping its information labels.
    pub fn info(&mut self, family: &Family, labels: &[(&str, &str)]) {
        self.sample(family, "", labels, None, 1);
    }

    /// Returns the output buffer without copying.
    pub fn into_string(self) -> String {
        self.out
    }

    fn sample(
        &mut self,
        family: &Family,
        suffix: &str,
        labels: &[(&str, &str)],
        bound: Option<fmt::Arguments<'_>>,
        value: impl fmt::Display,
    ) {
        self.out.push_str(family.name);
        self.out.push_str(suffix);
        if !labels.is_empty() || bound.is_some() {
            self.out.push('{');
            for (index, &(name, value)) in labels.iter().enumerate() {
                if index != 0 {
                    self.out.push(',');
                }
                self.out.push_str(name);
                self.out.push_str("=\"");
                escape_label(&mut self.out, value);
                self.out.push('"');
            }
            if let Some(bound) = bound {
                if !labels.is_empty() {
                    self.out.push(',');
                }
                let _ = write!(self.out, "le=\"{bound}\"");
            }
            self.out.push('}');
        }
        let _ = writeln!(self.out, " {value}");
    }
}

fn escape_label(out: &mut String, value: &str) {
    for character in value.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{HistogramSnapshot, Unit};

    use super::super::Kind;
    use super::{Exposition, Family};

    #[test]
    fn counter_line_matches_today() {
        const FAMILY: Family = Family {
            name: "brain_test_total",
            help: "a test counter.",
            kind: Kind::Counter,
        };

        let mut out = Exposition::with_capacity(128);
        out.family(&FAMILY);
        out.counter(&FAMILY, &[], 42);
        out.counter(&FAMILY, &[("shard", "0")], 7);

        assert_eq!(
            out.into_string(),
            concat!(
                "# HELP brain_test_total a test counter.\n",
                "# TYPE brain_test_total counter\n",
                "brain_test_total 42\n",
                "brain_test_total{shard=\"0\"} 7\n",
            )
        );
    }

    #[test]
    fn histogram_lines_match_today() {
        const REQUEST: Family = Family {
            name: "brain_request_duration_ms",
            help: "Request duration histogram (milliseconds) by operation.",
            kind: Kind::Histogram,
        };
        const SWEEP: Family = Family {
            name: "brain_confidence_sweep_cycle_duration_seconds",
            help: "Wall-clock duration of one ConfidenceSweepWorker cycle.",
            kind: Kind::Histogram,
        };

        let mut out = Exposition::with_capacity(1024);
        out.family(&REQUEST);
        out.histogram(
            &REQUEST,
            &[("op", "encode")],
            &HistogramSnapshot {
                le: &[
                    1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0,
                    10000.0,
                ],
                unit: Unit::Millis,
                cumulative: vec![0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                count: 1,
                sum: 2.0,
            },
        );
        out.family(&SWEEP);
        out.histogram(
            &SWEEP,
            &[("shard", "0")],
            &HistogramSnapshot {
                le: &[
                    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
                ],
                unit: Unit::Seconds,
                cumulative: vec![0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                count: 1,
                sum: 0.002,
            },
        );

        assert_eq!(
            out.into_string(),
            concat!(
                "# HELP brain_request_duration_ms Request duration histogram (milliseconds) by operation.\n",
                "# TYPE brain_request_duration_ms histogram\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"1\"} 0\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"2.5\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"5\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"10\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"25\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"50\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"100\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"250\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"500\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"1000\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"2500\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"5000\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"10000\"} 1\n",
                "brain_request_duration_ms_bucket{op=\"encode\",le=\"+Inf\"} 1\n",
                "brain_request_duration_ms_sum{op=\"encode\"} 2\n",
                "brain_request_duration_ms_count{op=\"encode\"} 1\n",
                "# HELP brain_confidence_sweep_cycle_duration_seconds Wall-clock duration of one ConfidenceSweepWorker cycle.\n",
                "# TYPE brain_confidence_sweep_cycle_duration_seconds histogram\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.001\"} 0\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.005\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.01\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.025\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.05\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.1\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.25\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"0.5\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"1\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"2.5\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"5\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"10\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"30\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_bucket{shard=\"0\",le=\"+Inf\"} 1\n",
                "brain_confidence_sweep_cycle_duration_seconds_sum{shard=\"0\"} 0.002\n",
                "brain_confidence_sweep_cycle_duration_seconds_count{shard=\"0\"} 1\n",
            )
        );
    }

    #[test]
    fn labels_are_escaped() {
        const FAMILY: Family = Family {
            name: "brain_build_info",
            help: "Build information.",
            kind: Kind::Info,
        };

        let mut out = Exposition::with_capacity(128);
        out.family(&FAMILY);
        out.info(&FAMILY, &[("version", "a\\b\"c\ndé"), ("commit", "abc")]);

        assert_eq!(
            out.into_string(),
            concat!(
                "# HELP brain_build_info Build information.\n",
                "# TYPE brain_build_info gauge\n",
                "brain_build_info{version=\"a\\\\b\\\"c\\ndé\",commit=\"abc\"} 1\n",
            )
        );
    }
}
