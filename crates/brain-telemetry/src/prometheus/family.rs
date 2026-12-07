/// Metric sample kind with a constant-time mapping to a Prometheus type.
pub enum Kind {
    /// A cumulative counter.
    Counter,
    /// A point-in-time reading.
    Gauge,
    /// Cumulative buckets, sum, and observation count.
    Histogram,
    /// A gauge with value one whose labels carry the information.
    Info,
}

/// Returns the Prometheus type keyword with no allocation.
pub fn prometheus_type(kind: &Kind) -> &'static str {
    match kind {
        Kind::Counter => "counter",
        Kind::Gauge | Kind::Info => "gauge",
        Kind::Histogram => "histogram",
    }
}

/// Static metric metadata. Describing a family requires no allocation.
pub struct Family {
    /// Metric name, including any unit or type suffix.
    pub name: &'static str,
    /// Text for the HELP line.
    pub help: &'static str,
    /// Type and sample shape for the family.
    pub kind: Kind,
}
