//! Stage timing report for `ntc decode --timing`.

use std::fmt::Write as _;
use std::time::Duration;

use latent_texture_vk::StageTimes;

/// Stage times of one full decode, summed over its band dispatches.
#[derive(Default)]
pub struct RunTimes {
    setup: Duration,
    /// `None` as soon as one band has no GPU timestamp.
    gpu_ns: Option<u64>,
    /// Same, for the channel pack and staging copy.
    pack_ns: Option<u64>,
    record: Duration,
    submit: Duration,
    wait: Duration,
    readback: Duration,
    /// Wall time of the whole band loop.
    pub total: Duration,
    dispatches: u32,
    /// Distinct kernels the bands ran on; a band can fall back on its own.
    kernels: Vec<String>,
}

impl RunTimes {
    pub fn add_band(&mut self, setup: Duration, kernel: &str, stages: &StageTimes) {
        self.gpu_ns = if self.dispatches == 0 {
            stages.gpu_dispatch_ns
        } else {
            self.gpu_ns
                .zip(stages.gpu_dispatch_ns)
                .map(|(sum, ns)| sum + ns)
        };
        self.pack_ns = if self.dispatches == 0 {
            stages.gpu_pack_ns
        } else {
            self.pack_ns
                .zip(stages.gpu_pack_ns)
                .map(|(sum, ns)| sum + ns)
        };
        self.dispatches += 1;
        self.setup += setup;
        self.record += stages.record;
        self.submit += stages.submit;
        self.wait += stages.wait;
        self.readback += stages.readback;
        if !self.kernels.iter().any(|k| k == kernel) {
            self.kernels.push(kernel.to_string());
        }
    }
}

/// What the report states besides the measurements.
pub struct Header {
    pub width: u32,
    pub height: u32,
    pub band: u32,
    pub timestamp_valid_bits: u32,
    pub timestamp_period_ns: f32,
}

/// `values` must not be empty.
fn median_min_max(values: &[f64]) -> (f64, f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0;
    (median, sorted[0], sorted[n - 1])
}

/// One report row in ms; `n/a` unless every run has a value.
fn line(out: &mut String, label: &str, runs: &[RunTimes], ms: impl Fn(&RunTimes) -> Option<f64>) {
    let value = match runs.iter().map(ms).collect::<Option<Vec<_>>>() {
        Some(values) => {
            let (median, min, max) = median_min_max(&values);
            format!("{median:.3} [{min:.3}, {max:.3}]")
        }
        None => "n/a".to_string(),
    };
    let _ = writeln!(out, "  {label:<35} {value}");
}

fn millis(d: Duration) -> Option<f64> {
    Some(d.as_secs_f64() * 1e3)
}

/// `runs` must not be empty; all runs decode the same bands.
pub fn render(runs: &[RunTimes], header: &Header) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "timing: {} runs, {} dispatches per run ({}-row bands), ms per {}x{} decode: median [min, max]",
        runs.len(),
        runs[0].dispatches,
        header.band,
        header.width,
        header.height
    );
    let _ = writeln!(
        out,
        "GPU (vkCmdWriteTimestamp, timestampValidBits {}, timestampPeriod {} ns)",
        header.timestamp_valid_bits, header.timestamp_period_ns
    );
    line(&mut out, "latent sampling + MLP + writeback", runs, |r| {
        r.gpu_ns.map(|ns| ns as f64 / 1e6)
    });
    let _ = writeln!(
        out,
        "  (one compute dispatch per band, {} kernel: timestamps cannot separate these three stages)",
        runs[0].kernels.join(" + ")
    );
    line(&mut out, "channel pack + staging copy", runs, |r| {
        r.pack_ns.map(|ns| ns as f64 / 1e6)
    });
    let _ = writeln!(out, "CPU wall");
    line(&mut out, "job setup (latent load + upload)", runs, |r| {
        millis(r.setup)
    });
    line(&mut out, "command recording", runs, |r| millis(r.record));
    line(&mut out, "queue submit", runs, |r| millis(r.submit));
    line(&mut out, "fence wait (includes GPU time)", runs, |r| {
        millis(r.wait)
    });
    line(&mut out, "readback (memcpy)", runs, |r| millis(r.readback));
    line(&mut out, "decode loop total", runs, |r| millis(r.total));
    let _ = writeln!(
        out,
        "  (total also includes job teardown, which has no row)"
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use latent_texture_vk::StageTimes;
    use std::time::Duration;

    fn header() -> Header {
        Header {
            width: 4096,
            height: 4096,
            band: 128,
            timestamp_valid_bits: 64,
            timestamp_period_ns: 10.0,
        }
    }

    fn stages(gpu_dispatch_ns: Option<u64>) -> StageTimes {
        StageTimes {
            gpu_dispatch_ns,
            gpu_pack_ns: gpu_dispatch_ns,
            record: Duration::from_millis(1),
            submit: Duration::from_millis(2),
            wait: Duration::from_millis(3),
            readback: Duration::from_millis(4),
        }
    }

    fn run(bands: &[Option<u64>]) -> RunTimes {
        let mut run = RunTimes::default();
        for &gpu in bands {
            run.add_band(Duration::from_millis(5), "coopmat32", &stages(gpu));
        }
        run.total = Duration::from_millis(40);
        run
    }

    fn row<'a>(report: &'a str, label: &str) -> &'a str {
        report.lines().find(|l| l.contains(label)).unwrap()
    }

    #[test]
    fn median_min_max_odd_and_even() {
        assert_eq!(median_min_max(&[3.0, 1.0, 2.0]), (2.0, 1.0, 3.0));
        assert_eq!(median_min_max(&[4.0, 1.0, 2.0, 3.0]), (2.5, 1.0, 4.0));
    }

    #[test]
    fn report_states_that_gpu_stages_are_inseparable() {
        let report = render(&[run(&[Some(1_500_000), Some(2_000_000)])], &header());
        assert!(report.contains("latent sampling + MLP + writeback"));
        assert!(report.contains("cannot separate"));
        assert!(report.contains("2 dispatches per run (128-row bands)"));
        assert!(report.contains("coopmat32 kernel"));
        assert!(row(&report, "latent sampling + MLP").contains("3.500 [3.500, 3.500]"));
        assert!(row(&report, "job setup").contains("10.000"));
        assert!(row(&report, "fence wait").contains("6.000"));
        assert!(
            report
                .lines()
                .skip_while(|l| !l.contains("decode loop total"))
                .nth(1)
                == Some("  (total also includes job teardown, which has no row)")
        );
    }

    #[test]
    fn missing_gpu_timestamps_print_na() {
        for bands in [[None, None], [Some(1_000), None], [None, Some(1_000)]] {
            let report = render(&[run(&bands)], &header());
            let gpu = row(&report, "latent sampling + MLP");
            assert!(gpu.contains("n/a"), "{gpu}");
            assert!(!gpu.contains("0.000"), "{gpu}");
        }
    }
}
