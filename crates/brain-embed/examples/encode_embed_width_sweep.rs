//! Prices one BGE-small forward pass against the number of texts inside it,
//! at the fan-out width a shard actually runs with.
//!
//! The ENCODE write path embeds through a per-shard window that collects
//! whatever texts are waiting into one forward pass, so the shard's write
//! ceiling is `texts_per_batch / batch_seconds`. This reports that ratio at
//! each width the window can produce, plus the serial cost of the same texts,
//! so the amortisation the window buys is visible rather than assumed.
//!
//! Both halves of the fan-out read `RAYON_NUM_THREADS`: candle consults it for
//! the matmul split and a rayon pool built without an explicit width takes it
//! as its width. The server settles that variable to cores divided by shards
//! before the model loads, which is 1 at the default shard count. Set it in
//! the environment to price the regime you care about; the report states the
//! split and the width it observed so a run is self-describing.
//!
//! `BRAIN_EMBED_MODEL_DIR` names the model directory. `SWEEP_REPEATS` sets how
//! many passes each width is timed over (default 20); the median is reported.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_embed::{
    embed_batch, embed_text, encode_batch, matmul_split_count, EmbedderConfig, ModelHandle,
};

/// The batch widths the window can produce, bounded by `MAX_BATCH_TEXTS`.
const WIDTHS: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// A memory of the length an agent note actually runs to, so the token count
/// the pass pays for is representative rather than minimal.
fn passage(round: usize, row: usize) -> String {
    format!(
        "Memory {round:04}/{row:04}: the deployment was rolled back after the \
         gateway reported brain_ok=false, and the operator minted a fresh \
         service key against the admin endpoint before retrying the write."
    )
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var("BRAIN_EMBED_MODEL_DIR")
        .map_err(|_| "set BRAIN_EMBED_MODEL_DIR to a bge-small-en-v1.5 directory")?;
    let repeats: usize = std::env::var("SWEEP_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);

    let handle = ModelHandle::load(&EmbedderConfig::new(PathBuf::from(dir)))?;

    // Token count decides the cost of a pass, and a batch pads every row to
    // the longest, so the uniform shape here is reported rather than implied.
    let probe = passage(0, 0);
    let tokenized = encode_batch(handle.tokenizer(), &[probe.as_str()], handle.device())?;
    let tokens = tokenized.actual_lengths[0];

    // Warm the weights and any lazy allocation so the first width is not
    // charged for them.
    for _ in 0..3 {
        embed_text(&handle, &probe)?;
    }

    println!(
        "cores={} rayon_num_threads={} candle_matmul_split={} tokens_per_text={} repeats={}",
        std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
        matmul_split_count(),
        tokens,
        repeats,
    );
    println!(
        "{:>6} {:>12} {:>12} {:>14} {:>14} {:>9}",
        "texts", "batch_ms", "per_text_ms", "batch_texts/s", "serial_texts/s", "speedup"
    );

    for width in WIDTHS {
        let mut batch_ms = Vec::with_capacity(repeats);
        let mut serial_ms = Vec::with_capacity(repeats);
        for round in 0..repeats {
            // Fresh text every pass so no cache anywhere can answer, with the
            // shape held constant across the widths.
            let owned: Vec<String> = (0..width).map(|row| passage(round, row)).collect();
            let texts: Vec<&str> = owned.iter().map(String::as_str).collect();

            let began = Instant::now();
            let vectors = embed_batch(&handle, &texts)?;
            batch_ms.push(began.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(vectors.len(), width);

            let serial_owned: Vec<String> = (0..width)
                .map(|row| passage(round + repeats, row))
                .collect();
            let began = Instant::now();
            for text in &serial_owned {
                embed_text(&handle, text)?;
            }
            serial_ms.push(began.elapsed().as_secs_f64() * 1000.0);
        }
        let batch = median(&mut batch_ms);
        let serial = median(&mut serial_ms);
        let per_text = batch / width as f64;
        println!(
            "{width:>6} {batch:>12.2} {per_text:>12.2} {:>14.1} {:>14.1} {:>8.2}x",
            width as f64 * 1000.0 / batch,
            width as f64 * 1000.0 / serial,
            serial / batch,
        );
    }

    // Many shards embedding at once is the deployed shape: each shard holds its
    // own blocking thread and its own intra-op pool, and all of them share the
    // one loaded model through an `Arc`. The ceiling the write path actually
    // has is this aggregate, not one shard's rate multiplied out, because the
    // passes contend for memory bandwidth whatever the core count says.
    let shards: usize = std::env::var("SWEEP_SHARDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .saturating_sub(1)
                .max(1)
        });
    let window = Duration::from_secs(
        std::env::var("SWEEP_WINDOW_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6),
    );
    let shared = Arc::new(handle);
    println!("\nconcurrent shards={shards} window_secs={}", window.as_secs());
    println!(
        "{:>6} {:>10} {:>14} {:>16} {:>14}",
        "texts", "shards", "texts_total", "aggregate_t/s", "per_shard_t/s"
    );
    for width in [1usize, 8, 15, 32] {
        let deadline = Instant::now() + window;
        let mut threads = Vec::with_capacity(shards);
        for shard in 0..shards {
            let model = Arc::clone(&shared);
            threads.push(std::thread::spawn(move || {
                let mut done = 0usize;
                let mut round = 0usize;
                while Instant::now() < deadline {
                    let owned: Vec<String> = (0..width)
                        .map(|row| passage(round + shard * 100_000, row))
                        .collect();
                    let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
                    embed_batch(&model, &texts).expect("embedding a shard batch");
                    done += width;
                    round += 1;
                }
                done
            }));
        }
        let total: usize = threads.into_iter().map(|t| t.join().unwrap()).sum();
        let rate = total as f64 / window.as_secs_f64();
        println!(
            "{width:>6} {shards:>10} {total:>14} {rate:>16.1} {:>14.1}",
            rate / shards as f64
        );
    }
    Ok(())
}
