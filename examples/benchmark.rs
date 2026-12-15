//! Time warmed inference only. The default synthetic weights are for timing, never scoring.
use nanosig::Model;
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = match std::env::args_os().nth(1) {
        Some(path) => std::fs::read(path)?,
        // A repeated byte gives finite scales, weights and biases in every layer.
        None => vec![0x38; Model::PACKED_BYTES],
    };
    let model = Model::from_bytes(&bytes)?;
    for count in [1, 10, 50, 100] {
        let samples: Vec<_> = (0..count)
            .map(|i| format!("Sample number {i} café! ").repeat((i + 4) % 12 + 1))
            .collect();
        let texts: Vec<_> = samples.iter().map(String::as_str).collect();
        let repetitions = 200 / count;
        black_box(model.embed(&texts)?);
        let mut times = [0.; 11];
        for elapsed in &mut times {
            let start = Instant::now();
            for _ in 0..repetitions {
                black_box(model.embed(black_box(&texts))?);
            }
            *elapsed = start.elapsed().as_secs_f64() * 1000. / repetitions as f64;
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{count:3} posts   {:.4} ms per collection (median)",
            times[5]
        );
    }
    Ok(())
}
