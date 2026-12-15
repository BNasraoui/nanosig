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
        let once = median_ms(200 / count, || {
            black_box(model.embed(black_box(&texts))?);
            Ok(())
        })?;
        let rebuild = median_ms(1, || {
            for length in 1..=count {
                black_box(model.embed(black_box(&texts[..length]))?);
            }
            Ok(())
        })?;
        let incremental = median_ms(1, || {
            let mut collection = model.collection();
            for text in &texts {
                collection.push(black_box(text))?;
                black_box(collection.embed()?);
            }
            Ok(())
        })?;
        println!(
            "{count:3} posts   once {once:.3} ms   all prefixes from scratch {rebuild:.3} ms   incremental {incremental:.3} ms"
        );
    }
    Ok(())
}

fn median_ms(
    repetitions: usize,
    mut run: impl FnMut() -> Result<(), &'static str>,
) -> Result<f64, &'static str> {
    run()?;
    let mut times = [0.; 7];
    for elapsed in &mut times {
        let start = Instant::now();
        for _ in 0..repetitions {
            run()?;
        }
        *elapsed = start.elapsed().as_secs_f64() * 1000. / repetitions as f64;
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}
