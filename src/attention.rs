use crate::{CHUNK_WIDTH, Model};

pub const MAX_CHUNKS: usize = 16;

const HEADS: usize = 4;
const HEAD_WIDTH: usize = CHUNK_WIDTH / HEADS;
type ChunkVec = [f32; CHUNK_WIDTH];
type Head = [f32; HEAD_WIDTH];
type Scores = [f32; HEADS];
type Interleaved = [Scores; HEAD_WIDTH];

// Keep the four heads adjacent so each dot-product step can use one SIMD vector.
fn interleave(heads: &[Head; HEADS]) -> Interleaved {
    std::array::from_fn(|i| std::array::from_fn(|h| heads[h][i]))
}

pub struct State {
    queries: Interleaved,
    keys: Interleaved,
    values: [Head; HEADS],
    residual: ChunkVec,
}

impl State {
    pub fn new(residual: &ChunkVec, qkv: &[f32; 3 * CHUNK_WIDTH]) -> Self {
        let (heads, _) = qkv.as_chunks::<HEAD_WIDTH>();
        let (groups, _) = heads.as_chunks::<HEADS>();
        Self {
            queries: interleave(&groups[0]),
            keys: interleave(&groups[1]),
            values: groups[2],
            residual: *residual,
        }
    }

    fn scores(&self, key: &Interleaved) -> Scores {
        let mut dots = [0.; HEADS];
        for (q, k) in self.queries.iter().zip(key) {
            for head in 0..HEADS {
                dots[head] += q[head] * k[head];
            }
        }
        dots.map(|v| v / (HEAD_WIDTH as f32).sqrt())
    }

    fn attend(&self, states: &[Self]) -> ChunkVec {
        let mut scores = [[0.; HEADS]; MAX_CHUNKS];
        let mut best = [f32::NEG_INFINITY; HEADS];
        for (score, state) in scores.iter_mut().zip(states) {
            *score = self.scores(&state.keys);
            for h in 0..HEADS {
                best[h] = best[h].max(score[h]);
            }
        }
        let mut context = [0.; CHUNK_WIDTH];
        let (heads, _) = context.as_chunks_mut::<HEAD_WIDTH>();
        for (head, output) in heads.iter_mut().enumerate() {
            *output = weighted_values(states, &scores, head, best[head]);
        }
        context
    }
}

fn weighted_values(states: &[State], scores: &[Scores], head: usize, maximum: f32) -> Head {
    let mut total = 0.;
    let mut output = [0.; HEAD_WIDTH];
    for (score, state) in scores.iter().zip(states) {
        let weight = (score[head] - maximum).exp();
        total += weight;
        for (dst, value) in output.iter_mut().zip(&state.values[head]) {
            *dst += weight * value;
        }
    }
    output.map(|v| v / total)
}

impl Model {
    pub(crate) fn pool_chunks(&self, states: &[State]) -> ChunkVec {
        let mut sum = [0.; CHUNK_WIDTH];
        let mut squares = [0.; CHUNK_WIDTH];
        let mut peak = [f32::NEG_INFINITY; CHUNK_WIDTH];
        for state in states {
            let projected = self.attention.apply(&state.attend(states));
            for i in 0..CHUNK_WIDTH {
                let value = projected[i] + state.residual[i];
                sum[i] += value;
                squares[i] += value * value;
                peak[i] = peak[i].max(value);
            }
        }
        let count = states.len() as f32;
        std::array::from_fn(|i| {
            let mean = sum[i] / count;
            let sd = ((squares[i] / count - mean.powi(2)).max(0.) + 1e-6).sqrt();
            0.65 * (mean + sd) + 0.35 * peak[i]
        })
    }
}
