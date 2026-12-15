use crate::{MAX_POSTS, Model, Vector, WIDTH};

const HEADS: usize = 4;
const HEAD_WIDTH: usize = WIDTH / HEADS;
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
    residual: Vector,
}

impl State {
    pub(crate) fn new(residual: &Vector, qkv: &[f32; 3 * WIDTH]) -> Self {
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

    fn attend(&self, states: &[Self]) -> Vector {
        let mut scores = [[0.; HEADS]; MAX_POSTS];
        let mut best = [f32::NEG_INFINITY; HEADS];
        for (score, state) in scores.iter_mut().zip(states) {
            *score = self.scores(&state.keys);
            for h in 0..HEADS {
                best[h] = best[h].max(score[h]);
            }
        }
        let mut context = [0.; WIDTH];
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
    pub(crate) fn pool(&self, states: &[State]) -> Vector {
        let mut sum = [0.; WIDTH];
        let mut squares = [0.; WIDTH];
        let mut peak = [f32::NEG_INFINITY; WIDTH];
        for state in states {
            let projected = self.attention.apply(&state.attend(states));
            for i in 0..WIDTH {
                let value = projected[i] + state.residual[i];
                sum[i] += value;
                squares[i] += value * value;
                peak[i] = peak[i].max(value);
            }
        }
        let count = states.len() as f32;
        std::array::from_fn(|i| {
            let mean = sum[i] / count;
            let variance = (squares[i] / count - mean * mean).max(0.);
            0.65 * (mean + (variance + 1e-6).sqrt()) + 0.35 * peak[i]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_scores_match_independent_dot_products() {
        let weights = std::array::from_fn(|i| (i % 31) as f32 - 15.);
        let state = State::new(&[0.; WIDTH], &weights);
        let scores = state.scores(&state.keys);

        for (head, score) in scores.iter().enumerate() {
            let start = head * HEAD_WIDTH;
            let query = &weights[start..start + HEAD_WIDTH];
            let key = &weights[WIDTH + start..WIDTH + start + HEAD_WIDTH];
            let dot = query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>();
            assert_eq!(
                score.to_bits(),
                (dot / (HEAD_WIDTH as f32).sqrt()).to_bits()
            );
        }
    }

    #[test]
    fn each_attention_head_uses_its_own_values() {
        let state = |offset: f32| State {
            queries: [[0.; HEADS]; HEAD_WIDTH],
            keys: [[0.; HEADS]; HEAD_WIDTH],
            values: std::array::from_fn(|i| [i as f32 + offset; HEAD_WIDTH]),
            residual: [0.; WIDTH],
        };
        let states = [state(0.), state(2.)];
        let context = states[0].attend(&states);
        // Equal logits give the arithmetic mean of the two values.
        for (i, head) in context.as_chunks::<HEAD_WIDTH>().0.iter().enumerate() {
            assert!(
                head.iter()
                    .all(|x| x.to_bits() == (i as f32 + 1.).to_bits())
            );
        }
    }
}
