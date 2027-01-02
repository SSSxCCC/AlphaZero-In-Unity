//! Replay samples for training: an encoded 4-plane input, a policy target
//! vector over cells, and a value target.
//!
//! Self-play generation is not part of this comparison crate; samples come
//! from a built-in deterministic synthetic generator or a binary replay file.
//!
//! Binary replay file format (all little-endian):
//! - `u64` sample count
//! - per sample: `4 * cells` f32 input, `cells` f32 policy target, 1 f32 value

/// One replay sample.
#[derive(Clone, Debug)]
pub struct ReplaySample {
    /// Encoded 4-plane input (`PLANES * cells`), same layout as
    /// [`boardgame_core::conv::ConvNet::encode`].
    pub input: Vec<f32>,
    /// Policy target distribution over cells (length `cells`).
    pub policy_target: Vec<f32>,
    /// Value target in [-1, 1].
    pub value: f32,
}

/// Deterministic splitmix64 RNG (avoids rand-version drift in tests).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e3779b97f4a7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform float in [0, 1).
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// Deterministic synthetic samples resembling encoded positions.
pub fn synthetic(width: usize, height: usize, n: usize, seed: u64) -> Vec<ReplaySample> {
    let cells = width * height;
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let mut input = vec![0.0f32; 4 * cells];
            for i in 0..cells {
                if rng.f32() < 0.25 {
                    input[i] = 1.0;
                }
                if rng.f32() < 0.25 {
                    input[cells + i] = 1.0;
                }
            }
            let last = (rng.f32() * cells as f32) as usize % cells;
            input[2 * cells + last] = 1.0;
            if rng.f32() < 0.5 {
                for i in 0..cells {
                    input[3 * cells + i] = 1.0;
                }
            }
            // Random normalized policy target.
            let mut target = vec![0.0f32; cells];
            let mut sum = 0.0f32;
            for t in target.iter_mut() {
                *t = rng.f32() * 0.1 + 0.01;
                sum += *t;
            }
            for t in target.iter_mut() {
                *t /= sum;
            }
            let value = rng.f32() * 2.0 - 1.0;
            ReplaySample {
                input,
                policy_target: target,
                value,
            }
        })
        .collect()
}

/// Samples with a shared target (one-hot policy at `target_cell`, fixed
/// value) over varied inputs — useful for smoke training where the loss can
/// actually decrease.
pub fn shared_target(
    width: usize,
    height: usize,
    n: usize,
    target_cell: usize,
    value: f32,
    seed: u64,
) -> Vec<ReplaySample> {
    let cells = width * height;
    let mut rng = Rng::new(seed);
    let mut target = vec![0.0f32; cells];
    target[target_cell % cells] = 1.0;
    (0..n)
        .map(|_| {
            let mut input = vec![0.0f32; 4 * cells];
            for i in 0..cells {
                if rng.f32() < 0.25 {
                    input[i] = 1.0;
                }
                if rng.f32() < 0.25 {
                    input[cells + i] = 1.0;
                }
            }
            ReplaySample {
                input,
                policy_target: target.clone(),
                value,
            }
        })
        .collect()
}

/// Load samples from a binary replay file (see module docs).
pub fn load_file(path: &std::path::Path, cells: usize) -> std::io::Result<Vec<ReplaySample>> {
    let buf = std::fs::read(path)?;
    let mut cur = 0usize;
    let err = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string());

    let read_u64 = |cur: &mut usize| -> std::io::Result<u64> {
        if *cur + 8 > buf.len() {
            return Err(err("truncated replay file"));
        }
        let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
        *cur += 8;
        Ok(v)
    };
    let read_f32s = |cur: &mut usize, n: usize| -> std::io::Result<Vec<f32>> {
        if *cur + n * 4 > buf.len() {
            return Err(err("truncated replay file"));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap()));
            *cur += 4;
        }
        Ok(out)
    };

    let n = read_u64(&mut cur)? as usize;
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let input = read_f32s(&mut cur, 4 * cells)?;
        let policy_target = read_f32s(&mut cur, cells)?;
        let mut v = read_f32s(&mut cur, 1)?;
        samples.push(ReplaySample {
            input,
            policy_target,
            value: v.pop().unwrap_or(0.0),
        });
    }
    Ok(samples)
}