//! Statistics of a tensor: enough to see whether weights or gradients are
//! exploding, vanishing or dying, without storing the tensor itself.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::record::{Histogram, Num};

/// Default number of histogram bins.
pub const DEFAULT_BINS: usize = 64;

/// Summary of the values in one tensor.
///
/// `min`, `max`, `mean`, `std` and `norm` cover the finite values only;
/// non-finite values are counted in `nan` and `inf`.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct TensorStats {
    /// Number of elements.
    pub n: u64,
    /// Smallest finite value.
    pub min: Num,
    /// Largest finite value.
    pub max: Num,
    /// Mean of the finite values.
    pub mean: Num,
    /// Population standard deviation.
    pub std: Num,
    /// Euclidean (L2) norm.
    pub norm: Num,
    /// Elements that are exactly zero.
    pub zeros: u64,
    /// Elements that are NaN.
    pub nan: u64,
    /// Elements that are infinite.
    pub inf: u64,
    /// Histogram of the finite values.
    pub hist: Histogram,
}

/// Element type of a raw little-endian buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// 32-bit floats.
    F32,
    /// 64-bit floats.
    F64,
}

impl Dtype {
    /// Read a dtype name: `float32`, `f32` or `<f4`, and likewise for 64 bits.
    ///
    /// # Errors
    ///
    /// Fails for any other name.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "f32" | "float32" | "<f4" => Ok(Self::F32),
            "f64" | "float64" | "<f8" => Ok(Self::F64),
            other => Err(Error::invalid(format!(
                "unsupported dtype '{other}' (expected float32 or float64)"
            ))),
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

impl TensorStats {
    /// Statistics of 32-bit floats, with a histogram of `bins` bins.
    pub fn from_f32(data: &[f32], bins: usize) -> Self {
        compute(|| data.iter().map(|&v| f64::from(v)), bins)
    }

    /// Statistics of 64-bit floats, with a histogram of `bins` bins.
    pub fn from_f64(data: &[f64], bins: usize) -> Self {
        compute(|| data.iter().copied(), bins)
    }

    /// Statistics of a little-endian buffer, which need not be aligned.
    ///
    /// # Errors
    ///
    /// Fails when the buffer's length is not a whole number of elements.
    pub fn from_le_bytes(bytes: &[u8], dtype: Dtype, bins: usize) -> Result<Self> {
        if !bytes.len().is_multiple_of(dtype.size()) {
            return Err(Error::invalid(format!(
                "buffer of {} bytes is not a whole number of {}-byte elements",
                bytes.len(),
                dtype.size()
            )));
        }
        Ok(match dtype {
            Dtype::F32 => compute(
                || {
                    let (chunks, _) = bytes.as_chunks::<4>();
                    chunks.iter().map(|c| f64::from(f32::from_le_bytes(*c)))
                },
                bins,
            ),
            Dtype::F64 => compute(
                || {
                    let (chunks, _) = bytes.as_chunks::<8>();
                    chunks.iter().map(|c| f64::from_le_bytes(*c))
                },
                bins,
            ),
        })
    }
}

/// Two passes: moments and range first, then the histogram over that range.
fn compute<I, F>(values: F, bins: usize) -> TensorStats
where
    F: Fn() -> I,
    I: Iterator<Item = f64>,
{
    let bins = bins.clamp(1, 4096);
    let (mut n, mut finite, mut zeros, mut nan, mut inf) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in values() {
        n += 1;
        if v.is_finite() {
            finite += 1;
            sum += v;
            sum_sq += v * v;
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
            if v == 0.0 {
                zeros += 1;
            }
        } else if v.is_nan() {
            nan += 1;
        } else {
            inf += 1;
        }
    }
    if finite == 0 {
        return TensorStats {
            n,
            min: Num(f64::NAN),
            max: Num(f64::NAN),
            mean: Num(f64::NAN),
            std: Num(f64::NAN),
            norm: Num(f64::NAN),
            zeros,
            nan,
            inf,
            hist: Histogram {
                lo: Num(0.0),
                hi: Num(0.0),
                counts: vec![0; bins],
            },
        };
    }
    let mean = sum / finite as f64;
    let variance = (sum_sq / finite as f64 - mean * mean).max(0.0);

    let mut counts = vec![0u64; bins];
    let width = max - min;
    if width > 0.0 {
        let scale = bins as f64 / width;
        let top = bins - 1;
        for v in values() {
            if v.is_finite() {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a float cast to an integer saturates; the value is not below zero"
                )]
                let bin = (((v - min) * scale) as usize).min(top);
                counts[bin] += 1;
            }
        }
    } else {
        // Every value is the same: one spike in the middle.
        counts[bins / 2] = finite;
    }

    TensorStats {
        n,
        min: Num(min),
        max: Num(max),
        mean: Num(mean),
        std: Num(variance.sqrt()),
        norm: Num(sum_sq.sqrt()),
        zeros,
        nan,
        inf,
        hist: Histogram {
            lo: Num(min),
            hi: Num(max),
            counts,
        },
    }
}

impl Histogram {
    /// Redistribute the counts onto `bins` equal bins over `[lo, hi]`,
    /// splitting each source bin by overlap. Used to draw histograms from
    /// different steps on one shared axis.
    pub fn rebin(&self, lo: f64, hi: f64, bins: usize) -> Vec<f64> {
        let mut out = vec![0.0; bins];
        let n = self.counts.len();
        if bins == 0 || n == 0 || hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
            return out;
        }
        let (src_lo, src_hi) = (self.lo.0, self.hi.0);
        let out_width = (hi - lo) / bins as f64;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a float cast to an integer saturates: below zero becomes bin 0"
        )]
        let place = |x: f64| (((x - lo) / out_width) as usize).min(bins - 1);
        if src_hi.partial_cmp(&src_lo) != Some(std::cmp::Ordering::Greater) {
            // A degenerate source range holds all its mass at one point.
            let total: u64 = self.counts.iter().sum();
            if total > 0 && src_lo >= lo && src_lo <= hi {
                out[place(src_lo)] += total as f64;
            }
            return out;
        }
        let src_width = (src_hi - src_lo) / n as f64;
        for (i, &count) in self.counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let a = src_lo + i as f64 * src_width;
            let b = a + src_width;
            let (first, last) = (place(a.max(lo)), place(b.min(hi)));
            for (j, slot) in out.iter_mut().enumerate().take(last + 1).skip(first) {
                let c = lo + j as f64 * out_width;
                let overlap = (b.min(c + out_width) - a.max(c)).max(0.0);
                *slot += count as f64 * overlap / src_width;
            }
        }
        out
    }

    /// How many values the histogram holds.
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn moments_match_hand_computed_values() {
        let s = TensorStats::from_f64(&[1.0, 2.0, 3.0, 4.0], 4);
        assert_eq!(s.n, 4);
        assert_eq!(s.min.0, 1.0);
        assert_eq!(s.max.0, 4.0);
        assert!(close(s.mean.0, 2.5));
        assert!(close(s.std.0, 1.25f64.sqrt()));
        assert!(close(s.norm.0, 30f64.sqrt()));
        assert_eq!(s.hist.counts, vec![1, 1, 1, 1]);
        assert_eq!((s.zeros, s.nan, s.inf), (0, 0, 0));
    }

    #[test]
    fn non_finite_values_are_counted_and_left_out_of_moments() {
        let s = TensorStats::from_f32(&[0.0, f32::NAN, 2.0, f32::INFINITY, f32::NEG_INFINITY], 2);
        assert_eq!(s.n, 5);
        assert_eq!((s.zeros, s.nan, s.inf), (1, 1, 2));
        assert_eq!((s.min.0, s.max.0), (0.0, 2.0));
        assert!(close(s.mean.0, 1.0));
        assert_eq!(s.hist.counts, vec![1, 1]);
        assert_eq!(s.hist.total(), 2);
    }

    #[test]
    fn empty_constant_and_all_nan_tensors_do_not_panic() {
        let empty = TensorStats::from_f32(&[], 8);
        assert_eq!(empty.n, 0);
        assert!(empty.mean.0.is_nan());
        assert_eq!(empty.hist.total(), 0);

        let constant = TensorStats::from_f32(&[0.5; 10], 8);
        assert_eq!((constant.min.0, constant.max.0), (0.5, 0.5));
        assert_eq!(constant.std.0, 0.0);
        assert_eq!(constant.hist.total(), 10);

        let nans = TensorStats::from_f64(&[f64::NAN; 3], 8);
        assert_eq!(nans.nan, 3);
        assert!(nans.norm.0.is_nan());
    }

    #[test]
    fn bytes_give_the_same_answer_as_typed_slices_even_unaligned() {
        let data: Vec<f32> = (0..1000)
            .map(|i| ((i * 37) % 101) as f32 / 7.0 - 5.0)
            .collect();
        let mut bytes = vec![0u8]; // shift by one byte to break alignment
        for v in &data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let from_bytes = TensorStats::from_le_bytes(&bytes[1..], Dtype::F32, 16).unwrap();
        assert_eq!(from_bytes, TensorStats::from_f32(&data, 16));
        assert_eq!(from_bytes.hist.total(), 1000);

        let doubles: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        let mut bytes = Vec::new();
        for v in &doubles {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            TensorStats::from_le_bytes(&bytes, Dtype::F64, 16).unwrap(),
            TensorStats::from_f64(&doubles, 16)
        );
        assert!(TensorStats::from_le_bytes(&bytes[..7], Dtype::F64, 16).is_err());
        assert!(Dtype::parse("int8").is_err());
    }

    #[test]
    fn rebin_preserves_mass_inside_the_target_range() {
        let h = Histogram {
            lo: Num(0.0),
            hi: Num(4.0),
            counts: vec![4, 0, 8, 2],
        };
        // Same range, half the bins.
        assert_eq!(h.rebin(0.0, 4.0, 2), vec![4.0, 10.0]);
        // Same range, twice the bins: each source bin splits evenly.
        assert_eq!(
            h.rebin(0.0, 4.0, 8),
            vec![2.0, 2.0, 0.0, 0.0, 4.0, 4.0, 1.0, 1.0]
        );
        // A wider range keeps all of it.
        let wide = h.rebin(-4.0, 8.0, 6);
        assert!(close(wide.iter().sum::<f64>(), 14.0), "{wide:?}");
        // A degenerate source lands in one bin.
        let spike = Histogram {
            lo: Num(1.0),
            hi: Num(1.0),
            counts: vec![0, 5, 0],
        };
        assert_eq!(spike.rebin(0.0, 2.0, 4), vec![0.0, 0.0, 5.0, 0.0]);
        // Right on the edges of the range, it lands in the first or the
        // last bin, not beyond them.
        assert_eq!(spike.rebin(0.0, 1.0, 4), vec![0.0, 0.0, 0.0, 5.0]);
        assert_eq!(spike.rebin(1.0, 2.0, 4), vec![5.0, 0.0, 0.0, 0.0]);
        // Nonsense targets give an empty result instead of a panic.
        assert_eq!(h.rebin(1.0, 1.0, 3), vec![0.0; 3]);
        assert!(h.rebin(f64::NAN, 1.0, 3).iter().all(|&v| v == 0.0));
    }
}
