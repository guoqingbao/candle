//! Inference-only block layouts from ggml-common.h and ggml-quants.c.
//! The byte arrays have alignment 1, including odd-stride MXFP4 blocks.
use super::{GgmlDType, GgmlType};
use crate::Result;

fn scale(b: &[u8], pos: usize) -> f32 {
    half::f16::from_le_bytes([b[pos], b[pos + 1]]).to_f32()
}

fn e4m3(x: u8) -> f32 {
    let mantissa = (x & 7) as f32;
    let exponent = (x >> 3) & 15;
    if exponent == 0 {
        mantissa / 512.
    } else {
        (8. + mantissa) * f32::from_bits((u32::from(exponent) + 117) << 23)
    }
}

const FP4: [f32; 16] = [
    0., 1., 2., 3., 4., 6., 8., 12., -0., -1., -2., -3., -4., -6., -8., -12.,
];

// Five interleaved trits per byte, with four in each tail byte.
fn trit(b: &[u8], i: usize, group: usize) -> f32 {
    let (byte, digit) = if i < group * 5 {
        (i % group, i / group)
    } else if i < group * 7 + group / 2 {
        (group + i % (group / 2), i / (group / 2) - 10)
    } else {
        (group * 3 / 2 + i % (group / 8), i / (group / 8) - 60)
    };
    let value = b[byte].wrapping_mul([1, 3, 9, 27, 81][digit]);
    (((value as u16 * 3) >> 8) as f32 - 1.) * scale(b, b.len() - 2)
}

#[inline]
fn unpack(dtype: GgmlDType, b: &[u8], i: usize) -> f32 {
    use GgmlDType::*;
    match dtype {
        Q1_0 => {
            if b[2 + i / 8] >> (i % 8) & 1 == 0 {
                -scale(b, 0)
            } else {
                scale(b, 0)
            }
        }
        Q2_0 => scale(b, 0) * (((b[2 + i / 4] >> (2 * (i % 4))) & 3) as f32 - 1.),
        TQ1_0 => trit(b, i, 32),
        PTQ1_0 => trit(b, i, 16),
        TQ2_0 => {
            scale(b, 64) * (((b[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3) as f32 - 1.)
        }
        MXFP4 => {
            let e = b[0] as u32;
            let d = f32::from_bits(if e < 2 {
                0x00200000 << e
            } else {
                (e - 1) << 23
            });
            d * FP4[(b[1 + i % 16] >> (i / 16 * 4) & 15) as usize]
        }
        NVFP4 => {
            let e = b[i / 16];
            let d = if e & 127 == 127 { 0. } else { e4m3(e) * 0.5 };
            d * FP4[(b[4 + i / 16 * 8 + i % 8] >> (i / 8 % 2 * 4) & 15) as usize]
        }
        F8_E4M3 => {
            if b[0] & 127 == 127 {
                f32::NAN
            } else if b[0] >= 128 {
                -e4m3(b[0])
            } else {
                e4m3(b[0])
            }
        }
        _ => unreachable!(),
    }
}

macro_rules! packed {
    ($name:ident, $dtype:ident, $lanes:literal, $bytes:literal) => {
        #[repr(transparent)]
        #[derive(Clone, Debug)]
        pub struct $name([u8; $bytes]);
        impl GgmlType for $name {
            const DTYPE: GgmlDType = GgmlDType::$dtype;
            const BLCK_SIZE: usize = $lanes;
            type VecDotType = f32;

            fn from_float(_: &[f32], _: &mut [Self]) -> Result<()> {
                crate::bail!("quantizing to {:?} is not implemented", Self::DTYPE)
            }

            fn to_float(xs: &[Self], ys: &mut [f32]) -> Result<()> {
                if xs.len() * $lanes != ys.len() {
                    crate::bail!("invalid {:?} output length", Self::DTYPE)
                }
                for (block, row) in xs.iter().zip(ys.chunks_exact_mut($lanes)) {
                    for (i, v) in row.iter_mut().enumerate() {
                        *v = unpack(Self::DTYPE, &block.0, i);
                    }
                }
                Ok(())
            }

            fn vec_dot(n: usize, xs: &[Self], ys: &[f32]) -> Result<f32> {
                Self::vec_dot_unopt(n, xs, ys)
            }

            fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[f32]) -> Result<f32> {
                if !n.is_multiple_of(Self::BLCK_SIZE)
                    || n / Self::BLCK_SIZE > xs.len()
                    || n > ys.len()
                {
                    crate::bail!("invalid {:?} dot length", Self::DTYPE)
                }
                let mut sum = 0.;
                for (block, row) in xs.iter().zip(ys[..n].chunks_exact($lanes)) {
                    for (i, v) in row.iter().enumerate() {
                        sum += v * unpack(Self::DTYPE, &block.0, i);
                    }
                }
                Ok(sum)
            }
        }
    };
}
packed!(BlockTQ10, TQ1_0, 256, 54);
packed!(BlockTQ20, TQ2_0, 256, 66);
packed!(BlockMXFP4, MXFP4, 32, 17);
packed!(BlockNVFP4, NVFP4, 64, 36);
packed!(BlockQ10, Q1_0, 128, 18);
packed!(BlockQ20, Q2_0, 64, 18);
packed!(BlockF8E4M3, F8_E4M3, 1, 1);
packed!(BlockPTQ10, PTQ1_0, 128, 28);
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{quantized::ggml_file::qtensor_from_ggml, Device, Tensor};

    #[test]
    fn ggml_reference_blocks() -> Result<()> {
        // Reference moments from llama.cpp dequantize_row_* for the deterministic
        // packed rows below. Position-dependent sums catch lane permutations.
        use GgmlDType::*;
        for (dtype, tag, k, bytes, expected) in [
            (TQ1_0, 34, 256, 54, [0.5, -19.5, 980.0]),
            (TQ2_0, 35, 256, 66, [-170.0, 24313.75, 346395.25]),
            (MXFP4, 39, 32, 17, [-54.5625, -94.375, 91.9375]),
            (NVFP4, 40, 64, 36, [-93.625, 1132.75, 2626.75]),
            (Q1_0, 41, 128, 18, [72.0, 155.75, -1620.75]),
            (Q2_0, 42, 64, 18, [8.5, 6315.25, 86986.0]),
            (
                F8_E4M3,
                43,
                1,
                1,
                [-744.751953125, 2854.515625, 29762.912109375],
            ),
            (PTQ1_0, 143, 128, 28, [-4.5, 110.0, -1096.5]),
        ] {
            assert_eq!(GgmlDType::from_u32(tag)?, dtype);
            assert_eq!(dtype.to_u32(), tag);
            assert_eq!((dtype.block_size(), dtype.type_size()), (k, bytes));
            let mut raw = vec![0u8; bytes * 256];
            for (i, b) in raw.chunks_exact_mut(bytes).enumerate() {
                for (j, x) in b.iter_mut().enumerate() {
                    *x = (i * 23 + j * 71 + i / 7) as u8
                }
                let scale = if i % 3 == 1 { [0, 0xb4] } else { [0, 0x38] };
                match dtype {
                    Q1_0 | Q2_0 => b[..2].copy_from_slice(&scale),
                    TQ1_0 | TQ2_0 | PTQ1_0 => b[bytes - 2..].copy_from_slice(&scale),
                    MXFP4 => b[0] = 124 + (i % 4) as u8,
                    NVFP4 => b[..4].copy_from_slice(&[40, 48, 56, 64]),
                    F8_E4M3 => b[0] = i as u8,
                    _ => unreachable!(),
                }
            }
            let shape = vec![1, k * 256];
            assert!(qtensor_from_ggml(dtype, &raw[1..], shape.clone(), &Device::Cpu).is_err());
            let w = qtensor_from_ggml(dtype, &raw, shape, &Device::Cpu)?;
            let v = w
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for ((p, c), reference) in [(17, 5), (23, 7), (101, 39)].into_iter().zip(expected) {
                let x: Vec<f32> = (0..v.len())
                    .map(|i| ((i * c + 3) % p) as f32 - 8.)
                    .collect();
                let sum: f64 = v
                    .iter()
                    .zip(&x)
                    .filter(|(a, _)| a.is_finite())
                    .map(|(a, b)| f64::from(a * b))
                    .sum();
                assert_eq!(sum, reference, "{dtype:?}");
                if dtype == F8_E4M3 {
                    assert!(v[127].is_nan() && v[255].is_nan());
                    assert_eq!(v[126], 448.);
                } else {
                    let y =
                        Tensor::from_vec(x, (1, v.len()), &Device::Cpu)?.apply_op1_no_bwd(&w)?;
                    assert_eq!(
                        y.flatten_all()?.to_vec1::<f32>()?[0],
                        sum as f32,
                        "{dtype:?}"
                    );
                }
            }
        }
        let mut nvfp4_nan = vec![0x11u8; 36];
        nvfp4_nan[..4].copy_from_slice(&[127, 255, 127, 255]);
        let w = qtensor_from_ggml(NVFP4, &nvfp4_nan, vec![1, 64], &Device::Cpu)?;
        let v = w.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(v.iter().all(|&x| x == 0.));
        Ok(())
    }
}
