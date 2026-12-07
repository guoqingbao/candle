use anyhow::Result;
use candle::{DType, Device, IndexOp, Tensor, D};

fn to_vec3_round(t: Tensor, digits: i32) -> Result<Vec<Vec<Vec<f32>>>> {
    let b = 10f32.powi(digits);
    let t = t.to_vec3::<f32>()?;
    let t = t
        .iter()
        .map(|t| {
            t.iter()
                .map(|t| t.iter().map(|t| f32::round(t * b) / b).collect())
                .collect()
        })
        .collect();
    Ok(t)
}

fn fa_acausal(q: &Tensor, k: &Tensor, v: &Tensor, softmax_scale: f32) -> Result<Tensor> {
    let in_dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?;
    let k = k.to_dtype(DType::F32)?;
    let v = v.to_dtype(DType::F32)?;
    let att = (q.matmul(&k.t()?)? * softmax_scale as f64)?;
    let att = candle_nn::ops::softmax(&att, D::Minus1)?;
    // Convert to contiguous as matmul doesn't support strided vs for now.
    let output = att.matmul(&v.contiguous()?)?.to_dtype(in_dtype)?;
    Ok(output)
}

fn fa_acausal_softcap(q: &Tensor, k: &Tensor, v: &Tensor, softcap: f32) -> Result<Tensor> {
    let in_dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?;
    let k = k.to_dtype(DType::F32)?;
    let v = v.to_dtype(DType::F32)?;
    // let att = (q.matmul(&k.t()?)? * softmax_scale as f64)?;
    let att = q.matmul(&k.t()?)?;
    let att = (softcap as f64 * ((att / softcap as f64)?.tanh())?)?;
    let att = candle_nn::ops::softmax(&att, D::Minus1)?;
    // Convert to contiguous as matmul doesn't support strided vs for now.
    let output = att.matmul(&v.contiguous()?)?.to_dtype(in_dtype)?;
    Ok(output)
}

fn fa_windowed_mm_prefix(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    softmax_scale: f32,
    window: usize,
    ranges: &[(usize, usize)],
) -> Result<Tensor> {
    let in_dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?;
    let k = k.to_dtype(DType::F32)?;
    let v = v.to_dtype(DType::F32)?;
    let (seq_len, n_heads, _) = q.dims3()?;
    let (_, n_kv_heads, _) = k.dims3()?;
    let groups = n_heads / n_kv_heads;
    let mut heads = Vec::with_capacity(n_heads);
    for head in 0..n_heads {
        let kv_head = head / groups;
        let q_h = q.i((.., head, ..))?.contiguous()?;
        let k_h = k.i((.., kv_head, ..))?.contiguous()?;
        let v_h = v.i((.., kv_head, ..))?.contiguous()?;
        let mut mask = Vec::with_capacity(seq_len * seq_len);
        for q_idx in 0..seq_len {
            for k_idx in 0..seq_len {
                let mm_prefix = ranges.iter().any(|&(start, end)| {
                    q_idx >= start && q_idx < end && k_idx >= start && k_idx < end
                });
                let future = k_idx > q_idx;
                let too_old = q_idx >= window && k_idx <= q_idx - window;
                mask.push(if (future || too_old) && !mm_prefix {
                    f32::NEG_INFINITY
                } else {
                    0.0
                });
            }
        }
        let mask = Tensor::from_vec(mask, (seq_len, seq_len), q.device())?;
        let att = ((q_h.matmul(&k_h.t()?)? * softmax_scale as f64)? + mask)?;
        let att = candle_nn::ops::softmax(&att, D::Minus1)?;
        heads.push(att.matmul(&v_h.contiguous()?)?);
    }
    Ok(Tensor::stack(&heads, 1)?.to_dtype(in_dtype)?)
}

#[test]
fn flash_attn_acausal() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let q = Tensor::arange(0u32, 48, &device)?
        .to_dtype(DType::F16)?
        .reshape((1, 3, 2, 8))?;
    let k = (&q / 40.)?;
    let v = (&q / 50.)?;
    let q = (&q / 30.)?;

    let ys1 = fa_acausal(&q, &k, &v, 0.5)?;
    let ys1 = ys1.i(0)?.to_dtype(DType::F32)?;
    let ys2 = {
        let q = q.transpose(1, 2)?;
        let k = k.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;
        candle_flash_attn::flash_attn(&q, &k, &v, 0.5, false)?.transpose(1, 2)?
    };
    let ys2 = ys2.i(0)?.to_dtype(DType::F32)?;
    let diff = ys1.sub(&ys2)?.abs()?.flatten_all()?.max(0)?;

    assert_eq!(ys1.dims(), &[3, 2, 8]);
    assert_eq!(
        to_vec3_round(ys1, 4)?,
        &[
            [
                [0.0837, 0.1038, 0.1238, 0.1438, 0.1637, 0.1837, 0.2037, 0.2238],
                [0.0922, 0.1122, 0.1322, 0.1522, 0.1721, 0.1921, 0.2122, 0.2322]
            ],
            [
                [0.4204, 0.4404, 0.4604, 0.4805, 0.5005, 0.5205, 0.5405, 0.5605],
                [0.428, 0.448, 0.468, 0.488, 0.5083, 0.5283, 0.5483, 0.5684]
            ],
            [
                [0.7554, 0.7754, 0.7954, 0.8154, 0.8354, 0.8555, 0.8755, 0.8955],
                [0.7622, 0.7822, 0.8022, 0.8223, 0.8423, 0.8623, 0.8823, 0.9023]
            ]
        ]
    );

    assert_eq!(ys2.dims(), &[3, 2, 8]);
    assert_eq!(
        to_vec3_round(ys2, 4)?,
        &[
            [
                [0.0837, 0.1038, 0.1238, 0.1438, 0.1637, 0.1837, 0.2037, 0.2238],
                [0.0922, 0.1122, 0.1322, 0.1522, 0.1721, 0.1921, 0.2122, 0.2322]
            ],
            [
                [0.4204, 0.4404, 0.4604, 0.4805, 0.5005, 0.5205, 0.5405, 0.5605],
                [0.428, 0.448, 0.468, 0.488, 0.5083, 0.5283, 0.5483, 0.5684]
            ],
            [
                [0.7554, 0.7754, 0.7954, 0.8154, 0.8354, 0.8555, 0.8755, 0.8955],
                [0.7622, 0.7822, 0.8022, 0.8223, 0.8423, 0.8623, 0.8823, 0.9023]
            ]
        ]
    );
    assert!(diff.to_vec0::<f32>()?.abs() < 1e-5);
    Ok(())
}

#[test]
fn flash_attn_acausal_softcap() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let q = Tensor::arange(0u32, 3 * 5 * 8, &device)?
        .to_dtype(DType::F16)?
        .reshape((1, 3, 5, 8))?;
    let k = (&q / 40.)?;
    let v = (&q / 50.)?;
    let q = (&q / 30.)?;
    let softcap = 5.0f32;

    let ys1 = fa_acausal_softcap(&q, &k, &v, softcap.clone())?;
    let ys1 = ys1.i(0)?.to_dtype(DType::F32)?;
    let ys2 = {
        let q = q.transpose(1, 2)?;
        let k = k.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;
        candle_flash_attn::flash_attn_alibi_windowed_softcap(
            &q,
            &k,
            &v,
            None,            //  alibi_slopes //
            1.0,             // softmax //
            None,            // window_size_left //
            None,            // window_size_right //
            softcap.clone(), // softcap //
        )?
        .transpose(1, 2)?
    };
    let ys2 = ys2.i(0)?.to_dtype(DType::F32)?;
    let diff = ys1.sub(&ys2)?.abs()?.flatten_all()?.max(0)?;

    assert_eq!(ys1.dims(), &[3, 5, 8]);
    assert_eq!(ys2.dims(), &[3, 5, 8]);
    assert!(diff.to_vec0::<f32>()?.abs() < 1e-3);
    Ok(())
}

#[test]
fn flash_attn_varlen_paged_mm_prefix_windowed() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let seq_len: usize = 296;
    let n_heads: usize = 8;
    let n_kv_heads: usize = 2;
    let head_dim: usize = 256;
    let block_size: usize = 32;
    let num_blocks = seq_len.div_ceil(block_size);
    let padded_len = num_blocks * block_size;
    let elem_count = seq_len * n_heads * head_dim;
    let q_data = (0..elem_count)
        .map(|i| ((i % 251) as f32 - 125.0) / 125.0)
        .collect::<Vec<_>>();
    let q =
        Tensor::from_vec(q_data, (seq_len, n_heads, head_dim), &device)?.to_dtype(DType::BF16)?;
    let kv_elem_count = seq_len * n_kv_heads * head_dim;
    let kv_data = (0..kv_elem_count)
        .map(|i| ((i % 193) as f32 - 96.0) / 96.0)
        .collect::<Vec<_>>();
    let kv = Tensor::from_vec(kv_data, (seq_len, n_kv_heads, head_dim), &device)?
        .to_dtype(DType::BF16)?;
    let k_seq = (&kv / 4.)?;
    let v_seq = (&kv / 5.)?;
    let pad = Tensor::zeros(
        (padded_len - seq_len, n_kv_heads, head_dim),
        DType::BF16,
        &device,
    )?;
    let k_paged =
        Tensor::cat(&[&k_seq, &pad], 0)?.reshape((num_blocks, block_size, n_kv_heads, head_dim))?;
    let v_paged =
        Tensor::cat(&[&v_seq, &pad], 0)?.reshape((num_blocks, block_size, n_kv_heads, head_dim))?;
    let seqlens = Tensor::new(&[0u32, seq_len as u32], &device)?;
    let block_table = Tensor::new((0..num_blocks as u32).collect::<Vec<_>>(), &device)?
        .reshape((1, num_blocks))?;
    let mm_prefix_ranges = Tensor::new(&[6i32, 262i32], &device)?.reshape((1, 1, 2))?;

    let ys_ref =
        fa_windowed_mm_prefix(&q, &k_seq, &v_seq, 1.0, 1024, &[(6, 262)])?.to_dtype(DType::F32)?;
    let ys_causal_ref =
        fa_windowed_mm_prefix(&q, &k_seq, &v_seq, 1.0, 1024, &[])?.to_dtype(DType::F32)?;
    let ys_causal = candle_flash_attn::flash_attn_varlen_paged_windowed(
        &q,
        &k_paged,
        &v_paged,
        &seqlens,
        &seqlens,
        &block_table,
        None,
        seq_len,
        seq_len,
        1.0,
        Some(1024),
        Some(0),
        block_size,
        None,
    )?
    .to_dtype(DType::F32)?;
    let causal_diff = ys_causal_ref
        .sub(&ys_causal)?
        .abs()?
        .flatten_all()?
        .max(0)?;
    let causal_diff = causal_diff.to_vec0::<f32>()?.abs();
    assert!(causal_diff < 0.125, "causal max diff {causal_diff}");

    let ys = candle_flash_attn::flash_attn_varlen_paged_windowed(
        &q,
        &k_paged,
        &v_paged,
        &seqlens,
        &seqlens,
        &block_table,
        Some(&mm_prefix_ranges),
        seq_len,
        seq_len,
        1.0,
        Some(1024),
        Some(0),
        block_size,
        None,
    )?
    .to_dtype(DType::F32)?;

    let diff = ys_ref.sub(&ys)?.abs()?.flatten_all()?.max(0)?;
    let diff = diff.to_vec0::<f32>()?.abs();
    assert!(diff < 0.125, "max diff {diff}");
    Ok(())
}

#[test]
fn flash_attn_varlen_paged_shuffled_block_table_hd256() -> Result<()> {
    paged_shuffled_block_table(256)
}

#[test]
fn flash_attn_varlen_paged_shuffled_block_table_hd512() -> Result<()> {
    paged_shuffled_block_table(512)
}

fn paged_shuffled_block_table(head_dim: usize) -> Result<()> {
    let device = Device::new_cuda(0)?;
    let seq_len: usize = 296;
    let n_heads: usize = 8;
    let n_kv_heads: usize = 2;
    let block_size: usize = 32;
    let num_blocks = seq_len.div_ceil(block_size);
    let pool_blocks = num_blocks + 7;
    let perm = (0..num_blocks)
        .map(|i| (i * 5 + 3) % pool_blocks)
        .collect::<Vec<_>>();
    let elem_count = seq_len * n_heads * head_dim;
    let q_data = (0..elem_count)
        .map(|i| ((i % 251) as f32 - 125.0) / 125.0)
        .collect::<Vec<_>>();
    let q =
        Tensor::from_vec(q_data, (seq_len, n_heads, head_dim), &device)?.to_dtype(DType::BF16)?;
    let kv_elem_count = seq_len * n_kv_heads * head_dim;
    let kv_data = (0..kv_elem_count)
        .map(|i| ((i % 193) as f32 - 96.0) / 96.0)
        .collect::<Vec<_>>();
    let kv = Tensor::from_vec(kv_data, (seq_len, n_kv_heads, head_dim), &device)?
        .to_dtype(DType::BF16)?;
    let k_seq = (&kv / 4.)?;
    let v_seq = (&kv / 5.)?;

    let block_elems = block_size * n_kv_heads * head_dim;
    let scatter = |seq: &Tensor| -> Result<Tensor> {
        let data = seq.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut pool = vec![0f32; pool_blocks * block_elems];
        for (logical, &physical) in perm.iter().enumerate() {
            let src = logical * block_elems;
            let len = block_elems.min(data.len() - src);
            pool[physical * block_elems..physical * block_elems + len]
                .copy_from_slice(&data[src..src + len]);
        }
        Ok(Tensor::from_vec(
            pool,
            (pool_blocks, block_size, n_kv_heads, head_dim),
            &device,
        )?
        .to_dtype(DType::BF16)?)
    };
    let k_paged = scatter(&k_seq)?;
    let v_paged = scatter(&v_seq)?;

    let seqlens = Tensor::new(&[0u32, seq_len as u32], &device)?;
    let block_table = Tensor::new(perm.iter().map(|&b| b as u32).collect::<Vec<_>>(), &device)?
        .reshape((1, num_blocks))?;

    let ys_ref = fa_windowed_mm_prefix(&q, &k_seq, &v_seq, 1.0, 1024, &[])?.to_dtype(DType::F32)?;
    let ys = candle_flash_attn::flash_attn_varlen_paged_windowed(
        &q,
        &k_paged,
        &v_paged,
        &seqlens,
        &seqlens,
        &block_table,
        None,
        seq_len,
        seq_len,
        1.0,
        Some(1024),
        Some(0),
        block_size,
        None,
    )?
    .to_dtype(DType::F32)?;

    let diff = ys_ref.sub(&ys)?.abs()?.flatten_all()?.max(0)?;
    let diff = diff.to_vec0::<f32>()?.abs();
    assert!(diff < 0.125, "max diff {diff}");
    Ok(())
}

#[test]
fn flash_attn_varlen() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let q = Tensor::arange(0u32, 48, &device)?
        .to_dtype(DType::F16)?
        .reshape((3, 2, 8))?;
    let k = (&q / 40.)?;
    let v = (&q / 50.)?;
    let q = (&q / 30.)?;

    let seqlens_q = Tensor::new(&[0u32, 2u32], &device)?;
    let seqlens_k = Tensor::new(&[0u32, 2u32], &device)?;

    let ys = {
        let q = q.transpose(0, 1)?;
        let k = k.transpose(0, 1)?;
        let v = v.transpose(0, 1)?;
        candle_flash_attn::flash_attn_varlen(
            &q, &k, &v, &seqlens_q, &seqlens_k, 32, 32, 0.5, false,
        )?
        .transpose(0, 1)?
    };
    let ys = ys.to_dtype(DType::F32)?;

    assert_eq!(ys.dims(), &[3, 2, 8]);
    assert_eq!(
        to_vec3_round(ys, 4)?,
        &[
            [
                [0.0837, 0.1038, 0.1238, 0.1438, 0.1637, 0.1837, 0.2037, 0.2238],
                [0.0922, 0.1122, 0.1322, 0.1522, 0.1721, 0.1921, 0.2122, 0.2322]
            ],
            [
                [0.4204, 0.4404, 0.4604, 0.4805, 0.5005, 0.5205, 0.5405, 0.5605],
                [0.428, 0.448, 0.468, 0.488, 0.5083, 0.5283, 0.5483, 0.5684]
            ],
            [
                [0.7554, 0.7754, 0.7954, 0.8154, 0.8354, 0.8555, 0.8755, 0.8955],
                [0.7622, 0.7822, 0.8022, 0.8223, 0.8423, 0.8623, 0.8823, 0.9023]
            ]
        ]
    );
    Ok(())
}

#[test]
fn flash_attn_with_kvcache_matches_dense_reference() -> Result<()> {
    use candle_flash_attn::{flash_attn_with_kvcache, flash_attn_with_kvcache_windowed_softcap};
    let device = Device::new_cuda(0)?;

    let batch = 1usize;
    let seqlen_q = 1usize; // decode step
    let heads = 2usize;
    let kv_heads = 1usize;
    let dim = 64usize;
    let kv_len = 64usize;
    let page = 32usize;
    let num_pages = kv_len / page;

    let scale = 1.0 / (dim as f32).sqrt();

    // Dense q/k/v (sequence-first), used both to build the paged pool and as
    // the reference oracle.
    let q_data: Vec<f32> = (0..seqlen_q * heads * dim).map(|i| ((i % 13) as f32 - 6.0) / 6.0).collect();
    let k_data: Vec<f32> = (0..kv_len * kv_heads * dim).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
    let v_data: Vec<f32> = (0..kv_len * kv_heads * dim).map(|i| ((i % 11) as f32 - 5.0) / 5.0).collect();
    let q_dense = Tensor::from_vec(q_data, (seqlen_q, heads, dim), &device)?.to_dtype(DType::BF16)?;
    let k_dense = Tensor::from_vec(k_data, (kv_len, kv_heads, dim), &device)?.to_dtype(DType::BF16)?;
    let v_dense = Tensor::from_vec(v_data, (kv_len, kv_heads, dim), &device)?.to_dtype(DType::BF16)?;

    // Scatter the dense k/v into a paged pool [num_pages, page, kv_heads, dim].
    fn to_paged(seq: &Tensor, num_pages: usize, page: usize, kv_heads: usize, dim: usize, device: &Device) -> Result<Tensor> {
        let data = seq.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let page_elems = page * kv_heads * dim;
        let mut pool = vec![0f32; num_pages * page_elems];
        for p in 0..num_pages {
            let src = p * page_elems;
            pool[src..src + page_elems].copy_from_slice(&data[src..src + page_elems]);
        }
        Ok(Tensor::from_vec(pool, (num_pages, page, kv_heads, dim), device)?.to_dtype(DType::BF16)?)
    }
    let k_paged = to_paged(&k_dense, num_pages, page, kv_heads, dim, &device)?;
    let v_paged = to_paged(&v_dense, num_pages, page, kv_heads, dim, &device)?;

    // batched query [batch, seqlen_q, heads, dim]; identity block table; full context.
    let q = q_dense.reshape((batch, seqlen_q, heads, dim))?;
    let block_table = Tensor::from_vec((0..num_pages as u32).collect::<Vec<u32>>(), (batch, num_pages), &device)?;
    let context_lens = Tensor::from_vec(vec![kv_len as u32], (batch,), &device)?;

    let got = flash_attn_with_kvcache(&q, &k_paged, &v_paged, &context_lens, &block_table, scale)?;
    assert_eq!(got.shape(), &shape4(batch, seqlen_q, heads, dim));

    // Dense reference: the single decode query attends over all kv_len keys.
    let want = fa_decode_reference(&q_dense, &k_dense, &v_dense, scale)?.to_dtype(DType::F32)?;
    let got = got.reshape((seqlen_q, heads, dim))?;
    let diff = got.to_dtype(DType::F32)?.sub(&want)?.abs()?.flatten_all()?.max(0)?;
    let diff = diff.to_vec0::<f32>()?;
    assert!(diff < 0.125, "kvcache diverged from dense reference: max diff {diff}");

    // The windowed/softcap entry point must agree with the plain one when the
    // window covers the full context and softcap is None.
    let got2 = flash_attn_with_kvcache_windowed_softcap(
        &q, &k_paged, &v_paged, &context_lens, &block_table, scale, None, Some(kv_len), Some(0),
    )?;
    let got2 = got2.reshape((seqlen_q, heads, dim))?;
    let diff2 = got2.to_dtype(DType::F32)?.sub(&want)?.abs()?.flatten_all()?.max(0)?;
    assert!(diff2.to_vec0::<f32>()? < 0.125, "windowed kvcache diverged: max diff {diff2}");
    Ok(())
}

// A long context with a small batch makes the split-KV heuristic pick
// num_splits > 1, exercising the lse/o accumulator and combine-kernel path.
#[test]
fn flash_attn_with_kvcache_long_context_splits() -> Result<()> {
    use candle_flash_attn::flash_attn_with_kvcache;
    let device = Device::new_cuda(0)?;

    let batch = 1usize;
    let seqlen_q = 1usize;
    let heads = 8usize;
    let kv_heads = 2usize;
    let dim = 128usize;
    let kv_len = 2048usize;
    let page = 32usize;
    let num_pages = kv_len / page;
    let scale = 1.0 / (dim as f32).sqrt();

    let q_data: Vec<f32> = (0..seqlen_q * heads * dim).map(|i| ((i % 29) as f32 - 14.0) / 14.0).collect();
    let k_data: Vec<f32> = (0..kv_len * kv_heads * dim).map(|i| ((i % 31) as f32 - 15.0) / 15.0).collect();
    let v_data: Vec<f32> = (0..kv_len * kv_heads * dim).map(|i| ((i % 23) as f32 - 11.0) / 11.0).collect();
    let q_dense = Tensor::from_vec(q_data, (seqlen_q, heads, dim), &device)?.to_dtype(DType::BF16)?;
    let k_dense = Tensor::from_vec(k_data, (kv_len, kv_heads, dim), &device)?.to_dtype(DType::BF16)?;
    let v_dense = Tensor::from_vec(v_data, (kv_len, kv_heads, dim), &device)?.to_dtype(DType::BF16)?;

    fn to_paged(seq: &Tensor, num_pages: usize, page: usize, kv_heads: usize, dim: usize, device: &Device) -> Result<Tensor> {
        let data = seq.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let pool = Tensor::from_vec(data, (num_pages, page, kv_heads, dim), device)?.to_dtype(DType::BF16)?;
        Ok(pool)
    }
    let k_paged = to_paged(&k_dense, num_pages, page, kv_heads, dim, &device)?;
    let v_paged = to_paged(&v_dense, num_pages, page, kv_heads, dim, &device)?;

    let q = q_dense.reshape((batch, seqlen_q, heads, dim))?;
    let block_table = Tensor::from_vec((0..num_pages as u32).collect::<Vec<u32>>(), (batch, num_pages), &device)?;
    let context_lens = Tensor::from_vec(vec![kv_len as u32], (batch,), &device)?;

    let got = flash_attn_with_kvcache(&q, &k_paged, &v_paged, &context_lens, &block_table, scale)?;
    let want = fa_decode_reference(&q_dense, &k_dense, &v_dense, scale)?.to_dtype(DType::F32)?;
    let got = got.reshape((seqlen_q, heads, dim))?;
    let diff = got.to_dtype(DType::F32)?.sub(&want)?.abs()?.flatten_all()?.max(0)?;
    assert!(diff.to_vec0::<f32>()? < 0.125, "split-KV kvcache diverged: max diff {diff}");
    Ok(())
}

/// Dense decode attention: q is [1, heads, dim], k/v are [kv_len, kv_heads, dim].
fn fa_decode_reference(q: &Tensor, k: &Tensor, v: &Tensor, softmax_scale: f32) -> Result<Tensor> {
    let in_dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?;
    let k = k.to_dtype(DType::F32)?;
    let v = v.to_dtype(DType::F32)?;
    let (_, n_heads, dim) = q.dims3()?;
    let (_kv_len, n_kv_heads, _) = k.dims3()?;
    let groups = n_heads / n_kv_heads;
    let mut outs = Vec::with_capacity(n_heads);
    for h in 0..n_heads {
        let kv = h / groups;
        let q_h = q.i((0, h, ..))?; // [dim]
        let k_h = k.i((.., kv, ..))?.contiguous()?; // [kv_len, dim]
        let v_h = v.i((.., kv, ..))?.contiguous()?; // [kv_len, dim]
        let scores = (q_h
            .reshape((1, dim))?
            .matmul(&k_h.t()?)?
            * (softmax_scale as f64))?; // [1, kv_len]
        let att = candle_nn::ops::softmax(&scores, D::Minus1)?; // [1, kv_len]
        outs.push(att.matmul(&v_h)?); // [1, dim]
    }
    let out = Tensor::stack(&outs, 1)?; // [1, n_heads, dim]
    Ok(out.to_dtype(in_dtype)?)
}

fn shape4(a: usize, b: usize, c: usize, d: usize) -> candle::Shape {
    candle::Shape::from((a, b, c, d))
}
