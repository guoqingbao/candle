//! Regression tests for the allocation caps added in huggingface/candle#3533.

use candle_core::quantized::gguf_file::Content;
use candle_core::Device;
use std::io::Cursor;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const GGUF_V3: u32 = 3;

fn header(tensor_count: u64, metadata_kv_count: u64) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&GGUF_V3.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&metadata_kv_count.to_le_bytes());
    buf
}

fn length_prefixed(s: &[u8]) -> Vec<u8> {
    let mut buf = (s.len() as u64).to_le_bytes().to_vec();
    buf.extend_from_slice(s);
    buf
}

/// Pad past the upfront `count * min_per_entry` sufficient-bytes check so
/// the inner per-field cap is what fires.
fn pad(buf: &mut Vec<u8>, n: usize) {
    buf.resize(buf.len() + n, 0);
}

fn assert_rejects(buf: Vec<u8>, msg_contains: &str) {
    let mut cursor = Cursor::new(buf);
    let err = Content::read(&mut cursor).expect_err("expected Err");
    let msg = format!("{err}");
    assert!(msg.contains(msg_contains), "unexpected error: {msg}");
}

#[test]
fn empty_header_loads() {
    let mut cursor = Cursor::new(header(0, 0));
    let content = Content::read(&mut cursor).expect("empty header should parse");
    assert!(content.metadata.is_empty());
    assert!(content.tensor_infos.is_empty());
}

#[test]
fn rejects_oversized_metadata_kv_count() {
    assert_rejects(header(0, 1u64 << 31), "metadata_kv_count");
}

#[test]
fn rejects_oversized_tensor_count() {
    assert_rejects(header(1u64 << 31, 0), "tensor_count");
}

#[test]
fn rejects_oversized_string_length() {
    let mut buf = header(1, 0);
    buf.extend_from_slice(&(1u64 << 31).to_le_bytes());
    pad(&mut buf, 64);
    assert_rejects(buf, "string length");
}

#[test]
fn rejects_oversized_array_length() {
    let mut buf = header(0, 1);
    buf.extend(length_prefixed(b"k"));
    buf.extend_from_slice(&9u32.to_le_bytes()); // value_type = Array
    buf.extend_from_slice(&0u32.to_le_bytes()); // inner type = U8
    buf.extend_from_slice(&(1u64 << 31).to_le_bytes()); // element count
    pad(&mut buf, 64);
    assert_rejects(buf, "array length");
}

#[test]
fn rejects_oversized_n_dimensions() {
    let mut buf = header(1, 0);
    buf.extend(length_prefixed(b"t"));
    buf.extend_from_slice(&u32::MAX.to_le_bytes());
    pad(&mut buf, 64);
    assert_rejects(buf, "dimensions");
}

#[test]
fn rejects_deeply_nested_arrays() {
    // 256 nested arrays of arrays, well above GGUF_MAX_VALUE_DEPTH (64).
    // Each layer is type=Array(9) + inner_type(u32) + len=1(u64) = 16 bytes
    // except the innermost which terminates with a U8 (type=0) + len=0(u64).
    let mut buf = header(0, 1);
    buf.extend(length_prefixed(b"k"));
    buf.extend_from_slice(&9u32.to_le_bytes()); // outer value_type = Array
    for _ in 0..256 {
        buf.extend_from_slice(&9u32.to_le_bytes()); // inner type = Array
        buf.extend_from_slice(&1u64.to_le_bytes()); // len = 1
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // terminal inner type = U8
    buf.extend_from_slice(&0u64.to_le_bytes()); // terminal len = 0
    assert_rejects(buf, "nesting depth");
}

#[test]
fn empty_v1_header_loads() {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&1u32.to_le_bytes()); // version 1: u32 length prefixes
    buf.extend_from_slice(&0u32.to_le_bytes()); // tensor_count
    buf.extend_from_slice(&0u32.to_le_bytes()); // metadata_kv_count
    let mut cursor = Cursor::new(buf);
    Content::read(&mut cursor).expect("empty v1 header should parse");
}

#[test]
fn rejects_tensor_size_exceeding_file() {
    // Create a gguf tensor that claims shape [1_073_741_824] F32 (4 GiB), but has no actual tensor data.
    let mut buf = header(1, 0);
    buf.extend(length_prefixed(b"t"));
    buf.extend_from_slice(&1u32.to_le_bytes()); // n dims
    buf.extend_from_slice(&1_073_741_824u64.to_le_bytes()); // 1 GiB elements
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes()); // no offset
    let mut cursor = Cursor::new(buf);
    let content = Content::read(&mut cursor).expect("header should parse");
    let err = content
        .tensor(&mut cursor, "t", &Device::Cpu)
        .expect_err("expected Err from oversized tensor load");
    let msg = format!("{err}");
    assert!(msg.contains("remaining"), "unexpected error: {msg}");
}

#[test]
fn rejects_string_length_above_remaining_file_bytes() {
    let mut buf = header(1, 0);
    buf.extend_from_slice(&(1u64 << 20).to_le_bytes()); // 1 MB, below cap, above file size
    pad(&mut buf, 64);
    assert_rejects(buf, "string length");
}

// Build a minimal GGUF v3 file holding one Q4_0 tensor "w" of shape (4, 32).
fn gguf_with_q4_0() -> Vec<u8> {
    let mut buf = header(1, 0);
    // Tensor info: name "w".
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.push(b'w');
    // n_dimensions = 2, dims stored reversed: [32, 4].
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    // ggml_dtype = Q4_0 (2), offset = 0.
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    // Pad the header up to the default alignment (32) so tensor_data_offset is
    // deterministic, then append 4 Q4_0 blocks (72 bytes) of known data.
    let data_start = buf.len().div_ceil(32) * 32;
    buf.resize(data_start, 0);
    for block in 0..4usize {
        // d = f16 (2 bytes), qs = 16 bytes.
        buf.extend_from_slice(&((block + 1) as u16 * 0x3c00).to_le_bytes()); // f16 (block+1)
        buf.extend_from_slice(&[(block as u8) * 16 + 1; 16]);
    }
    buf
}

#[test]
fn read_shard_world_size_one_is_full_tensor() {
    let mut file = gguf_with_q4_0();
    let content = Content::read(&mut std::io::Cursor::new(file.clone())).expect("parse");
    let mut cursor = std::io::Cursor::new(file.clone());
    let full = content
        .tensor(&mut cursor, "w", &Device::Cpu)
        .expect("full tensor");
    let mut cursor = std::io::Cursor::new(file.clone());
    let shard = content
        .tensor_shard(&mut cursor, "w", 0, 0, 1, &Device::Cpu)
        .expect("tensor_shard");
    let shard = shard.expect("world_size 1 must return the full tensor");
    assert_eq!(shard.data().expect("shard bytes"), full.data().expect("full bytes"));
}

#[test]
fn read_shard_splits_rows() {
    let mut file = gguf_with_q4_0();
    let content = Content::read(&mut std::io::Cursor::new(file.clone())).expect("parse");
    // Shape (4, 32); shard dim 0 into 2 -> each (2, 32) = 2 Q4_0 blocks = 36 bytes.
    let mut cursor = std::io::Cursor::new(file.clone());
    let rank0 = content
        .tensor_shard(&mut cursor, "w", 0, 0, 2, &Device::Cpu)
        .expect("rank 0")
        .expect("block-aligned shard");
    let mut cursor = std::io::Cursor::new(file.clone());
    let rank1 = content
        .tensor_shard(&mut cursor, "w", 0, 1, 2, &Device::Cpu)
        .expect("rank 1")
        .expect("block-aligned shard");
    assert_eq!(rank0.shape().dims(), [2, 32]);
    assert_eq!(rank1.shape().dims(), [2, 32]);
    // The two shards' raw bytes concatenate back to the full tensor's bytes.
    let full_bytes = {
        let mut c = std::io::Cursor::new(file);
        content.tensor(&mut c, "w", &Device::Cpu).expect("full").data().expect("bytes").to_vec()
    };
    let mut joined = rank0.data().expect("rank0 bytes").to_vec();
    joined.extend_from_slice(&rank1.data().expect("rank1 bytes"));
    assert_eq!(joined, full_bytes);
}
