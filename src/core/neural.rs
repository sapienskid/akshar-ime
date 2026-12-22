// File: src/core/neural.rs
//
// Zero-dependency, pure-Rust, wasm32-compatible INT8 Encoder-Decoder
// Character Transformer for Roman -> Devanagari transliteration.
//
// Optimizations for low-latency CPU / WASM inference:
//   - Symmetric per-row INT8 weights (~1.2–3.5 MB) with 8-lane unrolled matvec.
//   - Precomputed encoder hidden states and per-layer cross-attention K/V once per word.
//   - Zero-clone parent-indexed KV cache arena across beam expansions.
//   - Reusable scratch buffers (zero heap allocations inside `step_decoder`).

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;

const PAD: usize = 0;
const BOS: usize = 1;
const EOS: usize = 2;
const MAGIC_V1: &[u8; 8] = b"AKNEUR01";
const MAGIC_V2: &[u8; 8] = b"AKNEUR02";
const VERSION_V1: u32 = 1;
const VERSION_V2: u32 = 2;

#[derive(Clone)]
pub struct QMatrix {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
}

impl QMatrix {
    #[inline]
    fn row_into(&self, r: usize, out: &mut [f32]) {
        let s = self.scales[r];
        let base = r * self.cols;
        let row = &self.data[base..base + self.cols];
        for (dst, &q) in out.iter_mut().zip(row.iter()) {
            *dst = (q as f32) * s;
        }
    }

    /// Symmetric-INT8 matrix-vector product: `out = W * x`.
    /// Uses AVX2+FMA on x86_64 when available, with an 8-lane unrolled scalar fallback.
    #[inline]
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: runtime feature check above guarantees AVX2 and FMA support.
                unsafe {
                    self.matvec_avx2(x, out);
                }
                return;
            }
        }
        self.matvec_scalar(x, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn matvec_avx2(&self, x: &[f32], out: &mut [f32]) {
        use std::arch::x86_64::*;
        let cols = self.cols;
        let x_ptr = x.as_ptr();
        for (r, dst) in out.iter_mut().enumerate() {
            let row_ptr = self.data.as_ptr().add(r * cols);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut idx = 0usize;
            while idx + 16 <= cols {
                let q0 = _mm_loadl_epi64(row_ptr.add(idx) as *const __m128i);
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                let x0 = _mm256_loadu_ps(x_ptr.add(idx));
                acc0 = _mm256_fmadd_ps(w0, x0, acc0);

                let q1 = _mm_loadl_epi64(row_ptr.add(idx + 8) as *const __m128i);
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
                let x1 = _mm256_loadu_ps(x_ptr.add(idx + 8));
                acc1 = _mm256_fmadd_ps(w1, x1, acc1);
                idx += 16;
            }
            let sum_v = _mm256_add_ps(acc0, acc1);
            let hi = _mm256_extractf128_ps(sum_v, 1);
            let lo = _mm256_castps256_ps128(sum_v);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            let mut acc = _mm_cvtss_f32(s1);
            while idx < cols {
                acc += (*row_ptr.add(idx) as f32) * (*x_ptr.add(idx));
                idx += 1;
            }
            *dst = acc * self.scales[r];
        }
    }

    #[inline]
    fn matvec_scalar(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.cols;
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(out.len(), self.rows);
        for (r, dst) in out.iter_mut().enumerate() {
            let base = r * cols;
            let row = &self.data[base..base + cols];
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut a4 = 0.0f32;
            let mut a5 = 0.0f32;
            let mut a6 = 0.0f32;
            let mut a7 = 0.0f32;
            let chunks = cols / 8;
            let mut idx = 0usize;
            for _ in 0..chunks {
                a0 += (row[idx] as f32) * x[idx];
                a1 += (row[idx + 1] as f32) * x[idx + 1];
                a2 += (row[idx + 2] as f32) * x[idx + 2];
                a3 += (row[idx + 3] as f32) * x[idx + 3];
                a4 += (row[idx + 4] as f32) * x[idx + 4];
                a5 += (row[idx + 5] as f32) * x[idx + 5];
                a6 += (row[idx + 6] as f32) * x[idx + 6];
                a7 += (row[idx + 7] as f32) * x[idx + 7];
                idx += 8;
            }
            let mut acc = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
            while idx < cols {
                acc += (row[idx] as f32) * x[idx];
                idx += 1;
            }
            *dst = acc * self.scales[r];
        }
    }
}

#[derive(Clone)]
struct EncLayer {
    ln1: Vec<f32>,
    wq: QMatrix,
    wk: QMatrix,
    wv: QMatrix,
    wo: QMatrix,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ln2: Vec<f32>,
    w_gate: Option<QMatrix>, // Some => SwiGLU (w1=w_up, w2=w_down); None => GELU (w1, w2)
    w1: QMatrix,
    w2: QMatrix,
}

#[derive(Clone)]
struct DecLayer {
    ln1: Vec<f32>,
    swq: QMatrix,
    swk: QMatrix,
    swv: QMatrix,
    swo: QMatrix,
    sq_norm: Option<Vec<f32>>,
    sk_norm: Option<Vec<f32>>,
    ln2: Vec<f32>,
    cwq: QMatrix,
    cwk: QMatrix,
    cwv: QMatrix,
    cwo: QMatrix,
    cq_norm: Option<Vec<f32>>,
    ck_norm: Option<Vec<f32>>,
    ln3: Vec<f32>,
    w_gate: Option<QMatrix>,
    w1: QMatrix,
    w2: QMatrix,
}

#[derive(Clone)]
pub struct NeuralTranslit {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub src_vocab: usize,
    pub tgt_vocab: usize,
    pub max_src: usize,
    pub max_tgt: usize,
    use_rope: bool,
    rope_cos: Vec<f32>, // [max_len * (head_dim / 2)]
    rope_sin: Vec<f32>,
    src_stoi: HashMap<char, usize>,
    tgt_stoi: HashMap<char, usize>,
    tgt_itos: Vec<char>,
    src_emb: QMatrix,
    src_pos: Option<QMatrix>,
    tgt_emb: QMatrix,
    tgt_pos: Option<QMatrix>,
    enc_layers: Vec<EncLayer>,
    enc_ln_f: Vec<f32>,
    dec_layers: Vec<DecLayer>,
    dec_ln_f: Vec<f32>,
    lm_head: QMatrix,
}

/// Precomputed encoder state & cross-attention K/V for one Roman query.
pub struct EncodedQuery {
    ts: usize,
    cross_k: Vec<Vec<f32>>, // per dec layer: [ts * d_model]
    cross_v: Vec<Vec<f32>>, // per dec layer: [ts * d_model]
}

/// Reusable zero-allocation scratch buffers for decoder steps.
struct DecScratch {
    y: Vec<f32>,
    ny: Vec<f32>,
    pos_tmp: Vec<f32>,
    q: Vec<f32>,
    k_new: Vec<f32>,
    v_new: Vec<f32>,
    ctx: Vec<f32>,
    proj: Vec<f32>,
    ff_h: Vec<f32>,
    ff_g: Vec<f32>,
    attn_self: Vec<f32>,
    attn_cross: Vec<f32>,
}

impl DecScratch {
    fn new(d: usize, d_ff: usize, ts: usize, max_tgt: usize) -> Self {
        Self {
            y: vec![0.0; d],
            ny: vec![0.0; d],
            pos_tmp: vec![0.0; d],
            q: vec![0.0; d],
            k_new: vec![0.0; d],
            v_new: vec![0.0; d],
            ctx: vec![0.0; d],
            proj: vec![0.0; d],
            ff_h: vec![0.0; d_ff],
            ff_g: vec![0.0; d_ff],
            attn_self: vec![0.0; max_tgt],
            attn_cross: vec![0.0; ts],
        }
    }
}

/// Persistent parent-indexed KV-cache arena: eliminates cloning KV vectors on beam steps.
struct KvArena {
    d: usize,
    n_dec: usize,
    // Each node stores one decoder step's K and V across all layers:
    // stride = n_dec * d
    k_data: Vec<f32>,
    v_data: Vec<f32>,
    parents: Vec<u32>,
    tokens: Vec<u16>,
}

impl KvArena {
    fn with_capacity(n_dec: usize, d: usize, cap_nodes: usize) -> Self {
        Self {
            d,
            n_dec,
            k_data: Vec::with_capacity(cap_nodes * n_dec * d),
            v_data: Vec::with_capacity(cap_nodes * n_dec * d),
            parents: Vec::with_capacity(cap_nodes),
            tokens: Vec::with_capacity(cap_nodes),
        }
    }

    #[inline]
    fn push_node(&mut self, parent: u32, tok: usize) -> u32 {
        let id = self.parents.len() as u32;
        self.parents.push(parent);
        self.tokens.push(tok as u16);
        let stride = self.n_dec * self.d;
        self.k_data.resize(self.k_data.len() + stride, 0.0);
        self.v_data.resize(self.v_data.len() + stride, 0.0);
        id
    }

    #[inline]
    fn set_kv(&mut self, node: u32, layer: usize, k: &[f32], v: &[f32]) {
        let off = (node as usize * self.n_dec + layer) * self.d;
        self.k_data[off..off + self.d].copy_from_slice(k);
        self.v_data[off..off + self.d].copy_from_slice(v);
    }

    #[inline]
    fn get_k(&self, node: u32, layer: usize) -> &[f32] {
        let off = (node as usize * self.n_dec + layer) * self.d;
        &self.k_data[off..off + self.d]
    }

    #[inline]
    fn get_v(&self, node: u32, layer: usize) -> &[f32] {
        let off = (node as usize * self.n_dec + layer) * self.d;
        &self.v_data[off..off + self.d]
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.parents.truncate(len);
        self.tokens.truncate(len);
        let vec_len = len * self.n_dec * self.d;
        self.k_data.truncate(vec_len);
        self.v_data.truncate(vec_len);
    }

    fn collect_chain(&self, mut node: u32, out: &mut Vec<u32>) {
        out.clear();
        while node != u32::MAX {
            out.push(node);
            node = self.parents[node as usize];
        }
        out.reverse();
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "offset overflow".to_string())?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| "unexpected EOF".to_string())?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_vocab(&mut self) -> Result<Vec<char>, String> {
        let count = self.read_u32()? as usize;
        if count > 4096 {
            return Err("vocab too large".into());
        }
        let mut chars = Vec::with_capacity(count);
        for _ in 0..count {
            let len = self.read_u8()? as usize;
            let b = self.read_bytes(len)?;
            let s = std::str::from_utf8(b).map_err(|_| "invalid UTF-8 vocab char".to_string())?;
            let ch = s
                .chars()
                .next()
                .ok_or_else(|| "empty vocab char".to_string())?;
            chars.push(ch);
        }
        Ok(chars)
    }

    fn read_f32_vec(&mut self, expected: usize) -> Result<Vec<f32>, String> {
        let n = self.read_u32()? as usize;
        if n != expected {
            return Err(format!(
                "f32 vec len mismatch: got {n}, expected {expected}"
            ));
        }
        let bytes = self.read_bytes(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    fn read_qmatrix(&mut self, exp_r: usize, exp_c: usize) -> Result<QMatrix, String> {
        let rows = self.read_u32()? as usize;
        let cols = self.read_u32()? as usize;
        if rows != exp_r || cols != exp_c {
            return Err(format!(
                "matrix shape mismatch: got ({rows},{cols}), expected ({exp_r},{exp_c})"
            ));
        }
        let sbytes = self.read_bytes(rows * 4)?;
        let mut scales = Vec::with_capacity(rows);
        for c in sbytes.chunks_exact(4) {
            let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !s.is_finite() {
                return Err("non-finite quantization scale".into());
            }
            scales.push(s);
        }
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| "matrix size overflow".to_string())?;
        let dbytes = self.read_bytes(total)?;
        let data: Vec<i8> = dbytes.iter().map(|&b| b as i8).collect();
        Ok(QMatrix {
            rows,
            cols,
            scales,
            data,
        })
    }
}

#[inline]
fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0 / (sum_sq / (x.len() as f32) + 1e-6).sqrt();
    for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *dst = xv * inv * wv;
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let c = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + c.tanh())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn apply_qk_norm(vec: &mut [f32], nh: usize, hd: usize, norm_w: &[f32]) {
    let inv_n = 1.0 / (hd as f32);
    for h in 0..nh {
        let off = h * hd;
        let sl = &mut vec[off..off + hd];
        let mut sum_sq = 0.0f32;
        for &v in sl.iter() {
            sum_sq += v * v;
        }
        let inv = 1.0 / (sum_sq * inv_n + 1e-6).sqrt();
        for (xv, &wv) in sl.iter_mut().zip(norm_w.iter()) {
            *xv *= inv * wv;
        }
    }
}

#[inline]
fn apply_rope(vec: &mut [f32], nh: usize, hd: usize, pos: usize, cos: &[f32], sin: &[f32]) {
    let half = hd / 2;
    let row = pos * half;
    let c = &cos[row..row + half];
    let s = &sin[row..row + half];
    for h in 0..nh {
        let off = h * hd;
        let (x1, x2) = vec[off..off + hd].split_at_mut(half);
        for i in 0..half {
            let a = x1[i];
            let b = x2[i];
            x1[i] = a * c[i] - b * s[i];
            x2[i] = a * s[i] + b * c[i];
        }
    }
}

fn build_rope_cache(max_len: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(max_len * half);
    let mut sin = Vec::with_capacity(max_len * half);
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(1.0 / theta.powf((2 * i) as f32 / head_dim as f32));
    }
    for p in 0..max_len {
        let pf = p as f32;
        for &f in &inv_freq {
            let ang = pf * f;
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
    }
    (cos, sin)
}

#[inline]
fn softmax_inplace(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn log_softmax_inplace(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += (v - max).exp();
    }
    let lse = max + sum.max(1e-12).ln();
    for v in x.iter_mut() {
        *v -= lse;
    }
}

impl NeuralTranslit {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let mut f =
            std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        let mut r = Reader { buf, pos: 0 };
        let magic = r.read_bytes(8)?;
        let is_v2 = if magic == MAGIC_V2 {
            true
        } else if magic == MAGIC_V1 {
            false
        } else {
            return Err("invalid neural model magic".into());
        };
        let ver = r.read_u32()?;
        if (is_v2 && ver != VERSION_V2) || (!is_v2 && ver != VERSION_V1) {
            return Err(format!("unsupported neural model version: {ver}"));
        }
        let d_model = r.read_u32()? as usize;
        let n_heads = r.read_u32()? as usize;
        let d_ff = r.read_u32()? as usize;
        let n_enc = r.read_u32()? as usize;
        let n_dec = r.read_u32()? as usize;
        let src_vocab = r.read_u32()? as usize;
        let tgt_vocab = r.read_u32()? as usize;
        let max_src = r.read_u32()? as usize;
        let max_tgt = r.read_u32()? as usize;
        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err("invalid d_model/n_heads".into());
        }
        let head_dim = d_model / n_heads;
        if is_v2 && !head_dim.is_multiple_of(2) {
            return Err("AKNEUR02 requires even head_dim for RoPE".into());
        }
        let (rope_cos, rope_sin) = if is_v2 {
            let b = r.read_bytes(4)?;
            let theta = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if !theta.is_finite() || theta <= 0.0 {
                return Err("invalid rope_theta".into());
            }
            build_rope_cache(max_src.max(max_tgt), head_dim, theta)
        } else {
            (Vec::new(), Vec::new())
        };

        let src_chars = r.read_vocab()?;
        let tgt_chars = r.read_vocab()?;
        if src_chars.len() + 3 != src_vocab || tgt_chars.len() + 3 != tgt_vocab {
            return Err("vocab size header mismatch".into());
        }
        let mut src_stoi = HashMap::with_capacity(src_chars.len());
        for (i, ch) in src_chars.iter().enumerate() {
            src_stoi.insert(*ch, i + 3);
        }
        let mut tgt_stoi = HashMap::with_capacity(tgt_chars.len());
        let mut tgt_itos = vec!['\0'; 3];
        for (i, ch) in tgt_chars.iter().enumerate() {
            tgt_stoi.insert(*ch, i + 3);
            tgt_itos.push(*ch);
        }

        let src_emb = r.read_qmatrix(src_vocab, d_model)?;
        let src_pos = if is_v2 {
            None
        } else {
            Some(r.read_qmatrix(max_src, d_model)?)
        };
        let tgt_emb = r.read_qmatrix(tgt_vocab, d_model)?;
        let tgt_pos = if is_v2 {
            None
        } else {
            Some(r.read_qmatrix(max_tgt, d_model)?)
        };

        let mut enc_layers = Vec::with_capacity(n_enc);
        for _ in 0..n_enc {
            let ln1 = r.read_f32_vec(d_model)?;
            let wq = r.read_qmatrix(d_model, d_model)?;
            let wk = r.read_qmatrix(d_model, d_model)?;
            let wv = r.read_qmatrix(d_model, d_model)?;
            let wo = r.read_qmatrix(d_model, d_model)?;
            let (q_norm, k_norm) = if is_v2 {
                (
                    Some(r.read_f32_vec(head_dim)?),
                    Some(r.read_f32_vec(head_dim)?),
                )
            } else {
                (None, None)
            };
            let ln2 = r.read_f32_vec(d_model)?;
            let w_gate = if is_v2 {
                Some(r.read_qmatrix(d_ff, d_model)?)
            } else {
                None
            };
            let w1 = r.read_qmatrix(d_ff, d_model)?;
            let w2 = r.read_qmatrix(d_model, d_ff)?;
            enc_layers.push(EncLayer {
                ln1,
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                ln2,
                w_gate,
                w1,
                w2,
            });
        }
        let enc_ln_f = r.read_f32_vec(d_model)?;

        let mut dec_layers = Vec::with_capacity(n_dec);
        for _ in 0..n_dec {
            let ln1 = r.read_f32_vec(d_model)?;
            let swq = r.read_qmatrix(d_model, d_model)?;
            let swk = r.read_qmatrix(d_model, d_model)?;
            let swv = r.read_qmatrix(d_model, d_model)?;
            let swo = r.read_qmatrix(d_model, d_model)?;
            let (sq_norm, sk_norm) = if is_v2 {
                (
                    Some(r.read_f32_vec(head_dim)?),
                    Some(r.read_f32_vec(head_dim)?),
                )
            } else {
                (None, None)
            };
            let ln2 = r.read_f32_vec(d_model)?;
            let cwq = r.read_qmatrix(d_model, d_model)?;
            let cwk = r.read_qmatrix(d_model, d_model)?;
            let cwv = r.read_qmatrix(d_model, d_model)?;
            let cwo = r.read_qmatrix(d_model, d_model)?;
            let (cq_norm, ck_norm) = if is_v2 {
                (
                    Some(r.read_f32_vec(head_dim)?),
                    Some(r.read_f32_vec(head_dim)?),
                )
            } else {
                (None, None)
            };
            let ln3 = r.read_f32_vec(d_model)?;
            let w_gate = if is_v2 {
                Some(r.read_qmatrix(d_ff, d_model)?)
            } else {
                None
            };
            let w1 = r.read_qmatrix(d_ff, d_model)?;
            let w2 = r.read_qmatrix(d_model, d_ff)?;
            dec_layers.push(DecLayer {
                ln1,
                swq,
                swk,
                swv,
                swo,
                sq_norm,
                sk_norm,
                ln2,
                cwq,
                cwk,
                cwv,
                cwo,
                cq_norm,
                ck_norm,
                ln3,
                w_gate,
                w1,
                w2,
            });
        }
        let dec_ln_f = r.read_f32_vec(d_model)?;
        let lm_head = r.read_qmatrix(tgt_vocab, d_model)?;

        Ok(Self {
            d_model,
            n_heads,
            head_dim,
            d_ff,
            src_vocab,
            tgt_vocab,
            max_src,
            max_tgt,
            use_rope: is_v2,
            rope_cos,
            rope_sin,
            src_stoi,
            tgt_stoi,
            tgt_itos,
            src_emb,
            src_pos,
            tgt_emb,
            tgt_pos,
            enc_layers,
            enc_ln_f,
            dec_layers,
            dec_ln_f,
            lm_head,
        })
    }

    /// Encode a Roman query once and precompute cross-attention K/V for all decoder layers.
    pub fn encode(&self, roman: &str) -> EncodedQuery {
        let d = self.d_model;
        let nh = self.n_heads;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut src_ids = Vec::with_capacity(roman.len() + 1);
        for ch in roman.chars() {
            let lc = ch.to_ascii_lowercase();
            if let Some(&id) = self.src_stoi.get(&lc) {
                if src_ids.len() + 1 < self.max_src {
                    src_ids.push(id);
                }
            }
        }
        src_ids.push(EOS);
        let ts = src_ids.len();

        let mut x = vec![0.0f32; ts * d];
        let mut pos_tmp = vec![0.0f32; d];
        for (t, &id) in src_ids.iter().enumerate() {
            self.src_emb.row_into(id, &mut x[t * d..(t + 1) * d]);
            if let Some(ref sp) = self.src_pos {
                sp.row_into(t, &mut pos_tmp);
                for j in 0..d {
                    x[t * d + j] += pos_tmp[j];
                }
            }
        }

        let mut norm_x = vec![0.0f32; ts * d];
        let mut q = vec![0.0f32; ts * d];
        let mut k = vec![0.0f32; ts * d];
        let mut v = vec![0.0f32; ts * d];
        let mut ctx = vec![0.0f32; ts * d];
        let mut proj = vec![0.0f32; d];
        let mut ff_h = vec![0.0f32; self.d_ff];
        let mut ff_g = vec![0.0f32; self.d_ff];
        let mut attn_w = vec![0.0f32; ts];

        for layer in &self.enc_layers {
            for t in 0..ts {
                rmsnorm(
                    &x[t * d..(t + 1) * d],
                    &layer.ln1,
                    &mut norm_x[t * d..(t + 1) * d],
                );
                let nx = &norm_x[t * d..(t + 1) * d];
                layer.wq.matvec(nx, &mut q[t * d..(t + 1) * d]);
                layer.wk.matvec(nx, &mut k[t * d..(t + 1) * d]);
                layer.wv.matvec(nx, &mut v[t * d..(t + 1) * d]);
                if let (Some(qn), Some(kn)) = (layer.q_norm.as_deref(), layer.k_norm.as_deref()) {
                    apply_qk_norm(&mut q[t * d..(t + 1) * d], nh, hd, qn);
                    apply_qk_norm(&mut k[t * d..(t + 1) * d], nh, hd, kn);
                }
                if self.use_rope {
                    apply_rope(
                        &mut q[t * d..(t + 1) * d],
                        nh,
                        hd,
                        t,
                        &self.rope_cos,
                        &self.rope_sin,
                    );
                    apply_rope(
                        &mut k[t * d..(t + 1) * d],
                        nh,
                        hd,
                        t,
                        &self.rope_cos,
                        &self.rope_sin,
                    );
                }
            }
            for t in 0..ts {
                for h in 0..nh {
                    let off = h * hd;
                    let qh = &q[t * d + off..t * d + off + hd];
                    for (tk, aw) in attn_w.iter_mut().enumerate() {
                        let kh = &k[tk * d + off..tk * d + off + hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        *aw = dot * scale;
                    }
                    softmax_inplace(&mut attn_w);
                    let dst = &mut ctx[t * d + off..t * d + off + hd];
                    dst.fill(0.0);
                    for (tk, &w) in attn_w.iter().enumerate() {
                        let vh = &v[tk * d + off..tk * d + off + hd];
                        for j in 0..hd {
                            dst[j] += w * vh[j];
                        }
                    }
                }
                layer.wo.matvec(&ctx[t * d..(t + 1) * d], &mut proj);
                for j in 0..d {
                    x[t * d + j] += proj[j];
                }
            }
            for t in 0..ts {
                rmsnorm(
                    &x[t * d..(t + 1) * d],
                    &layer.ln2,
                    &mut norm_x[t * d..(t + 1) * d],
                );
                let nx = &norm_x[t * d..(t + 1) * d];
                if let Some(ref wg) = layer.w_gate {
                    wg.matvec(nx, &mut ff_g);
                    layer.w1.matvec(nx, &mut ff_h);
                    for (hv, &gv) in ff_h.iter_mut().zip(ff_g.iter()) {
                        *hv *= silu(gv);
                    }
                } else {
                    layer.w1.matvec(nx, &mut ff_h);
                    for hv in &mut ff_h {
                        *hv = gelu_tanh(*hv);
                    }
                }
                layer.w2.matvec(&ff_h, &mut proj);
                for j in 0..d {
                    x[t * d + j] += proj[j];
                }
            }
        }

        for t in 0..ts {
            rmsnorm(
                &x[t * d..(t + 1) * d],
                &self.enc_ln_f,
                &mut norm_x[t * d..(t + 1) * d],
            );
        }

        let mut cross_k = Vec::with_capacity(self.dec_layers.len());
        let mut cross_v = Vec::with_capacity(self.dec_layers.len());
        for layer in &self.dec_layers {
            let mut ck = vec![0.0f32; ts * d];
            let mut cv = vec![0.0f32; ts * d];
            for t in 0..ts {
                let m = &norm_x[t * d..(t + 1) * d];
                layer.cwk.matvec(m, &mut ck[t * d..(t + 1) * d]);
                if let Some(ckn) = layer.ck_norm.as_deref() {
                    apply_qk_norm(&mut ck[t * d..(t + 1) * d], nh, hd, ckn);
                }
                layer.cwv.matvec(m, &mut cv[t * d..(t + 1) * d]);
            }
            cross_k.push(ck);
            cross_v.push(cv);
        }

        EncodedQuery {
            ts,
            cross_k,
            cross_v,
        }
    }

    /// Zero-allocation decoder step writing K/V into `arena` node `node_id`.
    #[allow(clippy::too_many_arguments)]
    fn step_arena(
        &self,
        enc: &EncodedQuery,
        arena: &mut KvArena,
        node_id: u32,
        chain: &[u32],
        tok: usize,
        step: usize,
        sc: &mut DecScratch,
        log_probs_out: &mut [f32],
    ) {
        let d = self.d_model;
        let nh = self.n_heads;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let ts = enc.ts;
        let tk_self = chain.len();

        self.tgt_emb.row_into(tok, &mut sc.y);
        if let Some(ref tp) = self.tgt_pos {
            tp.row_into(step, &mut sc.pos_tmp);
            for j in 0..d {
                sc.y[j] += sc.pos_tmp[j];
            }
        }

        for (li, layer) in self.dec_layers.iter().enumerate() {
            rmsnorm(&sc.y, &layer.ln1, &mut sc.ny);
            layer.swq.matvec(&sc.ny, &mut sc.q);
            layer.swk.matvec(&sc.ny, &mut sc.k_new);
            layer.swv.matvec(&sc.ny, &mut sc.v_new);
            if let (Some(qn), Some(kn)) = (layer.sq_norm.as_deref(), layer.sk_norm.as_deref()) {
                apply_qk_norm(&mut sc.q, nh, hd, qn);
                apply_qk_norm(&mut sc.k_new, nh, hd, kn);
            }
            if self.use_rope {
                apply_rope(&mut sc.q, nh, hd, step, &self.rope_cos, &self.rope_sin);
                apply_rope(&mut sc.k_new, nh, hd, step, &self.rope_cos, &self.rope_sin);
            }
            arena.set_kv(node_id, li, &sc.k_new, &sc.v_new);

            let aw_self = &mut sc.attn_self[..tk_self];
            for h in 0..nh {
                let off = h * hd;
                let qh = &sc.q[off..off + hd];
                for (t, &nid) in chain.iter().enumerate() {
                    let kh = &arena.get_k(nid, li)[off..off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += qh[j] * kh[j];
                    }
                    aw_self[t] = dot * scale;
                }
                softmax_inplace(aw_self);
                let dst = &mut sc.ctx[off..off + hd];
                dst.fill(0.0);
                for (t, &nid) in chain.iter().enumerate() {
                    let w = aw_self[t];
                    let vh = &arena.get_v(nid, li)[off..off + hd];
                    for j in 0..hd {
                        dst[j] += w * vh[j];
                    }
                }
            }
            layer.swo.matvec(&sc.ctx, &mut sc.proj);
            for j in 0..d {
                sc.y[j] += sc.proj[j];
            }

            rmsnorm(&sc.y, &layer.ln2, &mut sc.ny);
            layer.cwq.matvec(&sc.ny, &mut sc.q);
            if let Some(cqn) = layer.cq_norm.as_deref() {
                apply_qk_norm(&mut sc.q, nh, hd, cqn);
            }
            let ck_enc = &enc.cross_k[li];
            let cv_enc = &enc.cross_v[li];
            let aw_cross = &mut sc.attn_cross[..ts];
            for h in 0..nh {
                let off = h * hd;
                let qh = &sc.q[off..off + hd];
                for (t, aw) in aw_cross.iter_mut().enumerate() {
                    let kh = &ck_enc[t * d + off..t * d + off + hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += qh[j] * kh[j];
                    }
                    *aw = dot * scale;
                }
                softmax_inplace(aw_cross);
                let dst = &mut sc.ctx[off..off + hd];
                dst.fill(0.0);
                for (t, &w) in aw_cross.iter().enumerate() {
                    let vh = &cv_enc[t * d + off..t * d + off + hd];
                    for j in 0..hd {
                        dst[j] += w * vh[j];
                    }
                }
            }
            layer.cwo.matvec(&sc.ctx, &mut sc.proj);
            for j in 0..d {
                sc.y[j] += sc.proj[j];
            }

            rmsnorm(&sc.y, &layer.ln3, &mut sc.ny);
            if let Some(ref wg) = layer.w_gate {
                wg.matvec(&sc.ny, &mut sc.ff_g);
                layer.w1.matvec(&sc.ny, &mut sc.ff_h);
                for (hv, &gv) in sc.ff_h.iter_mut().zip(sc.ff_g.iter()) {
                    *hv *= silu(gv);
                }
            } else {
                layer.w1.matvec(&sc.ny, &mut sc.ff_h);
                for hv in &mut sc.ff_h {
                    *hv = gelu_tanh(*hv);
                }
            }
            layer.w2.matvec(&sc.ff_h, &mut sc.proj);
            for j in 0..d {
                sc.y[j] += sc.proj[j];
            }
        }

        rmsnorm(&sc.y, &self.dec_ln_f, &mut sc.ny);
        self.lm_head.matvec(&sc.ny, log_probs_out);
        log_softmax_inplace(log_probs_out);
    }

    pub fn decode_beam(&self, roman: &str, beam: usize, top_k: usize) -> Vec<(String, f32)> {
        if roman.is_empty() {
            return Vec::new();
        }
        let enc = self.encode(roman);
        self.decode_beam_with_enc(&enc, beam, top_k)
    }

    /// Zero-clone parent-indexed KV-cache beam search.
    pub fn decode_beam_with_enc(
        &self,
        enc: &EncodedQuery,
        beam: usize,
        top_k: usize,
    ) -> Vec<(String, f32)> {
        let beam = beam.max(1);
        let top_k = top_k.max(1).min(beam);
        let n_dec = self.dec_layers.len();
        let max_steps = self.max_tgt.saturating_sub(1);

        let mut arena = KvArena::with_capacity(n_dec, self.d_model, beam * max_steps + 2);
        let mut sc = DecScratch::new(self.d_model, self.d_ff, enc.ts, self.max_tgt);
        let mut chain = Vec::with_capacity(self.max_tgt);
        let mut log_probs = vec![0.0f32; self.tgt_vocab];

        let root = arena.push_node(u32::MAX, BOS);
        let mut active: Vec<(u32, f32, bool)> = vec![(root, 0.0, false)]; // (node, score, finished)
        let mut candidates: Vec<(u32, usize, f32, bool)> = Vec::with_capacity(beam * beam);
        let mut local_top: Vec<(usize, f32)> = Vec::with_capacity(self.tgt_vocab);

        for step in 0..max_steps {
            if active.iter().all(|b| b.2) {
                break;
            }
            candidates.clear();
            for &(nid, score, finished) in &active {
                if finished {
                    candidates.push((nid, PAD, score, true));
                    continue;
                }
                let last_tok = arena.tokens[nid as usize] as usize;
                arena.collect_chain(nid, &mut chain);
                self.step_arena(
                    enc,
                    &mut arena,
                    nid,
                    &chain,
                    last_tok,
                    step,
                    &mut sc,
                    &mut log_probs,
                );
                local_top.clear();
                for (tid, &lp) in log_probs.iter().enumerate().skip(EOS) {
                    local_top.push((tid, score + lp));
                }
                if local_top.len() > beam {
                    local_top.select_nth_unstable_by(beam, |a, b| b.1.total_cmp(&a.1));
                    local_top.truncate(beam);
                }
                for &(tid, nsc) in &local_top {
                    candidates.push((nid, tid, nsc, tid == EOS));
                }
            }
            candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
            candidates.truncate(beam);

            active.clear();
            for &(parent, tid, nsc, fin) in &candidates {
                if parent != u32::MAX && tid == PAD && fin {
                    active.push((parent, nsc, true));
                } else {
                    let child = arena.push_node(parent, tid);
                    active.push((child, nsc, fin));
                }
            }
        }

        // Prefer EOS-terminated hypotheses; fall back to unfinished only if needed.
        active.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.total_cmp(&a.1)));

        let mut out = Vec::with_capacity(top_k);
        for (nid, score, _) in active.into_iter().take(top_k) {
            arena.collect_chain(nid, &mut chain);
            let mut s = String::new();
            for &id in chain.iter().skip(1) {
                let tid = arena.tokens[id as usize] as usize;
                if tid == EOS || tid == PAD {
                    break;
                }
                if let Some(&ch) = self.tgt_itos.get(tid) {
                    s.push(ch);
                }
            }
            if !s.is_empty() {
                out.push((s, score));
            }
        }
        out
    }

    /// Score arbitrary Devanagari candidates against an already-encoded Roman query,
    /// reusing decoder KV states across shared lexicographic prefixes.
    pub fn score_candidates(&self, enc: &EncodedQuery, candidates: &[&str]) -> Vec<f32> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let max_chars = self.max_tgt.saturating_sub(1);
        let mut order: Vec<(usize, Vec<usize>)> = Vec::with_capacity(candidates.len());
        let mut scores = vec![-50.0f32; candidates.len()];

        for (idx, &cand) in candidates.iter().enumerate() {
            let mut ids = Vec::with_capacity(cand.len().min(max_chars));
            let mut invalid = false;
            for ch in cand.chars() {
                if ids.len() >= max_chars {
                    // Reject over-long candidates instead of silently skipping P(EOS).
                    invalid = true;
                    break;
                }
                let Some(&tid) = self.tgt_stoi.get(&ch) else {
                    invalid = true;
                    break;
                };
                ids.push(tid);
            }
            if !invalid {
                order.push((idx, ids));
            }
        }
        if order.is_empty() {
            return scores;
        }
        // Lexicographic sort maximizes adjacent shared Devanagari prefixes.
        order.sort_by(|a, b| a.1.cmp(&b.1));

        let n_dec = self.dec_layers.len();
        let v = self.tgt_vocab;
        let mut sc = DecScratch::new(self.d_model, self.d_ff, enc.ts, self.max_tgt);
        let mut chain = Vec::with_capacity(self.max_tgt);
        let mut arena = KvArena::with_capacity(n_dec, self.d_model, self.max_tgt + 2);
        // Single flat buffer: `lp_stack[d * v .. (d + 1) * v]` holds log P(next | prefix of len d).
        let mut lp_stack: Vec<f32> = vec![0.0f32; self.max_tgt * v];
        let mut total_stack: Vec<f32> = vec![0.0f32; self.max_tgt];
        let mut computed_depth = 0usize; // number of valid depth slots in `lp_stack`
        let mut prev_ids: &[usize] = &[];

        for &(orig_idx, ref ids) in &order {
            let lcp = prev_ids
                .iter()
                .zip(ids.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(computed_depth.saturating_sub(1));

            // Rewind KV arena to the deepest reusable prefix node.
            if lcp == 0 && computed_depth == 0 {
                let nid = arena.push_node(u32::MAX, BOS);
                chain.push(nid);
                self.step_arena(
                    enc,
                    &mut arena,
                    nid,
                    &chain,
                    BOS,
                    0,
                    &mut sc,
                    &mut lp_stack[0..v],
                );
                total_stack[0] = 0.0;
                computed_depth = 1;
            } else {
                let keep = lcp + 1;
                arena.truncate(keep);
                chain.truncate(keep);
                computed_depth = keep;
            }

            let mut total = total_stack[lcp];
            for step in lcp..ids.len() {
                let tid = ids[step];
                total += lp_stack[step * v + tid];
                let next_d = step + 1;
                let needs_step = next_d < ids.len() || next_d + 1 < self.max_tgt;
                if needs_step {
                    let parent = chain[step];
                    let nid = arena.push_node(parent, tid);
                    chain.push(nid);
                    self.step_arena(
                        enc,
                        &mut arena,
                        nid,
                        &chain,
                        tid,
                        next_d,
                        &mut sc,
                        &mut lp_stack[next_d * v..(next_d + 1) * v],
                    );
                    total_stack[next_d] = total;
                    computed_depth = next_d + 1;
                }
            }
            if ids.len() + 1 < self.max_tgt {
                total += lp_stack[ids.len() * v + EOS];
            }
            scores[orig_idx] = total;
            prev_ids = ids.as_slice();
        }
        scores
    }
}
