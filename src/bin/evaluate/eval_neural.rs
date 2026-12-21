// File: src/bin/evaluate/eval_neural.rs
//
// Standalone evaluator for the pure-Rust INT8 Char-Transformer (`akshar_neural.bin`):
// reports per-source top-1, top-k, MRR, and single-thread CPU latency.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
use akshar_ime::core::neural::NeuralTranslit;
#[cfg(not(target_arch = "wasm32"))]
use serde::Deserialize;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{BufRead, BufReader};
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Deserialize)]
struct Rec {
    #[serde(rename = "english word")]
    roman: String,
    #[serde(rename = "native word")]
    gold: String,
    #[serde(default)]
    source: String,
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let mut model = PathBuf::from("data/akshar_neural.bin");
    let mut dataset = PathBuf::from("data/pairs/test.jsonl");
    let mut beam = 6usize;
    let mut limit = 0usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = PathBuf::from(args.next().unwrap()),
            "--dataset" => dataset = PathBuf::from(args.next().unwrap()),
            "--beam" => beam = args.next().unwrap().parse().unwrap(),
            "--limit" => limit = args.next().unwrap().parse().unwrap(),
            _ => {}
        }
    }

    let t_load = Instant::now();
    let net = NeuralTranslit::load(&model).expect("load neural model");
    println!(
        "Loaded {} (d={}, heads={}, ff={}, max_src={}, max_tgt={}) in {:.1?}",
        model.display(),
        net.d_model,
        net.n_heads,
        net.d_ff,
        net.max_src,
        net.max_tgt,
        t_load.elapsed()
    );

    let f = File::open(&dataset).expect("open dataset");
    let mut rows: Vec<Rec> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(&l).expect("parse jsonl"))
        .collect();
    if limit > 0 && limit < rows.len() {
        rows.truncate(limit);
    }

    let mut by_src: BTreeMap<String, (usize, usize, usize, f64)> = BTreeMap::new();
    let mut tot_n = 0usize;
    let mut tot_t1 = 0usize;
    let mut tot_tk = 0usize;
    let mut tot_mrr = 0.0f64;
    let mut lats = Vec::with_capacity(rows.len());

    for r in &rows {
        let t0 = Instant::now();
        let preds = net.decode_beam(&r.roman, beam, beam);
        lats.push(t0.elapsed().as_secs_f64() * 1000.0);
        let rank = preds.iter().position(|(s, _)| s == &r.gold).map(|i| i + 1);
        let t1 = usize::from(rank == Some(1));
        let tk = usize::from(rank.is_some());
        let rr = rank.map_or(0.0, |rk| 1.0 / rk as f64);
        tot_n += 1;
        tot_t1 += t1;
        tot_tk += tk;
        tot_mrr += rr;
        let e = by_src.entry(r.source.clone()).or_default();
        e.0 += 1;
        e.1 += t1;
        e.2 += tk;
        e.3 += rr;
    }

    lats.sort_by(|a, b| a.total_cmp(b));
    let mean = lats.iter().sum::<f64>() / lats.len().max(1) as f64;
    let p50 = lats[lats.len() / 2];
    let p95 = lats[(lats.len() * 95) / 100];
    let p99 = lats[(lats.len() * 99) / 100];

    println!(
        "Pure Neural INT8 (beam={beam}, n={tot_n}, dataset={})",
        dataset.display()
    );
    for (src, (n, t1, tk, mrr)) in &by_src {
        let t1p = 100.0 * *t1 as f64 / *n as f64;
        let tkp = 100.0 * *tk as f64 / *n as f64;
        let mrrp = *mrr / *n as f64;
        println!("  {src:10} n={n:4}  top1={t1p:5.2}%  top{beam}={tkp:5.2}%  MRR={mrrp:.3}");
    }
    let t1p = 100.0 * tot_t1 as f64 / tot_n as f64;
    let tkp = 100.0 * tot_tk as f64 / tot_n as f64;
    let mrrp = tot_mrr / tot_n as f64;
    println!("  OVERALL    n={tot_n:4}  top1={t1p:5.2}%  top{beam}={tkp:5.2}%  MRR={mrrp:.3}");
    println!("  Latency: mean {mean:.2} ms  p50 {p50:.2} ms  p95 {p95:.2} ms  p99 {p99:.2} ms");
}
