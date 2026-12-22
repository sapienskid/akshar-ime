#!/usr/bin/env python3
"""Fit L2-regularized ListNet (multinomial softmax) fusion weights strictly on valid.jsonl."""
import json
import sys
from collections import defaultdict
import numpy as np


def load_valid_groups(valid_path: str, dump_path: str):
    gold_by_rom = {}
    with open(valid_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold_by_rom[r["english word"].strip().lower()] = (
                r["native word"].strip(),
                r.get("source", ""),
            )
    raw = defaultdict(list)
    with open(dump_path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 18:
                continue
            rom, dev = p[0], p[1]
            feats = [float(x) for x in p[2:18]]
            raw[rom].append((dev, feats))
    groups = []
    for rom, cands in raw.items():
        if rom not in gold_by_rom:
            continue
        gold, src = gold_by_rom[rom]
        devs = [c[0] for c in cands]
        if gold not in devs:
            continue
        y = devs.index(gold)
        X = np.array([c[1] for c in cands], dtype=np.float64)
        groups.append((rom, src, X, y))
    return groups


def fit_listnet(groups, l2=1e-2, steps=400, lr=0.25):
    D = groups[0][2].shape[1]
    w = np.zeros(D, dtype=np.float64)
    w[0] = 1.0
    w[5] = 0.8
    w[8] = 1.0
    # Adam optimizer (clean, exact gradient, fast convergence for convex objective)
    m = np.zeros(D)
    v = np.zeros(D)
    b1, b2, eps = 0.9, 0.999, 1e-8
    N = float(len(groups))
    for t in range(1, steps + 1):
        grad = l2 * w
        loss = 0.5 * l2 * np.dot(w, w)
        for g in groups:
            _, _, X, y = g[:4]
            sw = g[4] if len(g) > 4 else 1.0
            s = X @ w
            s -= s.max()
            e = np.exp(s)
            p = e / e.sum()
            loss -= sw * np.log(max(p[y], 1e-12)) / N
            p[y] -= 1.0
            grad += sw * (X.T @ p) / N
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * (grad * grad)
        mh = m / (1 - b1 ** t)
        vh = v / (1 - b2 ** t)
        w -= lr * mh / (np.sqrt(vh) + eps)
    return w


def eval_groups(groups, w):
    ok = 0
    by_src = defaultdict(lambda: [0, 0])
    for g in groups:
        _, src, X, y = g[:4]
        pred = int(np.argmax(X @ w))
        hit = int(pred == y)
        ok += hit
        by_src[src][0] += hit
        by_src[src][1] += 1
    return ok / max(len(groups), 1), {k: (a / b, a, b) for k, (a, b) in sorted(by_src.items())}


def main():
    valid_path = sys.argv[1] if len(sys.argv) > 1 else "data/pairs/valid.jsonl"
    dump_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/valid_fusion.tsv"
    balanced = "--balanced" in sys.argv[3:]
    groups = load_valid_groups(valid_path, dump_path)
    if balanced:
        # Upweight underrepresented curated/NE strata cleanly on valid.jsonl (no test access)
        sw_map = {"AK-Freq": 2.5, "AK-Uni": 2.0, "Wikidata": 4.0, "IndicCorp": 1.0}
        groups = [(r, s, X, y, sw_map.get(s, 1.0)) for r, s, X, y in groups]
    print(f"Loaded {len(groups)} valid queries with gold in pool (dim={groups[0][2].shape[1]}, balanced={balanced})")

    rng = np.random.default_rng(7)
    idx = np.arange(len(groups))
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)

    best_l2 = 1e-2
    best_cv = -1.0
    for l2 in [1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.5]:
        oof_ok = 0
        oof_n = 0
        src_tot = defaultdict(lambda: [0, 0])
        for fi in range(5):
            val_set = set(folds[fi].tolist())
            tr = [groups[i] for i in range(len(groups)) if i not in val_set]
            va = [groups[i] for i in folds[fi]]
            w = fit_listnet(tr, l2=l2)
            for g in va:
                _, src, X, y = g[:4]
                hit = int(int(np.argmax(X @ w)) == y)
                oof_ok += hit
                oof_n += 1
                src_tot[src][0] += hit
                src_tot[src][1] += 1
        acc = oof_ok / oof_n
        sstr = " ".join(f"{k}:{100*a/b:.2f}%" for k, (a, b) in sorted(src_tot.items()))
        print(f"  l2={l2:<7g} 5-fold CV={100*acc:.2f}% [{sstr}]")
        if acc > best_cv:
            best_cv = acc
            best_l2 = l2

    w_full = fit_listnet(groups, l2=best_l2, steps=600)
    tr_acc, tr_src = eval_groups(groups, w_full)
    names = [
        "nlp", "nlp_ln", "nlp_margin", "in_n_beam", "n_rank_inv",
        "wf_delta", "in_wfst", "wf_rank_inv", "lex_lvl", "in_lex",
        "colloquial_hit", "eo*in_beam", "wf_d*(1-eo)", "nlp_ln*eo",
        "bwd_nlp", "bwd_nlp_ln",
    ]
    print(f"\nBest l2={best_l2} (CV={100*best_cv:.2f}%, fit={100*tr_acc:.2f}%)")
    for nm, val in zip(names, w_full):
        print(f"  {nm:16s}: {val:+.5f}")
    print("\nAKSHAR_NEURAL_WEIGHTS=" + ",".join(f"{v:.5f}" for v in w_full))


if __name__ == "__main__":
    main()
