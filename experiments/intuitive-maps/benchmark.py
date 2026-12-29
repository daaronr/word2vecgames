"""Run diagnostic probes against actual bundles and two human-derived representations.

Requires numpy. Raw inputs are downloaded by fetch_sources.py, never participant data.
Results describe author hypotheses, not measured intuition or fun.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "sources"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_maps():
    maps = {}
    manifest = json.loads((SRC / "manifest.json").read_text())
    expected = {r["path"]: r["live_sha256"] for r in manifest["live_vector_checks"]}
    for name, folder in [("Numberbatch", "data-sense"), ("GloVe", "data"), ("GPT2-tokens", "data-tokens")]:
        def f(file):
            live = SRC / f"{folder}-{file}"
            chosen = live if live.exists() else ROOT / "web" / folder / file
            if hashlib.sha256(chosen.read_bytes()).hexdigest() != expected[f"web/{folder}/{file}"]:
                raise ValueError(f"Bundle changed since benchmark snapshot: {folder}/{file}. Review drift before comparing old results.")
            return chosen
        names = f("vocab.txt").read_text().split("\n")
        dim = json.loads(f("pools.json").read_text())["dim"]
        x = np.fromfile(f("vectors.bin"), dtype=np.int8).astype(np.float64).reshape(len(names), dim)
        if name == "GPT2-tokens":
            ix = [i for i, w in enumerate(names) if w.startswith("␣")]
            # Whole mid-sentence tokens only for these word probes. Full token table still used for rank.
            index = {names[i][1:]: i for i in ix}
        else:
            index = {w: i for i, w in enumerate(names)}
        maps[name] = (names, unit(x), index)
    ids = (SRC / "things-ids.txt").read_text().splitlines()
    x = np.loadtxt(SRC / "things66.txt")
    labels = (SRC / "things-labels.txt").read_text().splitlines()
    assert x.shape == (len(ids), len(labels)) == (1854, 66)
    maps["THINGS66-cosine"] = (ids, unit(x), {w: i for i, w in enumerate(ids)})
    # CSLB: production-frequency feature vectors, PF>=5, including taxonomic properties.
    # An unlisted feature means unreported, not necessarily false.
    rows = list(csv.DictReader((SRC / "cslb-norms.dat").open(), delimiter="\t"))
    ids = sorted({r["concept"] for r in rows})
    features = sorted({r["feature"] for r in rows if int(r["pf"]) >= 5})
    idx = {w: i for i, w in enumerate(ids)}
    fi = {w: i for i, w in enumerate(features)}
    x = np.zeros((len(ids), len(features)))
    for r in rows:
        if int(r["pf"]) >= 5:
            x[idx[r["concept"]], fi[r["feature"]]] = int(r["pf"])
    maps["CSLB-PF5-cosine"] = (ids, unit(x), idx)
    return maps


def main():
    probes = json.loads((HERE / "probes.json").read_text())
    maps = load_maps()
    results = {"caveat": probes["note"], "triplets": [], "moves": [], "summary": {}}
    for name, (words, x, index) in maps.items():
        for domain, triples in probes["triplets"].items():
            for a, b, c in triples:
                missing = [w for w in (a, b, c) if w not in index]
                row = {"map": name, "domain": domain, "anchor": a, "expected_near": b, "expected_far": c, "missing": missing}
                if not missing:
                    vb, vc = x[index[b]], x[index[c]]
                    va = x[index[a]]
                    row.update(near=float(va @ vb), far=float(va @ vc), passes=bool(va @ vb > va @ vc))
                    if name == "THINGS66-cosine":
                        # Native SPoSE similarity uses non-normalized dot products. Keep a separate check.
                        raw = np.loadtxt(SRC / "things66.txt")
                        row["native_dot_passes"] = bool(raw[index[a]] @ raw[index[b]] > raw[index[a]] @ raw[index[c]])
                results["triplets"].append(row)
        for domain, moves in probes["moves"].items():
            domain_words = set(w for t in probes["triplets"][domain] for w in t)
            domain_words.update(w for a, b, ts, _ in moves for w in [a, b, *[t[0] for t in ts]])
            domain_ix = [index[w] for w in sorted(domain_words) if w in index]
            for a, b, tiles, reason in moves:
                missing = [w for w in (a, b, *[t[0] for t in tiles]) if w not in index]
                row = {"map": name, "domain": domain, "start": a, "target": b, "tiles": tiles, "reason": reason, "missing": missing}
                if not missing:
                    v = unit(x[index[a]] + sum((s * x[index[w]] for w, s in tiles), np.zeros(x.shape[1])))
                    base = x[index[a]] @ x[index[b]]
                    final = v @ x[index[b]]
                    skips = {index[w] for w in [a, *[t[0] for t in tiles]]}
                    all_scores = x @ v
                    full_rank = 1 + sum(bool(z > final and i not in skips and i != index[b]) for i, z in enumerate(all_scores))
                    limited_rank = 1 + sum(bool(all_scores[i] > final and i not in skips and i != index[b]) for i in domain_ix)
                    base_scores = x @ x[index[a]]
                    base_rank = 1 + sum(bool(z > base and i != index[a] and i != index[b]) for i, z in enumerate(base_scores))
                    base_domain_rank = 1 + sum(bool(base_scores[i] > base and i != index[a] and i != index[b]) for i in domain_ix)
                    near = [words[i] for i in np.argsort(-all_scores) if i not in skips][:4]
                    row.update(start_cos=float(base), end_cos=float(final), delta=float(final-base), improves_cos=bool(final > base), start_rank=base_rank, start_domain_rank=base_domain_rank, full_rank=full_rank, domain_rank=limited_rank, near=near)
                results["moves"].append(row)
    for name in maps:
        results["summary"][name] = {}
        for domain in probes["triplets"]:
            ts = [r for r in results["triplets"] if r["map"] == name and r["domain"] == domain and not r["missing"]]
            ms = [r for r in results["moves"] if r["map"] == name and r["domain"] == domain and not r["missing"]]
            results["summary"][name][domain] = {"triplets_available": len(ts), "triplets_pass": sum(r["passes"] for r in ts), "moves_available": len(ms), "moves_improve_cos": sum(r["improves_cos"] for r in ms), "moves_improve_rank_full": sum(r["full_rank"] < r["start_rank"] for r in ms), "moves_rank1_full": sum(r["full_rank"] == 1 for r in ms), "moves_rank1_domain": sum(r["domain_rank"] == 1 for r in ms), "start_rank1_domain": sum(r["start_domain_rank"] == 1 for r in ms)}
    results["inputs_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "probes.json", SRC / "things66.txt", SRC / "things-ids.txt", SRC / "things-labels.txt", SRC / "cslb-norms.dat"]}
    (HERE / "results" / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
