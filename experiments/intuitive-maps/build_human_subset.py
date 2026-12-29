"""Build a small attributed THINGS explorer from the official human-derived embedding."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources"
ids = (SRC / "things-ids.txt").read_text().splitlines()
labels = (SRC / "things-labels.txt").read_text().splitlines()
x = np.loadtxt(SRC / "things66.txt")
assert x.shape == (1854, 66)
triplets = [
    ["cat", "lion", "shark"], ["dog", "cat", "frog"], ["duck", "goose", "lizard"],
    ["trumpet", "trombone", "violin"], ["violin", "cello", "drum"],
    ["guitar", "banjo", "tuba"], ["lemon", "lime", "bread"],
    ["apple", "pear", "shark"], ["pillow", "blanket", "brick"],
    ["glass", "marble", "sponge"], ["car", "bus", "boat"],
    ["bike", "motorcycle", "yacht"]
]
chosen = sorted({w for t in triplets for w in t})
assert all(w in ids for w in chosen), [w for w in chosen if w not in ids]
out = {
    "source": "https://osf.io/f5rn6/",
    "citation": "Hebart et al. (2023), THINGS-data, eLife 12:e82580, https://doi.org/10.7554/eLife.82580",
    "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
    "changes": "Selected 32 object concepts; values rounded to 6 decimals; no images or participant records.",
    "note": "Human-derived 66-dimensional SPoSE embedding; native dot-product similarity. Dimension names are researchers' interpretations, and ratings were elicited with reference photographs.",
    "embedding_sha256": hashlib.sha256((SRC / "things66.txt").read_bytes()).hexdigest(),
    "labels": labels, "triplets": triplets,
    "vectors": {w: x[ids.index(w)].round(6).tolist() for w in chosen}
}
out["changes"] = f"Selected {len(chosen)} object concepts; values rounded to 6 decimals; no images or participant records."
(HERE / "human-subset.json").write_text(json.dumps(out, indent=2) + "\n")
print(out["changes"])
