# Intuitive maps lab

> **October 2026 prototypes, kept for reference.** The live versions are in `web/`: the woodland graph
> became `web/woodland/`, colour bocce `web/colours/` and the vehicle workshop `web/workshop/`. Change
> those, not these. The human similarity explorer has not been adopted.

Local research and playable alternatives to Word Bocce's unrestricted word-vector arithmetic. The production game is unchanged.

Findings and decisions: [`docs/intuitive-maps-research.md`](../../docs/intuitive-maps-research.md).

## Play

From the repository root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory experiments/intuitive-maps
```

Open http://127.0.0.1:8765/ . No install or network connection is needed to play. The included human-data subset is small; the lab makes no outbound calls.

- **Colour bocce:** nine boards in Oklab, signed property directions, at most three cards, four throws. Score is perceptual-coordinate distance × 100. Rejects off-screen colours; does not simulate paints or lights.
- **Vehicle workshop:** six boards, explicit property edits, up to three ordered cards. Bundled effects create trade-offs. Vehicles are simplified authored prototypes, and intermediate hybrid descriptions remain valid.
- **Woodland routes:** six puzzles on a 25-node, 32-edge authored graph. Every step has a named relationship; score is actual graph path length. This is a route prototype, not Cat and Mouse.
- **Human similarity:** twelve comparisons using a real 33-concept subset of the 66-dimensional human-derived THINGS/SPoSE embedding. Uses native dot-product similarity. The bars decompose differences in that score; they are not probabilities or validated causal explanations.

These are mechanically checked experiments. There has been no human player study or public release.

## Reproduce

JavaScript has no dependencies:

```bash
node experiments/intuitive-maps/verify.js
node experiments/intuitive-maps/colour-word-check.js
node tests/engine.test.js
node tests/tokens.test.js
```

Data diagnostics need Python 3 with NumPy:

```bash
python3 experiments/intuitive-maps/fetch_sources.py
python3 experiments/intuitive-maps/benchmark.py
python3 experiments/intuitive-maps/build_human_subset.py
```

`fetch_sources.py` checks the saved hashes and fails if upstream inputs have changed. It does not clone repositories. The raw tables and live snapshots are locally ignored. The saved public source manifest includes SHA-256 hashes, URLs, sizes, and the checked live/local bundle comparisons.

On this run the bundled workspace Python runtime supplied NumPy; default system Python did not. Use any Python with NumPy rather than assuming a particular machine-specific runtime path.

`results/diagnostics.json` keeps per-case results, coverage, assumptions, and both restricted-domain starting and final ranks. Missing vocabulary is not counted as a failure. These diagnostics use assistant-authored labels and are not population measures of intuition. The 89 available move ranks/cosines were separately matched against the existing JavaScript `Space` engine.

`results/prototype-checks.json` records the rule/solver checks. `bar-audit-desktop.json` and `bar-audit-mobile.json` contain actual rendered bar dimensions; `browser-checks.json` records the exercised UI paths. Screenshots show tested states.

## Files and attribution

`maps.js` contains the independent experimental rules; `lab.js` and `lab.css` present them; `probes.json` fixes the diagnostic cases. Nothing imports or modifies `web/engine.js`, `deal()`, the three production word bundles, or Daily seeds.

Oklab conversion is adapted from Björn Ottosson's public-domain/MIT code, with 2021 matrices: https://bottosson.github.io/posts/oklab/ . Colour names and swatches, vehicle prototypes, and woodland edges are authored for this experiment.

`human-subset.json` selects 33 concepts from the official THINGS-data 66-dimensional embedding, rounds coordinates to six decimals, and includes the original interpretive labels. Attribution: Hebart et al. (2023), *THINGS-data*, eLife 12:e82580, https://doi.org/10.7554/eLife.82580; data https://osf.io/f5rn6/ ; licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No images or participant data are included. Their labels reflect the source researchers' interpretations and are not newly validated in this game.

The CSLB aggregate norms were obtained through the research group's public mirror for local comparison only. The ignored original file includes study-specific participant identifiers; no identifier columns are used or exported. Its redistribution licence has not been established here, so no CSLB-derived game dataset is supplied.

See the findings document's continuation section before integrating a candidate into the main game. For what has been adopted since, see the note at the top.
