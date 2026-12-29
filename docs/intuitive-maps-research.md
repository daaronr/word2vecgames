# More intuitive maps for Word Bocce

> **Status, 29 December 2026.** This is the October research note, kept as written. Since then the
> woodland graph has shipped as [Woodland Routes](https://wordbocce.davidreinstein.org/woodland/), and
> the Playground uses the same colour distance (Oklab) to compare swatches. Colour bocce and the
> vehicle workshop were chosen next, as separate pages. Statements below that the game is unchanged,
> or that nothing has been adopted, describe 4 October.

Research and local experiments, 4 October 2026. The existing game has not been changed, committed, pushed, or deployed by this work.

## Recommendation

Test **perceptual colour bocce** and an **explicit-property transport workshop** first. Both replace hidden whole-word associations with a small set of understandable changes. A **typed woodland graph** is the strongest alternative for a future Cat and Mouse redesign: move along named relationships and measure closeness by graph steps.

Changing the word set alone is unlikely to solve the central problem. The useful change is to make the operation mean something specific: lighten a colour; replace road travel with water travel; follow “eats” or “lives in.” This gives a player a reason for the result and a rule to carry into the next round.

Local playable comparisons live in `experiments/intuitive-maps/`. There are nine colour boards, six vehicle boards, six graph-route boards, and a small explorer of real human-derived THINGS coordinates. The graph prototype is a route puzzle, not a rebuilt chase mode. These demonstrate the mechanics; their enjoyment and learning curves have not been measured with people.

## What goes wrong in the current game

The live public scripts were downloaded and inspected. Its vector arithmetic and scoring match this checkout. All three live vector files and vocabulary files matched the local SHA-256 hashes. The live token pool has additional word pieces, and the live engine/UI include Cat and Mouse, which this checkout lacks. Those live changes were inspected without importing them into production source.

1. **Position and displacement are being conflated.** A noun vector says where a word sits, not which property to change. Adding “white” adds its entire representation. Subtracting “adult” also subtracts everything associated with “adult.” A replacement such as `cat − adult + young` can still have a good rank while becoming less similar to “kitten”; either metric needs to be understood on its own terms.
2. **Relatedness is not a geometric property.** “Black” and “white” share language contexts despite being far apart in lightness. “Navy,” “cream,” “lime,” and “silver” have other senses. Selecting them into a colour-only court does not change their existing vectors.
3. **Normalization couples the effects.** For start vector `s`, tile `w`, and target `t`, the added-word cosine is `(s·t + w·t) / sqrt(2 + 2 s·w)` for unit inputs. A tile being related to the target is therefore insufficient to guarantee improvement. The existing `explainable()` check imposes a relatedness threshold; it does not establish a semantic rule for the combined throw.
4. **Rank depends on competing words.** Similarity can improve while rank worsens. Rank also excludes the start and thrown words. A tiny difference between plausible throws can change the winning rank without supplying a useful human distinction.
5. **Cat and Mouse introduces snapping and exclusions.** The live `Terrain.hopTiles` snaps the vector result to the nearest eligible terrain word. It excludes the current word, played cards, visited words, and spelling-related forms. Familiar neighbours can consequently disappear from the candidate set. The result is then a new starting word for the next hop; the previous continuous vector is lost.
6. **The drawn map is incomplete.** The normal court combines rank-based radius with projected angle; the chase terrain uses two PCA components. Neither is a full semantic map on which all moves obey familiar two-dimensional geometry.

The analogy literature supports caution about interpreting vector arithmetic as reasoning: offset evaluation can be confounded by neighbourhood structure, and different relations need different geometry. It does not establish that all useful word analogies fail. [Linzen, 2016](https://aclanthology.org/W16-2503/); [Rogers, Drozd and Li, 2017](https://aclanthology.org/S17-1017/).

## What I tested

`probes.json` fixed 36 simple similarity comparisons and 36 intended moves across six domains before inspecting their results. These are author-authored diagnostics, not collected human labels, a random sample, or an independent test set. Some moves intentionally use approximate analogies; their stated assumptions remain in the file. Missing words are reported rather than replaced or counted as failures.

For each move the script records cosine before/after, full-vocabulary rank, domain-restricted rank, and both starting ranks. It reproduces the game's exclusion of input words. All 89 available move scores across Numberbatch, GloVe, and the token map were checked against the actual JavaScript engine: ranks matched and cosine differences were below `1e-5`.

Numberbatch results:

| Domain | Expected similarity comparisons passed | Intended moves improved full rank | Target finished rank 1, full vocabulary | Target finished rank 1, restricted domain | Target already rank 1, restricted domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colour | 1/6 | 4/6 | 0/6 | 1/6 | 0/6 |
| Animals | 6/6 | 2/4 | 2/4 | 4/4 | 4/4 |
| Food | 6/6 | 3/6 | 0/6 | 4/6 | 4/6 |
| Instruments | 4/4 | 1/5 | 1/5 | 2/5 | 4/5 |
| Materials | 6/6 | 5/6 | 0/6 | 2/6 | 1/6 |
| Transport | 5/5 | 5/5 | 0/5 | 5/5 | 1/5 |

Each restricted vocabulary is the union of that domain's probe words, including the cards. It is a small diagnostic court, not a production-ready domain. Its starting rank is essential: the animal target was already rank 1 in all four available examples. Their apparent restricted-domain success supplies no evidence of useful movement.

Concrete examples from the verified common-sense bundle:

- “Blue” is closer to “orange” (0.547) than to “navy” (0.348). “White” is closer to “black” (0.731) than to “cream” (0.267). Those are useful language associations and poor colour coordinates.
- `yellow + red → orange`: cosine rises from 0.605 to 0.621, while the target falls from rank 8 to 13. “Blue” is the nearest eligible word.
- `red + white → pink`: pink improves only from rank 7 to 6. “Blue” is again the nearest eligible word.
- `trumpet − valve + slide → trombone`: trombone remains rank 2; “slides” wins. A physical mechanism becomes a generic verb/noun association.
- `cat − adult + young → kitten`: rank improves from 2 to 1 despite cosine falling from 0.849 to 0.578. This is a successful rank move; a falling cosine alone should not be called a failure.
- Transport is the best existing-map candidate in this small test: all five available moves improve full rank, and restricting the output set makes all five targets rank 1. Larger, genuinely challenging courts would still need testing.

Across available probes, Numberbatch improved full rank in 20/32 moves; GloVe in 12/34; the token map in 11/23. Different coverage prevents treating these as a clean model ranking. The current common-sense choice has useful strengths, but they do not provide consistent property algebra.

Full results and input hashes: `experiments/intuitive-maps/results/diagnostics.json` and `sources/manifest.json`.

## Candidate combinations

### 1. Colours and visual properties: explicit perceptual coordinates

**Best initial replacement for bocce.** Represent a swatch by Oklab lightness `L`, green–red `a`, and blue–yellow `b`. A tile is a displacement such as “lighter,” “slightly rosier,” or “lighter + bluer.” Add it, or reverse it with subtraction. Score direct three-dimensional distance to the target.

The prototype keeps the ball continuous, rejects colours outside sRGB instead of silently clipping them, and searches every legal combination for par. Rose → pale pink has an intelligible three-card throw: add lightness twice, reduce the rosy component once. The browser trial reduced distance × 100 from 15.21 to 1.19.

The same six colour-neighbour probes pass **6/6** when the words denote explicit named swatches and closeness is Oklab distance, compared with **1/6** for Numberbatch. This is an improvement on the declared physical examples, not independent human validation: most swatches use standard CSS definitions, and cream is an authored pale-yellow swatch. `results/colour-word-check.json` keeps the definitions and results.

I also tried keeping colour nouns and averaging their Oklab positions. Five of six mixtures had the intended target as the nearest eligible colour name, but **three of those six averages fell outside sRGB**, and maroon + white was nearer gray than the chosen pink. Those are not six legal wins. Muted palettes and explicit property moves avoid that trap. If colour-noun tiles are essential, a declared pull-toward-swatch or colour-pair displacement is a further candidate; it needs its own gamut and naming checks.

The scientific choice matters: perceptual interpolation and physical light mixing are different operations. W3C recommends linear-light spaces for combining coloured lights and Oklab for perceptually even interpolation. The prototype uses the latter and does not claim to simulate paint mixing. [W3C CSS Color 4](https://www.w3.org/TR/css-color-4/#color-interpolation); [Ottosson's Oklab definition and conversion code](https://bottosson.github.io/posts/oklab/).

**Why it could be interesting:** compound cards create trade-offs; small and large steps make overshooting legible; restricted hands require combining imperfect directions. Scores can explain which axis improved or worsened. Names should accompany swatches because colour names describe broad, culturally variable regions. The xkcd survey provides possible naming data, rather than physical colour algebra. [Original colour survey](https://blog.xkcd.com/2010/05/03/color-survey-results/).

**Limits:** a colour-coordinate game changes the flavour of Word Bocce. Preview currently makes it an open planning puzzle. Colour discrimination varies. Three coordinates do not capture gloss, transparency, texture, or illumination; those require additional declared properties. The small authored palette is not a validated universal colour lexicon.

Shapes are another strong explicit-coordinate domain: width, height, corner radius, symmetry, or number of sides. Show the shape, use actual geometry, and make the card's change explicit. Do not expect the word vector for “round” to perform geometric rounding.

### 2. Transport and instruments: factored properties and replacement algebra

**Best way to preserve a word-and-analogy puzzle.** Represent a vehicle with declared properties: travel medium, power, body, and purpose. A card replaces one property or a visible bundle. `rowboat + wings + engine + passenger cabin → airliner` is a change to an explicit description; it does not add every association attached to those words.

In categorical coordinates the replacement can be written `x − e_old + e_new`, conditional on the current property. Independent edits commute; two edits of the same property follow the displayed order. Distance is the number of mismatched properties. Keep hybrid intermediate descriptions rather than forcing them to become a word prematurely.

All six local vehicle boards have exact solutions within three cards. Bundles make order matter: a hull or sail opens the body; a cabin closes it. Each card's displayed effects are its complete effects.

**Why it could be interesting:** several plausible actions compete for three slots; a convenient bundle can undo an earlier improvement; longer puzzles can use different costs or prerequisites. Generalize the same design to instrument excitation, pitch control, resonator, and register. “Replace valve control with a slide” then has a declared meaning. Physical instruments are much more suitable than music genres, whose relations are culturally contextual.

**Limits:** the current vehicle prototypes deliberately simplify engineering. A future ontology needs consistent handling of hybrids, exceptions, and several names sharing a feature profile. If every single-property correction is available and free, the puzzle becomes trivial. Restricted hands and understandable multi-property trade-offs supply difficulty; hidden nuisance dimensions should not.

### 3. Woodland, habitats, food processes: a graph with typed edges

**Best replacement for opaque chase hops.** Words are nodes; moves traverse displayed relationships. A card might follow “eats,” “lives in,” “made from,” or a recipe transformation. Inverse traversal is explicitly named. Use shortest-path distance in the actual playable graph, with consistent treatment of blocked edges.

The local woodland prototype has 25 nodes and 32 hand-authored connections visible in the code. One verified shortest route is `acorn → oak → woodland → owl → egg → duck → pond`, with a readable relationship for every step. These are common possibilities, not universally quantified biological claims.

ConceptNet exposes separate relations rather than just its blended embeddings; WordNet provides senses and semantic relations. They are sources for a bounded graph, not guarantees that arbitrary edges form a fair board. [ConceptNet relations](https://github.com/commonsense/conceptnet5/wiki/Relations); [WordNet relation documentation](https://wordnet.princeton.edu/documentation/wninput5wn).

**Why it could be interesting:** chase becomes route prediction and blocking; bridges and loops are visible; trap placement and limited relationship cards can support strategy. A shared habitat card can have several legal destinations, chosen by the player. Recipe graphs support directed sequences and prerequisites rather than pretending that subtraction reverses cooking.

**Limits:** generic “thing” or “animal” hubs flatten distance; very broad association edges recreate the original arbitrariness. Restrict relationship types and audit shortest routes. A graph can be logical yet boring if it is mostly a tree or if the cat always follows an obvious shortest path. The prototype verifies route mechanics only; chase balance remains to be designed.

### 4. Objects and materials: human-derived representations

THINGS/SPoSE is a serious alternative to text-trained object vectors: the official 66-dimensional embedding covers 1,854 concepts and was learned from millions of human similarity judgments. Dimensions carry interpretable labels, although those labels are interpretations of learned structure. The local explorer uses the native, unnormalized dot-product similarity and an attributed 33-object subset. [Official THINGS datasets](https://things-initiative.org/); [THINGS-data paper](https://doi.org/10.7554/eLife.82580).

CSLB's 638 concept norms record properties people produced, such as parts, functions, and perceptual features. Production frequency is salience in that task, not the probability a property is true; an unreported property need not be absent. Use the norms to seed a reviewed ontology, not to silently infer facts. [Devereux et al., CSLB norms](https://link.springer.com/article/10.3758/s13428-013-0420-4).

On the simple available triplets, THINGS and CSLB both agreed with the authored labels. However, on the 14 comparisons each shared with Numberbatch, **both models scored 14/14**. This experiment therefore does not demonstrate their superiority. Adjective/card coverage is also limited. Neither was trained to make unrestricted object addition work; native SPoSE similarity is not cosine, so plugging it unchanged into `Space` would alter its intended metric.

For textures and materials specifically, **STUFF** is especially relevant: 200 material classes, 600 images, roughly 1.87 million similarity judgments, and 36 learned dimensions. Its reported held-out similarity prediction is near the human noise ceiling. This is promising for hard/soft, smooth/rough, fabric/metal/wood comparisons. I inspected the primary research description but did not download or benchmark STUFF here. Its algebra and playability remain untested. [Schmidt et al., 2025](https://doi.org/10.1073/pnas.2417202122); [research group's description](https://hebartlab.com/).

### Alternatives I would postpone

- **A newer general embedding, sentence encoder, or CLIP map:** contextual descriptions can reduce polysemy and may improve neighbourhoods. They do not by themselves give addition/subtraction a consistent operation. Their score on retrieval is not evidence of intuitive game algebra.
- **TransE or another knowledge-graph embedding:** learning a relation-specific translation is more appropriate than adding an entity vector, but an approximate prediction is still less transparent than an actual named edge. Prototype the typed graph first. [Original TransE paper](https://proceedings.neurips.cc/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html).
- **Hyperbolic/taxonomic embeddings:** potentially useful for hierarchies, with no established advantage for arbitrary signed throws. Retain actual paths when hierarchy is the game.
- **Word-association graphs:** useful if the intended skill is anticipating common associations. Association and similarity are different targets; this also would not establish logical transformations. SWOW's current official licence is CC BY-NC-ND 3.0, requiring a separate review before distributing an adapted game dataset. [SWOW research releases](https://smallworldofwords.org/en/project/research); [SimLex distinction](https://aclanthology.org/J15-4004/).
- **LLM-written explanations for unrestricted moves:** a plausible story could conceal an arbitrary optimum. Explanations should follow the actual operation, rather than retroactively justify it.

## Scoring and learning design

Choose the metric after choosing what the map is meant to represent. Perceptual coordinates need direct distance; factored categories need declared feature costs; typed graphs need actual path distance. Retain embedding rank only in modes whose purpose is exploring embedding quirks.

Do not require an exact, unique optimum when nearby alternatives are indistinguishable to a player. Use a close-enough band, explain material trade-offs, and credit a reasonable approach. In particular, “third best by a tiny model margin” is not a useful lesson. Explicit coordinate maps allow such a margin to be stated in meaningful units.

The new modes should preserve the appealing parts of Word Bocce: a small hand, constrained combinations, several attempts, and a target you can understand. Avoid solving the frustration by making every obvious move trivially win. The current colour preview and vehicle property table make the prototypes easy to inspect; a later prediction test should hide previews while keeping rules and learning feedback available.

My rough judgment is a **70–85% chance** that a carefully presented colour/transport version feels noticeably more predictable after five practice rounds, and a **55–70% chance** that a small general-audience group prefers one of them to the current default after ten rounds. These are subjective design estimates with a weak empirical basis, informed by the explicit rules and these small tests, not measured player probabilities. Clearer rules alone do not guarantee lasting interest.

## What is verified, and what remains uncertain

Verified mechanically: 6,283 in-gamut colour throws across nine boards; all six feature puzzles exactly solvable; every pair in the 25-node graph connected, symmetric, and changed in distance by at most one step per edge. Browser trials exercised a successful colour throw, an exact three-card vehicle transformation, a complete shortest graph route, and the human-map comparison. A 390 px layout had no horizontal overflow in the colour game or human explorer. The rendered human contribution bars passed a 2% length-ratio tolerance on desktop and mobile. Existing engine and tokenizer checks passed.

Not verified: representative human intuition, improvements after practice, sustained fun, colour accessibility across players, a balanced chase game, larger domain decks, or STUFF arithmetic. The small probes were selected by an assistant and include approximate intended transformations. Human similarity studies validate similarity tasks, not these games.

A useful adoption test would use 8–12 people, counterbalanced mode order, five practice rounds and ten scored rounds per candidate. Ask players to predict whether a move gets closer before showing the result, explain a good move and an attractive alternative, and say which game they want to continue. Record sign-prediction accuracy, unexplained bad surprises, choice quality relative to par, enjoyment, and desire for another round. Treat that as a pilot, not a precise population estimate. No invitations, messages, or testing with other people have been initiated.

## Continuation

- **What this is:** researched alternatives plus local playable prototypes of interpretable game mechanics.
- **Where to edit:** `experiments/intuitive-maps/maps.js` for maps/rules; `lab.js` and `lab.css` for presentation; this document for findings. `probes.json` records the fixed diagnostic cases.
- **Current result:** saved locally in this repository. The production game and all three bundles are unchanged. The lab can run independently on a loopback HTTP server; it is outside `web/` and is not included in the existing game deployment.
- **Where decisions live:** this document and the experiment README. No production-mode adoption has been agreed.
- **Verification for the next change:** run `node experiments/intuitive-maps/verify.js`, repeat the documented diagnostic scripts for data changes, then reload and play the affected local mode. Check any prospective data licence before publishing it.
- **Next decision:** whether a colour or explicit-property version deserves a small player trial. This is a recommendation, not an accepted deployment or process change.
