// Run: node tests/engine.test.js   (checks the in-browser engine against the bundled vectors)
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const B = require("../web/engine.js");

const D = path.join(__dirname, "..", "web", "data");
const vocab = fs.readFileSync(path.join(D, "vocab.txt"), "utf8").split("\n");
const pools = JSON.parse(fs.readFileSync(path.join(D, "pools.json"), "utf8"));
const puzzles = JSON.parse(fs.readFileSync(path.join(D, "puzzles.json"), "utf8"));
const space = new B.Space(vocab, new Int8Array(fs.readFileSync(path.join(D, "vectors.bin"))), pools.dim);

// Classic analogy: king - man + woman lands on queen.
const r = space.score("king", "queen", [{ word: "man", sign: -1 }, { word: "woman", sign: 1 }]);
assert.strictEqual(r.rank, 1, `king-man+woman: queen rank ${r.rank}`);
assert.strictEqual(r.near[0], "queen");

// explainThrow: the per-word shares add up exactly to the ball's similarity to the jack.
const ex = space.explainThrow("king", "queen", [{ word: "man", sign: -1 }, { word: "woman", sign: 1 }]);
assert(Math.abs(ex.sim - r.sim) < 1e-4, `explainThrow sum ${ex.sim} vs ${r.sim}`);
assert.strictEqual(ex.parts.length, 3);

// Ball vectors are unit length.
const n = Math.hypot(...r.vec);
assert(Math.abs(n - 1) < 1e-5, "ball not normalised");

// Deals are deterministic per seed, well-formed, and beat the start word.
const a = B.deal(space, pools, "daily-2026-09-28");
const b = B.deal(space, pools, "daily-2026-09-28");
assert.deepStrictEqual(a, b);
for (let i = 0; i < 25; i++) {
  const d = B.deal(space, pools, "t" + i);
  assert.strictEqual(new Set(d.hand).size, B.HAND_SIZE);
  // no filler: every tile is linked to the jack or the start word
  for (const w of d.hand) {
    assert(Math.max(space.sim(w, d.start), space.sim(w, d.target)) >= 0.2, `unlinked tile ${w} in ${d.start}->${d.target}`);
  }
  assert(!d.hand.includes(d.start) && !d.hand.includes(d.target));
  const best = space.allThrows(d.start, d.target, d.hand)[0];
  assert(best.sim > space.sim(d.start, d.target) + 0.15, `weak deal ${d.start}->${d.target}`);
}

// All throws: 9 tiles, up to 3 → 9·2 + 36·4 + 84·8 = 834.
assert.strictEqual(space.allThrows(a.start, a.target, a.hand).length, 834);

// The tutorial (web/app.js TUT) promises: boat → plane starts well back, "+ sky" gets closer,
// and "+ sky − water" makes plane the nearest word. Rebuilding the vectors must keep this true.
const tutStart = space.survey(space.row("boat"), "plane", ["boat"], 1).rank;
const tut1 = space.score("boat", "plane", [{ word: "sky", sign: 1 }]);
const tut2 = space.score("boat", "plane", [{ word: "sky", sign: 1 }, { word: "water", sign: -1 }]);
assert(tutStart > 10 && tut1.rank < tutStart && tut2.rank === 1, `tutorial ranks ${tutStart} → ${tut1.rank} → ${tut2.rank}`);
// Where a ball "stopped" never names a near-copy of a thrown word (boat + sky should not land "near boats").
assert(!tut1.near.some((w) => w.startsWith("boat")), `near words ${tut1.near}`);

// Every puzzle is playable with the bundled vocabulary.
const unplayable = puzzles.filter((p) => !space.has(p.start_word) || !space.has(p.target_word));
assert.deepStrictEqual(unplayable.map((p) => p.id), []);

// Every active puzzle is worth playing against these vectors: the jack doesn't start among the
// start word's 8 nearest words, and the best throw the hand allows gets it inside the top 30.
// (Puzzles that fail are marked "retired" in puzzles.json rather than deleted.)
const closer = (x, y) => x.rank < y.rank || (x.rank === y.rank && x.sim > y.sim);
const weak = [];
for (const p of puzzles.filter((q) => !q.retired)) {
  const hand = p.allowed_cards.filter((w) => w !== "WILDCARD" && space.has(w) && w !== p.start_word && w !== p.target_word);
  const r0 = space.survey(space.row(p.start_word), p.target_word, [p.start_word], 1).rank;
  const par = space.allThrows(p.start_word, p.target_word, hand).slice(0, 50)
    .map((t) => ({ ...t, rank: space.score(p.start_word, p.target_word, t.tiles).rank })).reduce((m, t) => (m && !closer(t, m) ? m : t), null);
  if (r0 <= 8 || par.rank > 30) weak.push(`#${p.id} ${p.start_word}→${p.target_word} (start ${r0}, par ${par.rank})`);
}
assert.deepStrictEqual(weak, [], "weak puzzles: retire or fix them");

// Court: the start ball sits at distance 1, angle 0.
const basis = B.courtBasis(space, a.start, a.target, "x");
const s = basis.place(space.row(a.start));
assert(Math.abs(s.dist - 1) < 1e-4 && Math.abs(s.theta) < 1e-4);

for (let i = 0; i < 6; i++) {
  const d = B.deal(space, pools, "sample" + i);
  const best = space.allThrows(d.start, d.target, d.hand)[0];
  const sc = space.score(d.start, d.target, best.tiles);
  console.log(`${d.start} → ${d.target}  [${d.hand.join(", ")}]  par ${best.tiles.map(t => (t.sign > 0 ? "+" : "−") + t.word).join(" ")} = ${best.sim.toFixed(2)} (#${sc.rank}, near ${sc.near[0]})`);
}

// ---------- the common-sense word set (web/data-sense, ConceptNet Numberbatch) ----------
const DS = path.join(__dirname, "..", "web", "data-sense");
const sensePools = JSON.parse(fs.readFileSync(path.join(DS, "pools.json"), "utf8"));
const sense = new B.Space(fs.readFileSync(path.join(DS, "vocab.txt"), "utf8").split("\n"),
  new Int8Array(fs.readFileSync(path.join(DS, "vectors.bin"))), sensePools.dim);
const EXPLAIN = 0.3; // WORD_SETS.sense.explain in web/app.js

// Its tutorial (WORD_SETS.sense.tut): hat → shoe; "+ foot" gets closer; "+ foot − head" makes shoe the nearest word.
const h0 = sense.survey(sense.row("hat"), "shoe", ["hat"], 1).rank;
const h1 = sense.score("hat", "shoe", [{ word: "foot", sign: 1 }]).rank;
const h2 = sense.score("hat", "shoe", [{ word: "foot", sign: 1 }, { word: "head", sign: -1 }]).rank;
assert(h0 > 20 && h1 < h0 && h2 === 1, `sense tutorial ranks ${h0} → ${h1} → ${h2}`);
for (const w of ["hand", "foot", "sock", "head", "walk", "cap"]) assert(sense.has(w), `sense tutorial word ${w}`);

// Deals are deterministic, full, and their strongest throws include one a person could explain.
assert.deepStrictEqual(B.deal(sense, sensePools, "x", { explain: EXPLAIN }), B.deal(sense, sensePools, "x", { explain: EXPLAIN }));
let explained = 0;
for (let i = 0; i < 15; i++) {
  const d = B.deal(sense, sensePools, "s" + i, { explain: EXPLAIN });
  assert.strictEqual(new Set(d.hand).size, B.HAND_SIZE);
  if (sense.allThrows(d.start, d.target, d.hand).slice(0, 12).some((t) => B.explainable(sense, d.start, d.target, t.tiles, EXPLAIN))) explained++;
}
assert(explained >= 14, `explainable sense deals ${explained}/15`);

// Active puzzles meet the same bar with these words (retired ones carry "retired_sense").
const weakSense = [];
for (const p of puzzles.filter((q) => !q.retired_sense)) {
  const hand = p.allowed_cards.filter((w) => w !== "WILDCARD" && sense.has(w) && w !== p.start_word && w !== p.target_word);
  assert(sense.has(p.start_word) && sense.has(p.target_word), `puzzle #${p.id} words missing from the sense set`);
  const r0 = sense.survey(sense.row(p.start_word), p.target_word, [p.start_word], 1).rank;
  const cands = sense.allThrows(p.start_word, p.target_word, hand).slice(0, 50);
  const ok = cands.filter((t) => B.explainable(sense, p.start_word, p.target_word, t.tiles, EXPLAIN));
  const par = (ok.length ? ok : cands).map((t) => ({ ...t, rank: sense.score(p.start_word, p.target_word, t.tiles).rank }))
    .reduce((m, t) => (m && !closer(t, m) ? m : t), null);
  if (r0 <= 8 || par.rank > 30 || !ok.length) weakSense.push(`#${p.id} ${p.start_word}→${p.target_word} (start ${r0}, par ${par.rank})`);
}
assert.deepStrictEqual(weakSense, [], "weak puzzles with common-sense words: mark them retired_sense");

// ---------- the AI tokens map (web/data-tokens, GPT-2's token table; tools/build_token_data.py) ----------
const DT = path.join(__dirname, "..", "web", "data-tokens");
const tokPools = JSON.parse(fs.readFileSync(path.join(DT, "pools.json"), "utf8"));
const tok = new B.Space(fs.readFileSync(path.join(DT, "vocab.txt"), "utf8").split("\n"),
  new Int8Array(fs.readFileSync(path.join(DT, "vectors.bin"))), tokPools.dim);
const T = (w) => "␣" + w; // "␣": GPT-2's token for a word in mid-sentence

// Call the shot pairs must work without ties or repeated words on every map.
assert.strictEqual(B.shots.length % 5, 0);
for (const sp of [sense, space, tok]) {
  const wins = new Set();
  for (const spec of B.shots) {
    const { start, target, balls: [a, b] } = B.shotPair(sp, spec, sp === tok);
    assert.strictEqual(new Set([start, target, ...b.tiles.map(t => t.word)]).size, 4);
    assert.notStrictEqual(a.rank, b.rank, spec.join(" "));
    wins.add(a.rank < b.rank);
    const [, replay] = sp.withoutEach(start, target, b.tiles);
    assert.strictEqual(replay.rank, a.rank);
    assert.strictEqual(replay.sim, a.sim);
  }
  assert.strictEqual(wins.size, 2);
}

// These examples go in opposite directions on rank and similarity.
const paint = [{ word: "red", sign: 1 }];
const orange = sense.score("yellow", "orange", paint);
const [plain] = sense.withoutEach("yellow", "orange", paint);
assert(orange.rank > plain.rank && orange.sim > plain.sim);
const hat = [{ word: "foot", sign: 1 }, { word: "head", sign: -1 }];
const shoe = sense.score("hat", "shoe", hat);
const [, foot] = sense.withoutEach("hat", "shoe", hat);
assert(shoe.rank < foot.rank && shoe.sim < foot.sim);
assert.strictEqual(shoe.leaders[0], "shoe");
assert.deepStrictEqual(B.roundResult(100, 10, 1), { progress: .5, stars: 1 });
assert.deepStrictEqual(B.roundResult(100, 101, 5), { progress: 0, stars: 0 });
assert.deepStrictEqual(B.roundResult(100, 2, 5), { progress: 1, stars: 3 });
for (const par of [1, 3, null]) assert.strictEqual(B.roundResult(1, 2, par).progress, null);

// The classic analogy still works on a language model's first layer.
assert.strictEqual(tok.score(T("king"), T("queen"), [{ word: T("man"), sign: -1 }, { word: T("woman"), sign: 1 }]).rank, 1);
// Its tutorial (WORD_SETS.tokens.tut): farmer → fisherman; "+ fish" closer; "+ fish − farm" 1st.
const f0 = tok.survey(tok.row(T("farmer")), T("fisherman"), [T("farmer")], 1).rank;
const f1 = tok.score(T("farmer"), T("fisherman"), [{ word: T("fish"), sign: 1 }]).rank;
const f2 = tok.score(T("farmer"), T("fisherman"), [{ word: T("fish"), sign: 1 }, { word: T("farm"), sign: -1 }]).rank;
assert(f0 > 20 && f1 < f0 && f2 === 1, `token tutorial ranks ${f0} → ${f1} → ${f2}`);
// The guide computes its displays live. Its spoken examples must still match them.
assert.deepStrictEqual([tut1.near[0], tut1.rank], ["ship", 7]);
assert.deepStrictEqual([sense.score("hat", "shoe", [{ word: "foot", sign: 1 }]).near[0], h1], ["toe", 5]);
assert.deepStrictEqual([tok.score(T("farmer"), T("fisherman"), [{ word: T("fish"), sign: 1 }]).near[0], f1], [T("fisherman"), 3]);
// Slide 1 says spelling doesn't matter: the first pair is far closer than the lookalikes (WORD_SETS[..].tut.close).
for (const [sp, w, near, lookalike] of [[sense, "shoe", "boot", "shove"], [space, "plane", "jet", "plan"]]) {
  const rank = (x) => sp.survey(sp.row(w), x, [w], 1).rank;
  assert(rank(near) <= 10 && rank(lookalike) > 1000, `${w}: ${near} #${rank(near)}, ${lookalike} #${rank(lookalike)}`);
}
// The map tip makes the same claim on every map.
for (const [sp, k] of [[sense, (w) => w], [space, (w) => w], [tok, T]]) assert(sp.sim(k("shoe"), k("boot")) > sp.sim(k("shoe"), k("shove")));
// Practice hints (add one tile, subtract another) always help on a sample of deals.
for (const [sp, pl, explain] of [[sense, sensePools, EXPLAIN], [space, pools, 0], [tok, tokPools, EXPLAIN]]) {
  for (let i = 0; i < 12; i++) {
    const d = B.deal(sp, pl, "hint" + i, { explain }), { add, sub } = B.hint(sp, d.start, d.target, d.hand);
    const before = sp.survey(sp.row(d.start), d.target, [d.start], 1).rank;
    const after = sp.score(d.start, d.target, [{ word: add, sign: 1 }, { word: sub, sign: -1 }]).rank;
    assert(after < before, `hint ${d.start} + ${add} − ${sub} → ${d.target}: ${before} → ${after}`);
    // Its wording: each tile really does sit closer to the word the hint names.
    assert(sp.sim(add, d.target) > sp.sim(add, d.start) && sp.sim(sub, d.start) > sp.sim(sub, d.target));
  }
}
for (const key of ["sense", "text", "tokens", "maps", "round", "compass"]) {
  const clips = ["round", "compass"].includes(key) ? [key] : [1, 2, 3, 4].map(n => key + "-" + n);
  for (const clip of clips) assert(fs.statSync(path.join(D, "../guide", clip + ".mp3")).size > 0);
}
for (const w of ["boat", "fish", "tractor", "farm", "net", "field"]) assert(tok.has(T(w)), `token tutorial word ${w}`);
// Where a ball lands never names a case or spacing copy of a thrown token ("Fish" after "␣fish").
assert(!tok.score(T("farmer"), T("fisherman"), [{ word: T("fish"), sign: 1 }]).near.some((w) => w !== T("fisherman") && B.related(w, T("fish"))));

assert.deepStrictEqual(B.deal(tok, tokPools, "x", { explain: EXPLAIN }), B.deal(tok, tokPools, "x", { explain: EXPLAIN }));
let tokExplained = 0;
for (let i = 0; i < 15; i++) {
  const d = B.deal(tok, tokPools, "k" + i, { explain: EXPLAIN });
  assert.strictEqual(new Set(d.hand).size, B.HAND_SIZE);
  if (tok.allThrows(d.start, d.target, d.hand).slice(0, 12).some((t) => B.explainable(tok, d.start, d.target, t.tiles, EXPLAIN))) tokExplained++;
  // Two tiles are pieces of words (no space in front), linked to the jack.
  const pieces = d.hand.filter((w) => !w.startsWith(T("")));
  assert.strictEqual(pieces.length, 2, `token hand ${d.hand}`);
  for (const w of pieces) assert(tokPools.pieces.includes(w) && tok.sim(w, d.target) > 0.1, `piece ${w} for ${d.target}`);
}
assert(tokExplained >= 14, `explainable token deals ${tokExplained}/15`);

// Puzzles on the token map use each word's mid-sentence token; weak ones carry "retired_tokens".
const weakTok = [];
for (const p of puzzles.filter((q) => !q.retired_tokens)) {
  const s0 = T(p.start_word), j = T(p.target_word);
  assert(tok.has(s0) && tok.has(j), `puzzle #${p.id} words missing from the token map`);
  const hand = p.allowed_cards.filter((w) => w !== "WILDCARD").map(T).filter((w) => tok.has(w) && w !== s0 && w !== j);
  const r0 = tok.survey(tok.row(s0), j, [s0], 1).rank;
  const cands = tok.allThrows(s0, j, hand).slice(0, 50);
  const ok = cands.filter((t) => B.explainable(tok, s0, j, t.tiles, EXPLAIN));
  const par = (ok.length ? ok : cands).map((t) => ({ ...t, rank: tok.score(s0, j, t.tiles).rank }))
    .reduce((m, t) => (m && !closer(t, m) ? m : t), null);
  if (r0 <= 8 || par.rank > 30 || !ok.length) weakTok.push(`#${p.id} ${p.start_word}→${p.target_word} (start ${r0}, par ${par.rank})`);
}
assert.deepStrictEqual(weakTok, [], "weak puzzles on the token map: mark them retired_tokens");

// Token puzzles (web/data-tokens/puzzles.json): every word is a token on the map, the jack starts well
// back, the best throw reaches the top 10, and each lesson's claim about its "trap" tile holds.
const tokPuzzles = JSON.parse(fs.readFileSync(path.join(DT, "puzzles.json"), "utf8"));
assert(tokPuzzles.length >= 10);
for (const p of tokPuzzles) {
  const s0 = p.start_word, j = p.target_word;
  for (const w of [s0, j, ...p.allowed_cards]) assert(tok.has(w), `token puzzle ${p.id}: ${w} isn't on the token map`);
  const hand = p.allowed_cards.filter((w) => w !== s0 && w !== j && tok.sim(w, j) <= 0.85);
  assert.strictEqual(hand.length, p.allowed_cards.length, `token puzzle ${p.id}: a tile is too close to the jack`);
  const r0 = tok.survey(tok.row(s0), j, [s0], 1).rank;
  const par = tok.allThrows(s0, j, hand).slice(0, 50).map((t) => ({ ...t, rank: tok.score(s0, j, t.tiles).rank }))
    .reduce((m, t) => (m && !closer(t, m) ? m : t), null);
  assert(r0 > 8 && par.rank <= 10, `token puzzle ${p.id} ${s0}→${j}: start ${r0}, par ${par.rank}`);
  const trap = tok.score(s0, j, [{ word: p.check.trap, sign: 1 }]).rank;
  if (p.check.trap_rank_max) assert(trap <= p.check.trap_rank_max, `token puzzle ${p.id}: + ${p.check.trap} reaches ${trap}`);
  if (p.check.trap_rank_min) assert(trap >= p.check.trap_rank_min, `token puzzle ${p.id}: + ${p.check.trap} reaches ${trap}`);
}

// ---------- cat and mouse (web/chase/terrains.json; Terrain in engine.js) ----------
const terrainDefs = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "web", "chase", "terrains.json"), "utf8"));
const spaces = { text: space, sense };
assert(terrainDefs.some((def) => !def.hidden), "at least one terrain is offered");
for (const def of terrainDefs) {
  const sp = spaces[def.map];
  assert(sp, `terrain ${def.id}: unknown map ${def.map}`);
  const missing = def.words.filter((w) => !sp.has(w));
  assert.deepStrictEqual(missing, [], `terrain ${def.id}: words not on the ${def.map} map`);
  const T = new B.Terrain(sp, def.words, { catchK: def.catchK, trapK: def.trapK, cards: def.cards, cardWeight: def.cardWeight });
  assert(T.words.length >= 100, `terrain ${def.id} has ${T.words.length} words`);
  // The intro's worked examples land somewhere (they're the only place the game shows where a card leads).
  if (Array.isArray(def.examples)) for (const [from, card, sign = 1] of def.examples) assert(T.hop(from, card, sign), `example ${from}, ${card}`);
  // Cards, when a terrain has its own, are describing and doing words that are on the map
  // (tools/chase_cards.txt via tools/build_terrains.py).
  if (def.cards) {
    assert(T.cards.length === def.cards.length && T.cards.length >= 200, `terrain ${def.id}: ${T.cards.length} cards`);
    assert.strictEqual(T.hop("car", "fly", 1), "airplane", "car + fly");
    assert.strictEqual(T.hop("kitchen", "cold", 1), "freezer", "kitchen + cold");
  }
  // Deals are deterministic; traps start out of the cat's reach of the start word.
  assert.deepStrictEqual(T.deal("x"), T.deal("x"));
  const d = T.deal("y", { shared: 14, hand: 0 });
  for (const t of d.traps) assert(T.rank(d.start, t) > T.catchK * 3, `trap ${t} too close to ${d.start}`);
  assert(!T.moves(d.start, [d.start]).length, "playing the word you stand on goes nowhere");
  // The deck holds the rest of the cards, to refill the shared row as cards are used.
  const cardCount = T.cards ? T.cards.filter((c) => c !== d.start && !d.traps.includes(c)).length : T.words.length - 1 - d.traps.length;
  assert.strictEqual(d.shared.length + d.deck.length, cardCount);
  if (T.cards) assert(d.shared.every((c) => T.cards.includes(c)), "the row is dealt from the cards");
  // A multi-card move, card by card, ends where the whole move lands.
  const tri = d.shared.slice(0, 3).map((word, i) => ({ word, sign: i === 1 ? -1 : 1 }));
  assert.strictEqual(T.steps(d.start, tri).at(-1), T.hopTiles(d.start, tri));
  assert(T.moves(d.start, d.shared, false, true).every((m) => m.tiles.every((t) => t.sign > 0)), "add-only moves");
  // A hop lands on another terrain word, never one this player has visited.
  const to = T.hop(d.start, d.shared[0], 1);
  assert(T.words.includes(to) && to !== d.start && to !== d.shared[0]);
  assert.notStrictEqual(T.hop(d.start, d.shared[0], 1, [to]), to, "visited words are skipped");
  assert(T.botShouldPass(d.start, to, [], d.traps), "with no useful cards the bot cat passes");
  // A pounce combines two cards in one hop.
  const two = T.moves(d.start, d.shared.slice(0, 3), true).filter((x) => x.tiles.length === 2);
  assert.strictEqual(two.length, 3 * 4, "three cards make three pairs, each with four sign choices");
  if (def.hidden) continue;
  // Bot against bot, playing a round as app.js does (CHASE there): the chase is neither hopeless
  // nor a walkover. The bot cat picks among its 5 best moves, the bot mouse among its 3 best.
  let caught = 0, passes = 0;
  const games = 10;
  for (let g = 0; g < games; g++) {
    const R = B.rng("chase" + g), dd = T.deal("chase" + g, { shared: 14, hand: 0 }), used = new Set();
    let row = dd.shared.slice(), deck = dd.deck.slice(), catMoves = 0, pouncesUsed = 0;
    const pos = { mouse: dd.start, cat: dd.start }, trail = { mouse: [dd.start], cat: [dd.start] };
    const play = (role, m) => {
      m.tiles.forEach((t) => used.add(t.word));
      row = row.filter((c) => !used.has(c));
      while (row.length < 14 && deck.length) { const c = deck.shift(); if (!used.has(c)) row.push(c); }
      pos[role] = m.to; trail[role].push(m.to);
    };
    play("mouse", T.botGetaway(pos.mouse, pos.cat, row, R, trail.mouse));
    let over = false;
    while (!over && catMoves < 12) {
      if (T.botShouldPass(pos.cat, pos.mouse, row, dd.traps, trail.cat)) { // stay put, a fresh row, a move used
        deck.push(...row); row = []; play("cat", { tiles: [], to: pos.cat }); trail.cat.pop(); catMoves++; passes++;
      } else {
        const pounce = Math.floor((catMoves + 1) / 5) - pouncesUsed > 0;
        const c = T.botMove("cat", pos.cat, pos.mouse, row, dd.traps, R, 5, pounce, false, trail.cat);
        if (!c) break;
        if (c.tiles.length > 1) pouncesUsed++;
        play("cat", c); catMoves++;
        if (T.trapped(pos.cat, dd.traps)) break;
        if (T.caught(pos.cat, pos.mouse)) { caught++; break; }
      }
      const m = T.botMove("mouse", pos.mouse, pos.cat, row, dd.traps, R, 3, false, false, trail.mouse);
      if (!m) break;
      play("mouse", m);
      if (T.caught(pos.cat, pos.mouse)) { caught++; over = true; }
    }
  }
  console.log(`chase ${def.id}: bot cat caught ${caught}/${games} (passed ${passes} times)`);
  assert(caught >= 2 && caught <= 9, `terrain ${def.id}: bot cat caught ${caught}/${games}`);
}

console.log("engine ok");
