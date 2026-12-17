// Run from the repository root with node tests/playground.test.js
const assert = require("node:assert/strict");
const P = require("../web/playground");
const tables = require("../web/playground-scores.json");
const generate = require("../tools/playground_scores");

// No missing words, stale scores or accidental casing differences on the token map.
assert.deepEqual(tables, generate());
assert.equal(P.keyOf("tokens", "London"), "␣London");
assert.equal(P.keyOf("text", "London"), "london");
assert.deepEqual(P.keys("cities"), ["text", "tokens"]);
assert(Math.abs(P.lab("#ffffff")[0] - 1) < 1e-6);
assert.deepEqual(P.lab("#000000"), [0, 0, 0]);
assert(Math.abs(P.lab("#ff0000")[0] - .62796) < .0001);
assert(Math.abs(P.distance("cities", "London", "Paris") - 342) < 3);
assert(Math.abs(P.distance("cities", "London", "Sydney") - 17000) < 50);
assert.equal(P.distance("animals", "bat", "cat"), 1);
assert.equal(P.distance("animals", "bat", "owl"), 3);
const bat = ["bat", "owl", "cat"];
const flight = P.compare(tables, "animals", bat, [false, false, true, false]);
const full = P.compare(tables, "animals", bat);
assert.equal(full.physical.winner, "cat");
// The narrated comparison names the winner on every row.
assert.deepEqual([full.sense.winner, full.text.winner, full.tokens.winner], ["owl", "cat", "cat"]);
assert.equal(flight.physical.winner, "owl");
assert.deepEqual(flight.text, full.text);
assert.equal(P.compare(tables, "animals", ["bat", "cat", "dog"]).physical.winner, null);
const blue = P.compare(tables, "colours", ["blue", "navy", "yellow"]);
assert.deepEqual(Object.values(blue).map(r => r.winner), ["navy", "yellow", "yellow", "yellow"]);

// Keep the guided experiments in sync with the descriptions in Free play.
function lesson(theme, changed) {
  const { names, enabled } = P.example(theme, changed);
  assert.equal(new Set(names).size, 3);
  return P.compare(tables, theme, names, enabled);
}
assert.deepEqual(lesson("animals", false), full);
assert.deepEqual(lesson("animals", true), flight);
assert.deepEqual(lesson("colours", false), blue);
const purple = lesson("colours", true);
assert.equal(purple.sense.winner, "purple");
assert.equal(purple.text.winner, "purple");
assert.equal(purple.tokens.winner, "yellow");
for (const k of ["sense", "text", "tokens"]) {
  const [x, y] = purple[k].values;
  assert(Math.abs(x - y) < .03);
}
const venice = lesson("cities", false), paris = lesson("cities", true);
assert(paris.physical.values[0] < venice.physical.values[0]);
for (const k of P.keys("cities")) {
  assert.equal(paris[k].winner, "Sydney");
  assert.equal(venice[k].winner, "Sydney");
  assert(paris[k].values[0] > venice[k].values[0]);
}

for (const [theme, items] of Object.entries(P.themes)) {
  const names = Object.keys(items);
  const deck = P.decks[theme];
  assert.equal(deck.length, 10);
  const unique = new Set();
  let flips = 0;
  for (const [spec, key, tip] of deck) {
    const words = spec.split(" ");
    assert.equal(new Set(words).size, 3);
    assert(words.every(w => names.includes(w)) && tip);
    unique.add(words[0] + ":" + words.slice(1).sort().join(","));
    const result = P.compare(tables, theme, words);
    assert(result.physical.winner && result[key].winner);
    if (result.physical.winner !== result[key].winner) flips++;
  }
  assert.equal(unique.size, deck.length);
  assert.equal(flips, deck.length / 2);
  for (const jack of names) {
    const nearest = P.nearest(tables, theme, jack);
    for (const [map, winners] of Object.entries(nearest)) {
      assert(winners.length && !winners.includes(jack));
      for (const w of names.filter(w => w !== jack && w !== winners[0])) {
        const result = P.compare(tables, theme, [jack, winners[0], w])[map];
        assert.equal(result.winner, winners.includes(w) ? null : winners[0]);
      }
    }
  }
  console.log(theme, names.length, "names,", unique.size, "pairs,", flips, "reversals");
}
