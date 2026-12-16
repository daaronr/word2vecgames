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
assert.equal(flight.physical.winner, "owl");
assert.deepEqual(flight.text, full.text);
assert.equal(P.compare(tables, "animals", ["bat", "cat", "dog"]).physical.winner, null);
const blue = P.compare(tables, "colours", ["blue", "navy", "yellow"]);
assert.deepEqual(Object.values(blue).map(r => r.winner), ["navy", "yellow", "yellow", "yellow"]);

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
