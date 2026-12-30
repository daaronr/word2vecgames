/* Colour Bocce and Vehicle Workshop: every deal is fair, repeatable and scored as described. */
const assert = require("node:assert/strict");
const M = require("../web/mini/mini"), C = require("../web/colours/colours"), V = require("../web/workshop/vehicles");
const close = (a, b, tol = 1e-6) => assert(Math.abs(a - b) < tol, `${a} != ${b}`);
const DEALS = 150;

// Dates and links
assert.equal(M.today(new Date(2026, 11, 31, 23, 59)), "2026-12-31");
for (const bad of [null, "", "2026-02-30", "26-1-1"]) assert(!M.validDay(bad));
assert.deepEqual(M.choose("?practice=3", "2026-12-29"), { practice: 3, seed: "practice:3" });
assert.equal(M.choose("?day=2026-12-01", "2026-12-29").day, "2026-12-01");
for (const q of ["", "?day=2027-01-01", "?day=junk", "?practice=-1", "?practice=1.5"]) assert.equal(M.choose(q, "2026-12-29").day, "2026-12-29");

// Colour maths: published Oklab values for red, exact round trips, no silent clipping
[.62795536, .22486306, .12584630].forEach((x, i) => close(C.fromHex("#ff0000")[i], x));
for (const c of C.colours) assert.equal(C.toHex(c.v), c.hex);
assert.equal(C.toHex([.6, .9, .9]), null);
for (const a of C.colours) for (const b of C.colours) assert(a === b || C.gap(a.v, b.v) > 2.5, `${a.name} and ${b.name} look the same`);
// A tile's two labels name opposite directions, and match its numbers
const axis = { lighter: [0, 1], darker: [0, -1], rosier: [1, 1], greener: [1, -1], yellower: [2, 1], bluer: [2, -1] };
for (const t of C.tiles) for (const [label, sign] of [[t.plus, 1], [t.minus, -1]]) {
  const said = [0, 0, 0];
  for (const w of label.replace("a bit ", "").split(" & ")) said[axis[w][0]] = axis[w][1];
  assert.deepEqual(t.push.map(x => Math.sign(x * sign) || 0), said, label);
}
assert.deepEqual(C.offBy([.6, .1, 0], [.5, .08, 0]), ["too light", "a little too rosy"]);
assert.deepEqual(C.offBy([.5, 0, -.1], [.52, 0, 0]), ["too blue", "a little too dark"]);

for (let n = 1; n <= DEALS; n++) {
  const court = C.deal("practice:" + n), { start, target, hand, best } = court;
  assert.equal(new Set(hand).size, C.HAND);
  // Independent brute force over ordered choices agrees with the best throw shown
  let least = Infinity, one = Infinity;
  const signed = hand.flatMap(t => [[t, 1], [t, -1]]);
  for (const a of signed) for (const b of [null, ...signed]) for (const c of b ? [null, ...signed] : [null]) {
    const picks = [a, b, c].filter(Boolean);
    if (new Set(picks.map(p => p[0])).size < picks.length) continue;
    const v = [0, 1, 2].map(i => start.v[i] + picks.reduce((s, [t, g]) => s + g * C.tiles[t].push[i], 0));
    if (!C.toHex(v)) continue;
    const g = 100 * Math.sqrt(v.reduce((s, x, i) => s + (x - target.v[i]) ** 2, 0));
    least = Math.min(least, g);
    if (picks.length === 1) one = Math.min(one, g);
    const p = C.place(v, start.v, target.v);
    close(Math.hypot(p.x, p.y), g); // the court drawing never bends the distance
  }
  close(best.gap, least);
  assert(least <= C.BACIO && one >= 6, "court " + n);
  close(C.place(start.v, start.v, target.v).x, 0);
  assert(C.validSave(court, { throws: [best.picks] }) && C.validSave(court, { throws: [] }));
  const other = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].find(t => !hand.includes(t));
  for (const bad of [null, {}, { throws: [[]] }, { throws: [[[other, 1]]] }, { throws: [[[hand[0], 2]]] },
    { throws: [[[hand[0], 1], [hand[0], -1]]] }, { throws: [best.picks, best.picks] }]) assert(!C.validSave(court, bad));
}
const court = C.deal("day:2026-12-29"), shared = C.shareText("2026-12-29", court, [court.best.picks]);
assert.match(shared, /Bacio in 1 throw! Gap/);
assert(!shared.includes(court.start.name) && !shared.includes(court.target.name));

// Vehicles
assert.equal(new Set(Object.values(V.vehicles).map(String)).size, Object.keys(V.vehicles).length);
const values = V.properties.map((_, i) => new Set(Object.values(V.vehicles).map(v => v[i])));
for (const { set, label } of V.cards) for (const [i, value] of set) assert(values[i].has(value), label);
const pairs = new Set();
for (let n = 1; n <= DEALS; n++) {
  const p = V.deal("practice:" + n), target = V.vehicles[p.target];
  pairs.add(p.start + p.target);
  // Try every sequence of cards, shortest first, without the game's own search
  let layer = [[]], par = 0;
  const wins = seq => String(seq.reduce(V.apply, V.vehicles[p.start])) === String(target);
  while (!layer.some(wins)) { layer = layer.flatMap(s => p.hand.map(c => [...s, c])); par++; assert(par <= 4); }
  assert.equal(p.par, par);
  assert.deepEqual(p.routes.map(String).sort(), layer.filter(wins).map(String).sort());
  assert(p.routes.some(r => !wins([...r].reverse())), "order should matter");
  for (const c of p.hand) V.apply(V.vehicles[p.start], c).forEach((x, i) =>
    assert(x === V.vehicles[p.start][i] || V.cards[c].set.some(([j]) => j === i), "a card changed something it doesn't list"));
  const state = V.assess(p, p.routes[0]);
  assert(state.won && state.ended && state.left === V.SPARE && state.away === 0);
  const save = { played: p.routes[0], hints: 1, undos: 0, revealed: false };
  assert(V.validSave(p, save));
  for (const bad of [null, { ...save, played: [...p.routes[0], p.hand[0]] }, { ...save, played: [99] }, { ...save, hints: -1 }, { ...save, revealed: 1 }]) assert(!V.validSave(p, bad));
  assert.match(V.shareText("2026-12-29", p, save), /Fewest cards possible! \d cards · Fewest \d\n1 hint · 0 undos/);
}
assert(pairs.size > DEALS / 2);

// Pinned so an edit to the rules can't quietly change puzzles people have already played
const c1 = C.deal("day:2026-12-29"), v1 = V.deal("day:2026-12-29");
assert.deepEqual([c1.start.name, c1.target.name, c1.hand], ["silver", "mustard", [4, 5, 6, 9, 10, 11]]);
assert.deepEqual([v1.start, v1.target, v1.routes], ["rowboat", "cycle rickshaw", [[8, 5, 12]]]);
console.log("colours", C.colours.length, "names;", DEALS, "courts, each with a bacio;", c1.start.name, "→", c1.target.name);
console.log("workshop", Object.keys(V.vehicles).length, "vehicles;", pairs.size, "different pairs in", DEALS, "deals;", v1.start, "→", v1.target);
