/* Vehicle Workshop rules. A vehicle is four plain properties. A card changes exactly
   the properties printed on it and nothing else. Browser and Node. */
(function (root) {
  "use strict";
  const { rng, shuffle } = typeof module !== "undefined" ? require("../mini/mini") : root.Mini;

  const properties = ["Travels on", "Power", "Body", "Carries"];
  // Simplified on purpose. No two vehicles share all four.
  const vehicles = {
    bicycle: ["road", "pedals", "open", "one or two"],
    "cycle rickshaw": ["road", "pedals", "open", "passengers"],
    "cargo bike": ["road", "pedals", "open", "freight"],
    motorcycle: ["road", "engine", "open", "one or two"],
    "open-top tour bus": ["road", "engine", "open", "passengers"],
    bus: ["road", "engine", "closed", "passengers"],
    "delivery van": ["road", "engine", "closed", "freight"],
    "horse cart": ["road", "horse", "open", "freight"],
    stagecoach: ["road", "horse", "closed", "passengers"],
    rowboat: ["water", "oars", "open", "one or two"],
    "pedal boat": ["water", "pedals", "open", "one or two"],
    sailboat: ["water", "wind", "open", "one or two"],
    speedboat: ["water", "engine", "open", "one or two"],
    ferry: ["water", "engine", "closed", "passengers"],
    "cargo ship": ["water", "engine", "closed", "freight"],
    "hang glider": ["air", "wind", "open", "one or two"],
    "hot-air balloon": ["air", "hot air", "open", "passengers"],
    biplane: ["air", "engine", "open", "one or two"],
    airliner: ["air", "engine", "closed", "passengers"],
    "cargo plane": ["air", "engine", "closed", "freight"],
    "passenger train": ["rails", "engine", "closed", "passengers"],
    "freight train": ["rails", "engine", "closed", "freight"]
  };
  const cards = [
    ["Fit road wheels", { 0: "road" }],
    ["Build a hull", { 0: "water", 2: "open" }],
    ["Bolt on wings", { 0: "air" }],
    ["Put it on rails", { 0: "rails", 2: "closed" }],
    ["Add an engine", { 1: "engine" }],
    ["Fit pedals", { 1: "pedals", 3: "one or two" }],
    ["Raise a sail", { 1: "wind", 2: "open" }],
    ["Hand out oars", { 1: "oars", 3: "one or two" }],
    ["Hitch up a horse", { 0: "road", 1: "horse" }],
    ["Hang it from a balloon", { 0: "air", 1: "hot air" }],
    ["Put a roof on", { 2: "closed" }],
    ["Take the roof off", { 2: "open" }],
    ["Put in rows of seats", { 3: "passengers" }],
    ["Load crates", { 3: "freight" }],
    ["Strip it down", { 2: "open", 3: "one or two" }],
    ["Fit a passenger cabin", { 2: "closed", 3: "passengers" }],
    ["Fit a cargo hold", { 2: "closed", 3: "freight" }]
  ].map(([label, set]) => ({ label, set: Object.entries(set).map(([k, v]) => [Number(k), v]) }));

  const HAND = 6, SPARE = 2;
  function apply(build, card) {
    const out = [...build];
    for (const [i, value] of cards[card].set) out[i] = value;
    return out;
  }
  const same = (a, b) => a.every((x, i) => x === b[i]);
  const missing = (a, b) => a.filter((x, i) => x !== b[i]).length;
  const nameOf = build => Object.keys(vehicles).find(name => same(vehicles[name], build)) || null;

  // Fewest cards from every build you can reach, by breadth-first search. Cards can be reused.
  function distances(target, hand, from) {
    const key = b => b.join("|"), builds = new Map([[key(from), from]]), next = new Map();
    for (const build of builds.values()) {
      const steps = hand.map(card => apply(build, card));
      next.set(key(build), steps.map(key));
      for (const b of steps) if (!builds.has(key(b))) builds.set(key(b), b);
    }
    const far = new Map([[key(target), 0]]);
    if (!builds.has(key(target))) return { get: () => Infinity };
    for (let d = 0, grew = true; grew; d++) {
      grew = false;
      for (const [k, steps] of next) if (!far.has(k) && steps.some(s => far.get(s) === d)) { far.set(k, d + 1); grew = true; }
    }
    return { get: build => far.has(key(build)) ? far.get(key(build)) : Infinity };
  }
  function shortest(start, target, hand) {
    const far = distances(target, hand, start), out = [];
    (function walk(build, cardsSoFar) {
      if (same(build, target)) return out.push(cardsSoFar);
      for (const card of hand) {
        const to = apply(build, card);
        if (far.get(to) === far.get(build) - 1) walk(to, [...cardsSoFar, card]);
      }
    })(start, []);
    return out;
  }
  // Puzzles take 3 or 4 cards, and the order must matter: playing some shortest
  // set of cards in another order has to miss.
  function deal(seed) {
    const random = rng("workshop:1:" + seed), names = Object.keys(vehicles);
    for (;;) {
      const [from, to] = shuffle(names, random), start = vehicles[from], target = vehicles[to];
      if (missing(start, target) < 3) continue;
      const hand = shuffle(cards.map((_, i) => i), random).slice(0, HAND).sort((a, b) => a - b);
      const par = distances(target, hand, start).get(start);
      if (par < 3 || par > 4) continue;
      const routes = shortest(start, target, hand);
      if (routes.length > 3) continue;
      const backwards = [...routes[0]].reverse().reduce(apply, start);
      if (same(backwards, target)) continue;
      return { start: from, target: to, hand, par, routes };
    }
  }
  function assess(puzzle, played) {
    const target = vehicles[puzzle.target];
    const build = played.reduce(apply, vehicles[puzzle.start]);
    const left = puzzle.par + SPARE - played.length, won = same(build, target);
    return { build, used: played.length, left, won, ended: won || left <= 0,
      away: distances(target, puzzle.hand, build).get(build) };
  }
  function validSave(puzzle, save) {
    return !!save && Array.isArray(save.played) && save.played.length <= puzzle.par + SPARE &&
      save.played.every((card, i) => puzzle.hand.includes(card) && !assess(puzzle, save.played.slice(0, i)).ended) &&
      [save.hints, save.undos].every(n => Number.isSafeInteger(n) && n >= 0) && typeof save.revealed === "boolean";
  }
  const count = (n, word) => n + " " + word + (n === 1 ? "" : "s");
  const stats = save => count(save.hints, "hint") + " · " + count(save.undos, "undo");
  function shareText(day, puzzle, save) {
    const { used, won } = assess(puzzle, save.played);
    const result = won ? (used === puzzle.par ? "Fewest cards possible! " : "Built it! ") + count(used, "card")
      : save.revealed ? "Looked at the answer" : "Out of cards";
    return ["Vehicle Workshop · " + day, result + " · Fewest " + puzzle.par, stats(save),
      "https://wordbocce.davidreinstein.org/workshop/?day=" + day].join("\n");
  }
  const api = { properties, vehicles, cards, apply, same, missing, nameOf, distances, shortest, deal, assess, validSave, stats, shareText, count, HAND, SPARE };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Vehicles = api;
})(globalThis);
