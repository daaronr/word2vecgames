/* Colour Bocce rules. A colour is a point with three coordinates (Oklab): lightness,
   green to rosy, blue to yellow. A tile is a fixed push along them, so adding and
   subtracting tiles is plain arithmetic you can see. Browser and Node. */
(function (root) {
  "use strict";
  const { rng, shuffle } = typeof module !== "undefined" ? require("../mini/mini") : root.Mini;

  // Oklab: Björn Ottosson, public domain/MIT, 2021 matrices. https://bottosson.github.io/posts/oklab/
  const linear = x => x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
  const gamma = x => x <= .0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - .055;
  function fromHex(hex) {
    const [r, g, b] = [1, 3, 5].map(i => linear(parseInt(hex.slice(i, i + 2), 16) / 255));
    const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b);
    const m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b);
    const s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
    return [.2104542553 * l + .7936177850 * m - .0040720468 * s,
      1.9779984951 * l - 2.4285922050 * m + .4505937099 * s,
      .0259040371 * l + .7827717662 * m - .8086757660 * s];
  }
  function toLinear([L, a, b]) {
    const l = (L + .3963377774 * a + .2158037573 * b) ** 3;
    const m = (L - .1055613458 * a - .0638541728 * b) ** 3;
    const s = (L - .0894841775 * a - 1.2914855480 * b) ** 3;
    return [4.0767416621 * l - 3.3077115913 * m + .2309699292 * s,
      -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s,
      -.0041960863 * l - .7034186147 * m + 1.7076147010 * s];
  }
  const onScreen = v => toLinear(v).every(x => x >= -1e-6 && x <= 1 + 1e-6);
  // Null for a colour a screen can't show. Never swap in a nearby one and score that.
  function toHex(v) {
    if (!onScreen(v)) return null;
    return "#" + toLinear(v).map(x => Math.round(gamma(Math.max(0, Math.min(1, x))) * 255).toString(16).padStart(2, "0")).join("");
  }
  const gap = (a, b) => 100 * Math.hypot(...a.map((x, i) => x - b[i]));

  const colours = Object.entries({
    "brick red": "#ab4a48", rose: "#cc7588", "pale pink": "#e8afb8", plum: "#76536b", lavender: "#a999c4",
    "slate blue": "#526a8a", "sky blue": "#81afd1", navy: "#334866", teal: "#3e8685", "sea green": "#72a393",
    sage: "#92a480", olive: "#858047", ochre: "#b39749", sand: "#c7b58a", cream: "#e8dfbd",
    terracotta: "#be7759", peach: "#dfae88", brown: "#775a43", charcoal: "#494c51", silver: "#aeb3b6",
    mauve: "#b08aa0", salmon: "#dd8e7c", rust: "#a5563a", burgundy: "#6e3440", mustard: "#c6a03c",
    khaki: "#a89c6c", moss: "#6f7a45", "forest green": "#3f6148", mint: "#a9d3b8", turquoise: "#58aeb0",
    "steel blue": "#6b8fb0", denim: "#45618e", indigo: "#4a4a80", violet: "#7f6aae", lilac: "#c3b0d6",
    tan: "#b8976d", chocolate: "#573c2e", coral: "#dc7f70", petrol: "#2f5f6c", gray: "#8a8c8e"
  }).map(([name, hex]) => ({ name, hex, v: fromHex(hex) }));

  // Each tile says what adding it does, and what subtracting it does.
  const tiles = [
    ["lighter", "darker", .10, 0, 0], ["a bit lighter", "a bit darker", .05, 0, 0],
    ["rosier", "greener", 0, .065, 0], ["a bit rosier", "a bit greener", 0, .0325, 0],
    ["yellower", "bluer", 0, 0, .065], ["a bit yellower", "a bit bluer", 0, 0, .0325],
    ["lighter & rosier", "darker & greener", .05, .0325, 0], ["lighter & greener", "darker & rosier", .05, -.0325, 0],
    ["lighter & yellower", "darker & bluer", .05, 0, .0325], ["lighter & bluer", "darker & yellower", .05, 0, -.0325],
    ["rosier & yellower", "greener & bluer", 0, .0325, .0325], ["rosier & bluer", "greener & yellower", 0, .0325, -.0325]
  ].map(([plus, minus, ...push]) => ({ plus, minus, push }));

  const HAND = 6, MOST = 3, BALLS = 4;
  // CSS Color 4 treats an Oklab distance of .02 as the smallest difference people notice.
  const BACIO = 2;

  // A throw is [[tile index, +1 or -1], ...]. Order makes no difference.
  function land(start, picks) {
    return start.map((x, i) => x + picks.reduce((sum, [t, sign]) => sum + sign * tiles[t].push[i], 0));
  }
  function allThrows(start, target, hand) {
    const out = [];
    (function add(from, picks) {
      if (picks.length) {
        const v = land(start, picks);
        if (onScreen(v)) out.push({ picks, v, gap: gap(v, target) });
      }
      if (picks.length === MOST) return;
      for (let i = from; i < hand.length; i++) for (const sign of [1, -1]) add(i + 1, [...picks, [hand[i], sign]]);
    })(0, []);
    return out.sort((a, b) => a.gap - b.gap || a.picks.length - b.picks.length);
  }
  // Every court has a throw people could barely tell from the target, and no
  // single tile gets close, so you always have to combine.
  function deal(seed) {
    const random = rng("colours:1:" + seed);
    for (;;) {
      const [start, target] = shuffle(colours, random);
      const from = gap(start.v, target.v);
      if (from < 13 || from > 30) continue;
      const hand = shuffle(tiles.map((_, i) => i), random).slice(0, HAND).sort((a, b) => a - b);
      const throws = allThrows(start.v, target.v, hand);
      const best = throws[0];
      if (!best || best.gap > BACIO - .2 || best.picks.length < 2) continue;
      if (Math.min(...throws.filter(t => t.picks.length === 1).map(t => t.gap)) < 6) continue;
      return { start, target, hand, best };
    }
  }

  // What is still off, biggest first. Below .012 on a scale you'd hardly see it.
  const words = [["too light", "too dark"], ["too rosy", "too green"], ["too yellow", "too blue"]];
  function offBy(v, target) {
    return v.map((x, i) => ({ i, d: x - target[i] })).filter(({ d }) => Math.abs(d) >= .012)
      .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
      .map(({ i, d }) => (Math.abs(d) < .035 ? "a little " : "") + words[i][d > 0 ? 0 : 1]);
  }
  // Flatten three dimensions onto the court without changing any distance to the
  // target: up the court is progress from the start, sideways is drift off that line.
  function place(v, start, target) {
    const sub = (a, b) => a.map((x, i) => x - b[i]), dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
    const line = sub(start, target), length = Math.hypot(...line), u = line.map(x => x / length);
    const off = sub(v, target), along = dot(off, u), drift = off.map((x, i) => x - along * u[i]);
    const side = Math.hypot(...drift);
    const lead = drift.reduce((m, x) => Math.abs(x) > Math.abs(m) + 1e-9 ? x : m, 0);
    return { x: 100 * side * (lead < 0 ? -1 : 1), y: 100 * along };
  }
  function validPicks(picks, hand) {
    return Array.isArray(picks) && picks.length > 0 && picks.length <= MOST &&
      picks.every(p => Array.isArray(p) && hand.includes(p[0]) && (p[1] === 1 || p[1] === -1)) &&
      new Set(picks.map(p => p[0])).size === picks.length;
  }
  function validSave(court, save) {
    const best = [];
    return !!save && Array.isArray(save.throws) && save.throws.length <= BALLS && save.throws.every(picks => {
      if (best.some(g => g <= BACIO) || !validPicks(picks, court.hand)) return false;
      const v = land(court.start.v, picks);
      best.push(gap(v, court.target.v));
      return onScreen(v);
    });
  }
  function shareText(day, court, throws) {
    const gaps = throws.map(p => gap(land(court.start.v, p), court.target.v)), best = Math.min(...gaps);
    const count = throws.length + (throws.length === 1 ? " throw" : " throws");
    return ["Colour Bocce · " + day,
      (best <= BACIO ? `Bacio in ${count}! Gap ${best.toFixed(1)}` : `Best gap ${best.toFixed(1)} in ${count}`) +
        ` · Best possible ${court.best.gap.toFixed(1)}`,
      "https://wordbocce.davidreinstein.org/colours/?day=" + day].join("\n");
  }
  const api = { fromHex, toHex, onScreen, gap, colours, tiles, land, allThrows, deal, offBy, place, validSave, shareText, HAND, MOST, BALLS, BACIO };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Colours = api;
})(globalThis);
