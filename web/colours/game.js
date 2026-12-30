(() => {
  "use strict";
  const { choose, el, svg, load, save, shareRow, header } = Mini;
  const { tiles, land, toHex, gap, offBy, place, deal, validSave, shareText, MOST, BALLS, BACIO } = Colours;
  const chosen = choose(location.search);
  const court = deal(chosen.seed), { start, target, hand, best } = court;
  const key = chosen.day && "colours:v1:" + chosen.day;
  const game = document.querySelector("#game");
  header(chosen);

  let picks = [], message = "", scalesOpen = false;
  let throws = (key && load(key, s => validSave(court, s))?.throws) || [];

  const ink = v => v[0] > .62 ? "#16251f" : "#ffffff";
  const word = ([t, sign]) => sign > 0 ? tiles[t].plus : tiles[t].minus;
  const equation = list => start.name + list.map(([t, sign]) => (sign > 0 ? " + " : " − ") + bracket(tiles[t].plus)).join("");
  const bracket = name => name.includes("&") ? `(${name})` : name;
  const balls = () => throws.map((list, i) => {
    const v = land(start.v, list);
    return { n: i + 1, picks: list, v, hex: toHex(v), gap: gap(v, target.v) };
  });
  const same = (a, b) => a.length === b.length && a.every(([t, s]) => b.some(([u, r]) => t === u && s === r));
  const listed = words => words.length < 2 ? words.join("") : words.slice(0, -1).join(", ") + " and " + words.at(-1);

  function tap(t) {
    const at = picks.findIndex(p => p[0] === t);
    message = "";
    if (at < 0) {
      if (picks.length === MOST) message = "That’s three tiles already. Put one back first.";
      else picks.push([t, 1]);
    } else if (picks[at][1] > 0) picks[at] = [t, -1];
    else picks.splice(at, 1);
    render("tile-" + t);
  }
  function throwBall() {
    if (throws.some(list => same(list, picks))) message = "You’ve already thrown that. Change a tile or a sign.";
    else if (!toHex(land(start.v, picks))) message = "That lands on a colour screens can’t show. Try a smaller change. It didn’t cost you a ball.";
    else {
      throws.push(picks);
      picks = [];
      message = "";
      if (key && !save(key, { throws })) document.querySelector("#storage").hidden = false;
      return render("heading");
    }
    render("throw");
  }

  function swatches(ball) {
    const swatch = (hex, label) => el("div", { class: "swatch", style: "background:" + hex, role: "img", "aria-label": label });
    return el("div", { class: "swatches" },
      el("div", {}, el("small", {}, "Every throw starts here"), el("b", {}, start.name), swatch(start.hex, start.name)),
      el("div", { class: "halves" },
        el("div", {}, el("small", {}, ball ? "Throw " + ball.n : "Your throw"), el("b", {}, ball ? "gap " + ball.gap.toFixed(1) : "?"),
          ball ? swatch(ball.hex, "Colour of throw " + ball.n) : el("div", { class: "swatch empty" }, "Lands here, beside the target")),
        el("div", {}, el("small", { class: "gutter" }, "Target"), el("b", { class: "gutter" }, target.name), swatch(target.hex, target.name))));
  }
  // Distance from the target on the drawing is the real gap. See place() in colours.js.
  function drawCourt(list) {
    const W = 320, H = 400, jack = [160, 118], from = gap(start.v, target.v);
    const spots = list.map(b => place(b.v, start.v, target.v));
    // Zoom out if a throw goes wide, so every ball is drawn where it really stopped.
    const scale = Math.min(225 / from, ...spots.flatMap(({ x, y }) => [140 / Math.abs(x), (y > 0 ? 260 : 98) / Math.abs(y)]));
    const at = v => {
      const { x, y } = place(v, start.v, target.v);
      return [jack[0] + x * scale, jack[1] + y * scale];
    };
    const foot = at(start.v);
    const ring = g => [svg("circle", { cx: jack[0], cy: jack[1], r: g * scale, fill: "none", stroke: "#fffaf0", "stroke-width": 1.5, "stroke-dasharray": "3 4" }),
      svg("text", { x: jack[0], y: jack[1] + g * scale + 13, "text-anchor": "middle" }, "gap " + g)];
    return svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "court", role: "img",
      "aria-label": `Court. The target is ${from.toFixed(1)} from the start.` + list.map(b => ` Throw ${b.n} stopped ${b.gap.toFixed(1)} away.`).join("") },
      ring(5), ring(10),
      list.map(b => svg("line", { x1: foot[0], y1: foot[1], x2: at(b.v)[0], y2: at(b.v)[1], stroke: b.hex, "stroke-width": 3, opacity: .7 })),
      svg("circle", { cx: foot[0], cy: foot[1], r: 15, fill: start.hex, stroke: "#16251f", "stroke-width": 1.5, "stroke-dasharray": "4 3" }),
      svg("text", { x: foot[0] + 22, y: foot[1] + 4 }, "start: " + start.name),
      svg("circle", { cx: jack[0], cy: jack[1], r: 13, fill: target.hex, stroke: "#f2c230", "stroke-width": 5 }),
      svg("text", { x: jack[0], y: jack[1] - 24, "text-anchor": "middle" }, "target: " + target.name),
      list.map(b => {
        const [x, y] = at(b.v);
        return [svg("circle", { cx: x, cy: y, r: 13, fill: b.hex, stroke: "#16251f", "stroke-width": 1.5 }),
          svg("text", { x, y: y + 4, "text-anchor": "middle", style: "fill:" + ink(b.v) }, String(b.n))];
      }));
  }
  function tile(t) {
    const pick = picks.find(p => p[0] === t), sign = pick ? pick[1] : 1;
    const after = toHex(land(start.v, [[t, sign]]));
    const state = !pick ? "" : sign > 0 ? "added" : "subtracted, so " + tiles[t].minus;
    return el("button", { type: "button", class: "tile", id: "tile-" + t, "aria-pressed": String(!!pick),
      "aria-label": tiles[t].plus + (state ? ", " + state : ""), onclick: () => tap(t) },
      el("span", {}, pick ? (sign > 0 ? "+ " : "− ") : "", tiles[t].plus),
      // Left third: the start. The rest: the start after this one tile.
      after ? el("i", { style: `background:linear-gradient(90deg,${start.hex} 33%,${after} 33%)` }) : null,
      el("small", {}, sign < 0 ? "= " + tiles[t].minus : after ? "" : "off the screen by itself"));
  }
  function scales(ball) {
    const rows = [["darker", "lighter", .25, .95], ["greener", "rosier", -.16, .16], ["bluer", "yellower", -.16, .16]];
    const spot = (v, i, cls, hex, label) => {
      const [, , low, high] = rows[i];
      return el("i", { class: cls, title: label, style: `left:${Math.max(0, Math.min(100, 100 * (v[i] - low) / (high - low)))}%;background:${hex}` });
    };
    return el("details", { class: "scales", open: scalesOpen, ontoggle: e => { scalesOpen = e.target.open; } },
      el("summary", {}, "Show the three scales"),
      el("p", {}, `The gold ring is the target. ${ball ? "The other two dots are the start and throw " + ball.n + "." : "The other dot is the start."} The gap combines the differences on all three.`),
      rows.map(([low, high], i) => el("div", { class: "scale" }, el("span", {}, low),
        el("div", { class: "track" }, spot(target.v, i, "goal", target.hex, "Target"), spot(start.v, i, "", start.hex, "Start"),
          ball && spot(ball.v, i, "", ball.hex, "Throw " + ball.n)), el("span", {}, high))));
  }

  function render(focus) {
    const list = balls(), last = list.at(-1);
    const top = list.reduce((a, b) => !a || b.gap < a.gap ? b : a, null);
    const bacio = !!top && top.gap <= BACIO, over = bacio || list.length === BALLS;
    const off = last ? offBy(last.v, target.v) : [];
    const title = bacio ? "Bacio!" : over ? "Out of balls" : last ? "Throw again" : "Your first throw";
    const heading = el("h2", { id: "heading", tabindex: -1 }, title);
    const note = el("p", { class: "note", role: "status" },
      message || (bacio ? `Throw ${top.n} is ${top.gap.toFixed(1)} from ${target.name}. Most people could hardly tell them apart.` :
        !last ? `What does ${start.name} need to become ${target.name}?` :
          over ? `Your best was throw ${top.n}, with a gap of ${top.gap.toFixed(1)}. It’s ${listed(offBy(top.v, target.v)) || "very close on every scale"}.` :
            `Throw ${last.n} is ${listed(off) || "very close on every scale"}. You start from ${start.name} again.`));
    const controls = el("div", { class: "side" }, heading, note);
    if (!over) {
      const left = BALLS - list.length;
      controls.append(
        el("div", { class: "throwline", "aria-live": "polite" }, picks.length ? equation(picks) : [start.name + " ", el("span", {}, "tap tiles below")]),
        el("div", { class: "actions" },
          el("button", { type: "button", id: "throw", class: "primary", disabled: !picks.length, onclick: throwBall }, "Throw"),
          el("button", { type: "button", disabled: !picks.length, onclick: () => { picks = []; message = ""; render("tile-" + hand[0]); } }, "Clear"),
          el("span", {}, left + (left === 1 ? " ball left" : " balls left"))),
        el("div", { class: "hand" }, hand.map(tile)));
    } else {
      controls.append(el("p", {}, el("b", {}, "Best possible: "), equation(best.picks), `, gap ${best.gap.toFixed(1)}.`,
        best.picks.some(p => p[1] < 0) ? ` In plain words: ${listed(best.picks.map(word))}.` : "",
        top.gap - best.gap < .05 ? " You found it." : ""));
      if (chosen.day) controls.append(shareRow(shareText(chosen.day, court, throws)));
      controls.append(el("div", { class: "actions" },
        chosen.practice ? el("button", { type: "button", onclick: () => { throws = []; picks = []; render("heading"); } }, "Try again") : null,
        el("a", { href: "?practice=" + (chosen.practice ? chosen.practice + 1 : 1) }, chosen.practice ? "Next court" : "Play a practice court")));
    }
    const log = list.length ? el("ol", { class: "log" }, [...list].sort((a, b) => a.gap - b.gap).map(b => el("li", {},
      el("span", { class: "dot", style: `background:${b.hex};color:${ink(b.v)}` }, String(b.n)),
      el("div", {}, equation(b.picks), el("small", {}, listed(offBy(b.v, target.v)) || "very close on every scale"),
        over ? null : el("button", { type: "button", class: "linkish", "aria-label": "Build on throw " + b.n,
          onclick: () => { picks = b.picks.map(p => [...p]); message = `Copied throw ${b.n}. Change a tile or a sign, then throw.`; render("throw"); } }, "build on it")),
      el("b", {}, b.gap.toFixed(1))))) : null;
    game.replaceChildren(swatches(over ? top : last), el("div", { class: "table" }, drawCourt(list), controls), ...(log ? [log] : []), scales(over ? top : last));
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
    if (focus === "heading" && game.getBoundingClientRect().top < 0) game.scrollIntoView({ block: "start" });
  }
  render();
})();
