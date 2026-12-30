(() => {
  "use strict";
  const { choose, el, load, save, shareRow, header } = Mini;
  const { properties, vehicles, cards, apply, nameOf, missing, distances, deal, assess, validSave, stats, shareText, count } = Vehicles;
  const chosen = choose(location.search);
  const puzzle = deal(chosen.seed), { start, target, hand, par, routes } = puzzle, goal = vehicles[target];
  const key = chosen.day && "workshop:v1:" + chosen.day;
  const game = document.querySelector("#game");
  header(chosen);

  const fresh = () => ({ played: [], hints: 0, undos: 0, revealed: false });
  let state = (key && load(key, s => validSave(puzzle, s))) || fresh();
  let first = null, replay = false, hint = false;
  const a = name => (/^[aeiou]/.test(name) ? "an " : "a ") + name;
  const cap = text => text[0].toUpperCase() + text.slice(1);
  const tall = [vehicles[start][1], goal[1], ...hand.flatMap(c => cards[c].set.map(s => s[1]))].some(v => v === "wind" || v === "hot air");
  const labels = list => list.map(c => cards[c].label).join(" → ");

  function change(edit, focus = "heading") {
    edit();
    if (key && !replay && !save(key, state)) document.querySelector("#storage").hidden = false;
    render(focus);
  }
  function play(card) { change(() => { state.played.push(card); hint = false; }); }
  function props(build, check) {
    return el("dl", { class: "props" }, properties.flatMap((p, i) =>
      [el("dt", {}, p), el("dd", { class: !check ? "" : build[i] === goal[i] ? "ok" : "off" }, build[i])]));
  }
  function render(focus) {
    const now = assess(puzzle, state.played), { build, used, left, won } = now;
    const over = now.ended || state.revealed, name = nameOf(build);
    const best = hint ? hand.filter(c => distances(goal, hand, build).get(apply(build, c)) === now.away - 1) : [];
    const title = won ? (used === par ? "Fewest cards possible!" : "You built it!") : state.revealed ? "Here’s how" : over ? "Out of cards" : used ? "What next?" : "Pick a card";
    const heading = el("h2", { id: "heading", tabindex: -1 }, title);
    const off = missing(build, goal);
    let note;
    if (won) note = `${cap(a(start))} became ${a(target)} in ${count(used, "card")}. ` + (used === par ? "Nobody can do it in fewer." : `It can be done in ${par}.`);
    else if (over) note = `The fewest cards from ${a(start)} to ${a(target)} is ${par}.`;
    else if (hint) note = `Try ${best.map(c => "“" + cards[c].label + "”").join(" or ")}. That’s on a shortest way from here.`;
    else if (!used) note = `Turn ${a(start)} into ${a(target)}. Watch what each card changes, because a later card can undo it.`;
    else if (now.away > left) note = "You can’t get there with the cards you have left. Undo takes back a card.";
    else {
      const before = assess(puzzle, state.played.slice(0, -1)).build, card = state.played.at(-1);
      const changed = properties.map((p, i) => build[i] !== before[i] ? `${p.toLowerCase()} is now ${build[i]}` : "").filter(Boolean);
      note = `${cards[card].label}: ${changed.join(", ") || "nothing changed"}. ${name ? `That’s ${a(name)}.` : "There’s no name for this one."} ${off === 1 ? "One thing" : off + " things"} still to change.`;
    }
    const panel = (small, title, b, cls, check) => el("div", { class: "build " + cls }, el("small", {}, small), el("h3", {}, title), VehicleArt(b, title, tall), props(b, check));
    const parts = [
      replay ? el("p", { class: "replay" }, "Replay · Your first result stays the same.") : null,
      el("div", { class: "bench" }, panel(used ? "Your build" : "Start", name || "something new", build, "", true), panel("Target", target, goal, "goal")),
      el("div", { class: "score" }, el("span", {}, count(used, "card") + " played"), el("span", {}, Math.max(0, left) + " left"), el("span", {}, "Fewest • " + par)),
      heading, el("p", { class: "note", role: "status" }, note)];
    if (!over) {
      parts.push(el("div", { class: "hand parts" }, hand.map(c => el("button", { type: "button", class: "part" + (best.includes(c) ? " hinted" : ""), onclick: () => play(c) },
        el("b", {}, cards[c].label), cards[c].set.map(([i, value]) => el("small", {}, `${properties[i]}: ${value}`))))),
      el("div", { class: "actions" },
        el("button", { type: "button", class: now.away > left ? "primary" : "", disabled: !used, onclick: () => change(() => { state.played.pop(); state.undos++; hint = false; }) }, "Undo"),
        el("button", { type: "button", id: "hint", "aria-pressed": String(hint), onclick: () => change(() => { hint = !hint; if (hint) state.hints++; }, "hint") }, hint ? "Hide hint" : "Hint"),
        chosen.practice || replay ? el("button", { type: "button", onclick: () => { state = fresh(); hint = false; render("heading"); } }, "Restart") : null,
        replay ? el("button", { type: "button", onclick: back }, "View daily result") : null));
    }
    if (used) parts.push(el("p", { class: "trail" }, el("b", {}, "Your cards · "), labels(state.played)));
    if (!over) parts.push(el("details", { class: "giveup" }, el("summary", {}, "Stuck?"),
      el("p", {}, chosen.day && !replay ? "This ends your daily attempt. You can replay for practice." : "This ends the attempt. You can try again afterwards."),
      el("button", { type: "button", onclick: () => change(() => { state.revealed = true; }) }, "Show the answer")));
    else {
      parts.push(el("p", {}, el("b", {}, routes.length > 1 ? "Shortest ways: " : "Shortest way: "), routes.map((r, i) => [i ? el("br") : null, labels(r)])));
      if (chosen.day && !replay) parts.push(el("p", { class: "stats" }, stats(state)), shareRow(shareText(chosen.day, puzzle, state)));
      parts.push(el("div", { class: "actions" },
        el("button", { type: "button", onclick: chosen.day ? (replay ? back : again) : () => { state = fresh(); render("heading"); } }, chosen.day ? (replay ? "View daily result" : "Replay for practice") : "Try again"),
        el("a", { href: "?practice=" + (chosen.practice ? chosen.practice + 1 : 1) }, chosen.practice ? "Next puzzle" : "Play a practice puzzle")));
    }
    game.replaceChildren(...parts.filter(Boolean));
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
    if (focus === "heading" && game.getBoundingClientRect().top < 0) game.scrollIntoView({ block: "start" });
  }
  function again() { first = state; state = fresh(); replay = true; hint = false; render("heading"); }
  function back() { state = first; replay = false; hint = false; render("heading"); }
  render();
})();
