/* Word Bocce — UI. Depends on engine.js (window.Bocce). */
(function () {
  "use strict";
  const B = window.Bocce;
  // Three ways of placing words on the court; players can switch (header and help dialog).
  //   sense: ConceptNet Numberbatch, text statistics blended with a knowledge base of everyday facts.
  //          Courts are only dealt if their best throw can be explained word by word (explain = cosine bar).
  //   text:  GloVe, learned purely from which words appear together in Wikipedia and news text.
  //   tokens: GPT-2's own token table (tools/build_token_data.py). Entries are tokens, labelled as
  //          tokens.js labels them ("␣shoe" = " shoe"); typed words map to their mid-sentence token.
  // Each set has its own Daily seed and puzzle retirement field (both audited against that set).
  const WORD_SETS = {
    sense: {
      dir: "data-sense/", name: "Common sense", label: "common-sense", short: "common-sense", explain: 0.3,
      dailySeed: "daily-sense-", dailyKey: "daily-sense:", retired: "retired_sense",
      credit: "Words: ConceptNet Numberbatch 19.08 (CC BY-SA 4.0), everyday words only.",
      // hat → shoe: 249th → "+ foot" 5th → "+ foot − head" 1st
      tut: { start: "hat", target: "shoe", close: ["shoe", "boot", "shove"], add: "foot", sub: "head", hand: ["hand", "foot", "sock", "head", "walk", "cap"],
        analogy: "A shoe is a bit like a hat that you wear on your foot.",
        second: "You wear a hat on your head and a shoe on your foot. Keep the idea of something you wear, but swap head for foot." },
    },
    text: {
      dir: window.WORD_BOCCE_DATA || "data/", name: "Raw text", label: "raw-text", short: "raw-text", explain: 0,
      dailySeed: "daily-", dailyKey: "daily:", retired: "retired", vectorsFile: window.WORD_BOCCE_VECTORS,
      credit: "Words: GloVe 6B, 100 dimensions (public domain).",
      // boat → plane: 30th → "+ sky" 7th → "+ sky − water" 1st
      tut: { start: "boat", target: "plane", close: ["plane", "jet", "plan"], add: "sky", sub: "water", hand: ["road", "sky", "fish", "water", "island", "engine"],
        analogy: "A plane is a bit like a boat that travels through the sky.",
        second: "Boats and planes both carry people. To turn a boat into a plane, try swapping water for sky." },
    },
    tokens: {
      dir: "data-tokens/", name: "AI tokens", label: "AI tokens", short: "GPT-2", unit: "tokens", explain: 0.3, tokens: true,
      dailySeed: "daily-tokens-", dailyKey: "daily-tokens:", retired: "retired_tokens",
      credit: "Tokens: GPT-2's own token table (OpenAI, 2019, modified MIT licence), 128 of its 768 numbers per token.",
      // farmer → fisherman: 33rd → "+ fish" 3rd → "+ fish − farm" 1st
      tut: { start: "␣farmer", target: "␣fisherman", add: "␣fish", sub: "␣farm", hand: ["␣boat", "␣fish", "␣tractor", "␣farm", "␣net", "␣field"],
        analogy: "A fisherman is a bit like a farmer who harvests fish.",
        second: "Think of both jobs as harvesting food. Keep that idea, but swap the farmer’s link to a farm for the fisherman’s link to fish." },
    },
  };
  const PUZZLES_URL = (window.WORD_BOCCE_DATA || "data/") + "puzzles.json";
  const SOLO_BALLS = 4;
  const VS_BALLS = 3;
  const VS_TARGET = 5;
  const LAUNCH = Date.UTC(2026, 8, 28); // Daily No. 1
  const SHARE_URL = "https://wordbocce.davidreinstein.org/"; // last line of a copied Daily result
  const reduceMotion = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- tiny helpers ----------
  const $ = (s, el = document) => el.querySelector(s);
  const SVGNS = "http://www.w3.org/2000/svg";
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "html") el.innerHTML = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
    return el;
  }
  function s(tag, attrs, ...kids) {
    const el = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
    for (const kid of kids.flat()) if (kid != null) el.append(kid);
    return el;
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const store = {
    get(k, d) { try { const v = localStorage.getItem("wordbocce:" + k); return v ? JSON.parse(v) : d; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem("wordbocce:" + k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } },
  };
  // ---------- sound: synthesised with Web Audio, no audio files ----------
  const sfx = (() => {
    let ctx = null, noiseBuf = null, on = store.get("sound", true);
    const ac = () => {
      if (!on) return null;
      if (!ctx) {
        const C = window.AudioContext || window.webkitAudioContext;
        if (!C) return null;
        ctx = new C();
      }
      if (ctx.state === "suspended") ctx.resume();
      return ctx;
    };
    function tone(c, freq, t0, dur, { type = "sine", gain = 0.2, to = null } = {}) {
      const o = c.createOscillator(), g = c.createGain();
      o.type = type;
      o.frequency.setValueAtTime(freq, t0);
      if (to) o.frequency.exponentialRampToValueAtTime(to, t0 + dur);
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.exponentialRampToValueAtTime(gain, t0 + 0.006);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      o.connect(g).connect(c.destination);
      o.start(t0);
      o.stop(t0 + dur + 0.05);
    }
    function gravel(c, t0, dur, gain) {
      if (!noiseBuf) {
        noiseBuf = c.createBuffer(1, c.sampleRate, c.sampleRate);
        const d = noiseBuf.getChannelData(0);
        for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
      }
      const src = c.createBufferSource(), bp = c.createBiquadFilter(), g = c.createGain();
      src.buffer = noiseBuf;
      src.loop = true;
      bp.type = "bandpass";
      bp.frequency.setValueAtTime(1400, t0);
      bp.frequency.exponentialRampToValueAtTime(500, t0 + dur);
      bp.Q.value = 0.7;
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.exponentialRampToValueAtTime(gain, t0 + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      src.connect(bp).connect(g).connect(c.destination);
      src.start(t0);
      src.stop(t0 + dur + 0.05);
    }
    const play = (fn) => { try { const c = ac(); if (c) fn(c, c.currentTime); } catch (e) { /* audio unavailable */ } };
    return {
      get on() { return on; },
      set(v) { on = v; store.set("sound", v); },
      tile: (sign) => play((c, t) => tone(c, sign > 0 ? 900 : 640, t, 0.08, { type: "triangle", gain: 0.12 })),
      untile: () => play((c, t) => tone(c, 420, t, 0.07, { type: "triangle", gain: 0.08 })),
      nope: () => play((c, t) => tone(c, 150, t, 0.14, { type: "square", gain: 0.04 })),
      /** A throw: the ball lands at `landAt` seconds from now, then rolls on gravel until `stopAt`. */
      roll: (landAt, stopAt) => play((c, t) => {
        tone(c, 160, t + landAt, 0.2, { gain: 0.35, to: 55 });
        gravel(c, t + landAt, stopAt - landAt + 0.08, 0.22);
      }),
      clack: () => play((c, t) => {
        tone(c, 2300, t, 0.05, { type: "triangle", gain: 0.16 });
        tone(c, 3400, t + 0.004, 0.04, { gain: 0.09 });
      }),
      bacio: () => play((c, t) => {
        tone(c, 1318.5, t, 0.9, { gain: 0.14 });
        tone(c, 1975.5, t + 0.13, 1.1, { gain: 0.11 });
      }),
      win: () => play((c, t) => [523.3, 659.3, 784, 1046.5].forEach((f, i) => tone(c, f, t + i * 0.1, 0.35, { type: "triangle", gain: 0.12 }))),
      lose: () => play((c, t) => [392, 293.7].forEach((f, i) => tone(c, f, t + i * 0.18, 0.4, { type: "triangle", gain: 0.1 }))),
      // Cat and mouse: a rising-falling "mee-ow", a mouse's squeak, and an explosion for traps.
      meow: () => play((c, t) => {
        const o = c.createOscillator(), f = c.createBiquadFilter(), g = c.createGain();
        o.type = "sawtooth";
        o.frequency.setValueAtTime(420, t);
        o.frequency.exponentialRampToValueAtTime(820, t + 0.18);
        o.frequency.exponentialRampToValueAtTime(380, t + 0.62);
        f.type = "bandpass"; f.Q.value = 3;
        f.frequency.setValueAtTime(900, t);
        f.frequency.exponentialRampToValueAtTime(2200, t + 0.2);
        f.frequency.exponentialRampToValueAtTime(800, t + 0.6);
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(0.22, t + 0.05);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.66);
        o.connect(f).connect(g).connect(c.destination);
        o.start(t); o.stop(t + 0.7);
      }),
      squeak: () => play((c, t) => [0, 0.12].forEach((d) => tone(c, 2100, t + d, 0.09, { gain: 0.12, to: 3000 }))),
      boom: () => play((c, t) => { gravel(c, t, 0.7, 0.5); tone(c, 90, t, 0.6, { type: "square", gain: 0.15, to: 30 }); }),
    };
  })();

  const fmt = (x) => x.toFixed(2).replace(/^(-?)0\./, "$1.");
  const signChar = (n) => (n > 0 ? "+" : "−");
  const eqText = (start, tiles) => [start, ...tiles.map((t) => `${signChar(t.sign)} ${t.word}`)].join(" ");
  const tileKey = (tiles) => tiles.map((t) => signChar(t.sign) + t.word).sort().join(" ");
  function todayISO() {
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  }
  const ordinal = (n) => {
    const v = n % 100, suf = v >= 11 && v <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th");
    return n.toLocaleString() + suf;
  };
  const q = (w) => `“${w}”`;

  // ---------- explanations: tap (touch) or hover/focus (desktop) ----------
  const TIPS = {
    rank: "Rank is how the game measures closeness. Take the spot where your ball is, and list every word on the map from closest in meaning to farthest. The jack's place in that list is its rank. #1 means the jack is the closest word of all: a perfect throw. The list leaves out your start word and the words you threw, as most word-analogy tests do; counted in, they're often the nearest words. A chatbot does a ranking like this each time it picks its next token: it scores every token it knows against one list of numbers.",
    similarity: "Similarity (cosine similarity) compares two word vectors: 1 means pointing the same way, 0 means unrelated, below 0 means opposite. It moves in small steps, so it shows progress even when the rank barely changes. It's the usual way AI systems compare embeddings (the lists of numbers that stand for meanings).",
    par: "Par is a score to aim for. The game ranks up to 50 fixed-tile throws with the highest similarity, favouring clear word links on the Common sense and AI tokens maps. You can beat it. Progress measures distance on the court, where moving from 100th to 10th covers as much ground as 10th to 1st.",
    rings: "Each ring is a rank boundary. Inside the ‘top 10’ ring, the jack is among the 10 words closest to your ball; inside ‘top 100’, among the closest 100; and so on. One ring inward means dividing the rank by ten.",
    playground: "A map is a rule for deciding what counts as close. The first row measures colours, animal traits or city distances. The other rows compare positions learned from language. Common sense includes everyday facts, Raw text uses writing, and AI tokens uses text pieces from GPT-2.",
    map: "Close means close in meaning and use. Spelling doesn’t matter: “shoe” is closer to “boot” than to “shove”. Nobody placed the words by hand. A computer worked out the positions, mostly from how people use words in huge amounts of text. A word gets one spot for all its meanings, so “shop” the place and “shop” the verb share one.",
    start: "You throw from here every time, like a bowler at the line. Your next throw won’t start from where the last ball stopped, and earlier throws don’t affect it. To carry on from a ball you like, tap “build on it” beside that throw. Its tiles go back in your hand so you can add or change one.",
    near: "Your ball can stop between words. The game labels it with a nearby word, like a landmark. Your score is where the target ranks from that spot. The label can skip close copies like “boats” after “boat”, but they still count in the ranking. Each new throw starts back at the original word.",
    party: "Everyone plays the same court at once, three balls each. When every ball is thrown, the player with the ball nearest the jack wins the round and scores a point for each of their balls that beats everyone else's best.",
    versus: "Whoever is farther from the jack throws next. When both sides are out of balls, the side with the closest ball wins the round and scores one point for every ball closer than the other side's best.",
    tiers: "Bacio (Italian for ‘kiss’, a ball touching the jack): rank #1. Close: top 10. In the hunt: top 100. Wide: top 1,000. Long way off: further than that.",
  };
  function tip(key, label) {
    return h("button", { class: "tip", type: "button", "data-tip": TIPS[key], "aria-label": "Explain: " + (label || key) }, "?");
  }
  function explain(key, text) {
    return h("button", { type: "button", class: "explain", "data-tip": TIPS[key] }, text);
  }
  const tipBox = document.createElement("div");
  tipBox.id = "wordTip";
  tipBox.className = "tipbox";
  tipBox.setAttribute("role", "tooltip");
  tipBox.hidden = true;
  let tipFor = null;
  function showTip(el) {
    hideTip();
    // A modal dialog sits above all regular page elements.
    const host = el.closest("dialog") || document.body;
    if (tipBox.parentNode !== host) host.append(tipBox);
    tipFor = el;
    el.setAttribute("aria-describedby", tipBox.id);
    tipBox.textContent = el.tipText ? el.tipText() : el.dataset.tip;
    tipBox.hidden = false;
    const r = el.getBoundingClientRect();
    const w = tipBox.offsetWidth, ht = tipBox.offsetHeight;
    tipBox.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2)) + "px";
    const top = r.bottom + 8 + ht > innerHeight ? r.top - ht - 8 : r.bottom + 8;
    tipBox.style.top = Math.max(8, Math.min(innerHeight - ht - 8, top)) + "px";
  }
  function hideTip() {
    tipFor?.removeAttribute("aria-describedby");
    tipBox.hidden = true;
    tipFor = null;
  }
  let pressedTip = null;
  document.addEventListener("pointerdown", e => { pressedTip = e.pointerType === "mouse" ? null : tipFor; });
  document.addEventListener("pointerover", (e) => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el && e.pointerType === "mouse") showTip(el);
  });
  document.addEventListener("pointerout", (e) => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el && e.pointerType === "mouse" && !el.contains(e.relatedTarget)) hideTip();
  });
  document.addEventListener("click", (e) => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el) { e.preventDefault(); if (e.detail && pressedTip === el && tipFor === el) hideTip(); else showTip(el); }
    else if (!tipBox.contains(e.target)) hideTip();
  });
  document.addEventListener("focusin", (e) => {
    // A "why?" link opens a dialog, which hands focus back on closing: only show its tip for keyboard focus.
    if (e.target.tipText ? e.target.matches(":focus-visible") : e.target.dataset && e.target.dataset.tip) showTip(e.target);
  });
  document.addEventListener("focusout", (e) => { if (e.target === tipFor) hideTip(); });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && tipFor) { e.preventDefault(); hideTip(); }
  });
  document.addEventListener("close", hideTip, true);
  window.addEventListener("scroll", hideTip, { passive: true, capture: true });

  const dailyNo = (iso) => Math.floor((Date.parse(iso + "T00:00:00Z") - LAUNCH) / 864e5) + 1;

  // ---------- game state ----------
  let G = null;          // the current word set's bundle: { space, pools, puzzles }
  let wordSet = "sense"; // key into WORD_SETS
  const bundles = {};    // loaded word sets, by key
  const SET = () => WORD_SETS[wordSet];
  let mode = "daily";
  const ends = {};       // per-mode current end or prediction game
  let vs = null;         // versus match
  let busy = false;      // a ball is rolling / bot is thinking
  let statusMsg = { text: "", warn: false };

  /** Load a word set (once) and make it current. */
  async function loadWordSet(key) {
    await fetchWordSet(key);
    wordSet = key;
    G = bundles[key];
    return G;
  }
  /** Load a word set without making it current (the Tokens tab peeks at GPT-2's table). */
  async function fetchWordSet(key) {
    if (!bundles[key]) {
      const ws = WORD_SETS[key];
      const b = await B.load(ws.dir, ws.vectorsFile, PUZZLES_URL);
      // Puzzles that failed the audit against this word set are marked in puzzles.json; skip them.
      b.puzzles = b.puzzles.filter((p) => !p[ws.retired]);
      // On the token map a puzzle's words are their mid-sentence tokens ("bacon" → "␣bacon").
      if (ws.tokens) b.puzzles = b.puzzles.map((p) => ({ ...p, start_word: "␣" + p.start_word, target_word: "␣" + p.target_word,
        allowed_cards: p.allowed_cards.map((c) => (c === "WILDCARD" ? c : "␣" + c)) }));
      // ...plus its own puzzles about tokens: twins like ␣apple/␣Apple, pieces of words, a glitch token.
      if (ws.tokens) {
        const r = await fetch(ws.dir + "puzzles.json");
        if (r.ok) b.tokenPuzzles = (await r.json()).filter((p) => b.space.has(p.start_word) && b.space.has(p.target_word));
        b.puzzles = [...(b.tokenPuzzles || []), ...b.puzzles];
      }
      bundles[key] = b;
    }
    return bundles[key];
  }
  const noun = () => (SET().tokens ? "token" : "word"); // what the court is made of
  /**
   * A dealt court. On the token map one court in three (fixed by the seed, so a Daily is the same for
   * everyone) is one of its token puzzles instead, so twins and pieces turn up in ordinary play.
   */
  function dealFor(seed) {
    const special = G.tokenPuzzles && G.tokenPuzzles.length && B.hashSeed(seed + "|special") % 3 === 0
      ? G.tokenPuzzles[B.hashSeed(seed + "|which") % G.tokenPuzzles.length] : null;
    if (special) return { start: special.start_word, target: special.target_word, hand: puzzleHand(special), special };
    return B.deal(G.space, G.pools, seed, { explain: SET().explain });
  }
  const puzzleHand = (p) => p.allowed_cards.filter((w) => w !== "WILDCARD" && G.space.has(w) && w !== p.start_word && w !== p.target_word
    && G.space.sim(w, p.target_word) <= 0.85);
  /** A typed word as this map's key: on the token map "shoe" means the mid-sentence token "␣shoe". */
  function keyOf(w) {
    if (!SET().tokens) return w.toLowerCase();
    for (const k of ["␣" + w, w, "␣" + w.toLowerCase(), w.toLowerCase()]) if (G.space.has(k)) return k;
    return w;
  }

  function makeEnd(kind, seed, start, target, hand, extra) {
    const space = G.space;
    const explain = SET().explain;
    const throws = space.allThrows(start, target, hand);
    const end = {
      kind, seed, start, target, hand, set: wordSet,
      startSim: space.sim(start, target),
      startRank: space.survey(space.row(start), target, [start], 1).rank,
      basis: B.courtBasis(space, start, target, seed),
      throws,
      // Par is judged by rank, like the balls, and only shown once the round is over, so it is worked
      // out lazily. Ranking all 800+ throws is too slow on a phone; the rank-best throw sits among the
      // 50 most similar in nearly every deal (the most similar alone is rank-best only ~1 time in 4).
      // Where configured, prefer throws with clear word links among the shortlisted candidates.
      get par() {
        if (this._par === undefined) {
          let cands = this.throws.slice(0, 50);
          if (explain) {
            const ok = cands.filter((t) => B.explainable(space, start, target, t.tiles, explain));
            if (ok.length) cands = ok;
          }
          this._par = cands.map((t) => ({ ...t, rank: space.score(start, target, t.tiles).rank }))
            .reduce((m, t) => (m && !closer(t, m) ? m : t), null);
        }
        return this._par;
      },
      balls: [],
      rack: [],
      done: false,
      ...extra,
    };
    return end;
  }

  function dealDaily() {
    const iso = todayISO();
    const seed = SET().dailySeed + iso;
    const d = dealFor(seed);
    const end = makeEnd("daily", seed, d.start, d.target, d.hand, { iso, no: dailyNo(iso), sides: ["red"], perSide: SOLO_BALLS, special: d.special });
    for (const tiles of store.get(SET().dailyKey + iso, [])) placeBall(end, "red", tiles);
    if (end.balls.length >= SOLO_BALLS) end.done = true;
    return end;
  }
  // ---------- tutorial: a guided first game, one instruction at a time ----------
  // Each word set has its own example (WORD_SETS[..].tut), checked in tests/engine.test.js.
  function dealTutorial() {
    const T = SET().tut;
    return makeEnd("tutorial", "tutorial", T.start, T.target, T.hand.filter((w) => G.space.has(w)),
      { sides: ["red"], perSide: 2, intro: true, tut: T });
  }
  /** What the tutorial asks for next: { text, tile } (tap this word) or { text, throw: true }. */
  function tutorialStep(end) {
    const T = end.tut, A = T.add, S = T.sub;
    const inRack = (w) => end.rack.find((t) => t.word === w);
    const fixSign = (w) => `That subtracted “${w}” (the − sign). Tap it once more to take it off, then again to add it.`;
    const landed = end.balls.filter((b) => !b.pending);
    if (landed.length === 0) {
      const tokenTip = SET().tokens ? "The ␣ is the space in front of a word. " : "";
      if (!inRack(A)) return { text: tokenTip + T.analogy + ` Tap “${A}” to add it to your throw.`, tile: A };
      if (inRack(A).sign < 0) return { text: fixSign(A), tile: A };
      return { text: `Your throw is “${T.start} + ${A}”. Tap Throw to roll the ball.`, throw: true };
    }
    const b = landed[0];
    const lead = b.rank < end.startRank
      ? `Closer! Your ball stopped near “${b.near[0]}”, but your next throw starts from “${T.start}” again. “${T.target}” went from the ${ordinal(end.startRank)} nearest ${noun()} to the ${ordinal(b.rank)}. A perfect throw makes it 1st. `
      : `Your ball stopped near “${b.near[0]}”. `;
    if (!inRack(A)) return { text: lead + `${T.second} First tap “${A}” again.`, tile: A };
    if (inRack(A).sign < 0) return { text: fixSign(A), tile: A };
    if (!inRack(S)) return { text: `Keep + ${A}. Tap “${S}” twice to get − ${S}. Subtracting pushes the ball away from the idea of “${S}”.`, tile: S };
    if (inRack(S).sign > 0) return { text: `Right, that added it. Tap “${S}” once more to subtract it.`, tile: S };
    return { text: `Your throw is “${T.start} + ${A} − ${S}”. Throw!`, throw: true };
  }

  function dealPractice() {
    const seed = "practice-" + Date.now() + "-" + Math.random().toString(36).slice(2, 7);
    const d = dealFor(seed);
    return makeEnd("practice", seed, d.start, d.target, d.hand, { sides: ["red"], perSide: SOLO_BALLS, special: d.special });
  }
  function dealPuzzle(p) {
    const space = G.space;
    const wild = p.allowed_cards.includes("WILDCARD");
    const hand = puzzleHand(p);
    return makeEnd("puzzle", "puzzle-" + p.id, p.start_word, p.target_word, hand,
      { puzzle: p, wild, wildWord: null, sides: ["red"], perSide: SOLO_BALLS, showHint: false });
  }
  function dealVersus() {
    const seed = "vs-" + Date.now() + "-" + Math.random().toString(36).slice(2, 7);
    const d = dealFor(seed);
    return makeEnd("versus", seed, d.start, d.target, d.hand, { sides: ["red", "blue"], perSide: VS_BALLS, special: d.special });
  }

  /** Score a throw and put the ball in the end (no animation). */
  function placeBall(end, side, tiles) {
    const sc = G.space.score(end.start, end.target, tiles);
    const p = end.basis.place(sc.vec);
    end.balls.push({ side, tiles, sim: sc.sim, rank: sc.rank, near: sc.near, leaders: sc.leaders, place: p, n: end.balls.length + 1 });
    return end.balls[end.balls.length - 1];
  }

  const ballsOf = (end, side) => end.balls.filter((b) => b.side === side);
  // Closeness is judged the way players see it: by the jack's rank, with similarity only breaking ties.
  // (A ball can make the jack 1st while having slightly lower similarity than one that left it 7th.)
  const closer = (a, b) => a.rank < b.rank || (a.rank === b.rank && a.sim > b.sim);
  const bestOf = (end, side) => ballsOf(end, side).reduce((m, b) => (m && !closer(b, m) ? m : b), null);
  const bestBall = (end) => end.balls.reduce((m, b) => (m && !closer(b, m) ? m : b), null);

  /** Bocce order: the side farther from the jack throws next, while it has balls. */
  function nextSide(end) {
    if (end.kind === "party") {
      // Online room: everyone throws at once; you may throw while you have balls left.
      if (end.done || !party || !partyPlayer(party.me)) return null;
      return end.balls.filter((b) => b.pid === party.me).length < end.perSide ? myColor() : null;
    }
    if (end.sides.length === 1) return end.balls.length < end.perSide ? "red" : null;
    const left = (sd) => end.perSide - ballsOf(end, sd).length;
    if (!left("red") && !left("blue")) return null;
    if (!left("red")) return "blue";
    if (!left("blue")) return "red";
    if (!end.balls.length) return vs.first;
    const r = bestOf(end, "red"), b = bestOf(end, "blue");
    if (!r) return "red";
    if (!b) return "blue";
    return closer(b, r) ? "red" : "blue";
  }

  // ---------- court geometry ----------
  // Distance from the jack is drawn on a log-rank scale: a ball whose nearest
  // word is the jack touches it; rings mark the top 10 / 100 / 1,000 / 10,000.
  const W = 400, H = 560, JX = 200, JY = 150, SY = 492, RS = SY - JY, KISS = 21;
  const rankR = (rank) => (rank <= 1 ? KISS : KISS + ((RS - KISS) * Math.log10(rank)) / Math.log10(G.space.n));
  function toXY(place, rank) {
    // Sideways angle is exaggerated so balls fan out; start (theta 0) stays straight down.
    const phi = Math.max(-2.5, Math.min(2.5, place.theta * 3));
    const r = rankR(rank);
    let x = JX + r * Math.sin(phi);
    let y = JY + r * Math.cos(phi);
    x = Math.max(26, Math.min(W - 26, x));
    y = Math.max(26, Math.min(H - 30, y));
    return { x, y };
  }

  // ---------- court rendering ----------
  let courtEls = null;
  // Court text is drawn in court units, so it shrinks with the court. On small screens words are
  // scaled up (CSS var --lb) to stay readable; the layout code spaces labels by the same factor.
  let labelBoost = 1;
  function buildCourt(end) {
    const svg = s("svg", { class: "court", viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Bocce court. Jack: ${end.target}. Start: ${end.start}.` });
    svg.append(s("defs", {},
      s("clipPath", { id: "courtClip" }, s("rect", { x: 10, y: 10, width: W - 20, height: H - 20, rx: 8 })),
      s("filter", { id: "rake", x: 0, y: 0, width: "100%", height: "100%" },
        s("feTurbulence", { type: "fractalNoise", baseFrequency: "0.018 0.55", numOctaves: 2, seed: 4, result: "noise" }),
        s("feColorMatrix", { in: "noise", type: "matrix", values: "0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1.3 -0.45", result: "mask" }),
        s("feFlood", { style: "flood-color:var(--gravel-shade)", result: "tint" }),
        s("feComposite", { in: "tint", in2: "mask", operator: "in" })),
      s("filter", { id: "grit", x: 0, y: 0, width: "100%", height: "100%" },
        s("feTurbulence", { type: "fractalNoise", baseFrequency: "0.9", numOctaves: 1, seed: 9 }),
        s("feColorMatrix", { type: "matrix", values: "0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 0.9 -0.45" })),
      s("radialGradient", { id: "shine", cx: "35%", cy: "30%", r: "65%" },
        s("stop", { offset: "0", style: "stop-color:#fff;stop-opacity:.7" }),
        s("stop", { offset: ".45", style: "stop-color:#fff;stop-opacity:0" }),
        s("stop", { offset: "1", style: "stop-color:#000;stop-opacity:.28" }))));
    svg.append(s("rect", { x: 10, y: 10, width: W - 20, height: H - 20, rx: 8, style: "fill:var(--gravel)" }));
    svg.append(s("rect", { x: 10, y: 10, width: W - 20, height: H - 20, rx: 8, filter: "url(#rake)", "clip-path": "url(#courtClip)" }));
    svg.append(s("rect", { x: 10, y: 10, width: W - 20, height: H - 20, rx: 8, filter: "url(#grit)", opacity: 0.18 }));

    // rank rings: how many words sit closer to the ball than the jack does
    const rings = s("g", { "clip-path": "url(#courtClip)" });
    for (const [rank, label] of [[10, "top 10"], [100, "top 100"], [1000, "top 1,000"], [10000, "top 10,000"]]) {
      const r = rankR(rank);
      rings.append(s("circle", { class: "ring", cx: JX, cy: JY, r: r.toFixed(1) }));
      const a = Math.PI * 0.2;
      rings.append(s("text", { class: "ring-label", x: (JX + r * Math.cos(a) + 3).toFixed(1), y: (JY + r * Math.sin(a) + 11).toFixed(1) }, label));
    }
    svg.append(rings);
    svg.append(s("line", { class: "foul", x1: 18, x2: W - 18, y1: SY + 26, y2: SY + 26 }));
    svg.append(s("text", { class: "foul-label", x: 20, y: SY + 42 }, "foul line"));

    const measure = s("g", {});
    const trails = s("g", {});
    const ghosts = s("g", {});
    const balls = s("g", {});
    const labels = s("g", {});
    const mapLayer = s("g", { class: "map" });
    svg.append(mapLayer, measure, ghosts);

    // the start: a dashed circle with a bowler standing by it all round, since every throw begins here
    const st = toXY({ theta: 0 }, end.startRank);
    svg.append(trails, bowler({ transform: `translate(${(st.x - 27).toFixed(1)} ${(st.y + 13).toFixed(1)})`, "data-tip": TIPS.start }));
    svg.append(s("circle", { cx: st.x, cy: st.y, r: 12, style: "fill:none;stroke:var(--ink);stroke-width:1.5;stroke-dasharray:3 3" }));
    svg.append(balls);
    svg.append(s("ellipse", { cx: JX + 2, cy: JY + 7, rx: 8, ry: 3, style: "fill:#000;opacity:.18" }));
    svg.append(s("circle", { cx: JX, cy: JY, r: 8.5, style: "fill:var(--jack);stroke:rgba(0,0,0,.35);stroke-width:1" }));
    svg.append(s("circle", { cx: JX, cy: JY, r: 8.5, fill: "url(#shine)" }));
    svg.append(s("text", { class: "jack-label", x: JX, y: JY - 18 * labelBoost, "text-anchor": "middle" }, end.target));
    svg.append(labels);

    // Everything drawn claims a box, so later words can avoid it (see placeText).
    const boxes = [textBox(JX, JY - 18 * labelBoost, end.target, 24 * labelBoost, "middle", 0.66), circleBox(JX, JY, 10),
      circleBox(st.x, st.y, 13), { x1: st.x - 38, x2: st.x - 13, y1: st.y - 29, y2: st.y + 14 }];
    for (const el of rings.querySelectorAll(".ring-label")) boxes.push(textBox(+el.getAttribute("x"), +el.getAttribute("y"), el.textContent, 9.5, "start", 0.62));
    courtEls = { svg, measure, trails, ghosts, balls, labels, end, boxes, labelled: [] };
    const shown = end.balls.filter((b) => !b.pending);
    for (const b of shown) drawBall(b);
    // Reserve the landed balls before placing the start label. A small change in rank
    // can leave a ball almost on top of the start, especially on narrow screens.
    placeText(labels, st.x, st.y, end.start, 14 * labelBoost, "start-label", true, 16);
    // Label the newest balls first; the very newest always gets its word.
    [...shown].reverse().forEach((b, i) => drawLabel(b, i === 0));
    drawMeasure(end);
    if (end.done && end.par) drawGhost(end);
    if (end.whatIf) drawWhatIf(end);
    if (mapShown(end)) drawMap(end, mapLayer);
    return svg;
  }

  /** A little bowler, feet at (0, 0), about 40 units tall, with a ball held out to the right. */
  function bowler(attrs) {
    return s("g", { class: "bowler", ...attrs },
      s("rect", { x: -11, y: -42, width: 25, height: 43, fill: "transparent" }), // easier to hover and tap
      s("circle", { class: "head", cx: 0, cy: -36, r: 5 }),
      s("path", { d: "M0 -30 V-14 M0 -14 L-6 0 M0 -14 L6 0 M0 -26 L-7 -18 M0 -26 L9 -21" }),
      s("circle", { class: "held", cx: 11, cy: -20, r: 3.6 }));
  }

  // ---------- court label layout ----------
  function textBox(x, y, text, size, anchor = "middle", k = 0.58) {
    const w = String(text).length * size * k;
    const x1 = anchor === "middle" ? x - w / 2 : x;
    return { x1, x2: x1 + w, y1: y - size * 0.82, y2: y + size * 0.28 };
  }
  const circleBox = (x, y, r) => ({ x1: x - r, x2: x + r, y1: y - r, y2: y + r });
  const overlaps = (a, b) => a.x1 < b.x2 && b.x1 < a.x2 && a.y1 < b.y2 && b.y1 < a.y2;
  const onCourt = (b) => b.x1 > 12 && b.x2 < W - 12 && b.y1 > 12 && b.y2 < H - 12;
  /**
   * Put a word next to a point: try below, above, right, left; take the first spot that is on the
   * court and covers nothing already drawn. Returns the text node, or null if there was no room
   * (unless `force`, which takes the first spot anyway).
   */
  function placeText(layer, x, y, word, size, cls, force, gap = 13) {
    const w = word.length * size * 0.58;
    const spots = [[x, y + gap + size * 0.9, "middle"], [x, y - gap - size * 0.3, "middle"],
      [x + gap + 3, y + size * 0.32, "start"], [x - gap - 3 - w, y + size * 0.32, "start"]];
    if (cls === "start-label") spots.unshift(...spots.splice(2)); // prefer either side
    let pick = null;
    for (const [sx, sy, anchor] of spots) {
      const box = textBox(sx, sy, word, size, anchor);
      if (onCourt(box) && !courtEls.boxes.some((b) => overlaps(b, box))) { pick = { sx, sy, anchor, box }; break; }
    }
    if (!pick && force) { const [sx, sy, anchor] = spots[0]; pick = { sx, sy, anchor, box: textBox(sx, sy, word, size, anchor) }; }
    if (!pick) return null;
    courtEls.boxes.push(pick.box);
    const el = s("text", { class: cls, x: pick.sx.toFixed(1), y: pick.sy.toFixed(1), "text-anchor": pick.anchor }, word);
    layer.append(el);
    return el;
  }

  // ---------- mapping the space: a few real words placed on the court ----------
  // The jack's nearest neighbours, plus "bridge" words that sit between the start and the jack,
  // each drawn where a ball would stop if it landed exactly on that word. Few and faint, so the
  // court stays readable. Shown after a round (and on request in Practice and the tutorial).
  function mapWords(end) {
    if (end.map) return end.map;
    const sp = G.space, T = sp.row(end.target), S = sp.row(end.start);
    const fresh = (w, taken) => !taken.includes(w) && ![end.start, end.target, ...taken].some((x) => B.related(w, x));
    const pick = (vec, k, taken) => sp.survey(vec, end.target, [end.start, end.target], k + 10).near
      .filter((w) => fresh(w, taken)).slice(0, k);
    const near = pick(T, 5, []);
    const mid = Float32Array.from(S, (v, i) => v + T[i]);
    const bridge = pick(mid, 3, near);
    end.map = [...near.map((w) => ({ word: w, kind: "near" })), ...bridge.map((w) => ({ word: w, kind: "bridge" }))]
      .map((m) => ({ ...m, place: end.basis.place(sp.row(m.word)), rank: sp.survey(sp.row(m.word), end.target, [m.word], 1).rank }));
    return end.map;
  }
  const mapAllowed = (end) => end.done || end.kind === "practice" || end.kind === "tutorial";
  const mapShown = (end) => mapAllowed(end) && (end.showMap !== undefined ? end.showMap : end.done);
  function drawMap(end, layer) {
    const shownWords = new Set(courtEls.labelled.map((l) => l.word));
    for (const m of mapWords(end)) {
      if (shownWords.has(m.word)) continue; // already on the court as where a ball landed
      const { x, y } = toXY(m.place, m.rank);
      const dot = circleBox(x, y, 3);
      if (courtEls.boxes.some((b) => overlaps(b, dot))) continue;
      if (!placeText(layer, x, y, m.word, 12.5 * labelBoost, `map-word ${m.kind}`, false, 5)) continue;
      courtEls.boxes.push(dot);
      layer.append(s("circle", { class: `map-dot ${m.kind}`, cx: x.toFixed(1), cy: y.toFixed(1), r: 2.6 }));
    }
  }

  function ballNode(b) {
    const g = s("g", { class: "ball" });
    g.append(s("ellipse", { class: "shadow", cx: 2, cy: 10, rx: 12, ry: 4, style: "fill:#000;opacity:.22" }));
    g.append(s("circle", { r: 12.5, style: `fill:var(--${b.side});stroke:rgba(0,0,0,.35);stroke-width:1` }));
    g.append(s("circle", { r: 12.5, fill: "url(#shine)" }));
    g.append(s("text", { class: "ball-num", "text-anchor": "middle", y: 4 }, String(b.n)));
    return g;
  }
  /** The path a ball took. Every path starts at the dashed circle, as every throw does. */
  function drawTrail(b) {
    const from = toXY({ theta: 0 }, courtEls.end.startRank), to = toXY(b.place, b.rank);
    const cx = (from.x + to.x) / 2 + (to.x - from.x) * 0.36, cy = (from.y + to.y) / 2; // the curve animateBall rolls along
    courtEls.trails.append(s("path", { class: "trail", style: `stroke:var(--${b.side})`,
      d: `M${from.x.toFixed(1)} ${from.y.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${to.x.toFixed(1)} ${to.y.toFixed(1)}` }));
  }
  function drawBall(b) {
    drawTrail(b);
    const { x, y } = toXY(b.place, b.rank);
    const g = ballNode(b);
    g.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)})`);
    courtEls.balls.append(g);
    courtEls.boxes.push(circleBox(x, y, 13));
    return g;
  }
  /** The word where a ball stopped. One label per word per area; `force` for the ball just thrown. */
  function drawLabel(b, force) {
    const { x, y } = toXY(b.place, b.rank);
    const word = b.near[0];
    if (courtEls.labelled.some((l) => l.word === word && Math.hypot(l.x - x, l.y - y) < 90)) return;
    if (placeText(courtEls.labels, x, y, word, 15.5 * labelBoost, "ball-label", force)) courtEls.labelled.push({ word, x, y });
  }
  function drawMeasure(end) {
    const m = courtEls.measure;
    m.replaceChildren();
    const best = bestBall(end);
    // Solo, wait for the end of the round: a line from ball to jack looks like the next throw's path.
    if (!best || (SOLO.includes(end.kind) && !end.done)) return;
    const { x, y } = toXY(best.place, best.rank);
    m.append(s("line", { class: "measure", x1: JX, y1: JY, x2: x, y2: y }));
  }
  function drawGhost(end) {
    const sc = G.space.score(end.start, end.target, end.par.tiles);
    const { x, y } = toXY(end.basis.place(sc.vec), sc.rank);
    courtEls.ghosts.replaceChildren(s("circle", { cx: x, cy: y, r: 12.5, style: "fill:none;stroke:var(--chalk);stroke-width:2;stroke-dasharray:4 3" }));
    placeText(courtEls.ghosts, x, y, "par", 11 * labelBoost, "ghost-label", true);
  }
  /** The "try your own words" ball: dashed, with where it stopped. */
  function drawWhatIf(end) {
    const w = end.whatIf;
    const { x, y } = toXY(end.basis.place(w.vec), w.rank);
    courtEls.ghosts.append(s("circle", { class: "whatif", cx: x, cy: y, r: 12.5 }));
    courtEls.boxes.push(circleBox(x, y, 13));
    placeText(courtEls.ghosts, x, y, "your idea: " + w.near[0], 13 * labelBoost, "whatif-label", true);
  }

  function animateBall(b) {
    return new Promise((resolve) => {
      const to = toXY(b.place, b.rank);
      const from = toXY({ theta: 0 }, courtEls.end.startRank);
      const SX = from.x, SY = from.y;
      const g = ballNode(b);
      courtEls.balls.append(g);
      const shadow = g.querySelector(".shadow");
      // bocce contact: the ball comes to rest touching another ball
      const touches = courtEls.end.balls.some((o) => o !== b && !o.pending &&
        Math.hypot(toXY(o.place, o.rank).x - to.x, toXY(o.place, o.rank).y - to.y) < 27);
      courtEls.boxes.push(circleBox(to.x, to.y, 13));
      if (reduceMotion) {
        sfx.roll(0, 0.1);
        g.setAttribute("transform", `translate(${to.x} ${to.y})`);
        drawLabel(b, true);
        return resolve();
      }
      const dur = 950, t0 = performance.now();
      sfx.roll(dur * 0.5 / 1000, dur / 1000);
      const bend = (to.x - SX) * 0.18;
      const step = (now) => {
        const t = Math.min(1, (now - t0) / dur);
        const e = 1 - Math.pow(1 - t, 3);
        const x = SX + (to.x - SX) * e + bend * Math.sin(Math.PI * e);
        const y = SY + (to.y - SY) * e;
        const air = t < 0.5 ? Math.sin((Math.PI * t) / 0.5) : 0;
        g.setAttribute("transform", `translate(${x.toFixed(1)} ${(y - air * 26).toFixed(1)}) scale(${(1 + air * 0.28).toFixed(3)})`);
        shadow.setAttribute("cy", String(10 + air * 26));
        shadow.setAttribute("opacity", String(1 - air * 0.6));
        if (t < 1) requestAnimationFrame(step);
        else {
          const puff = s("circle", { class: "puff", cx: to.x, cy: to.y, r: 13, style: "transform-box:fill-box;transform-origin:center" });
          courtEls.labels.append(puff);
          puff.animate([{ transform: "scale(1)", opacity: 0.9 }, { transform: "scale(2.3)", opacity: 0 }],
            { duration: 450, easing: "ease-out" }).onfinish = () => puff.remove();
          if (touches) sfx.clack();
          drawLabel(b, true);
          resolve();
        }
      };
      requestAnimationFrame(step);
    });
  }

  // ---------- rendering the page ----------
  const main = () => $("#main");

  function render() {
    hideTip();
    for (const b of document.querySelectorAll(".modes button")) {
      b.setAttribute("aria-selected", String(b.dataset.mode === mode || (mode === "predict" && b.dataset.mode === "practice") || ((mode === "party" || mode === "chase") && b.dataset.mode === "versus")));
    }
    const focusKey = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.key : null;
    const m = main();
    if (mode === "playground") m.replaceChildren(playground.page());
    else if (mode === "predict") m.replaceChildren(renderPredictions());
    else if (mode === "tokens") m.replaceChildren(renderTokensPage());
    else if (mode === "chase") m.replaceChildren(renderChase());
    else if (mode === "puzzles" && !ends.puzzle) m.replaceChildren(renderPuzzleList());
    else if (mode === "versus" && !vs) m.replaceChildren(renderVersusSetup());
    else if (mode === "party" && !partyInRound()) m.replaceChildren(renderPartyLobby());
    else {
      const end = current();
      m.replaceChildren(h("div", { class: "table" },
        renderMatchup(end),
        h("div", { class: "court-col" }, renderScorebar(end), buildCourt(end),
          h("p", { class: "legend" },
            h("span", { class: "legend-text" }, `Dotted rings: the jack is in the ball's top 10, 100, 1,000 or 10,000 nearest ${noun()}s. `, tip("rings", "the rings"), " "),
            mapAllowed(end) && h("button", { class: "linkish", type: "button", "data-key": "map",
              onclick: () => { end.showMap = !mapShown(end); render(); } },
              mapShown(end) ? "Hide nearby words" : "Show nearby words on the court"))),
        renderBench(end)));
    }
    if (focusKey) { const el = m.querySelector(`[data-key="${CSS.escape(focusKey)}"]`); if (el) el.focus(); }
    fitDrawer();
  }
  // On phones the play panel is pinned to the bottom of the screen: leave room for it below the page,
  // and shrink the court to fit the space above it so the whole game is visible without scrolling.
  function fitDrawer() {
    const p = main().querySelector(".play");
    const pinned = !!p && getComputedStyle(p).position === "fixed";
    document.body.style.paddingBottom = pinned ? p.offsetHeight + 12 + "px" : "";
    const svg = main().querySelector("svg.court");
    if (!svg) return;
    svg.style.width = "";
    if (pinned) {
      const top = svg.getBoundingClientRect().top + scrollY;
      // Leave the Woodland link visible on a fresh court when space allows.
      const opening = !current()?.balls.length && !current()?.rack.length;
      const maxScroll = $(".woodland-tab").getBoundingClientRect().top + scrollY - 4;
      const available = innerHeight - p.offsetHeight - top - 10;
      const minimum = opening ? Math.max(165, Math.min(210, available + maxScroll)) : 210;
      const room = Math.max(minimum, available);
      svg.style.width = Math.min(svg.parentElement.clientWidth, (room * 400) / 560) + "px";
      // Small screens can run out of room, especially with a token preview.
      // Let the header scroll out of the way while keeping the court in view.
      const bounds = svg.getBoundingClientRect();
      const overlap = bounds.bottom + 6 - p.getBoundingClientRect().top;
      if (overlap > 1 && bounds.top > 0) window.scrollBy(0, Math.min(bounds.top, overlap));
    }
    const boost = Math.round(Math.max(1, Math.min(2, 340 / (svg.getBoundingClientRect().width || 400))) * 20) / 20;
    svg.style.setProperty("--lb", boost);
    if (boost !== labelBoost) {
      labelBoost = boost;
      if (!busy) requestAnimationFrame(render); // re-space the labels for the new size
    }
  }
  window.addEventListener("resize", () => { if (G) fitDrawer(); });
  function current() { return ends[mode === "puzzles" ? "puzzle" : mode]; }

  function renderScorebar(end) {
    if (end.kind === "party") {
      const st = party.state;
      const chips = st.players.filter((p) => !p.left || end.balls.some((b) => b.pid === p.id)).map((p) => {
        const theirs = end.balls.filter((b) => b.pid === p.id);
        const best = theirs.filter((b) => !b.pending).reduce((m, b) => (m && !closer(b, m) ? m : b), null);
        const left = end.perSide - theirs.length;
        return h("span", { class: `pchip ${p.left ? "gone" : ""}` },
          h("span", { class: `pip ${p.color} full`, "aria-hidden": "true" }),
          h("b", {}, p.id === party.me ? "You" : p.name), h("span", { class: "pts" }, String(st.scores[p.id] || 0)),
          best ? h("small", {}, ordinal(best.rank)) : null,
          h("span", { class: "pips", "aria-label": `${left} balls left` },
            Array.from({ length: end.perSide }, (_, i) => h("span", { class: `pip ${p.color} ${i < left ? "full" : ""}` }))));
      });
      return h("div", { class: "scorebar party" }, h("div", { class: "pchips" }, chips),
        h("span", {}, `Room ${party.code} · round ${st.round} · points in bold `, tip("party", "how room scoring works")));
    }
    if (end.kind === "versus") {
      const side = (sd) => h("span", { class: `side ${sd}` }, h("b", {}, String(vs.score[sd])), vs.names[sd],
        h("span", { class: "pips", "aria-label": `${end.perSide - ballsOf(end, sd).length} balls left` },
          Array.from({ length: end.perSide }, (_, i) => h("span", { class: `pip ${sd} ${i < end.perSide - ballsOf(end, sd).length ? "full" : ""}` }))));
      return h("div", { class: "scorebar" },
        h("div", { class: "versus-score" }, side("red"), side("blue")),
        h("span", {}, `Round ${vs.endNo} · first to ${VS_TARGET} points `, tip("versus", "how versus scoring works")));
    }
    const left = end.perSide - end.balls.length;
    const label = end.kind === "daily" ? h("span", {}, h("strong", {}, `Daily No. ${end.no}`), ` · ${end.iso}`)
      : end.kind === "puzzle" ? h("span", {}, h("strong", {}, end.puzzle.difficulty === "tokens" ? "Token puzzle" : `Puzzle ${end.puzzle.id}`),
        end.puzzle.difficulty === "tokens" ? "" : ` · ${end.puzzle.difficulty}`)
      : end.kind === "tutorial" ? h("span", {}, h("strong", {}, "Tutorial"), " · about 30 seconds")
      : h("span", {}, h("strong", {}, "Practice"), " · ", predictionButton("linkish"));
    return h("div", { class: "scorebar" }, label,
      h("span", {}, `${left} of ${end.perSide} balls left `,
        h("span", { class: "pips", "aria-hidden": "true" }, Array.from({ length: end.perSide }, (_, i) => h("span", { class: `pip red ${i < left ? "full" : ""}` })))));
  }

  function renderMatchup(end) {
    return h("div", { class: "matchup" },
      h("span", { class: "from" }, end.start), h("span", { class: "arrow", "aria-hidden": "true" }, "→"),
      h("span", { class: "to", title: "the jack (target word)" }, end.target),
      h("span", { class: "caption" },
        end.kind === "tutorial" ? "Follow the highlighted steps to make the yellow target the closest word." :
          end.balls.length && !end.done ? ["Your next throw starts from ", h("b", {}, end.start), " again, not from where a ball stopped. ", tip("start", "where throws start"), " "] :
          "Aim for yellow. Tap once for +, twice for −, again to remove. Pick up to three tiles, then Throw. ",
        end.kind !== "tutorial" && h("button", { class: "linkish", type: "button", onclick: () => guide.open() }, "Watch the slides")),
      h("span", { class: "caption small" },
        `At the start, ${q(end.target)} ranks ${ordinal(end.startRank)}. Aim for 1st. `, tip("rank", "rank"),
        !end.balls.length && [` Every throw starts from ${q(end.start)}. `, tip("start", "where throws start")]),
      asTokens(end) && h("span", { class: "caption small toks-line" }, "As GPT-2 tokens: ",
        tokenChips(" " + end.start), " → ", tokenChips(" " + end.target)));
  }

  function renderBench(end) {
    const side = nextSide(end);
    const botTurn = end.kind === "versus" && vs.opponent === "bot" && side === "blue";
    const bench = h("section", { class: "bench", "aria-label": "Your throw" });

    if (end.kind === "puzzle") bench.append(h("p", { class: "caption" }, `${end.puzzle.name}: ${end.puzzle.description}`));
    if (end.special) bench.append(h("p", { class: "caption special" }, h("b", {}, "A token court: "), `${end.special.name}. ${end.special.description}`));

    if (end.kind === "versus" && !end.done && side) {
      bench.append(h("div", { class: "turn-banner" }, h("span", { class: `pip ${side} full` }),
        botTurn ? "The bot is lining up a throw…" : `${vs.names[side]} to throw` +
          (end.balls.length && vs.opponent === "friend" ? " (pass the device)" : "") +
          (end.balls.length ? ", because they're farther from the jack." : ".")));
    }

    if (end.kind === "party" && !end.done) {
      const mineLeft = end.perSide - end.balls.filter((b) => b.pid === party.me).length;
      const waiting = partyActive().filter((p) => p.id !== party.me && end.balls.filter((b) => b.pid === p.id).length < end.perSide).map((p) => p.name);
      bench.append(h("div", { class: "turn-banner" }, h("span", { class: `pip ${myColor()} full` }),
        mineLeft ? `Everyone throws at once. You have ${mineLeft} of ${end.perSide} balls left. Other players' words stay hidden until the round ends.`
          : `All your balls are thrown. Waiting for ${listNames(waiting)}…`));
    }

    if (end.kind === "tutorial" && end.intro) {
      bench.append(h("div", { class: "play" }, h("div", { class: "coach intro" },
        h("p", {}, h("b", {}, `Can you turn ${q(end.start)} into ${q(end.target)}?`)),
        h("p", {}, "A computer has put thousands of ", noun() + "s", " on a ", explain("map", "map"), ". The closer they are in meaning and use, the closer they sit. Can you guess how it thinks?"),
        h("p", {}, "You throw from ", h("b", {}, end.start), ". Add and subtract words to push your ball towards yellow. Aim for #1, where the target is closest to your ball."),
        h("p", {}, "Watch the example with optional narration, or play it yourself with hints."),
        h("div", { class: "row" },
          h("button", { class: "primary", type: "button", "data-key": "tut-slides", onclick: () => guide.open() }, "Watch the slides"),
          h("button", { class: "ghost", type: "button", "data-key": "tut-go", onclick: () => { end.intro = false; render(); } }, "Guided round"),
          h("button", { class: "linkish", type: "button", onclick: () => switchMode("daily") }, "Skip to Daily")))));
      return bench;
    }

    if (!end.done && !(end.kind === "party" && !side && !busy)) {
      const tut = end.kind === "tutorial" && !busy ? tutorialStep(end) : null;
      const play = h("div", { class: "play" });
      if (tut) play.append(h("p", { class: "coach", role: "status" }, tut.text));

      // rack
      const rack = h("div", { class: "rack", "aria-live": "polite" }, h("span", { class: "base" }, wordFace(end, end.start)));
      if (!end.rack.length) {
        const best = SOLO.includes(end.kind) && bestBall(end);
        if (best && !busy) {
          rack.append(h("button", { type: "button", class: "linkish", "data-key": "edit-best", onclick: () => buildOn(end, best) },
            `Edit best (${rankLabel(best.rank)})`));
        } else rack.append(h("span", { class: "hint" }, "tap tiles below"));
      }
      for (const t of end.rack) {
        rack.append(h("button", { class: `chip ${t.sign > 0 ? "plus" : "minus"}`, type: "button", "data-key": "chip-" + t.word,
          title: "Tap to switch between adding and subtracting", disabled: busy || botTurn || end.kind === "tutorial",
          onclick: () => { t.sign = -t.sign; sfx.tile(t.sign); render(); } }, `${signChar(t.sign)} `, wordFace(end, t.word)));
      }
      play.append(rack);

      const throwBtn = h("button", { class: `throw ${side && side !== "red" ? side : ""} ${tut && tut.throw ? "pulse" : ""}`, type: "button", "data-key": "throw",
        disabled: busy || botTurn || !end.rack.length || (end.kind === "tutorial" && !(tut && tut.throw)),
        onclick: () => playerThrow(end, side) }, "Throw");
      play.append(h("div", { class: "actions" }, throwBtn,
        end.kind !== "tutorial" && h("button", { class: "ghost", type: "button", "data-key": "clear", disabled: busy || !end.rack.length,
          onclick: () => { end.rack = []; setStatus(""); render(); } }, "Clear"),
        end.kind === "practice" && h("button", { class: "ghost", type: "button", "data-key": "redeal",
          disabled: busy, onclick: () => { ends.practice = dealPractice(); setStatus(""); render(); } }, "New court"),
        (end.kind === "puzzle" || end.kind === "practice") && h("button", { class: "ghost", type: "button", "data-key": "hint", disabled: busy,
          onclick: () => { end.showHint = true; statusMsg = { text: "", warn: false }; render(); } }, "Hint"),
        end.kind === "puzzle" && h("button", { class: "ghost", type: "button", "data-key": "back",
          onclick: () => { ends.puzzle = null; render(); } }, "All puzzles")));
      if (!tut) {
        const why = statusMsg.why && end.balls.includes(statusMsg.why) ? statusMsg.why : null;
        play.append(h("div", { class: `status ${statusMsg.warn ? "warn" : ""}`, role: "status" },
          end.showHint && !statusMsg.text ? hintFor(end) : statusMsg.text,
          why && " ", why && whyButton(end, why, "Why?")));
      }

      // hand
      const hand = h("div", { class: "hand", role: "group", "aria-label": "Your tiles" });
      const words = end.wildWord ? [...end.hand, end.wildWord] : end.hand;
      for (const w of words) {
        const inRack = end.rack.find((t) => t.word === w);
        const cls = inRack ? (inRack.sign > 0 ? "plus" : "minus") : "";
        const wanted = tut && tut.tile === w;
        hand.append(h("button", { class: `tile ${cls} ${w === end.wildWord ? "joker" : ""} ${wanted ? "pulse" : ""} ${SET().tokens && isPiece(w) ? "piece" : ""}`, type: "button", "data-key": "tile-" + w,
          "aria-pressed": inRack ? "true" : "false", disabled: busy || botTurn || (end.kind === "tutorial" && !wanted),
          "aria-label": inRack ? `${w}, ${inRack.sign > 0 ? "added" : "subtracted"}` : w,
          onclick: () => cycleTile(end, w) },
          wordFace(end, w),
          h("span", { class: "sign", "aria-hidden": "true" }, inRack ? signChar(inRack.sign) : "")));
      }
      if (end.wild) {
        hand.append(h("button", { class: "tile joker", type: "button", "data-key": "wild", disabled: busy,
          onclick: () => { end.wildOpen = true; render(); setTimeout(() => { const i = $("#wildInput"); if (i) i.focus(); }); } },
          end.wildWord ? "change wild word" : "any word…", h("span", { class: "sign" }, "✱")));
      }
      play.append(hand);
      if (end.kind !== "tutorial" && SET().tokens) {
        if (!tokenizer && !tokensError) loadTokens(); // for the token IDs
        play.append(renderTokenCard(end));
      } else if (end.kind !== "tutorial") {
        play.append(h("p", { class: `hand-help ${tokenView ? "on" : ""}` },
          h("span", { class: "help-text" }, tokenView
            ? "AI tokens: how GPT-2 reads each word (␣ is a space). The court still uses whole words. "
            : end.balls.length ? "Try changing just one tile. Tap a sign in your throw to flip it. " :
              "Start with one tile that reminds you of the jack. You can reuse it on your next throw. "),
          h("button", { class: "linkish", type: "button", "data-key": "tokview", "aria-pressed": String(tokenView), onclick: () => setTokenView(!tokenView) },
            tokenView ? (tokenizer ? "Show words" : tokensError ? "Tokens didn't load: show words" : "Loading tokens…") : "Show as AI tokens"),
          tokenView && tokenizer ? h("span", {}, " · ", h("button", { class: "linkish", type: "button", onclick: () => switchMode("tokens") }, "What's a token?")) : null));
      }
      if (end.wild && end.wildOpen) play.append(renderWildForm(end));
      bench.append(play);
    }

    if (end.done) {
      bench.append(end.kind === "versus" ? renderVersusEnd(end) : end.kind === "tutorial" ? renderTutorialEnd(end)
        : end.kind === "party" ? renderPartyResults(end) : renderSoloEnd(end));
      if (end.kind !== "tutorial") bench.append(renderWhatIf(end));
    }
    bench.append(renderLog(end));
    return bench;
  }

  const SOLO = ["daily", "practice", "puzzle"];
  /** Put a thrown ball's tiles back in the rack, so the next throw can carry on from that one. */
  function buildOn(end, ball) {
    if (busy || end.done) return;
    end.rack = ball.tiles.map((t) => ({ ...t }));
    const wild = end.rack.find((t) => !end.hand.includes(t.word));
    if (wild) end.wildWord = wild.word;
    setStatus((end.rack.length < B.MAX_TILES ? "Add another tile, or tap a sign to flip it." : "Swap a tile, or tap a sign to flip it.") +
      ` Ball ${ball.n} stays on the court.`);
  }
  /**
   * Practice hint: the tile that leans most to the jack, and the one that leans most to the start.
   * Adding one and subtracting the other improved the rank in every sample deal we tried
   * (tests/engine.test.js), though it's rarely the best throw.
   */
  function hintFor(end) {
    if (end.puzzle) return "Hint: " + end.puzzle.hint;
    const { add, sub } = B.hint(G.space, end.start, end.target, end.hand);
    return `Hint: ${q(add)} sits closer to ${q(end.target)}, so try adding it. ${q(sub)} sits closer to ${q(end.start)}, so try subtracting it.`;
  }

  function renderWildForm(end) {
    const form = h("form", { class: "joker-form", onsubmit: (ev) => {
      ev.preventDefault();
      const w = keyOf($("#wildInput").value.trim());
      if (!G.space.has(w)) return setStatus(`"${w}" isn't on the ${SET().label} map. Try a more common word.`, true);
      if (w === end.start || w === end.target) return setStatus("The wild tile can't be the start word or the jack.", true);
      if (end.hand.includes(w)) return setStatus(`"${w}" is already in your hand.`, true);
      end.rack = end.rack.filter((t) => t.word !== end.wildWord);
      end.wildWord = w;
      end.wildOpen = false;
      setStatus(`Wild tile set to "${w}".`);
      render();
    } },
    h("label", { class: "sr", for: "wildInput" }, "Wild word"),
    h("input", { id: "wildInput", autocomplete: "off", autocapitalize: "none", spellcheck: "false", placeholder: "type any word", value: end.wildWord || "" }),
    h("button", { class: "ghost", type: "submit" }, "Use it"));
    return form;
  }

  function renderLog(end) {
    const best = bestBall(end);
    const ol = h("ol", { class: "log", "aria-label": "Throws this round" });
    if (end.balls.some((b) => !b.pending)) {
      ol.append(h("li", { class: "head", "aria-hidden": "true" }, h("span", {}),
        h("span", {}, end.kind === "party" ? "Throw → where it landed " : "Your throw → where it landed ", tip("near", "where it landed")),
        h("span", { class: "score" }, "Jack's rank ", tip("rank", "rank"))));
    }
    for (const b of [...end.balls].reverse()) {
      if (b.pending) continue;
      const t = B.tier(b.rank);
      const who = end.kind === "party" ? (b.pid === party.me ? "You: " : partyName(b.pid) + ": ") : "";
      const hidden = end.kind === "party" && !end.done && b.pid !== party.me;
      ol.append(h("li", { class: `${b === best ? "best" : ""} tier-${t.key}` },
        h("span", { class: `ballmark ${b.side}`, "aria-hidden": "true" }, String(b.n)),
        h("span", { class: "eq" }, who && h("b", { class: "who" }, who),
          hidden ? h("span", { class: "near" }, "words hidden until the round ends ") : eqText(end.start, b.tiles) + " ",
          h("span", { class: "near" }, "→ stopped near ", explain("near", b.near[0])),
          !hidden && " ", !hidden && whyButton(end, b, "why?"),
          SOLO.includes(end.kind) && !end.done && [" ", h("button", { class: "linkish why", type: "button", "data-key": "build-" + b.n, disabled: busy,
            "aria-label": `Build on ball ${b.n}`, onclick: () => buildOn(end, b) }, "build on it")]),
        h("span", { class: "score" }, h("b", {}, `#${b.rank.toLocaleString()}`),
          h("small", { class: "tierlabel", "data-tip": TIPS.tiers, tabindex: "0" }, t.label),
          h("small", { class: "sim", "data-tip": TIPS.similarity, tabindex: "0" }, `similarity ${fmt(b.sim)}`))));
    }
    return ol;
  }

  // ---------- "why did that happen?" ----------
  const rankLabel = (rank) => "#" + rank.toLocaleString();
  function readThrow(end, ball) {
    if (ball._read) return ball._read;
    const sp = G.space, { start, target } = end;
    const ex = sp.explainThrow(start, target, ball.tiles);
    const omissions = sp.withoutEach(start, target, ball.tiles);
    const leaders = ball.leaders || sp.score(start, target, ball.tiles).leaders;
    return ball._read = { ex, omissions, leaders };
  }

  function tradeoff(before, after) {
    if (after.rank === before.rank || fmt(before.sim) === fmt(after.sim)) return "";
    const up = after.sim > before.sim;
    if (up === (after.rank < before.rank)) return "";
    return ` Similarity ${up ? "rose" : "fell"} from ${fmt(before.sim)} to ${fmt(after.sim)}, yet ${up ? "more" : "fewer"} rivals finished ahead of the jack.`;
  }

  /** The throw as the numbers themselves: each word's vector as a strip, the ball, and the jack. */
  function numbersOf(end, ball) {
    const sp = G.space;
    const rows = [[end.start, sp.row(end.start), ""], ...ball.tiles.map((t) => [`${signChar(t.sign)} ${t.word}`, sp.row(t.word), ""]),
      ["= ball", sp.ball(end.start, ball.tiles), "ball"], [`jack: ${end.target}`, sp.row(end.target), "jack"]];
    const top = Math.max(...rows.map(([, v]) => Math.max(...Array.from(v, Math.abs))));
    return h("details", { class: "why-numbers" }, h("summary", {}, "See the numbers"),
      h("p", { class: "hint" }, `To the game, each word is a list of ${sp.dim} numbers, drawn here left to right: green above zero, purple below, stronger colour for bigger numbers. `,
        `The ball is the start word plus the added words minus the subtracted ones, scaled back to a standard length. The more its pattern matches the jack's, the higher the similarity.`),
      h("div", { class: "vrows" }, rows.map(([label, v, cls]) => h("div", { class: `vrow ${cls}` }, h("span", {}, label), vecStrip(v, top)))));
  }
  /** What one tile did to the rank, and which end of the court it leans to when that fits the result. */
  function tileEffect(end, ball, i) {
    const { ex, omissions } = readThrow(end, ball);
    const { tile, rank } = omissions[i], { toJack, toStart } = ex.parts[i + 1];
    const label = rank > ball.rank ? "helped" : rank < ball.rank ? "hurt" : "left the rank unchanged";
    const start = q(end.start), jack = q(end.target);
    const nearJack = `It sits closer to ${jack} than to ${start}`, nearStart = `It sits closer to ${start} than to ${jack}`;
    let reason = "";
    if (label === "helped") reason = tile.sign > 0 ? toJack > toStart && nearJack + "." : toStart > toJack && nearStart + ", so taking it away moved you off the start.";
    if (label === "hurt") reason = tile.sign > 0 ? toStart > toJack && nearStart + ", so it held you back." : toJack > toStart && nearJack + ", so taking it away pushed you off target.";
    return { label, reason: reason || "" };
  }
  function whySummary(end, ball) {
    const { omissions } = readThrow(end, ball);
    return omissions.map(({ tile, rank }, i) => {
      const { label, reason } = tileEffect(end, ball, i);
      return `${signChar(tile.sign)} ${tile.word} ${label}${rank === ball.rank ? "" : ` (${rankLabel(rank)} without it, ${rankLabel(ball.rank)} with it)`}. ${reason}`.trim();
    }).join("\n") + "\nClick for more.";
  }
  function whyButton(end, ball, label) {
    const b = h("button", { class: "linkish why", type: "button", "data-tip": "", onclick: (e) => { e.stopPropagation(); hideTip(); openWhy(end, ball); } }, label);
    b.tipText = () => whySummary(end, ball);
    return b;
  }
  function openWhy(end, ball) {
    const { ex, omissions, leaders } = readThrow(end, ball);
    const { start, target } = end;
    const maxPush = Math.max(...ex.parts.map((p) => Math.abs(p.push)), 0.01);
    const startRank = end.startRank ?? G.space.survey(G.space.row(start), target, [start]).rank;
    const body = $("#whyBody");
    body.replaceChildren(
      h("p", { class: "why-eq" }, h("b", {}, eqText(start, ball.tiles))),
      h("p", {}, startRank === ball.rank ? `The jack ${q(target)} stayed ${ordinal(ball.rank)}. ` :
        `The jack ${q(target)} went from ${ordinal(startRank)} to ${ordinal(ball.rank)}. `,
        ball.rank === 1 ? "Bacio! Nothing finished ahead of it." :
          `${leaders.slice(0, ball.rank - 1).map(q).join(", ")} finished ahead of it.`),
      h("h3", {}, "What if you left one tile out?"),
      h("ul", { class: "why-edits" }, omissions.map((without, i) => {
        const { tile, rank } = without;
        const { label, reason } = tileEffect(end, ball, i);
        return h("li", {}, h("b", {}, `${signChar(tile.sign)} ${tile.word}`), ` ${label}. `,
          rank === ball.rank ? `Both throws rank ${rankLabel(rank)}.` :
            `Without it, ${rankLabel(rank)}. With it, ${rankLabel(ball.rank)}.`, reason && " " + reason, tradeoff(without, ball));
      })),
      h("p", { class: "hint" }, "Each replay keeps the other tiles fixed. Rank counts every rival ahead of the jack, plus one. The start and the tiles used in that replay sit out."),
      h("details", {}, h("summary", {}, `How the similarity adds up (${fmt(ball.sim)})`),
        h("ul", { class: "why-parts" }, ex.parts.map((p) => h("li", {},
          h("span", { class: "why-bar", "aria-hidden": "true" },
            h("i", { class: p.push >= 0 ? "pos" : "neg", style: `width:${Math.round(Math.abs(p.push) / maxPush * 100)}%` })),
          h("span", {}, `${p.isStart ? "Start" : signChar(p.sign)} ${p.word} contributes ${fmt(p.push)} (similarity to ${target} is ${fmt(p.toJack)}).`)))),
        h("p", {}, "These shares add up to similarity before rounding. Dropping a tile changes the ball’s length and the other shares, too.")),
      numbersOf(end, ball),
      h("div", { class: "why-caveat" },
        h("p", {}, "We can replay a throw exactly. Why the map puts two words close together is harder to tell."),
        h("button", { class: "linkish", type: "button", onclick: () => { $("#why").close(); $("#interp").showModal(); } },
          "Why can’t it explain itself?")));
    $("#why").showModal();
    $("#why").scrollTop = 0;
  }

  // ---------- Call the shot: predict a single edit, then compare maps ----------
  function predictionButton(cls) {
    return h("button", { type: "button", class: cls, disabled: busy, onclick: () => switchMode("predict") }, "Call the shot");
  }

  function newPredictions(remaining = []) {
    const rand = B.rng(Math.random() * 0x100000000);
    const deck = remaining.length ? remaining : rand.shuffle(B.shots.slice());
    return { cards: deck.slice(0, 5), remaining: deck.slice(5), index: 0, score: 0, streak: 0, rand };
  }

  function predictionCard(game) {
    const spec = game.cards[game.index];
    const pair = B.shotPair(G.space, spec, SET().tokens);
    const [one, two] = pair.balls;
    return { ...pair, spec, order: game.rand.shuffle([one, two]), winner: closer(one, two) ? one : two };
  }

  // Load other maps only on request. Stay on the same card and leave all game state alone.
  async function compareShots(card) {
    card.loading = true;
    render();
    try {
      card.comparison = await Promise.all(Object.entries(WORD_SETS).map(async ([key, ws]) => {
        const { space } = await fetchWordSet(key);
        const [one, two] = B.shotPair(space, card.spec, ws.tokens).balls;
        return { name: ws.name, one: one.rank, two: two.rank };
      }));
    } catch {
      card.failed = true;
    } finally {
      card.loading = false;
      if (mode === "predict" && ends.predict?.card === card) {
        render();
        $(".predictions table")?.scrollIntoView({ block: "nearest" });
      }
    }
  }

  function renderPredictions() {
    const game = ends.predict ||= newPredictions();
    const card = game.card ||= predictionCard(game);
    const { start, target, winner, choice, spec } = card;
    const [one, two] = card.balls;
    const edit = two.tiles[1], move = `${edit.sign > 0 ? "Adding" : "Subtracting"} ${q(edit.word)}`;
    const last = game.index === game.cards.length - 1;
    const panel = h("section", { class: "setup predictions", "aria-label": "Call the shot" },
      h("div", { class: "shot-board" },
        h("div", { class: "shot-line" }, h("h2", {}, "Call the shot"), h("span", {}, `${game.index + 1} / ${game.cards.length}`)),
        h("div", { class: "shot-line" }, SET().name, h("span", {}, `${game.score} right · ${game.streak} in a row`))),
      h("h3", {}, "Which throw gets closer to ", h("mark", {}, target), "?"),
      h("p", {}, spec[4]),
      h("p", { class: "hint" }, "Pick the throw that gets the target nearest to #1.", SET().tokens && " ␣ marks a space."));
    for (const ball of card.order) {
      const win = ball === winner;
      const item = h(choice ? "div" : "button", choice ? { class: `shot ${win ? "winner" : ""}` } :
        { class: "shot", type: "button", onclick: () => {
          if (card.choice) return;
          card.choice = ball;
          if (win) { game.score++; game.streak++; sfx.win(); } else { game.streak = 0; sfx.nope(); }
          render();
          $(".shot-next").focus();
        } }, h("span", {}, eqText(start, ball.tiles)),
        choice && h("b", {}, rankLabel(ball.rank)));
      if (choice) item.append(h("small", {}, win ? "Winner" : "Runner-up", choice === ball ? " · Your pick" : "",
        " · ", whyButton(card, ball, "Why?")));
      panel.append(item);
    }
    if (choice) {
      const diff = tradeoff(one, two);
      panel.append(h("p", { class: "shot-result", role: "status" },
        h("b", {}, choice === winner ? "You called it! " : "The other throw wins. "),
        `${move} moved ${q(target)} from ${ordinal(one.rank)} to ${ordinal(two.rank)}.`,
        diff || ` The nearest ${noun()} ${one.leaders[0] === two.leaders[0] ? "stayed " + q(one.leaders[0]) : "changed from " + q(one.leaders[0]) + " to " + q(two.leaders[0])}.`,
        last && h("strong", {}, ` Final score ${game.score}/${game.cards.length}.`)));
      panel.append(h("div", { class: "row" },
        h("button", { type: "button", class: "primary shot-next", onclick: () => {
          if (last) ends.predict = newPredictions(game.remaining);
          else { game.index++; game.card = null; }
          render();
          $(".shot").focus({ preventScroll: true });
          $(".predictions").scrollIntoView({ block: "nearest" });
        } }, last ? "Play again" : "Next shot"),
        !card.comparison && h("button", { type: "button", disabled: card.loading, onclick: () => compareShots(card) },
          card.loading ? "Loading maps…" : card.failed ? "Couldn’t load maps. Retry" : "Compare maps")));
      if (card.comparison) panel.append(h("p", { class: "hint" },
        "Read across each row. The maps have different vocabularies. Gold marks the better throw on each one."), h("table", {},
        h("caption", {}, `Rank of ${q(spec[1])} on each map`),
        h("thead", {}, h("tr", {}, ["Map", `+ ${spec[2]}`, `+ ${spec[2]} ${signChar(edit.sign)} ${spec[3].slice(1)}`].map((v) => h("th", { scope: "col" }, v)))),
        h("tbody", {}, card.comparison.map(({ name, one, two }) => h("tr", {},
          h("th", { scope: "row" }, name), [one, two].map((r) => h("td", {}, r === Math.min(one, two) ? h("mark", {}, rankLabel(r)) : rankLabel(r))))))));
    }
    panel.append(h("div", { class: "row" },
      h("button", { type: "button", class: "back-court", onclick: () => switchMode("practice") }, "Go to Practice"),
      h("button", { type: "button", class: "back-court", onclick: () => switchMode("playground") }, "Try the map playground")));
    return panel;
  }

  function renderTutorialEnd(end) {
    const best = bestBall(end);
    store.set("tutorialDone", true);
    return h("div", { class: "endcard", role: "region", "aria-label": "Tutorial done" },
      h("h2", {}, best.rank === 1 ? "Bacio! A perfect throw." : "Nice throw."),
      h("p", {}, `${eqText(end.start, best.tiles)} landed ${best.rank === 1 ? "right by" : "near"} ${q(end.target)}. `,
        best.rank === 1 ? `It's now the nearest ${noun()} to your ball. (Bacio is Italian for "kiss": a ball touching the jack.)` : ""),
      h("p", {}, "That's the whole game. Each round you get a start word, a jack and nine words to throw with:"),
      h("ul", {},
        h("li", {}, "Add words that point toward the jack."),
        h("li", {}, "Subtract words that drag you back toward the start."),
        h("li", {}, "Every throw starts from the same word. Tap “build on it” to carry on from a throw you like."),
        h("li", {}, "You get four balls. Your best one counts.")),
      h("p", {}, "Try changing one tile at a time. Tap Why? to see which tiles improved your rank. At the end you’ll see par, a strong throw you might beat."),
      h("div", { class: "row" },
        h("button", { type: "button", "data-key": "tut-daily", onclick: () => switchMode("daily") }, "Play today's court"),
        h("button", { class: "alt", type: "button", onclick: () => switchMode("practice") }, "Practice"), predictionButton("alt")));
  }

  function renderSoloEnd(end) {
    const best = bestBall(end);
    const par = end.par;
    const { progress, stars } = B.roundResult(end.startRank, best.rank, par?.rank);
    const head = best.rank === 1 ? "Bacio! A perfect throw." : ["A rough round", "A decent round", "A fine round", "Three stars!"][stars];
    if (end.kind === "puzzle") {
      const k = "puzzle:" + end.puzzle.id;
      if (stars > store.get(k, 0)) store.set(k, stars);
    }
    const around = G.space.survey(G.space.row(end.target), end.target, [end.target], 8).near;
    const card = h("div", { class: "endcard", role: "region", "aria-label": "Round summary" },
      h("h2", {}, head),
      h("div", { class: "stars-row", "aria-label": `${stars} of 3 stars` },
        [0, 1, 2].map((i) => h("span", { class: i < stars ? "" : "off" }, "●"))),
      h("p", {}, best.rank === 1
        ? `Your best ball made ${q(end.target)} the nearest ${noun()} of all: 1st. `
        : `With your best ball, ${q(end.target)} was the ${ordinal(best.rank)} nearest ${noun()}. `,
        `It started ${ordinal(end.startRank)}. `, tip("rank", "rank")),
      par && h("p", {}, closer(best, par) ? (best.rank === par.rank ? "You beat par on the similarity tiebreak." : "You beat par!")
        : best.rank === par.rank ? "You matched par’s rank."
        : progress ? `You covered ${Math.floor(progress * 100)}% of the distance to par on the court.` : "Par was closer.", " ", tip("par", "par")),
      progress !== null && h("div", { class: "meter", "aria-hidden": "true" }, h("i", { style: `width:${progress * 100}%` })),
      progress !== null && h("div", { class: "meter-ends", "aria-hidden": "true" }, h("span", {}, `start ${rankLabel(end.startRank)}`), h("span", {}, `par ${rankLabel(par.rank)}`)),
      par && h("p", { class: "par" }, `Par · ${eqText(end.start, par.tiles)} → ${ordinal(par.rank)} `, whyButton(end, par, "Why?")),
      h("p", { class: "neighbours" }, `The ${noun()}s closest in meaning to ${q(end.target)}: ${around.join(", ")}.`),
      (end.puzzle || end.special || {}).lesson ? h("p", { class: "lesson" }, h("b", {}, "What this shows: "), (end.puzzle || end.special).lesson) : null);
    const row = h("div", { class: "row" });
    if (end.kind === "daily") {
      row.append(h("button", { type: "button", "data-key": "share", onclick: () => share(end, best) }, "Copy result"),
        h("button", { class: "alt", type: "button", onclick: () => switchMode("practice") }, "Keep practising"));
    } else if (end.kind === "practice") {
      row.append(h("button", { type: "button", "data-key": "again", onclick: () => { ends.practice = dealPractice(); render(); } }, "Deal a new court"), predictionButton("alt"));
    } else {
      const i = G.puzzles.indexOf(end.puzzle);
      const nextP = G.puzzles[i + 1];
      if (nextP) row.append(h("button", { type: "button", "data-key": "nextpz", onclick: () => { ends.puzzle = dealPuzzle(nextP); render(); } }, "Next puzzle"));
      row.append(h("button", { class: "alt", type: "button", onclick: () => { ends.puzzle = dealPuzzle(end.puzzle); render(); } }, "Replay"),
        h("button", { class: "alt", type: "button", onclick: () => { ends.puzzle = null; render(); } }, "All puzzles"));
    }
    card.append(row);
    if (end.kind === "daily" && statusMsg.share) card.append(h("p", { role: "status" }, statusMsg.text));
    return card;
  }

  async function share(end, best) {
    const dots = { bacio: "🟡", close: "🟢", hunt: "🟤", wide: "⚪", lost: "⚫" };
    const text = [`Word Bocce · Daily No. ${end.no} · ${WORD_SETS[end.set].name}`, `${end.start} → ${end.target}`,
      end.balls.map((b) => dots[B.tier(b.rank).key]).join("") + `  best #${best.rank}` + (end.par ? ` · par #${end.par.rank}` : ""),
      SHARE_URL].join("\n");
    try {
      await navigator.clipboard.writeText(text);
      statusMsg = { text: "Result copied. Paste it anywhere.", share: true };
    } catch (e) {
      statusMsg = { text: "Copy manually · " + text.replace(/\n/g, " · "), share: true };
    }
    render();
  }

  // ---------- "try your own words": explore after a round, and suggest better tiles ----------
  // Any in-vocabulary words, not just the hand. Suggestions are saved with the court they belong
  // to, so the deal logic and the puzzles can be tuned from what players wished they'd had.
  const SUGGEST_KEY = "suggestions";
  // Where suggestions are sent: the game server's /api/suggestions. When the page is served by that
  // server (the Linode, port 8000) it's the same origin; from GitHub Pages it must be an HTTPS address.
  // Until one answers, suggestions wait in this browser and are retried on later visits.
  const FEEDBACK_ORIGINS = {
    "wordbocce.davidreinstein.org": "https://45-79-160-157.sslip.io",
    "daaronr.github.io": "https://45-79-160-157.sslip.io",
  };
  const feedbackURL = () => {
    if (window.WORD_BOCCE_API !== undefined) return window.WORD_BOCCE_API && window.WORD_BOCCE_API + "/api/suggestions";
    if (location.port === "8000" || location.hostname.endsWith("sslip.io")) return "/api/suggestions";
    return FEEDBACK_ORIGINS[location.hostname] ? FEEDBACK_ORIGINS[location.hostname] + "/api/suggestions" : null;
  };
  function clientId() {
    let id = store.get("clientId", "");
    if (!id) { id = Math.random().toString(36).slice(2, 12); store.set("clientId", id); }
    return id;
  }
  let flushing = false;
  /** Send any suggestions not yet delivered. Returns true if all are delivered. */
  async function flushSuggestions() {
    const url = feedbackURL();
    if (!url || flushing) return false;
    flushing = true;
    try {
      const list = store.get(SUGGEST_KEY, []);
      for (const sg of list) {
        if (sg.sent) continue;
        const ctl = new AbortController();
        const timer = setTimeout(() => ctl.abort(), 8000);
        try {
          const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...sg, client: clientId() }), signal: ctl.signal });
          if (r.ok || r.status === 422) sg.sent = true; // 422: malformed, never going to succeed
          else break;
        } catch (e) { break; } finally { clearTimeout(timer); }
      }
      store.set(SUGGEST_KEY, list);
      return list.every((sg) => sg.sent);
    } finally { flushing = false; }
  }
  function parseThrow(text) {
    const tiles = [];
    const re = /([+\-−–])?\s*(␣?[a-z][a-z'-]*)/gi;
    let m;
    while ((m = re.exec(text)) && tiles.length < 4) {
      const word = keyOf(m[2]);
      if (!tiles.some((t) => t.word === word)) tiles.push({ word, sign: m[1] && m[1] !== "+" ? -1 : 1 });
    }
    return tiles;
  }
  function renderWhatIf(end) {
    const w = end.whatIf;
    const best = end.kind === "party" ? end.balls.filter((b) => b.pid === party.me).reduce((m, b) => (m && !closer(b, m) ? m : b), null) : bestBall(end);
    const box = h("section", { class: "whatif-box", "aria-label": "Try your own words" },
      h("h3", {}, "Try your own words"),
      h("p", { class: "hint" }, `Wish you'd had other words? Type any throw, like “+ ears − hear”, to see where it would have landed.`));
    const form = h("form", { class: "joker-form", onsubmit: (ev) => {
      ev.preventDefault();
      const text = form.querySelector("input").value;
      const tiles = parseThrow(text);
      const missing = tiles.filter((t) => !G.space.has(t.word)).map((t) => t.word);
      if (!tiles.length) { end.whatIfError = "Type one to four words, each with + or − in front."; return render(); }
      if (missing.length) { end.whatIfError = `Not on the ${SET().label} map: ${missing.join(", ")}. Try a more common word.`; return render(); }
      if (tiles.some((t) => t.word === end.start || t.word === end.target)) { end.whatIfError = "Leave out the start word and the jack."; return render(); }
      const sc = G.space.score(end.start, end.target, tiles);
      end.whatIf = { text, tiles, rank: sc.rank, sim: sc.sim, near: sc.near, leaders: sc.leaders, vec: sc.vec };
      end.whatIfError = "";
      end.whatIfSaved = false;
      render();
    } },
    h("label", { class: "sr", for: "whatIfInput" }, "Your throw"),
    h("input", { id: "whatIfInput", "data-key": "whatif-input", autocomplete: "off", autocapitalize: "none", spellcheck: "false",
      placeholder: "+ ears − hear", value: w ? w.text : "" }),
    h("button", { class: "ghost", type: "submit", "data-key": "whatif-go" }, "Try it"));
    box.append(form);
    if (end.whatIfError) box.append(h("p", { class: "status warn" }, end.whatIfError));
    if (w) {
      const vsBest = best ? (w.rank < best.rank ? " Better than your best ball" : w.rank === best.rank ? " Level with your best ball" : " Not as close as your best ball") + ` (${ordinal(best.rank)}).` : "";
      box.append(h("p", { class: "whatif-result" }, h("b", {}, eqText(end.start, w.tiles)), ` lands near ${q(w.near[0])}. `,
        `${q(end.target)} would be the ${ordinal(w.rank)} nearest ${noun()}.${vsBest} It's the dashed purple ball on the court. `, whyButton(end, w, "Why?")));
      const outside = w.tiles.filter((t) => !end.hand.includes(t.word)).map((t) => t.word);
      if (outside.length && !end.whatIfSaved) {
        box.append(h("p", {}, `Would having ${outside.map(q).join(" and ")} among the words have made this court more fun?`),
          h("label", { class: "sr", for: "whatIfNote" }, "Note (optional)"),
          h("input", { id: "whatIfNote", class: "note", "data-key": "whatif-note", maxlength: 300, autocomplete: "off",
            placeholder: "Anything else? (optional)" }),
          h("div", { class: "row" },
            h("button", { class: "ghost", type: "button", "data-key": "fun-yes", onclick: () => saveSuggestion(end, outside, "more fun") }, "Yes, more fun"),
            h("button", { class: "ghost", type: "button", "data-key": "fun-same", onclick: () => saveSuggestion(end, outside, "about the same") }, "About the same"),
            h("button", { class: "ghost", type: "button", "data-key": "fun-no", onclick: () => saveSuggestion(end, outside, "too easy or odd") }, "No: too easy, or odd")));
      }
      if (end.whatIfSaved) {
        box.append(h("p", { class: "hint" }, end.whatIfSaved === "sent"
          ? "Thanks, sent. Suggestions like this are used to improve the word lists."
          : end.whatIfSaved === "sending" ? "Thanks, sending…"
          : "Thanks, noted. It's saved on this device and will be sent next time the game can reach its server."));
      }
    }
    return box;
  }
  async function saveSuggestion(end, words, verdict) {
    const w = end.whatIf;
    const note = (($("#whatIfNote") || {}).value || "").trim().slice(0, 300);
    const list = store.get(SUGGEST_KEY, []);
    list.push({ at: new Date().toISOString(), kind: end.kind, seed: end.seed, start: end.start, target: end.target, hand: end.hand,
      throw: w.tiles, rank: w.rank, bestRank: (bestBall(end) || {}).rank || null, words, verdict, note, sent: false });
    // Keep at most 200, dropping delivered ones first.
    while (list.length > 200) list.splice(Math.max(0, list.findIndex((sg) => sg.sent)), 1);
    store.set(SUGGEST_KEY, list);
    end.whatIfSaved = feedbackURL() ? "sending" : "kept";
    render();
    if (end.whatIfSaved === "sending") { end.whatIfSaved = (await flushSuggestions()) ? "sent" : "kept"; render(); }
  }

  // ---------- actions ----------
  function setStatus(text, warn) { statusMsg = { text, warn: !!warn }; if (text) render(); }

  function cycleTile(end, w) {
    if (busy || end.done) return;
    end.focus = w; // the token map shows this tile's neighbourhood
    const i = end.rack.findIndex((t) => t.word === w);
    if (i < 0) {
      if (end.rack.length >= B.MAX_TILES) {
        sfx.nope();
        setStatus("Three tiles per throw. Tap a lit tile to change it.", true);
        const again = main().querySelector(`[data-key="${CSS.escape("tile-" + w)}"]`);
        if (again) again.classList.add("shake");
        return;
      }
      end.rack.push({ word: w, sign: 1 });
      sfx.tile(1);
    } else if (end.rack[i].sign > 0) { end.rack[i].sign = -1; sfx.tile(-1); }
    else { end.rack.splice(i, 1); sfx.untile(); }
    statusMsg = { text: "", warn: false };
    render();
  }

  async function playerThrow(end, side) {
    if (busy || !end.rack.length || !side) return;
    await throwBall(end, side, end.rack.map((t) => ({ ...t })));
  }

  async function throwBall(end, side, tiles) {
    const key = tileKey(tiles);
    // In an online room players can't see each other's words, so only your own throws must differ.
    const taken = end.kind === "party" ? end.balls.filter((b) => b.pid === party.me) : end.balls;
    if (taken.some((b) => tileKey(b.tiles) === key)) {
      sfx.nope();
      return setStatus("That exact throw is already on the court. Change a tile or a sign.", true);
    }
    busy = true;
    statusMsg = { text: "", warn: false };
    const mine = ballsOf(end, side);
    const before = mine.length ? Math.min(...mine.map((b) => b.rank)) : end.startRank;
    const ball = placeBall(end, side, tiles);
    ball.pending = true;
    if (end.kind === "party") {
      // Show it rolling straight away; the host's echo of this throw is matched by key, not re-added.
      ball.pid = party.me;
      ball.key = party.me + ":" + mine.length;
      partySendThrow(tiles);
    }
    end.rack = [];
    render();
    await animateBall(ball);
    ball.pending = false;
    busy = false;
    if (end.kind === "daily") store.set(WORD_SETS[end.set].dailyKey + end.iso, end.balls.map((b) => b.tiles));
    if (ball.rank === 1) sfx.bacio();
    const verdict = ball.rank < before ? "Closer!" : ball.rank === before ? "Same rank." : "Further away.";
    statusMsg = { text: ball.rank === 1
      ? `Bacio! ${q(end.target)} is the nearest ${noun()} to ball ${ball.n}.`
      : `${verdict} ${q(end.target)} ranks ${ordinal(ball.rank)}. ` +
        (mine.length ? `Previous best ${rankLabel(before)}.` : `Started at ${rankLabel(before)}.`) + ` It stopped near ${q(ball.near[0])}.`, warn: false, why: ball };
    if (end.kind === "tutorial") statusMsg = { text: "", warn: false };
    if (end.kind === "party") {
      // Other players' throws that arrived while this ball was rolling.
      if (party && party.queued) return applyPartyState(party.state);
      return render();
    }
    if (!nextSide(end)) finishEnd(end);
    render();
    // On a phone the result card sits below the court, out of sight: bring it up.
    if (end.done) { const card = main().querySelector(".endcard"); if (card) card.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" }); }
    maybeBot();
  }

  function finishEnd(end) {
    end.done = true;
    end.showMap = undefined; // nearby words come up at the end, whatever was chosen during play
    if (end.kind === "versus") {
      const r = bestOf(end, "red"), b = bestOf(end, "blue");
      const winner = closer(b, r) ? "blue" : "red";
      const loserBest = winner === "red" ? b : r;
      const pts = ballsOf(end, winner).filter((x) => closer(x, loserBest)).length;
      vs.score[winner] += pts;
      vs.first = winner;
      end.result = { winner, pts };
      if (vs.score[winner] >= VS_TARGET) vs.over = true;
      // Against the bot, blue winning is a loss for you; two humans on one device always get the fanfare.
      setTimeout(vs.opponent === "bot" && winner === "blue" ? sfx.lose : sfx.win, 700);
    } else {
      setTimeout(bestBall(end).rank <= 10 ? sfx.win : sfx.lose, 700);
    }
  }

  // ---------- versus ----------
  function renderVersusSetup() {
    const start = (opponent, level) => {
      vs = { opponent, level, score: { red: 0, blue: 0 }, endNo: 1, first: "red", over: false,
        names: opponent === "bot" ? { red: "You", blue: "Bot" } : { red: "Red", blue: "Blue" } };
      ends.versus = dealVersus();
      render();
    };
    return h("div", { class: "setup" },
      h("h2", {}, "Versus"),
      h("p", {}, `Red and Blue share one hand of tiles and get ${VS_BALLS} balls each per round. Whoever is farther from the jack throws next. When the balls are gone, the closer side scores one point for every ball that beats the other side's best. First to ${VS_TARGET} points wins.`),
      h("div", { class: "row" },
        h("button", { class: "primary", type: "button", onclick: () => start("bot", "club") }, "Play the bot"),
        h("button", { type: "button", onclick: () => start("bot", "pro") }, "Play the bot (pro)"),
        h("button", { type: "button", onclick: () => start("friend") }, "Two players, one device")),
      h("h2", {}, "Cat and mouse ", h("small", { class: "new" }, "new")),
      h("p", {}, "A chase through about 1,300 everyday things. Both start on the same word. The mouse plays describing and doing words (+ or −) to hop away; the cat plays them to land close to the mouse, and can pass for fresh cards. Played cards are used up for both, trap words blow up the cat, and every fifth turn the cat may pounce. Catch the mouse and you swap roles. At the end, tell the story of the chase."),
      h("div", { class: "row" },
        h("button", { class: "primary", type: "button", "data-key": "go-chase", onclick: () => { mode = "chase"; setHash("chase"); startChase("bot"); } }, "Play the bot"),
        h("button", { type: "button", onclick: () => { mode = "chase"; setHash("chase"); startChase("friend"); } }, "Two players, one device")),
      h("h2", {}, "Online"),
      h("p", {}, "Play friends on their own phones or computers: everyone throws at the same court at once."),
      h("div", { class: "row" },
        h("button", { class: "primary", type: "button", "data-key": "go-party", onclick: () => switchMode("party") },
          party ? `Back to room ${party.code || ""}` : "Play online with friends")));
  }

  function renderVersusEnd(end) {
    const { winner, pts } = end.result;
    const par = end.par;
    const card = h("div", { class: "endcard", role: "region", "aria-label": "Round result" },
      h("h2", {}, vs.over ? `${vs.names[winner]} ${vs.names[winner] === "You" ? "win" : "wins"} the match` : `${vs.names[winner]} ${vs.names[winner] === "You" ? "win" : "wins"} the round`),
      h("p", {}, `${pts} point${pts === 1 ? "" : "s"}: one for each ${vs.names[winner] === "You" ? "of your balls" : "ball"} closer than the other side's best. `,
        `Score: ${vs.names.red} ${vs.score.red}, ${vs.names.blue} ${vs.score.blue}.`),
      par && h("p", { class: "par" }, `Par: ${eqText(end.start, par.tiles)} `, tip("par", "par")));
    const row = h("div", { class: "row" });
    if (!vs.over) row.append(h("button", { type: "button", "data-key": "nextend", onclick: () => { vs.endNo++; ends.versus = dealVersus(); render(); maybeBot(); } }, "Next round"));
    row.append(h("button", { class: vs.over ? "" : "alt", type: "button", onclick: () => { vs = null; ends.versus = null; render(); } }, "New match"));
    card.append(row);
    return card;
  }

  async function maybeBot() {
    const end = ends.versus;
    if (mode !== "versus" || !vs || vs.opponent !== "bot" || !end || end.done || busy) return;
    if (nextSide(end) !== "blue") return;
    busy = true;
    render();
    await sleep(700);
    const used = new Set(end.balls.map((b) => tileKey(b.tiles)));
    const options = end.throws.filter((t) => !used.has(tileKey(t.tiles)));
    const reach = vs.level === "pro" ? 6 : 45;
    const pick = options[Math.floor(Math.pow(Math.random(), vs.level === "pro" ? 2 : 1.4) * Math.min(reach, options.length))];
    end.rack = pick.tiles.map((t) => ({ ...t }));
    busy = false;
    render();
    busy = true;
    await sleep(900);
    busy = false;
    if (ends.versus === end) await throwBall(end, "blue", pick.tiles);
  }

  // ---------- party: an online room where everyone plays the same court at once ----------
  // The host's browser keeps the room state and rebroadcasts it (see net.js). Deals and scores are
  // deterministic, so only the round's seed and each player's tile choices travel over the wire;
  // every browser scores the throws itself.
  const PARTY_BALLS = 3;
  const PARTY_COLORS = ["red", "blue", "green", "purple", "orange", "teal"];
  let party = null;          // { role: "host"|"guest", code, me, net, state, error, joining, closed, queued }
  let partyJoinCode = "";    // from a #room=CODE link, before joining

  const partyPlayer = (pid) => (party ? party.state.players.find((p) => p.id === pid) : null);
  const partyName = (pid) => (partyPlayer(pid) || { name: "Someone" }).name;
  const partyActive = () => (party ? party.state.players.filter((p) => !p.left) : []);
  const myColor = () => (partyPlayer(party && party.me) || { color: "red" }).color;
  const partyInRound = () => !!(party && party.state.round && ends.party && ends.party.round === party.state.round);
  const partyLink = (code) => location.href.split("#")[0] + "#room=" + code;
  const cleanName = (s) => String(s || "").replace(/\s+/g, " ").trim().slice(0, 18) || "Player";
  const listNames = (names) => (names.length <= 1 ? names.join("") : names.slice(0, -1).join(", ") + " and " + names[names.length - 1]);
  function setHash(hash) { try { history.replaceState(null, "", "#" + hash); } catch (e) { /* sandboxed */ } }

  // Scores are memoised per court and throw: the host and the results card both need them.
  const scoreMemo = new Map();
  function scoreOf(end, tiles) {
    const k = end.seed + "|" + tileKey(tiles);
    if (!scoreMemo.has(k)) { const sc = G.space.score(end.start, end.target, tiles); scoreMemo.set(k, { rank: sc.rank, sim: sc.sim }); }
    return scoreMemo.get(k);
  }
  /** Players ordered by their best ball; the winner scores a point per ball beating everyone else's best. */
  function partyStandings(st, end) {
    const byPid = new Map();
    for (const t of st.throws) {
      const sc = { ...scoreOf(end, t.tiles), tiles: t.tiles };
      const cur = byPid.get(t.pid);
      if (!cur || closer(sc, cur)) byPid.set(t.pid, sc);
    }
    const rows = [...byPid].map(([pid, best]) => ({ pid, best })).sort((a, b) => (closer(a.best, b.best) ? -1 : closer(b.best, a.best) ? 1 : 0));
    if (!rows.length) return { rows, winner: null, pts: 0 };
    const winner = rows[0].pid;
    const pts = rows.length > 1 ? st.throws.filter((t) => t.pid === winner && closer(scoreOf(end, t.tiles), rows[1].best)).length : 0;
    return { rows, winner, pts };
  }

  // host
  async function hostRoom(name) {
    store.set("name", name);
    party = { role: "host", me: "host", code: null, net: null, error: "",
      state: { players: [{ id: "host", name, color: PARTY_COLORS[0] }], round: 0, seed: null, vectors: wordSet, throws: [], scores: { host: 0 }, over: false, result: null } };
    render();
    try {
      party.net = await BocceNet.host({
        onOpen: (code) => { party.code = code; if (mode === "party") setHash("room=" + code); render(); },
        onJoin: () => {},
        onMessage: (pid, msg) => hostHandle(pid, msg),
        onLeave: (pid) => { const p = partyPlayer(pid); if (p) { p.left = true; hostCheckOver(); hostBroadcast(); } },
        onError: (m) => { if (party) { party.error = m; render(); } },
      });
    } catch (e) { party.error = e.message; render(); }
  }
  function hostHandle(pid, msg) {
    if (!party || !msg || typeof msg !== "object") return;
    const st = party.state;
    if (msg.t === "hello") {
      const name = cleanName(msg.name);
      let p = partyPlayer(pid);
      if (!p) {
        const used = new Set(partyActive().map((x) => x.color));
        const color = PARTY_COLORS.find((c) => !used.has(c));
        if (!color) return party.net.send(pid, { t: "full" });
        p = { id: pid, name, color };
        st.players.push(p);
        st.scores[pid] = st.scores[pid] || 0;
      } else { p.name = name; p.left = false; }
      hostBroadcast();
    } else if (msg.t === "throw") hostThrow(pid, msg);
  }
  function hostThrow(pid, msg) {
    const st = party.state;
    if (st.round !== msg.round || st.over || !partyPlayer(pid)) return;
    if (st.throws.filter((t) => t.pid === pid).length >= PARTY_BALLS) return;
    const tiles = (Array.isArray(msg.tiles) ? msg.tiles : []).slice(0, B.MAX_TILES)
      .filter((t) => t && G.space.has(String(t.word))).map((t) => ({ word: String(t.word), sign: t.sign < 0 ? -1 : 1 }));
    if (!tiles.length) return;
    st.throws.push({ pid, tiles });
    hostCheckOver();
    hostBroadcast();
  }
  function hostCheckOver() {
    const st = party.state;
    if (!st.round || st.over || !ends.party) return;
    const active = partyActive();
    if (!active.length || active.some((p) => st.throws.filter((t) => t.pid === p.id).length < PARTY_BALLS)) return;
    st.over = true;
    const { winner, pts } = partyStandings(st, ends.party);
    st.result = { winner, pts };
    if (winner) st.scores[winner] = (st.scores[winner] || 0) + pts;
  }
  function hostStartRound() {
    const st = party.state;
    st.round += 1;
    st.vectors = wordSet; // the host's current word set applies to the whole room
    st.seed = `party-${party.code}-${st.round}-${Math.random().toString(36).slice(2, 7)}`;
    st.throws = [];
    st.over = false;
    st.result = null;
    hostBroadcast();
  }
  function hostBroadcast() {
    if (!party) return;
    if (party.net) party.net.broadcast({ t: "state", state: party.state });
    applyPartyState(party.state);
  }

  // guest
  async function joinRoom(code, name) {
    store.set("name", name);
    party = { role: "guest", code: BocceNet.cleanCode(code), me: null, net: null, error: "", joining: true,
      state: { players: [], round: 0, seed: null, throws: [], scores: {}, over: false, result: null } };
    setHash("room=" + party.code);
    render();
    try {
      party.net = await BocceNet.join(party.code, {
        onOpen: (id) => { party.me = id; party.joining = false; party.net.send({ t: "hello", name }); render(); },
        onMessage: (msg) => {
          if (msg && msg.t === "state") applyPartyState(msg.state);
          else if (msg && msg.t === "full") { party.error = "That room is full (six players)."; render(); }
        },
        onClose: () => { if (party) { party.error = "The host closed the room."; party.closed = true; render(); } },
        onError: (m) => { if (party) { party.error = m; party.joining = false; render(); } },
      });
    } catch (e) { party.error = e.message; party.joining = false; render(); }
  }

  function partySendThrow(tiles) {
    const msg = { t: "throw", round: party.state.round, tiles };
    if (party.role === "host") hostThrow("host", msg);
    else party.net.send(msg);
  }

  /** Bring the court up to date with the room state: new round, new balls, round over. */
  function applyPartyState(st) {
    if (!party) return;
    party.state = st;
    if (busy) { party.queued = true; return; } // our own ball is rolling; catch up when it stops
    party.queued = false;
    const roomSet = st.vectors || "text";
    if (roomSet !== wordSet) {
      // The room plays with the host's word set: switch to it (loading it if needed), then catch up.
      if (!party.switching) {
        party.switching = true;
        loadWordSet(roomSet).then(() => { resetEnds(); party.switching = false; applyPartyState(party.state); showWordSet(); })
          .catch(() => { party.switching = false; party.error = "Couldn't load the room's word set."; render(); });
      }
      return;
    }
    let end = ends.party;
    if (st.round && (!end || end.round !== st.round || end.set !== roomSet)) {
      const d = dealFor(st.seed);
      end = ends.party = makeEnd("party", st.seed, d.start, d.target, d.hand, { sides: [], perSide: PARTY_BALLS, round: st.round });
      statusMsg = { text: "", warn: false };
    }
    let finished = false;
    if (end && end.round === st.round) {
      const count = {};
      let landed = 0;
      for (const t of st.throws) {
        const i = (count[t.pid] = (count[t.pid] || 0) + 1) - 1;
        const key = t.pid + ":" + i;
        if (end.balls.some((b) => b.key === key)) continue;
        const b = placeBall(end, (partyPlayer(t.pid) || { color: "red" }).color, t.tiles);
        b.key = key;
        b.pid = t.pid;
        landed++;
      }
      if (landed) sfx.roll(0, 0.15);
      finished = st.over && !end.done;
      end.done = !!st.over;
      if (finished) end.showMap = undefined;
      if (finished) setTimeout(st.result && st.result.winner === party.me ? sfx.win : sfx.lose, 500);
    }
    if (mode === "party") {
      render();
      if (finished) { const card = main().querySelector(".endcard"); if (card) card.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" }); }
    }
  }

  function leaveParty() {
    if (party && party.net) party.net.close();
    party = null;
    ends.party = null;
    partyJoinCode = "";
    setHash("party");
    render();
  }

  function renderPartyLobby() {
    const wrap = h("div", { class: "setup party-setup" }, h("h2", {}, "Play online with friends"));
    const nameInput = () => h("input", { id: "partyName", class: "text", "data-key": "party-name", autocomplete: "nickname", maxlength: 18,
      placeholder: "your name", value: store.get("name", "") });
    const nameVal = () => cleanName(($("#partyName") || {}).value);
    const players = () => h("ul", { class: "players" }, party.state.players.filter((p) => !p.left).map((p) =>
      h("li", {}, h("span", { class: `pip ${p.color} full`, "aria-hidden": "true" }), p.id === party.me ? `${p.name} (you)` : p.name,
        p.id === "host" ? h("small", {}, " host") : null)));

    if (!party) {
      wrap.append(
        h("p", {}, "Everyone plays the same court at the same time, each on their own phone or computer. Three balls each. You see each other's balls land; the words stay hidden until the round ends. The ball nearest the jack wins the round."),
        h("label", { for: "partyName" }, "Your name"), nameInput());
      if (partyJoinCode) {
        wrap.append(h("div", { class: "row" },
          h("button", { class: "primary", type: "button", "data-key": "party-join", onclick: () => joinRoom(partyJoinCode, nameVal()) }, `Join room ${partyJoinCode}`)),
          h("p", { class: "hint" }, "New to Word Bocce? ", h("button", { class: "linkish", type: "button", onclick: () => switchMode("tutorial") }, "Play the 30-second tutorial first"), ", then come back to this link."));
      } else {
        const codeIn = h("input", { id: "partyCode", class: "text code", "data-key": "party-code", autocomplete: "off", autocapitalize: "characters",
          maxlength: 8, placeholder: "ROOM CODE" });
        wrap.append(
          h("div", { class: "row" }, h("button", { class: "primary", type: "button", "data-key": "party-host", onclick: () => hostRoom(nameVal()) }, "Open a room")),
          h("p", { class: "or" }, "or join one:"),
          h("div", { class: "row" }, codeIn, h("button", { type: "button", "data-key": "party-join-code",
            onclick: () => { const c = BocceNet.cleanCode(codeIn.value); if (c) joinRoom(c, nameVal()); } }, "Join")));
      }
      wrap.append(h("p", { class: "hint" }, "Rooms connect browsers directly, introduced by the free PeerJS service. Nothing is stored, and the room ends when the host closes their tab."));
      return wrap;
    }

    if (party.error) {
      wrap.append(h("p", { class: "status warn" }, party.error),
        h("div", { class: "row" }, h("button", { type: "button", onclick: leaveParty }, "Back")));
      return wrap;
    }
    if (party.role === "host") {
      if (!party.code) { wrap.append(h("p", {}, "Opening a room…")); return wrap; }
      const link = partyLink(party.code);
      const linkIn = h("input", { class: "text", readonly: true, value: link, "aria-label": "Room link", onclick: (e) => e.target.select() });
      wrap.append(
        h("p", { class: "roomcode" }, "Room ", h("b", {}, party.code)),
        h("p", {}, "Send your friends this link. When everyone's in, start the round."),
        linkIn,
        h("div", { class: "row" },
          h("button", { type: "button", "data-key": "party-copy", onclick: async () => {
            try { await navigator.clipboard.writeText(link); party.copied = true; } catch (e) { linkIn.select(); }
            render();
          } }, party.copied ? "Link copied" : "Copy link"),
          navigator.share && h("button", { type: "button", onclick: () => navigator.share({ title: "Word Bocce", text: "Play Word Bocce with me:", url: link }).catch(() => {}) }, "Share…")),
        h("h3", {}, "Players"), players(),
        h("div", { class: "row" },
          h("button", { class: "primary", type: "button", "data-key": "party-start", onclick: hostStartRound },
            partyActive().length > 1 ? "Start the round" : "Start (just me for now)"),
          h("button", { type: "button", onclick: leaveParty }, "Close the room")));
    } else {
      wrap.append(party.joining ? h("p", {}, `Joining room ${party.code}…`)
        : h("p", {}, "You're in room ", h("b", {}, party.code), ". Waiting for the host to start the round."),
        h("h3", {}, "Players"), players(),
        h("div", { class: "row" }, h("button", { type: "button", onclick: leaveParty }, "Leave the room")));
    }
    return wrap;
  }

  function renderPartyResults(end) {
    const st = party.state;
    const { rows, winner, pts } = partyStandings(st, end);
    const winName = winner === party.me ? "You win" : `${partyName(winner)} wins`;
    const card = h("div", { class: "endcard", role: "region", "aria-label": "Round result" },
      h("h2", {}, rows.length ? `${winName} round ${st.round}` : "Round over"),
      rows.length > 1 && h("p", {}, `${pts} point${pts === 1 ? "" : "s"}: one for each ball closer than everyone else's best. `, tip("party", "room scoring")),
      rows.length > 1 && rows[0].best.rank === rows[1].best.rank && h("p", { class: "hint tie" },
        `Tied at ${ordinal(rows[0].best.rank)}, so the tie goes to the ball nearer in meaning: similarity ${fmt(rows[0].best.sim)} against ${fmt(rows[1].best.sim)}.`),
      h("ol", { class: "standings" }, rows.map((r) => h("li", {},
        h("span", { class: `pip ${(partyPlayer(r.pid) || { color: "red" }).color} full`, "aria-hidden": "true" }),
        h("b", {}, r.pid === party.me ? "You" : partyName(r.pid)), ` ${ordinal(r.best.rank)} · `,
        h("span", { class: "eqs" }, eqText(end.start, r.best.tiles)),
        h("small", {}, ` · ${st.scores[r.pid] || 0} pts`)))),
      end.par && h("p", { class: "par" }, `Par: ${eqText(end.start, end.par.tiles)} → ${ordinal(end.par.rank)} `, tip("par", "par")));
    const row = h("div", { class: "row" });
    if (party.role === "host") row.append(h("button", { type: "button", "data-key": "party-next", onclick: hostStartRound }, "Next round"));
    else row.append(h("span", { class: "hint" }, party.closed ? "The host has left." : "Waiting for the host to start the next round."));
    row.append(h("button", { class: "alt", type: "button", onclick: leaveParty }, party.role === "host" ? "Close the room" : "Leave"));
    card.append(row);
    return card;
  }

  window.addEventListener("beforeunload", (e) => {
    // Closing the host's tab ends the room for everyone: ask first.
    if (party && party.role === "host" && partyActive().length > 1) { e.preventDefault(); e.returnValue = ""; }
  });

  // ---------- puzzles ----------
  function renderPuzzleList() {
    const wrap = h("div", { class: "puzzles" });
    const done = G.puzzles.reduce((a, p) => a + store.get("puzzle:" + p.id, 0), 0);
    wrap.append(h("p", { class: "status" }, `${G.puzzles.length} hand-made courts. ${done} of ${G.puzzles.length * 3} stars earned.`));
    for (const diff of ["tokens", "easy", "medium", "hard"]) {
      const list = G.puzzles.filter((p) => p.difficulty === diff);
      if (!list.length) continue;
      wrap.append(h("section", {}, h("h2", {}, diff === "tokens" ? "Token puzzles" : diff[0].toUpperCase() + diff.slice(1)),
        diff === "tokens" && h("p", { class: "hint" }, "Courts about tokens themselves: the same word with and without a capital (two tokens, two meanings), pieces of words as jacks, and a famous glitch token. Each ends with what it shows."),
        h("div", { class: "grid" }, list.map((p) => {
          const st = store.get("puzzle:" + p.id, 0);
          return h("button", { class: "pz", type: "button", "data-key": "pz-" + p.id,
            onclick: () => { ends.puzzle = dealPuzzle(p); statusMsg = { text: "", warn: false }; render(); } },
            h("span", { class: "name" }, p.name),
            h("span", { class: "route" }, `${p.start_word} → ${p.target_word}`),
            h("span", { class: "stars", "aria-label": `${st} of 3 stars` }, h("b", {}, "●".repeat(st)), "○".repeat(3 - st)));
        }))));
    }
    return wrap;
  }

  // ---------- chase: cat and mouse on a terrain of everyday words (one device: against the bot, or a friend) ----------
  // Both start on one word. A move plays a card, added or subtracted, and hops to the terrain word
  // nearest to "your word ± card" (Terrain in engine.js); you can't land on a word you've visited.
  // The mouse's first move is a getaway with up to three cards at once. The cat catches the mouse by
  // landing within reach (the mouse's word among the catchK terrain words nearest the cat); every
  // fifth move the cat may pounce with two cards; a cat landing next to a trap explodes. Played cards
  // are gone for both players; the shared row refills from a deck. Where a card leads is only shown
  // in the intro's worked example: in play, guessing it is the game. At the end, a story of the chase.
  // Balance and design notes: docs/game-modes.md ("Cat and mouse").
  const CHASE = { limit: 12, getaway: 3, pounceEvery: 5, row: 14, perMove: 10, catchBonus: 50, escapeBonus: 50 };
  let chase = null;   // the match: { def, terrain, opponent, names, mouse (player index), score, roundNo, r, intro }
  let terrains = null;
  async function startChase(opponent, opts = {}) {
    chase = { loading: true, opponent };
    render();
    try {
      if (!terrains) terrains = await fetch("chase/terrains.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
      const def = terrains.find((t) => !t.hidden);
      const bundle = await fetchWordSet(def.map);
      chase = { def, terrain: new B.Terrain(bundle.space, def.words, { catchK: def.catchK, trapK: def.trapK, cards: def.cards, cardWeight: def.cardWeight }), opponent, mouse: 0, score: [0, 0], roundNo: 0,
        names: opponent === "bot" ? ["You", "Bot"] : ["Player 1", "Player 2"], intro: !store.get("chaseIntroSeen2", false) || opts.intro };
      newChaseRound();
    } catch (e) {
      chase = { error: "The chase didn't load. Check your connection and try again.", opponent };
    }
    render();
    maybeChaseBot();
  }
  function newChaseRound() {
    const T = chase.terrain;
    chase.roundNo++;
    const d = T.deal("chase-" + Date.now() + "-" + Math.random().toString(36).slice(2, 7), { shared: CHASE.row, hand: 0 });
    chase.r = { start: d.start, traps: d.traps, shared: d.shared, deck: d.deck, used: new Set(), pos: { mouse: d.start, cat: d.start },
      trail: { mouse: [d.start], cat: [d.start] }, moves: { mouse: [], cat: [] }, feed: [], turn: "mouse", getaway: true, catMoves: 0,
      picks: [], pounceOn: false, pouncesUsed: 0, over: null, last: null, story: null };
  }
  const playerOf = (role) => (role === "mouse" ? chase.mouse : 1 - chase.mouse);
  const roleOf = (i) => (i === chase.mouse ? "mouse" : "cat");
  /** Pounces the cat has in hand: one earned at its 5th move, another at its 10th; unused ones keep. */
  const pounces = () => Math.floor((chase.r.catMoves + 1) / CHASE.pounceEvery) - chase.r.pouncesUsed;
  const isBotTurn = () => chase && chase.r && !chase.r.over && !chase.intro && chase.opponent === "bot" && playerOf(chase.r.turn) === 1;
  const maxPicks = () => (chase.r.turn === "mouse" && chase.r.getaway ? CHASE.getaway : chase.r.pounceOn ? 2 : 1);
  const eqOf = (tiles) => tiles.map((t) => `${signChar(t.sign)} ${t.word}`).join(" ");
  /** How close the two are, in words, for the feedback after a move. */
  const closeness = (rank) => {
    const K = chase.terrain.catchK;
    return rank <= K ? { key: "caught", label: "within reach" } : rank <= K * 3 ? { key: "hot", label: "hot" }
      : rank <= K * 8 ? { key: "warm", label: "warm" } : { key: "cold", label: "cold" };
  };

  /** Play cards for whoever's turn it is: [{ word, sign }], one to three of them. */
  function chasePlay(tiles) {
    const r = chase.r, T = chase.terrain, role = r.turn, who = chase.names[playerOf(role)];
    const from = r.pos[role], to = T.hopTiles(from, tiles, r.trail[role]);
    if (!to) return;
    const prevGap = T.rank(r.pos.cat, r.pos.mouse), steps = tiles.length > 1 ? T.steps(from, tiles, r.trail[role]) : [to];
    r.picks = [];
    for (const t of tiles) r.used.add(t.word);
    refillRow();
    const kind = role === "mouse" && r.getaway ? "getaway" : tiles.length > 1 ? "pounce" : "move";
    if (kind === "pounce") { r.pouncesUsed++; r.pounceOn = false; }
    r.pos[role] = to;
    r.trail[role].push(to);
    r.moves[role].push({ from, tiles, to, kind });
    r.last = { role, who, from, tiles, to, kind, steps, prevGap, gap: T.rank(r.pos.cat, r.pos.mouse) };
    r.feed.push(r.last);
    if (role === "mouse") { sfx.squeak(); r.getaway = false; } else { r.catMoves++; sfx.roll(0, 0.25); }
    const trap = role === "cat" ? T.trapped(r.pos.cat, r.traps) : null;
    if (trap) return endChaseRound("trap", trap);
    if (role === "cat" && T.caught(r.pos.cat, r.pos.mouse)) return endChaseRound("caught");
    if (role === "mouse" && kind !== "getaway" && T.caught(r.pos.cat, r.pos.mouse)) return endChaseRound("ran-in");
    if (role === "cat") chase.score[chase.mouse] += CHASE.perMove; // the mouse survived another cat move
    if (r.catMoves >= CHASE.limit) return endChaseRound("escaped");
    r.turn = role === "mouse" ? "cat" : "mouse";
    render();
    maybeChaseBot();
  }
  /** The cat passes: it stays put, the whole row goes back under the deck and a fresh one is dealt. Uses up a move. */
  function chasePass() {
    const r = chase.r, T = chase.terrain, who = chase.names[playerOf("cat")], gap = T.rank(r.pos.cat, r.pos.mouse);
    r.picks = [];
    r.pounceOn = false;
    r.deck.push(...r.shared);
    r.shared = [];
    refillRow();
    r.catMoves++;
    r.moves.cat.push({ from: r.pos.cat, tiles: [], to: r.pos.cat, kind: "pass" });
    r.last = { role: "cat", who, from: r.pos.cat, tiles: [], to: r.pos.cat, kind: "pass", steps: [], prevGap: gap, gap };
    r.feed.push(r.last);
    sfx.tile(1);
    chase.score[chase.mouse] += CHASE.perMove;
    if (r.catMoves >= CHASE.limit) return endChaseRound("escaped");
    r.turn = "mouse";
    render();
    maybeChaseBot();
  }
  /** Used cards leave the shared row; new ones come off the deck, so there's always a full row. */
  function refillRow() {
    const r = chase.r;
    r.shared = r.shared.filter((c) => !r.used.has(c));
    while (r.shared.length < CHASE.row && r.deck.length) {
      const c = r.deck.shift();
      if (!r.used.has(c) && !r.traps.includes(c)) r.shared.push(c);
    }
  }
  function endChaseRound(why, trap) {
    const r = chase.r, left = CHASE.limit - r.catMoves, m = chase.mouse, c = 1 - m;
    const you = (i) => chase.opponent === "bot" && i === 0;
    let text;
    if (why === "caught" || why === "ran-in") {
      chase.score[c] += CHASE.catchBonus;
      const where = r.pos.cat === r.pos.mouse ? `Both are on ${q(r.pos.cat)}.` : `${q(r.pos.mouse)} is among the ${chase.terrain.catchK} words nearest ${q(r.pos.cat)}.`;
      text = `${why === "caught" ? "The cat pounced!" : "The mouse ran right into the cat!"} ${where} ` +
        `${chase.names[c]} ${you(c) ? "score" : "scores"} ${CHASE.catchBonus} and ${you(c) ? "become" : "becomes"} the mouse next round.`;
      chase.mouse = c;
      sfx.meow(); setTimeout(sfx.squeak, 350);
    } else if (why === "trap") {
      chase.score[m] += left * CHASE.perMove;
      text = `The cat landed on ${q(r.pos.cat)}, right next to the trap ${q(trap)}. The mouse gets all ${left * CHASE.perMove} remaining points and stays the mouse.`;
      sfx.boom();
    } else if (why === "gave-up") {
      const pts = Math.round((left * CHASE.perMove) / 2);
      chase.score[m] += pts;
      text = `The cat gave up. The mouse gets half the remaining points (${pts}) and stays the mouse.`;
      sfx.squeak();
    } else {
      chase.score[m] += CHASE.escapeBonus;
      text = `The mouse lasted all ${CHASE.limit} of the cat's moves: ${CHASE.escapeBonus} bonus points, and it stays the mouse.`;
      sfx.win();
    }
    r.over = { why, text, trap };
    render();
  }
  async function maybeChaseBot() {
    if (!isBotTurn() || busy) return;
    busy = true;
    render();
    await sleep(1700); // time to read the announcement of your own move first
    busy = false;
    if (!isBotTurn()) return;
    const r = chase.r, T = chase.terrain, role = r.turn, R = B.rng(String(Math.random()));
    if (role === "mouse" && r.getaway) {
      // The getaway: the bot tries 150 random three-card combinations and takes one of the best few.
      const m = T.botGetaway(r.pos.mouse, r.pos.cat, r.shared, R, r.trail.mouse, { size: CHASE.getaway });
      if (m) return chasePlay(m.tiles);
    }
    // The bot cat passes for fresh cards when none of these would bring it nearer the mouse.
    if (role === "cat" && T.botShouldPass(r.pos.cat, r.pos.mouse, r.shared, r.traps, r.trail.cat)) return chasePass();
    // The bot cat picks among its 5 best moves, the bot mouse among its 3 best: beatable, not careless.
    const m = T.botMove(role, r.pos[role], r.pos[role === "cat" ? "mouse" : "cat"], r.shared, r.traps, R,
      role === "cat" ? 5 : 3, role === "cat" && pounces() > 0, false, r.trail[role]);
    if (m) chasePlay(m.tiles);
  }

  // ---------- chase: the story of the chase, told from the journey ----------
  function chaseStory(telling = 0) {
    const r = chase.r, M = r.moves.mouse, C = r.moves.cat;
    const R = B.rng(r.start + r.trail.mouse.join() + r.trail.cat.join() + telling);
    const pick = (a) => a[Math.floor(R() * a.length)];
    const list = (ws) => ws.length <= 1 ? ws.join("") : ws.slice(0, -1).join(", ") + " and " + ws[ws.length - 1];
    const the = (ws) => list(ws.map((w) => "the " + w));
    const lines = [pick([`Once upon a time, a cat and a mouse lived side by side, near the ${r.start}.`,
      `There was once a mouse who lived by the ${r.start}, and a cat who lived there too.`,
      `Down by the ${r.start}, a mouse was nibbling a crumb when it saw a cat.`])];
    if (M[0]) {
      const took = M[0].tiles.filter((t) => t.sign > 0).map((t) => t.word), left = M[0].tiles.filter((t) => t.sign < 0).map((t) => t.word);
      const acts = [took.length && `grabbed ${the(took)}`, left.length && `dropped ${the(left)}`].filter(Boolean);
      lines.push(`${pick(["With a whisker-twitch", "In a flash of tail", "On tiptoe"])}, the mouse ${acts.join(", ")} and fled all the way to the ${M[0].to}.`);
    }
    const mouseRest = M.slice(1).map((m) => m.to), catPath = C.filter((m) => m.kind !== "pass").map((m) => m.to);
    if (catPath.length) lines.push(`The cat ${pick(["licked its lips", "stretched", "narrowed its eyes"])} and ${pick(["set off after it", "followed its nose", "padded after it"])}, past ${the(catPath)}.`);
    if (mouseRest.length) lines.push(`${pick(["Meanwhile", "All the while", "Ahead of it"])} the mouse ${pick(["scurried", "darted", "scampered"])} past ${the(mouseRest)}${mouseRest.length > 4 ? ", never stopping for long" : ""}.`);
    const pounce = C.find((m) => m.kind === "pounce");
    if (pounce) lines.push(`By the ${pounce.from}, the cat gathered ${the(pounce.tiles.map((t) => t.word))} and leapt!`);
    const end = r.over && r.over.why;
    lines.push(end === "caught" || end === "ran-in" ? `And by the ${r.pos.cat}, a paw came down: the mouse, hiding by the ${r.pos.mouse}, was caught. (Next time, it will be the cat's turn to run.)`
      : end === "trap" ? `But by the ${r.pos.cat} the cat stepped too close to the ${r.over.trap}, and BOOM! The mouse, safe by the ${r.pos.mouse}, laughed until its whiskers shook.`
      : end === "gave-up" ? `At last, by the ${r.pos.cat}, the cat sat down, sighed, and gave up. The mouse curled up by the ${r.pos.mouse} for a nap.`
      : `The sun set. The mouse, tucked away by the ${r.pos.mouse}, had outrun the cat all day. The end.`);
    return lines.join(" ");
  }
  function chaseStoryPrompt() {
    const r = chase.r;
    const path = (role) => [r.start, ...r.moves[role].map((m) => m.kind === "pass" ? "(waits a turn)" : `${eqOf(m.tiles)} → ${m.to}`)].join("  ");
    const end = r.over ? r.over.text : "";
    return `Write a short, funny story (under 200 words) for all ages about a cat chasing a mouse. They visit these places, in order; use every one.\n` +
      `Mouse: ${path("mouse")}\nCat: ${path("cat")}\nEnding: ${end}`;
  }

  // ---------- chase: the characters, drawn as small SVG pictures ----------
  function mouseArt(size = 40) {
    return s("svg", { class: "art mouse-art", viewBox: "0 0 100 100", width: size, height: size, "aria-hidden": "true" },
      s("path", { d: "M78 70 C95 72 96 88 84 92", class: "tail" }),
      s("ellipse", { cx: 50, cy: 64, rx: 30, ry: 24, class: "fur" }),
      s("circle", { cx: 28, cy: 32, r: 17, class: "fur" }), s("circle", { cx: 28, cy: 32, r: 10, class: "inner" }),
      s("circle", { cx: 72, cy: 32, r: 17, class: "fur" }), s("circle", { cx: 72, cy: 32, r: 10, class: "inner" }),
      s("circle", { cx: 50, cy: 52, r: 24, class: "fur" }),
      s("circle", { cx: 41, cy: 49, r: 3.6, class: "eye" }), s("circle", { cx: 59, cy: 49, r: 3.6, class: "eye" }),
      s("circle", { cx: 42, cy: 48, r: 1.2, class: "glint" }), s("circle", { cx: 60, cy: 48, r: 1.2, class: "glint" }),
      s("ellipse", { cx: 50, cy: 60, rx: 4.5, ry: 3.5, class: "nose" }),
      s("path", { d: "M30 58 L44 61 M30 65 L44 63 M70 58 L56 61 M70 65 L56 63", class: "whisker" }));
  }
  function catArt(size = 40) {
    return s("svg", { class: "art cat-art", viewBox: "0 0 100 100", width: size, height: size, "aria-hidden": "true" },
      s("path", { d: "M18 44 L22 8 L44 28 Z M82 44 L78 8 L56 28 Z", class: "fur" }),
      s("path", { d: "M24 36 L26 17 L38 29 Z M76 36 L74 17 L62 29 Z", class: "inner" }),
      s("ellipse", { cx: 50, cy: 54, rx: 36, ry: 32, class: "fur" }),
      s("path", { d: "M44 26 L46 36 M50 24 L50 35 M56 26 L54 36", class: "stripe" }),
      s("ellipse", { cx: 36, cy: 50, rx: 7, ry: 8, class: "eye" }), s("ellipse", { cx: 64, cy: 50, rx: 7, ry: 8, class: "eye" }),
      s("ellipse", { cx: 36, cy: 50, rx: 2, ry: 6.5, class: "pupil" }), s("ellipse", { cx: 64, cy: 50, rx: 2, ry: 6.5, class: "pupil" }),
      s("path", { d: "M45 63 L55 63 L50 69 Z", class: "nose" }),
      s("path", { d: "M50 69 Q44 76 39 72 M50 69 Q56 76 61 72", class: "mouth" }),
      s("path", { d: "M12 62 L36 65 M12 71 L36 69 M88 62 L64 65 M88 71 L64 69", class: "whisker" }));
  }
  const artOf = (role, size) => (role === "mouse" ? mouseArt(size) : catArt(size));

  // ---------- chase: the screens ----------
  const chaseLastXY = {}; // where each character was drawn last, so it can glide to its new spot
  function renderChase() {
    const wrap = h("div", { class: "chase" });
    if (!chase || chase.loading) { wrap.append(h("div", { class: "loading" }, h("b", {}, "Laying out the terrain…"), "Loading the words (once).")); return wrap; }
    if (chase.error) {
      wrap.append(h("div", { class: "setup" }, h("p", { class: "status warn" }, chase.error),
        h("div", { class: "row" }, h("button", { type: "button", onclick: () => startChase(chase.opponent) }, "Try again"))));
      return wrap;
    }
    if (chase.intro) { wrap.append(renderChaseIntro()); return wrap; }
    const r = chase.r, T = chase.terrain, role = r.turn, me = playerOf(role);
    const myTurn = !r.over && !isBotTurn();
    const side = (i) => h("span", { class: `side ${roleOf(i)}` }, artOf(roleOf(i), 22), h("b", {}, String(chase.score[i])), ` ${chase.names[i]}`);
    wrap.append(h("div", { class: "table" },
      h("div", { class: "matchup" },
        h("span", { class: "from" }, "Cat and mouse"),
        h("span", { class: "caption" }, `${chase.def.name} · `,
          h("button", { class: "linkish", type: "button", "data-key": "chase-help", onclick: () => { chase.intro = "help"; render(); } }, "How to play"))),
      h("div", { class: "court-col" },
        h("div", { class: "scorebar" }, h("div", { class: "versus-score" }, side(0), side(1)),
          h("span", {}, `Round ${chase.roundNo} · cat moves left: ${CHASE.limit - r.catMoves}`)),
        h("div", { class: "chase-stage" }, chaseMap(), r.over && chaseBurst(r.over.why)),
        h("p", { class: "legend" }, `Each dot is a word, laid out roughly by meaning (a flat sketch of a ${T.space.dim}-dimensional map, so distances are rough). Shaded orange: the cat's reach. ✸: traps.`)),
      renderChaseBench()));
    return wrap;

    // (function declarations: this part of renderChase runs after its return statement)
    function isMine(rl) { return chase.opponent === "bot" && playerOf(rl) === 0; }
    function nameOf(rl) { return isMine(rl) ? "You" : chase.opponent === "bot" ? "The bot" : chase.names[playerOf(rl)]; }

    /** Where everyone is now, in plain words: "You're the cat, on “straw”." */
    function whereabouts() {
      const line = (rl) => {
        const mine = isMine(rl);
        return h("p", { class: `where ${rl}` }, artOf(rl, 26),
          h("span", {}, mine ? `You're the ${rl}, on ` : chase.opponent === "bot" ? `The bot (${rl}) is on ` : `${nameOf(rl)} is the ${rl}, on `,
            h("b", {}, q(r.pos[rl])), "."));
      };
      const gap = T.rank(r.pos.cat, r.pos.mouse), c = closeness(gap);
      const order = chase.opponent === "bot" ? [roleOf(0), roleOf(1)] : [role, role === "cat" ? "mouse" : "cat"];
      return h("div", { class: "whereabouts" }, line(order[0]), line(order[1]),
        h("p", { class: `gap ${c.key}` }, gap === 0 ? "Same word!" : `The mouse is the cat's ${ordinal(gap)} nearest word: ${c.label}. The cat catches it at ${T.catchK} or nearer.`));
    }

    /**
     * The last two moves, told step by step: who played what, where each card took them, where
     * they landed and whether the cat got closer. The newest is highlighted.
     */
    function announcements() {
      const items = r.feed.slice(-2);
      if (!items.length) return null;
      const L = r.last, fresh = chase.shownLast !== L; // slide in once per move, not on every redraw
      chase.shownLast = L;
      return h("div", { class: "feed", "aria-live": "polite" }, items.map((m) => announce(m, m === L, m === L && fresh)));
    }
    function announce(m, latest, fresh) {
      const mine = isMine(m.role), who = nameOf(m.role), cls = `lastmove ${m.role} ${latest ? "latest" : "earlier"} ${fresh ? "fresh" : ""}`;
      const tag = chase.opponent === "bot" ? ` (${m.role})` : ` (the ${m.role})`;
      if (m.kind === "pass") {
        return h("div", { class: cls }, artOf(m.role, 30), h("div", {},
          h("p", {}, h("b", {}, `${who}${tag} passed.`), ` ${mine ? "You stay" : "It stays"} on ${q(m.to)}, and the whole row of cards was swapped for a fresh one.`)));
      }
      const verb = m.kind === "getaway" ? "made a getaway with" : m.kind === "pounce" ? "pounced with" : "played";
      // Card by card: where each card took them, from where they stood.
      const lines = m.tiles.map((t, i) => h("li", {}, h("span", { class: "eqs" }, i === 0 ? `${m.from} ${signChar(t.sign)} ${t.word}` : `then ${signChar(t.sign)} ${t.word}`),
        " → ", i === m.tiles.length - 1 ? h("b", { class: "to" }, m.steps[i] || m.to) : h("span", {}, m.steps[i] || "?"),
        i > 0 && m.steps[i] === m.steps[i - 1] ? h("small", {}, " (no change)") : null));
      const K = T.catchK, c = closeness(m.gap);
      const trend = m.gap === 0 ? "" : m.prevGap === 0 ? " The mouse is off!" : m.gap < m.prevGap ? ` The cat got closer (from ${ordinal(m.prevGap)}).` : m.gap > m.prevGap ? ` The mouse got further away (from ${ordinal(m.prevGap)}).` : " No nearer, no further.";
      const dist = m.gap <= K ? (m.role === "cat" ? "Within reach!" : "Right into the cat's reach!")
        : `Now the mouse is the cat's ${ordinal(m.gap)} nearest word: ${c.label}.${trend}`;
      return h("div", { class: cls }, artOf(m.role, 30), h("div", {},
        h("p", {}, h("b", {}, `${who}${tag} ${verb} ${m.tiles.map((t) => `${signChar(t.sign)} ${t.word}`).join(" ")}`), ` from ${q(m.from)}:`),
        h("ul", { class: "steps" }, lines),
        h("p", {}, h("b", {}, `${mine ? "You land" : `The ${m.role} lands`} on ${q(m.to)}.`), " ", dist)));
    }

    function coachText() {
      const K = T.catchK;
      if (role === "mouse" && r.getaway) {
        return `Getaway! Pick up to ${CHASE.getaway} cards: tap once to add (+), twice to subtract (−). They all go onto ${q(r.pos.mouse)} at once. Aim for somewhere far, in meaning, from the cat. Then press Get away.`;
      }
      if (role === "mouse") return `Pick one card (tap twice for −) that takes ${q(r.pos.mouse)} somewhere far from ${q(r.pos.cat)} in meaning. Land among the ${K} words nearest the cat and you're caught.`;
      const left = CHASE.pounceEvery - ((r.catMoves + 1) % CHASE.pounceEvery || CHASE.pounceEvery);
      const pounce = pounces() > 0 ? " Pounce is ready: you may use two cards this move." : ` (In ${left} more move${left === 1 ? "" : "s"} you can pounce with two cards.)`;
      return `Pick a card (tap twice for −) that takes ${q(r.pos.cat)} toward ${q(r.pos.mouse)} in meaning. Avoid the traps ${r.traps.map(q).join(" and ")}. No good cards? Pass for a fresh row (it uses a move).${pounce}`;
    }

    function journey() {
      const col = (rl) => h("div", { class: `jcol ${rl}` }, h("h4", {}, artOf(rl, 20), rl === "mouse" ? " Mouse's journey" : " Cat's journey"),
        h("ol", {}, h("li", {}, h("b", {}, r.start)), r.moves[rl].map((m) => m.kind === "pass" ? h("li", {}, h("small", {}, "passed: new cards")) : h("li", {}, h("span", { class: "eqs" }, eqOf(m.tiles)), " → ", h("b", {}, m.to),
          m.kind !== "move" ? h("small", {}, ` ${m.kind}`) : null))));
      return h("div", { class: "journey" }, col("mouse"), col("cat"));
    }

    function renderChaseBench() {
      const bench = h("section", { class: "bench", "aria-label": "Chase controls" });
      if (r.over) {
        const title = { caught: "Caught!", "ran-in": "Caught!", trap: "Boom!", "gave-up": "The cat gave up", escaped: "The mouse got away!" }[r.over.why];
        bench.append(h("div", { class: "endcard" }, h("h2", {}, title), h("p", {}, r.over.text),
          h("p", {}, `Score: ${chase.names[0]} ${chase.score[0]}, ${chase.names[1]} ${chase.score[1]}.`),
          h("div", { class: "row" },
            h("button", { type: "button", "data-key": "chase-story", onclick: () => { r.story = chaseStory(); render(); } }, "Tell the story of the chase"),
            h("button", { class: "alt", type: "button", "data-key": "chase-next", onclick: () => { newChaseRound(); render(); maybeChaseBot(); } },
              `Next round: ${chase.opponent === "bot" ? (chase.mouse === 0 ? "you're the mouse" : "you're the cat") : chase.names[chase.mouse] + " is the mouse"}`))),
          r.story && h("div", { class: "story" }, h("h3", {}, "The story of the chase"), h("p", {}, r.story),
            h("div", { class: "row" },
              h("button", { class: "ghost", type: "button", onclick: async (e) => {
                try { await navigator.clipboard.writeText(chaseStoryPrompt()); e.target.textContent = "Copied: paste it into any chatbot"; }
                catch (err) { e.target.textContent = "Copying isn't allowed here"; }
              } }, "Copy a prompt to have a chatbot write it"),
              h("button", { class: "ghost", type: "button", onclick: () => { r.telling = (r.telling || 0) + 1; r.story = chaseStory(r.telling); render(); } }, "Tell it again"))));
      } else {
        bench.append(whereabouts());
        const feed = announcements();
        if (feed) bench.append(feed);
        if (!myTurn) bench.append(h("div", { class: "coach chase-coach" }, artOf(role, 34), h("p", {}, `The bot (${role}) is thinking…`)));
        else {
          const who = chase.opponent === "bot" ? "You're" : `${chase.names[me]} is`;
          bench.append(h("div", { class: "coach chase-coach" }, artOf(role, 34),
            h("p", {}, h("b", {}, `${who} the ${role}. `), coachText(), chase.opponent === "friend" ? " (Pass the device.)" : "")));
          const max = maxPicks();
          const card = (c) => {
            const pk = r.picks.find((t) => t.word === c), sel = !!pk;
            return h("button", { class: `tile ${sel ? (pk.sign > 0 ? "plus" : "minus") : ""}`, type: "button", "data-key": "card-" + c,
              disabled: busy || c === r.pos[role], "aria-pressed": sel ? "true" : "false",
              onclick: () => {
                // Tap: add (+); again: subtract (−); again: take it back.
                if (!sel) { if (r.picks.length >= max) r.picks = max === 1 ? [] : r.picks.slice(1); r.picks.push({ word: c, sign: 1 }); }
                else if (pk.sign > 0) pk.sign = -1;
                else r.picks = r.picks.filter((t) => t !== pk);
                sfx.tile(1);
                render();
              } }, c, h("span", { class: "sign", "aria-hidden": "true" }, sel ? signChar(pk.sign) : ""));
          };
          const ready = r.picks.length >= 1 && (role === "mouse" && r.getaway ? true : r.picks.length === max);
          bench.append(h("div", { class: "play" },
            h("div", { class: "rack" }, h("span", { class: "base" }, r.pos[role]),
              r.picks.map((t) => h("span", { class: `chip ${t.sign > 0 ? "plus" : "minus"}` }, `${signChar(t.sign)} ${t.word}`)),
              r.picks.length ? h("span", { class: "hint" }, "→ ?") : h("span", { class: "hint" }, r.getaway && role === "mouse" ? `pick up to ${CHASE.getaway} cards` : r.pounceOn ? "pounce: pick two cards" : "pick a card")),
            h("div", { class: "actions" },
              h("button", { class: "throw", type: "button", "data-key": "chase-move", disabled: !ready || busy, onclick: () => chasePlay(r.picks.slice()) },
                role === "mouse" ? (r.getaway ? "Get away!" : "Scurry") : r.pounceOn ? "Pounce!" : "Prowl"),
              role === "cat" && pounces() > 0 && h("button", { class: `ghost ${r.pounceOn ? "on" : ""}`, type: "button", "data-key": "chase-pounce", "aria-pressed": String(r.pounceOn),
                onclick: () => { r.pounceOn = !r.pounceOn; if (!r.pounceOn) r.picks = r.picks.slice(0, 1); render(); } },
                r.pounceOn ? "Cancel pounce" : "Pounce: use two cards"),
              role === "cat" && h("button", { class: "ghost", type: "button", "data-key": "chase-pass", disabled: busy, onclick: () => chasePass() }, "Pass: new cards"),
              role === "cat" && h("button", { class: "ghost", type: "button", "data-key": "chase-giveup", onclick: () => endChaseRound("gave-up") }, "Give up")),
            h("div", { class: "hand" }, r.shared.map(card))));
        }
      }
      if (r.moves.mouse.length || r.moves.cat.length) bench.append(journey());
      return bench;
    }

    function chaseMap() {
      const W = 400, H = 400, P = 30;
      const mp = T.map(), xy = (w) => { const [x, y] = mp.get(w); return { x: P + x * (W - 2 * P), y: P + y * (H - 2 * P) }; };
      const svg = s("svg", { class: "court chase-map", viewBox: `0 0 ${W} ${H}`, role: "img",
        "aria-label": `Map of the ${chase.def.name} terrain. Mouse on ${r.pos.mouse}, cat on ${r.pos.cat}.` });
      svg.append(s("rect", { x: 6, y: 6, width: W - 12, height: H - 12, rx: 10, style: "fill:var(--gravel)" }));
      const reachSims = T.sims(T.space.row(r.pos.cat));
      const cut = [...reachSims].sort((a, b) => b - a)[T.catchK] ?? -1;
      const trapZone = new Set(r.traps.flatMap((t) => { const ts = T.sims(T.space.row(t)), tc = [...ts].sort((a, b) => b - a)[T.trapK] ?? 1; return T.words.filter((w, i) => ts[i] >= tc); }));
      const dots = s("g", { class: "dots" });
      T.words.forEach((w, i) => {
        const { x, y } = xy(w);
        dots.append(s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: reachSims[i] > cut && w !== r.pos.cat ? 3.2 : 1.4,
          class: `tdot ${trapZone.has(w) ? "trap" : reachSims[i] > cut && w !== r.pos.cat ? "reach" : ""}` }));
      });
      svg.append(dots);
      for (const role2 of ["mouse", "cat"]) {
        const pts = r.trail[role2].map(xy);
        if (pts.length > 1) svg.append(s("polyline", { class: `trail ${role2}`, points: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ") }));
        // small labels for the words each has passed through
        r.trail[role2].slice(1, -1).forEach((w) => { const { x, y } = xy(w); svg.append(s("text", { x: x.toFixed(1), y: (y - 4).toFixed(1), "text-anchor": "middle", class: `passed ${role2}` }, w)); });
      }
      for (const t of r.traps) {
        const { x, y } = xy(t);
        svg.append(s("text", { x: x.toFixed(1), y: (y + 5).toFixed(1), "text-anchor": "middle", class: "trapmark" }, "✸"),
          s("text", { x: x.toFixed(1), y: (y - 10).toFixed(1), "text-anchor": "middle", class: "tlabel trap" }, t));
      }
      // Labels: the mouse's word below it, the cat's above, so they don't collide when the two are close.
      const same = r.pos.cat === r.pos.mouse;
      for (const role2 of ["mouse", "cat"]) {
        const at = xy(r.pos[role2]);
        const off = same ? (role2 === "cat" ? 13 : -13) : 0;
        const g = s("g", { class: `char ${role2} ${r.last && r.last.role === role2 ? "moved" : ""}` });
        const art = role2 === "mouse" ? mouseArt(34) : catArt(38);
        art.setAttribute("x", -17); art.setAttribute("y", -19);
        const label = same ? (role2 === "cat" ? "both on " + r.pos.cat : null) : r.pos[role2];
        g.append(art, label && s("text", { x: same ? -off : 0, y: role2 === "cat" ? -24 : 30, "text-anchor": "middle", class: `tlabel ${role2}` }, label));
        const to = `translate(${(at.x + off).toFixed(1)}px, ${at.y.toFixed(1)}px)`;
        g.style.transform = to;
        const was = chaseLastXY[role2];
        if (was && was.key === chase.roundNo && was.t !== to && !reduceMotion) {
          g.animate([{ transform: was.t }, { transform: to }], { duration: 750, easing: "cubic-bezier(.3,.7,.3,1)" });
        }
        chaseLastXY[role2] = { t: to, key: chase.roundNo };
        svg.append(g);
      }
      return svg;
    }

    /** The big moment: the cat pounces on the mouse, a trap goes off, or the mouse dances away. */
    function chaseBurst(why) {
      const caught = why === "caught" || why === "ran-in", boom = why === "trap";
      return h("div", { class: `burst ${caught ? "caught" : boom ? "boom" : "free"}`, "aria-hidden": "true" },
        caught ? h("div", { class: "pounce" }, catArt(150), h("span", { class: "squash" }, mouseArt(70)))
          : boom ? h("div", { class: "kaboom" }, "✸")
          : h("div", { class: "dance" }, mouseArt(130)),
        h("b", {}, caught ? "CAUGHT!" : boom ? "BOOM!" : why === "gave-up" ? "SAFE!" : "GOT AWAY!"));
    }

    function renderChaseIntro() {
      const T = chase.terrain; // (the outer T isn't set yet when the intro is all there is)
      const go = (role) => {
        store.set("chaseIntroSeen2", true);
        chase.intro = false;
        if (role) chase.mouse = role === "mouse" ? 0 : 1;
        chase.roundNo = 0;
        chase.score = [0, 0];
        newChaseRound();
        render();
        maybeChaseBot();
      };
      const bot = chase.opponent === "bot", midGame = chase.intro === "help";
      // The worked example: the only place where the game shows where a card leads.
      const ex = (chase.def.examples || []).map(([a, b, sign = 1]) => ({ a, b, sign, to: T.hop(a, b, sign) })).filter((e) => e.to);
      return h("div", { class: "chase-intro" },
        h("div", { class: "hero", "aria-hidden": "true" }, catArt(110), h("span", { class: "dash" }, "· · ·"), mouseArt(80)),
        h("h2", {}, "Cat and mouse"),
        h("p", { class: "lede" }, "A chase across a map of meaning. Everyday things each have a spot on it; you move by adding and subtracting describing and doing words."),
        h("div", { class: "example" }, h("p", {}, h("b", {}, "How a move works. "), "You stand on a word. Play a card, and you jump to the word closest to “your word + card” (or “− card”):"),
          h("ul", {}, ex.map((e) => h("li", {}, h("span", { class: "eqs" }, `${e.a} ${signChar(e.sign)} ${e.b}`), " → ", h("b", {}, e.to)))),
          h("p", { class: "hint" }, "In the game you won't see where a card leads until you play it. Guessing well is the skill.")),
        h("ol", { class: "steps" },
          h("li", {}, mouseArt(26), h("b", {}, " The mouse "), `goes first with a getaway: up to ${CHASE.getaway} cards at once, each + or −. After that, one card a move. Stay far from the cat, in meaning.`),
          h("li", {}, catArt(26), h("b", {}, " The cat "), `chases, one card a move. It catches the mouse when the mouse's word is among the ${T.catchK} words closest to the cat's. Every ${ordinal(CHASE.pounceEvery)} move it can pounce with two cards. Stepping next to a ✸ trap blows it up.`),
          h("li", {}, h("b", {}, "Cards "), "are describing and doing words (cold, fly, sweet), in one shared row. A card, once played, is gone for both of you. You can't land on a word you've already visited. Stuck? The cat can pass: it stays put and the whole row is dealt afresh (that uses a move)."),
          h("li", {}, h("b", {}, "After every move "), "the game tells you what was played, where each card took the player, where they landed, and whether the cat got closer."),
          h("li", {}, h("b", {}, "Points: "), `the mouse scores ${CHASE.perMove} for every cat move it survives, and the cat has ${CHASE.limit} moves. A catch scores ${CHASE.catchBonus} and the cat becomes the mouse. At the end, read the story of your chase.`)),
        h("div", { class: "row" },
          midGame && h("button", { class: "primary", type: "button", "data-key": "chase-back", onclick: () => { chase.intro = false; render(); maybeChaseBot(); } }, "Back to the game"),
          bot && h("button", { class: midGame ? "" : "primary", type: "button", "data-key": "chase-go-mouse", onclick: () => go("mouse") }, midGame ? "Start over as the mouse" : "Play as the mouse"),
          bot && h("button", { type: "button", "data-key": "chase-go-cat", onclick: () => go("cat") }, midGame ? "Start over as the cat" : "Play as the cat"),
          !bot && h("button", { class: midGame ? "" : "primary", type: "button", onclick: () => go() }, midGame ? "Start over" : `Start: ${chase.names[chase.mouse]} is the mouse`)),
        h("p", { class: "hint" }, chase.def.blurb, " ", h("button", { class: "linkish", type: "button", onclick: () => { chase = null; switchMode("versus"); } }, "Back to Versus")));
    }
  }

  // ---------- tokens: how a language model reads text (the Tokens tab, and the token view of the hand) ----------
  // The court uses whole words; chatbots read tokens. GPT-2's tokenizer (tokens.js) is fetched the
  // first time it's needed. The tab splits the player's own text, quizzes how words split
  // (tokens/quiz.json, checked by tests/tokens.test.js), and walks from tokens to a chosen next
  // word, using this court's vectors wherever the game can show a step for real.
  let tokenizer = null, tokenQuiz = null, tokensLoading = null, tokensError = "";
  let tokenView = store.get("tokenView", false); // show the hand as GPT-2 tokens
  const tokPage = { text: "Word Bocce is unbelievably fun!", ids: false, quiz: null, toy: null };
  function loadTokens() {
    if (!tokensLoading) {
      tokensError = "";
      tokensLoading = Promise.all([BocceTokens.load("tokens/gpt2-merges.txt"),
        fetch("tokens/quiz.json").then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })])
        .then(([t, quiz]) => { tokenizer = t; tokenQuiz = quiz; })
        .catch(() => { tokensError = "The tokenizer didn't load. Check your connection and try again."; tokensLoading = null; })
        .then(() => { if (!busy) render(); });
    }
    return tokensLoading;
  }
  // ---------- the token map: what one token "means" ----------
  // On GPT-2's table a token's meaning, as far as the court can show it, is where it sits: its
  // nearest tokens. Tapping a tile shows them, with the token's ID (the number GPT-2 actually gets).
  const isPiece = (w) => /^[a-z]/.test(w); // no space in front: the middle or end of a word
  const neighbourMemo = new Map();
  function neighbours(w, k = 6) {
    const key = wordSet + "|" + w;
    if (!neighbourMemo.has(key)) neighbourMemo.set(key, G.space.survey(G.space.row(w), w, [w], k).near);
    return neighbourMemo.get(key);
  }
  let labelIds = null;
  function tokenId(label) {
    if (!tokenizer) return null;
    if (!labelIds) {
      labelIds = new Map();
      for (let i = 0; i < tokenizer.size; i++) labelIds.set(tokenizer.label(i).text, i);
    }
    return labelIds.get(label);
  }
  function renderTokenCard(end) {
    const w = end.focus;
    const what = h("button", { class: "linkish", type: "button", onclick: () => switchMode("tokens") }, "What's a token?");
    if (!w) {
      return h("p", { class: "hand-help on" }, h("span", { class: "help-text" },
        "These tiles are GPT-2 tokens. “␣” marks the space in front of a whole word; tiles without one, like ",
        h("i", {}, "ffee"), " or ", h("i", {}, "rimp"), ", are pieces of longer words. Tap a tile to see what it means to GPT-2. "), what);
    }
    const id = tokenId(w);
    const kind = isPiece(w)
      ? `${q(w)} is a piece of a word, with no space in front. GPT-2 meets it inside longer words, so it sits among the words it helps spell.`
      : w.startsWith("␣") ? `${q(w)} is a whole word as it appears after a space.` : `${q(w)} is a token.`;
    return h("div", { class: "tokcard", "aria-live": "polite" },
      h("span", { class: "toks" }, h("span", { class: "tok c0" }, h("span", {}, w), id != null ? h("small", {}, String(id)) : null)),
      h("p", {}, h("span", { class: "long" }, kind, " "), "Its nearest tokens: ", h("b", {}, neighbours(w).join(", ")), ". ",
        h("span", { class: "long" }, "That neighbourhood is all the meaning a token has before the model reads its context. "), what));
  }
  const asTokens = (end) => tokenView && tokenizer && end.kind !== "tutorial" && !SET().tokens;
  function setTokenView(on) {
    tokenView = on;
    store.set("tokenView", on);
    if (on && !tokenizer) loadTokens();
    render();
  }
  /** Coloured token chips for `text` (or already-split tokens), each with its ID if `ids`. */
  function tokenChips(text, ids) {
    const toks = typeof text === "string" ? tokenizer.tokens(text) : text;
    return h("span", { class: "toks" }, toks.map((t, i) =>
      h("span", { class: `tok c${i % 5}${t.partial ? " partial" : ""}`, title: `token ${t.id}` },
        h("span", {}, t.text), ids ? h("small", {}, String(t.id)) : null)));
  }
  /** A word in the hand: as itself, or (token view) as GPT-2 reads it mid-sentence, space in front. */
  const wordFace = (end, w) => (asTokens(end) ? tokenChips(" " + w) : w);

  /** One vector as a strip of colour: green above zero, purple below, stronger for bigger numbers. */
  function cssRGB(name) {
    const m = getComputedStyle(document.documentElement).getPropertyValue(name).trim().match(/^#([0-9a-f]{6})$/i);
    return m ? [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)) : [128, 128, 128];
  }
  function vecStrip(vec, scale) {
    const c = document.createElement("canvas");
    c.className = "vstrip";
    c.width = vec.length;
    c.height = 1;
    c.setAttribute("aria-hidden", "true");
    const ctx = c.getContext("2d");
    if (!ctx) return c;
    const pos = cssRGB("--plus"), neg = cssRGB("--minus");
    const top = scale || Math.max(...Array.from(vec, Math.abs)) || 1;
    for (let k = 0; k < vec.length; k++) {
      const [r, g, b] = vec[k] >= 0 ? pos : neg;
      ctx.fillStyle = `rgba(${r},${g},${b},${Math.min(1, Math.abs(vec[k]) / top).toFixed(3)})`;
      ctx.fillRect(k, 0, 1, 1);
    }
    return c;
  }

  function renderTokensPage() {
    const wrap = h("div", { class: "tokens-page" },
      h("header", { class: "tok-head" },
        h("h2", {}, "How an AI reads"),
        h("p", {}, "Word Bocce moves whole words around. Chatbots never see whole words. Before a language model reads your message, a ",
          h("b", {}, "tokenizer"), " cuts it into ", h("b", {}, "tokens"),
          ": common words, pieces of words, single characters, even pieces of characters. Each token is just a number."),
        h("p", { class: "hint" }, "This page uses the tokenizer of GPT-2 (OpenAI, 2019), an early ancestor of today's chatbots, with 50,257 tokens. Newer models have bigger vocabularies, roughly 100,000 to 200,000 tokens, but work the same way.")));
    if (!tokenizer) {
      if (!tokensError) loadTokens();
      wrap.append(tokensError
        ? h("div", { class: "tok-sec" }, h("p", { class: "status warn" }, tokensError),
          h("div", { class: "row" }, h("button", { class: "primary", type: "button", onclick: () => { tokensError = ""; render(); } }, "Try again")))
        : h("div", { class: "loading" }, h("b", {}, "Fetching the tokenizer…"), "Half a megabyte at most, once."));
      return wrap;
    }
    wrap.append(renderTokPlay(), renderTokQuiz(), renderTokMeaning(), renderTokSteps());
    return wrap;
  }

  const TOK_EXAMPLES = [
    ["A sentence", "Word Bocce is unbelievably fun!"],
    ["Spelling", "How many r's are in strawberry?"],
    ["Numbers", "1234567 + 89 = 1234656"],
    ["Japanese", "こんにちは、元気ですか？"],
    ["Emoji", "🙂 I love tokens 🙂"],
    ["Code", "for (let i = 0; i < 10; i++) {\n    total += i;\n}"],
  ];
  function renderTokPlay() {
    const out = h("div", { class: "tok-out" });
    const fill = () => {
      const text = tokPage.text, toks = tokenizer.tokens(text), words = (text.match(/\S+/g) || []).length;
      const plural = (n, w) => `${n.toLocaleString()} ${w}${n === 1 ? "" : "s"}`;
      out.replaceChildren(
        h("p", { class: "tok-stats", "aria-live": "polite" }, h("b", {}, toks.length.toLocaleString()), ` token${toks.length === 1 ? "" : "s"} · `,
          `${plural(Array.from(text).length, "character")} · ${plural(words, "word")}`),
        toks.length ? tokenChips(toks, tokPage.ids) : h("p", { class: "hint" }, "Type something above."),
        tokPage.ids && toks.length ? h("p", { class: "tok-ids" }, h("span", { class: "hint" }, "All the model receives: "),
          `[${toks.map((t) => t.id).join(", ")}]`) : "");
    };
    const ta = h("textarea", { class: "tok-input", "data-key": "tok-text", rows: 3, maxlength: 2000, spellcheck: "false", autocapitalize: "off",
      "aria-label": "Text to split into tokens", oninput: (e) => { tokPage.text = e.target.value; fill(); } });
    ta.value = tokPage.text;
    fill();
    return h("section", { class: "tok-sec", "aria-label": "Split your own text" },
      h("h3", {}, "Split your own text"), ta,
      h("div", { class: "tok-examples" }, h("span", { class: "hint" }, "Try:"), TOK_EXAMPLES.map(([label, text]) =>
        h("button", { class: "ghost small", type: "button", onclick: () => { tokPage.text = ta.value = text; fill(); } }, label))),
      h("label", { class: "tok-check" }, h("input", { type: "checkbox", checked: tokPage.ids,
        onchange: (e) => { tokPage.ids = e.target.checked; fill(); } }), "Show each token's number (its ID)"),
      out,
      h("p", { class: "hint" }, "␣ is a space: GPT-2 keeps the space before a word as part of its token. ↵ is a new line. A token like ‹F0 9F› holds only part of a character, so it's shown as raw bytes."));
  }

  function renderTokQuiz() {
    const box = h("section", { class: "tok-sec quiz", "aria-label": "Guess the split" }, h("h3", {}, "Guess the split"));
    const items = tokenQuiz, Q = tokPage.quiz;
    const restart = (label, key) => h("button", { class: "primary", type: "button", "data-key": key,
      onclick: () => { tokPage.quiz = { i: 0, answers: [], score: 0 }; render(); } }, label);
    if (!Q) {
      box.append(h("p", {}, `${items.length} quick rounds: see some text, guess how many tokens GPT-2 cuts it into. Each answer shows something about how chatbots work.`),
        h("div", { class: "row" }, restart("Start", "quiz-start")));
      return box;
    }
    if (Q.i >= items.length) {
      const max = items.length * 2;
      box.append(h("p", { class: "quiz-score" }, h("b", {}, `${Q.score} of ${max}`), " points"),
        h("p", {}, Q.score >= max * 0.75 ? "You think like a tokenizer." : "Tokenizers are odd: they cut text by how often pieces showed up in the text they were built from, not by meaning or spelling."),
        h("p", { class: "hint" }, "What to remember: everyday words are one token each. Capitals, a missing space, rare or new words, numbers and other languages break into pieces. And the model only ever sees the numbers."),
        h("div", { class: "row" }, restart("Play again", "quiz-again")));
      return box;
    }
    const item = items[Q.i], toks = tokenizer.tokens(item.text), n = toks.length, ans = Q.answers[Q.i];
    const said = (k) => (k === 7 ? "7+" : String(k));
    box.append(h("p", { class: "hint" }, `Round ${Q.i + 1} of ${items.length} · ${Q.score} point${Q.score === 1 ? "" : "s"} (2 for exactly right, 1 for one off)`),
      h("p", { class: "quiz-text", "aria-label": `The text: ${JSON.stringify(item.text)}` }, item.text.replace(/ /g, "␣")),
      h("p", {}, "How many tokens?"));
    if (ans === undefined) {
      box.append(h("div", { class: "quiz-choices", role: "group", "aria-label": "Number of tokens" }, [1, 2, 3, 4, 5, 6, 7].map((k) =>
        h("button", { type: "button", "data-key": "quiz-" + k, onclick: () => {
          const off = Math.abs((k === 7 ? Math.max(7, n) : k) - n);
          Q.answers[Q.i] = k;
          Q.score += off === 0 ? 2 : off === 1 ? 1 : 0;
          if (off === 0) sfx.bacio(); else if (off === 1) sfx.tile(1); else sfx.nope();
          render();
          const next = main().querySelector('[data-key="quiz-next"]');
          if (next) next.focus({ preventScroll: true });
        } }, said(k)))));
    } else {
      const right = (ans === 7 ? Math.max(7, n) : ans) === n;
      box.append(h("p", { class: `quiz-verdict ${right ? "right" : ""}` },
        h("b", {}, right ? `Yes: ${n} token${n === 1 ? "" : "s"}.` : `It's ${n} token${n === 1 ? "" : "s"}. You said ${said(ans)}.`)),
        tokenChips(toks, true), h("p", {}, item.lesson),
        h("div", { class: "row" }, h("button", { class: "primary", type: "button", "data-key": "quiz-next", onclick: () => { Q.i++; render(); } },
          Q.i + 1 < items.length ? "Next" : "See your score")));
    }
    return box;
  }

  // What a token "means" before context: where it sits on GPT-2's own table, shown as its nearest
  // tokens. Uses the AI tokens map, fetched (not switched to) on request.
  const MEANING_EXAMPLES = [
    ["␣shoe", "a whole word"],
    ["ffee", "the end of “coffee”"],
    ["ville", "a place-name ending"],
    ["ness", "grammar: it turns “kind” into “kindness”"],
    ["␣SolidGoldMagikarp", "a glitch token, almost never seen in training"],
  ];
  let meaningLoading = false, meaningError = "";
  function renderTokMeaning() {
    const box = h("section", { class: "tok-sec", "aria-label": "What does a token mean?" }, h("h3", {}, "What does a token mean?"),
      h("p", {}, "A token's ID is only a label: 17292 says nothing about shoes. What GPT-2 has for each token, before it reads any context, is its row of numbers, and the clearest way to read a row is to look at which tokens sit nearest."));
    const T = bundles.tokens;
    if (!T) {
      box.append(h("div", { class: "row" }, h("button", { class: "primary", type: "button", "data-key": "meaning-load", disabled: meaningLoading,
        onclick: async () => {
          meaningLoading = true; render();
          meaningError = "";
          try { await fetchWordSet("tokens"); } catch (e) { meaningError = "GPT-2's token table didn't load. Check your connection and try again."; }
          meaningLoading = false; render();
        } }, meaningLoading ? "Loading GPT-2's table…" : "Show me, from GPT-2's own table (6 MB)")),
        meaningError ? h("p", { class: "status warn" }, meaningError) : null);
      return box;
    }
    const sp = T.space;
    const near = (w) => sp.survey(sp.row(w), w, [w], 7).near;
    box.append(h("ul", { class: "meaning" }, MEANING_EXAMPLES.filter(([w]) => sp.has(w)).map(([w, what]) =>
      h("li", {}, h("span", { class: "tok c0" }, h("span", {}, w)), h("span", {}, h("i", {}, what), " → ", h("b", {}, near(w).join(", ")))))));
    const out = h("p", { class: "meaning-out", "aria-live": "polite" });
    const look = (raw) => {
      const w = raw.trim();
      const key = [w, "␣" + w, "␣" + w.toLowerCase(), w.toLowerCase()].find((k) => w && sp.has(k));
      out.replaceChildren(!w ? "" : key ? h("span", {}, h("span", { class: "tok c1" }, h("span", {}, key)), " → ", h("b", {}, near(key).join(", ")))
        : `“${w}” isn't a single GPT-2 token (or is filtered out). ${tokenizer ? "It splits into " + tokenizer.tokens(" " + w).map((t) => t.text).join(" + ") + "." : ""}`);
    };
    const input = h("input", { class: "text", "data-key": "meaning-input", autocomplete: "off", autocapitalize: "none", spellcheck: "false",
      placeholder: "bank, ologist, Paris…", "aria-label": "A word or piece to look up" });
    box.append(
      h("p", {}, "Pieces carry meaning too. Some carry a topic (", h("i", {}, "ffee"), " sits with drinks), some carry grammar (", h("i", {}, "ness"),
        " sits with other noun endings). Look one up; a word is tried with a space in front first, as GPT-2 sees it mid-sentence:"),
      h("form", { class: "joker-form", onsubmit: (e) => { e.preventDefault(); look(input.value); } }, input, h("button", { class: "ghost", type: "submit" }, "Look up")),
      out,
      h("p", { class: "hint" }, "This is only the starting meaning. Inside the model, attention mixes in the tokens around each one (step 3 below), so ",
        h("i", {}, "␣bank"), " after ", h("i", {}, "␣river"), " ends up somewhere else entirely. The court can't show that part."),
      SET().tokens ? null : h("div", { class: "row" }, h("button", { class: "ghost", type: "button", onclick: async () => { await switchWordSet("tokens"); switchMode("practice"); } }, "Play on GPT-2's token table")));
    return box;
  }

  function renderTokSteps() {
    const sp = G.space, ws = SET(), word = ws.tut.target;
    const li = (title, ...kids) => h("li", {}, h("h4", {}, title), ...kids);
    const ext = (href, text) => h("a", { href, target: "_blank", rel: "noopener" }, text);
    const playTokens = (label) => h("button", { class: "linkish", type: "button", onclick: () => switchWordSet("tokens") }, label);
    return h("section", { class: "tok-sec", "aria-label": "From tokens to an answer" },
      h("h3", {}, "From tokens to an answer"),
      h("p", {}, "What a chatbot does with the tokens, and which parts Word Bocce shows you:"),
      h("ol", { class: "tok-steps" },
        li("Text becomes tokens",
          h("p", {}, "As above. The model gets a list of token numbers and nothing else."),
          h("p", {}, tokenChips("The river bank flooded.", true))),
        li("Each token becomes a list of numbers",
          h("p", {}, "The model looks each token up in a table it learned in training. In the smallest GPT-2, every one of the 50,257 tokens has its own row of 768 numbers, called its ",
            h("b", {}, "embedding"), ". Tokens used in similar ways end up with similar rows."),
          ws.tokens
            ? h("p", {}, `On the AI tokens map, the court is this very table: GPT-2's own rows, cut down to ${sp.dim} numbers each so they load quickly. Here is the row for ${q(word)}:`)
            : h("p", {}, `Word Bocce's court is a table like this, with a row per word. Here are the ${sp.dim} numbers for ${q(word)} on the ${ws.label} map. `,
              "To play on GPT-2's own table, ", playTokens("switch to the AI tokens map"), "."),
          vecStrip(sp.row(word)),
          h("p", { class: "hint" }, "Green is above zero, purple below; the stronger the colour, the bigger the number. Every throw adds and subtracts rows like this one. (After a throw, “Why?” shows them lined up.)")),
        li("Context reshapes the numbers",
          h("p", {}, "Then the numbers pass through layers: 12 in the smallest GPT-2, many more in today's chatbots. In each one, ",
            h("b", {}, "attention"), " lets every token take in information from the tokens before it. After “river”, the numbers for “bank” move toward water; after “money”, toward finance."),
          h("p", {}, "Word Bocce skips this step. Each word has one fixed spot, whatever surrounds it, which is why on the raw-text map “ham” can't be both a meat and a football club.")),
        li("The last vector is scored against every token",
          h("p", {}, "To choose what comes next, the model scores its final vector against a vector for each token in its vocabulary and ranks them, much as Word Bocce ranks every word against your ball. The scores become chances, and one token is picked."),
          h("p", {}, "GPT-2 scores against the same table it started from in step 2. So on the AI tokens map, the court's ranking is a simplified version of this step: the same table, compared by similarity on cut-down rows, where GPT-2 uses the full rows."),
          renderNextToy()),
        li("Repeat",
          h("p", {}, "The picked token is added to the text and everything runs again. A long answer is thousands of these steps, one token at a time."))),
      h("h3", {}, "What Word Bocce shows, and what it leaves out"),
      h("div", { class: "tok-cols" },
        h("div", {}, h("h4", {}, "Shows"), h("ul", {},
          h("li", {}, "Meanings stored as lists of numbers"),
          h("li", {}, "Similar meanings sitting close together"),
          h("li", {}, "Adding and subtracting meanings"),
          h("li", {}, "Ranking a whole vocabulary against one vector"))),
        h("div", {}, h("h4", {}, "Leaves out"), h("ul", {},
          h("li", {}, ws.tokens ? "Tokens: only on the AI tokens map; the other two maps use whole words" : "Tokens: the word maps use whole words (the AI tokens map doesn't)"),
          h("li", {}, "Context: each word has one fixed spot"),
          h("li", {}, "The layers: the smallest GPT-2 has 124 million learned numbers; today's chatbots have many billions"),
          h("li", {}, "Training: the maps were learned beforehand, from text")))),
      h("p", {}, "Even with every number in hand, nobody can fully say why a model does what it does: ",
        h("button", { class: "linkish", type: "button", onclick: () => $("#interp").showModal() }, "why the game can't fully explain itself"), "."),
      h("p", { class: "hint" }, "Tokenizer: OpenAI's GPT-2 vocabulary (2019, modified MIT licence). Further reading: ",
        ext("https://jalammar.github.io/illustrated-gpt2/", "The Illustrated GPT-2"), " (Jay Alammar) · ",
        ext("https://www.youtube.com/watch?v=wjZofJX0v4M", "But what is a GPT?"), " (3Blue1Brown, video)."));
  }

  // The last step, for real on this court: score every word against a ball, turn the scores into
  // chances (softmax at a temperature) and pick one. A toy: the score is the court's similarity,
  // over words rather than tokens; a real model's scores come from its final layer.
  const TOY_SCALE = 0.05; // similarity ÷ (0.05 × temperature) = the score fed to softmax
  function renderNextToy() {
    if (!tokPage.toy || tokPage.toy.set !== wordSet) tokPage.toy = { set: wordSet, text: "king − man + woman", temp: 0.7, picks: [], error: "" };
    const T = tokPage.toy, sp = G.space;
    const bars = h("div", { class: "toy-bars" }), picks = h("p", { class: "toy-picks", "aria-live": "polite" });
    const tempOut = h("b", {}, T.temp.toFixed(1));
    const score = () => {
      T.scores = null;
      T.scoredFor = T.text;
      const tiles = parseThrow(T.text);
      const missing = tiles.filter((t) => !sp.has(t.word)).map((t) => t.word);
      if (!tiles.length) return (T.error = "Type a few words joined by + and −, like “king − man + woman”.");
      if (missing.length) return (T.error = `Not on the ${SET().label} map: ${missing.join(", ")}.`);
      T.error = "";
      const v = new Float32Array(sp.dim);
      for (const t of tiles) { const r = sp.row(t.word); for (let k = 0; k < sp.dim; k++) v[k] += t.sign * r[k]; }
      const skip = new Set(tiles.map((t) => t.word));
      const sims = new Float32Array(sp.n);
      for (let r = 0; r < sp.n; r++) {
        if (skip.has(sp.vocab[r])) { sims[r] = -Infinity; continue; }
        let s = 0;
        for (let k = 0, o = r * sp.dim; k < sp.dim; k++) s += v[k] * sp.M[o + k];
        sims[r] = s;
      }
      let norm = 0;
      for (let k = 0; k < sp.dim; k++) norm += v[k] * v[k];
      norm = Math.sqrt(norm) || 1;
      for (let r = 0; r < sp.n; r++) sims[r] /= norm; // cosine, as on the court
      const top = Array.from(sims.keys()).sort((a, b) => sims[b] - sims[a]).slice(0, 6);
      T.scores = { sims, top, max: sims[top[0]], others: sp.n - skip.size - top.length };
      T.picks = [];
    };
    const chances = () => {
      const { sims, max } = T.scores, k = TOY_SCALE * T.temp, p = new Float64Array(sims.length);
      let z = 0;
      for (let i = 0; i < sims.length; i++) { p[i] = sims[i] === -Infinity ? 0 : Math.exp((sims[i] - max) / k); z += p[i]; }
      for (let i = 0; i < p.length; i++) p[i] /= z;
      return p;
    };
    const pct = (x) => (x >= 0.995 ? "100%" : x >= 0.001 ? (x * 100).toFixed(x < 0.1 ? 1 : 0) + "%" : "<0.1%");
    const draw = () => {
      tempOut.textContent = T.temp.toFixed(1);
      if (!T.scores) { bars.replaceChildren(h("p", { class: "status warn" }, T.error)); picks.replaceChildren(); return; }
      const p = chances(), top = T.scores.top, rest = 1 - top.reduce((a, i) => a + p[i], 0);
      bars.replaceChildren(...top.flatMap((i) => [h("span", {}, sp.vocab[i]),
        h("span", { class: "bar" }, h("i", { style: `width:${(p[i] * 100).toFixed(1)}%` })), h("span", { class: "pct" }, pct(p[i]))]),
        h("span", { class: "others" }, `the other ${T.scores.others.toLocaleString()}`),
        h("span", { class: "bar" }, h("i", { style: `width:${(rest * 100).toFixed(1)}%` })), h("span", { class: "pct" }, pct(rest)));
      picks.replaceChildren(...(T.picks.length ? [h("span", { class: "hint" }, "Picked: "), T.picks.join(", ")] : []));
    };
    const pick = (times) => {
      if (!T.scores) return;
      const p = chances();
      for (let t = 0; t < times; t++) {
        let r = Math.random(), i = 0;
        while (i < p.length - 1 && (r -= p[i]) > 0) i++;
        T.picks.push(sp.vocab[p[i] ? i : T.scores.top[0]]); // (rounding can leave r a hair above 0)
      }
      T.picks = T.picks.slice(-15);
      draw();
    };
    if (T.scoredFor !== T.text) score(); // re-rendering the page keeps the scores and the picks
    draw();
    const input = h("input", { class: "text", "data-key": "toy-input", autocomplete: "off", autocapitalize: "none", spellcheck: "false",
      "aria-label": "A throw to score", value: T.text });
    return h("div", { class: "toy" },
      h("p", {}, h("b", {}, "Try the last step"), ` on this court. Treat a throw as the model's final vector: every ${SET().tokens ? "token" : "word"} on the ${SET().label} map gets a score, the scores become chances, and the game picks one.`),
      h("form", { class: "joker-form", onsubmit: (e) => { e.preventDefault(); T.text = input.value; score(); draw(); } },
        input, h("button", { class: "ghost", type: "submit" }, "Score it")),
      bars,
      h("label", { class: "toy-temp" }, "Temperature ", tempOut,
        h("input", { type: "range", min: "0.1", max: "2", step: "0.1", value: String(T.temp), "data-key": "toy-temp",
          oninput: (e) => { T.temp = +e.target.value; draw(); } })),
      h("div", { class: "row" },
        h("button", { class: "ghost", type: "button", onclick: () => pick(1) }, "Pick a word"),
        h("button", { class: "ghost", type: "button", onclick: () => pick(10) }, "Pick 10")),
      picks,
      h("p", { class: "hint" }, "Low temperature: almost always the top word. Higher: more surprises, then nonsense. Chatbots usually run somewhere in between, which is one reason the same question can get different answers."),
      h("p", { class: "hint" }, `A toy: the score is the court's similarity (scaled)${SET().tokens ? "" : ", over words instead of tokens"}, leaving out the ${SET().tokens ? "tokens" : "words"} you typed. A real model's scores come from its final layer.`));
  }

  // ---------- word sets: which map of meaning the court uses ----------
  function resetEnds() {
    for (const k of Object.keys(ends)) delete ends[k];
    vs = null;
  }
  /** Show the current word set in the header, footer and the words dialog. */
  function showWordSet(note) {
    const ws = SET();
    $("#wordsName").textContent = ws.name;
    const { start, target, add, sub, second } = ws.tut;
    $("#helpStrategy").textContent = `To get from ${q(start)} to ${q(target)}, think about what changes. ${second} Add ${q(add)} to pull the ball towards it. Subtract ${q(sub)} to push the ball away from it. This is a guess you can test by changing just the sign.`;
    $("#helpExample").textContent = `${ws.tut.start} + ${ws.tut.add} − ${ws.tut.sub} → ${ws.tut.target}`;
    $("#wordsCredit").textContent = ws.credit;
    if (G) $("#tagline").textContent = `played on a court of ${G.space.n.toLocaleString()} ${ws.short} ${ws.unit || "words"}`;
    for (const el of document.querySelectorAll("[data-wordset]")) {
      const on = el.dataset.wordset === wordSet;
      el.classList.toggle("current", on);
      const btn = el.querySelector(":scope > button"); // not the "why?" link inside its paragraph
      btn.disabled = on;
      const other = WORD_SETS[el.dataset.wordset];
      btn.textContent = on ? "In use" : other.tokens ? `Use ${other.label}` : `Use ${other.label} words`;
    }
    $("#wordsNote").textContent = note || "";
  }
  async function switchWordSet(key) {
    if (busy || key === wordSet) return;
    if (party && party.role === "guest") return showWordSet("In a room, the host chooses the words. Leave the room to switch.");
    if (party && party.state.round && !party.state.over) return showWordSet("Finish this round first; new words start with the next round.");
    showWordSet("Loading…");
    try { await loadWordSet(key); } catch (e) { return showWordSet("Couldn't load those words. Check your connection and try again."); }
    store.set("wordSet", key);
    resetEnds();
    showWordSet(party ? "Done. The room uses these words from the next round." : "Done. New courts use these words.");
    switchMode(mode);
  }

  const playground = Playground.create({ h, s, explain, store, sfx, render, active: () => mode === "playground",
    setHash, go: switchMode, showGuide: () => guide.open(true) });
  const guide = BocceGuide.create({ h, $, explain, hideTip, dealTutorial, placeBall, SET, noun, s, bowler, soloBalls: SOLO_BALLS,
    finish(maps) {
      if (busy) return;
      if (maps) {
        if (mode !== "playground") switchMode("playground", "playground/animals/free");
      } else {
        if (mode !== "tutorial" || ends.tutorial.done) switchMode("tutorial");
        ends.tutorial.intro = false;
        render();
      }
    }
  });
  // ---------- mode switching ----------
  function switchMode(m, route) {
    if (busy) return;
    const switching = mode !== m;
    mode = m;
    if (switching) window.scrollTo(0, 0);
    statusMsg = { text: "", warn: false };
    if (m === "daily" && !ends.daily) ends.daily = dealDaily();
    if (m === "practice" && !ends.practice) ends.practice = dealPractice();
    if (m === "tutorial") ends.tutorial = dealTutorial();
    if (m === "playground") {
      const [, theme, view] = (route || playground.route()).split("/");
      playground.select(theme, view === "free");
    }
    $("#wordsBtn").hidden = m === "playground";
    $("#helpMapIntro").hidden = m !== "playground";
    $("#helpSlides").textContent = m === "playground" ? "Watch Playground slides" : "Watch the slides";
    $("#tagline").hidden = m === "playground";
    $("#wordsCredit").hidden = m === "playground";
    $("#playgroundCredit").hidden = m !== "playground";
    if (m === "chase" && !chase) { mode = m; setHash(m); return startChase("bot"); }
    if (m !== "playground") setHash(m === "party" && (party && party.code || partyJoinCode) ? "room=" + (party && party.code || partyJoinCode) : m);
    render();
    maybeBot();
  }

  async function boot() {
    document.body.append(tipBox);
    document.fonts?.ready.then(() => { if (G) fitDrawer(); });
    if (window.WoodlandArt) $(".woodland-tab").prepend(WoodlandArt("squirrel"));
    for (const b of document.querySelectorAll(".modes button")) b.addEventListener("click", () => switchMode(b.dataset.mode));
    const soundBtn = $("#soundBtn");
    const showSound = () => {
      soundBtn.textContent = sfx.on ? "Sound on" : "Sound off";
      soundBtn.setAttribute("aria-pressed", String(sfx.on));
    };
    soundBtn.addEventListener("click", () => { sfx.set(!sfx.on); showSound(); sfx.tile(1); });
    showSound();
    $("#helpMap").replaceChildren(explain("map", "word map"));
    $("#helpLanding").replaceChildren(explain("near", "land on"));
    const dlg = $("#help");
    $("#helpBtn").addEventListener("click", () => dlg.showModal());
    $("#helpDismiss").addEventListener("click", () => dlg.close());
    $("#helpSlides").addEventListener("click", () => { dlg.close(); guide.open(mode === "playground"); });
    $("#helpClose").addEventListener("click", () => dlg.close());
    $("#helpPlayground").addEventListener("click", () => { dlg.close(); switchMode("playground"); });
    $("#helpPredict").addEventListener("click", () => { dlg.close(); switchMode("predict"); });
    $("#helpTutorial").addEventListener("click", () => { dlg.close(); switchMode("tutorial"); });
    const wordsDlg = $("#words");
    const openWords = () => { showWordSet(); wordsDlg.showModal(); };
    $("#wordsBtn").addEventListener("click", openWords);
    $("#helpWords").addEventListener("click", () => { dlg.close(); openWords(); });
    $("#wordsClose").addEventListener("click", () => wordsDlg.close());
    $("#whyClose").addEventListener("click", () => $("#why").close());
    $("#interpClose").addEventListener("click", () => $("#interp").close());
    for (const el of document.querySelectorAll("[data-go-tokens]")) {
      el.addEventListener("click", () => { for (const d of document.querySelectorAll("dialog[open]")) d.close(); switchMode("tokens"); });
    }
    for (const el of document.querySelectorAll("[data-open-interp]")) {
      el.addEventListener("click", () => { for (const d of document.querySelectorAll("dialog[open]")) d.close(); $("#interp").showModal(); });
    }
    for (const el of document.querySelectorAll("[data-wordset] > button")) {
      el.addEventListener("click", () => switchWordSet(el.closest("[data-wordset]").dataset.wordset));
    }
    const wanted = store.get("wordSet", "sense");
    try {
      await loadWordSet(WORD_SETS[wanted] ? wanted : "sense");
    } catch (e) {
      main().replaceChildren(h("div", { class: "loading" }, h("b", {}, "The court didn't load."),
        "The word vectors couldn't be fetched. If you opened index.html straight from disk, serve the folder instead (python -m http.server) and reload."));
      return;
    }
    showWordSet();
    $("#helpSlides").disabled = false;
    if (tokenView) loadTokens(); // the hand was last shown as AI tokens
    flushSuggestions(); // deliver any suggestions left over from earlier visits
    const want = (location.hash || "").slice(1);
    if (want === "how-to-play" || want === "how-to-play/playground") {
      const maps = want.endsWith("/playground");
      switchMode(maps ? "playground" : "tutorial", "playground/animals/free");
      return guide.open(maps);
    }
    if (want.split("/")[0] === "playground") return switchMode("playground", want);
    // A room link (#room=CODE) goes straight to the join screen.
    const room = want.match(/^room=([A-Za-z0-9]+)/);
    if (room) {
      partyJoinCode = BocceNet.cleanCode(room[1]);
      return switchMode("party");
    }
    // First visit from a plain link: a guided game teaches faster than a page of rules.
    if (!want && !store.get("tutorialOffered", false)) {
      store.set("tutorialOffered", true);
      return switchMode("tutorial");
    }
    switchMode(["daily", "practice", "puzzles", "versus", "tutorial", "party", "tokens", "chase", "predict"].includes(want) ? want : "daily");
  }
  boot();
})();
