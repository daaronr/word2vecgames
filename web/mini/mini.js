/* Small helpers shared by Colour Bocce and the Vehicle Workshop: seeded deals,
   dates, saved results and page building. Works in the browser and in Node. */
(function (root) {
  "use strict";
  // Same seed, same puzzle on every device. Changing this changes past puzzles.
  function rng(seed) {
    let a = 2166136261;
    for (const c of String(seed)) a = Math.imul(a ^ c.charCodeAt(0), 16777619);
    return () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(xs, random) {
    const out = [...xs];
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }
  function today(d = new Date()) {
    return [d.getFullYear(), String(d.getMonth() + 1).padStart(2, "0"), String(d.getDate()).padStart(2, "0")].join("-");
  }
  function validDay(day) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day || "")) return false;
    const t = Date.parse(day + "T00:00:00Z");
    return Number.isFinite(t) && new Date(t).toISOString().slice(0, 10) === day;
  }
  // ?practice=N is puzzle N, ?day=YYYY-MM-DD an earlier daily, neither is today's.
  function choose(search, now = today()) {
    const params = new URLSearchParams(search), n = Number(params.get("practice"));
    if (Number.isSafeInteger(n) && n > 0) return { practice: n, seed: "practice:" + n };
    const day = validDay(params.get("day")) && params.get("day") <= now ? params.get("day") : now;
    return { day, seed: "day:" + day };
  }

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    node.append(...children.flat(Infinity).filter(c => c != null && c !== false));
    return node;
  }
  function svg(tag, attrs = {}, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) node.setAttribute(k, v);
    node.append(...children.flat(Infinity).filter(c => c != null && c !== false));
    return node;
  }
  function load(key, valid) {
    try {
      const save = JSON.parse(localStorage.getItem(key));
      return valid(save) ? save : null;
    } catch { return null; }
  }
  function save(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); return true; }
    catch { return false; }
  }
  function shareRow(text) {
    const message = el("span", { class: "copy-status", role: "status" });
    async function copy() {
      try {
        await navigator.clipboard.writeText(text);
        message.textContent = "Result copied";
      } catch {
        const field = el("textarea", { class: "manual-copy", readonly: true, "aria-label": "Select and copy your result" });
        field.value = text;
        message.replaceChildren("Select and copy your result", field);
        field.select();
      }
    }
    const share = navigator.share && el("button", { type: "button", class: "primary", onclick: async () => {
      try { await navigator.share({ text }); }
      catch (error) { if (error.name !== "AbortError") await copy(); }
    } }, "Share result");
    return el("div", { class: "actions" }, share,
      el("button", { type: "button", class: share ? "" : "primary", onclick: copy }, "Copy result"), message);
  }
  // Mark Daily or Practice in the page's mode links and show the date.
  function header(chosen, practiceStart = 1) {
    const daily = document.querySelector("#daily"), practice = document.querySelector("#practice");
    (chosen.day ? daily : practice).setAttribute("aria-current", "page");
    if (!chosen.day) practiceStart = chosen.practice;
    practice.href = "?practice=" + practiceStart;
    const label = document.querySelector("#date");
    function show() {
      if (!chosen.day) { label.textContent = "Puzzle " + chosen.practice; return; }
      label.textContent = new Date(chosen.day + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
      // A puzzle left open past midnight stays put; just offer the new one.
      if (chosen.day !== today()) label.append(" · ", el("a", { href: "./" }, "Play today"));
    }
    show();
    if (chosen.day) {
      window.addEventListener("pageshow", show);
      document.addEventListener("visibilitychange", show);
    }
  }
  const api = { rng, shuffle, today, validDay, choose, el, svg, load, save, shareRow, header };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Mini = api;
})(globalThis);
