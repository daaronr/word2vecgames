// Relationships are reversible for travel. Each direction has its own wording.
(function (root) {
  "use strict";
  function createRoutes({name, slug, edges, pairs, articles}, version = 1) {
    const words = [...new Set(edges.flatMap(([a,b]) => [a,b]))].sort();
    const links = new Map(words.map(word => [word, []]));
    for (const [a,b,forward,back] of edges) {
      links.get(a).push({to:b,relation:forward});
      links.get(b).push({to:a,relation:back});
    }
    // Supply articles separately so the card can emphasize the destination.
    function phrase(word) {
      if (articles) return (articles[word] || "") + word;
      if (["soil","nectar","woodland"].includes(word)) return word;
      return (/^[aeiou]/.test(word) ? "an " : "a ") + word;
    }
    function fact(from,relation,to) {
      const first = phrase(from);
      const prefix = phrase(to).slice(0,-to.length);
      return first[0].toUpperCase() + first.slice(1) + " " + relation + " " + prefix;
    }
    function neighbours(word) {
      return links.get(word) || [];
    }
    function path(from,to) {
      const q=[[from]], seen=new Set([from]);
      while(q.length) {
        const p=q.shift(), at=p[p.length-1];
        if(at===to) return p;
        for(const {to:next} of neighbours(at)) if(!seen.has(next)) {seen.add(next);q.push([...p,next]);}
      }
      return null;
    }

    const boards = pairs.map(([start,target]) => ({start, target, par:path(start,target).length-1}));

    // Enumerate loop-free paths breadth first, including all ties at the shortest
    // distance. The chart compares these with the actual trail, loops included.
    function alternatives(start,target) {
      const routes = [], queue = [[start]];
      for (const route of queue) {
        if (routes.length >= 8 && route.length > routes[0].length) {
          if (version === 1 || routes.some(p => p[1] !== routes[0][1])) break;
          // Include a different opening even if the first eight share a start.
          if (route.length > routes[0].length + 2) break;
        }
        const here = route.at(-1);
        if (here === target) {
          if (routes.length < 8 || route.length === routes[0].length || route[1] !== routes[0][1]) routes.push(route);
          continue;
        }
        for (const {to} of neighbours(here)) {
          if (!route.includes(to)) queue.push([...route,to]);
        }
      }
      return routes;
    }

    function assess(board,trail,level) {
      const used = trail.length-1, here = trail.at(-1);
      const limit = {explore:Infinity,classic:board.par+2,expert:board.par}[level];
      const left = limit-used, remaining = path(here,board.target).length-1;
      return {used, here, limit, left, remaining, won:remaining===0, ended:remaining===0 || left===0};
    }

    function today(d = new Date()) {
      return [d.getFullYear(), String(d.getMonth()+1).padStart(2,"0"), String(d.getDate()).padStart(2,"0")].join("-");
    }

    // Freeze the deck order across devices. Deal each pair once before reversing
    // direction in the next cycle. Keep the practice puzzles out of the draw.
    function buildDeck() {
      const deck = [];
      let seed = 426;
      function random() {
        seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
        return seed / 4294967296;
      }
      for (const a of words) for (const b of words) {
        if (a >= b || boards.some(({start,target}) =>
          start === a && target === b || start === b && target === a)) continue;
        const par = path(a,b).length-1;
        if (par >= 4) deck.push(random() < .5 ? [a,b,par] : [b,a,par]);
      }
      for (let i = deck.length-1; i > 0; i--) {
        const j = Math.floor(random()*(i+1));
        [deck[i],deck[j]] = [deck[j],deck[i]];
      }
      return deck;
    }
    const deck = buildDeck();
    function url({date,practice} = {}) {
      const params = new URLSearchParams();
      if (slug !== "woodland") params.set("map",slug);
      if (date && version > 1) params.set("v",version);
      if (date) params.set("day",date);
      if (practice) params.set("practice",practice);
      return params.size ? "?" + params : "./";
    }
    function daily(date) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
      const day = Date.parse(date + "T00:00:00Z");
      if (!Number.isFinite(day) || new Date(day).toISOString().slice(0,10) !== date) return null;
      const index = Math.floor(day/86400000);
      const [a,b,par] = deck[((index % deck.length) + deck.length) % deck.length];
      const reverse = Math.floor(index/deck.length) % 2 !== 0;
      return {date, start:reverse ? b : a, target:reverse ? a : b, par};
    }

    function validSave(board, save) {
      const trail = save?.trail;
      return Array.isArray(trail) && trail[0] === board.start && save.target === board.target &&
        trail.length <= board.par+3 && trail.every((word,i) => !i ||
          (trail[i-1] !== board.target && neighbours(trail[i-1]).some(n => n.to === word))) &&
        [save.undos,save.hints].every(n => Number.isSafeInteger(n) && n >= 0) &&
        [save.revealed, save.scouted].every(v => typeof v === "boolean");
    }

    const count = (n,word) => n + " " + word + (n === 1 ? "" : "s");
    function stats(save) {
      return count(save.hints,"hint") + " · " + count(save.undos,"undo") + (save.scouted ? " · Scouted" : "");
    }
    function shareText(board, save) {
      const {used,won,ended} = assess(board,save.trail,"classic");
      if (!ended && !save.revealed) return "";
      const result = won ? (used === board.par ? "Shortest route!" : "Made it!") :
        save.revealed ? "Route revealed" : "Out of steps";
      return [
        name + " · " + board.date,
        result + " " + count(used,"step") + " · Shortest " + board.par,
        stats(save),
        "https://wordbocce.davidreinstein.org/woodland/" + url(board)
      ].join("\n");
    }

    return {name,slug,version,words,neighbours,path,boards,alternatives,assess,phrase,fact,today,daily,validSave,stats,shareText,url};
  }

  const node = typeof module !== "undefined";
  const maps = node ? require("./maps") : root.RouteMaps;
  const original = createRoutes(maps.woodland);
  const woodland = createRoutes(maps.expanded, 2);
  const headlines = createRoutes(maps.headlines);
  if (node) module.exports = { ...woodland, headlines, original };
  else {
    root.Woodland = woodland;
    root.OriginalWoodland = original;
    root.Headlines = headlines;
  }
})(globalThis);
