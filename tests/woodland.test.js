const assert = require("node:assert/strict");
const woodland = require("../web/woodland/routes");
assert.deepEqual(woodland.path("squirrel","butterfly"), ["squirrel","acorn","oak","leaf","caterpillar","butterfly"]);
assert.equal(woodland.words.length,25);
assert.equal(woodland.today(new Date(2026,0,1,0,1)), "2026-01-01");
assert.equal(woodland.today(new Date(2026,11,31,23,59)), "2026-12-31");

// Old shares must still open the puzzle that was played.
assert.deepEqual(woodland.original.daily("2026-12-26"),
  {date:"2026-12-26",start:"worm",target:"egg",par:4});
assert.equal(woodland.original.url({date:"2026-12-26"}),"?day=2026-12-26");

for (const map of [woodland,woodland.headlines,woodland.original]) {
  const {boards,path,neighbours,alternatives,assess,daily,validSave,shareText} = map;
  const words = new Set([boards[0].start]);
  for (const word of words) {
    const links = neighbours(word);
    if (map === woodland) assert(links.length >= 3, word + " needs two ways forward after arriving");
    assert.equal(new Set(links.map(n => n.to)).size, links.length);
    for (const {to, relation} of links) {
      assert(relation && neighbours(to).some(n => n.to === word && n.relation));
      words.add(to);
    }
  }
  assert.deepEqual([...words].sort(), map.words);

  function checkFork(board) {
    const {start,target,par} = board;
    const options = alternatives(start,target).filter(route => route.length-1 <= par+2);
    assert(new Set(options.map(route => route[1])).size >= 2, start+" to "+target);
    for (const route of options) {
      for (let i=1; i<route.length-1; i++) {
        assert(neighbours(route[i]).filter(n => n.to !== route[i-1]).length >= 2);
      }
    }
  }
  for (const board of boards) {
    if (map === woodland) checkFork(board);
    const {start,target,par} = board;
    // Independent exhaustive check including ties that split and rejoin.
    const all = [];
    function visit(route) {
      if (route.at(-1) === target) return all.push(route);
      for (const {to} of neighbours(route.at(-1))) if (!route.includes(to)) visit([...route,to]);
    }
    visit([start]);
    all.sort((a,b) => a.length-b.length);
    const shown = alternatives(start,target);
    assert.equal(all[0].length-1, par);
    assert.deepEqual(shown, all.slice(0,shown.length));
    assert(shown.length >= all.filter(p => p.length === par+1).length);
    assert(shown.some(p => p.length > par+1));
    const shortest = shown[0];
    const detour = [start,shortest[1],...shortest];
    for (const mode of ["classic","expert","explore"]) {
      assert(assess(board,shortest,mode).won);
      assert(!assess(board,shortest.slice(0,-1),mode).ended);
    }
    assert.equal(assess(board,detour,"classic").left,0);
    assert(assess(board,detour,"classic").won);
    assert(assess(board,detour.slice(0,-2),"expert").ended);
    assert(!assess(board,detour.slice(0,-2),"explore").ended);
  }

  // Independent all-pairs distances, so a bug in path() cannot set both
  // the expected daily deck and the game's par.
  const distances = map.words.map(a => map.words.map(b => a===b ? 0 :
    neighbours(a).some(n=>n.to===b) ? 1 : Infinity));
  const indices = map.words.map((_,i)=>i);
  for (const k of indices) for (const i of indices) for (const j of indices) {
    distances[i][j] = Math.min(distances[i][j],distances[i][k]+distances[k][j]);
  }
  const pair = (a,b) => [a,b].sort().join("|");
  const eligible = new Map();
  for (const i of indices) for (const j of indices) {
    if (i < j && distances[i][j] >= 4) eligible.set(pair(map.words[i],map.words[j]),distances[i][j]);
  }
  for (const {start,target,par} of boards) if (par >= 4) assert(eligible.delete(pair(start,target)));
  const size = eligible.size;
  const date = i => new Date(i*86400000).toISOString().slice(0,10);
  for (let i=0; i<size; i++) {
    const board = daily(date(i));
    if (map === woodland) {
      checkFork(board);
      checkFork(daily(date(i+size)));
    }
    const {start,target,par} = board;
    assert.equal(eligible.get(pair(start,target)),par);
    eligible.delete(pair(start,target));
    assert.deepEqual(daily(date(i+size)),{date:date(i+size),start:target,target:start,par});
    assert.deepEqual(daily(date(i+2*size)),{...board,date:date(i+2*size)});
    const trail = path(start,target);
    assert.equal(alternatives(start,target)[0].length,par+1);
    const save = {trail,target,hints:1,undos:2,scouted:true,revealed:false};
    assert(validSave(board,save));
    const message = shareText(board,save);
    assert(message.startsWith(map.name));
    assert(message.includes("Shortest route! " + par + " steps"));
    assert(message.includes("1 hint · 2 undos · Scouted"));
    const link = new URL(message.split("\n").at(-1));
    assert.equal(link.searchParams.get("map") || "woodland",map.slug);
    assert.deepEqual(daily(link.searchParams.get("day")),board);
    // "woodland" is both a stop and a fixed part of the game name and URL.
    const score = message.split("\n").slice(1,-1).join(" ");
    for (const word of trail) assert(!score.includes(word),word);
    assert.deepEqual([...link.searchParams.keys()],map === woodland ? ["v","day"] :
      map.slug==="woodland" ? ["day"] : ["map","day"]);
    if (map === woodland) assert.equal(link.searchParams.get("v"),"2");
    const incomplete = {...save,trail:[start]};
    assert.equal(shareText(board,incomplete),"");
    assert.match(shareText(board,{...incomplete,revealed:true}),/Route revealed/);
    assert.match(shareText(board,{...save,trail:[start,trail[1],...trail]}),/Made it!/);
    const loss = Array.from({length:par+3},(_,j)=>trail[j%2]);
    assert(validSave(board,{...save,trail:loss}));
    assert.match(shareText(board,{...save,trail:loss}),/Out of steps/);
    for (const invalid of [{trail:[]},{trail:[start,target]},{trail:loss.concat(start)},
      {trail:trail.concat(trail.at(-2))},{target:start},{hints:-1},{undos:1.5},{scouted:null}]) {
      assert(!validSave(board,{...save,...invalid}));
    }
  }
  assert.equal(eligible.size,0);
  for (const bad of [null,"","yesterday","2025-02-29","2026-02-31","2026-13-25"]) assert.equal(daily(bad),null);
  assert(daily("2028-02-29"));
  console.log(map.name,words.size,"words,",boards.length,"practice puzzles,",size,"distinct daily pairs");
}

// Both games show the same comparison without loading vectors on the Routes page.
const fs = require("node:fs");
const data = name => fs.readFileSync(require.resolve("../web/data-sense/" + name));
const sense = new (require("../web/engine").Space)(data("vocab.txt").toString().split("\n"),
  new Int8Array(data("vectors.bin")),JSON.parse(data("pools.json")).dim);
const rank = word => sense.score("hedgehog","mouse",[{word,sign:1}]).rank;
assert.deepEqual(require("../web/woodland/compare"), {
  start:sense.survey(sense.row("hedgehog"),"mouse",["hedgehog"],1).rank,
  woodland:rank("woodland"), worm:rank("worm")
});
assert.deepEqual(woodland.path("hedgehog","mouse"),["hedgehog","woodland","mouse"]);
assert.deepEqual(woodland.path("worm","mouse"),["worm","hedgehog","woodland","mouse"]);
