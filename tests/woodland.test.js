const assert = require("node:assert/strict");
const {boards, path, neighbours, alternatives, assess} = require("../web/woodland/routes");

const words = new Set(["squirrel"]);
for (const word of words) {
  const links = neighbours(word);
  assert.equal(new Set(links.map(n => n.to)).size, links.length);
  for (const {to, relation} of links) {
    assert(relation && neighbours(to).some(n => n.to === word && n.relation));
    words.add(to);
  }
}
assert.equal(words.size, 25);
assert.deepEqual(path("squirrel","butterfly"), ["squirrel","acorn","oak","leaf","caterpillar","butterfly"]);
for (const board of boards) {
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
console.log(boards.length, "puzzles checked,", words.size, "words");
