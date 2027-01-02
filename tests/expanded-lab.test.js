// Exercise the embedded lab without installing browser dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(require.resolve('../experiments/intuitive-maps/expanded/index.html'), 'utf8');
const section = (start,end) => html.slice(html.indexOf(start),html.indexOf(end,html.indexOf(start)));
const {chains,hands,hardBoards,canFinish,links,dealComparisons,matchups} = vm.runInNewContext(
  section('const puzzles=', 'let focus=') + section('const matchups=', 'async function renderHuman') +
  '({chains,hands,hardBoards,canFinish,links,dealComparisons,matchups})');
for (const [i,path] of chains.entries()) {
  for (const board of [{path,hand:hands[i]},hardBoards[i]]) {
    const {path,hand}=board;
    const answer=path.slice(1,-1);
    assert.equal(new Set(hand).size,hand.length);
    assert(answer.every(w=>hand.includes(w)));
    assert(canFinish(path,hand,answer));
    assert(canFinish(path,hand,answer.map((w,k)=>k%2?w:'')));
  }
}
assert(!links.has('break shop'));
assert(links.has('snow cloud'));
assert(!canFinish(chains[1],hands[1],['cloud','','']));
assert(canFinish(chains[1],hands[1],['storm','cloud','service']));
const {vectors}=JSON.parse(section('try{human=', ';render();}catch').slice('try{human='.length));
const dot=(a,b)=>vectors[a].reduce((s,x,i)=>s+x*vectors[b][i],0);
for(const card of matchups){
  const [a,b,c]=card.split(' ');
  const gap=Math.abs(dot(a,b)-dot(a,c));
  assert(gap>0.05 && gap<1,card);
}
for(let i=0;i<100;i++){
  const deck=dealComparisons(dot);
  assert.equal(new Set(deck.map(([a])=>a)).size,10);
  const sides=deck.map(([a,b,c])=>Number(dot(a,b)>dot(a,c)));
  assert.equal(sides.filter(Boolean).length,5);
  assert.doesNotMatch(sides.join(''),/000|111/);
}
