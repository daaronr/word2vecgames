/* Substantive prototype checks: colour math/gamut/solver, feature solvability, graph consistency. */
const assert=require("assert"),fs=require("fs"),path=require("path"),M=require("./maps.js");
const close=(a,b,tol=1e-6)=>assert(Math.abs(a-b)<tol,`${a} != ${b}`);
// Published Oklab sRGB reference values and complete round trips (not just our own formulas).
const red=M.fromHex("#ff0000");
close(red[0],.62795536);close(red[1],.22486306);close(red[2],.12584630);
const white=M.fromHex("#ffffff");close(white[0],1);close(white[1],0);close(white[2],0);
assert.deepStrictEqual(M.fromHex("#000000"),[0,0,0]);
for(const c of M.colours)assert.strictEqual(M.toHex(c.v),c.hex);
assert.strictEqual(M.toHex([.6,.9,.9]),null,"off-screen colour was silently clipped");
const colours=M.colourBoards();assert(colours.length>=6);
let legal=0,raw=0;
for(const b of colours){
  const throws=M.allColourThrows(b.start.v,b.target.v);legal+=throws.length;raw+=834;
  assert(b.par.distance<.035);assert(b.par.distance<M.dist(b.start.v,b.target.v));
  assert(M.inGamut(b.par.v));assert(new Set(b.par.tiles.map(t=>t.index)).size===b.par.tiles.length);
  for(const t of throws)assert(t.distance>=b.par.distance-1e-12);
  // A card's inverse returns to the original coordinates; order commutes for translations.
  const plus=M.colourThrow(b.start.v,[{index:0,sign:1}]);
  const cancel=plus.map((x,i)=>x-M.colourCards[0].delta[i]);
  close(M.dist(cancel,b.start.v),0);
  close(M.dist(M.colourThrow(b.start.v,[{index:0,sign:1},{index:3,sign:-1}]),M.colourThrow(b.start.v,[{index:3,sign:-1},{index:0,sign:1}])),0);
}
const features=M.featureBoards;
for(const b of features){
  assert.strictEqual(b.par.distance,0,`Unsolvable build: ${b.start} -> ${b.target}`);
  assert(b.par.tiles.length>=2&&b.par.tiles.length<=3);
  assert.deepStrictEqual(M.featureThrow(M.vehicles[b.start],b.par.tiles),M.vehicles[b.target]);
  for(const i of b.hand){
    const v=M.featureThrow(M.vehicles[b.start],[i]);
    M.dimensions.forEach((dim,k)=>{if(!(dim in M.featureCards[i].set))assert.strictEqual(v[k],M.vehicles[b.start][k],"hidden collateral property change");});
  }
}
const names=Object.keys(M.vehicles), encodings=names.map(w=>M.vehicles[w].join("|"));
assert.strictEqual(new Set(encodings).size,names.length,"indistinguishable named prototypes");
for(const b of M.graphBoards){
  assert(b.par);assert.strictEqual(b.par[0],b.start);assert.strictEqual(b.par.at(-1),b.target);
  for(let i=1;i<b.par.length;i++)assert(M.neighbours(b.par[i-1]).some(n=>n.to===b.par[i]));
}
const nodes=[...new Set(M.edges.flatMap(e=>e.slice(0,2)))];
for(const a of nodes)for(const b of nodes){
  const p=M.path(a,b);assert(p,"disconnected graph");
  assert.strictEqual(p.length,M.path(b,a).length,"asymmetric distance in undirected traversal");
  for(const n of M.neighbours(a))assert(Math.abs(M.path(n.to,b).length-p.length)<=1,"edge jump changed distance by more than one");
}
const human=JSON.parse(fs.readFileSync(path.join(__dirname,"human-subset.json")));
for(const t of human.triplets)for(const w of t)assert.strictEqual(human.vectors[w].length,human.labels.length);
const report={colour_boards:colours.length,colour_legal_throws_checked:legal,colour_signed_combinations_before_gamut_filter:raw,feature_boards:features.length,feature_boards_exactly_solvable:features.length,graph_boards:M.graphBoards.length,graph_nodes:nodes.length,graph_edges:M.edges.length,graph_ordered_pairs_checked:nodes.length**2,human_concepts:Object.keys(human.vectors).length,human_dimensions:human.labels.length};
fs.writeFileSync(path.join(__dirname,"results","prototype-checks.json"),JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify(report,null,2));
