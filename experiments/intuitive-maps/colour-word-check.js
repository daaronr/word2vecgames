// The fixed colour probes evaluated on explicit swatches rather than text embeddings.
// Standard named sRGB colours: https://www.w3.org/TR/css-color-4/#named-colors
// Cream is an authored pale-yellow swatch (#fffdd0); this is not a universal naming model.
const fs=require('fs'),path=require('path'),M=require('./maps.js');
const palette={red:'#ff0000',maroon:'#800000',green:'#008000',blue:'#0000ff',navy:'#000080',orange:'#ffa500',pink:'#ffc0cb',black:'#000000',white:'#ffffff',cream:'#fffdd0',lime:'#00ff00',purple:'#800080',gray:'#808080',silver:'#c0c0c0',teal:'#008080',yellow:'#ffff00'};
const vectors=Object.fromEntries(Object.entries(palette).map(([w,hex])=>[w,M.fromHex(hex)]));
const probes=JSON.parse(fs.readFileSync(path.join(__dirname,'probes.json')));
const triplets=probes.triplets.colour.map(([anchor,near,far])=>({anchor,near,far,near_distance:M.dist(vectors[anchor],vectors[near]),far_distance:M.dist(vectors[anchor],vectors[far]),passes:M.dist(vectors[anchor],vectors[near])<M.dist(vectors[anchor],vectors[far])}));
const moves=probes.moves.colour.map(([start,target,tiles])=>{
  const parts=[vectors[start],...tiles.map(([w])=>vectors[w])];
  const mix=parts[0].map((_,i)=>parts.reduce((s,x)=>s+x[i],0)/parts.length);
  const nearest=Object.keys(vectors).filter(w=>w!==start&&!tiles.some(t=>t[0]===w)).sort((a,b)=>M.dist(mix,vectors[a])-M.dist(mix,vectors[b])).slice(0,3);
  return {start,target,tiles,start_distance:M.dist(vectors[start],vectors[target]),end_distance:M.dist(mix,vectors[target]),nearest,in_gamut:M.inGamut(mix)};
});
const results={note:'Fixed assistant-authored examples. Distances compare declared named swatches, not sampled human ratings. Oklab averaging is not a physical paint or light model. Out-of-gamut averages remain flagged and are not presented as legal prototype moves.',palette,triplets,moves,triplets_pass:triplets.filter(t=>t.passes).length,mixes_in_gamut:moves.filter(t=>t.in_gamut).length,mixes_target_nearest:moves.filter(t=>t.nearest[0]===t.target).length};
fs.writeFileSync(path.join(__dirname,'results','colour-word-check.json'),JSON.stringify(results,null,2)+'\n');
console.log(JSON.stringify({triplets:results.triplets_pass+'/'+triplets.length,mixes_in_gamut:results.mixes_in_gamut+'/'+moves.length,mixes_target_nearest:results.mixes_target_nearest+'/'+moves.length}));
