/* Local research prototypes. Deliberately independent of the production engine and daily seeds. */
(function(root) {
  "use strict";
  const dist = (a,b) => Math.hypot(...a.map((x,i)=>x-b[i]));
  // Oklab conversion: Björn Ottosson, public domain/MIT, 2021 matrices.
  // https://bottosson.github.io/posts/oklab/ . sRGB transfer function: W3C CSS Color 4.
  const linear = x => x <= .04045 ? x/12.92 : ((x+.055)/1.055)**2.4;
  const gamma = x => x <= .0031308 ? 12.92*x : 1.055*x**(1/2.4)-.055;
  function fromHex(hex) {
    const [r,g,b] = [1,3,5].map(i=>linear(parseInt(hex.slice(i,i+2),16)/255));
    const l=Math.cbrt(.4122214708*r+.5363325363*g+.0514459929*b);
    const m=Math.cbrt(.2119034982*r+.6806995451*g+.1073969566*b);
    const s=Math.cbrt(.0883024619*r+.2817188376*g+.6299787005*b);
    return [.2104542553*l+.7936177850*m-.0040720468*s, 1.9779984951*l-2.4285922050*m+.4505937099*s, .0259040371*l+.7827717662*m-.8086757660*s];
  }
  function toLinear([L,a,b]) {
    const l=(L+.3963377774*a+.2158037573*b)**3;
    const m=(L-.1055613458*a-.0638541728*b)**3;
    const s=(L-.0894841775*a-1.2914855480*b)**3;
    return [4.0767416621*l-3.3077115913*m+.2309699292*s,-1.2684380046*l+2.6097574011*m-.3413193965*s,-.0041960863*l-.7034186147*m+1.7076147010*s];
  }
  const inGamut = v => toLinear(v).every(x=>x>=-1e-6 && x<=1+1e-6);
  function toHex(v) {
    if (!inGamut(v)) return null; // Reject; never score an invisible, clipped colour.
    return "#"+toLinear(v).map(x=>Math.round(gamma(Math.max(0,Math.min(1,x)))*255).toString(16).padStart(2,"0")).join("");
  }
  const colours = Object.entries({
    "brick red":"#ab4a48", "rose":"#cc7588", "pale pink":"#e8afb8", "plum":"#76536b", "lavender":"#a999c4",
    "slate blue":"#526a8a", "sky blue":"#81afd1", "navy":"#334866", "teal":"#3e8685", "sea green":"#72a393",
    "sage":"#92a480", "olive":"#858047", "ochre":"#b39749", "sand":"#c7b58a", "cream":"#e8dfbd",
    "terracotta":"#be7759", "peach":"#dfae88", "brown":"#775a43", "charcoal":"#494c51", "silver":"#aeb3b6"
  }).map(([name,hex])=>({name,hex,v:fromHex(hex)}));
  // Signed cards are visible, constant directions, rather than whole colour-word positions.
  const colourCards = [
    {label:"lighter",delta:[.10,0,0]}, {label:"slightly lighter",delta:[.05,0,0]},
    {label:"rosier",delta:[0,.065,0]}, {label:"slightly rosier",delta:[0,.0325,0]},
    {label:"yellower",delta:[0,0,.065]}, {label:"slightly yellower",delta:[0,0,.0325]},
    {label:"lighter + bluer",delta:[.05,0,-.0325]}, {label:"darker + greener",delta:[-.05,-.0325,0]},
    {label:"rosier + bluer",delta:[0,.0325,-.0325]}
  ];
  function colourThrow(start, tiles) {
    return start.map((x,i)=>x+tiles.reduce((s,t)=>s+t.sign*colourCards[t.index].delta[i],0));
  }
  function allColourThrows(start,target) {
    const out=[];
    function rec(from,tiles) {
      if(tiles.length) {
        const v=colourThrow(start,tiles);
        if(inGamut(v)) out.push({tiles:[...tiles],v,distance:dist(v,target)});
      }
      if(tiles.length===3) return;
      for(let i=from;i<colourCards.length;i++) for(const sign of [1,-1]) rec(i+1,[...tiles,{index:i,sign}]);
    }
    rec(0,[]);
    return out.sort((a,b)=>a.distance-b.distance || a.tiles.length-b.tiles.length);
  }
  function colourBoards() {
    // Independent, deterministic boards. Filter mechanically; keep names/swatches fixed.
    const out=[];
    for(const start of colours) for(const target of colours) {
      if(dist(start.v,target.v)<.14 || dist(start.v,target.v)>.29) continue;
      const par=allColourThrows(start.v,target.v)[0];
      if(par.distance<.035 && par.tiles.length>=2) out.push({start,target,par});
    }
    return out.filter((x,i)=>i%7===0).slice(0,12);
  }

  // A deliberately small transport ontology, hand-authored, not learned or a complete vehicle model.
  const dimensions=["medium","power","body","job"];
  const vehicles={
    "bicycle":["road","pedals","open","personal"], "motorcycle":["road","motor","open","personal"],
    "car":["road","motor","enclosed","personal"], "bus":["road","motor","enclosed","passengers"],
    "truck":["road","motor","enclosed","cargo"], "rowboat":["water","muscle","open","personal"],
    "sailboat":["water","wind","open","personal"], "ferry":["water","motor","enclosed","passengers"],
    "cargo ship":["water","motor","enclosed","cargo"], "airliner":["air","motor","enclosed","passengers"],
    "helicopter":["air","motor","enclosed","personal"], "passenger train":["rail","motor","enclosed","passengers"]
  };
  const featureCards=[
    {label:"put on rails",set:{medium:"rail",body:"enclosed"}},
    {label:"give it wings",set:{medium:"air"}},
    {label:"build a hull",set:{medium:"water",body:"open"}},
    {label:"fit road wheels",set:{medium:"road"}},
    {label:"add an engine",set:{power:"motor"}},
    {label:"fit pedals",set:{power:"pedals"}},
    {label:"fit a sail",set:{power:"wind",body:"open"}},
    {label:"use oars",set:{power:"muscle",body:"open"}},
    {label:"fit a cabin",set:{body:"enclosed"}},
    {label:"open it up",set:{body:"open"}},
    {label:"carry passengers",set:{job:"passengers"}},
    {label:"carry freight",set:{job:"cargo"}},
    {label:"make it personal",set:{job:"personal"}},
    {label:"fit a passenger cabin",set:{body:"enclosed",job:"passengers"}},
    {label:"fit a cargo cabin",set:{body:"enclosed",job:"cargo"}}
  ];
  const featureDistance=(a,b)=>a.reduce((s,x,i)=>s+(x!==b[i]),0);
  function featureThrow(start,indices) {
    const v=[...start];
    for(const index of indices) for(const [key,val] of Object.entries(featureCards[index].set)) v[dimensions.indexOf(key)]=val;
    return v;
  }
  function solveFeatures(start,target,hand) {
    const out=[];
    function rec(tiles) {
      const v=featureThrow(start,tiles);
      if(tiles.length) out.push({tiles:[...tiles],v,distance:featureDistance(v,target)});
      if(tiles.length===3) return;
      for(const index of hand) if(!tiles.includes(index)) rec([...tiles,index]);
    }
    rec([]);
    return out.sort((a,b)=>a.distance-b.distance||a.tiles.length-b.tiles.length);
  }
  const featureBoards=[
    ["rowboat","airliner",[1,2,4,6,13,10,11,12,0]],
    ["bicycle","ferry",[2,3,4,5,7,13,10,11,12]],
    ["sailboat","truck",[0,1,2,3,4,7,14,10,11]],
    ["car","sailboat",[0,1,2,3,4,6,8,11,12]],
    ["truck","passenger train",[0,1,2,3,4,8,9,10,12]],
    ["bus","rowboat",[1,2,3,5,6,7,8,11,12]]
  ].map(([start,target,hand])=>({start,target,hand,par:solveFeatures(vehicles[start],vehicles[target],hand)[0]}));

  // Edges are explicit authored ordinary facts. Reverse traversal is labelled with the inverse.
  // No unrestricted "is a thing" hubs. No embedding, snapping, or spelling-based exclusion.
  const edges=[
    ["oak","acorn","produces","grows on"],["squirrel","acorn","eats","is eaten by"],
    ["fox","squirrel","hunts","is hunted by"],["fox","woodland","lives in","is home to"],
    ["oak","woodland","grows in","contains"],["owl","woodland","lives in","is home to"],
    ["owl","mouse","hunts","is hunted by"],["mouse","seed","eats","is eaten by"],
    ["sunflower","seed","produces","can grow into"],["sunflower","soil","grows in","supports"],
    ["oak","leaf","has","can be part of"],["caterpillar","leaf","eats","is eaten by"],
    ["caterpillar","butterfly","becomes","develops from"],["butterfly","nectar","drinks","feeds"],
    ["sunflower","nectar","provides","can come from"],["bee","nectar","collects","is collected by"],
    ["bee","sunflower","pollinates","is pollinated by"],["hedgehog","worm","eats","is eaten by"],
    ["worm","soil","lives in","is home to"],["hedgehog","woodland","lives in","is home to"],
    ["frog","fly","eats","is eaten by"],["frog","pond","lives in","is home to"],
    ["fish","pond","lives in","is home to"],["heron","fish","eats","is eaten by"],
    ["heron","frog","eats","is eaten by"],["duck","pond","lives in","is home to"],
    ["duck","egg","lays","is laid by"],["owl","egg","lays","is laid by"],
    ["duck","feather","has","can be part of"],["owl","feather","has","can be part of"],
    ["mouse","woodland","can live in","can be home to"],["fly","nectar","can feed on","can feed"]
  ];
  function neighbours(word) {
    return edges.flatMap(([a,b,f,r])=>a===word?[{to:b,relation:f}]:b===word?[{to:a,relation:r}]:[]);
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
  const graphBoards=[["acorn","pond"],["squirrel","butterfly"],["heron","soil"],["bee","owl"],["egg","sunflower"],["oak","fish"]].map(([start,target])=>({start,target,par:path(start,target)}));
  const api={dist,fromHex,toLinear,toHex,inGamut,colours,colourCards,colourThrow,allColourThrows,colourBoards,dimensions,vehicles,featureCards,featureDistance,featureThrow,solveFeatures,featureBoards,edges,neighbours,path,graphBoards};
  if(typeof module!=="undefined"&&module.exports) module.exports=api; else root.IntuitiveMaps=api;
})(typeof window!=="undefined"?window:globalThis);
