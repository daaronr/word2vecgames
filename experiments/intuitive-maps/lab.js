(function(){
  "use strict";
  const M=window.IntuitiveMaps, mount=document.getElementById("game");
  const boards={colour:M.colourBoards(),features:M.featureBoards,graph:M.graphBoards};
  let mode="colour", number=0, picked=[], throws=[], reveal=false, message="", trail=[], human=null, humanChoice=null;
  const el=(tag,attrs={},...children)=>{
    const e=document.createElement(tag);
    for(const [key,value] of Object.entries(attrs)) {
      if(key.startsWith("on"))e.addEventListener(key.slice(2),value);
      else if(key==="class")e.className=value;
      else e.setAttribute(key,value);
    }
    for(const c of children.flat(Infinity)) if(c!=null)e.append(typeof c==="string"?document.createTextNode(c):c);
    return e;
  };
  function reset(){picked=[];throws=[];reveal=false;message="";humanChoice=null;trail=mode==="graph"?[boards.graph[number%boards.graph.length].start]:[];render();}
  function next(){number++;reset();}
  function choose(index,sign){
    const existing=picked.findIndex(t=>t.index===index);
    if(existing>=0){if(picked[existing].sign===sign)picked.splice(existing,1);else picked[existing].sign=sign;}
    else if(picked.length<3)picked.push({index,sign});
    else message="Choose at most three cards. Remove one first.";
    render();
  }
  function actionButtons(throwFn,disabled){return el("div",{class:"actions"},
    el("button",{class:"primary",...(disabled?{disabled:""}:{}),onclick:throwFn},mode==="features"?"Try this build":"Throw"),
    el("button",{onclick:()=>{picked=[];message="";render();}},"Clear cards"),
    el("button",{onclick:()=>{reveal=true;render();}},"Show best move"),
    el("button",{onclick:next},"Next round"));}
  function panel(label,name,v,hex,extraClass="") {return el("div",{class:"panel "+extraClass},el("small",{},label),el("strong",{},name),
    hex?el("div",{class:"swatch",style:"background:"+hex}):null,
    v?el("span",{class:"muted"},"L "+v[0].toFixed(2)+" · a "+v[1].toFixed(2)+" · b "+v[2].toFixed(2)):null);}
  function colourText(tiles){return tiles.map(t=>(t.sign>0?"+ ":"− ")+M.colourCards[t.index].label).join(" ");}
  function colourPlot(b,v){
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 440 220");svg.setAttribute("class","plot");svg.setAttribute("role","img");svg.setAttribute("aria-label","Colour plane: green to rosy horizontally, blue to yellow vertically. Lightness is listed separately.");
    const nodes=[['line',{x1:220,y1:20,x2:220,y2:190,stroke:'#bdcbbd'}],['line',{x1:25,y1:108,x2:415,y2:108,stroke:'#bdcbbd'}],['text',{x:25,y:210},'greener ← → rosier'],['text',{x:270,y:25},'yellower ↑'],['text',{x:270,y:185},'bluer ↓']];
    for(const [name,c]of [["start",b.start.v],["target",b.target.v],["ball",v]]) {
      const x=220+c[1]*600,y=108-c[2]*600;
      nodes.push(['circle',{cx:x,cy:y,r:name==="start"?8:name==="ball"?4:7,class:name}]);
    }
    for(const [tag,attrs,text]of nodes){const n=document.createElementNS(svg.namespaceURI,tag);for(const[k,a]of Object.entries(attrs))n.setAttribute(k,a);if(text)n.textContent=text;svg.append(n);}return svg;
  }
  function renderColour(){
    const b=boards.colour[number%boards.colour.length], v=M.colourThrow(b.start.v,picked), hex=M.toHex(v), d=M.dist(v,b.target.v);
    const shown=!picked.length&&throws.length?throws.at(-1).v:v, shownHex=M.toHex(shown);
    const fragment=el("div",{},el("h2",{},"Colour bocce"),el("p",{class:"intro"},"Start with the left swatch. Use up to three cards to approach the target. + follows the named direction; − reverses it. Cards reset for each throw. Four throws; your best counts."),
      el("div",{class:"board"},panel("start",b.start.name,b.start.v,b.start.hex),panel("target",b.target.name,b.target.v,b.target.hex),panel(!picked.length&&throws.length?"last throw":"preview",shownHex?"Your colour":"Outside screen gamut",shown,shownHex,"preview")),
      el("p",{class:"tries"},"Round "+(number+1)+" · "+(4-throws.length)+" throws left · "+picked.length+" of 3 cards selected"),
      el("p",{class:"muted"},"White ring: start · yellow: target · red dot: your ball. The plot shows two colour axes; lightness is the third. Distance uses all three."),colourPlot(b,shown),
      el("details",{},el("summary",{},"How the map works"),el("p",{},"Colours have Oklab coordinates: lightness, green–red, blue–yellow. Cards are fixed displacements in that space. The score is direct distance × 100; lower is better. There is no nearest-word ranking. This is a perceptual colour game; it does not simulate mixing paints or lights.")),
      el("div",{class:"cards"},M.colourCards.map((card,index)=>{const selected=picked.find(t=>t.index===index);return el("div",{class:"tile"+(selected?" selected":"")},el("p",{},card.label),el("small",{},card.delta.map((x,i)=>x?"L a b".split(" ")[i]+" "+(x>0?"+":"")+x.toFixed(3):"").filter(Boolean).join(" · ")),el("div",{class:"row"},...[1,-1].map(sign=>el("button",{"aria-label":(sign>0?"Add ":"Reverse ")+card.label,"aria-pressed":String(!!selected&&selected.sign===sign),onclick:()=>choose(index,sign)},sign>0?"+":"−"))));})),
      el("div",{class:"status"},message || (hex?"Preview distance: "+(100*d).toFixed(2):"This move leaves the screen’s colour gamut. Try a smaller step.")),
      actionButtons(()=>{throws.push({distance:d,tiles:[...picked],v});message="Throw "+throws.length+": distance "+(100*d).toFixed(2)+". Best: "+(100*Math.min(...throws.map(t=>t.distance))).toFixed(2);picked=[];if(throws.length===4)reveal=true;render();},!picked.length||!hex||throws.length>=4),
      throws.length?el("ol",{class:"muted"},throws.map(t=>el("li",{},colourText(t.tiles)+" · distance "+(100*t.distance).toFixed(2)))):null,
      reveal?el("div",{class:"hint"},"Best legal throw: "+colourText(b.par.tiles)+". Distance "+(100*b.par.distance).toFixed(2)+". "+b.par.tiles.length+" cards."):null);
    return fragment;
  }
  function description(v,target){return el("dl",{},M.dimensions.flatMap((dim,i)=>[el("dt",{},dim),el("dd",{class:target&&v[i]!==target[i]?"changed":""},v[i])]));}
  function renderFeatures(){
    const b=boards.features[number%boards.features.length], start=M.vehicles[b.start], target=M.vehicles[b.target], v=M.featureThrow(start,picked.map(t=>t.index)), d=M.featureDistance(v,target);
    const shown=!picked.length&&throws.length?throws.at(-1).v:v,shownD=M.featureDistance(shown,target);
    return el("div",{},el("h2",{},"Vehicle workshop"),el("p",{class:"intro"},"Turn one vehicle description into another using up to three cards, in the order you choose them. Some cards change two properties. A later card can overwrite an earlier one. Four attempts; fewest mismatched properties wins."),
      el("div",{class:"board"},el("div",{class:"panel"},el("small",{},"start"),el("strong",{},b.start),description(start)),el("div",{class:"panel"},el("small",{},"target"),el("strong",{},b.target),description(target)),el("div",{class:"panel preview"},el("small",{},!picked.length&&throws.length?"last build":"your build"),el("strong",{},shownD===0?b.target:"Working description"),description(shown,target))),
      el("p",{class:"tries"},"Round "+(number+1)+" · "+(4-throws.length)+" attempts left"),
      el("div",{class:"cards"},b.hand.map(index=>{const card=M.featureCards[index],at=picked.findIndex(t=>t.index===index);return el("div",{class:"tile"+(at>=0?" selected":"")},el("button",{"aria-pressed":String(at>=0),onclick:()=>choose(index,1)},(at>=0?(at+1)+". ":"")+card.label),el("small",{},Object.entries(card.set).map(([k,v])=>k+" → "+v).join(" · ")));})),
      el("p",{},"Order: "+(picked.map(t=>M.featureCards[t.index].label).join(" → ")||"No cards yet")),
      el("div",{class:"status"},message||d+" of 4 properties still differ."),
      actionButtons(()=>{throws.push({distance:d,tiles:[...picked],v});message="Attempt "+throws.length+": "+d+" differences. Best: "+Math.min(...throws.map(t=>t.distance))+".";picked=[];if(throws.length===4||d===0)reveal=true;render();},!picked.length||throws.length>=4),
      throws.length?el("ol",{class:"muted"},throws.map(t=>el("li",{},t.tiles.map(c=>M.featureCards[c.index].label).join(" → ")+" · "+t.distance+" differences"))):null,
      reveal?el("div",{class:"hint"},"One best build: "+b.par.tiles.map(i=>M.featureCards[i].label).join(" → ")+". "+b.par.distance+" differences; "+b.par.tiles.length+" cards."):null,
      el("details",{},el("summary",{},"Why this is interpretable"),el("p",{},"Every card edits the listed properties directly. Unlisted properties stay put. Vehicle names are deliberately simplified prototypes, not a full engineering taxonomy. A hybrid description can exist between named vehicles; it is never silently snapped to a different word.")));
  }
  function renderGraph(){
    const b=boards.graph[number%boards.graph.length], here=trail[trail.length-1]||b.start, budget=b.par.length+1, done=here===b.target, used=trail.length-1;
    return el("div",{},el("h2",{},"Woodland routes"),el("p",{class:"intro"},"Reach the target through ordinary facts. Every move follows the relationship printed on a card. Go either way along a connection; its wording changes with the direction. Try to match the shortest route."),
      el("div",{class:"row"},panel("start",b.start),panel("target",b.target),panel("you are at",here)),
      el("p",{class:"path"},trail.join(" → ")),el("p",{class:"score"},used+" steps · "+Math.max(0,budget-used)+" left"),
      el("div",{class:"neighbours"},M.neighbours(here).map(n=>el("button",{...((done||used>=budget)?{disabled:""}:{}),onclick:()=>{const before=M.path(here,b.target).length-1;trail.push(n.to);const after=M.path(n.to,b.target).length-1;message=here+" "+n.relation+" "+n.to+". "+(after<before?"Closer.":after>before?"One step farther.":"Same distance.");render();}},el("small",{},n.relation),n.to))),
      el("div",{class:"status"},done?"Reached "+b.target+" in "+used+" steps. Shortest possible: "+(b.par.length-1)+".":message||"Choose a relationship to follow."),
      used>=budget&&!done?el("div",{class:"hint"},"Out of steps. Try the round again, or inspect a shortest route."):null,
      el("div",{class:"actions"},el("button",{onclick:reset},"Restart round"),el("button",{onclick:()=>{reveal=true;render();}},"Show shortest route"),el("button",{onclick:next},"Next round")),
      reveal?el("div",{class:"hint"},b.par.join(" → ")+" ("+(b.par.length-1)+" steps)"):null,
      el("details",{},el("summary",{},"How the map works"),el("p",{},"Distance is the number of graph edges on the shortest route to the target. These are 32 hand-authored connections, offered as a prototype to review. They describe common possibilities, not every individual animal or plant. No word vectors are involved; every route has a readable chain of relationships.")));
  }
  async function renderHuman(){
    if(!human){mount.replaceChildren(el("p",{},"Loading the small human-derived map…"));try{human=await fetch("human-subset.json").then(r=>{if(!r.ok)throw new Error(r.status);return r.json();});render();}catch(e){mount.replaceChildren(el("p",{},"Could not load the local data. Serve this folder with the command in README.md."));}return;}
    const [a,b,c]=human.triplets[number%human.triplets.length];
    const dot=(x,y)=>human.vectors[x].reduce((s,v,i)=>s+v*human.vectors[y][i],0);
    const sb=dot(a,b),sc=dot(a,c), winner=sb>=sc?b:c;
    const contributions=human.labels.map((label,i)=>({label,amount:human.vectors[a][i]*(human.vectors[winner][i]-human.vectors[winner===b?c:b][i])})).sort((x,y)=>y.amount-x.amount).slice(0,5);
    const max=Math.max(...contributions.map(x=>x.amount));
    const contributionBars=el("div",{class:"bars"},contributions.map(x=>
      el("div",{class:"bar","data-contribution":x.amount},el("span",{},x.label+" · "+x.amount.toFixed(2)),
        el("div",{class:"track"},el("div",{class:"fill",style:"width:"+(100*Math.max(0,x.amount)/Math.max(max,1e-12))+"%"})))));
    mount.replaceChildren(el("div",{},el("h2",{},"A map learned from people"),el("p",{class:"intro"},"Which is more similar to “"+a+"”: “"+b+"” or “"+c+"”? These are real THINGS/SPoSE object coordinates fitted to human judgments of photographs, using the native dot-product comparison."),
      el("div",{class:"row"},...[b,c].map(word=>el("button",{onclick:()=>{humanChoice=word;render();},"aria-pressed":String(humanChoice===word)},word))),
      humanChoice?el("div",{class:"hint"},"The human-derived map favours “"+winner+"”. Your prediction "+(humanChoice===winner?"agrees.":"differs.")+" Scores: "+b+" "+sb.toFixed(2)+", "+c+" "+sc.toFixed(2)+"."):null,
      humanChoice?el("div",{},el("p",{},"Largest dimension contributions to that difference (bar lengths relative to the largest):"),contributionBars,el("p",{class:"muted"},"Labels are researchers’ interpretations of learned dimensions. They help explain this comparison; they do not establish a logical rule for adding whole objects.")):null,
      el("div",{class:"actions"},el("button",{onclick:next},"Next comparison")),
      el("p",{class:"muted"},human.citation+". "+human.changes),el("a",{href:human.source},"Official data and licence")));
  }
  function render(){
    document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===mode)));
    if(mode==="human")return renderHuman();
    mount.replaceChildren(mode==="colour"?renderColour():mode==="features"?renderFeatures():renderGraph());
  }
  document.querySelectorAll("nav button").forEach(b=>b.addEventListener("click",()=>{mode=b.dataset.mode;number=0;reset();}));
  reset();
})();
