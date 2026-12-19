// Relationships are reversible for travel. Each direction has its own wording.
(function (root) {
  "use strict";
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

  const boards = [
    ["squirrel","butterfly"], ["bee","owl"], ["egg","sunflower"],
    ["heron","soil"], ["frog","owl"], ["acorn","pond"],
    ["oak","fish"], ["hedgehog","heron"], ["squirrel","heron"]
  ].map(([start,target]) => ({start, target, par:path(start,target).length-1}));

  // Enumerate loop-free paths breadth first, including all ties at the shortest
  // distance. The chart compares these with the actual trail, loops included.
  function alternatives(start,target) {
    const routes = [], queue = [[start]];
    for (const route of queue) {
      if (routes.length >= 8 && route.length > routes[0].length) break;
      const here = route.at(-1);
      if (here === target) routes.push(route);
      else for (const {to} of neighbours(here)) {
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

  const api = {neighbours,path,boards,alternatives,assess};
  if (typeof module !== "undefined") module.exports = api;
  else root.Woodland = api;
})(globalThis);
