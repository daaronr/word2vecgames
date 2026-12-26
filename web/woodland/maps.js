// Each row gives the words and the link to read in each direction.
(function (root) {
  "use strict";
  const woodlandEdges = [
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
  const woodlandPairs = [
    ["squirrel","butterfly"], ["bee","owl"], ["egg","sunflower"],
    ["heron","soil"], ["frog","owl"], ["acorn","pond"],
    ["oak","fish"], ["hedgehog","heron"], ["squirrel","heron"]
  ];

  // Keep the original graph for already shared puzzles. On the expanded map
  // every stop has at least three neighbours, including the way back.
  const moreWoodlandEdges = [
    ["mouse","acorn","can eat","can be eaten by"],
    ["fox","hedgehog","can prey on","can be hunted by"],
    ["squirrel","woodland","can live in","can be home to"],
    ["bee","leaf","can cut a piece from","can be cut by"],
    ["butterfly","sunflower","can feed on nectar from","can feed"],
    ["duck","caterpillar","can eat","can be eaten by"],
    ["fish","fly","can catch","can be caught by"],
    ["heron","feather","has","can come from"],
    ["seed","soil","can sprout in","can contain"],
    ["worm","leaf","can eat","can be eaten by"],
    ["heron","egg","lays","can be laid by"],
    ["fish","egg","can hatch from","can hatch into"]
  ];

  const headlineEdges = [
    ["Beyoncé","Super Bowl","sang at halftime during","featured a halftime show by"],
    ["Beyoncé","Grammys","has won multiple awards at","have honored"],
    ["Adele","Grammys","has won multiple awards at","have honored"],
    ["Adele","London","was born in","is the birthplace of"],
    ["Adele","Skyfall","sang the theme song for","has a theme song by"],
    ["Skyfall","Oscars","won Best Original Song at","honored the title song from"],
    ["Oscars","Hollywood","have been held in","has hosted"],
    ["Hollywood","Los Angeles","is a neighborhood in","includes the neighborhood of"],
    ["Los Angeles","Olympics","has hosted","have been held in"],
    ["London","Olympics","has hosted","have been held in"],
    ["London","Wimbledon","hosts the tennis tournament at","takes place in"],
    ["Serena Williams","Wimbledon","won singles titles at","has been won by"],
    ["Serena Williams","US Open","won singles titles at","has been won by"],
    ["US Open","New York City","is a tennis tournament in","hosts the tennis tournament known as"],
    ["New York City","Broadway","is home to the theaters of","is a theater district in"],
    ["Broadway","Tony Awards","celebrates its best shows at","honor shows on"],
    ["Hamilton","Tony Awards","won Best Musical at","gave Best Musical to"],
    ["Hamilton","Broadway","opened on","has staged the musical"],
    ["Hamilton","White House","sent its cast to perform at","hosted the cast of"],
    ["newspaper","concert","can publish a review of","can get a review in"],
    ["Hamilton","Pulitzer Prize","won","for drama went to the musical"],
    ["Pulitzer Prize","journalism","can reward excellence in","can earn a reporter"],
    ["reporter","journalism","works in","is the profession of"],
    ["reporter","newspaper","can write for","can employ"],
    ["newspaper","front page","puts its top stories on","carries the biggest stories in"],
    ["front page","headline","usually features","can run across"],
    ["headline","election","can announce the result of","can be the subject of"],
    ["election","president","can decide who becomes","can win"],
    ["president","White House","lives in","is the official residence of"],
    ["White House","Washington, DC","stands in","is home to"],
    ["Washington, DC","Capitol","is the site of","stands in"],
    ["Congress","Capitol","meets in","is the meeting place of"],
    ["election","Congress","can decide who sits in","gains new members through"],
    ["reporter","White House","can attend a press briefing at","can issue a press pass to"],
    ["reporter","live TV","can break news on","can carry a dispatch from"],
    ["live TV","Super Bowl","brings fans every play of","airs on"],
    ["live TV","Oscars","lets viewers watch the winners at","are broadcast on"],
    ["Super Bowl","stadium","is played in","can host"],
    ["Olympics","stadium","often open in","can host the opening ceremony of"],
    ["stadium","concert","can host","can fill"],
    ["Beyoncé","concert","can headline","can feature a performance by"],
    ["concert","Broadway","can feature songs from","can supply the songs for"]
  ];
  const headlinePairs = [
    ["Beyoncé","White House"], ["Hamilton","Wimbledon"], ["stadium","Skyfall"],
    ["Adele","Congress"], ["Hollywood","New York City"], ["Serena Williams","Grammys"],
    ["Capitol","concert"], ["Tony Awards","Olympics"], ["headline","London"]
  ];
  const maps = {
    woodland: {name:"Woodland Routes", slug:"woodland", edges:woodlandEdges, pairs:woodlandPairs},
    expanded: {name:"Woodland Routes", slug:"woodland", edges:[...woodlandEdges,...moreWoodlandEdges], pairs:woodlandPairs},
    headlines: {
      name:"Headline Routes", slug:"headlines", edges:headlineEdges, pairs:headlinePairs,
      articles: {
        "Super Bowl":"the ", Grammys:"the ", Oscars:"the ", Olympics:"the ", "US Open":"the ",
        "Tony Awards":"the ", "Pulitzer Prize":"a ", reporter:"a ", newspaper:"a ", "front page":"the ",
        headline:"a ", election:"an ", president:"the U.S. ", "White House":"the ", Capitol:"the U.S. ",
        stadium:"a ", concert:"a "
      }
    }
  };
  if (typeof module !== "undefined") module.exports = maps;
  else root.RouteMaps = maps;
})(globalThis);
