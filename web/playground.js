/* Word Bocce playground. The same three names, judged by different rules. */
(function (root) {
  "use strict";

  // Fixed examples of each colour name. An author can choose a different swatch.
  const colours = {
    red: "#e33132", orange: "#ff9019", yellow: "#fadd27", lime: "#b1db36",
    green: "#249851", blue: "#2656dc", navy: "#152858", purple: "#7938a5",
    pink: "#ffa5c2", rose: "#d85379", peach: "#ffc89a", cream: "#fff6cc",
    white: "#ffffff", silver: "#bfc4ca", gray: "#808080", black: "#141519",
    brown: "#805033", gold: "#dba72e", olive: "#828735", violet: "#9558dd"
  };

  // A deliberately small set of game profiles. Each column has one vote.
  const fields = ["Group", "Covering", "Movement", "Birth"];
  const animals = {
    cat:       ["mammal", "fur", "walking", "live birth"],
    dog:       ["mammal", "fur", "walking", "live birth"],
    bat:       ["mammal", "fur", "flying", "live birth"],
    dolphin:   ["mammal", "smooth skin", "swimming", "live birth"],
    whale:     ["mammal", "smooth skin", "swimming", "live birth"],
    seal:      ["mammal", "fur", "swimming", "live birth"],
    owl:       ["bird", "feathers", "flying", "eggs"],
    eagle:     ["bird", "feathers", "flying", "eggs"],
    duck:      ["bird", "feathers", "swimming", "eggs"],
    chicken:   ["bird", "feathers", "walking", "eggs"],
    frog:      ["amphibian", "smooth skin", "hopping", "eggs"],
    snake:     ["reptile", "scales", "sliding", "eggs"],
    butterfly: ["insect", "outer shell", "flying", "eggs"],
    ant:       ["insect", "outer shell", "walking", "eggs"],
    bee:       ["insect", "outer shell", "flying", "eggs"]
  };

  // Natural Earth, 1:50m populated places, rounded [longitude, latitude].
  // https://www.naturalearthdata.com/downloads/50m-cultural-vectors/50m-populated-places/
  const cities = {
    London: [-0.12,51.50], Paris: [2.35,48.86], Rome: [12.48,41.90], Berlin: [13.40,52.52],
    Boston: [-71.07,42.33], Tokyo: [139.75,35.69], Beijing: [116.39,39.90], Madrid: [-3.69,40.40],
    Cairo: [31.25,30.05], Delhi: [77.23,28.67], Miami: [-80.23,25.79], Chicago: [-87.64,41.85],
    Moscow: [37.61,55.75], Sydney: [151.21,-33.87], Toronto: [-79.39,43.66], Dublin: [-6.26,53.35],
    Vienna: [16.36,48.20], Venice: [12.33,45.44], Milan: [9.20,45.47], Mumbai: [72.88,19.07],
    Seattle: [-122.32,47.60], Seoul: [127,37.57], Shanghai: [121.43,31.22], Lisbon: [-9.15,38.72],
    Athens: [23.73,37.99], Oslo: [10.75,59.92], Istanbul: [28.97,41.02], Singapore: [103.85,1.29]
  };

  // sRGB to Oklab, Björn Ottosson, https://bottosson.github.io/posts/oklab/
  function lab(hex) {
    const [r, g, b] = [1, 3, 5].map(i => {
      const c = parseInt(hex.slice(i, i + 2), 16) / 255;
      return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
    });
    const l = Math.cbrt(.4122214708*r + .5363325363*g + .0514459929*b);
    const m = Math.cbrt(.2119034982*r + .6806995451*g + .1073969566*b);
    const s = Math.cbrt(.0883024619*r + .2817188376*g + .6299787005*b);
    return [.2104542553*l + .793617785*m - .0040720468*s,
      1.9779984951*l - 2.428592205*m + .4505937099*s, .0259040371*l + .7827717662*m - .808675766*s];
  }

  function km([x, y], [u, v]) {
    const rad = Math.PI / 180;
    const a = Math.sin((y-v)*rad/2)**2 + Math.cos(y*rad)*Math.cos(v*rad)*Math.sin((x-u)*rad/2)**2;
    return 2 * 6371 * Math.asin(Math.sqrt(Math.min(1, a)));
  }

  const themes = { colours, animals, cities };
  function distance(theme, a, b, enabled) {
    if (theme === "cities") return km(cities[a], cities[b]);
    if (theme === "animals") return animals[a].filter((v, i) => (!enabled || enabled[i]) && v !== animals[b][i]).length;
    const other = lab(colours[b]);
    return 100 * Math.hypot(...lab(colours[a]).map((v, i) => v - other[i]));
  }

  const maps = { sense: "Common sense", text: "Raw text", tokens: "AI tokens" };
  const keys = (theme) => Object.keys(maps).filter(key => theme !== "cities" || key !== "sense");
  const keyOf = (key, word) => key === "tokens" ? "␣" + word : word.toLowerCase();

  function similarity(rows, a, b) {
    if (a === b) return 1;
    const i = rows[a].length, j = rows[b].length;
    return (i > j ? rows[a][j] : rows[b][i]) / 1e6;
  }

  function compare(tables, theme, [jack, a, b], enabled) {
    const result = {};
    for (const key of ["physical", ...keys(theme)]) {
      const physical = key === "physical";
      const values = [a, b].map(w => physical ? distance(theme, jack, w, enabled) : similarity(tables[theme][key], jack, w));
      const difference = (values[0] - values[1]) * (physical ? 1 : -1);
      result[key] = { values, winner: difference === 0 ? null : difference < 0 ? a : b };
    }
    return result;
  }

  // A round contains both agreements and reversals. Explanations describe the
  // measured result or suggest a hypothesis, never infer a model's reasoning.
  const decks = {
    colours: [
      ["blue navy yellow", "sense", "Navy can name a colour or a fleet. Try replacing yellow with cream in free play."],
      ["red pink navy", "text", "Pink and red can describe the same things, from roses to a sunset. Both rules favour pink here."],
      ["gold silver yellow", "text", "Gold and silver are metals and medals as well as colours. Change the target to yellow and see what happens."],
      ["white cream black", "tokens", "Black and white are opposites that often come as a pair. Their swatches sit at opposite ends of the lightness scale."],
      ["purple violet gray", "sense", "Look at Raw text below. It flips the choice that Common sense makes."],
      ["orange red navy", "tokens", "Even with another meaning for orange and navy, the maps can still agree."],
      ["green lime purple", "text", "Lime can mean a fruit. Try swapping lime for yellow to test another colour name."],
      ["rose peach black", "sense", "Two swatches can sit close together even when the words can also name a flower and a fruit."],
      ["pink rose green", "tokens", "Rose and green are nearly tied on Common sense. Compare the gap on the other maps."],
      ["yellow orange brown", "text", "Common sense and Raw text agree with the swatches. The token map just tips the other way."]
    ],
    animals: [
      ["bat owl cat", "sense", "A bat and an owl both fly. A bat and a cat match on the other traits. In free play, try counting movement alone."],
      ["whale dolphin duck", "text", "All three swim in this game. The other traits separate the mammals from the bird."],
      ["bee butterfly cat", "text", "The insect profiles are identical here. Words like butterfly can turn up outside animal stories, too."],
      ["cat bat snake", "tokens", "Bat can mean sports equipment too. See how the two whole-word maps differ from the token map."],
      ["duck eagle bat", "text", "An eagle and a duck share feathers. A bat can also be something you swing, and duck is a verb."],
      ["dog cat owl", "sense", "The four traits miss plenty of differences between a dog and a cat. What would a fifth trait be?"],
      ["dolphin seal eagle", "tokens", "Dolphins, seals and eagles also lend their names to teams and organisations. The token map picks a different neighbour."],
      ["chicken duck cat", "sense", "We gave each animal just one kind of movement. Giving the duck walking instead would make these two bird profiles identical."],
      ["owl chicken dog", "text", "A chicken and an owl are both birds. A language map can put two words close without giving them the same biological group."],
      ["ant bee eagle", "sense", "A bee and an eagle both fly. Try counting only movement in free play. What happens to the ant’s two choices?"]
    ],
    cities: [
      ["London Venice Sydney", "text", "London and Sydney are far apart but share a language. The word map can pick up links that a ruler misses."],
      ["Tokyo Shanghai Seoul", "tokens", "Seoul wins on both measures here. Try changing Seoul to Beijing in free play."],
      ["Moscow Dublin Beijing", "text", "Moscow and Beijing can stand for national governments in news reports. A word map can capture that association."],
      ["Beijing Seoul Shanghai", "tokens", "Shanghai shares a country with Beijing. Seoul is a little closer by air. Check which way Raw text goes."],
      ["Boston Toronto Miami", "text", "Toronto is across a national border and still much closer than Miami."],
      ["Sydney Tokyo London", "tokens", "Look at the gap in kilometres. A close link between two names can span most of the globe."],
      ["Paris London Rome", "tokens", "London is a short trip from Paris. On Raw text the choice is much closer than the distances suggest."],
      ["Cairo Athens Mumbai", "text", "Athens sits across the Mediterranean from Cairo. The two language maps split on this one."],
      ["Madrid Lisbon Tokyo", "text", "This time being neighbours on the Iberian Peninsula goes with a close language match."],
      ["Berlin Vienna Madrid", "tokens", "Vienna and Berlin are relatively close and share a language. Here the clues point the same way."]
    ]
  };

  const rules = {
    colours: ["Colours", "Swatch", "Which swatch is closer?", "Compare lightness, green to red, and blue to yellow. A smaller gap wins."],
    animals: ["Animals", "Traits", "Which animal shares more traits?", "Count the matches in the table. We picked one way of moving for each animal."],
    cities: ["Cities", "Globe", "Which city is closer on Earth?", "Use the shortest distance over the globe. Think of a direct flight."]
  };
  const clues = {
    sense: "Common sense blends text with everyday facts. Look for a familiar connection.",
    text: "Raw text learns from Wikipedia and news. Which two names might appear in similar sentences?",
    tokens: "This map uses part of GPT-2’s token table. Each name begins with a space. Think of the contexts it could fit into."
  };

  // Restrict neighbours to this theme. Include everyone tied for first place.
  function nearest(tables, theme, jack, enabled) {
    const pool = Object.keys(themes[theme]).filter(w => w !== jack);
    const byMap = {};
    for (const key of ["physical", ...keys(theme)]) {
      const cost = key === "physical" ? w => distance(theme, jack, w, enabled)
        : w => -similarity(tables[theme][key], jack, w);
      const best = Math.min(...pool.map(cost));
      byMap[key] = pool.filter(w => cost(w) === best);
    }
    return byMap;
  }

  const mapNotes = {
    sense: "Text + everyday facts",
    text: "Wikipedia + news",
    tokens: "GPT-2’s vocabulary"
  };
  const lessons = {
    animals: {
      intro: "A bat flies like an owl and has fur like a cat. Which resemblance counts?",
      rule: "Count the traits that differ. Each checked trait counts once.",
      prompt: "What if the only thing that mattered was how they move?",
      action: "Count only movement",
      change: "Movement is the only trait we’re counting. The word maps still use the same words, so their scores stay put."
    },
    colours: {
      intro: "A colour has a look and a name. Two shades can look alike even if people use their names in very different ways.",
      rule: "Compare the swatches on three scales. The smaller the overall gap, the closer the colours.",
      prompt: "Both navy and purple look blue. Will the word maps treat them the same way?",
      action: "Replace navy with purple",
      change: "Look at how close the two word scores are now. A tiny lead still gets the gold highlight.",
      replace: ["navy", "purple"]
    },
    cities: {
      intro: "Two cities can be oceans apart and still appear in similar stories. Does the nearest city also have the closest name on a language map?",
      rule: "Measure the shortest distance over Earth’s surface in kilometres.",
      prompt: "Paris is even closer to London than Venice is. Will that change the language scores enough to beat Sydney?",
      action: "Replace Venice with Paris",
      change: "Paris closes most of the gap on the word maps. Look at how small Sydney’s lead is now.",
      replace: ["Venice", "Paris"]
    }
  };

  // Start from the same example as the first challenge. In each lesson only
  // one thing varies, so the player can trace a change to its source.
  function example(theme, changed) {
    const names = decks[theme][0][0].split(" ");
    const enabled = fields.map(f => !changed || theme !== "animals" || f === "Movement");
    if (changed && lessons[theme].replace) {
      const [old, next] = lessons[theme].replace;
      names[names.indexOf(old)] = next;
    }
    return { names, enabled };
  }

  // The game and the narrated example share the same scores and retry on failure.
  let scores;
  function loadScores() {
    return scores ||= fetch("playground-scores.json?v=1").then(r => {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).catch(error => { scores = null; throw error; });
  }

  function create({ h, s, explain, store, sfx, render, active, setHash, go, showGuide }) {
    const sessions = {};
    let theme = "colours", free = false, tables, pending, failed;
    function load() {
      if (pending) return;
      pending = true;
      failed = false;
      loadScores().then(data => { tables = data; }).catch(() => { failed = true; }).finally(() => {
        pending = false;
        if (active()) render();
      });
    }

    function shuffle(xs) {
      for (let i = xs.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [xs[i], xs[j]] = [xs[j], xs[i]];
      }
      return xs;
    }
    const size = 5;
    function deal(rest, replay = false) {
      // Each five-pair round mixes agreements with surprises. The first example
      // on a new visit is the one in the introduction to that theme.
      let deck = rest;
      if (!deck?.length) {
        const [intro, ...others] = decks[theme];
        const flips = [], same = [];
        for (const card of shuffle(others)) {
          const result = compare(tables, theme, card[0].split(" "));
          (result.physical.winner === result[card[1]].winner ? same : flips).push(card);
        }
        const first = [intro, ...shuffle([...flips.splice(0, 2), ...same.splice(0, 2)])];
        deck = [...(replay ? shuffle(first) : first), ...shuffle([...flips, ...same])];
      }
      return { cards: deck.slice(0, size).map(([names, map, tip]) => {
        const [jack, a, b] = names.split(" ");
        return { names: [jack, ...shuffle([a, b])], map, tip, picks: [] };
      }), rest: deck.slice(size), index: 0, points: 0 };
    }
    const bestKey = () => "playground:best:" + theme;
    const route = () => "playground/" + theme + (free ? "/free" : "");
    function select(t, explore) {
      theme = Object.hasOwn(themes, t) ? t : "colours";
      free = explore;
      setHash(route());
    }
    const button = (label, id, click, cls = "", attrs = {}) => h("button", {
      type: "button", class: cls, "data-key": "pg-" + id, onclick: click, ...attrs
    }, label);
    const focus = selector => document.querySelector(".pg " + selector)?.focus({ preventScroll: true });
    function refresh(selector) {
      render();
      if (selector) focus(selector);
    }
    function chooseTheme(t, explore) {
      select(t, explore);
      refresh();
      if (document.querySelector(".pg").getBoundingClientRect().top < 0) window.scrollTo(0, 0);
    }

    function answer(game, card, name) {
      const step = card.picks.length;
      if (step >= 2) return;
      const result = compare(tables, theme, card.names);
      const right = result[step ? card.map : "physical"].winner === name;
      card.picks.push(name);
      if (right) game.points++;
      if (step && game.index === size - 1) store.set(bestKey(), Math.max(game.points, store.get(bestKey(), 0)));
      if (step && right && card.picks[0] === result.physical.winner) sfx.win();
      else if (right) sfx.tile(1);
      else sfx.untile();
      refresh(step ? ".pg-next" : ".pg-pick");
      document.querySelector(step ? ".pg-next" : ".pg-feedback")?.scrollIntoView({ block: "nearest" });
    }

    function cardFace(name, role) {
      return h("span", { class: "pg-face" },
        theme === "colours" && h("span", { class: "pg-swatch", style: "background:" + colours[name] }),
        h("span", {}, h("small", {}, role), h("strong", {}, name)));
    }

    function introduction(names) {
      const lesson = lessons[theme];
      const [jack, a, b] = names;
      const question = `Which is closer to “${jack}” — “${a}” or “${b}”?`;
      const intro = theme === "animals" && (jack !== "bat" || !names.includes("owl") || !names.includes("cat"))
        ? "Animals can look alike, move alike or belong to the same group. Which traits would you count?" : lesson.intro;
      return h("div", { class: "pg-intro" },
        h("p", {}, h("strong", {}, free ? question + " " : "What does “close” mean? "), intro),
        h("p", {}, "Each ", explain("playground", "map"), " has its own rule for closeness. ", free ?
          "The first compares the things themselves. The others compare patterns in how people use their names. Change any of the three names to see where the maps disagree." :
          "First compare the things themselves. Then guess which name a computer pairs with the target based on how people use words. Earn a point for each correct pick."));
    }

    function experiment(session) {
      const lesson = lessons[theme];
      const matches = changed => {
        const { names, enabled } = example(theme, changed);
        return session.names[0] === names[0] && names.every(w => session.names.includes(w)) &&
          enabled.every((on, i) => on === session.enabled[i]);
      };
      const original = matches(false), changed = matches(true);
      return h("div", { class: "pg-try" },
        h("p", {}, h("b", {}, original ? "Try this. " : changed ? "What changed? " : "Your turn. "),
          original ? lesson.prompt : changed ? lesson.change :
            theme === "animals" ? "Check or uncheck a trait. Watch the first row change while the word scores stay fixed." :
              "Change one name and predict which rows will switch winners."),
        button(original ? lesson.action : changed ? "Undo experiment" : "Load the example", "try", () => {
          const next = example(theme, original);
          // Keep the two columns in place if the player swapped them.
          if (original || changed) {
            const before = example(theme, changed);
            if (session.names[1] === before.names[2]) [next.names[1], next.names[2]] = [next.names[2], next.names[1]];
          }
          Object.assign(session, next, { trail: [] });
          sfx.tile(original ? 1 : -1);
          render();
        }, "pg-next"));
    }

    function metric(key, value, precision) {
      if (key !== "physical") return value.toFixed(precision);
      if (theme === "animals") return value + " different";
      if (theme === "cities") return value.toLocaleString(undefined, { maximumFractionDigits: precision }) + " km";
      return value.toFixed(precision);
    }

    function explainScores(names, result) {
      const [jack, a, b] = names;
      const { winner } = result.physical;
      const key = keys(theme).find(k => result[k].winner && result[k].winner !== winner) || "text";
      const language = result[key];
      const digits = precisionFor(key, language);
      const [left, right] = language.values.map(v => metric(key, v, digits));
      const sentence = language.winner ? `That puts “${language.winner}” closer to “${jack}”.` : "The two choices tie on this map.";
      const start = example(theme, false).names;
      const original = jack === start[0] && start.every(w => names.includes(w));
      const insight = theme === "animals" ? "Think of a story about flying at night. Bats and owls fit together. A book about mammals might group bats with cats. Each language map learned from different clues. We can see the result, but we can’t tell which clues mattered most." :
        theme === "colours" ? "“Blue” and “yellow” can fill the same blank in “a ___ shirt”. “Navy” can also refer to a fleet. Word associations can differ from what you see." :
          "London and Sydney are far apart, yet their names can appear in similar stories. The language maps don’t use the cities’ coordinates.";
      return h("div", { class: "pg-reading" },
        h("p", {}, h("b", {}, `On the ${maps[key]} map, `), `“${a}” scores ${left} and “${b}” scores ${right}. ${sentence}`),
        free && original && h("p", {}, insight),
        h("p", { class: "pg-note" }, "The language scores measure similarity. They aren’t probabilities. Compare the two scores in each row, since the scales differ across maps."));
    }

    function precisionFor(key, { values, winner }) {
      let precision = key === "physical" ? (theme === "cities" ? 0 : 1) : 3;
      while (winner && precision < 6 && values[0].toFixed(precision) === values[1].toFixed(precision)) precision++;
      return precision;
    }

    function scoreTable(names, result, chosen) {
      const [jack, a, b] = names;
      return h("div", { class: "pg-results", "aria-live": "polite" },
        h("table", {},
          h("caption", {}, "Which is closer to “" + jack + "”?",
            h("span", { class: "pg-note" }, "Gold marks the closer choice. Smaller gaps win the first row. Higher scores win the language rows.")),
          h("thead", {}, h("tr", {}, ["Map", a, b].map(w => h("th", { scope: "col" }, w)))),
          h("tbody", {}, Object.entries(result).map(([key, { values, winner }]) => {
            const precision = precisionFor(key, { values, winner });
            return h("tr", { class: key === chosen ? "pg-chosen" : "" },
              h("th", { scope: "row" }, maps[key] || rules[theme][1],
                h("small", {}, mapNotes[key] || (theme === "animals" ? "Fewer differences" : "Shorter distance"))),
              [a, b].map((w, i) => h("td", {}, h("span", { class: !winner || w === winner ? "pg-winner" : "" },
                h("span", { class: "sr" }, !winner ? "Tie " : w === winner ? "Closer " : ""),
                metric(key, values[i], precision)))));
          }))),
        result.physical.winner === null && h("p", { class: "pg-note" }, "Both choices tie on the first row, so both are gold."),
        explainScores(names, result),
        theme === "cities" && h("p", { class: "pg-note" }, "Common sense leaves out these city names."));
    }

    function traitGrid(names, session) {
      return h("div", { class: "pg-traits" },
        h("table", {}, h("thead", {}, h("tr", {}, ["Trait", ...names].map(n => h("th", { scope: "col" }, n)))),
          h("tbody", {}, fields.map((label, i) => {
            const enabled = !free || session.enabled[i];
            return h("tr", { class: enabled ? "" : "pg-muted" },
              h("th", { scope: "row" }, free ? h("label", {}, h("input", {
                type: "checkbox", "data-key": "pg-trait-" + i, checked: enabled,
                onchange: () => { session.enabled[i] = !enabled; render(); }
              }), label) : label),
              names.map((w, j) => h("td", { class: enabled && j && animals[w][i] === animals[names[0]][i] ? "pg-match" : "" },
                animals[w][i])));
          }))),
        free && h("p", { class: "pg-note" }, "Shaded cells match the target. These are simplified profiles. A duck can fly too, for example."));
    }

    function cityPlot(names) {
      const svg = s("svg", { viewBox: "0 0 360 154", role: "img",
        "aria-label": "Locations of " + names.join(", ") + ". Use the table for distances." });
      svg.append(s("image", { href: "playground-land.svg", width: 360, height: 180 }));
      const xy = names.map(w => [180 + cities[w][0], 90 - cities[w][1]]);
      for (const [i, [x, y]] of xy.entries()) {
        const colour = ["var(--jack)", "#dc4235", "#3056c4"][i];
        svg.append(s("circle", { cx: x, cy: y, r: 2.2, fill: colour, stroke: "#fff", "stroke-width": .6 }));
        const left = x > 245;
        const tx = left ? x - 12 : x + 12;
        const ty = i * 47 + 25;
        svg.append(s("path", { d: `M${x} ${y} L${tx} ${ty}`, stroke: colour, "stroke-width": .9 }),
          s("text", { x: tx, y: ty + 3, "text-anchor": left ? "end" : "start", fill: "#fff", stroke: "#123b43",
            "stroke-width": 3, "paint-order": "stroke", "font-size": 10, "font-weight": 700 }, names[i]));
      }
      return h("div", { class: "pg-globe" }, svg);
    }

    function colourPlot(names) {
      const coords = names.map(w => lab(colours[w]));
      return h("div", { class: "pg-coords" },
        [["Dark", "Light"], ["Green", "Red"], ["Blue", "Yellow"]].map(([left, right], i) =>
          h("div", { class: "pg-axis" }, left, h("span", { class: "pg-scale" },
            coords.map((c, j) => h("i", {
              style: `left:${100 * (i === 0 ? c[i] : .5 + c[i] / .6)}%;background:${colours[names[j]]};top:${j * 11}px`,
              title: names[j] + " " + c[i].toFixed(3)
            }))), right)),
        h("p", { class: "pg-note" }, "Read each stack of dots from top to bottom. The order is " + names.join(", ") + "."));
    }

    function details(names) {
      const link = (text, href) => h("a", { href, target: "_blank", rel: "noopener" }, text);
      const physical = theme === "colours" ? h("p", {}, "Each name has a fixed swatch. We use straight-line distance in ",
        link("Oklab", "https://bottosson.github.io/posts/oklab/"), " × 100. All three axes count. This estimates visual difference. Mixing paint is a different question.",
        h("br"), names.map(w => `${w} ${colours[w]}`).join(" · ")) :
        theme === "animals" ? h("p", {}, "These game profiles are choices. Ducks can fly too, and some snakes give birth to live young. Every checked difference costs one point of distance. Identical profiles can tie.") :
        h("p", {}, "We use great-circle distance on a sphere with radius 6,371 km. The flat picture stretches places near the poles. Approximate city centres and land outlines from ",
          link("Natural Earth", "https://www.naturalearthdata.com/"), ".");
      return h("details", { class: "pg-about" }, h("summary", {}, "Where do the scores come from?"), physical,
        h("p", {}, "The game stores each word as a list of numbers called a vector. You can think of it as an arrow. The closer two arrows point in the same direction, the higher their similarity."),
        theme !== "cities" && h("p", {}, h("b", {}, "Common sense"), " combines patterns in text with everyday facts from ConceptNet. Its name is a label for a dataset. It can still make surprising choices."),
        h("p", {}, h("b", {}, "Raw text"), " learns from the company words keep in Wikipedia and news. Even opposites can fit the same sentence, like “I turned the light on” and “I turned the light off”. ",
          h("b", {}, "AI tokens"), " compares the entries GPT-2 looks up before it reads a word in context. A token can be a whole word or part of one. We use a shortened version of its table. Here the entries are ",
          names.map(w => keyOf("tokens", w)).join(", "), ". The ␣ stands for a space."),
        h("p", {}, "We chose examples that include both agreements and reversals. This game won’t tell you how common either is."),
        h("p", {}, "This measure is called cosine similarity. Arrows pointing the same way score 1, a right angle scores 0 and opposite directions score −1. Opposite words can still score highly because people use them in similar sentences."));
    }

    function swap(names, i, next) {
      const j = names.indexOf(next);
      if (j >= 0) names[j] = names[i];
      names[i] = next;
    }

    function neighbours(session) {
      const [jack] = session.names;
      const closest = nearest(tables, theme, jack, session.enabled);
      const trail = session.trail;
      function hop(next) {
        trail.push(session.names.slice());
        if (trail.length > 20) trail.shift();
        swap(session.names, 0, next);
        sfx.tile(1);
        render();
      }
      return h("section", { class: "pg-hop" },
        h("div", { class: "pg-line" }, h("h3", {}, "Follow a neighbour"),
          trail.length > 0 && button("Back", "undo", () => { session.names = trail.pop(); render(); })),
        h("p", { class: "pg-note" }, `What if every name could compete? Each row now shows the closest match to “${jack}” among all ${Object.keys(themes[theme]).length - 1} other names in this theme. Ties share first place. Tap a name to make it the new target.`),
        trail.length > 0 && h("p", {}, [...trail.slice(-4).map(row => row[0]), jack].join(" → ")),
        Object.entries(closest).map(([key, words]) => h("div", { class: "pg-line" },
          h("b", {}, maps[key] || rules[theme][1]),
          h("div", { class: "pg-hops" }, words.map(w => button(w, key + "-" + w, () => hop(w)))))));
    }

    function physicalResult([jack, a, b], { physical }, session) {
      const { winner, values } = physical;
      const [lo, hi] = values.slice().sort((x, y) => x - y);
      if (theme === "animals") {
        const count = session.enabled.filter(Boolean).length;
        if (!count) return "No traits are checked, so every animal ties. Select a trait to compare them.";
        if (!winner) return `It’s a tie. Each choice has ${lo} ${lo === 1 ? "difference" : "differences"} from “${jack}” on the checked traits.`;
        const other = winner === a ? b : a;
        const shared = fields.filter((_, i) => session.enabled[i] && animals[winner][i] === animals[jack][i]);
        const traits = new Intl.ListFormat("en").format(shared.map(f => f.toLowerCase()));
        return `“${winner}” matches “${jack}” on ${traits}. That leaves ${lo} ${lo === 1 ? "difference" : "differences"} for “${winner}” and ${hi} for “${other}”.`;
      }
      const digits = precisionFor("physical", physical);
      const gap = v => metric("physical", v, digits);
      if (!winner) return "Both choices are equally close.";
      return theme === "cities" ? `${winner} is closer to ${jack}. It’s ${gap(lo)} away, compared with ${gap(hi)} for ${winner === a ? b : a}.` :
        `The ${winner} swatch is closer to ${jack}. Its gap is ${gap(lo)}, compared with ${gap(hi)} for ${winner === a ? b : a}.`;
    }

    function explore(session, result) {
      const list = Object.keys(themes[theme]);
      const names = session.names;
      return h("div", { class: "pg-explore" },
        h("div", { class: "pg-line" }, h("h3", {}, "Compare two choices"), button("Shuffle", "shuffle", () => {
          session.trail = [];
          session.names = shuffle(list).slice(0, 3);
          sfx.tile(1);
          render();
        })),
        h("div", { class: "pg-selects" }, names.map((w, i) => h("label", {},
          ["Target", "Choice A", "Choice B"][i],
          theme === "colours" && h("span", { class: "pg-swatch", style: "background:" + colours[w] }),
          h("select", { "data-key": "pg-select-" + i, onchange: e => {
            session.trail = [];
            swap(names, i, e.target.value);
            render();
          } }, list.slice().sort().map(v => h("option", { value: v, selected: v === w }, v)))))),
        h("p", { class: "pg-note" }, lessons[theme].rule),
        visual(names, session),
        h("p", { class: "pg-verdict", role: "status" }, physicalResult(names, result, session)),
        experiment(session));
    }

    function visual(names, session) {
      return theme === "colours" ? colourPlot(names) : theme === "cities" ? cityPlot(names) : traitGrid(names, session);
    }

    function challenge(session, results) {
      const { game } = session, card = game.cards[game.index];
      const { names, map, tip, picks } = card, step = picks.length;
      const [jack, a, b] = names;
      const first = results.physical.winner, second = results[map].winner;
      const [, label, ask, hint] = rules[theme];
      const last = game.index === size - 1, answered = step === 2;
      const [near, far] = results.physical.values.slice().sort((x, y) => x - y);
      const firstResult = theme === "animals" ? `${first} matches ${fields.length - near} of ${fields.length} traits. The other choice matches ${fields.length - far}.` :
        theme === "cities" ? `${first} is closer by about ${Math.round(far - near).toLocaleString()} km.` :
          `${first} is closer. Its colour gap is ${near.toFixed(1)} against ${far.toFixed(1)}.`;
      const capitalise = word => word[0].toUpperCase() + word.slice(1);
      const message = step === 1 ? (picks[0] === first ? "Right! " : "") + capitalise(firstResult) :
        step === 2 ? `${picks[1] === second ? "You called it! " : ""}${capitalise(second)} wins on the ${maps[map]} map.` : "";
      const next = () => {
        if (last) session.game = deal(game.rest, true);
        else game.index++;
        refresh(".pg-pick");
        document.querySelector(".pg").scrollIntoView({ block: "start" });
      };
      return h("div", { class: "pg-game" },
        h("div", { class: "pg-line pg-progress" },
          h("b", {}, `Pair ${game.index + 1} of ${size}`),
          h("span", {}, `Score ${game.points}/${size * 2} · Best ${store.get(bestKey(), 0)}`)),
        h("div", { class: "pg-question" },
          h("span", { class: "pg-phase" }, !step ? "First pick · " + label : answered ? `${label} vs ${maps[map]} · ${Number(picks[0] === first) + Number(picks[1] === second)} / 2` : "Second pick · " + maps[map]),
          h("h3", {}, !step ? ask : answered ? first === second ? `Both pick ${first}.` : `From ${first} to ${second}.` : `Which name is closer to ${jack} on this map?`),
          !answered && h("p", {}, step ? clues[map] : hint)),
        h("div", { class: "pg-pair" },
          h("div", { class: "pg-target" }, cardFace(jack, "Target")),
          [a, b].map((w, i) => {
            const title = answered ? [first === w && label, second === w && maps[map]].filter(Boolean).join(" + ") || "Other choice" :
              step ? maps[map] : "Choose";
            return answered ? h("div", { class: "pg-reveal" }, cardFace(w, title)) :
              button(cardFace(w, title), "pick-" + step + i, () => answer(game, card, w), "pg-pick");
          })),
        theme === "animals" && !answered && traitGrid(names, session),
        h("div", { class: "pg-feedback", role: "status" }, step > 0 && h("p", {},
          h("strong", {}, message), answered && " " + tip),
          answered && h("p", { class: "pg-note" }, `You chose ${picks[0]} for ${label} and ${picks[1]} for ${maps[map]}.`)),
        answered && last && h("h3", {}, `${game.points === 2 * size ? "Clean sweep!" : "Round complete."} ${game.points} out of ${2 * size}`),
        answered && h("div", { class: "pg-actions" },
          button(last ? "Play again" : "Next pair", "next", next, "pg-next"),
          button("Try in free play", "remix", () => {
            session.trail = [];
            session.names = names.slice();
            session.enabled.fill(true);
            chooseTheme(theme, true);
          })),
        answered && visual(names, session));
    }

    function page() {
      if (!tables) {
        if (!failed) load();
        return h("section", { class: "pg" }, failed ? "Couldn’t load the playground. " : "Setting up the playground…",
          failed && button("Retry", "retry", () => { load(); render(); }));
      }
      const session = sessions[theme] ||= { game: deal(), enabled: fields.map(() => true), trail: [] };
      const game = session.game, card = game.cards[game.index];
      if (free) session.names ||= example(theme, false).names;
      const names = free ? session.names : card.names;
      const reveal = free || card.picks.length === 2;
      const result = compare(tables, theme, names, free ? session.enabled : undefined);
      const left = free ? explore(session, result) : challenge(session, result);
      const key = card.map;
      const hint = theme === "colours" ? "How close do they look?" : theme === "animals" ? "How many traits match?" : "How far apart are they?";
      const firstPicked = !free && card.picks.length === 1;
      return h("section", { class: "pg", "aria-label": "Map playground" },
        h("div", { class: "pg-head" }, h("h2", {}, "Map playground"),
          h("div", { class: "pg-switch" }, [false, true].map((f, i) =>
            button(f ? "Free play" : "Challenge", "free-" + i, () => chooseTheme(theme, f), "", { "aria-pressed": String(free === f) })))),
        h("div", { class: "pg-themes" }, Object.entries(rules).map(([t, [name]]) =>
          button(name, t, () => chooseTheme(t, free), "", { "aria-pressed": String(theme === t) }))),
        h("div", { class: "pg-line" },
          button("Watch the Playground slides", "slides", showGuide, "pg-link"),
          theme === "colours" && h("a", { href: "colours/" }, "Colour Bocce: throw a colour at a colour"),
          h("a", { href: "woodland/" }, "Woodland Routes"),
          h("a", { href: "woodland/?map=headlines" }, "Headline Routes")),
        introduction(names),
        h("div", { class: "pg-layout" }, left,
          h("div", { class: "pg-side" },
            reveal ? scoreTable(names, result, free ? null : key) :
              h("div", { class: "pg-guide" }, h("h3", {}, "One target, two picks"),
                h("p", {}, h("b", {}, "1 · " + rules[theme][1]), firstPicked ? " — " + result.physical.winner + " wins" : " — " + hint),
                h("p", {}, h("b", {}, "2 · " + maps[key]), " — " + mapNotes[key] + "."),
                h("p", {}, "You can choose the same answer twice. After both picks, see how the other maps compare."),
                firstPicked && theme !== "animals" && visual(names, session)),
            details(names),
            free && neighbours(session),
            free && button(card.picks.length ? "Resume challenge" : "Play a challenge", "resume", () => chooseTheme(theme, false), "pg-next"),
            h("p", { class: "pg-note" }, "Want to try adding and subtracting words? ",
              button("Call the shot", "predict", () => go("predict"), "pg-link")))));
    }
    return { select, page, route };
  }

  const api = { example, decks, nearest, create, loadScores, themes, fields, lab, maps, keys, keyOf, distance, similarity, compare };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Playground = api;
})(globalThis);
