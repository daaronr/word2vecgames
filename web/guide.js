/* In-game slides. The examples use a separate tutorial deal and never spend a ball. */
const BocceGuide = (() => {
  "use strict";

  function create({ h, $, explain, hideTip, dealTutorial, placeBall, SET, noun, s, bowler, soloBalls, finish }) {
    const dialog = $("#tour"), body = $("#tourSlide"), voice = $("#tourVoice");
    const prev = $("#tourPrev"), next = $("#tourNext"), status = $("#tourStatus");
    const gold = text => h("mark", { class: "pg-winner" }, text);
    const line = (...content) => h("p", {}, ...content);
    const bold = text => h("b", {}, text);
    const demo = (...content) => h("div", { class: "tour-demo" }, ...content);

    function table(headers, rows) {
      return h("table", {},
        h("thead", {}, h("tr", {}, headers.map(label => h("th", { scope: "col" }, label)))),
        h("tbody", {}, rows.map(([label, ...cells]) => h("tr", {},
          h("th", { scope: "row" }, label), cells.map(cell => h("td", {}, cell))))));
    }

    function courtSlides() {
      const end = dealTutorial(), { start, target, add, sub, analogy, second, close } = end.tut;
      const plus = { word: add, sign: 1 };
      const one = placeBall(end, "red", [plus]);
      const two = placeBall(end, "red", [plus, { word: sub, sign: -1 }]);
      const both = placeBall(end, "red", [plus, { word: sub, sign: 1 }]);
      const unit = noun();
      const you = () => s("svg", { class: "tour-bowler", viewBox: "-12 -43 28 45" }, bowler());
      // North, then west, drawn as two pushes and where they lead.
      const arrow = (d, cls) => s("path", { class: cls, d, "marker-end": "url(#tourArrow)" });
      const compass = () => s("svg", { class: "tour-compass", viewBox: "0 0 220 128", role: "img", "aria-label": "Going north and then west takes you northwest" },
        s("defs", {}, s("marker", { id: "tourArrow", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto" }, s("path", { d: "M0 0 L10 5 L0 10 z" }))),
        arrow("M150 116 V26"), arrow("M146 20 H62"), arrow("M144 114 L62 30", "sum"),
        s("text", { x: 160, y: 76 }, "north"), s("text", { x: 104, y: 14, "text-anchor": "middle" }, "west"), s("text", { class: "sum", x: 92, y: 88, "text-anchor": "end" }, "northwest"));
      // A side view of the court. Use the same log scale as the rings.
      function court(rank) {
        const progress = 1 - Math.log(rank) / Math.log(end.startRank);
        return demo(h("div", { class: "tour-track", "aria-hidden": "true" }, you(),
          h("i", { class: "tour-ball", style: `left:${progress * 100}%` })),
          h("div", { class: "tour-ends" }, h("span", {}, "Start ", bold(start)), h("span", {}, "Target ", gold(target))));
      }
      const equation = `${start} + ${add}`;
      const best = `${equation} − ${sub}`;
      function tryTile() {
        let taps = 0;
        const rack = h("strong", { "aria-live": "polite" }, start);
        const tile = h("button", { type: "button", class: "tile", onclick: () => {
          taps = (taps + 1) % 3;
          tile.className = "tile " + ["", "plus", "minus"][taps];
          tile.textContent = ["", "+ ", "− "][taps] + add;
          rack.textContent = [start, equation, `${start} − ${add}`][taps];
        } }, add);
        return demo(rack, line("Try tapping ", tile));
      }
      return [
        [`Can you get to ${target}?`,
          line("A computer has put thousands of ", unit + "s", " on a ", explain("map", "map"), ". ", SET().tokens ?
            "Each one is a piece of text GPT-2 reads (␣ means a space before the word). Tokens used in similar ways tend to sit close together." :
            ["The closer they are in meaning and use, the closer they sit. Spelling doesn’t matter, so ", bold(close[0]), " is close to ", bold(close[1]), " and a long way from ", bold(close[2]), "."]),
          court(end.startRank),
          line("You’re standing at ", bold(start), ". You throw from there ", bold("every time"), ". Land as close as you can to ", gold(target), ", the yellow target (the jack).")],
        ["What does adding a word do?",
          line("Go north, then west, and you end up to the northwest. Each word is a push in some direction, too."),
          demo(compass()),
          line(bold("Add"), " a word to push the ball towards it. ", bold("Subtract"), " a word to push the ball away."),
          line("This map has a lot more directions than a compass, so you’ll have to guess where you’ll land. That’s the game.")],
        [`Add ${add}`,
          line(analogy, " Tap the tile once for ", bold("+"), ", twice for ", bold("−"), " and a third time to remove it."),
          tryTile(),
          line("On the court, choose up to three tiles. For this throw, check that you have ", bold(equation), ", then tap ", bold("Throw"), ".")],
        ["Read your rank",
          line("You “", explain("near", "landed on"), "” ", bold(one.near[0]), ". That’s a nearby ", unit, " that labels the spot. Your score depends on how close ", bold(target), " is to that spot."),
          court(one.rank),
          line(`The target went from #${end.startRank} to `, gold("#" + one.rank), `. Only ${one.rank - 1} other ${unit}s are closer to the ball. `,
            SET().tokens ? "The label skips near copies of your inputs. The rank still counts them." : "Aim for #1, where the target is closest.")],
        [`Subtract ${sub}`,
          line(second, " What happens if you change just the sign on ", bold(sub), "?"),
          table(["Your throw", target + " rank"], [[equation + " + " + sub, "#" + both.rank], [best, gold("#" + two.rank)]]),
          line("You’re back at ", bold(start), ", so add ", bold(add), " again. Tap ", bold(sub), " twice to push away from it, then Throw. Now ", bold(target), " is the nearest ", unit, "!")],
        ["Can you beat your best?",
          line("The guided round gives you these two throws. In Daily and Practice you get ", bold(soloBalls + " throws"), ". Only your best counts."),
          table(["Your throw", target + " rank"], [[start, "#" + end.startRank], [equation, "#" + one.rank], [best, gold("#" + two.rank)]]),
          line("Tap ", bold("Edit best"), " to copy your best throw, or ", bold("build on it"), " beside any other. Change one tile. Tap ", bold("Why?"), " to see how it helped or hurt. At the end, compare your best with ", bold("par"), ", a strong throw the game found.")]
      ].map((content, i) => ({ content, clip: [end.set + "-1", "compass", end.set + "-2", end.set + "-3", end.set + "-4", "round"][i] }));
    }

    function mapSlides() {
      const P = Playground, animals = P.themes.animals;
      const { names } = P.example("animals", false);
      const [bat, ...options] = names;
      const traits = table(["Trait", ...names], P.fields.map((field, i) => [field, animals[bat][i],
        ...options.map(w => animals[w][i] === animals[bat][i] ? h("span", { class: "pg-match" }, animals[w][i]) : animals[w][i])]));
      function scores(interactive) {
        const panel = h("div", { class: "tour-comparison" });
        const toggle = h("button", { type: "button", class: "ghost" }, "Count only movement");
        P.loadScores().then(data => {
          function draw(changed) {
            const result = P.compare(data, "animals", names, P.example("animals", changed).enabled);
            panel.replaceChildren(table(["Closer to bat", ...options], Object.entries(result).map(([key, row]) =>
              [P.maps[key] || (changed ? "Movement differences" : "Trait differences"), ...row.values.map((value, i) => {
                const text = key === "physical" ? String(value) : value.toFixed(3);
                return options[i] === row.winner ? gold(text) : text;
              })])));
            if (interactive) {
              toggle.textContent = changed ? "Count all traits" : "Count only movement";
              toggle.onclick = () => { draw(!changed); toggle.focus({ preventScroll: true }); };
              panel.append(toggle, h("span", { class: "sr", role: "status" }, result.physical.winner + " wins on traits"));
            }
          }
          draw(interactive);
        }).catch(() => panel.replaceChildren(line("Scores unavailable. Common sense picks owl. Raw text and AI tokens pick cat.")));
        return panel;
      }
      return [
        ["Which is more like a bat?",
          line("In Challenge, make two picks for each target. First compare the animals themselves. Then guess which name a ", explain("playground", "language map"), " puts closer to the target."),
          demo(line("Target ", gold(bat)), line(bold(options[0]), " or ", bold(options[1]), "?")),
          line("A bat flies like an owl and has fur like a cat. Which shares more traits? You can pick the same answer twice. Each correct pick earns a point.")],
        ["Count the matches",
          line("Shading shows matches with the bat. Each trait counts once. The cat matches on everything except movement."),
          traits,
          line("So ", bold("cat"), " wins on traits. Now predict the ", bold("Common sense"), " map. Do you think the words “bat” and “owl” might be closer?")],
        ["Read across each row",
          line("Gold wins. Look for fewer trait differences and higher word similarity. Compare within a row. These scores aren’t probabilities."),
          scores(false),
          line(bold("Common sense"), " mixes text with everyday facts. ", bold("Raw text"), " learns from news and Wikipedia. ", bold("AI tokens"), " uses part of GPT-2’s token table.")],
        ["What if only flying counts?",
          line("Count only movement and ", bold("owl"), " wins. The names stay the same, so the language scores stay put."),
          scores(true),
          line("In Free play, swap a name or tap a neighbour to make it the target. Can you get all the maps to agree?")]
      ].map((content, i) => ({ content, clip: "maps-" + (i + 1) }));
    }

    // Reuse the element unlocked by the player's tap for each following clip.
    const player = new Audio();
    let slides, maps, index, source, finished;
    function stop() {
      player.onended = player.onerror = null;
      player.pause();
      source = null;
      voice.textContent = "Play with voice";
    }
    function play() {
      const clip = slides[index];
      if (source !== clip) {
        source = clip;
        player.src = "guide/" + clip.clip + ".mp3";
      }
      const failed = () => {
        if (source !== clip) return;
        stop();
        status.textContent = "Audio unavailable. Use Next or Back.";
      };
      player.onerror = failed;
      player.onended = () => {
        if (index + 1 < slides.length) show(index + 1, true);
        else { stop(); finished = true; voice.textContent = "Replay all"; status.textContent = "Narration complete"; }
      };
      voice.textContent = "Pause";
      status.textContent = "AI narration plays through the slides.";
      player.play().catch(error => { if (error.name !== "AbortError") failed(); });
    }
    function show(i, autoplay = !player.paused) {
      hideTip();
      stop();
      finished = false;
      index = i;
      const [title, ...items] = slides[i].content;
      body.replaceChildren(h("div", { class: "tour-progress" },
        `${maps ? "Animals" : SET().name} · Slide ${i + 1} of ${slides.length}`),
        h("h2", {}, title), ...items);
      body.scrollTop = 0;
      prev.disabled = i === 0;
      next.textContent = i + 1 < slides.length ? "Next" : maps ? "Playground" : "Guided round";
      status.textContent = "Optional AI narration";
      if (autoplay) play();
    }
    function open(isMaps = false) {
      maps = isMaps;
      slides = maps ? mapSlides() : courtSlides();
      $("#tourGame").setAttribute("aria-pressed", String(!maps));
      $("#tourMaps").setAttribute("aria-pressed", String(maps));
      show(0, false);
      if (!dialog.open) dialog.showModal();
    }
    voice.onclick = () => {
      if (!player.paused) {
        player.pause();
        voice.textContent = "Resume";
        status.textContent = "Narration paused";
      } else if (finished) show(0, true);
      else play();
    };
    $("#tourGame").onclick = () => open(false);
    $("#tourMaps").onclick = () => open(true);
    $("#tourClose").onclick = () => dialog.close();
    $("#tourRules").onclick = () => { dialog.close(); $("#help").showModal(); };
    prev.onclick = () => show(index - 1);
    next.onclick = () => {
      if (index + 1 < slides.length) show(index + 1);
      else { dialog.close(); finish(maps); }
    };
    dialog.onkeydown = e => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === "ArrowRight" && index + 1 < slides.length) show(index + 1);
      if (e.key === "ArrowLeft" && index > 0) show(index - 1);
    };
    dialog.onclose = stop;
    return { open };
  }
  return { create };
})();
