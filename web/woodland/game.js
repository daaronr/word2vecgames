(() => {
  "use strict";
  const params = new URLSearchParams(location.search);
  const headlines = params.get("map") === "headlines";
  // Older shared links used only the date. New shares pin the expanded map.
  const requestedDay = params.get("day");
  const practice = Number(params.get("practice"));
  const original = !headlines && !practice && requestedDay && !params.has("v") &&
    requestedDay <= "2026-12-26" && !!OriginalWoodland.daily(requestedDay);
  const map = headlines ? Headlines : original ? OriginalWoodland : Woodland;
  const {boards,neighbours,path,assess,alternatives,fact,today} = map;
  const art = headlines ? window.HeadlineArt : window.WoodlandArt;
  const daily = Number.isInteger(practice) && boards[practice-1] ? null :
    map.daily(requestedDay) || map.daily(today());
  const key = daily && "routes:v" + map.version + ":" + map.slug + ":" + daily.date;
  const dateLabel = document.querySelector("#date");
  document.body.classList.toggle("news", headlines);
  document.title = map.name + " · Word Bocce";
  document.querySelector("h1").textContent = map.name;
  if (headlines) {
    document.querySelector("#example").textContent = "Adele was born in London. From London you can go back to Adele because London is her birthplace.";
    document.querySelector(".intro").textContent = "Connect music, movies, sports and the news in as few steps as you can. Pick a card to move to the word in bold. Each link works both ways.";
  }
  document.getElementById(map.slug).setAttribute("aria-current","page");
  document.getElementById(daily ? "daily" : "practice").setAttribute("aria-current","page");
  document.querySelector("#woodland").prepend(WoodlandArt("squirrel"));
  document.querySelector("#headlines").prepend(HeadlineArt("newspaper"));
  for (const edition of [Woodland,Headlines]) {
    document.getElementById(edition.slug).href = (edition === Woodland && original ? map : edition).url(daily || {practice:1});
  }
  document.querySelector("#daily").href = map.url();
  document.querySelector("#practice").href = map.url({practice:1});
  document.querySelector(".settings").hidden = !!daily;
  function showDate() {
    if (!daily) return;
    dateLabel.textContent = new Date(daily.date + "T12:00:00").toLocaleDateString("en-US",
      {month:"short",day:"numeric",year:"numeric"});
    if (original || daily.date !== today()) {
      const link = el("a","",original ? "Play expanded map" : "Play today");
      link.href = original ? Woodland.url(daily) : map.url();
      dateLabel.append(" · ",link);
    }
  }
  showDate();
  // Keep a puzzle open across midnight. Offer the new one without losing a move.
  if (daily) {
    window.addEventListener("pageshow",showDate);
    document.addEventListener("visibilitychange",showDate);
    setInterval(showDate,60000);
  }
  const game = document.querySelector("#game");
  const picker = document.querySelector("#board"), level = document.querySelector("#level");
  const steps = n => n + (n === 1 ? " step" : " steps");
  function el(tag, cls, ...children) {
    const node = document.createElement(tag);
    node.className = cls;
    node.append(...children.filter(x => x != null));
    return node;
  }
  function button(label, onClick, cls = "") {
    const node = el("button", cls, label);
    node.type = "button";
    node.onclick = onClick;
    return node;
  }
  let board, trail, scout, hint, revealed, hints, undos, scouted;
  let replay = false, firstResult;
  const scored = () => daily && !replay;
  boards.forEach(({start,target}, i) => picker.add(new Option(`${i+1}. ${start} → ${target}`, i)));
  picker.selectedIndex = daily ? 0 : practice-1;
  level.value = "classic";
  function snapshot() {
    return {target:board.target, trail, hints, undos, scouted, revealed};
  }
  function readSave() {
    try {
      const save = JSON.parse(localStorage.getItem(key));
      return map.validSave(daily,save) ? save : null;
    } catch {
      return null;
    }
  }
  function restart() {
    board = daily || boards[picker.selectedIndex];
    trail = [board.start];
    scout = hint = revealed = scouted = false;
    hints = undos = 0;
    if (scored()) {
      const saved = firstResult || readSave();
      if (saved) ({trail,hints,undos,scouted,revealed} = saved);
    }
    render();
  }
  picker.onchange = () => {
    history.replaceState(null,"",map.url({practice:picker.selectedIndex+1}));
    restart();
  };
  level.onchange = restart;

  function shareControls(text) {
    const message = el("span","copy-status");
    message.setAttribute("role","status");
    const row = el("div","actions");
    async function copy() {
      try {
        await navigator.clipboard.writeText(text);
        message.textContent = "Result copied";
      } catch {
        const field = el("textarea","manual-copy");
        field.readOnly = true;
        field.value = text;
        field.setAttribute("aria-label","Select and copy your result");
        message.replaceChildren("Select and copy your result", field);
        field.select();
      }
    }
    if (navigator.share) row.append(button("Share result",async () => {
      try { await navigator.share({text}); }
      catch (error) { if (error.name !== "AbortError") await copy(); }
    },"primary"));
    row.append(button("Copy result",copy,navigator.share ? "" : "primary"),message);
    return row;
  }

  function stop(label,word) {
    return el("div","stop",art(word),el("div","",el("small","",label),el("b","",word)));
  }
  function move(to) {
    trail.push(to);
    hint = false;
    render("heading");
  }
  function undo() {
    undos++;
    trail.pop();
    hint = revealed = false;
    render("heading");
  }
  // New stops first, so going back never looks like the obvious next step.
  function onwardFirst(here) {
    const links = neighbours(here), fresh = n => !trail.includes(n.to);
    return [...links.filter(fresh), ...links.filter(n => !fresh(n))];
  }
  function card(here,{to,relation}) {
    const node = button(art(to), () => move(to), "choice");
    node.append(el("span","fact", fact(here,relation,to), el("strong","",to)));
    if (trail.includes(to)) node.append(el("small","visited",to === trail.at(-2) ? "Back the way you came" : "Visited"));
    if (scout) {
      const onward = neighbours(to).map(n=>n.to).filter(w=>w!==here);
      const preview = to === board.target ? "Finish here" : "Next • " + (onward.join(", ") || "back only");
      node.append(el("small","scout",preview));
    }
    return node;
  }
  function status({here,used,remaining,left},expert) {
    const {target} = board;
    if (hint) {
      const best = neighbours(here).filter(n => path(n.to,target).length === remaining);
      const names = best.map(n => n.to).join(" or ");
      return `Try ${names}. That leaves ${steps(remaining-1)} on a shortest route from here.`;
    }
    if (!used) {
      if (expert) return "Match the shortest route. Plan before you move.";
      if (target === "butterfly") return "Think backwards. Before it had wings, what did the butterfly eat? Look for a way to reach that food.";
      return `Think backwards. What connects to ${map.phrase(target)}?`;
    }
    const previous = trail.at(-2);
    const sentence = fact(previous,neighbours(previous).find(n=>n.to===here).relation,here) + here + ".";
    if (expert) return sentence;
    if (remaining > left) return "You can’t reach " + map.phrase(target) + " in the steps left. Undo takes back a move and its step.";
    const delta = path(previous,target).length-1-remaining;
    return sentence + (delta > 0 ? " One step closer." : delta < 0 ? " One step farther away." : " Just as far as before.");
  }
  function render(focus) {
    if (scored()) {
      // A completed result in another tab takes priority over an older trail.
      const saved = readSave();
      if (saved && (saved.revealed || assess(board,saved.trail,"classic").ended)) {
        ({trail,hints,undos,scouted,revealed} = saved);
        focus = focus && "heading";
      } else {
        try { localStorage.setItem(key,JSON.stringify(snapshot())); }
        catch { document.querySelector("#storage").hidden = false; }
      }
    }
    const {start,target,par} = board;
    const state = assess(board,trail,level.value);
    const {used,here,won,ended,left} = state;
    const expert = level.value === "expert";
    const over = ended || revealed;
    const title = over ? (won ? (used === par ? "Shortest route!" : "You made it!") :
      revealed ? "Routes revealed" : "Out of steps") : "Where next?";
    const heading = el("h2","",title);
    heading.id = "heading";
    heading.tabIndex = -1;
    const trailText = el("p","trail",el("b","","Your trail · "),trail.join(" → "));
    const score = el("div","score",el("span","",steps(used) + " taken"),
      el("span","",left === Infinity ? "No limit" : steps(left) + " left"),
      el("span","","Shortest • " + steps(par)));
    const actions = el("div","actions");
    const content = el("div","stage",
      el("div","pair",stop(used && !won ? "You are at" : "Start",won ? start : here),el("span","arrow","→"),stop(won ? "Reached" : "Target",target)),
      score, heading);
    if (replay) content.prepend(el("p","replay","Replay · Your first result stays the same."));
    function toggleReplay() {
      replay = !replay;
      restart();
      document.querySelector("#heading").focus();
    }
    if (!over) {
      const note = el("p","note",status(state,expert));
      note.setAttribute("role","status");
      content.append(note,el("div","choices",...onwardFirst(here).map(n=>card(here,n))));
      if (!expert) {
        const back = button("Undo",undo,state.remaining > left ? "primary" : "");
        back.disabled = !used;
        const look = button(scout ? "Hide next stops" : "Scout ahead",()=>{
          scout = !scout;
          scouted ||= scout;
          render("scout");
        });
        look.id = "scout";
        look.setAttribute("aria-pressed",String(scout));
        const clue = button(hint ? "Hide hint" : "Hint",()=>{
          hint = !hint;
          if (hint) hints++;
          render("hint");
        });
        clue.id = "hint";
        actions.append(back,look,clue);
      }
      if (!scored()) actions.append(button("Restart",restart));
      if (replay) actions.append(button("View daily result",toggleReplay));
      content.append(actions,trailText);
      const reveal = el("details","giveup",el("summary","","Stuck?"),
        el("p","",scored() ? "This ends your daily attempt and records a reveal. You can replay for practice." :
          "End this attempt to compare the paths. You can try again afterwards."),
        button("End and show routes",()=>{revealed = true;render("heading");}));
      content.append(reveal);
    } else {
      const summary = won ? `You reached ${map.phrase(target)} in ${steps(used)}. ${used === par ? "No route is shorter." : "Can you save " + steps(used-par) + "?"}` :
        `Your trail stopped at ${map.phrase(here)}. The shortest route from ${map.phrase(start)} to ${map.phrase(target)} takes ${steps(par)}.`;
      content.append(el("p","note",summary),trailText);
      if (daily) {
        if (scored()) {
          firstResult = snapshot();
          const result = map.shareText(board,firstResult);
          content.append(el("p","stats",map.stats(firstResult) + " · No spoilers in your result"),shareControls(result));
        }
        const other = headlines ? Woodland : Headlines;
        const link = el("a","", "Play " + other.name);
        link.href = other.url(daily);
        actions.append(button(replay ? "View daily result" : "Replay for practice",toggleReplay),link);
      } else {
        const next = button(picker.selectedIndex === boards.length-1 ? "First puzzle" : "Next puzzle",()=>{
          picker.selectedIndex = (picker.selectedIndex+1)%boards.length;
          picker.onchange();
          window.scrollTo(0,0);
        },"primary");
        actions.append(button("Try again",restart),next);
      }
      content.append(actions);
    }
    game.replaceChildren(content);
    if (over) game.append(WoodlandChart({routes:alternatives(start,target),trail,target,art,neighbours,
      showChoices:map.version === 2}));
    if (focus) document.getElementById(focus).focus({preventScroll:true});
    if (focus === "heading" && content.getBoundingClientRect().top < 0) content.scrollIntoView({block:"start"});
  }
  restart();
})();
