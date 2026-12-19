(() => {
  "use strict";
  const {boards,neighbours,path,assess,alternatives} = Woodland;
  const game = document.querySelector("#game");
  const picker = document.querySelector("#board"), level = document.querySelector("#level");
  const art = window.WoodlandArt;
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
  let board, trail, scout, hint, revealed;
  boards.forEach(({start,target}, i) => picker.add(new Option(`${i+1}. ${start} → ${target}`, i)));
  function restart() {
    board = boards[picker.selectedIndex];
    trail = [board.start];
    scout = hint = revealed = false;
    render();
  }
  picker.onchange = level.onchange = restart;

  function stop(label,word) {
    return el("div","stop",art(word),el("div","",el("small","",label),el("b","",word)));
  }
  // Read the relationship as a sentence, keeping the destination prominent.
  function subject(word) {
    if (["soil","nectar"].includes(word)) return word[0].toUpperCase()+word.slice(1);
    return (/^[aeiou]/.test(word) ? "An " : "A ") + word;
  }
  function fact(from,relation,to) {
    const article = ["soil","nectar","woodland"].includes(to) ? "" : /^[aeiou]/.test(to) ? "an " : "a ";
    return subject(from) + " " + relation + " " + article;
  }
  function move(to) {
    trail.push(to);
    hint = false;
    render("heading");
  }
  function undo() {
    trail.pop();
    hint = revealed = false;
    render("heading");
  }
  function card(here,{to,relation}) {
    const node = button(art(to), () => move(to), "choice");
    node.append(el("span","fact", fact(here,relation,to), el("strong","",to)));
    if (trail.includes(to)) node.append(el("small","visited","Visited"));
    if (scout) {
      const onward = neighbours(to).map(n=>n.to).filter(w=>w!==here);
      node.append(el("small","scout","Next • " + (onward.join(", ") || "back only")));
    }
    return node;
  }
  function status({here,used,remaining,left},expert) {
    const {target} = board;
    if (hint) {
      const next = path(here,target)[1];
      return `Try ${next}. That leaves ${steps(remaining-1)} on a shortest route from here.`;
    }
    if (!used) {
      if (expert) return "Match the shortest route. Plan before you move.";
      if (target === "butterfly") return "Think backwards. Before it had wings, what did the butterfly eat? Look for a way to reach that food.";
      return `Think backwards. Which words could link directly to ${target}?`;
    }
    const previous = trail.at(-2);
    const sentence = fact(previous,neighbours(previous).find(n=>n.to===here).relation,here) + here + ".";
    if (expert) return sentence;
    if (remaining > left) return "Too far to finish with the steps left. Undo a move or finish to see the forks.";
    const delta = path(previous,target).length-1-remaining;
    return sentence + (delta > 0 ? " One step closer." : delta < 0 ? " One step farther away." : " Just as far as before.");
  }
  function render(focus) {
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
    if (!over) {
      const note = el("p","note",status(state,expert));
      note.setAttribute("role","status");
      content.append(note,el("div","choices",...neighbours(here).map(n=>card(here,n))));
      if (!expert) {
        const back = button("Undo",undo);
        back.disabled = !used;
        const look = button(scout ? "Hide next stops" : "Scout ahead",()=>{scout = !scout;render("scout");});
        look.id = "scout";
        look.setAttribute("aria-pressed",String(scout));
        const clue = button(hint ? "Hide hint" : "Hint",()=>{hint = !hint;render("hint");});
        clue.id = "hint";
        actions.append(back,look,clue);
      }
      actions.append(button("Restart",restart));
      content.append(actions,trailText);
      const reveal = el("details","giveup",el("summary","","Stuck?"),
        el("p","","End this attempt to compare the paths. You can try again afterwards."),
        button("End and show routes",()=>{revealed = true;render("heading");}));
      content.append(reveal);
    } else {
      const summary = won ? `You reached ${target} in ${steps(used)}. ${used === par ? "No route is shorter." : "Can you save " + steps(used-par) + "?"}` :
        `Your trail stopped at ${here}. The shortest route from ${start} to ${target} takes ${steps(par)}.`;
      const next = button(picker.selectedIndex === boards.length-1 ? "First puzzle" : "Next puzzle",()=>{
        picker.selectedIndex = (picker.selectedIndex+1)%boards.length;
        restart();
        window.scrollTo(0,0);
      },"primary");
      actions.append(button("Try again",restart),next);
      content.append(el("p","note",summary),trailText,actions);
    }
    game.replaceChildren(content);
    if (over) game.append(WoodlandChart({routes:alternatives(start,target),trail,target}));
    if (focus) document.getElementById(focus).focus({preventScroll:true});
    if (focus === "heading" && content.getBoundingClientRect().top < 0) content.scrollIntoView({block:"start"});
  }
  restart();
})();
