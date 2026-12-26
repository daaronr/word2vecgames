/* Compare two walks at a time so forks still fit on a phone. */
(() => {
  "use strict";

  // Match shared stops in travel order. Match each occurrence at most once,
  // even when the player doubles back or visits a fork in reverse order.
  function sharedStops(a, b) {
    const lengths = Array.from({ length: a.length + 1 }, () => Array(b.length + 1).fill(0));
    for (let i = a.length - 1; i >= 0; i--) {
      for (let j = b.length - 1; j >= 0; j--) {
        lengths[i][j] = a[i] === b[j] ? 1 + lengths[i+1][j+1]
          : Math.max(lengths[i+1][j], lengths[i][j+1]);
      }
    }
    const stops = [];
    for (let i = 0, j = 0; i < a.length && j < b.length;) {
      if (a[i] === b[j]) stops.push([i++, j++]);
      else if (lengths[i+1][j] > lengths[i][j+1]) i++;
      else j++;
    }
    return stops;
  }

  function el(tag, cls, ...children) {
    const node = document.createElement(tag);
    if (cls) node.className = 'wc-' + cls;
    node.append(...children);
    return node;
  }

  window.WoodlandChart = ({ routes, trail, target, art, neighbours, showChoices }) => {
    const ordered = [...routes].sort((a,b) => a.length - b.length);
    const own = trail.join('/');
    const shortest = ordered[0].length;
    const base = ordered.find(r => r.length === shortest && r.join('/') === own) || ordered[0];
    const choices = ordered.filter(r => r !== base && r.join('/') !== own);
    if (showChoices) {
      // Open with a fork at the start, even when several shortest routes
      // begin alike. Keep a partial trail available in the picker.
      const overlap = route => sharedStops(base,route).length;
      choices.sort((a,b) => Number(a[1] === base[1]) - Number(b[1] === base[1]) ||
        a.length - b.length || overlap(a) - overlap(b));
    }
    if (trail.length && own !== base.join('/')) {
      if (showChoices && trail.at(-1) !== target) choices.push(trail);
      else choices.unshift(trail);
    }
    const steps = path => (path.length - 1) + (path.length === 2 ? ' step' : ' steps');
    const isOwn = path => path.join('/') === own;
    const name = path => isOwn(path) ? 'Your trail' : 'Route ' + (ordered.indexOf(path) + 1);
    const label = path => {
      if (path.at(-1) !== target) return 'Unfinished';
      return path.length === shortest ? 'Shortest' : (path.length - shortest) + ' extra';
    };

    function stop(word, ...taken) {
      const node = el('div', 'stop', art(word), el('strong', '', word));
      if (showChoices && word !== target) {
        const rest = neighbours(word).filter(n => !taken.includes(n.to));
        if (rest.length) {
          const turns = el('details', 'turns', el('summary', '', 'Other cards'));
          for (const {to,relation} of rest) turns.append(el('div', '', relation + ' ', el('b', '', to)));
          node.append(turns);
        }
      }
      return node;
    }
    function link(a, b) {
      const { relation } = neighbours(a).find(n => n.to === b);
      return el('div', 'link', el('span', '', relation));
    }
    function lane(path, from, to, style) {
      const lane = el('div', style);
      for (let i = from + 1; i <= to; i++) {
        lane.append(link(path[i-1], path[i]));
        if (i !== to) lane.append(stop(path[i],path[i-1],path[i+1]));
      }
      return lane;
    }
    const diagram = el('div', 'diagram');
    const legend = el('div', 'legend');
    legend.setAttribute('aria-live', 'polite');
    const root = el('section', 'chart', el('h3', '', 'Where the paths fork'));
    function draw(other) {
      diagram.replaceChildren(stop(base[0],base[1],other?.[1]));
      legend.replaceChildren(el('div', 'best', el('b', '', isOwn(base) ? 'Your shortest trail' : 'Shortest route'), steps(base)));
      if (!other) {
        for (let i = 1; i < base.length; i++) diagram.append(link(base[i-1], base[i]), stop(base[i]));
        return;
      }
      legend.append(el('div', 'other', el('b', '', name(other)), steps(other) + ' · ' + label(other)));
      let a = 0, b = 0;
      for (const [i,j] of sharedStops(base, other).slice(1)) {
        if (i === a+1 && j === b+1) diagram.append(link(base[a], base[i]));
        else diagram.append(el('div', 'fork', lane(base,a,i,'best'), lane(other,b,j,'other')));
        diagram.append(stop(base[i],base[i-1],other[j-1],base[i+1],other[j+1]));
        a = i;
        b = j;
      }
      if (other.at(-1) !== target) {
        const rest = (path, index, style) => {
          const column = lane(path, index, path.length - 1, style);
          if (index < path.length - 1) column.append(stop(path.at(-1),path.at(-2)));
          return column;
        };
        const unfinished = rest(other, b, 'other');
        unfinished.append(el('small', 'end', 'Your trail ends here'));
        diagram.append(el('div', 'unfinished', rest(base,a,'best'), unfinished));
      }
    }

    if (choices.length) {
      const picker = el('select', 'picker');
      choices.forEach((path, i) => {
        const via = path.find((w, j) => w !== base[j] && w !== target);
        picker.add(new Option(name(path) + (via ? ' via ' + via : '') + ' · ' + steps(path), i));
      });
      picker.addEventListener('change', () => draw(choices[picker.selectedIndex]));
      root.append(el('p', '', 'Read down from the start. At each fork, stay on the same side until the paths meet. Each arrow is one step.' +
        (showChoices ? ' Open Other cards to see the choices beyond these two paths.' : '')),
        el('label', 'choose', 'Compare with', picker));
    }
    root.append(legend, diagram);
    draw(choices[0]);
    return root;
  };
})();
