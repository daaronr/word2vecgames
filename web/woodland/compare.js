// Precompute the example so opening Routes never downloads the word vectors.
// tests/woodland.test.js checks these ranks against the shipped Common sense map.
const routeExample = {start:25, woodland:291, worm:20};
if (typeof module !== "undefined") module.exports = routeExample;
else {
  const box = document.querySelector("#compareRoutes");
  const fromRoutes = !box.closest("dialog");
  const link = fromRoutes ? '<a href="../#how-to-play">Try Word Bocce</a>' :
    '<a href="woodland/">Try Woodland Routes</a>';
  box.insertAdjacentHTML("beforeend", `
    <p>Both games ask you to get from a start word to a target. Suppose you start at <b>hedgehog</b> and want to reach <b>mouse</b>. Would you pick <b>woodland</b> or <b>worm</b>?</p>
    <p><b>Routes counts steps.</b> Each card takes you to a new word along a hand-written link. Both animals can live in a woodland, so the shortest path is <b>hedgehog → woodland → mouse</b>. With worm, you’ll need at least two more steps to reach mouse.</p>
    <p><b>Word Bocce ranks nearby words.</b> Each throw starts again at hedgehog. Adding or subtracting a tile shifts your ball on a map learned from word relationships. Adding woodland blends it with hedgehog. You’re still carrying the meaning of hedgehog.</p>
    <p>Here’s how <b>mouse</b> ranks on the Common sense map. The closer to #1, the better.</p>
    <ul>
      <li>hedgehog alone → #${routeExample.start}</li>
      <li>hedgehog + woodland → #${routeExample.woodland}</li>
      <li>hedgehog + worm → <b>#${routeExample.worm}</b></li>
    </ul>
    <p>So woodland is the best next stop, but worm makes the better throw. You can explain every link in Routes. A Bocce score can be harder to explain. ${link}</p>`);
}
