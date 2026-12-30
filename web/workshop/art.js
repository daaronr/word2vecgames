/* Draws any build from its four properties, including the odd ones with no name.
   One picture part per property, so a card visibly changes what it says it changes. */
(function () {
  "use strict";
  const { svg } = Mini;
  const ink = "#16352a", body = "#c8503c", pale = "#fff4d8", wood = "#a9743f", steel = "#7d8f97", blue = "#79b4cf";
  const line = (d, attrs = {}) => svg("path", { d, fill: "none", stroke: ink, "stroke-width": 3.5, "stroke-linecap": "round", "stroke-linejoin": "round", ...attrs });
  const shape = (d, fill) => svg("path", { d, fill, stroke: ink, "stroke-width": 3, "stroke-linejoin": "round" });
  const circle = (cx, cy, r, fill) => svg("circle", { cx, cy, r, fill, stroke: ink, "stroke-width": 3 });
  const box = (x, y, width, height, fill, rx = 3) => svg("rect", { x, y, width, height, rx, fill, stroke: ink, "stroke-width": 3 });
  const person = x => [shape(`M${x - 8} 114 q0 -18 8 -18 q8 0 8 18z`, blue), circle(x, 89, 7, "#f0c39a")];

  function under(medium, power) {
    if (medium === "road") return [svg("rect", { x: 0, y: 157, width: 240, height: 23, fill: "#a8aa9d" }),
      line("M10 169h24M58 169h24M106 169h24M154 169h24M202 169h24", { stroke: "#fffdf4" }),
      [78, 160].map(x => [circle(x, 145, 13, "#3d4744"), circle(x, 145, 4, pale)])];
    if (medium === "rails") return [line("M4 162H236", { stroke: steel, "stroke-width": 5 }),
      [16, 48, 80, 112, 144, 176, 208].map(x => box(x, 165, 16, 7, wood, 1)),
      [66, 90, 148, 172].map(x => circle(x, 151, 9, steel))];
    if (medium === "water") return [shape("M44 130H194L176 158H64Z", wood),
      svg("path", { d: "M0 150q15 -9 30 0t30 0t30 0t30 0t30 0t30 0t30 0t30 0V180H0Z", fill: "#67a9c4" }),
      line("M0 150q15 -9 30 0t30 0t30 0t30 0t30 0t30 0t30 0t30 0", { stroke: "#2f6f8c" })];
    return [svg("path", { d: "M14 168q4 -13 18 -9q8 -11 21 -2q13 -3 13 11zM166 176q4 -11 16 -8q8 -9 18 -1q12 -3 12 9z", fill: "#dbe9ee" }),
      // A balloon does its own lifting.
      power === "hot air" ? null : shape("M92 128L64 153H92L136 128Z", steel), power === "hot air" ? null : shape("M58 112L42 92H56L74 112Z", steel)];
  }
  function cabin(closed, load) {
    const people = load === "passengers" ? [82, 109, 136] : load === "freight" ? [] : [118];
    if (!closed) return [
      load === "freight" ? [box(70, 90, 27, 24, "#d9a55c"), box(100, 96, 22, 18, "#e7bd79"), box(125, 88, 26, 26, "#d9a55c")] : people.map(person),
      shape("M54 112H182Q186 112 184 118L178 134H62Z", body)];
    return [shape("M54 134V84Q54 74 64 74H158Q176 76 184 108V134Z", body),
      load === "freight" ? [box(68, 86, 70, 36, "#d9a55c"), line("M103 86V122M68 104H138", { "stroke-width": 2 })] :
        people.map(x => [box(x - 11, 84, 22, 24, pale), svg("circle", { cx: x, cy: 97, r: 6, fill: "#f0c39a" }), svg("path", { d: `M${x - 8} 107q8 -8 16 0z`, fill: blue })]),
      shape("M160 86Q170 90 175 106H160Z", pale)];
  }
  function drive(power, closed) {
    const top = closed ? 74 : 112;
    if (power === "engine") return [box(36, 114, 20, 18, steel), line("M38 114V100"),
      svg("path", { d: "M31 94a6 6 0 0 1 3 -11a8 8 0 0 1 14 -4a7 7 0 0 1 3 13a7 7 0 0 1 -11 4a7 7 0 0 1 -9 -2z", fill: "#c4ccc9" })];
    if (power === "pedals") return [svg("circle", { cx: 119, cy: 143, r: 8, fill: "none", stroke: "#c98a12", "stroke-width": 4 }), line("M108 135L130 151", { stroke: "#6b4500" }),
      line("M104 134h8M126 152h8", { stroke: "#6b4500", "stroke-width": 5 })];
    if (power === "oars") return [line("M100 118L70 160M146 118L176 160", { stroke: wood, "stroke-width": 5 }),
      line("M72 157L66 166M174 157L180 166", { stroke: wood, "stroke-width": 11 })];
    if (power === "wind") return [line(`M104 ${top}V12`, { stroke: "#6b4500", "stroke-width": 5 }),
      shape(`M110 16Q158 36 156 ${top - 14}H110Z`, "#fffdf4"), shape(`M98 26L66 ${top - 14}H98Z`, "#f3dfa9")];
    if (power === "hot air") return [line(`M84 50L76 ${top}M136 50L144 ${top}`, { "stroke-width": 2 }),
      shape("M110 2C68 2 60 32 86 54H134C160 32 152 2 110 2Z", "#e8b23a"), shape("M110 2C94 14 94 40 102 54H118C126 40 126 14 110 2Z", body)];
    // A horse, out in front.
    return [line("M182 120L198 112", { stroke: "#6b4500", "stroke-width": 3 }),
      line("M200 124V150M206 124V150M222 122V150M228 120V150", { stroke: "#6d4526", "stroke-width": 4 }),
      shape("M196 106H220L226 84L230 80L232 86L239 94L236 99L230 97L230 122Q214 130 198 124Q193 114 196 106Z", "#96643a"),
      line("M196 108Q189 114 191 126", { stroke: "#4b2f19" }), svg("circle", { cx: 230.5, cy: 89, r: 1.6, fill: ink })];
  }
  // Leave headroom only in puzzles where a sail or a balloon can turn up.
  window.VehicleArt = ([medium, power, shell, load], label, tall = true) => {
    const closed = shell === "closed";
    return svg("svg", { viewBox: tall ? "0 0 240 180" : "0 62 240 118", role: "img", "aria-label": label },
      power === "wind" || power === "hot air" ? drive(power, closed) : null,
      under(medium, power), cabin(closed, load), power === "wind" || power === "hot air" ? null : drive(power, closed));
  };
})();
