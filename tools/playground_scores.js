// Run from the repository root after rebuilding a word set or editing the playground lists.
const fs = require("node:fs");
const B = require("../web/engine");
const P = require("../web/playground");
function generate() {
  const tables = {};
  for (const [key, dir] of Object.entries({ sense: "data-sense", text: "data", tokens: "data-tokens" })) {
    const read = name => fs.readFileSync("web/" + dir + "/" + name);
    const sp = new B.Space(read("vocab.txt").toString().split("\n"), new Int8Array(read("vectors.bin")), JSON.parse(read("pools.json")).dim);
    for (const [theme, items] of Object.entries(P.themes)) {
      if (!P.keys(theme).includes(key)) continue;
      const names = Object.keys(items);
      const words = names.map(w => P.keyOf(key, w));
      // Store the lower triangle, in millionths. Check every word in the actual bundle.
      const rows = {};
      for (const [i, a] of words.entries()) {
        sp.row(a);
        rows[names[i]] = words.slice(0, i).map(b => Math.round(1e6 * sp.sim(a, b)));
      }
      (tables[theme] ||= {})[key] = rows;
    }
  }
  return tables;
}
if (require.main === module) {
  fs.writeFileSync("web/playground-scores.json", JSON.stringify(generate()) + "\n");
}
module.exports = generate;
