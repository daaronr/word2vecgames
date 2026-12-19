// Woodland field guide. All coordinates are in an 80-unit square.
(() => {
  const ink = "#253933", cream = "#fff2cf", nut = "#9a5733", russet = "#df7234";
  const mint = "#9ac952", pine = "#27816b", teal = "#195b54", sky = "#91d9df";
  const honey = "#ffbd35", plum = "#81568a", rose = "#ef8a82", grey = "#95999d";
  const path = (fill, d, stroke = ink) => `<path fill="${fill}" stroke="${stroke}" d="${d}"/>`;
  const line = (d, color = ink) => path("none", d, color);
  const oval = (c, x, y, rx, ry = rx, s = ink) =>
    `<ellipse fill="${c}" cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" stroke="${s}"/>`;
  const dot = (x, y, r, c = ink) => oval(c, x, y, r, r, "none");
  const eye = (x, y) => dot(x, y, 3.7) + dot(x + 1, y - 1.2, 1.25, "white");
  const turn = (a, drawing) => `<g transform="rotate(${a} 40 40)">${drawing}</g>`;
  const pair = drawing => drawing + `<g transform="translate(80,0) scale(-1,1)">${drawing}</g>`;
  const face = (y, x) => pair(eye(x, y)) + path(ink, `M36 ${y+8}q4 -2 8 0q-4 8 -8 0`);
  const stems = path(pine, "M40 70Q14 74 11 52Q35 50 40 70Q44 45 67 48Q63 73 40 70Z") + line("M40 71V35");
  const flower = Array.from({length: 10}, (_, i) => turn(36 * i, oval(honey,40,22,8,13))).join("") +
    oval(nut,40,40,15) + dot(35,35,2,cream) + dot(44,35,2,cream) + dot(40,44,2,cream);
  const fir = (x,y,c) => `<g transform="translate(${x} ${y})">` +
    path(nut, "M-4 40H4V56H-4Z") + path(c,"M0 0L-14 25H-8L-17 45H17L8 25H14Z") + "</g>";
  const leaf = path(mint, "M16 64Q-3 17 69 9Q65 82 16 64Z") +
    line("M8 72L54 25M20 60L20 41M32 48L33 27M25 55L45 55M38 41L56 40",teal);
  const water = oval("#67b9d1",40,50,36,18) + line("M16 53h11m19 7h10m-26 -13h12",cream);
  const wings = pair(path(sky,"M39 37Q3 39 9 17Q20-3 39 37Z"));
  const icons = {
    oak: path(pine,"M21 50C3 53 0 29 16 25Q15 10 31 12Q44-1 55 14Q71 14 67 28C83 42 59 63 42 52Z") +
      path(nut,"M25 71Q34 64 34 51L22 36L36 44L40 27L44 45L60 35L46 53Q46 67 56 71Z") +
      line("M25 24q0-6 8-5M49 23q4-4 9 1",mint),
    acorn: turn(24, line("M39 22Q38 9 46 5") +
      path("#cd8740","M15 33H65Q65 62 47 67L40 74L33 67Q15 63 15 33Z") +
      line("M25 43q0 10 7 13",cream) + path(nut,"M11 34C11 8 69 8 69 34Q67 42 40 40Q11 41 11 34Z") +
      line("M19 28l5 4 5-4m5-6 5 4 5-4m5 7 5 4 5-4",cream)),
    squirrel: path(russet,"M41 67C-3 82-7 7 22 9C43 9 42 39 25 32Q36 47 46 42Z") +
      line("M17 50C7 31 13 17 22 19",cream) + oval(russet,44,54,18,16) +
      path(cream,"M39 67Q34 39 56 41Q69 56 60 68Z") +
      path(russet,"M37 40Q30 34 37 23L36 7Q46 11 48 18H55L64 8L65 22Q72 28 72 34Q61 50 37 40Z") +
      eye(56,28) + dot(71,33,3.3) + oval(nut,63,53,7,9) +
      path(russet,"M44 49Q61 45 60 54Q58 61 46 57") + oval(russet,41,67,11,5),
    fox: path(russet,"M40 18L22 21L6 8L12 36L5 48Q21 56 40 71Q59 56 75 48L68 36L74 8L58 21Z") +
      pair(path(nut,"M13 18L23 26L17 31Z","none") +
        path(cream,"M7 48Q24 37 40 59L40 68Z","none")) + face(42,25) + oval(ink,40,60,6,4),
    woodland: fir(40,5,teal) + fir(21,16,pine) + fir(59,16,pine) + fir(40,20,mint),
    owl: path(nut,"M12 12L28 19Q40 15 52 19L68 12L65 35Q75 72 40 72Q5 72 15 35Z") +
      pair(oval(cream,27,36,14) + oval(honey,27,36,8) + eye(27,36) + line("M21 55l4 4 4-4",cream)) +
      path(honey,"M34 46L40 54L46 46L40 42Z") + line("M36 63l4 4 4-4",cream),
    mouse: line("M25 57C8 74-2 54 17 41",rose) + oval(grey,34,52,21,15) +
      oval(grey,56,24,10) + path(grey,"M34 36Q54 18 74 50Q64 61 43 55Z") +
      oval(grey,30,28,15) + dot(30,28,9,rose) + eye(55,41) + dot(73,50,3.5) +
      line("M62 51l8 10m-12-9 3 11"),
    seed: turn(32,path(nut,"M40 7Q3 29 24 62C51 94 82 46 40 7Z") +
      path(cream,"M40 14Q24 41 39 65Q54 40 40 14Z","none") + line("M40 25V54",nut)),
    sunflower: stems + '<g transform="translate(7 0) scale(.82)">' + flower + "</g>",
    soil: path(nut,"M6 63Q16 51 18 39Q38 10 60 38L74 63Z") +
      line("M32 45l4-3m8 13 6 1m5-11 2 2M21 56l4-2",cream) +
      path(mint,"M40 30Q17 30 18 13Q37 12 40 30Q41 8 62 9Q61 29 40 30Z"),
    leaf,
    caterpillar: line("M53 27L48 11M63 27L69 11M16 52v12m14-12v12m16-12v12m14-12v12") +
      [16,29,43,56].map((x,i)=>oval(i%2 ? pine : mint,x,[52,47,49,46][i],11)).join("") +
      oval(mint,57,32,16) + eye(52,30) + eye(64,30) + line("M54 39q4 4 8 0") +
      dot(48,11,3) + dot(69,11,3),
    butterfly: pair(path(russet,"M40 40Q4 35 13 62Q28 79 40 50Z") +
      path(honey,"M40 40C12-16-13 46 40 46Z") + dot(19,28,7,ink) + dot(19,28,4,cream) +
      dot(23,55,5,cream) + line("M40 32Q38 17 30 11")) + oval(ink,40,45,4,16) + dot(40,30,6),
    nectar: '<g transform="translate(17 27) scale(.58)">' + flower + "</g>" +
      path(honey,"M40 5C38 15 24 26 24 36A16 16 0 0 0 56 36C56 26 42 15 40 5Z") + line("M31 34q-2 7 5 10",cream),
    bee: wings + path(honey,"M4 48L14 42C34 15 75 36 58 55Q38 74 15 52Z") +
      path(ink,"M22 36Q17 47 24 58L31 61Q24 49 31 32ZM39 31Q31 44 40 61L48 59Q41 43 48 35Z") +
      line("M60 37L67 23") + dot(67,23,3) + oval(ink,59,46,13) + dot(63,43,3,cream),
    hedgehog: path(nut,"M6 58L12 49L5 40L16 38L11 25L25 28L26 14L37 20L44 10L50 22L63 17L60 36L73 54L58 65H17Z") +
      path(cream,"M16 62Q29 59 39 41Q51 26 63 43L74 55Q64 72 16 62Z") +
      oval("#bc7d55",40,39,6) + eye(55,47) + dot(73,55,4) + line("M22 40l4 4m4-16 3 5",cream),
    worm: path(rose,"M7 56C33 56 23 16 52 16C80 16 80 48 60 48C42 48 54 13 40 49Q27 78 7 56Z") +
      line("M18 54l6 9m1-15 10 7m-4-18 10 5m-3-15 7 7",nut) + eye(61,31) + line("M62 40q5 2 8-3"),
    frog: oval(pine,40,51,27,17) + pair(oval(mint,17,54,11,13) + line("M7 68h21M25 60l-5 10")) +
      oval(mint,40,36,29,19) + pair(oval(cream,24,22,11) + eye(24,23)) + line("M25 39Q40 52 55 39"),
    fly: pair(line("M40 43L18 48L10 65M40 53L29 61L26 73M40 35L26 22L24 12")) +
      oval(teal,40,47,13,22) + line("M30 54h20M34 61h12",sky) + turn(180,wings) +
      oval(ink,40,29,14) + pair(oval("#d95847",30,24,8,10) + dot(29,21,2,cream)),
    pond: water + line("M20 46V15M30 46V22M20 46L10 30",teal) + oval(nut,20,17,4,10) +
      oval(nut,30,25,4,9) + path(mint,"M55 45L65 50A14 7 0 1 1 68 44Z"),
    fish: path(honey,"M25 32L6 21L11 40L6 59L25 49M31 29L40 14L54 25Z") +
      path("#4fa2ac","M19 40Q47 4 75 40Q47 76 19 40Z") +
      line("M52 26Q40 40 52 54") + eye(60,37) + line("M31 37q5 4 0 8M39 32q5 4 0 8",cream),
    heron: line("M29 53V72H38M39 53V68H49",nut) + path("#b3cbda","M6 56Q13 35 38 36Q49 35 40 23Q33 9 50 9Q67 12 54 27Q68 62 30 57Z") +
      path(honey,"M56 15L76 21L55 22Z") + eye(50,16) + path("#62869d","M9 55Q21 35 42 42Q32 56 9 55Z"),
    duck: water + path(cream,"M8 31L32 40L58 30Q71 60 33 59Q8 59 8 31Z") + oval(pine,48,25,16) +
      path(honey,"M61 24L75 29L60 34Z") + eye(52,21) + path(nut,"M14 40Q28 36 42 45Q27 57 14 40Z"),
    egg: path(cream,"M40 7C16 7-3 73 40 73C83 73 64 7 40 7Z") +
      [[28,29],[46,25],[52,50],[32,45],[40,60]].map(([x,y],i)=>dot(x,y,2+i%3,nut)).join(""),
    feather: path(plum,"M17 61L19 42L29 44L22 36Q34 6 71 7Q70 35 52 47H41L46 53Z") +
      line("M18 61L56 22M32 47L33 30M39 40L54 37",cream) + line("M7 73L18 61")
  };

  window.WoodlandArt = word => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 80 80");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("stroke-width", "2.4");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("stroke-linecap", "round");
    svg.innerHTML = Object.hasOwn(icons, word) ? icons[word] : "";
    return svg;
  };
})();
