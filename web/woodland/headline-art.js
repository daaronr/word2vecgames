// Small spot illustrations for the news desk, drawn on the same grid as Woodland.
(() => {
  "use strict";
  const ink="#202e53", paper="#fff6dc", red="#f26557", gold="#ffbd42", blue="#68bce4";
  const mint="#72d6b0", lilac="#b6a0ed", white="#fffefa", grey="#94a7c3";
  const p=(fill,d)=>`<path fill="${fill}" d="${d}"/>`;
  const line=d=>p("none",d);
  const box=(x,y,w,h,fill,r=2)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" rx="${r}"/>`;
  const oval=(x,y,rx,ry,fill)=>`<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${fill}"/>`;
  const circle=(x,y,r,fill)=>oval(x,y,r,r,fill);
  const turn=(a,d)=>`<g transform="rotate(${a} 40 40)">${d}</g>`;
  const star=(x,y,s,fill=gold)=>`<g transform="translate(${x} ${y}) scale(${s})">`+
    p(fill,"M0 -18L5 -6L18 -5L8 4L11 17L0 10L-11 17L-8 4L-18 -5L-5 -6Z")+"</g>";
  const mic=c=>p(c,"M30 35H50L45 69H35Z")+circle(40,24,17,grey)+
    line("M24 22H56M25 29H55M35 9Q28 24 36 39M45 9Q52 24 44 39M40 47V54");
  const medal=c=>p(c,"M15 7H31L53 43H37Z")+p(c,"M65 7H49L27 43H43Z")+
    circle(40,50,21,gold)+star(40,50,.8,paper);
  const columns=box(11,37,58,28,paper)+box(6,64,68,7,grey)+box(9,33,62,7,white)+
    [15,29,43,57].map(x=>box(x,40,8,24,white,0)).join("");
  const roof=p(white,"M5 34L40 15L75 34Z")+circle(40,27,3,blue);
  const flag=p(red,"M40 5L58 9L40 14Z")+line("M40 5V18");
  const page=box(14,9,52,62,white,3)+box(20,16,40,8,ink);
  const text=line("M20 52H58M20 58H51M20 64H58");
  const ball=(x,y,c)=>circle(x,y,13,c)+line(`M${x-9} ${y-9}q9 9 0 18m18 0q-9 -9 0 -18`);
  const racket=c=>turn(33,oval(40,27,18,22,c)+oval(40,27,14,18,paper)+
    line("M34 12V42M40 9V45M46 12V42M28 20H52M26 27H54M28 34H52M29 45L40 58L51 45")+
    box(36,55,8,21,c));
  const stage=box(10,13,60,53,ink)+p(red,"M8 10H72V70H54Q52 48 62 42Q47 39 40 16Q33 39 18 42Q28 48 26 70H8Z")+
    line("M8 42H18M62 42H72")+box(5,7,70,8,gold);
  const skyline=box(7,38,19,31,blue)+box(54,30,18,39,lilac)+p(grey,"M23 69V29H30V19H36L40 5L44 19H50V29H57V69Z")+
    line("M31 36V62M40 36V62M49 36V62M14 45V49M14 56V60M65 38V42M65 50V54");
  const clapper=box(11,30,58,39,ink)+box(11,28,58,9,white,0)+line("M17 36L24 29M33 36L40 29M49 36L56 29")+
    turn(-17,box(15,12,58,10,white,0)+line("M22 13L30 21M38 13L46 21M54 13L62 21"));
  const icons={
    "Beyoncé":turn(32,mic(gold))+star(17,20,.63)+star(62,60,.45),
    "Adele":turn(-30,mic(lilac))+p(red,"M58 31Q35 15 47 11Q54 8 58 16Q62 8 69 11Q81 15 58 31Z"),
    "Grammys":box(14,58,52,10,gold)+box(19,48,42,10,red)+
      p(gold,"M27 48Q13 38 27 26L53 8L67 40L33 34Q26 40 38 48Z")+turn(-24,oval(60,31,9,19,paper)),
    "Skyfall":clapper+circle(40,52,11,blue)+circle(40,52,5,ink),
    "Hollywood":clapper+star(40,52,.76),
    "Oscars":box(19,61,42,9,ink)+box(25,54,30,7,gold)+p(gold,"M35 54L31 26H49L45 54Z")+star(40,25,1.18),
    "Broadway":stage+star(40,42,.85),
    "Hamilton":turn(-12,box(16,10,48,60,gold)+star(40,33,1,ink)+line("M24 55H56M28 61H52")),
    "Tony Awards":box(14,63,52,7,ink)+box(36,39,8,24,grey)+circle(40,29,23,grey)+
      p(white,"M26 21Q40 27 54 21Q52 45 40 46Q28 45 26 21Z")+line("M32 29H35M45 29H48M35 36Q40 41 45 36"),
    "concert":stage+turn(15,box(37,27,6,43,grey)+oval(40,25,10,12,blue)),
    "London":p(gold,"M25 70V26L40 6L55 26V70Z")+box(22,24,36,6,grey)+circle(40,42,13,paper)+
      line("M40 33V42L48 45M32 60V69M40 60V69M48 60V69"),
    "New York City":skyline,
    "Los Angeles":circle(47,37,26,gold)+p(blue,"M6 60Q19 53 33 60T74 60V69H6Z")+
      p(gold,"M19 66Q30 44 25 24L31 25Q36 44 28 66Z")+p(mint,"M28 25Q8 27 6 44Q2 23 20 19Q7 16 7 8Q24 6 28 18Q43 1 54 14Q40 14 34 21Q54 21 52 40Q40 27 28 25Z"),
    "Olympics":medal(blue),
    "Wimbledon":racket(lilac)+ball(58,58,mint),
    "US Open":racket(blue)+ball(58,58,gold)+star(15,22,.5,red),
    "Serena Williams":turn(-55,racket(red))+ball(59,21,mint)+star(19,56,.63),
    "Super Bowl":turn(37,oval(40,40,20,34,"#c97848")+p(paper,"M23 22H57L54 16H26ZM23 58H57L54 64H26Z")+
      line("M40 28V52M35 32H45M35 40H45M35 48H45")),
    "stadium":p(blue,"M6 29L15 60Q40 74 65 60L74 29Z")+oval(40,29,34,15,white)+
      oval(40,30,26,9,mint)+line("M40 21V39M22 48L25 62M40 51V65M58 48L55 62")+flag,
    "Pulitzer Prize":medal(red),
    "journalism":page+text+turn(43,box(41,2,9,53,gold)+p(ink,"M41 55L46 66L50 55Z")+box(41,2,9,9,red)),
    "reporter":turn(-25,mic(red)+box(21,32,38,18,white)+star(40,41,.4,red)),
    "newspaper":turn(-9,box(23,16,49,56,grey)+page+box(20,30,17,16,blue)+line("M43 31H60M43 38H60M43 45H56")+text),
    "front page":page+box(20,30,40,16,blue)+p(mint,"M20 46L32 34L45 45L52 37L60 46Z")+text,
    "headline":page+text+turn(-10,box(6,28,68,18,red)+line("M14 37H46M53 37H65")),
    "live TV":line("M25 6L40 21L55 6M25 58L20 69M55 58L60 69")+box(6,17,68,46,grey,7)+
      box(12,23,45,34,blue,6)+p(white,"M29 31L44 40L29 49Z")+circle(65,30,4,red)+line("M63 43H68M63 49H68"),
    "election":box(10,35,60,35,blue)+box(6,30,68,11,grey)+turn(9,box(22,6,36,30,white)+line("M30 20L38 27L50 13"))+
      star(40,55,.6),
    "White House":columns+roof+flag,
    "Capitol":columns+p(white,"M18 33Q21 10 40 10Q59 10 62 33Z")+line("M40 4V33M40 10Q30 12 29 33M40 10Q50 12 51 33"),
    "Washington, DC":circle(40,39,33,blue)+p(white,"M29 70L33 17L40 6L47 17L51 70Z")+line("M33 17L40 21L47 17M40 21V70"),
    "Congress":columns+roof+star(40,53,.96,red),
    "president":line("M22 36V19L32 12M58 36V19L48 12")+p("#b96849","M14 34H66L60 70H20Z")+
      box(9,28,62,9,gold)+circle(40,52,14,ink)+star(40,52,.57)
  };
  window.HeadlineArt = word => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 80 80");
    svg.setAttribute("aria-hidden","true");
    svg.setAttribute("stroke",ink);
    svg.setAttribute("stroke-width","2.4");
    svg.setAttribute("stroke-linecap","round");
    svg.setAttribute("stroke-linejoin","round");
    svg.innerHTML = icons[word];
    return svg;
  };
})();
