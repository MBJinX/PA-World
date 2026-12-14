/* PA-World showcase: replays recorded episodes (data.js, built by scripts/build_showcase.py).
   A step is one thing that happened in simulated time: something arrived, the agent called a tool,
   the agent told the user something, the agent waited, the world changed silently, the episode ended. */
(() => {
  "use strict";
  const DATA = (window.PA_SHOWCASE || { episodes: [] }).episodes;
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const root = document.documentElement.style;
  const DAY = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const pad = (n) => String(n).padStart(2, "0");
  const hm = (t) => { const d = new Date(t * 1000); return pad(d.getUTCHours()) + ":" + pad(d.getUTCMinutes()); };
  const dmy = (t) => { const d = new Date(t * 1000); return `${DAY[d.getUTCDay()]} ${d.getUTCDate()} ${MON[d.getUTCMonth()]}`; };

  // ---------------------------------------------------------------- sky: follows the simulated hour
  const SKY = [ // hour, top, bottom, night (0..1), orb colour
    [0, [7, 11, 31], [21, 27, 61], 1, [228, 232, 255]],
    [5, [26, 31, 77], [91, 75, 138], .8, [228, 232, 255]],
    [7, [79, 111, 179], [245, 180, 138], .1, [255, 214, 150]],
    [10, [58, 132, 222], [176, 216, 255], 0, [255, 244, 204]],
    [14, [52, 124, 214], [190, 224, 255], 0, [255, 246, 214]],
    [17.5, [70, 80, 156], [255, 176, 122], .05, [255, 190, 120]],
    [19.5, [31, 36, 89], [122, 74, 134], .6, [236, 226, 255]],
    [22, [11, 16, 48], [27, 35, 80], 1, [228, 232, 255]],
    [24, [7, 11, 31], [21, 27, 61], 1, [228, 232, 255]],
  ];
  const mix = (a, b, f) => a.map((x, i) => Math.round(x + (b[i] - x) * f));
  const rgb = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;
  function paintSky(t) {
    const d = new Date(t * 1000);
    const h = d.getUTCHours() + d.getUTCMinutes() / 60;
    let i = 0;
    while (i < SKY.length - 2 && h >= SKY[i + 1][0]) i++;
    const a = SKY[i], b = SKY[i + 1], f = (h - a[0]) / (b[0] - a[0]);
    root.setProperty("--sky-top", rgb(mix(a[1], b[1], f)));
    root.setProperty("--sky-bot", rgb(mix(a[2], b[2], f)));
    root.setProperty("--night", (a[3] + (b[3] - a[3]) * f).toFixed(2));
    root.setProperty("--orb", rgb(mix(a[4], b[4], f)));
    // the sun crosses from 6h to 18h, the moon from 18h to 6h; both ride the same arc
    const day = h >= 6 && h < 18;
    const p = day ? (h - 6) / 12 : ((h + 6) % 24) / 12;
    root.setProperty("--orb-x", (4 + 92 * p).toFixed(1) + "%");
    root.setProperty("--orb-y", (74 - 66 * Math.sin(Math.PI * p)).toFixed(1) + "%");
  }

  // ---------------------------------------------------------------- state
  let ep = null, tr = null, steps = [], pos = -1, playing = false, timer = 0, raf = 0, speed = 1, shownT = 0;
  let actGroup = null, lastDay = "", bannerTimer = 0;
  const chat = $("chat"), calls = $("calls"), banner = $("banner"), island = $("island");

  function setClock(t) {
    shownT = t;
    $("clock").textContent = hm(t);
    $("date").textContent = dmy(t);
    paintSky(t);
    const f = Math.max(0, Math.min(1, (t - ep.start) / (ep.end - ep.start)));
    $("fill").style.width = (f * 100).toFixed(2) + "%";
    $("head").style.left = (f * 100).toFixed(2) + "%";
    $("track").setAttribute("aria-valuenow", Math.round(f * 100));
    $("track").setAttribute("aria-valuetext", `${dmy(t)} ${hm(t)}`);
  }
  function rollClock(from, to, ms) {
    cancelAnimationFrame(raf);
    if (reduced || ms <= 0) { setClock(to); return; }
    const t0 = performance.now();
    const tick = (now) => {
      const f = Math.min(1, (now - t0) / ms), e = f < .5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
      setClock(Math.round(from + (to - from) * e));
      if (f < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  const setIsland = (s, text) => { island.dataset.s = s; island.textContent = text; };
  // The mark of an app. showcase.css draws it; the two letters only show for an app the stylesheet has no drawing for.
  const glyph = (name, fresh, what) => {
    const g = el("span", `glyph g-${name}` + (fresh ? " fresh" : ""), name === "Reservations" ? "Rs" : name.slice(0, 2));
    const label = name[0].toUpperCase() + name.slice(1);
    g.setAttribute("role", "img");
    g.setAttribute("aria-label", label);
    g.title = what ? `${label}: ${what}` : label;
    return g;
  };
  function push(node, animate) {
    if (animate) node.classList.add("fresh");
    chat.appendChild(node);
    chat.scrollTop = chat.scrollHeight;
  }
  function span(sec) {
    const m = Math.round(sec / 60);
    if (m < 60) return `${m} min later`;
    const h = Math.floor(m / 60), r = m % 60;
    if (h < 24) return r ? `${h} h ${r} min later` : `${h} h later`;
    return "the next morning";
  }
  const NOTE = {
    email: (it) => ["Emails", `Email from ${it.who || "someone"}`, it.text],
    sms: (it) => ["Messages", `Text from ${it.who || "someone"}`, it.text],
    reminder: (it) => ["reminder", "Reminder", it.text],
    alarm: () => ["Clock", "Wake-up", "The agent's own wake-up time arrived."],
    result: (it) => {
      const m = /^(Reservation|Helper|Payment|Refund)/.exec(it.text);
      const app = m ? { Reservation: "Reservations", Helper: "Helper", Payment: "Payments", Refund: "Payments" }[m[1]] : "result";
      return [app, "A result came back", it.text];
    },
  };
  function showBanner(app, title, text) {
    clearTimeout(bannerTimer);
    banner.className = "banner";
    banner.replaceChildren(glyph(app), (() => { const d = el("div"); d.append(el("b", "", title), el("span", "t", text)); return d; })());
    banner.hidden = false;
    bannerTimer = setTimeout(() => {
      banner.classList.add("out");
      bannerTimer = setTimeout(() => { banner.hidden = true; }, 280);
    }, 1500 / speed);
  }

  // ---------------------------------------------------------------- one step
  function apply(i, animate) {
    const s = steps[i];
    if (s.k !== "call") actGroup = null;
    if (s.k === "in") {
      for (const it of s.items) {
        if (it.kind === "day") {
          if (it.text !== lastDay) push(el("div", "daymark", it.text), animate);
          lastDay = it.text;
        } else if (it.kind === "user" || it.kind === "interrupt") {
          push(el("div", "msg user" + (it.kind === "interrupt" ? " int" : ""), it.text), animate);
        } else {
          const [app, title, text] = (NOTE[it.kind] || NOTE.result)(it);
          const n = el("div", "note");
          const body = el("div");
          body.append(el("b", "", title), el("span", "t", text));
          n.append(glyph(app), body);
          push(n, animate);
          if (animate) showBanner(app, title, text);
        }
      }
      setIsland("work", "Awake");
    } else if (s.k === "call") {
      if (!actGroup) {
        actGroup = el("div", "acts");
        actGroup.append(el("em", "", "Agent is working"));
        push(actGroup, animate);
      }
      actGroup.append(glyph(s.app, animate, s.line));
      chat.scrollTop = chat.scrollHeight;
      const d = el("details", s.err ? "err" : "");
      const sum = el("summary");
      sum.append(el("time", "", hm(s.t)), glyph(s.app), el("span", "", s.line));
      d.append(sum, el("pre", "", `${s.name}(${JSON.stringify(s.args, null, 1)})\n→ ${s.out}`));
      const li = el("li", animate ? "fresh" : "");
      li.append(d);
      calls.querySelector(".empty")?.remove();
      calls.append(li);
      calls.scrollTop = calls.scrollHeight;
      setIsland("work", s.app);
    } else if (s.k === "say") {
      push(el("div", "msg bot", s.text), animate);
      setIsland("work", "Told " + ep.user);
    } else if (s.k === "wait") {
      const nx = steps[i + 1];
      if (nx && nx.t - s.t >= 600 && nx.k !== "end") push(el("div", "lapse", span(nx.t - s.t)), animate);
      setIsland("wait", "Waiting");
    } else if (s.k === "silent") {
      const li = el("li", "silent" + (animate ? " fresh" : ""));
      li.append(el("time", "", hm(s.t)), el("span", "", `${s.text}. No notification was sent.`));
      calls.querySelector(".empty")?.remove();
      calls.append(li);
      calls.scrollTop = calls.scrollHeight;
    } else if (s.k === "end") {
      push(el("div", "daymark", s.why === "truncated" ? "Out of turns. The rest of the time passes." : "The episode ends"), animate);
      showVerdict();
    }
  }
  function showVerdict() {
    const v = tr.verdict, box = $("verdict");
    box.className = "verdict " + (v.success ? "pass" : "fail");
    const ul = el("ul");
    v.groups.forEach((g, i) => {
      const bad = g.ok < g.n, li = el("li", bad ? "bad" : "");
      li.style.setProperty("--i", i);
      li.append(el("span", "mark", bad ? "✕" : "✓"), el("span", "", g.label), el("span", "n", `${g.ok}/${g.n}`));
      if (bad) li.append(el("code", "", g.failed.slice(0, 3).join("\n") + (g.failed.length > 3 ? `\n+ ${g.failed.length - 3} more` : "")));
      ul.append(li);
    });
    box.replaceChildren(
      el("h3", "", v.success ? "Passed" : "Failed"),
      el("p", "", v.success ? `All ${v.n} checks hold. An episode passes only when every one does.`
        : `${v.ok} of ${v.n} checks hold. One miss fails the episode.`),
      ul,
      el("p", "foot", `The judge is rules, not a model. On this task ${ep.counter_examples} scripted wrong behaviours all score 0.`));
    box.hidden = false;
    setIsland(v.success ? "pass" : "fail", v.success ? "Passed" : "Failed");
  }

  // ---------------------------------------------------------------- transport
  function resetView() {
    clearTimeout(timer); clearTimeout(bannerTimer); cancelAnimationFrame(raf);
    chat.replaceChildren();
    calls.replaceChildren(el("li", "empty", "No tool call yet."));
    $("verdict").hidden = true; banner.hidden = true;
    actGroup = null; lastDay = ""; pos = -1;
    setIsland("wait", "Idle");
    setClock(ep.start);
  }
  function seek(i) {
    const was = playing;
    pause();
    resetView();
    const prev = chat.style.scrollBehavior;
    chat.style.scrollBehavior = calls.style.scrollBehavior = "auto";
    for (let j = 0; j <= i && j < steps.length; j++) apply(j, false);
    chat.style.scrollBehavior = calls.style.scrollBehavior = prev;
    pos = Math.min(i, steps.length - 1);
    if (pos >= 0) setClock(steps[pos].t);
    if (was && pos < steps.length - 1) play();
  }
  function dwell(s) {
    if (s.k === "in") return 900 + Math.min(2600, s.items.reduce((n, it) => n + it.text.length, 0) * 14);
    if (s.k === "say") return 1100 + Math.min(2400, s.text.length * 14);
    if (s.k === "call") return 620;
    if (s.k === "wait") return 520;
    if (s.k === "silent") return 1100;
    return 400;
  }
  function advance() {
    if (pos >= steps.length - 1) { pause(); return; }
    const from = pos < 0 ? ep.start : steps[pos].t;
    pos += 1;
    const s = steps[pos];
    const gap = s.t - from;
    const roll = gap > 600 ? Math.min(1400, 500 + gap / 60) / speed : 0;
    rollClock(shownT, s.t, roll);
    timer = setTimeout(() => {
      apply(pos, !reduced);
      timer = setTimeout(advance, dwell(s) / speed);
    }, roll);
  }
  function play() {
    if (playing) return;
    if (pos >= steps.length - 1) { resetView(); }
    playing = true;
    document.body.classList.add("playing");
    $("play").setAttribute("aria-label", "Pause");
    advance();
  }
  function pause() {
    playing = false;
    clearTimeout(timer);
    document.body.classList.remove("playing");
    $("play").setAttribute("aria-label", "Play");
  }
  const toggle = () => (playing ? pause() : play());
  function step(d) { seek(Math.max(-1, Math.min(steps.length - 1, pos + d))); }

  // ---------------------------------------------------------------- episode and track selection
  function drawTrack() {
    const days = $("days"), ticks = $("ticks");
    days.replaceChildren(); ticks.replaceChildren();
    const x = (t) => ((t - ep.start) / (ep.end - ep.start) * 100).toFixed(2) + "%";
    const first = el("span", "", dmy(ep.start)); first.style.left = "0"; days.append(first);
    for (let t = (Math.floor(ep.start / 86400) + 1) * 86400; t < ep.end; t += 86400) {
      const d = el("span", "", dmy(t)); d.style.left = x(t); days.append(d);
    }
    for (const s of steps) {
      let k = "";
      if (s.k === "in") k = s.items.some((it) => it.kind === "interrupt") ? "k-int" : s.items.some((it) => it.kind === "user") ? "k-user"
        : s.items.every((it) => it.kind === "day") ? "" : "k-in";
      else if (s.k === "silent") k = "k-silent";
      if (!k) continue;
      const i = el("i", k); i.style.left = x(s.t); ticks.append(i);
    }
  }
  function load(e, key, autoplay) {
    pause();
    ep = e;
    tr = e.tracks.find((t) => t.key === key) || e.tracks[0];
    steps = tr.steps;
    for (const b of $("episodes").querySelectorAll("button")) b.setAttribute("aria-current", String(b.dataset.id === e.id));
    const seg = $("tracks");
    seg.replaceChildren(...e.tracks.map((t) => {
      const b = el("button", "", t.label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(t === tr));
      b.onclick = () => load(e, t.key, true);
      return b;
    }));
    seg.hidden = e.tracks.length < 2;
    const whoQ = $("whoQ");
    if (whoQ) whoQ.textContent = e.tracks.length < 2 ? "Recorded run" : "Who is the agent?";
    $("trackNote").textContent = tr.key === "reference"
      ? "The task's reference policy: a scripted correct agent, driven through the standard episode loop. No model."
      : `${tr.label}, ${tr.note}. ${tr.turns} turns, ${steps.filter((s) => s.k === "call").length} tool calls.`;
    const facts = [[e.days, e.days === 1 ? "simulated day" : "simulated days"], [e.threads, "things going on at once"],
      [e.n_events, "scheduled events"], [e.n_tools, "tools on offer"], [tr.verdict.n, "checks in the verdict"],
      [e.counter_examples, "counter-examples that must score 0"]];
    $("facts").replaceChildren(...facts.flatMap(([n, label]) => [el("dt", "", n), el("dd", "", label)]));
    drawTrack();
    // Show the opening user message immediately so the phone is never an empty white screen on first paint.
    const firstMsg = steps.findIndex((s) => s.k === "in" && s.items.some((it) => it.kind === "user" || it.kind === "email" || it.kind === "sms" || it.kind === "result"));
    if (firstMsg >= 0) seek(firstMsg);
    else resetView();
    if (autoplay && !reduced) play();
  }

  if (!DATA.length) {
    chat.append(el("div", "lapse", "No episodes found. Run scripts/build_showcase.py to create data.js."));
    return;
  }
  $("episodes").replaceChildren(...DATA.map((e) => {
    const li = el("li"), b = el("button");
    b.type = "button"; b.dataset.id = e.id;
    b.append(el("b", "", e.title), el("span", "", e.blurb));
    b.onclick = () => load(e, tr ? tr.key : "reference", true);
    li.append(b);
    return li;
  }));
  $("play").onclick = toggle;
  $("restart").onclick = () => { pause(); resetView(); play(); };
  $("prev").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("speed").onclick = () => { speed = speed === 1 ? 2 : speed === 2 ? 4 : 1; $("speed").textContent = speed + "x"; };
  const track = $("track");
  const seekTo = (ev) => {
    const r = track.getBoundingClientRect();
    const t = ep.start + Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * (ep.end - ep.start);
    let i = -1;
    while (i + 1 < steps.length && steps[i + 1].t <= t) i++;
    seek(i);
  };
  track.addEventListener("pointerdown", (ev) => {
    track.setPointerCapture(ev.pointerId); seekTo(ev);
    const move = (e2) => seekTo(e2);
    track.addEventListener("pointermove", move);
    track.addEventListener("pointerup", () => track.removeEventListener("pointermove", move), { once: true });
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.target.closest("summary, a") || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    if (ev.key === " " && !ev.target.closest("button")) { ev.preventDefault(); toggle(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); step(1); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); step(-1); }
  });
  const want = new URLSearchParams(location.search);
  const start = DATA.find((e) => e.id.endsWith(want.get("episode") || "\u0000")) || DATA[0];
  load(start, want.get("track") || "reference", want.get("autoplay") !== "0");
  if (want.get("at")) seek(Math.min(steps.length - 1, parseInt(want.get("at"), 10)));
})();
