(() => {
  "use strict";

  const REGION_LABELS = { UL: "Upper left", UR: "Upper right", LL: "Lower left", LR: "Lower right" };
  const BINS = 20;
  const el = id => document.getElementById(id);
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const pct = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;
  const pretty = feature => feature.replace(/_/g, " ").replace(/^./, char => char.toUpperCase());

  let probs;
  let adv;
  let info = new Map();
  let teams = [];
  let explanations;
  let explanationsError = "";
  let ready = false;
  let a = "";
  let b = "";

  function probability(first, second) {
    const direct = probs[first]?.[second];
    const reverse = probs[second]?.[first];
    if (typeof direct === "number") return direct;
    if (typeof reverse === "number") return 1 - reverse;
    return null;
  }

  const labelOf = team => `(${info.get(team)?.seed ?? "?"}) ${MM.nameOf(team)}`;

  function describe(p) {
    const confidence = Math.abs(p - 0.5) * 2;
    if (confidence < 0.1) return "a toss-up";
    if (confidence < 0.3) return "a slight favorite";
    if (confidence < 0.6) return "a clear favorite";
    return "a heavy favorite";
  }

  function showStatus(message) {
    el("gx-status").textContent = message;
  }

  function fillSelects() {
    [["gx-team-a", a], ["gx-team-b", b]].forEach(([id, value], index) => {
      const select = el(id);
      select.replaceChildren(...teams.map(team => {
        const option = new Option(labelOf(team), team);
        // A team cannot play itself, so it is unavailable in the other menu.
        option.disabled = team === (index === 0 ? b : a);
        return option;
      }));
      select.value = value;
    });
  }

  function teamCard(team, side) {
    const meta = info.get(team);
    const odds = adv[team] || {};
    const card = make("div", `gx-team gx-team-${side}`);
    const head = make("div", "gx-team-head");
    head.append(make("span", "gx-seed", String(meta.seed)), make("span", "gx-team-tag", `TEAM ${side.toUpperCase()}`));
    card.append(head, make("h3", "gx-team-name", MM.nameOf(team)), make("p", "gx-team-region", `${REGION_LABELS[meta.region] || meta.region} region`));
    const stats = make("dl", "gx-stats");
    [["Sweet 16", odds.S16], ["Final Four", odds.F4], ["Champion", odds.Champ]].forEach(([label, value]) => {
      const row = make("div");
      row.append(make("dt", "", label), make("dd", "", Number.isFinite(value) ? `${value.toFixed(1)}%` : "–"));
      stats.appendChild(row);
    });
    card.appendChild(stats);
    return card;
  }

  function meter(p) {
    const wrap = make("div", "gx-meter");
    const percentA = make("div", "gx-pct gx-pct-a");
    percentA.append(make("strong", "", pct(p)), make("span", "", `${MM.nameOf(a)} wins`));
    const percentB = make("div", "gx-pct gx-pct-b");
    percentB.append(make("strong", "", pct(1 - p)), make("span", "", `${MM.nameOf(b)} wins`));
    const bar = make("div", "gx-bar");
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", `${MM.nameOf(a)} ${pct(p)}, ${MM.nameOf(b)} ${pct(1 - p)}`);
    const fillA = make("span", "gx-bar-a");
    fillA.style.width = `${p * 100}%`;
    bar.append(fillA, make("i", "gx-bar-mid"));
    const pcts = make("div", "gx-pcts");
    pcts.append(percentA, percentB);
    wrap.append(pcts, bar);
    return wrap;
  }

  function histogram(team, other, p) {
    const counts = new Array(BINS).fill(0);
    let favored = 0;
    let total = 0;
    teams.forEach(opponent => {
      if (opponent === team) return;
      const value = probability(team, opponent);
      if (value === null) return;
      counts[Math.min(BINS - 1, Math.floor(value * BINS))]++;
      total++;
      if (value > 0.5) favored++;
    });
    const box = make("div", "gx-hist");
    box.append(make("h4", "", MM.nameOf(team)), make("p", "gx-hist-note", `Favored against ${favored} of ${total} possible opponents.`));
    const chart = make("div", "gx-hist-chart");
    const max = Math.max(...counts, 1);
    counts.forEach((count, index) => {
      const bar = make("span", "gx-hist-bar");
      bar.style.height = `${count / max * 100}%`;
      bar.title = `${count} opponent${count === 1 ? "" : "s"}: ${index * 5}–${(index + 1) * 5}% win chance`;
      chart.appendChild(bar);
    });
    const marker = make("i", "gx-hist-marker");
    marker.style.left = `${p * 100}%`;
    marker.dataset.label = `vs ${MM.nameOf(other)} ${pct(p, 0)}`;
    if (p > 0.6) marker.classList.add("flip");
    chart.appendChild(marker);
    const axis = make("div", "gx-hist-axis");
    axis.append(make("span", "", "0%"), make("span", "", "50%"), make("span", "", "100%"));
    box.append(chart, axis);
    return box;
  }

  function driverRow(feature, value, contrib, scale) {
    const row = make("div", "gx-driver");
    row.title = `${pretty(feature)}: value ${value.toFixed(3)}, contribution ${contrib.toFixed(3)}`;
    row.append(make("span", "gx-driver-name", pretty(feature)));
    const track = make("div", "gx-driver-track");
    const fill = make("span", `gx-driver-fill ${contrib >= 0 ? "helps" : "hurts"}`);
    fill.style.width = `${Math.min(50, Math.abs(contrib) / scale * 50)}%`;
    track.append(make("i", "gx-driver-zero"), fill);
    row.append(track, make("span", "gx-driver-value", `${contrib >= 0 ? "+" : ""}${contrib.toFixed(3)}`));
    return row;
  }

  function driverList(title, items, scale, cls) {
    const box = make("div", `gx-driver-list ${cls}`);
    box.appendChild(make("h4", "", title));
    if (!items.length) box.appendChild(make("p", "panel-empty", "None listed."));
    items.forEach(([feature, value, contrib]) => box.appendChild(driverRow(feature, value, contrib, scale)));
    return box;
  }

  function renderDrivers() {
    const target = el("gx-drivers");
    const note = el("gx-drivers-note");
    if (explanationsError) {
      note.textContent = "";
      target.replaceChildren(make("p", "panel-empty", explanationsError));
      return;
    }
    if (!explanations) {
      note.textContent = "";
      target.replaceChildren(make("p", "panel-empty", "Loading drivers…"));
      return;
    }
    const entry = explanations.pairs[a]?.[b];
    if (!entry) {
      note.textContent = "";
      target.replaceChildren(make("p", "panel-empty", "No driver data exists for this matchup."));
      return;
    }
    const [proba, , drivers] = entry;
    const items = drivers.map(([index, value, contrib]) => [explanations.features[index], value, contrib]);
    const helps = items.filter(item => item[2] >= 0).sort((x, y) => y[2] - x[2]);
    const hurts = items.filter(item => item[2] < 0).sort((x, y) => x[2] - y[2]);
    const scale = Math.max(...items.map(item => Math.abs(item[2])), 0.001);
    note.textContent = `Explainability model: ${MM.nameOf(a)} wins ${pct(proba)}. Bars show each factor's push on Team A's log-odds.`;
    const grid = make("div", "gx-driver-grid");
    grid.append(
      driverList(`Helps ${MM.nameOf(a)}`, helps, scale, "is-helps"),
      driverList(`Hurts ${MM.nameOf(a)}`, hurts, scale, "is-hurts"));
    target.replaceChildren(grid);
  }

  function render() {
    fillSelects();
    const p = probability(a, b);
    el("matchup-title").textContent = `${MM.nameOf(a)} vs ${MM.nameOf(b)}`;
    const result = el("gx-result");
    if (p === null) {
      result.replaceChildren(make("p", "loading", "No prediction exists for this pair of teams."));
      el("gx-context").replaceChildren();
      renderDrivers();
      return;
    }
    const favorite = p >= 0.5 ? a : b;
    const text = describe(p);
    const center = make("div", "gx-center");
    const summary = make("p", "gx-summary");
    summary.append(make("strong", "", MM.nameOf(favorite)), ` is ${text}.`);
    const facts = make("dl", "gx-facts");
    [["Win probability", `P(${MM.nameOf(a)}) = ${p.toFixed(3)}`], ["Confidence", `${(Math.abs(p - 0.5) * 200).toFixed(0)}%  ·  2 × |p − 0.5|`]].forEach(([label, value]) => {
      const row = make("div");
      row.append(make("dt", "", label), make("dd", "", value));
      facts.appendChild(row);
    });
    center.append(meter(p), summary, facts);
    result.replaceChildren(teamCard(a, "a"), center, teamCard(b, "b"));
    el("gx-context").replaceChildren(histogram(a, b, p), histogram(b, a, 1 - p));
    renderDrivers();
  }

  function sync(write = true) {
    if (write) {
      const params = new URLSearchParams({ a, b });
      MM.replaceParams("matchup", params);
    }
    render();
  }

  function setTeams(nextA, nextB) {
    if (!info.has(nextA) || !info.has(nextB) || nextA === nextB) return false;
    a = nextA;
    b = nextB;
    return true;
  }

  function readParams() {
    const params = MM.hashParams();
    const wantedA = params.get("a");
    const wantedB = params.get("b");
    if (wantedA && wantedB && setTeams(wantedA, wantedB)) return true;
    // A single valid team keeps the other side on a sensible default.
    if (wantedA && info.has(wantedA)) { a = wantedA; if (b === a) b = teams.find(team => team !== a); return true; }
    return false;
  }

  async function loadExplanations() {
    if (explanations || explanationsError) return;
    try {
      const data = await MM.loadJson("matchup_explanations");
      if (!data || !Array.isArray(data.features) || !data.pairs) throw new Error("Invalid driver data");
      explanations = data;
      if (data.model) el("gx-model-name").textContent = data.model;
    } catch (error) {
      explanationsError = `Driver data is unavailable (${error.message}).`;
    }
    if (ready) renderDrivers();
  }

  function setup() {
    el("gx-team-a").addEventListener("change", event => {
      if (event.target.value === b) b = teams.find(team => team !== event.target.value);
      a = event.target.value;
      sync();
    });
    el("gx-team-b").addEventListener("change", event => {
      if (event.target.value === a) a = teams.find(team => team !== event.target.value);
      b = event.target.value;
      sync();
    });
    el("gx-swap").addEventListener("click", () => { [a, b] = [b, a]; sync(); });
    el("gx-copy").addEventListener("click", async () => {
      sync();
      try {
        await navigator.clipboard.writeText(window.location.href);
        showStatus("Link copied. Anyone with it will see this matchup.");
      } catch (error) {
        showStatus("Copy this page's address from your browser to share the matchup.");
      }
    });
    window.addEventListener("mm:route", event => {
      if (event.detail.page !== "matchup" || !ready) return;
      loadExplanations();
      const before = `${a}|${b}`;
      readParams();
      if (before !== `${a}|${b}`) render();
      if (!MM.hashParams().has("a")) MM.replaceParams("matchup", new URLSearchParams({ a, b }));
    });
  }

  async function init() {
    el("gx-swap").disabled = true;
    el("gx-copy").disabled = true;
    try {
      const [field, advancement, matchup] = await Promise.all([
        MM.loadJson("bracket_field"), MM.loadJson("advancement_probs"), MM.loadJson("matchup_probabilities"),
      ]);
      probs = matchup;
      adv = advancement;
      Object.entries(field).forEach(([region, entries]) => entries.forEach(entry => {
        info.set(entry.team, { seed: Number(entry.seed), region });
      }));
      teams = Object.keys(probs).filter(team => info.has(team)).sort((x, y) => MM.nameOf(x).localeCompare(MM.nameOf(y)));
      if (teams.length < 2) throw new Error("Not enough teams with predictions");
      // Default to the two title favorites so the page opens on a meaningful game.
      const favorites = [...teams].sort((x, y) => (adv[y]?.Champ || 0) - (adv[x]?.Champ || 0));
      a = favorites[0];
      b = favorites[1];
      readParams();
      ready = true;
      setup();
      el("gx-swap").disabled = false;
      el("gx-copy").disabled = false;
      render();
      if (MM.currentPage() === "matchup") loadExplanations();
    } catch (error) {
      el("gx-result").replaceChildren(make("p", "loading", "Unable to load matchup predictions. Serve this site over HTTP and verify the prediction files are present."));
      showStatus(`Could not load the ${MM.YEAR} matchups: ${error.message}`);
    }
  }

  init();
})();
