(() => {
  "use strict";

  const PAIRINGS = [[1, 16], [8, 9], [5, 12], [4, 13], [6, 11], [3, 14], [7, 10], [2, 15]];
  const REGION_LABELS = { UL: "Upper left", UR: "Upper right", LL: "Lower left", LR: "Lower right" };
  const ROUNDS = [["R32", "Round of 32"], ["S16", "Sweet 16"], ["E8", "Elite 8"], ["F4", "Final Four"], ["Final", "Championship game"], ["Champ", "Champion"]];
  const CATEGORIES = {
    Shooting: ["effective_field_goal_percent", "true_shooting_percent", "three_point_percent", "two_point_percent", "free_throw_percent"],
    Rebounding: ["offensive_rebounding_percent", "defensive_rebounding_percent", "total_rebounding_percent_rebound_rate"],
    "Ball security": ["turnovers_per_possession", "assist__turnover_ratio"],
    Pace: ["possessions_per_game"],
    Defense: ["defensive_efficiency", "opponent_points_per_game", "steals_per_game", "blocks_per_game"],
  };
  const INVERTED = new Set(["defensive_efficiency", "opponent_points_per_game"]);
  const DEFAULTS = { z: 1.25, top: 12, bins: 25 };
  const SVG_NS = "http://www.w3.org/2000/svg";
  const el = id => document.getElementById(id);
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const svg = (tag, attrs = {}, text) => {
    const element = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const pretty = metric => metric.replace(/_+/g, " ").replace(/^./, char => char.toUpperCase());
  const number = value => Number(value).toLocaleString(undefined, { maximumFractionDigits: 3 });
  const signed = value => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(2)}`;
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  const state = { team: "", z: DEFAULTS.z, top: DEFAULTS.top, opponent: false, last3: false, metric: "", bins: DEFAULTS.bins };
  let field, adv, probs, stats;
  let seeds = new Map();
  let regionOf = new Map();
  let teams = [];
  let metricIndex = new Map();
  const cache = new Map();
  let ready = false;

  // Per-metric field statistics (population std, ties share an average rank) are computed once per metric.
  function metricStats(index) {
    if (cache.has(index)) return cache.get(index);
    const entries = Object.entries(stats.teams).map(([slug, row]) => [slug, row[index]]).filter(([, value]) => value !== null && Number.isFinite(value));
    const values = entries.map(([, value]) => value);
    const n = values.length;
    const mean = n ? values.reduce((sum, value) => sum + value, 0) / n : NaN;
    const std = n ? Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / n) : NaN;
    const result = { n, mean, std, values, bySlug: new Map(entries) };
    cache.set(index, result);
    return result;
  }

  function percentile(info, value) {
    let below = 0;
    let equal = 0;
    info.values.forEach(other => { if (other < value) below++; else if (other === value) equal++; });
    return (below + (equal + 1) / 2) / info.n;
  }

  function teamMetric(team, index) {
    const info = metricStats(index);
    const value = info.bySlug.get(team);
    if (value === undefined || !(info.std > 0)) return null;
    return { value, z: (value - info.mean) / info.std, percentile: percentile(info, value), info };
  }

  function visibleMetrics() {
    return stats.metrics.map((name, index) => ({ name, index })).filter(({ name }) => {
      const lower = name.toLowerCase();
      return (state.opponent || !lower.startsWith("opponent_")) && (state.last3 || !lower.endsWith("_last_3"));
    });
  }

  function teamRows() {
    return visibleMetrics().map(({ name, index }) => {
      const found = teamMetric(state.team, index);
      return found ? { name, index, ...found } : null;
    }).filter(Boolean);
  }

  function barRow(label, value, extra) {
    const row = make("div", "bar-row");
    const labels = make("div", "bar-label");
    labels.appendChild(make("span", "bar-name", label));
    const track = make("div", "bar-track");
    const fill = make("span", "bar-fill");
    fill.style.width = `${clamp(value ?? 0, 0, 100)}%`;
    track.appendChild(fill);
    row.append(labels, track, make("span", "bar-value", extra));
    return row;
  }

  function renderAdvancement() {
    const odds = adv[state.team] || {};
    el("dd-adv").replaceChildren(...ROUNDS.map(([key, label]) =>
      barRow(label, odds[key], Number.isFinite(odds[key]) ? `${odds[key].toFixed(1)}%` : "–")));
  }

  function probability(first, second) {
    const direct = probs[first]?.[second];
    const reverse = probs[second]?.[first];
    if (typeof direct === "number") return direct;
    if (typeof reverse === "number") return 1 - reverse;
    return null;
  }

  function renderMatchup() {
    const box = el("dd-r64");
    const region = regionOf.get(state.team);
    const seed = seeds.get(state.team);
    const bySeed = new Map((field[region] || []).map(entry => [Number(entry.seed), entry.team]));
    const pair = PAIRINGS.find(([a, b]) => a === seed || b === seed);
    if (!pair) { box.replaceChildren(make("p", "panel-empty", "Could not find a Round of 64 opponent in the bracket field.")); return; }
    const oppSeed = pair[0] === seed ? pair[1] : pair[0];
    const opponent = bySeed.get(oppSeed);
    const p = probability(state.team, opponent);
    const heading = make("p", "dd-matchup", `${MM.nameOf(state.team)} (${seed}) vs ${MM.nameOf(opponent)} (${oppSeed})`);
    const sub = make("p", "panel-note", `${REGION_LABELS[region]} region`);
    if (p === null) { box.replaceChildren(heading, sub, make("p", "panel-empty", "No matchup probability is available.")); return; }
    const meter = make("div", "gx-bar");
    const fill = make("span", "gx-bar-a");
    fill.style.width = `${p * 100}%`;
    meter.append(fill, make("i", "gx-bar-mid"));
    const line = make("p", "dd-prob");
    line.append(make("strong", "", `${(p * 100).toFixed(1)}%`), ` chance to win`);
    box.replaceChildren(heading, sub, line, meter);
  }

  function renderOutlierTable(tableId, noteId, rows, label, kind) {
    const table = el(tableId);
    const head = make("thead");
    const header = make("tr");
    ["Metric", "Value", "Z-score", "Percentile"].forEach((text, i) => {
      const th = make("th", i ? "col-num" : "col-team", text);
      th.scope = "col";
      header.appendChild(th);
    });
    head.appendChild(header);
    const body = make("tbody");
    rows.slice(0, state.top).forEach(row => {
      const tr = make("tr");
      const name = make("td", "col-team", pretty(row.name));
      name.title = row.name;
      tr.append(name, make("td", "col-num", number(row.value)), make("td", `col-num dd-z ${kind}`, signed(row.z)), make("td", "col-num", `${(row.percentile * 100).toFixed(0)}%`));
      body.appendChild(tr);
    });
    if (!rows.length) {
      const tr = make("tr");
      const cell = make("td", "empty-row", `No ${label} outliers at |z| ≥ ${state.z.toFixed(2)}.`);
      cell.colSpan = 4;
      tr.appendChild(cell);
      body.appendChild(tr);
    }
    table.replaceChildren(head, body);
    el(noteId).textContent = `Showing ${Math.min(rows.length, state.top)} of ${rows.length} metrics at |z| ≥ ${state.z.toFixed(2)}.`;
  }

  function renderHistogram(rows) {
    const target = el("dd-hist");
    const row = rows.find(item => item.name === state.metric);
    if (!row) { target.replaceChildren(make("p", "panel-empty", "No metric is available with these filters.")); el("dd-metric-line").textContent = ""; return; }
    const { info } = row;
    el("dd-metric-line").textContent = `${MM.nameOf(state.team)}: ${number(row.value)} | field mean ${number(info.mean)} | field std ${number(info.std)} | z ${signed(row.z)}`;
    const zs = info.values.map(value => (value - info.mean) / info.std);
    const low = Math.min(...zs, row.z);
    const high = Math.max(...zs, row.z);
    const span = high - low || 1;
    const counts = new Array(state.bins).fill(0);
    zs.forEach(value => { counts[Math.min(state.bins - 1, Math.floor((value - low) / span * state.bins))]++; });
    const W = 560, H = 260, left = 40, right = 12, top = 24, bottom = 36;
    const max = Math.max(...counts, 1);
    const x = value => left + (value - low) / span * (W - left - right);
    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Distribution of ${pretty(row.name)} z-scores across the field. ${MM.nameOf(state.team)} is at ${signed(row.z)}.` });
    chart.append(svg("line", { x1: left, x2: W - right, y1: H - bottom, y2: H - bottom, class: "axis" }));
    counts.forEach((count, i) => {
      const barHeight = count / max * (H - bottom - top);
      const bar = svg("rect", { x: left + i * (W - left - right) / state.bins + 1, y: H - bottom - barHeight, width: Math.max(1, (W - left - right) / state.bins - 2), height: barHeight, class: "hist-bar" });
      bar.appendChild(svg("title", {}, `${count} team${count === 1 ? "" : "s"}`));
      chart.appendChild(bar);
    });
    for (let i = 0; i <= 4; i++) {
      const tick = low + span * i / 4;
      chart.appendChild(svg("text", { x: x(tick), y: H - bottom + 16, class: "tick", "text-anchor": "middle" }, tick.toFixed(1)));
    }
    const anchor = row.z > (low + high) / 2 ? "end" : "start";
    chart.append(svg("line", { x1: x(row.z), x2: x(row.z), y1: top - 8, y2: H - bottom, class: "marker" }),
      svg("text", { x: x(row.z) + (anchor === "end" ? -6 : 6), y: top - 10, class: "marker-label", "text-anchor": anchor }, `${MM.nameOf(state.team)} ${signed(row.z)}`),
      svg("text", { x: (left + W - right) / 2, y: H - 4, class: "axis-title", "text-anchor": "middle" }, "Z-score within the field"),
      svg("text", { transform: `translate(11 ${(top + H - bottom) / 2}) rotate(-90)`, class: "axis-title", "text-anchor": "middle" }, "Teams"));
    target.replaceChildren(chart);
  }

  function categoryScores() {
    return Object.entries(CATEGORIES).map(([category, metrics]) => {
      const used = [];
      const values = [];
      metrics.forEach(name => {
        const index = metricIndex.get(name);
        if (index === undefined) return;
        const found = teamMetric(state.team, index);
        if (!found) return;
        used.push(name);
        values.push(INVERTED.has(name) ? 100 - found.percentile * 100 : found.percentile * 100);
      });
      return values.length ? { category, score: values.reduce((sum, value) => sum + value, 0) / values.length, used } : null;
    }).filter(Boolean);
  }

  function renderRadar() {
    const scores = categoryScores();
    const target = el("dd-radar");
    const table = el("dd-profile");
    if (!scores.length) {
      target.replaceChildren(make("p", "panel-empty", "The profile is unavailable because the expected raw metrics were not found for this team."));
      table.replaceChildren();
      return;
    }
    const size = 320, center = size / 2, radius = 104;
    const point = (index, value) => {
      const angle = -Math.PI / 2 + index / scores.length * Math.PI * 2;
      return [center + Math.cos(angle) * radius * value / 100, center + Math.sin(angle) * radius * value / 100];
    };
    const chart = svg("svg", { viewBox: `0 0 ${size} ${size}`, role: "img", "aria-label": `Profile of ${MM.nameOf(state.team)}: ${scores.map(item => `${item.category} ${item.score.toFixed(0)}`).join(", ")}` });
    [25, 50, 75, 100].forEach(ring => {
      chart.appendChild(svg("polygon", { points: scores.map((_, i) => point(i, ring).join(",")).join(" "), class: "ring" }));
      chart.appendChild(svg("text", { x: center + 3, y: center - radius * ring / 100 - 2, class: "tick" }, String(ring)));
    });
    scores.forEach((item, i) => {
      const [x, y] = point(i, 100);
      const [lx, ly] = point(i, 122);
      chart.append(svg("line", { x1: center, y1: center, x2: x, y2: y, class: "ring" }),
        svg("text", { x: lx, y: ly + 4, class: "axis-label", "text-anchor": Math.abs(lx - center) < 6 ? "middle" : lx > center ? "start" : "end" }, item.category));
    });
    chart.appendChild(svg("polygon", { points: scores.map((item, i) => point(i, item.score).join(",")).join(" "), class: "shape" }));
    scores.forEach((item, i) => {
      const [x, y] = point(i, item.score);
      const dot = svg("circle", { cx: x, cy: y, r: 4, class: "shape-dot" });
      dot.appendChild(svg("title", {}, `${item.category}: ${item.score.toFixed(1)}`));
      chart.appendChild(dot);
    });
    target.replaceChildren(chart);

    const head = make("thead");
    const header = make("tr");
    [["Category", "col-team"], ["Percentile", "col-num"], ["Metrics used", "col-team"]].forEach(([text, cls]) => {
      const th = make("th", cls, text);
      th.scope = "col";
      header.appendChild(th);
    });
    head.appendChild(header);
    const body = make("tbody");
    scores.forEach(item => {
      const tr = make("tr");
      const used = make("td", "col-team dd-used", item.used.map(pretty).join(", "));
      used.title = item.used.join(", ");
      tr.append(make("td", "col-team", item.category), make("td", "col-num", item.score.toFixed(1)), used);
      body.appendChild(tr);
    });
    table.replaceChildren(head, body);
  }

  function renderCard() {
    const odds = adv[state.team] || {};
    const card = el("dd-card");
    card.replaceChildren(make("div", "progress-label"), make("p", "top-pick-name", MM.nameOf(state.team)),
      make("p", "card-copy", `${seeds.get(state.team)} seed · ${REGION_LABELS[regionOf.get(state.team)]} region · ${Number.isFinite(odds.Champ) ? odds.Champ.toFixed(1) : "–"}% to win it all`));
    card.firstChild.appendChild(make("span", "", "SELECTED TEAM"));
  }

  function render() {
    renderCard();
    renderAdvancement();
    renderMatchup();
    el("dd-title").firstChild.textContent = `${MM.nameOf(state.team)} `;
    const rows = teamRows();
    const outliers = rows.filter(row => Math.abs(row.z) >= state.z);
    renderOutlierTable("dd-high", "dd-high-note", outliers.filter(row => row.z > 0).sort((a, b) => b.z - a.z), "high", "up");
    renderOutlierTable("dd-low", "dd-low-note", outliers.filter(row => row.z < 0).sort((a, b) => a.z - b.z), "low", "down");

    const names = rows.map(row => row.name).sort((a, b) => pretty(a).localeCompare(pretty(b)));
    const select = el("dd-metric");
    if (!names.includes(state.metric)) state.metric = names[0] || "";
    select.replaceChildren(...names.map(name => new Option(pretty(name), name)));
    select.value = state.metric;
    renderHistogram(rows);
    renderRadar();
    el("dd-summary").textContent = rows.length
      ? `${rows.length} metrics compared with ${Object.keys(stats.teams).length} teams in the field.`
      : "No raw stats were found for this team.";
  }

  function syncUrl() {
    MM.replaceParams("deepdive", new URLSearchParams({ team: state.team }));
  }

  function defaultTeam() {
    return [...teams].sort((a, b) => (adv[b]?.Champ || 0) - (adv[a]?.Champ || 0))[0];
  }

  function applyTeamParam() {
    const wanted = MM.hashParams().get("team");
    if (wanted && teams.includes(wanted)) {
      if (state.team !== wanted) {
        state.team = wanted;
        el("dd-team").value = wanted;
        render();
      }
      return;
    }
    state.team = defaultTeam();
    el("dd-team").value = state.team;
    render();
    syncUrl();
  }

  function setup() {
    const select = el("dd-team");
    select.replaceChildren(...teams.map(team => new Option(`(${seeds.get(team)}) ${MM.nameOf(team)}`, team)));
    select.value = state.team;
    select.addEventListener("change", () => { state.team = select.value; syncUrl(); render(); });
    el("dd-z").addEventListener("input", event => { state.z = Number(event.target.value); el("dd-z-value").textContent = state.z.toFixed(2); render(); });
    el("dd-top").addEventListener("change", event => { state.top = clamp(Math.round(Number(event.target.value)) || DEFAULTS.top, 5, 30); event.target.value = String(state.top); render(); });
    el("dd-opp").addEventListener("change", event => { state.opponent = event.target.checked; render(); });
    el("dd-last3").addEventListener("change", event => { state.last3 = event.target.checked; render(); });
    el("dd-metric").addEventListener("change", event => { state.metric = event.target.value; render(); });
    el("dd-bins").addEventListener("input", event => { state.bins = Number(event.target.value); el("dd-bins-value").textContent = String(state.bins); render(); });
    el("dd-reset").addEventListener("click", () => {
      Object.assign(state, { z: DEFAULTS.z, top: DEFAULTS.top, bins: DEFAULTS.bins, opponent: false, last3: false });
      el("dd-z").value = String(state.z); el("dd-z-value").textContent = state.z.toFixed(2);
      el("dd-top").value = String(state.top); el("dd-bins").value = String(state.bins); el("dd-bins-value").textContent = String(state.bins);
      el("dd-opp").checked = false; el("dd-last3").checked = false;
      render();
    });
    window.addEventListener("mm:route", event => {
      if (event.detail.page !== "deepdive" || !ready) return;
      applyTeamParam();
    });
  }

  async function init() {
    el("dd-reset").disabled = true;
    try {
      [field, adv, probs, stats] = await Promise.all([
        MM.loadJson("bracket_field"), MM.loadJson("advancement_probs"), MM.loadJson("matchup_probabilities"), MM.loadJson("team_stats"),
      ]);
      Object.entries(field).forEach(([region, entries]) => entries.forEach(entry => { seeds.set(entry.team, Number(entry.seed)); regionOf.set(entry.team, region); }));
      if (!Array.isArray(stats.metrics) || !stats.teams) throw new Error("Invalid team stats data");
      stats.metrics.forEach((name, index) => metricIndex.set(name, index));
      teams = [...seeds.keys()].sort((a, b) => MM.nameOf(a).localeCompare(MM.nameOf(b)));
      state.team = defaultTeam();
      el("dd-peer-count").textContent = String(Object.keys(stats.teams).length);
      setup();
      ready = true;
      applyTeamParam();
      el("dd-reset").disabled = false;
      render();
    } catch (error) {
      el("dd-summary").textContent = "Team data is unavailable.";
      el("dd-status").textContent = `Could not load the ${MM.YEAR} team data: ${error.message}`;
    }
  }

  init();
})();
