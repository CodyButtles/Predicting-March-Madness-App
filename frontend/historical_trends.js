(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ROUND_LABEL = { 1: "R64", 2: "R32", 3: "S16", 4: "E8", 5: "F4", 6: "Final" };
  const ROUND_ORDER = [1, 2, 3, 4, 5, 6];
  const QUAD_ORDER = ["UL", "UR", "LL", "LR"];
  const QUAD_LABEL = { UL: "Upper left", UR: "Upper right", LL: "Lower left", LR: "Lower right" };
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
  const pct = value => `${(value * 100).toFixed(1)}%`;
  const fmt = value => Number(value).toLocaleString(undefined, { maximumFractionDigits: 3 });
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  const state = { yearMin: null, yearMax: null, rounds: new Set(), minGames: 3 };
  let seedResults = [];
  let upsets = [];
  let champions = [];
  let years = [];
  let roundsAvailable = [];

  function toInt(value) {
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function loadAggregate(name) {
    return MM.loadJson(name).then(data => {
      if (!data || !Array.isArray(data.rows) || !Array.isArray(data.columns)) throw new Error(`Invalid ${name} data`);
      return data.rows.map(row => {
        const out = {};
        data.columns.forEach(column => { out[column] = row[column]; });
        return out;
      });
    });
  }

  function inYearRange(row) {
    const year = toInt(row.year);
    return year !== null && year >= state.yearMin && year <= state.yearMax;
  }

  function inRound(row) {
    const round = toInt(row.round);
    return round !== null && state.rounds.has(round);
  }

  function filteredSeedResults() {
    return seedResults.filter(row => inYearRange(row) && inRound(row));
  }

  function filteredUpsets() {
    return upsets.filter(row => inYearRange(row) && inRound(row));
  }

  function filteredChampions() {
    return champions.filter(row => inYearRange(row));
  }

  function seedMatrix() {
    const rows = filteredSeedResults();
    const totals = new Map();
    rows.forEach(row => {
      const seed = toInt(row.seed);
      const opp = toInt(row.opp_seed);
      const games = toInt(row.games);
      const wins = toInt(row.wins);
      if (seed === null || opp === null || games === null || wins === null) return;
      const key = `${seed}-${opp}`;
      const cur = totals.get(key) || [0, 0];
      cur[0] += games;
      cur[1] += wins;
      totals.set(key, cur);
    });
    const matrix = [];
    totals.forEach(([games, wins], key) => {
      if (games < state.minGames) return;
      const [seed, opp] = key.split("-").map(Number);
      matrix.push({ seed, opp, games, wins, winRate: games ? wins / games : 0 });
    });
    return matrix;
  }

  function upsetByRound() {
    const rows = filteredUpsets();
    const byRound = new Map();
    rows.forEach(row => {
      const round = toInt(row.round);
      const games = toInt(row.games);
      const upsetsN = toInt(row.upsets);
      if (round === null || games === null || upsetsN === null) return;
      const cur = byRound.get(round) || [0, 0];
      cur[0] += games;
      cur[1] += upsetsN;
      byRound.set(round, cur);
    });
    return ROUND_ORDER.filter(round => byRound.has(round)).map(round => {
      const [games, upsetsN] = byRound.get(round);
      return { round, roundLabel: ROUND_LABEL[round] || `R${round}`, games, upsets: upsetsN, rate: games ? upsetsN / games : 0 };
    });
  }

  function upsetByYear() {
    const rows = filteredUpsets();
    const byYear = new Map();
    rows.forEach(row => {
      const year = toInt(row.year);
      const games = toInt(row.games);
      const upsetsN = toInt(row.upsets);
      if (year === null || games === null || upsetsN === null) return;
      const cur = byYear.get(year) || [0, 0];
      cur[0] += games;
      cur[1] += upsetsN;
      byYear.set(year, cur);
    });
    return [...byYear.entries()].map(([year, [games, upsetsN]]) => ({ year, games, upsets: upsetsN, rate: games ? upsetsN / games : 0 })).sort((a, b) => a.year - b.year);
  }

  function championSeedCounts() {
    const rows = filteredChampions();
    const counts = new Map();
    rows.forEach(row => {
      const seed = toInt(row.champ_seed);
      if (seed === null) return;
      counts.set(seed, (counts.get(seed) || 0) + 1);
    });
    return [...counts.entries()].map(([seed, titles]) => ({ seed, titles })).sort((a, b) => a.seed - b.seed);
  }

  function championQuadCounts() {
    const rows = filteredChampions();
    const counts = new Map();
    rows.forEach(row => {
      const quad = String(row.champ_quad || "");
      if (!quad) return;
      counts.set(quad, (counts.get(quad) || 0) + 1);
    });
    return QUAD_ORDER.filter(quad => counts.has(quad)).map(quad => ({ quad, titles: counts.get(quad) }));
  }

  function championList() {
    return filteredChampions().map(row => ({ year: toInt(row.year), seed: toInt(row.champ_seed), quad: String(row.champ_quad || "") })).sort((a, b) => a.year - b.year);
  }

  function overallUpsetRate() {
    const rows = filteredUpsets();
    let games = 0, upsetsN = 0;
    rows.forEach(row => { games += toInt(row.games) || 0; upsetsN += toInt(row.upsets) || 0; });
    return { games, upsets: upsetsN, rate: games ? upsetsN / games : 0 };
  }

  function heatColor(t) {
    const r = Math.round(251 + (184 - 251) * t);
    const g = Math.round(235 + (94 - 235) * t);
    const b = Math.round(221 + (40 - 221) * t);
    return `rgb(${r},${g},${b})`;
  }

  function drawBarChart(containerId, data, valueField, labelField, options = {}) {
    const {
      width = 420, height = 260, left = 58, right = 18, top = 32, bottom = 54,
      valueFormat = pct, barColor = "#e98a4e", xTitle, yTitle, ariaLabel,
    } = options;
    const target = el(containerId);
    target.replaceChildren();
    if (!data.length) { target.append(make("p", "panel-empty", "No data matches the current filters.")); return; }
    const values = data.map(row => row[valueField]);
    const maxValue = Math.max(...values, 0.001);
    const n = data.length;
    const plotW = width - left - right;
    const plotH = height - top - bottom;
    const slotW = plotW / n;
    const barW = Math.min(30, slotW - 6);

    const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": ariaLabel || `Bar chart of ${valueField}` });

    // Y gridlines + tick labels
    for (let i = 0; i <= 4; i++) {
      const tickValue = maxValue * i / 4;
      const y = top + plotH - (tickValue / maxValue) * plotH;
      chart.append(svg("line", { x1: left, x2: left + plotW, y1: y, y2: y, class: "ht-grid" }));
      chart.append(svg("text", { x: left - 12, y: y + 4, class: "ht-tick", "text-anchor": "end" }, valueFormat(tickValue)));
    }
    // Baseline
    chart.append(svg("line", { x1: left, x2: left + plotW, y1: top + plotH, y2: top + plotH, class: "ht-axis-line" }));

    // Bars (+ value labels when few categories)
    const showValues = n <= 8;
    data.forEach((row, index) => {
      const value = row[valueField];
      const label = String(row[labelField]);
      const barH = Math.max(2, (value / maxValue) * plotH);
      const barX = left + index * slotW + (slotW - barW) / 2;
      const bar = svg("rect", { x: barX, y: top + plotH - barH, width: barW, height: barH, rx: 4, class: "ht-bar", fill: barColor, "aria-label": `${label}: ${valueFormat(value)}` });
      bar.appendChild(svg("title", {}, `${label}: ${valueFormat(value)}`));
      chart.appendChild(bar);
      if (showValues) {
        chart.append(svg("text", { x: barX + barW / 2, y: top + plotH - barH - 7, class: "ht-value", "text-anchor": "middle" }, valueFormat(value)));
      }
    });

    // X labels: all when few, every Nth with rotation when many
    const rotateLabels = n > 8;
    const labelInterval = n > 12 ? Math.ceil(n / 12) : 1;
    data.forEach((row, index) => {
      if (index % labelInterval !== 0) return;
      const label = String(row[labelField]);
      const x = left + index * slotW + slotW / 2;
      const anchor = rotateLabels ? "end" : "middle";
      const transform = rotateLabels ? `rotate(-40 ${x} ${height - 18})` : null;
      chart.append(svg("text", { x, y: height - 18, class: "ht-tick", "text-anchor": anchor, transform }, label));
    });

    // Axis titles
    chart.append(svg("text", { x: left + plotW / 2, y: height - 8, class: "ht-axis-title", "text-anchor": "middle" }, xTitle || valueField));
    chart.append(svg("text", { transform: `translate(16 ${top + plotH / 2}) rotate(-90)`, class: "ht-axis-title", "text-anchor": "middle" }, yTitle || valueField));

    target.appendChild(chart);
  }

  function drawHeatmap(containerId, matrix) {
    const target = el(containerId);
    target.replaceChildren();
    if (!matrix.length) { target.append(make("p", "panel-empty", "No seed-vs-seed data matches the current filters.")); return; }
    const seeds = [...new Set(matrix.map(row => row.seed))].sort((a, b) => a - b);
    const n = seeds.length;
    const width = 640;
    const left = 48, right = 20, top = 32, bottom = 46, legendH = 34, legendGap = 16;
    const plotW = width - left - right;
    const plotH = plotW;
    const cell = plotW / n;
    const height = top + plotH + bottom + legendGap + legendH;

    const maxRate = Math.max(...matrix.map(row => row.winRate), 0.001);

    const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Seed-vs-seed win rate heatmap" });

    // Gradient legend
    const defs = svg("defs", {});
    const grad = svg("linearGradient", { id: "ht-heat-grad", x1: "0", y1: "0", x2: "1", y2: "0" });
    for (let i = 0; i <= 12; i++) grad.append(svg("stop", { offset: (i / 12) * 100 + "%", "stop-color": heatColor(i / 12) }));
    defs.appendChild(grad);
    chart.appendChild(defs);

    // Axis labels
    seeds.forEach((seed, i) => {
      chart.append(svg("text", { x: left + (i + 0.5) * cell, y: top + plotH + 20, class: "ht-tick", "text-anchor": "middle" }, String(seed)));
      chart.append(svg("text", { x: left - 12, y: top + (i + 0.5) * cell + 4, class: "ht-tick", "text-anchor": "end" }, String(seed)));
    });
    chart.append(svg("text", { x: left + plotW / 2, y: top + plotH + 40, class: "ht-axis-title", "text-anchor": "middle" }, "Opponent seed"));
    chart.append(svg("text", { transform: `translate(16 ${top + plotH / 2}) rotate(-90)`, class: "ht-axis-title", "text-anchor": "middle" }, "Seed"));

    // Cells
    matrix.forEach(row => {
      const x = seeds.indexOf(row.seed) * cell;
      const y = seeds.indexOf(row.opp) * cell;
      const t = row.winRate / maxRate;
      const cellEl = svg("rect", { x, y, width: cell, height: cell, class: "ht-heat-cell", fill: heatColor(t), stroke: "#ffffff", "stroke-width": 1, "aria-label": `Seed ${row.seed} vs ${row.opp}: ${pct(row.winRate)} (${row.wins}/${row.games})` });
      cellEl.appendChild(svg("title", {}, `Seed ${row.seed} vs ${row.opp}: ${pct(row.winRate)} (${row.wins}/${row.games})`));
      chart.appendChild(cellEl);
    });

    // Legend
    const legendY = top + plotH + bottom;
    chart.append(svg("rect", { x: left, y: legendY, width: plotW, height: 12, rx: 3, fill: "url(#ht-heat-grad)" }));
    chart.append(svg("text", { x: left, y: legendY + 24, class: "ht-tick", "text-anchor": "start" }, "Low"));
    chart.append(svg("text", { x: left + plotW, y: legendY + 24, class: "ht-tick", "text-anchor": "end" }, `High (${pct(maxRate)})`));

    target.appendChild(chart);
  }

  function renderChampions() {
    const seedCounts = championSeedCounts();
    const quadCounts = championQuadCounts();
    const list = championList();
    el("ht-champ-seed-dist").replaceChildren();
    el("ht-champ-quad").replaceChildren();
    if (seedCounts.length) {
      drawBarChart("ht-champ-seed-dist", seedCounts, "titles", "seed", {
        width: 400, height: 250, left: 44, right: 12, top: 18, bottom: 50,
        valueFormat: v => String(v), barColor: "#d4713a",
        xTitle: "Seed", yTitle: "Titles",
        ariaLabel: "Champion seed distribution",
      });
    } else { el("ht-champ-seed-dist").append(make("p", "panel-empty", "No champion data matches the current filters.")); }
    if (quadCounts.length) {
      drawBarChart("ht-champ-quad", quadCounts, "titles", "quad", {
        width: 400, height: 250, left: 64, right: 12, top: 18, bottom: 50,
        valueFormat: v => String(v), barColor: "#217a54",
        xTitle: "Quadrant", yTitle: "Titles",
        ariaLabel: "Champion quadrant origins",
      });
    } else { el("ht-champ-quad").append(make("p", "panel-empty", "No quadrant data matches the current filters.")); }
    const table = el("ht-champ-table");
    const head = make("thead");
    const headRow = make("tr");
    ["Year", "Champion seed", "Quadrant"].forEach((text, index) => {
      const th = make("th", index ? "col-num" : "col-team", text);
      th.scope = "col";
      headRow.appendChild(th);
    });
    head.appendChild(headRow);
    const body = make("tbody");
    list.forEach(item => {
      const tr = make("tr");
      tr.append(make("td", "col-team", String(item.year)),
        make("td", "col-num", String(item.seed)),
        make("td", "col-team", QUAD_LABEL[item.quad] || item.quad));
      body.appendChild(tr);
    });
    table.replaceChildren(head, body);
  }

  function renderSeedMatrix() {
    const matrix = seedMatrix();
    el("ht-heatmap-wrap").hidden = false;
    el("ht-heatmap-empty").hidden = true;
    drawHeatmap("ht-heatmap", matrix);
  }

  function renderUpsetRates() {
    const byRound = upsetByRound();
    const byYear = upsetByYear();
    const overall = overallUpsetRate();
    el("ht-metric-games").textContent = String(overall.games);
    el("ht-metric-rate").textContent = overall.games ? pct(overall.rate) : "–";
    drawBarChart("ht-upset-by-round", byRound, "rate", "roundLabel", {
      width: 400, height: 250, left: 52, right: 12, top: 18, bottom: 52,
      valueFormat: pct, barColor: "#e98a4e",
      xTitle: "Round", yTitle: "Upset rate",
      ariaLabel: "Upset rate by round",
    });
    drawBarChart("ht-upsets-by-year", byYear, "upsets", "year", {
      width: 400, height: 250, left: 52, right: 12, top: 18, bottom: 52,
      valueFormat: v => String(v), barColor: "#217a54",
      xTitle: "Year", yTitle: "# Upsets",
      ariaLabel: "Upsets by year",
    });
    if (!byRound.length) {
      el("ht-upset-by-round").replaceChildren(make("p", "panel-empty", "No upset data matches the current filters."));
      el("ht-upsets-by-year").replaceChildren(make("p", "panel-empty", "No upset data matches the current filters."));
    }
  }

  function renderR64BySeed() {
    const target = el("ht-r64-by-seed");
    target.replaceChildren();
    const round1 = filteredSeedResults().filter(row => toInt(row.round) === 1);
    const bySeed = new Map();
    round1.forEach(row => {
      const seed = toInt(row.seed);
      const games = toInt(row.games);
      const wins = toInt(row.wins);
      if (seed === null || games === null || wins === null) return;
      const cur = bySeed.get(seed) || [0, 0];
      cur[0] += games;
      cur[1] += wins;
      bySeed.set(seed, cur);
    });
    const data = [...bySeed.entries()].map(([seed, [games, wins]]) => ({ seed, games, winRate: games ? wins / games : 0 })).filter(row => row.games >= state.minGames).sort((a, b) => a.seed - b.seed);
    if (!data.length) { target.append(make("p", "panel-empty", "No Round of 64 games found in the selected year range.")); return; }
    drawBarChart("ht-r64-by-seed", data, "winRate", "seed", {
      width: 700, height: 320, left: 62, right: 18, top: 26, bottom: 58,
      valueFormat: pct, barColor: "#e98a4e",
      xTitle: "Seed", yTitle: "Win %",
      ariaLabel: "Round of 64 win percentage by seed",
    });
  }

  function renderSummary() {
    const overall = overallUpsetRate();
    const seedCount = seedMatrix().length;
    const roundCount = upsetByRound().length;
    el("ht-card").replaceChildren(
      make("div", "progress-label", "HISTORICAL DATA"),
      make("p", "top-pick-name", `${years.length} years`),
      make("p", "card-copy", `${seedCount} seed-vs-seed cells · ${roundCount} rounds · ${pct(overall.rate)} upset rate`)
    );
    el("ht-summary").textContent = `${seedResults.length} historical results loaded · ${champions.length} champions · ${upsets.length} upset rows`;
  }

  function syncControls() {
    el("ht-year-min").value = String(state.yearMin);
    el("ht-year-max").value = String(state.yearMax);
    el("ht-min-games").value = String(state.minGames);
    el("ht-min-games-value").textContent = String(state.minGames);
    roundsAvailable.forEach(round => {
      const checkbox = el(`ht-round-${round}`);
      if (checkbox) checkbox.checked = state.rounds.has(round);
    });
  }

  function setup() {
    const yearMinInput = el("ht-year-min");
    const yearMaxInput = el("ht-year-max");
    yearMinInput.addEventListener("change", () => {
      state.yearMin = clamp(toInt(yearMinInput.value) || state.yearMin, years[0] || 1900, state.yearMax);
      yearMinInput.value = String(state.yearMin);
      renderAll();
    });
    yearMaxInput.addEventListener("change", () => {
      state.yearMax = clamp(toInt(yearMaxInput.value) || state.yearMax, state.yearMin, years[years.length - 1] || 2100);
      yearMaxInput.value = String(state.yearMax);
      renderAll();
    });
    el("ht-min-games").addEventListener("change", () => {
      state.minGames = clamp(Math.round(toInt(el("ht-min-games").value)) || 3, 1, 500);
      el("ht-min-games").value = String(state.minGames);
      el("ht-min-games-value").textContent = String(state.minGames);
      renderAll();
    });
    roundsAvailable.forEach(round => {
      const checkbox = el(`ht-round-${round}`);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) state.rounds.add(round); else state.rounds.delete(round);
        renderAll();
      });
    });
    el("ht-reset").addEventListener("click", () => {
      state.yearMin = years[0] || 1900;
      state.yearMax = years[years.length - 1] || 2100;
      state.rounds = new Set(roundsAvailable);
      state.minGames = 3;
      syncControls();
      renderAll();
    });
  }

  function renderAll() {
    renderSummary();
    renderChampions();
    renderSeedMatrix();
    renderUpsetRates();
    renderR64BySeed();
  }

  async function init() {
    el("ht-reset").disabled = true;
    try {
      [seedResults, upsets, champions] = await Promise.all([
        loadAggregate("historical_seed_results_agg"), loadAggregate("historical_upsets_agg"), loadAggregate("historical_champions_agg"),
      ]);
      if (!seedResults.length) throw new Error("No historical seed results available");
      years = [...new Set(seedResults.map(row => toInt(row.year)).filter(n => n !== null))].sort((a, b) => a - b);
      roundsAvailable = [...new Set(seedResults.map(row => toInt(row.round)).filter(n => n !== null))].sort((a, b) => a - b);
      state.yearMin = years[0];
      state.yearMax = years[years.length - 1];
      state.rounds = new Set(roundsAvailable);
      const roundsWrap = el("ht-rounds");
      roundsAvailable.forEach(round => {
        const id = `ht-round-${round}`;
        const wrap = make("label", "ht-round", "");
        const input = make("input", "", "");
        input.type = "checkbox";
        input.id = id;
        input.checked = true;
        wrap.appendChild(input);
        wrap.append(make("span", "", ROUND_LABEL[round] || `R${round}`));
        roundsWrap.appendChild(wrap);
      });
      syncControls();
      renderAll();
      el("ht-reset").disabled = false;
      el("ht-card").replaceChildren(
        make("div", "progress-label", "HISTORICAL DATA"),
        make("p", "top-pick-name", `${years.length} years`),
        make("p", "card-copy", `${seedResults.length} results · ${champions.length} champions`)
      );
    } catch (error) {
      el("ht-summary").textContent = "Historical data is unavailable.";
      el("ht-status").textContent = `Could not load historical data: ${error.message}`;
    }
  }

  init();
})();
