(() => {
  "use strict";

  const PAIRINGS = [[1, 16], [8, 9], [5, 12], [4, 13], [6, 11], [3, 14], [7, 10], [2, 15]];
  const REGION_LABELS = { UL: "Upper left", UR: "Upper right", LL: "Lower left", LR: "Lower right" };
  const el = id => document.getElementById(id);
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const number = (value, digits = 3) => Number(value).toFixed(digits);
  const pct = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;

  const DEFAULTS = { k: 6, gap: 3, p: 0.35, region: 2 };
  const state = { k: DEFAULTS.k, gap: DEFAULTS.gap, p: DEFAULTS.p, region: DEFAULTS.region };

  let candidates = [];
  let selected = [];
  let field, probs;

  function probability(first, second) {
    const direct = probs[first]?.[second];
    const reverse = probs[second]?.[first];
    if (typeof direct === "number") return direct;
    if (typeof reverse === "number") return 1 - reverse;
    return null;
  }

  function buildCandidates(field, probs) {
    const list = [];
    Object.entries(field).forEach(([region, entries]) => {
      const bySeed = new Map(entries.map(entry => [Number(entry.seed), entry.team]));
      PAIRINGS.forEach(([a, b]) => {
        const underSeed = Math.max(a, b);
        const favSeed = Math.min(a, b);
        const underTeam = bySeed.get(underSeed);
        const favTeam = bySeed.get(favSeed);
        const pUnder = probability(underTeam, favTeam);
        if (pUnder === null) return;
        list.push({
          region, underSeed, favSeed, underTeam, favTeam,
          underdog: MM.nameOf(underTeam), favorite: MM.nameOf(favTeam),
          p: pUnder, gap: underSeed - favSeed,
        });
      });
    });
    return list;
  }

  function selectPortfolio() {
    const pool = candidates
      .filter(row => row.gap >= state.gap && row.p >= state.p)
      .slice()
      .sort((a, b) => b.p - a.p || b.gap - a.gap);
    const picked = [];
    const counts = new Map();
    for (const row of pool) {
      if (picked.length >= state.k) break;
      const count = counts.get(row.region) || 0;
      if (count >= state.region) continue;
      picked.push(row);
      counts.set(row.region, count + 1);
    }
    return { pool, picked };
  }

  function renderSummary() {
    const { picked } = selectPortfolio();
    const count = picked.length;
    const rate = count ? picked.reduce((sum, row) => sum + row.p, 0) / count : 0;
    const successes = picked.reduce((sum, row) => sum + row.p, 0);
    el("pf-metric-count").textContent = String(count);
    el("pf-metric-rate").textContent = count ? pct(rate) : "–";
    el("pf-metric-success").textContent = count ? successes.toFixed(2) : "–";
    const card = el("pf-card");
    card.replaceChildren(
      make("div", "progress-label", "PORTFOLIO"),
      make("p", "top-pick-name", count ? `${count} upsets` : "No upsets"),
      make("p", "card-copy", count ? `Expected hit-rate ${pct(rate)} · ${successes.toFixed(2)} expected wins` : "Adjust filters to build a portfolio.")
    );
    const empty = el("pf-empty");
    if (count === 0) empty.removeAttribute("hidden");
    else empty.setAttribute("hidden", "");
    el("pf-summary").textContent = count
      ? `${count} upsets selected from ${candidates.filter(row => row.gap >= state.gap && row.p >= state.p).length} candidates.`
      : "No candidates met the current filters.";
  }

  function renderPortfolioTable() {
    const { picked } = selectPortfolio();
    const table = el("pf-portfolio");
    const head = make("thead");
    const header = make("tr");
    ["Region", "Underdog", "Fav", "P(upset)", "Gap"].forEach((text, index) => {
      const th = make("th", index ? "col-num" : "col-team", text);
      th.scope = "col";
      header.appendChild(th);
    });
    head.appendChild(header);
    const body = make("tbody");
    picked.forEach(row => {
      const tr = make("tr");
      tr.append(
        make("td", "col-team", REGION_LABELS[row.region] || row.region),
        make("td", "col-team", `${row.underdog} (${row.underSeed})`),
        make("td", "col-team", `${row.favorite} (${row.favSeed})`),
        make("td", "col-num", pct(row.p)),
        make("td", "col-num", String(row.gap))
      );
      body.appendChild(tr);
    });
    if (!picked.length) {
      const tr = make("tr");
      const cell = make("td", "empty-row", "No upsets selected.");
      cell.colSpan = 5;
      tr.appendChild(cell);
      body.appendChild(tr);
    }
    table.replaceChildren(head, body);
  }

  function renderPoolTable() {
    const { pool } = selectPortfolio();
    const table = el("pf-pool");
    const head = make("thead");
    const header = make("tr");
    ["Region", "Underdog", "Fav", "P(upset)", "Gap"].forEach((text, index) => {
      const th = make("th", index ? "col-num" : "col-team", text);
      th.scope = "col";
      header.appendChild(th);
    });
    head.appendChild(header);
    const body = make("tbody");
    pool.forEach(row => {
      const tr = make("tr");
      tr.append(
        make("td", "col-team", REGION_LABELS[row.region] || row.region),
        make("td", "col-team", `${row.underdog} (${row.underSeed})`),
        make("td", "col-team", `${row.favorite} (${row.favSeed})`),
        make("td", "col-num", pct(row.p)),
        make("td", "col-num", String(row.gap))
      );
      body.appendChild(tr);
    });
    if (!pool.length) {
      const tr = make("tr");
      const cell = make("td", "empty-row", "No candidates meet the current filters.");
      cell.colSpan = 5;
      tr.appendChild(cell);
      body.appendChild(tr);
    }
    table.replaceChildren(head, body);
    el("pf-pool-note").textContent = `${pool.length} candidates in pool.`;
  }

  function render() {
    renderSummary();
    renderPortfolioTable();
    renderPoolTable();
  }

  function syncControls() {
    el("pf-k").value = String(state.k);
    el("pf-gap").value = String(state.gap);
    el("pf-p").value = String(state.p);
    el("pf-region").value = String(state.region);
    el("pf-k-value").textContent = String(state.k);
    el("pf-gap-value").textContent = String(state.gap);
    el("pf-p-value").textContent = state.p.toFixed(2);
    el("pf-region-value").textContent = String(state.region);
  }

  function setup() {
    el("pf-k").addEventListener("input", event => {
      state.k = clamp(Number(event.target.value) || DEFAULTS.k, 1, 16);
      event.target.value = String(state.k);
      el("pf-k-value").textContent = String(state.k);
      render();
    });
    el("pf-gap").addEventListener("input", event => {
      state.gap = clamp(Math.round(Number(event.target.value)) || DEFAULTS.gap, 1, 15);
      event.target.value = String(state.gap);
      el("pf-gap-value").textContent = String(state.gap);
      render();
    });
    el("pf-p").addEventListener("input", event => {
      state.p = clamp(Number(event.target.value), 0, 1);
      el("pf-p-value").textContent = state.p.toFixed(2);
      render();
    });
    el("pf-region").addEventListener("input", event => {
      state.region = clamp(Math.round(Number(event.target.value)) || DEFAULTS.region, 1, 8);
      event.target.value = String(state.region);
      el("pf-region-value").textContent = String(state.region);
      render();
    });
    el("pf-reset").addEventListener("click", () => {
      Object.assign(state, DEFAULTS);
      syncControls();
      render();
    });
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  async function init() {
    el("pf-reset").disabled = true;
    try {
      [field, probs] = await Promise.all([MM.loadJson("bracket_field"), MM.loadJson("matchup_probabilities")]);
      candidates = buildCandidates(field, probs);
      el("pf-summary").textContent = `${candidates.length} Round of 64 matchups loaded.`;
      setup();
      syncControls();
      render();
      el("pf-reset").disabled = false;
    } catch (error) {
      el("pf-summary").textContent = "Upset data is unavailable.";
      el("pf-status").textContent = `Could not load the ${MM.YEAR} matchup data: ${error.message}`;
    }
  }

  init();
})();
