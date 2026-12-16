(() => {
  "use strict";

  const PAIRINGS = [[1, 16], [8, 9], [5, 12], [4, 13], [6, 11], [3, 14], [7, 10], [2, 15]];
  const REGION_LABELS = { UL: "Upper left", UR: "Upper right", LL: "Lower left", LR: "Lower right" };
  const METRICS = {
    edge: { label: "Model edge (model − history)", needsHistory: true },
    p: { label: "Model probability", needsHistory: false },
    hist: { label: "Historical win %", needsHistory: true },
  };
  const el = id => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const svg = (tag, attrs = {}) => {
    const element = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
    return element;
  };
  const pct = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;
  const signedPts = value => `${value >= 0 ? "+" : "−"}${Math.abs(value * 100).toFixed(1)} pts`;

  const state = { regions: new Set(Object.keys(REGION_LABELS)), metric: "edge", sortKey: "edge", sortDir: -1, selected: null };
  let games = [];
  let hasHistory = false;
  let maxEdge = 0.1;

  function probability(probs, first, second) {
    const direct = probs[first]?.[second];
    const reverse = probs[second]?.[first];
    if (typeof direct === "number") return direct;
    if (typeof reverse === "number") return 1 - reverse;
    return null;
  }

  function buildGames(field, probs, rates) {
    const list = [];
    Object.entries(field).forEach(([region, entries]) => {
      const bySeed = new Map(entries.map(entry => [Number(entry.seed), entry.team]));
      PAIRINGS.forEach(([high, low]) => {
        // The underdog is the team with the larger seed number.
        const [fav, under] = [high, low].sort((x, y) => x - y);
        const underTeam = bySeed.get(under);
        const favTeam = bySeed.get(fav);
        const p = probability(probs, underTeam, favTeam);
        if (p === null) return;
        const hist = rates.get(`${under}-${fav}`);
        list.push({
          id: `${region}-${under}-${fav}`, region, underSeed: under, favSeed: fav,
          underdog: MM.nameOf(underTeam), favorite: MM.nameOf(favTeam), p,
          hist: hist ?? null, edge: hist === undefined ? null : p - hist, gap: under - fav,
        });
      });
    });
    return list;
  }

  const visible = () => games.filter(game => state.regions.has(game.region));

  function edgeColor(edge) {
    if (edge === null) return "#98a2af";
    const t = Math.min(1, Math.abs(edge) / maxEdge);
    // Blend a neutral gray toward green (model more bullish) or red (model more cautious).
    const from = [190, 198, 208];
    const to = edge >= 0 ? [47, 158, 110] : [214, 91, 82];
    return `rgb(${from.map((value, i) => Math.round(value + (to[i] - value) * t)).join(",")})`;
  }

  function sortedGames(list) {
    const key = state.sortKey;
    const value = game => (key === "region" ? REGION_LABELS[game.region] : key === "underdog" ? game.underdog : game[key]);
    return [...list].sort((a, b) => {
      const x = value(a);
      const y = value(b);
      if (x === null && y === null) return 0;
      if (x === null) return 1;
      if (y === null) return -1;
      const result = typeof x === "string" ? x.localeCompare(y) : x - y;
      return result ? result * state.sortDir : b.p - a.p;
    });
  }

  function label(game) {
    return `${game.underdog} (${game.underSeed}) over ${game.favorite} (${game.favSeed})`;
  }

  function select(id) {
    state.selected = state.selected === id ? null : id;
    render();
    const row = document.querySelector(`#upset-table tr[data-id="${id}"]`);
    if (row && state.selected) row.scrollIntoView({ block: "nearest" });
  }

  function renderTooltip(game, anchor, wrap) {
    const tip = el("upset-tip");
    tip.replaceChildren(make("strong", "", label(game)),
      make("span", "", `${REGION_LABELS[game.region]} region`),
      make("span", "", `Model: ${pct(game.p)}`),
      ...(game.hist === null ? [] : [make("span", "", `History: ${pct(game.hist)}`), make("span", "", `Edge: ${signedPts(game.edge)}`)]));
    tip.hidden = false;
    const box = anchor.getBoundingClientRect();
    const host = wrap.getBoundingClientRect();
    const left = Math.min(Math.max(0, box.left - host.left + box.width / 2 - tip.offsetWidth / 2), host.width - tip.offsetWidth);
    tip.style.left = `${left}px`;
    tip.style.top = `${Math.max(0, box.top - host.top - tip.offsetHeight - 8)}px`;
  }

  function renderScatter(list) {
    const wrap = el("upset-scatter");
    const tip = el("upset-tip");
    tip.hidden = true;
    const points = list.filter(game => game.hist !== null);
    wrap.querySelector("svg")?.remove();
    if (!hasHistory || !points.length) {
      wrap.querySelector(".panel-empty")?.remove();
      wrap.append(make("p", "panel-empty", hasHistory ? "No games match these filters." : "Historical seed data is unavailable."));
      return;
    }
    wrap.querySelector(".panel-empty")?.remove();
    const W = 560, H = 360, left = 46, bottom = 40, top = 12, right = 14;
    const max = Math.max(0.1, Math.ceil((Math.max(...points.map(g => Math.max(g.p, g.hist))) + 0.04) * 20) / 20);
    const x = value => left + value / max * (W - left - right);
    const y = value => H - bottom - value / max * (H - bottom - top);
    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": "Model probability against historical upset rate for each Round of 64 upset" });
    for (let tick = 0; tick <= max + 1e-9; tick += 0.1) {
      chart.append(svg("line", { x1: left, x2: W - right, y1: y(tick), y2: y(tick), class: "grid" }),
        Object.assign(svg("text", { x: left - 8, y: y(tick) + 4, class: "tick", "text-anchor": "end" }), { textContent: `${Math.round(tick * 100)}%` }),
        Object.assign(svg("text", { x: x(tick), y: H - bottom + 18, class: "tick", "text-anchor": "middle" }), { textContent: `${Math.round(tick * 100)}%` }));
    }
    chart.append(svg("line", { x1: x(0), y1: y(0), x2: x(max), y2: y(max), class: "diagonal" }),
      Object.assign(svg("text", { x: (left + W - right) / 2, y: H - 4, class: "axis-title", "text-anchor": "middle" }), { textContent: "Historical upset win % (seed pair, all years)" }),
      Object.assign(svg("text", { transform: `translate(12 ${(top + H - bottom) / 2}) rotate(-90)`, class: "axis-title", "text-anchor": "middle" }), { textContent: "Model P(underdog wins)" }));
    const radius = game => 4 + game.gap / 15 * 7;
    const pairIndex = new Map();
    points.forEach(game => {
      // Regions share the same seed pairing history, so spread those dots sideways to keep each one reachable.
      const key = `${game.underSeed}-${game.favSeed}`;
      const siblings = points.filter(other => `${other.underSeed}-${other.favSeed}` === key);
      const spacing = radius(game) * 2 + 2;
      const center = x(game.hist);
      const shift = Math.max(0, left + radius(game) + 2 - (center - (siblings.length - 1) / 2 * spacing));
      pairIndex.set(game.id, (siblings.indexOf(game) - (siblings.length - 1) / 2) * spacing + shift);
    });
    points.forEach(game => {
      const dot = svg("circle", {
        cx: x(game.hist) + pairIndex.get(game.id), cy: y(game.p), r: radius(game), fill: edgeColor(game.edge), tabindex: 0, role: "button",
        class: `dot${state.selected === game.id ? " is-selected" : ""}`, "aria-label": `${label(game)}. Model ${pct(game.p)}, history ${pct(game.hist)}.`,
      });
      dot.addEventListener("mouseenter", () => renderTooltip(game, dot, wrap));
      dot.addEventListener("focus", () => renderTooltip(game, dot, wrap));
      dot.addEventListener("mouseleave", () => { tip.hidden = true; });
      dot.addEventListener("blur", () => { tip.hidden = true; });
      dot.addEventListener("click", () => select(game.id));
      dot.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(game.id); } });
      chart.appendChild(dot);
    });
    wrap.appendChild(chart);
  }

  function renderBars(list) {
    const key = state.metric;
    const top = sortedBy(list, key).slice(0, 15);
    el("upset-bars-title").textContent = `Top upsets — ${METRICS[key].label}`;
    const scale = Math.max(...top.map(game => Math.abs(game[key] ?? 0)), 0.001);
    el("upset-bars").replaceChildren(...(top.length ? top.map(game => {
      const row = make("button", `bar-row bar-button${state.selected === game.id ? " is-selected" : ""}`);
      row.type = "button";
      row.title = label(game);
      const labels = make("span", "bar-label");
      labels.append(make("span", "seed-pill", String(game.underSeed)), make("span", "bar-name", `${game.underdog} vs ${game.favorite} (${game.favSeed})`));
      const track = make("span", "bar-track");
      const fill = make("span", "bar-fill");
      fill.style.width = `${Math.abs(game[key] ?? 0) / scale * 100}%`;
      fill.style.background = key === "edge" ? edgeColor(game.edge) : "#e98a4e";
      track.appendChild(fill);
      row.append(labels, track, make("span", "bar-value", key === "edge" ? signedPts(game.edge) : pct(game[key])));
      row.addEventListener("click", () => select(game.id));
      return row;
    }) : [make("p", "panel-empty", "No games match these filters.")]));
  }

  function sortedBy(list, key) {
    return [...list].filter(game => game[key] !== null).sort((a, b) => b[key] - a[key]);
  }

  function renderTable(list) {
    const columns = [
      { key: "underdog", label: "Matchup", cls: "col-team" },
      { key: "region", label: "Region", cls: "col-region" },
      { key: "p", label: "Model P(upset)", cls: "col-pct" },
      ...(hasHistory ? [{ key: "hist", label: "Historical", cls: "col-pct" }, { key: "edge", label: "Model edge", cls: "col-pct" }] : []),
      { key: "gap", label: "Seed gap", cls: "col-num" },
    ];
    const head = make("thead");
    const headRow = make("tr");
    columns.forEach(column => {
      const th = make("th", column.cls);
      th.scope = "col";
      const active = state.sortKey === column.key;
      th.setAttribute("aria-sort", active ? (state.sortDir === 1 ? "ascending" : "descending") : "none");
      const button = make("button", "sort-button", column.label);
      button.type = "button";
      if (active) button.append(make("span", "sort-arrow", state.sortDir === 1 ? " ▲" : " ▼"));
      button.addEventListener("click", () => {
        const text = column.key === "underdog" || column.key === "region";
        state.sortDir = state.sortKey === column.key ? -state.sortDir : (text ? 1 : -1);
        state.sortKey = column.key;
        if (METRICS[column.key]) { state.metric = column.key; el("upset-sort").value = column.key; }
        render();
        Array.from(el("upset-table").querySelectorAll(".sort-button")).find(item => item.firstChild.textContent === column.label)?.focus();
      });
      th.appendChild(button);
      headRow.appendChild(th);
    });
    head.appendChild(headRow);

    const body = make("tbody");
    sortedGames(list).forEach(game => {
      const row = make("tr", state.selected === game.id ? "is-selected" : "");
      row.dataset.id = game.id;
      const name = make("td", "col-team");
      name.append(make("span", "seed-pill", String(game.underSeed)), make("span", "team-label", game.underdog),
        make("span", "vs", "over"), make("span", "seed-pill", String(game.favSeed)), make("span", "fav-label", game.favorite));
      row.append(name, make("td", "col-region", REGION_LABELS[game.region]));
      const pctCell = (value, text, className = "") => {
        const cell = make("td", `col-pct ${className}`);
        if (value !== null) { cell.style.setProperty("--w", `${Math.min(100, value * 100)}%`); cell.appendChild(make("span", "pct-bar")); }
        cell.appendChild(make("span", "pct-text", text));
        return cell;
      };
      row.appendChild(pctCell(game.p, pct(game.p)));
      if (hasHistory) {
        row.appendChild(pctCell(game.hist, game.hist === null ? "–" : pct(game.hist)));
        const edgeCell = make("td", `col-pct edge ${game.edge === null ? "" : game.edge >= 0 ? "pos" : "neg"}`);
        edgeCell.appendChild(make("span", "pct-text", game.edge === null ? "–" : signedPts(game.edge)));
        row.appendChild(edgeCell);
      }
      row.appendChild(make("td", "col-num", String(game.gap)));
      row.addEventListener("click", () => select(game.id));
      body.appendChild(row);
    });
    if (!list.length) {
      const row = make("tr");
      const cell = make("td", "empty-row", "No games match these filters.");
      cell.colSpan = columns.length;
      row.appendChild(cell);
      body.appendChild(row);
    }
    el("upset-table").replaceChildren(head, body);
  }

  function render() {
    const list = visible();
    el("upset-summary").textContent = `Showing ${list.length} of ${games.length} Round of 64 games where the lower seed could pull the upset.`;
    document.querySelectorAll("#upset-regions .chip").forEach(chip => chip.setAttribute("aria-pressed", String(state.regions.has(chip.dataset.region))));
    renderScatter(list);
    renderBars(list);
    renderTable(list);
  }

  function renderTopPick() {
    const best = sortedBy(games, hasHistory ? "edge" : "p")[0];
    const box = el("upset-top");
    box.replaceChildren(make("div", "progress-label"), make("p", "top-pick-name", best ? `${best.underdog} (${best.underSeed})` : "–"));
    box.firstChild.append(make("span", "", hasHistory ? "BIGGEST MODEL EDGE" : "MOST LIKELY UPSET"));
    if (best) {
      box.append(make("p", "card-copy", `Over ${best.favorite} (${best.favSeed}): model ${pct(best.p)}${best.hist === null ? "" : `, history ${pct(best.hist)} (${signedPts(best.edge)})`}.`));
    }
  }

  function setup() {
    const chips = el("upset-regions");
    Object.entries(REGION_LABELS).forEach(([key, text]) => {
      const chip = make("button", "chip", text);
      chip.type = "button";
      chip.dataset.region = key;
      chip.addEventListener("click", () => {
        if (state.regions.has(key)) state.regions.delete(key); else state.regions.add(key);
        render();
      });
      chips.appendChild(chip);
    });
    const sort = el("upset-sort");
    Object.entries(METRICS).filter(([, metric]) => hasHistory || !metric.needsHistory).forEach(([key, metric]) => sort.appendChild(new Option(metric.label, key)));
    state.metric = state.sortKey = hasHistory ? "edge" : "p";
    sort.value = state.metric;
    sort.addEventListener("change", () => { state.metric = state.sortKey = sort.value; state.sortDir = -1; render(); });
    el("upset-clear").addEventListener("click", () => {
      state.regions = new Set(Object.keys(REGION_LABELS));
      state.selected = null;
      state.metric = state.sortKey = hasHistory ? "edge" : "p";
      state.sortDir = -1;
      sort.value = state.metric;
      render();
    });
  }

  async function init() {
    el("upset-clear").disabled = true;
    try {
      const [field, probs] = await Promise.all([MM.loadJson("bracket_field"), MM.loadJson("matchup_probabilities")]);
      const rates = new Map();
      try {
        // Seed history is optional: the page still works from model probabilities alone.
        const history = await MM.loadJson("historical_r64_seed_rates");
        history.rows.forEach(([seed, opp, played, wins]) => { if (played > 0) rates.set(`${seed}-${opp}`, wins / played); });
      } catch (error) {
        el("upset-status").textContent = `Historical seed rates are unavailable (${error.message}); showing model probabilities only.`;
      }
      hasHistory = rates.size > 0;
      games = buildGames(field, probs, rates);
      if (!games.length) throw new Error("No Round of 64 games found");
      maxEdge = Math.max(0.05, ...games.map(game => Math.abs(game.edge ?? 0)));
      setup();
      renderTopPick();
      render();
      el("upset-clear").disabled = false;
    } catch (error) {
      el("upset-summary").textContent = "Upset data is unavailable.";
      el("upset-status").textContent = `Could not load the ${MM.YEAR} upset data: ${error.message}`;
    }
  }

  init();
})();
