(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const el = id => document.getElementById(id);
  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const svg = (tag, attrs = {}, text) => {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const toInt = value => { const n = Number(value); return Number.isFinite(n) ? n : null; };
  const n2 = value => Number(value).toFixed(2);
  const n3 = value => Number(value).toFixed(3);
  const nameOf = team => (window.MM && MM.nameOf ? MM.nameOf(team) : String(team).split("/").filter(Boolean).pop().split("-").map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(" "));

  const CLUSTER_COLORS = ["#e98a4e", "#217a54", "#3b6fd4", "#b8423a", "#8a6fd1", "#c78b2b", "#2aa198", "#d1497b", "#4d8bcb", "#8a6b3a", "#5b7d4a", "#7d4b8a", "#2b6b8a", "#8a5b3a", "#3a7d6b", "#6b4b7d", "#4b7d5b", "#7d4b4b"];
  const VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];

  function hexToRgb(hex) {
    let h = String(hex).replace("#", "");
    if (h.length === 3) h = h.split("").map(c => c + c).join("");
    const n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function rgbToHex(r, g, b) {
    return "#" + [r, g, b].map(v => clamp(Math.round(v), 0, 255).toString(16).padStart(2, "0")).join("");
  }
  function mix(c1, c2, t) {
    const a = hexToRgb(c1), b = hexToRgb(c2);
    return rgbToHex(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
  }
  function gradient(stops, t) {
    const x = clamp(t, 0, 1) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    return mix(stops[i], stops[i + 1], x - i);
  }

  let teams = [];
  let meta = {};
  let cluster_info = {};
  let years = [];
  let clusters = [];
  let results = [];
  let resultColors = {};
  let seedMin = 1, seedMax = 16, yearMin = 0, yearMax = 0;
  const latestYear = () => meta.latest_year || yearMax;

  const state = {
    years: new Set(), clusters: new Set(), results: new Set(),
    seedMin, seedMax, colorBy: "cluster", spot: false,
  };
  let activeTab = "quad";

  function colorByColor(team, by) {
    if (by === "cluster") return CLUSTER_COLORS[((Number(team.cluster) % CLUSTER_COLORS.length) + CLUSTER_COLORS.length) % CLUSTER_COLORS.length];
    if (by === "seed") return gradient(["#1a9e5c", "#f0c419", "#d9534e"], seedMax > seedMin ? (Number(team.seed) - seedMin) / (seedMax - seedMin) : 0.5);
    if (by === "result") return resultColors[team.result] || "#999999";
    return gradient(VIRIDIS, yearMax > yearMin ? (Number(team.year) - yearMin) / (yearMax - yearMin) : 0.5);
  }

  function niceTicks(min, max, count = 6) {
    const span = max - min;
    if (!Number.isFinite(span) || span === 0) return [min];
    const step0 = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag;
    const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) ticks.push(Number(v.toFixed(10)));
    return ticks;
  }

  function buildScatter(container, opts) {
    container.replaceChildren();
    const points = opts.points;
    if (!points.length) { container.append(make("p", "cl-empty", "No teams match the current filters.")); return; }
    const W = 900, H = opts.height || 560;
    const pad = { l: 66, r: 24, t: 24, b: 60 };
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    points.forEach(p => {
      const x = Number(p[opts.xKey]), y = Number(p[opts.yKey]);
      if (x < xMin) xMin = x; if (x > xMax) xMax = x;
      if (y < yMin) yMin = y; if (y > yMax) yMax = y;
    });
    if (opts.quad) { xMin = Math.min(0, xMin); xMax = Math.max(0, xMax); yMin = Math.min(0, yMin); yMax = Math.max(0, yMax); }
    if (xMax === xMin) { xMin -= 1; xMax += 1; }
    if (yMax === yMin) { yMin -= 1; yMax += 1; }
    xMin -= (xMax - xMin) * 0.04; xMax += (xMax - xMin) * 0.04;
    yMin -= (yMax - yMin) * 0.04; yMax += (yMax - yMin) * 0.04;

    const sx = v => pad.l + ((v - xMin) / (xMax - xMin)) * plotW;
    const sy = v => pad.t + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "ct-svg", role: "img", "aria-label": opts.ariaLabel || "Scatter plot" });

    niceTicks(xMin, xMax, opts.xTicks || 6).forEach(t => {
      const x = sx(t);
      chart.appendChild(svg("line", { x1: x, x2: x, y1: pad.t, y2: pad.t + plotH, class: "ct-grid" }));
      chart.appendChild(svg("text", { x, y: pad.t + plotH + 22, class: "ct-tick", "text-anchor": "middle" }, opts.xFmt(t)));
    });
    niceTicks(yMin, yMax, opts.yTicks || 6).forEach(t => {
      const y = sy(t);
      chart.appendChild(svg("line", { x1: pad.l, x2: pad.l + plotW, y1: y, y2: y, class: "ct-grid" }));
      chart.appendChild(svg("text", { x: pad.l - 10, y: y + 4, class: "ct-tick", "text-anchor": "end" }, opts.yFmt(t)));
    });

    if (opts.quad) {
      chart.appendChild(svg("line", { x1: pad.l, x2: pad.l + plotW, y1: sy(0), y2: sy(0), class: "ct-axis" }));
      chart.appendChild(svg("line", { x1: sx(0), y1: pad.t, x2: sx(0), y2: pad.t + plotH, class: "ct-axis" }));
      const quads = [
        { x: xMax, y: yMax, text: "ELITE", anchor: "end", color: "#1a9e5c" },
        { x: xMin, y: yMax, text: "DEFENSIVE", anchor: "start", color: "#2b6cb0" },
        { x: xMax, y: yMin, text: "OFFENSIVE", anchor: "end", color: "#d98b2b" },
        { x: xMin, y: yMin, text: "BELOW AVG", anchor: "start", color: "#c0504d" },
      ];
      quads.forEach(q => {
        chart.appendChild(svg("text", { x: sx(q.x), y: sy(q.y), class: "ct-quad-label", "text-anchor": q.anchor, fill: q.color }, q.text));
      });
    } else {
      chart.appendChild(svg("line", { x1: pad.l, x2: pad.l + plotW, y1: pad.t + plotH, y2: pad.t + plotH, class: "ct-axis" }));
      chart.appendChild(svg("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: pad.t + plotH, class: "ct-axis" }));
    }

    chart.appendChild(svg("text", { x: pad.l + plotW / 2, y: H - 18, class: "ct-axis-title", "text-anchor": "middle" }, opts.xTitle));
    chart.appendChild(svg("text", { transform: `translate(18 ${pad.t + plotH / 2}) rotate(-90)`, class: "ct-axis-title", "text-anchor": "middle" }, opts.yTitle));

    points.forEach(p => {
      const isSpot = opts.spot && Number(p.year) === opts.spot;
      const cx = sx(Number(p[opts.xKey])), cy = sy(Number(p[opts.yKey]));
      let node;
      if (isSpot) {
        node = svg("path", {
          d: `M ${cx},${cy - 7} L ${cx + 7},${cy} L ${cx},${cy + 7} L ${cx - 7},${cy} Z`,
          class: "ct-diamond", fill: "#d9534e", stroke: "#17233a", "stroke-width": 0.6,
        });
        const full = nameOf(p.team);
        const label = full.length > 24 ? `${full.slice(0, 23)}…` : full;
        chart.appendChild(svg("text", { x: cx, y: cy - 11, class: "ct-label", "text-anchor": "middle" }, label));
      } else {
        node = svg("circle", {
          cx, cy, r: opts.spot ? 3 : 3.6, class: "ct-dot",
          fill: opts.spot ? "#c7ccd4" : colorByColor(p, opts.colorBy),
          opacity: opts.spot ? 0.32 : 0.62,
        });
      }
      node.setAttribute("data-team", p.team);
      node.setAttribute("data-year", p.year);
      node.setAttribute("data-seed", p.seed);
      node.setAttribute("data-cluster", p.cluster);
      node.setAttribute("data-result", p.result);
      node.setAttribute("data-wins", p.wins);
      node.setAttribute("data-offz", p.off_z);
      node.setAttribute("data-defz", p.def_z);
      chart.appendChild(node);
    });

    container.appendChild(chart);
  }

  let tooltip = null;
  function ensureTooltip() {
    if (tooltip) return tooltip;
    tooltip = make("div", "tooltip");
    tooltip.hidden = true;
    document.body.appendChild(tooltip);
    return tooltip;
  }
  function showTooltip(node, evt) {
    const t = ensureTooltip();
    const d = node.dataset;
    const rows = [
      ["Year", d.year], ["Seed", d.seed], ["Cluster", `Cluster ${d.cluster}`],
      ["Result", d.result], ["Wins", d.wins], ["Off z", n2(d.offz)], ["Def z", n2(d.defz)],
    ];
    t.replaceChildren(
      make("div", "", nameOf(d.team)),
      ...rows.map(([k, v]) => {
        const row = make("div", "tt-row");
        row.append(document.createTextNode(k));
        const span = make("span", "", String(v));
        row.append(span);
        return row;
      })
    );
    t.hidden = false;
    t.style.opacity = "1";
    const pad = 14;
    const rect = t.getBoundingClientRect();
    let x = evt.clientX + 16, y = evt.clientY + 16;
    if (x + rect.width > window.innerWidth - 8) x = evt.clientX - rect.width - 16;
    if (y + rect.height > window.innerHeight - 8) y = evt.clientY - rect.height - 16;
    t.style.left = `${x}px`;
    t.style.top = `${y}px`;
  }
  function hideTooltip() { if (tooltip) { tooltip.style.opacity = "0"; tooltip.hidden = true; } }
  function attachTooltip(container) {
    container.addEventListener("mousemove", evt => {
      const node = evt.target.closest("[data-team]");
      if (node) showTooltip(node, evt);
      else hideTooltip();
    });
    container.addEventListener("mouseleave", hideTooltip);
  }

  function filtered() {
    return teams.filter(t =>
      state.years.has(Number(t.year)) &&
      Number(t.seed) >= state.seedMin && Number(t.seed) <= state.seedMax &&
      state.clusters.has(String(t.cluster)) &&
      state.results.has(t.result)
    );
  }

  function renderSummary() {
    const pts = filtered();
    const shown = pts.length.toLocaleString();
    const total = teams.length.toLocaleString();
    el("cl-summary").textContent = pts.length
      ? `${shown} of ${total} teams shown · ${new Set(pts.map(t => String(t.cluster))).size} clusters · ${new Set(pts.map(t => Number(t.year))).size} years`
      : "No teams match the current filters.";
  }

  function legendItem(text, background, circle) {
    const item = make("span", "legend-item");
    const sw = make("span", circle ? "swatch circle" : "swatch");
    sw.style.background = background;
    item.append(sw, document.createTextNode(text));
    return item;
  }

  function renderLegend() {
    const wrap = el("cl-legend");
    wrap.replaceChildren();
    const pts = filtered();
    if (state.spot && activeTab === "quad") {
      wrap.append(make("span", "", "2026 spotlight:"));
      wrap.append(legendItem("historical", "#c7ccd4", true));
      wrap.append(legendItem("latest year", "#d9534e", false));
      return;
    }
    if (state.colorBy === "cluster") {
      wrap.append(make("span", "", "Clusters:"));
      const present = [...new Set(pts.map(t => String(t.cluster)))].sort((a, b) => Number(a) - Number(b));
      present.forEach(c => wrap.append(legendItem(`Cluster ${c}`, CLUSTER_COLORS[((Number(c) % CLUSTER_COLORS.length) + CLUSTER_COLORS.length) % CLUSTER_COLORS.length], true)));
    } else if (state.colorBy === "seed") {
      const g = make("span", "legend-gradient");
      g.style.background = "linear-gradient(90deg, #1a9e5c, #f0c419, #d9534e)";
      const item = make("span", "legend-item");
      item.append(g, document.createTextNode(`Seed ${seedMin} (best) → ${seedMax}`));
      wrap.append(item);
    } else if (state.colorBy === "result") {
      wrap.append(make("span", "", "Result:"));
      [...new Set(pts.map(t => t.result))].forEach(r => wrap.append(legendItem(r, resultColors[r] || "#999999", true)));
    } else {
      const g = make("span", "legend-gradient");
      g.style.background = "linear-gradient(90deg, #440154, #3b528b, #21918c, #5ec962, #fde725)";
      const item = make("span", "legend-item");
      item.append(g, document.createTextNode(`${yearMin}–${yearMax}`));
      wrap.append(item);
    }
  }

  function renderQuadrant() {
    buildScatter(el("cl-quad"), {
      points: filtered(),
      xKey: "off_z", yKey: "def_z",
      xTitle: "Offensive Quality (composite z-score) →",
      yTitle: "Defensive Quality (composite z-score) →",
      xFmt: v => n2(v), yFmt: v => n2(v),
      colorBy: state.colorBy,
      quad: true,
      spot: state.spot ? latestYear() : null,
      ariaLabel: "Offense vs defense quadrant",
    });
  }

  function renderUmap() {
    buildScatter(el("cl-umap"), {
      points: filtered(),
      xKey: "x", yKey: "y",
      xTitle: "UMAP 1", yTitle: "UMAP 2",
      xFmt: v => n2(v), yFmt: v => n2(v),
      colorBy: state.colorBy,
      quad: false,
      ariaLabel: "UMAP scatter projection",
    });
  }

  function prettyFeature(feature) {
    return String(feature).replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
  }

  function makeTable(headers, rows) {
    const table = make("table", "odds-table");
    const thead = make("thead");
    const hr = make("tr");
    headers.forEach(h => hr.append(make("th", "", h)));
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = make("tbody");
    rows.forEach(row => {
      const tr = make("tr");
      row.forEach(cell => tr.append(cell));
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    return table;
  }

  function renderProfiles() {
    const pts = filtered();
    const summary = el("cl-profiles-summary");
    summary.replaceChildren();
    const ids = Object.keys(cluster_info).map(Number).sort((a, b) => a - b);
    if (!ids.length) { summary.append(make("p", "cl-empty", "No cluster data available.")); el("cl-cluster-list").replaceChildren(); return; }

    const rows = ids.map(cid => {
      const info = cluster_info[String(cid)] || {};
      return [make("td", "", String(cid)), make("td", "", String(info.size ?? 0)),
        make("td", "", info.avg_seed != null ? n2(info.avg_seed) : "–"),
        make("td", "", info.avg_wins_historical != null ? n2(info.avg_wins_historical) : "–")];
    });
    summary.append(makeTable(["Cluster", "Teams", "Avg Seed", "Avg Wins (hist)"], rows));

    const list = el("cl-cluster-list");
    list.replaceChildren();
    ids.forEach(cid => {
      const info = cluster_info[String(cid)] || {};
      const details = make("details", "cluster-expander");
      const summaryLine = make("summary");
      summaryLine.append(
        make("span", "", `Cluster ${cid}`),
        make("span", "cl-expander-meta", `${info.size ?? 0} teams · avg seed ${info.avg_seed != null ? n2(info.avg_seed) : "–"}`)
      );
      details.appendChild(summaryLine);

      const body = make("div", "exp-body");
      const traitsBlock = make("div", "exp-block");
      traitsBlock.append(make("h4", "", "Top distinguishing traits"));
      traitsBlock.append(make("p", "note", "Mean z-score vs. the field, computed within each year. High = higher than average, Low = lower."));
      const traits = (info.top_traits || []).map(t => {
        const dir = String(t.direction || "").toLowerCase();
        const z = make("td", "", n3(t.mean_z));
        z.style.color = dir === "low" ? "#b8423a" : dir === "high" ? "#217a54" : "#17233a";
        return [make("td", "", prettyFeature(t.feature)), z, make("td", "", dir === "low" ? "Low" : dir === "high" ? "High" : "–")];
      });
      if (traits.length) traitsBlock.append(makeTable(["Feature", "Mean Z-Score", "Direction"], traits));
      else traitsBlock.append(make("p", "note", "No trait data available."));

      const sampleBlock = make("div", "exp-block");
      const clusterPts = pts.filter(t => String(t.cluster) === String(cid)).sort((a, b) => Number(a.seed) - Number(b.seed)).slice(0, 20);
      sampleBlock.append(make("h4", "", "Sample teams"));
      sampleBlock.append(make("p", "note", `${clusterPts.length} team${clusterPts.length === 1 ? "" : "s"} match the current filters (showing up to 20, sorted by seed).`));
      if (clusterPts.length) {
        sampleBlock.append(makeTable(["Team", "Year", "Seed", "Result"], clusterPts.map(t => [
          make("td", "", nameOf(t.team)), make("td", "", String(t.year)), make("td", "", String(t.seed)), make("td", "", t.result),
        ])));
      } else {
        sampleBlock.append(make("p", "note", "No teams in this cluster match the current filters."));
      }

      body.append(traitsBlock, sampleBlock);
      details.appendChild(body);
      list.appendChild(details);
    });
  }

  function refresh() {
    renderSummary();
    renderLegend();
    renderQuadrant();
    renderUmap();
    renderProfiles();
  }

  function buildChipGroup(container, items, getSet, format, onToggle) {
    container.replaceChildren();
    items.forEach(item => {
      const label = make("label", "chip");
      const input = make("input");
      input.type = "checkbox";
      input.checked = getSet().has(item.value);
      input.addEventListener("change", () => onToggle(input.checked, item.value));
      label.appendChild(input);
      label.append(make("span", "", format(item)));
      container.appendChild(label);
    });
  }

  function setupChips() {
    buildChipGroup(el("cl-years"), years.map(y => ({ value: y })), () => state.years, item => String(item.value), (checked, value) => {
      if (checked) state.years.add(value); else state.years.delete(value);
      refresh();
    });
    buildChipGroup(el("cl-clusters"), clusters.map(c => ({ value: String(c) })), () => state.clusters, item => `Cluster ${item.value}`, (checked, value) => {
      if (checked) state.clusters.add(value); else state.clusters.delete(value);
      refresh();
    });
    buildChipGroup(el("cl-results"), results.map(r => ({ value: r })), () => state.results, item => String(item.value), (checked, value) => {
      if (checked) state.results.add(value); else state.results.delete(value);
      refresh();
    });
  }

  function syncSeedInputs() {
    el("cl-seed-min").value = String(state.seedMin);
    el("cl-seed-max").value = String(state.seedMax);
  }

  function setup() {
    el("cl-seed-min").min = String(seedMin); el("cl-seed-min").max = String(seedMax);
    el("cl-seed-max").min = String(seedMin); el("cl-seed-max").max = String(seedMax);
    el("cl-seed-min").addEventListener("change", () => {
      state.seedMin = clamp(toInt(el("cl-seed-min").value) || seedMin, seedMin, state.seedMax);
      el("cl-seed-min").value = String(state.seedMin);
      refresh();
    });
    el("cl-seed-max").addEventListener("change", () => {
      state.seedMax = clamp(toInt(el("cl-seed-max").value) || seedMax, state.seedMin, seedMax);
      el("cl-seed-max").value = String(state.seedMax);
      refresh();
    });
    el("cl-reset").addEventListener("click", () => {
      state.years = new Set(years);
      state.clusters = new Set(clusters.map(c => String(c)));
      state.results = new Set(results);
      state.seedMin = seedMin;
      state.seedMax = seedMax;
      state.colorBy = "cluster";
      state.spot = false;
      el("cl-spotlight").checked = false;
      document.querySelectorAll("#cl-colorby button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.color === "cluster")));
      setupChips();
      syncSeedInputs();
      refresh();
    });
    document.querySelectorAll("#cl-colorby button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.colorBy = btn.dataset.color;
        document.querySelectorAll("#cl-colorby button").forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
        renderLegend();
        renderQuadrant();
        renderUmap();
      });
    });
    el("cl-spotlight").addEventListener("change", () => {
      state.spot = el("cl-spotlight").checked;
      renderQuadrant();
      renderLegend();
    });
    document.querySelectorAll("[data-tab]").forEach(btn => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.tab;
        document.querySelectorAll("[data-tab]").forEach(b => b.setAttribute("aria-current", String(b === btn)));
        document.querySelectorAll(".tab-panel").forEach(p => { p.hidden = p.id !== `cl-panel-${activeTab}`; });
        renderLegend();
      });
    });
    attachTooltip(el("cl-quad"));
    attachTooltip(el("cl-umap"));
  }

  function renderAbout() {
    const m = meta || {};
    const pct = v => (typeof v === "number" && Number.isFinite(v)) ? `${(v * 100).toFixed(1)}%` : "–";
    const list = arr => (Array.isArray(arr) && arr.length) ? arr.join(", ") : "–";
    const featCount = Array.isArray(m.feature_names) ? m.feature_names.length : (typeof m.features_used === "number" ? m.features_used : null);
    const rows = [
      ["Clustering method", m.clustering_method || "KMeans"],
      ["Dimension reduction", m.dim_reduction || "–"],
      ["PCA components", m.pca_components != null ? String(m.pca_components) : "–"],
      ["Variance explained (PCA)", pct(m.pca_variance_explained)],
      ["Silhouette score", m.silhouette_score != null ? Number(m.silhouette_score).toFixed(3) : "–"],
      ["Clusters", m.n_clusters != null ? String(m.n_clusters) : String(clusters.length)],
      ["Team-seasons", teams.length.toLocaleString()],
      ["Years covered", years.length ? `${yearMin}–${yearMax} (${years.length} seasons)` : "–"],
      ["Features used", featCount != null ? `${featCount} season-long stats (z-scored by year)` : (m.features_used != null ? String(m.features_used) : "–")],
      ["Offense composite", list(m.offense_features)],
      ["Defense composite (negated)", list(m.defense_features_negated)],
      ["Defense composite (positive)", list(m.defense_features_positive)],
    ];
    const dl = document.createElement("dl");
    rows.forEach(([term, value]) => {
      const dt = document.createElement("dt");
      dt.textContent = term;
      const dd = document.createElement("dd");
      dd.textContent = value;
      dl.append(dt, dd);
    });
    el("cl-about").replaceChildren(dl);
  }

  function init() {
    el("cl-reset").disabled = true;
    Promise.resolve(MM.loadJson("cluster_all_teams")).then(data => {
      if (!data || !Array.isArray(data.teams) || !data.teams.length) throw new Error("No clustering data available");
      meta = data.metadata || {};
      cluster_info = data.cluster_info || {};
      teams = data.teams;
      resultColors = meta.result_colors || {};
      years = [...new Set(teams.map(t => Number(t.year)).filter(n => Number.isFinite(n)))].sort((a, b) => a - b);
      clusters = [...new Set(teams.map(t => Number(t.cluster)))].filter(n => Number.isFinite(n)).sort((a, b) => a - b);
      results = (meta.result_labels || []).filter(r => teams.some(t => t.result === r));
      if (!results.length) results = [...new Set(teams.map(t => t.result))];
      seedMin = Math.min(...teams.map(t => Number(t.seed)));
      seedMax = Math.max(...teams.map(t => Number(t.seed)));
      yearMin = Math.min(...years);
      yearMax = Math.max(...years);
      state.years = new Set(years);
      state.clusters = new Set(clusters.map(c => String(c)));
      state.results = new Set(results);
      state.seedMin = seedMin;
      state.seedMax = seedMax;

      setupChips();
      syncSeedInputs();
      setup();
      el("cl-card").replaceChildren(
        make("div", "progress-label", "CLUSTER DATA"),
        make("p", "top-pick-name", `${meta.n_clusters || clusters.length} clusters`),
        make("p", "card-copy", `${teams.length.toLocaleString()} team-seasons · ${yearMin}–${yearMax}`)
      );
      renderAbout();
      refresh();
      el("cl-reset").disabled = false;
      document.querySelector('[data-tab="quad"]').setAttribute("aria-current", "true");
      document.querySelectorAll(".tab-panel").forEach(p => { p.hidden = p.id !== "cl-panel-quad"; });
    }).catch(error => {
      el("cl-summary").textContent = "Cluster data is unavailable.";
      el("cl-status").textContent = `Could not load cluster data: ${error.message}`;
    });
  }

  init();
})();