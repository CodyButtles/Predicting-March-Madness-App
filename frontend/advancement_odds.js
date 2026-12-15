(() => {
  "use strict";

  const REGIONS = [
    { key: "UL", label: "Upper left" },
    { key: "UR", label: "Upper right" },
    { key: "LL", label: "Lower left" },
    { key: "LR", label: "Lower right" },
  ];
  const ROUNDS = [
    { key: "R32", label: "Round of 32", short: "Round of 32" },
    { key: "S16", label: "Sweet 16", short: "Sweet 16" },
    { key: "E8", label: "Elite 8", short: "Elite 8" },
    { key: "F4", label: "Final Four", short: "Final Four" },
    { key: "Final", label: "Championship game", short: "Title game" },
    { key: "Champ", label: "Champion", short: "Champion" },
  ];
  const el = id => document.getElementById(id);
  const state = { search: "", regions: new Set(REGIONS.map(r => r.key)), seedMin: 1, seedMax: 16, minRound: "", minPct: 0, sortKey: "Champ", sortDir: -1 };
  let teams = [];
  let rounds = ROUNDS;

  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  const fmt = value => (value > 0 ? `${value.toFixed(1)}%` : "");
  const regionLabel = key => REGIONS.find(r => r.key === key).label;

  function buildTeams(field, adv) {
    const list = [];
    for (const region of REGIONS) {
      const entries = field[region.key];
      if (!Array.isArray(entries)) throw new Error(`Missing region ${region.label}`);
      for (const entry of entries) {
        const odds = adv[entry.team] || {};
        const row = { slug: entry.team, name: MM.nameOf(entry.team), seed: Number(entry.seed), region: region.key };
        ROUNDS.forEach(round => { row[round.key] = Number.isFinite(odds[round.key]) ? odds[round.key] : 0; });
        list.push(row);
      }
    }
    return list;
  }

  function visibleTeams() {
    const search = state.search.trim().toLowerCase();
    return teams.filter(team =>
      state.regions.has(team.region) &&
      team.seed >= state.seedMin && team.seed <= state.seedMax &&
      (!search || team.name.toLowerCase().includes(search)) &&
      (!state.minRound || team[state.minRound] >= state.minPct));
  }

  function sorted(list) {
    const key = state.sortKey;
    const value = team => (key === "region" ? regionLabel(team.region) : team[key]);
    return [...list].sort((a, b) => {
      const x = value(a);
      const y = value(b);
      const result = typeof x === "string" ? x.localeCompare(y) : x - y;
      return result ? result * state.sortDir : a.seed - b.seed || a.name.localeCompare(b.name);
    });
  }

  function renderTable(list) {
    const table = el("odds-table");
    const columns = [
      { key: "name", label: "Team", cls: "col-team" },
      { key: "seed", label: "Seed", cls: "col-num" },
      { key: "region", label: "Region", cls: "col-region" },
      ...rounds.map(round => ({ key: round.key, label: round.short, cls: "col-pct" })),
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
        const text = column.key === "name" || column.key === "region" || column.key === "seed";
        state.sortDir = state.sortKey === column.key ? -state.sortDir : (text ? 1 : -1);
        state.sortKey = column.key;
        render();
        focusSortButton(column.key);
      });
      th.appendChild(button);
      headRow.appendChild(th);
    });
    head.appendChild(headRow);

    const body = make("tbody");
    const topChamp = Math.max(...teams.map(team => team.Champ), 1);
    sorted(list).forEach(team => {
      const row = make("tr");
      const nameCell = make("td", "col-team");
      nameCell.append(make("span", "seed-pill", String(team.seed)), make("span", "team-label", team.name));
      row.append(nameCell, make("td", "col-num", String(team.seed)), make("td", "col-region", regionLabel(team.region)));
      rounds.forEach(round => {
        const value = team[round.key];
        const cell = make("td", "col-pct");
        const scale = round.key === "Champ" ? topChamp : 100;
        cell.style.setProperty("--w", `${Math.min(100, value / scale * 100)}%`);
        cell.dataset.round = round.key;
        cell.append(make("span", "pct-bar"), make("span", "pct-text", fmt(value) || "–"));
        row.appendChild(cell);
      });
      body.appendChild(row);
    });
    if (!list.length) {
      const row = make("tr");
      const cell = make("td", "empty-row", "No teams match these filters.");
      cell.colSpan = columns.length;
      row.appendChild(cell);
      body.appendChild(row);
    }
    table.replaceChildren(head, body);
  }

  function focusSortButton(key) {
    const labels = { name: "Team", seed: "Seed", region: "Region" };
    const label = labels[key] || rounds.find(round => round.key === key).short;
    const button = Array.from(el("odds-table").querySelectorAll(".sort-button")).find(item => item.firstChild.textContent === label);
    if (button) button.focus();
  }

  function barRow(label, sub, value, scale, extra) {
    const row = make("div", "bar-row");
    row.title = `${label}: ${value.toFixed(1)}%`;
    const labels = make("div", "bar-label");
    labels.append(make("span", "seed-pill", sub), make("span", "bar-name", label));
    const track = make("div", "bar-track");
    const fill = make("span", "bar-fill");
    fill.style.width = `${Math.min(100, scale > 0 ? value / scale * 100 : 0)}%`;
    track.appendChild(fill);
    row.append(labels, track, make("span", "bar-value", extra || `${value.toFixed(1)}%`));
    return row;
  }

  function renderPanels(list) {
    const champs = [...list].sort((a, b) => b.Champ - a.Champ || a.seed - b.seed).slice(0, 15).filter(team => team.Champ > 0);
    el("champ-note").textContent = `Top ${champs.length || 0} teams in the current view by chance to win it all.`;
    const champBars = el("champ-bars");
    champBars.replaceChildren(...(champs.length
      ? champs.map(team => barRow(team.name, String(team.seed), team.Champ, champs[0].Champ))
      : [make("p", "panel-empty", "No teams with championship odds in this view.")]));

    const regionTotals = REGIONS.map(region => ({
      region,
      total: list.filter(team => team.region === region.key).reduce((sum, team) => sum + team.F4, 0),
    })).sort((a, b) => b.total - a.total);
    el("region-note").textContent = "Total Final Four chance of teams shown. A full region adds up to about 100%, since one team advances from each.";
    el("region-bars").replaceChildren(...regionTotals.map(item =>
      barRow(item.region.label, item.region.key, item.total, 100, `${item.total.toFixed(1)}%`)));

    const upsets = teams.filter(team => team.seed >= 9).sort((a, b) => b.Champ - a.Champ).slice(0, 10);
    const max = upsets.length ? upsets[0].Champ : 0;
    el("upset-list").replaceChildren(...upsets.map(team =>
      barRow(`${team.name} · ${regionLabel(team.region)}`, String(team.seed), team.Champ, max,
        `${team.Champ.toFixed(1)}% · F4 ${team.F4.toFixed(1)}%`)));
  }

  function renderFavorites() {
    const top = [...teams].sort((a, b) => b.Champ - a.Champ).slice(0, 3);
    const list = el("odds-favorites").querySelector(".favorites-list");
    list.replaceChildren(...top.map(team => {
      const item = make("li");
      item.append(make("span", "seed-pill", String(team.seed)), make("span", "fav-name", team.name), make("span", "fav-pct", `${team.Champ.toFixed(1)}%`));
      return item;
    }));
  }

  function render() {
    const list = visibleTeams();
    el("odds-summary").textContent =
      `Showing ${list.length} of ${teams.length} teams across ${new Set(list.map(team => team.region)).size} region(s).`;
    renderTable(list);
    renderPanels(list);
  }

  function syncControls() {
    el("odds-min-pct").disabled = !state.minRound;
    el("odds-min-value").textContent = `${state.minPct}%`;
    document.querySelectorAll("#odds-regions .chip").forEach(chip => {
      chip.setAttribute("aria-pressed", String(state.regions.has(chip.dataset.region)));
    });
  }

  function setup() {
    const regionBox = el("odds-regions");
    REGIONS.forEach(region => {
      const chip = make("button", "chip", region.label);
      chip.type = "button";
      chip.dataset.region = region.key;
      chip.addEventListener("click", () => {
        if (state.regions.has(region.key)) state.regions.delete(region.key);
        else state.regions.add(region.key);
        syncControls();
        render();
      });
      regionBox.appendChild(chip);
    });

    ["odds-seed-min", "odds-seed-max"].forEach((id, i) => {
      const select = el(id);
      for (let seed = 1; seed <= 16; seed++) select.appendChild(new Option(String(seed), String(seed)));
      select.value = i === 0 ? "1" : "16";
      select.addEventListener("change", () => {
        state.seedMin = Number(el("odds-seed-min").value);
        state.seedMax = Number(el("odds-seed-max").value);
        // Keep the range valid by moving the other end when they cross.
        if (state.seedMin > state.seedMax) {
          if (id === "odds-seed-min") state.seedMax = state.seedMin; else state.seedMin = state.seedMax;
          el("odds-seed-min").value = String(state.seedMin);
          el("odds-seed-max").value = String(state.seedMax);
        }
        render();
      });
    });

    const roundSelect = el("odds-min-round");
    roundSelect.appendChild(new Option("(no minimum)", ""));
    ROUNDS.forEach(round => roundSelect.appendChild(new Option(round.label, round.key)));
    roundSelect.addEventListener("change", () => { state.minRound = roundSelect.value; syncControls(); render(); });
    el("odds-min-pct").addEventListener("input", event => { state.minPct = Number(event.target.value); syncControls(); render(); });
    el("odds-search").addEventListener("input", event => { state.search = event.target.value; render(); });

    el("odds-clear").addEventListener("click", () => {
      Object.assign(state, { search: "", regions: new Set(REGIONS.map(r => r.key)), seedMin: 1, seedMax: 16, minRound: "", minPct: 0 });
      el("odds-search").value = "";
      el("odds-seed-min").value = "1";
      el("odds-seed-max").value = "16";
      el("odds-min-round").value = "";
      el("odds-min-pct").value = "0";
      syncControls();
      render();
    });
    syncControls();
  }

  async function init() {
    el("odds-clear").disabled = true;
    try {
      const [field, adv] = await Promise.all([MM.loadJson("bracket_field"), MM.loadJson("advancement_probs")]);
      if (!field || !adv || typeof adv !== "object") throw new Error("Invalid advancement data");
      teams = buildTeams(field, adv);
      // Show only the round columns that exist in the exported data.
      const present = new Set(Object.values(adv).flatMap(odds => Object.keys(odds)));
      rounds = ROUNDS.filter(round => present.has(round.key));
      if (!rounds.length) throw new Error("No round odds found");
      setup();
      renderFavorites();
      render();
      el("odds-clear").disabled = false;
    } catch (error) {
      el("odds-summary").textContent = "Advancement odds are unavailable.";
      el("odds-status").textContent = `Could not load the ${MM.YEAR} advancement odds: ${error.message}`;
      el("odds-table").replaceChildren();
    }
  }

  init();
})();
