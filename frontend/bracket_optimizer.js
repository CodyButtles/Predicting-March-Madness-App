(() => {
  "use strict";

  const REGIONS = ["UL", "UR", "LL", "LR"];
  const PAIRINGS = [[1, 16], [8, 9], [5, 12], [4, 13], [6, 11], [3, 14], [7, 10], [2, 15]];
  const ROUNDS = [
    { label: "Round of 64", size: 32, points: 10 },
    { label: "Round of 32", size: 16, points: 20 },
    { label: "Sweet 16", size: 8, points: 40 },
    { label: "Elite 8", size: 4, points: 80 },
    { label: "Final Four", size: 2, points: 160 },
    { label: "Champion", size: 1, points: 320 },
  ];
  const WEIGHTS = ROUNDS.flatMap(round => new Array(round.size).fill(round.points));
  const el = id => document.getElementById(id);
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const score = value => Number(value).toFixed(2);
  const yieldToBrowser = () => new Promise(resolve => setTimeout(resolve, 0));

  let field;
  let probs;
  let plan;
  let precomputed = [];
  let preSettings = {};
  let livePool = null;
  let displayed = [];
  let selected = 0;
  let running = false;

  function probability(first, second) {
    const direct = probs[first]?.[second];
    const reverse = probs[second]?.[first];
    if (typeof direct === "number") return direct;
    if (typeof reverse === "number") return 1 - reverse;
    return 0.5;
  }

  function adjustedProbability(first, second, leverage) {
    const p = clamp(probability(first, second), 0.000001, 0.999999);
    const gap = ((plan.seeds[first] || 16) - (plan.seeds[second] || 16)) / 15;
    const logit = (Math.log(p / (1 - p)) + 1.25 * leverage * gap) / (0.70 + 0.80 * leverage);
    return 1 / (1 + Math.exp(-logit));
  }

  function makePlan(bracketField) {
    const teams = Object.values(bracketField).flat().map(entry => entry.team).sort();
    const seeds = {};
    Object.values(bracketField).flat().forEach(entry => { seeds[entry.team] = Number(entry.seed); });
    return { teams, index: new Map(teams.map((team, i) => [team, i])), seeds };
  }

  // Small deterministic PRNG. Exact candidates differ from Python's RNG, but the algorithm is the same.
  function randomGenerator(seed) {
    let value = seed >>> 0;
    return () => {
      value += 0x6D2B79F5;
      let t = value;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function simulateCandidate(leverage, rng) {
    const rounds = [[], [], [], []];
    const champs = {};
    const choose = (first, second) => rng() < adjustedProbability(first, second, leverage) ? first : second;
    REGIONS.forEach(region => {
      const bySeed = new Map(field[region].map(entry => [Number(entry.seed), entry.team]));
      const r64 = PAIRINGS.map(([a, b]) => choose(bySeed.get(a), bySeed.get(b)));
      const r32 = Array.from({ length: 4 }, (_, i) => choose(r64[i * 2], r64[i * 2 + 1]));
      const s16 = Array.from({ length: 2 }, (_, i) => choose(r32[i * 2], r32[i * 2 + 1]));
      const e8 = choose(s16[0], s16[1]);
      champs[region] = e8;
      rounds[0].push(...r64);
      rounds[1].push(...r32);
      rounds[2].push(...s16);
      rounds[3].push(e8);
    });
    const semi1 = choose(champs.UL, champs.LL);
    const semi2 = choose(champs.UR, champs.LR);
    const champion = choose(semi1, semi2);
    const winners = [...rounds.flat(), semi1, semi2, champion];
    return { winners, picks: winners.map(team => plan.index.get(team)), champion };
  }

  function evaluateCandidate(picks, winners) {
    let sum = 0;
    let sumSquares = 0;
    const nSims = winners.length / 63;
    for (let sim = 0; sim < nSims; sim++) {
      let total = 0;
      const offset = sim * 63;
      for (let game = 0; game < 63; game++) {
        if (winners[offset + game] === picks[game]) total += WEIGHTS[game];
      }
      sum += total;
      sumSquares += total * total;
    }
    const expected = sum / nSims;
    return { expected_score: expected, std_score: Math.sqrt(Math.max(0, sumSquares / nSims - expected * expected)) };
  }

  function selectDiverse(results) {
    const k = Math.min(25, results.length);
    const mode = el("opt-mode").value;
    if (mode === "none") return results.slice(0, k);
    const picked = [];
    if (mode === "cap") {
      const cap = clamp(Math.round(Number(el("opt-cap").value) || 5), 1, 25);
      const counts = {};
      for (const result of results) {
        const champ = result.champ || result.champion;
        if ((counts[champ] || 0) >= cap) continue;
        counts[champ] = (counts[champ] || 0) + 1;
        picked.push(result);
        if (picked.length >= k) break;
      }
      return picked;
    }
    const topChamps = clamp(Math.round(Number(el("opt-top-champs").value) || 10), 1, 25);
    const perChamp = clamp(Math.round(Number(el("opt-per-champ").value) || 3), 1, 25);
    const champions = [];
    results.forEach(result => {
      const champ = result.champ || result.champion;
      if (!champions.includes(champ)) champions.push(champ);
    });
    const allowed = new Set(champions.slice(0, topChamps));
    const counts = {};
    for (const result of results) {
      const champ = result.champ || result.champion;
      if (!allowed.has(champ) || (counts[champ] || 0) >= perChamp) continue;
      counts[champ] = (counts[champ] || 0) + 1;
      picked.push(result);
      if (picked.length >= k) break;
    }
    return picked;
  }

  function currentPool() {
    return livePool || precomputed;
  }

  function normalize(record) {
    return {
      expected_score: Number(record.expected_score),
      std_score: Number(record.std_score),
      champ: record.champ || record.champion,
      picks_idx: (record.picks_idx || record.picks).map(Number),
    };
  }

  function renderTable() {
    const head = make("thead");
    const header = make("tr");
    ["Rank", "Expected score", "Volatility", "Champion pick"].forEach((label, i) => {
      const th = make("th", i === 3 ? "col-team" : "col-num", label);
      th.scope = "col";
      header.appendChild(th);
    });
    head.appendChild(header);
    const body = make("tbody");
    displayed.forEach((result, i) => {
      const row = make("tr", i === selected ? "is-selected" : "");
      const rank = make("td", "col-num");
      const button = make("button", "opt-rank", String(i + 1));
      button.type = "button";
      button.setAttribute("aria-label", `Show bracket ranked ${i + 1}`);
      button.addEventListener("click", event => { event.stopPropagation(); selected = i; renderResults(); });
      rank.appendChild(button);
      row.append(rank, make("td", "col-num", score(result.expected_score)), make("td", "col-num", score(result.std_score)), make("td", "col-team opt-champ", MM.nameOf(result.champ)));
      row.addEventListener("click", () => { selected = i; renderResults(); });
      body.appendChild(row);
    });
    if (!displayed.length) {
      const row = make("tr");
      const cell = make("td", "empty-row", "No brackets match these diversity settings.");
      cell.colSpan = 4;
      row.appendChild(cell);
      body.appendChild(row);
    }
    el("opt-table").replaceChildren(head, body);
  }

  function renderSummary() {
    const box = el("opt-summary");
    if (!displayed.length) { box.replaceChildren(); return; }
    const chosen = displayed[selected];
    const champions = new Set(displayed.map(result => result.champ));
    box.append(make("p", "eyebrow dark-eyebrow", "SELECTED BRACKET"),
      make("h3", "", `#${selected + 1} · ${MM.nameOf(chosen.champ)}`),
      make("p", "opt-big-score", score(chosen.expected_score)),
      make("p", "panel-note", "Expected ESPN points"),
      make("dl", "gx-facts"));
    const facts = box.lastChild;
    [["Volatility", `± ${score(chosen.std_score)}`], ["Champions shown", String(champions.size)], ["Results shown", `${displayed.length} of ${currentPool().length}`]].forEach(([label, value]) => {
      const row = make("div");
      row.append(make("dt", "", label), make("dd", "", value));
      facts.appendChild(row);
    });
  }

  function renderDetails() {
    const target = el("opt-details");
    if (!displayed.length) { target.replaceChildren(); return; }
    const picks = displayed[selected].picks_idx.map(index => plan.teams[index]);
    let start = 0;
    const cards = ROUNDS.map(round => {
      const winners = picks.slice(start, start + round.size);
      start += round.size;
      const card = make("article", `panel opt-round${round.label === "Champion" ? " opt-champion-card" : ""}`);
      const heading = make("div", "opt-round-head");
      heading.append(make("h3", "", round.label), make("span", "", `${round.points} PTS EACH`));
      const list = make("div", "opt-picks");
      winners.forEach(team => {
        const chip = make("span", "opt-pick");
        chip.append(make("span", "seed-pill", String(plan.seeds[team])), make("span", "", MM.nameOf(team)));
        list.appendChild(chip);
      });
      card.append(heading, list);
      return card;
    });
    target.replaceChildren(...cards);
  }

  function renderResults() {
    displayed = selectDiverse(currentPool()).map(normalize);
    selected = clamp(selected, 0, Math.max(0, displayed.length - 1));
    el("opt-summary").replaceChildren();
    renderTable();
    renderSummary();
    renderDetails();
  }

  function syncDiversityControls() {
    const mode = el("opt-mode").value;
    el("opt-cap-field").hidden = mode !== "cap";
    el("opt-top-field").hidden = mode !== "top_champs";
    el("opt-per-field").hidden = mode !== "top_champs";
  }

  function showPrecomputed() {
    livePool = null;
    selected = 0;
    el("opt-precomputed").hidden = true;
    el("optimizer-source").textContent = `Precomputed: ${preSettings.n_candidates?.toLocaleString() || "20,000"} candidates, ${preSettings.n_sims?.toLocaleString() || "5,000"} simulations, leverage ${preSettings.leverage ?? 0.25}, seed ${preSettings.seed ?? 7}.`;
    renderResults();
  }

  async function runOptimizer() {
    if (running) return;
    const candidates = Math.round(Number(el("opt-candidates").value));
    const leverage = Number(el("opt-leverage").value);
    const seed = Math.round(Number(el("opt-seed").value));
    if (!Number.isInteger(candidates) || candidates < 50 || candidates > 2000) {
      el("opt-status").textContent = "Candidate brackets must be between 50 and 2,000.";
      return;
    }
    if (!Number.isInteger(seed) || seed < 0 || seed > 10000000) {
      el("opt-status").textContent = "Random seed must be between 0 and 10,000,000.";
      return;
    }
    running = true;
    el("opt-run").disabled = true;
    el("opt-status").textContent = "";
    el("opt-progress").hidden = false;
    try {
      el("opt-progress-text").textContent = "Loading 5,000 simulated tournament outcomes…";
      const payload = await MM.loadJson("optimizer_sims");
      if (payload.teams.join("|") !== plan.teams.join("|")) throw new Error("Simulation team list does not match the bracket field");
      const winners = new Int16Array(payload.winners.flat());
      if (winners.length !== payload.n_sims * 63) throw new Error("Invalid simulation data");
      const rng = randomGenerator(seed);
      const results = [];
      for (let i = 0; i < candidates; i++) {
        const candidate = simulateCandidate(leverage, rng);
        const evaluation = evaluateCandidate(candidate.picks, winners);
        results.push({ ...evaluation, champ: candidate.champion, picks_idx: candidate.picks });
        if ((i + 1) % 5 === 0 || i + 1 === candidates) {
          el("opt-progress-text").textContent = `Evaluated ${i + 1} of ${candidates} candidate brackets`;
          el("opt-progress-bar").style.width = `${(i + 1) / candidates * 100}%`;
          await yieldToBrowser();
        }
      }
      results.sort((a, b) => b.expected_score - a.expected_score || a.std_score - b.std_score);
      livePool = results;
      selected = 0;
      el("opt-precomputed").hidden = false;
      el("optimizer-source").textContent = `Live results: ${candidates.toLocaleString()} candidates, 5,000 scoring simulations, leverage ${leverage.toFixed(2)}, seed ${seed}.`;
      renderResults();
    } catch (error) {
      el("opt-status").textContent = `The optimizer could not run: ${error.message}`;
    } finally {
      running = false;
      el("opt-run").disabled = false;
      el("opt-progress").hidden = true;
      el("opt-progress-bar").style.width = "0";
    }
  }

  function setup() {
    el("opt-leverage").addEventListener("input", () => { el("opt-leverage-value").textContent = Number(el("opt-leverage").value).toFixed(2); });
    ["opt-mode", "opt-cap", "opt-top-champs", "opt-per-champ"].forEach(id => {
      el(id).addEventListener("change", () => { syncDiversityControls(); selected = 0; renderResults(); });
    });
    el("opt-run").addEventListener("click", runOptimizer);
    el("opt-precomputed").addEventListener("click", showPrecomputed);
    syncDiversityControls();
  }

  async function init() {
    el("opt-run").disabled = true;
    try {
      const [bracketField, matchup, top25] = await Promise.all([
        MM.loadJson("bracket_field"), MM.loadJson("matchup_probabilities"), MM.loadJson("optimizer_top25"),
      ]);
      field = bracketField;
      probs = matchup;
      plan = makePlan(field);
      if (top25.teams.join("|") !== plan.teams.join("|")) throw new Error("Precomputed brackets use a different team list");
      precomputed = (top25.brackets || []).map(normalize);
      if (!precomputed.length) throw new Error("No precomputed brackets found");
      preSettings = top25.settings || {};
      setup();
      showPrecomputed();
      el("opt-run").disabled = false;
    } catch (error) {
      el("optimizer-source").textContent = "Optimizer data is unavailable.";
      el("opt-status").textContent = `Could not load the ${MM.YEAR} optimizer data: ${error.message}`;
    }
  }

  init();
})();
