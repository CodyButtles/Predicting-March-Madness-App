(() => {
  "use strict";

  const YEAR = 2026;
  const REGIONS = [
    { key: "UL", label: "Upper left" },
    { key: "UR", label: "Upper right" },
    { key: "LL", label: "Lower left" },
    { key: "LR", label: "Lower right" },
  ];
  const PAIRINGS = [[1, 16], [8, 9], [5, 12], [4, 13], [6, 11], [3, 14], [7, 10], [2, 15]];
  const ROUND_NAMES = ["Round of 64", "Round of 32", "Sweet 16", "Elite 8"];
  const STORAGE_KEY = `static_bracket_${YEAR}_v1`;
  const bracket = document.getElementById("bracket");
  const tabs = document.getElementById("region-tabs");
  const status = document.getElementById("status");
  const insight = document.getElementById("team-insight");
  const OVERVIEW = "overview";
  const FINALS = "finals";
  const ZOOM_ORIGIN = { UL: "0% 0%", UR: "100% 0%", LL: "0% 100%", LR: "100% 100%" };
  let selected = window.matchMedia("(max-width: 700px)").matches ? "UL" : OVERVIEW;
  let lastRegion = "UL";
  let transition = null;
  let data;
  let picks = {};
  let games = {};

  function showStatus(message) {
    status.textContent = message;
  }

  function nameOf(team) {
    return team.split("/").filter(Boolean).pop().split("-")
      .map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
  }

  function probability(team, opponent) {
    if (!team || !opponent) return null;
    const direct = data.matchup[team]?.[opponent];
    const reverse = data.matchup[opponent]?.[team];
    if (typeof direct === "number" && direct >= 0 && direct <= 1) return direct;
    if (typeof reverse === "number" && reverse >= 0 && reverse <= 1) return 1 - reverse;
    return null;
  }

  function validPick(key, participants) {
    if (!participants.some(team => team && team.team === picks[key])) delete picks[key];
    return participants.find(team => team && team.team === picks[key]) || null;
  }

  function buildGames() {
    games = {};
    for (const region of REGIONS) {
      const bySeed = new Map(data.field[region.key].map(team => [team.seed, team]));
      let round = PAIRINGS.map(pair => pair.map(seed => bySeed.get(seed)));
      for (let r = 0; r < ROUND_NAMES.length; r++) {
        const winners = round.map((teams, i) => {
          const key = `${region.key}-${r}-${i}`;
          games[key] = { teams, winner: validPick(key, teams) };
          return games[key].winner;
        });
        if (r < ROUND_NAMES.length - 1) {
          round = Array.from({ length: winners.length / 2 }, (_, i) => winners.slice(i * 2, i * 2 + 2));
        }
      }
    }

    const semiTeams = [
      [games["UL-3-0"].winner, games["LL-3-0"].winner],
      [games["UR-3-0"].winner, games["LR-3-0"].winner],
    ];
    semiTeams.forEach((teams, i) => {
      const key = `semi-${i}`;
      games[key] = { teams, winner: validPick(key, teams) };
    });
    const finalists = [games["semi-0"].winner, games["semi-1"].winner];
    games.final = { teams: finalists, winner: validPick("final", finalists) };
  }

  function save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(picks));
    } catch (error) {
      showStatus("Your browser could not save picks. They may be lost when you leave this page.");
    }
  }

  function restore() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Invalid saved picks");
        picks = parsed;
      }
    } catch (error) {
      picks = {};
      showStatus("Saved picks could not be loaded. Start a new bracket; saving may be unavailable in this browser.");
    }
  }

  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function teamDetails(team, opponent, p) {
    const lines = [nameOf(team.team)];
    if (p !== null) {
      lines.push(`Win vs ${nameOf(opponent.team)}: ${(p * 100).toFixed(1)}%`);
      lines.push(`Confidence: ${(Math.abs(p - 0.5) * 200).toFixed(0)}%`);
    } else {
      lines.push("Matchup probability unavailable");
    }
    const odds = data.adv[team.team];
    if (odds) {
      [["R32", "Round of 32"], ["S16", "Sweet 16"], ["E8", "Elite 8"],
        ["F4", "Final Four"], ["Final", "Final"], ["Champ", "Champion"]].forEach(([key, label]) => {
        if (typeof odds[key] === "number") lines.push(`${label}: ${odds[key].toFixed(1)}%`);
      });
    }
    return lines.join("\n");
  }

  function renderGame(key) {
    const game = games[key];
    const element = make("div", "game");
    game.teams.forEach((team, i) => {
      if (!team) {
        const empty = make("div", "team empty", "Awaiting pick");
        element.appendChild(empty);
        return;
      }
      const opponent = game.teams[1 - i];
      const p = probability(team.team, opponent?.team);
      const button = make("button", `team${game.winner?.team === team.team ? " picked" : ""}`);
      button.type = "button";
      button.dataset.game = key;
      button.dataset.team = team.team;
      button.setAttribute("aria-pressed", String(game.winner?.team === team.team));
      button.setAttribute("aria-label", `Pick ${nameOf(team.team)}. ${teamDetails(team, opponent, p).replace(/\n/g, ". ")}`);
      button.title = teamDetails(team, opponent, p);
      button.append(make("span", "seed", String(team.seed)), make("span", "team-name", nameOf(team.team)),
        make("span", "prob", p === null ? "—" : `${(p * 100).toFixed(0)}%`));
      button.addEventListener("click", () => {
        insight.textContent = teamDetails(team, opponent, p);
        picks[key] = team.team;
        buildGames();
        save();
        render();
        const selectedButton = Array.from(bracket.querySelectorAll("button.team"))
          .find(item => item.dataset.game === key && item.dataset.team === team.team);
        if (selectedButton) selectedButton.focus();
      });
      element.appendChild(button);
    });
    return element;
  }

  function renderRound(label, keys, caption) {
    const round = make("section", "round");
    const heading = make("div", "round-heading", label);
    heading.appendChild(make("span", "", caption));
    const list = make("div", "round-games");
    keys.forEach(key => list.appendChild(renderGame(key)));
    round.append(heading, list);
    return round;
  }

  function go(view, kind = null) {
    if (REGIONS.some(region => region.key === selected)) lastRegion = selected;
    selected = view;
    transition = kind;
    render();
    tabs.querySelector('[aria-current="page"]').focus();
  }

  function regionPickCount(key) {
    return Object.keys(games).filter(id => id.startsWith(`${key}-`) && games[id].winner).length;
  }

  function renderCompactGame(key) {
    const game = games[key];
    const element = make("div", "cgame");
    game.teams.forEach(team => {
      const won = team && game.winner?.team === team.team;
      const row = make("div", `crow${won ? " won" : ""}${team ? "" : " empty"}`);
      row.title = team ? nameOf(team.team) : "";
      row.append(make("span", "cseed", team ? String(team.seed) : ""), make("span", "cname", team ? nameOf(team.team) : ""));
      element.appendChild(row);
    });
    return element;
  }

  function renderOverviewRegion(region) {
    const topSeed = data.field[region.key].find(team => team.seed === 1);
    const picked = regionPickCount(region.key);
    const element = make("div", `ov-region${region.key === "UR" || region.key === "LR" ? " ov-right" : ""}`);
    element.tabIndex = 0;
    element.setAttribute("role", "button");
    element.setAttribute("aria-label",
      `${region.label} region, led by number 1 seed ${nameOf(topSeed.team)}. ${picked} of 15 picks made. Zoom in to make picks.`);

    const head = make("div", "ov-head");
    head.append(make("span", "ov-title", region.label), make("span", "ov-sub", `#1 ${nameOf(topSeed.team)} · ${picked}/15`));
    const cols = make("div", "ov-cols");
    ROUND_NAMES.forEach((label, r) => {
      const col = make("div", "ov-col");
      for (let i = 0; i < 8 / (2 ** r); i++) col.appendChild(renderCompactGame(`${region.key}-${r}-${i}`));
      cols.appendChild(col);
    });
    element.append(head, cols, make("span", "ov-zoom", "Click to zoom in ⤢"));
    element.addEventListener("click", () => go(region.key, "in"));
    element.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        go(region.key, "in");
      }
    });
    return element;
  }

  function renderOverview() {
    const stage = make("div", "ov-stage");
    if (transition === "out") {
      stage.classList.add("zoom-out");
      stage.style.transformOrigin = ZOOM_ORIGIN[lastRegion];
    }
    const board = make("div", "ov-board");
    const side = keys => {
      const column = make("div", "ov-side");
      keys.forEach(key => column.appendChild(renderOverviewRegion(REGIONS.find(region => region.key === key))));
      return column;
    };

    const center = make("div", "ov-center");
    const champion = make("div", "ov-champion");
    champion.append(make("span", "", "YOUR CHAMPION"),
      make("strong", "", games.final.winner ? nameOf(games.final.winner.team) : "To be determined"));
    const slot = (label, key) => {
      const wrap = make("div", "ov-slot");
      wrap.append(make("div", "ov-label", label), renderGame(key));
      return wrap;
    };
    center.append(make("div", "ov-label ov-final-title", "FINAL FOUR"), champion,
      slot("Semifinal", "semi-0"), slot("Championship", "final"), slot("Semifinal", "semi-1"));

    board.append(side(["UL", "LL"]), center, side(["UR", "LR"]));
    stage.appendChild(board);
    return stage;
  }

  function fitOverview() {
    const stage = bracket.querySelector(".ov-stage");
    const board = stage && stage.firstElementChild;
    if (!board) return;
    board.style.transform = "none";
    board.style.width = "max-content";
    const naturalW = board.offsetWidth;
    const naturalH = board.offsetHeight;
    const byHeight = Math.max(0.55, (window.innerHeight - 185) / naturalH);
    const scale = Math.min(1.35, stage.clientWidth / naturalW, byHeight);
    // Let the board grow sideways to fill any width the height limit leaves unused.
    board.style.width = `${Math.max(naturalW, stage.clientWidth / scale)}px`;
    board.style.transform = `scale(${scale})`;
    stage.style.height = `${Math.ceil(board.offsetHeight * scale)}px`;
  }

  function render() {
    tabs.replaceChildren();
    [{ key: OVERVIEW, label: "Full bracket" }, ...REGIONS, { key: FINALS, label: "Final Four" }].forEach(view => {
      const button = make("button", "tab", view.label);
      button.type = "button";
      if (selected === view.key) button.setAttribute("aria-current", "page");
      button.addEventListener("click", () => {
        if (view.key !== selected) go(view.key, view.key === OVERVIEW ? "out" : selected === OVERVIEW ? "in" : null);
      });
      tabs.appendChild(button);
    });

    insight.hidden = selected === OVERVIEW;
    bracket.replaceChildren();
    if (selected === OVERVIEW) {
      bracket.appendChild(renderOverview());
      fitOverview();
      finishRender();
      return;
    }

    const bar = make("div", "view-bar");
    const back = make("button", "back-button", "← Full bracket");
    back.type = "button";
    back.addEventListener("click", () => go(OVERVIEW, "out"));
    const region = REGIONS.find(item => item.key === selected);
    bar.append(back, make("span", "view-title", region ? `${region.label} region` : "Final Four"));
    bracket.appendChild(bar);

    const rounds = make("div", "rounds");
    if (transition === "in" && region) {
      rounds.classList.add("zoom-in");
      rounds.style.transformOrigin = ZOOM_ORIGIN[region.key];
    }
    if (selected === FINALS) {
      rounds.appendChild(renderRound("Final Four", ["semi-0", "semi-1"], "2 GAMES"));
      rounds.appendChild(renderRound("Championship", ["final"], "1 GAME"));
      const champion = make("section", "round");
      champion.appendChild(make("div", "round-heading", "Your champion"));
      const wrap = make("div", "round-games");
      const winner = make("div", "champion", "THE FINAL PICK");
      winner.appendChild(make("strong", "", games.final.winner ? nameOf(games.final.winner.team) : "To be determined"));
      wrap.appendChild(winner);
      champion.appendChild(wrap);
      rounds.appendChild(champion);
    } else {
      ROUND_NAMES.forEach((label, r) => {
        const count = 8 / (2 ** r);
        const keys = Array.from({ length: count }, (_, i) => `${selected}-${r}-${i}`);
        rounds.appendChild(renderRound(label, keys, `${count} ${count === 1 ? "GAME" : "GAMES"}`));
      });
    }
    bracket.appendChild(rounds);
    finishRender();
  }

  function finishRender() {
    transition = null;
    const count = Object.values(games).filter(game => game.winner).length;
    document.getElementById("progress-count").textContent = `${count} / 63 PICKS`;
    document.getElementById("progress-bar").style.width = `${count / 63 * 100}%`;
  }

  function validateField(field) {
    const allTeams = new Set();
    for (const region of REGIONS) {
      const entries = field[region.key];
      if (!Array.isArray(entries) || entries.length !== 16) throw new Error(`Invalid field for ${region.label}`);
      const seeds = new Set();
      entries.forEach(entry => {
        if (!entry || !Number.isInteger(entry.seed) || entry.seed < 1 || entry.seed > 16 ||
            typeof entry.team !== "string" || !entry.team || seeds.has(entry.seed) || allTeams.has(entry.team)) {
          throw new Error(`Invalid team or seed in ${region.label}`);
        }
        seeds.add(entry.seed);
        allTeams.add(entry.team);
      });
    }
  }

  async function loadJson(name) {
    const response = await fetch(`predictions/${YEAR}/${name}.json`);
    if (!response.ok) throw new Error(`${name}.json: HTTP ${response.status}`);
    return response.json();
  }

  async function init() {
    document.querySelectorAll(".year-label").forEach(element => { element.textContent = YEAR; });
    document.getElementById("reset").disabled = true;
    try {
      const [field, adv, matchup] = await Promise.all([
        loadJson("bracket_field"), loadJson("advancement_probs"), loadJson("matchup_probabilities"),
      ]);
      validateField(field);
      if (!adv || typeof adv !== "object" || !matchup || typeof matchup !== "object") {
        throw new Error("Invalid probability data");
      }
      data = { field, adv, matchup };
      restore();
      buildGames();
      render();
      document.getElementById("reset").disabled = false;
    } catch (error) {
      bracket.replaceChildren(make("p", "loading", "Unable to load bracket data. Serve this site over HTTP and verify the prediction files are present."));
      showStatus(`Could not load the ${YEAR} bracket: ${error.message}`);
    }
  }

  new ResizeObserver(fitOverview).observe(bracket);
  window.addEventListener("resize", fitOverview);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && data && selected !== OVERVIEW) go(OVERVIEW, "out");
  });

  document.getElementById("reset").addEventListener("click", () => {
    if (!window.confirm("Clear all your bracket picks?")) return;
    picks = {};
    insight.textContent = "Select a team to see its matchup and advancement odds.";
    buildGames();
    save();
    render();
  });
  init();
})();
