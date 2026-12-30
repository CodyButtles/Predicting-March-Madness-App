(() => {
  "use strict";

  const YEAR = 2026;
  const PAGES = ["bracket", "odds", "matchup", "upsets", "optimizer", "deepdive", "portfolio", "historical-trends", "clusters"];
  const PAGE_TITLES = { bracket: "Bracket Builder", odds: "Advancement Odds", matchup: "Game Explorer", upsets: "Upset Finder", optimizer: "Bracket Optimizer", deepdive: "Team Deep Dive", portfolio: "Upset Portfolio", "historical-trends": "Historical Trends", clusters: "Team Clusters" };
  const DEFAULT_PAGE = "bracket";
  const cache = new Map();

  // Each prediction file is fetched once and shared by every page.
  function loadJson(name) {
    if (!cache.has(name)) {
      const request = fetch(`predictions/${YEAR}/${name}.json`).then(response => {
        if (!response.ok) throw new Error(`${name}.json: HTTP ${response.status}`);
        return response.json();
      });
      request.catch(() => cache.delete(name));
      cache.set(name, request);
    }
    return cache.get(name);
  }

  function nameOf(team) {
    return team.split("/").filter(Boolean).pop().split("-")
      .map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
  }

  // Hash looks like "#/page?key=value"; the query part carries page state such as selected teams.
  function parseHash() {
    const [path, query = ""] = window.location.hash.replace(/^#\/?/, "").split("?");
    return { page: PAGES.includes(path) ? path : DEFAULT_PAGE, params: new URLSearchParams(query) };
  }

  const currentPage = () => parseHash().page;
  const hashParams = () => parseHash().params;

  // Updates the address bar without firing hashchange or scrolling.
  function replaceParams(page, params) {
    const query = params.toString();
    window.history.replaceState(null, "", `#/${page}${query ? `?${query}` : ""}`);
  }

  function route() {
    const active = currentPage();
    PAGES.forEach(page => {
      const section = document.getElementById(`page-${page}`);
      if (section) section.hidden = page !== active;
    });
    document.querySelectorAll("[data-page-link]").forEach(link => {
      if (link.dataset.pageLink === active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    document.title = `${PAGE_TITLES[active]} | Predicting March Madness`;
    window.dispatchEvent(new CustomEvent("mm:route", { detail: { page: active } }));
  }

  window.MM = { YEAR, loadJson, nameOf, currentPage, hashParams, replaceParams };
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".year-label").forEach(element => { element.textContent = YEAR; });
    window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });
    route();
  });
})();
