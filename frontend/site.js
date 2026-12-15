(() => {
  "use strict";

  const YEAR = 2026;
  const PAGES = ["bracket", "odds"];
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

  function currentPage() {
    const page = window.location.hash.replace(/^#\/?/, "");
    return PAGES.includes(page) ? page : DEFAULT_PAGE;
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
    document.title = `${active === "odds" ? "Advancement Odds" : "Bracket Builder"} | Predicting March Madness`;
    window.dispatchEvent(new CustomEvent("mm:route", { detail: { page: active } }));
  }

  window.MM = { YEAR, loadJson, nameOf, currentPage };
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".year-label").forEach(element => { element.textContent = YEAR; });
    window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });
    route();
  });
})();
