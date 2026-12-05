"use strict";
async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("Evidence file unavailable: " + path);
  return response.json();
}
async function init() {
  if (
    ![
      "index",
      "learning",
      "efficiency",
      "model",
      "models",
      "leaderboard",
    ].includes(page)
  )
    return;
  data.catalog = await loadJson("data/catalog.json");
  data.sets = await Promise.all(
    data.catalog.datasets.map(async (spec) => ({
      ...(await loadJson("data/" + spec.file)),
      spec,
    })),
  );
  for (const d of data.sets) {
    for (const r of d.rows) {
      if (!data.catalog.models[r.model]) throw Error("Unregistered model");
      const version = d.spec.version,
        kind = d.spec.kind;
      data.rows.push({
        ...r,
        version,
        kind,
        provider: r.provider || data.catalog.models[r.model].provider,
        effort:
          d.spec.effort ||
          (r.effort
            ? String(r.effort).slice(0, 1).toUpperCase() +
              String(r.effort).slice(1)
            : "Undisclosed"),
      });
      data.protocols[r.protocol] ||= {
        ...(d.protocols?.[r.protocol] || {}),
        version,
        source: d.protocols?.[r.protocol]?.source || r.source || d.source,
        date:
          d.protocols?.[r.protocol]?.date || r.date || d.evaluationDate || null,
        dateKind: d.protocols?.[r.protocol]?.dateKind || "Evaluation date",
      };
    }
  }
  if (page === "index") {
    home();
    learnChart();
  }
  if (page === "learning") learnChart();
  if (page === "models" || page === "model") modelProfiles();
  if (page === "efficiency") scaling();
  if (page === "leaderboard") board();
  document.documentElement.dataset.loaded = "true";
}
init().catch((err) => {
  const p = document.createElement("p");
  p.setAttribute("role", "alert");
  p.textContent =
    "The evidence could not be loaded. Reload the page or open the public evidence release in the footer.";
  document.querySelector("main").append(p);
  console.error(err);
});
