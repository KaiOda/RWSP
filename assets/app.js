"use strict";
const $ = (id) => document.getElementById(id);
const page = document.body.dataset.page;
const params = new URLSearchParams(location.search);
const legacyAnchors = [
  "disposition",
  "tracks",
  "study-44",
  "profile",
  "controls",
  "resources",
  "contribute",
];
if (page === "index" && legacyAnchors.includes(location.hash.slice(1)))
  location.replace("v1-preview.html" + location.hash);
const isDark = () =>
  document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
function themeState() {
  $("theme").setAttribute("aria-pressed", String(isDark()));
}
themeState();
$("theme").onclick = () => {
  const mode = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = mode;
  try {
    localStorage.setItem("rwsp-theme", mode);
  } catch {}
  themeState();
};
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (x) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        x
      ],
  );
const fmt = (value, d = 3) =>
  value == null
    ? "Unavailable"
    : value === "Infinity" || value === Infinity
      ? "∞"
      : Number(value).toLocaleString("en-US", { maximumFractionDigits: d });
const rate = (n, d) => (d ? fmt((100 * n) / d, 1) + "%" : "Unavailable");
const pct = (n) => (n == null ? "Unavailable" : fmt(100 * n, 1) + "%");
const bounds = (i, d = 3) =>
  Array.isArray(i) ? i.map((n) => fmt(n, d)).join(" – ") : "Unavailable";
const tag = (t, good = false) =>
  '<span class="tag' + (good ? " good" : "") + '">' + esc(t) + "</span>";
const table = (caption, cols, rows) =>
  '<div class="table-wrap" role="region" aria-label="' +
  esc(caption) +
  '" tabindex="0"><table><caption>' +
  esc(caption) +
  "</caption><thead><tr>" +
  cols.map((c) => '<th scope="col">' + esc(c) + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map(
      (r) =>
        "<tr>" +
        r
          .map((v, k) =>
            k === 0 ? '<th scope="row">' + v + "</th>" : "<td>" + v + "</td>",
          )
          .join("") +
        "</tr>",
    )
    .join("") +
  "</tbody></table></div>";
const select = (id, label, items, val) =>
  '<label for="' +
  id +
  '">' +
  esc(label) +
  '<select id="' +
  id +
  '">' +
  items
    .map(
      ([k, n]) =>
        '<option value="' +
        esc(k) +
        '"' +
        (k === val ? " selected" : "") +
        ">" +
        esc(n) +
        "</option>",
    )
    .join("") +
  "</select></label>";
const uniq = (xs) => [...new Set(xs)];
const note = (text) => '<p class="note">' + text + "</p>";
const data = { sets: [], rows: [], protocols: {} };
const modelName = (k) => data.catalog.models[k]?.name || k;
const modelLink = (k) =>
  '<a href="model.html?id=' +
  encodeURIComponent(k) +
  '">' +
  esc(modelName(k)) +
  "</a>";
const boardLink = (p) => "leaderboard.html?p=" + encodeURIComponent(p);
const displayProtocol = (p) => data.catalog.protocols[p] || p;
const findSet = (k) => data.sets.find((d) => d.spec.kind === k);
const source = (p) =>
  '<a href="' + esc(data.protocols[p].source) + '">Published evidence</a>';
const statusText = {
  admitted: "Executed",
  incomplete: "Output truncated",
  invalid_source: "Invalid source",
  failed: "Provider failure",
  stopped_before_dispatch: "Not dispatched",
};
const executed = (r) => r.executing === true || r.status === "admitted";
const numSort = (a, b, desc = false) =>
  a == null
    ? b == null
      ? 0
      : 1
    : b == null
      ? -1
      : (Number(a) > Number(b) ? 1 : Number(a) < Number(b) ? -1 : 0) *
        (desc ? -1 : 1);
function learnChart() {
  const host = $("learning-chart");
  if (!host) return;
  const cohorts = findSet("learning").protocols;
  const narrow = page === "index";
  host.innerHTML =
    '<div class="chart-controls">' +
    select(
      "curve-round",
      "Cohort ",
      Object.keys(cohorts).map((k) => [k, cohorts[k].name]),
      "learn-r2",
    ) +
    (narrow
      ? ""
      : select(
          "curve-type",
          "Measurement ",
          [
            ["probeCurve", "Fixed withheld probe"],
            ["streamCurve", "Changing stream query"],
          ],
          "probeCurve",
        )) +
    '</div><div id="curve-output"></div>';
  function draw() {
    const cohort = cohorts[$("curve-round").value],
      kind = $("curve-type")?.value || "probeCurve",
      probe = kind === "probeCurve";
    const series = [cohort.controls.exact[kind], cohort.controls.prior[kind]],
      n = series[0].length;
    const max = Math.max(
      1,
      Math.ceil(
        Math.max(...series.flatMap((s) => s.map((d) => Number(d.value)))),
      ),
    );
    const x = (i) => 38 + (i * 412) / (n - 1),
      y = (v) => 153 - (123 * v) / max;
    const grid = Array.from(
      { length: 5 },
      (_, i) =>
        '<line class="gridline" x1="38" x2="450" y1="' +
        y((i * max) / 4) +
        '" y2="' +
        y((i * max) / 4) +
        '"/><text x="28" text-anchor="end" y="' +
        (y((i * max) / 4) + 4) +
        '">' +
        fmt((i * max) / 4, 1) +
        "</text>",
    ).join("");
    const lines = series
      .map((s, j) => {
        const pts = s.map((d, i) => x(i) + "," + y(d.value)).join(" ");
        const color = j ? "var(--orange)" : "var(--green)";
        return (
          '<polyline fill="none" stroke="' +
          color +
          '" stroke-width="3" ' +
          (j ? 'stroke-dasharray="6 5"' : "") +
          ' points="' +
          pts +
          '"/>' +
          s
            .map((d, i) =>
              j
                ? '<rect width="6" height="6" x="' +
                  (x(i) - 3) +
                  '" y="' +
                  (y(d.value) - 3) +
                  '" fill="' +
                  color +
                  '"/>'
                : '<circle cx="' +
                  x(i) +
                  '" cy="' +
                  y(d.value) +
                  '" r="4" fill="' +
                  color +
                  '"/>',
            )
            .join("")
        );
      })
      .reverse()
      .join("");
    const chartTitle = probe
      ? "Fixed AB(6) probe loss after each observation"
      : "Loss at each distinct stream event";
    $("curve-output").innerHTML =
      '<div class="axis-info"><span>' +
      (probe ? "Withheld AB(6)" : "Stream") +
      " loss · bits</span><span>" +
      cohort.episodes +
      ' episodes</span></div><svg class="chart-svg" viewBox="0 0 472 183" role="img" aria-label="' +
      chartTitle +
      '. Numeric values and intervals in chart data below.">' +
      grid +
      lines +
      series[0]
        .map(
          (d, i) =>
            '<text text-anchor="middle" x="' +
            x(i) +
            '" y="175">' +
            (i + (probe ? 0 : 1)) +
            "</text>",
        )
        .join("") +
      '</svg><div class="axis-info"><span>' +
      (probe ? "Observations revealed" : "Stream event") +
      '</span></div><div class="legend"><span><i class="linekey"></i>Exact Bayesian</span><span><i class="linekey alt"></i>Prior only</span></div><details><summary>Chart data and 95% intervals</summary>' +
      table(
        chartTitle,
        ["Checkpoint", "Exact · bits [95%]", "Prior only · bits [95%]"],
        series[0].map((d, i) => [
          String(i + (probe ? 0 : 1)),
          fmt(d.value) + " [" + bounds(d.interval) + "]",
          fmt(series[1][i].value) + " [" + bounds(series[1][i].interval) + "]",
        ]),
      ) +
      note(
        "Intervals describe variation across episodes for these fixed controls. " +
          source($("curve-round").value),
      ) +
      "</details>";
  }
  host.onchange = draw;
  draw();
}
function home() {
  const rows = [];
  for (const p of ["learn-r1", "learn-r2"]) {
    const cohort = data.rows.filter((r) => r.protocol === p);
    for (const m of uniq(cohort.map((r) => r.model))
      .sort()
      .reverse()) {
      const group = cohort.filter((r) => r.model === m),
        k = group.filter((r) => r.exact).length,
        n = group.filter(executed).length;
      rows.push([
        modelLink(m),
        '<a href="' +
          boardLink(p) +
          '">' +
          esc(data.protocols[p].name) +
          "</a>",
        k +
          " / " +
          group.length +
          '<span class="mini-bar" aria-hidden="true"><i style="width:' +
          rate(k, group.length) +
          '"></i></span>',
        k + " / " + n,
      ]);
    }
  }
  $("home-results").innerHTML = table(
    "Original learning cohorts",
    ["Configuration", "Protocol", "Exact / scheduled", "Exact / executing"],
    rows,
  );
}
function modelProfiles() {
  const keys = Object.keys(data.catalog.models);
  if ($("model-list")) {
    $("model-list").innerHTML =
      '<div class="profile-list">' +
      keys
        .map(
          (k) =>
            '<article><span class="eyebrow">' +
            esc(data.catalog.models[k].provider) +
            "</span><h2>" +
            modelLink(k) +
            "</h2><p>" +
            uniq(data.rows.filter((r) => r.model === k).map((r) => r.version))
              .map(esc)
              .join(" · ") +
            " research evidence</p></article>",
        )
        .join("") +
      "</div>";
    return;
  }
  const m = params.get("id"),
    chosen = data.catalog.models[m];
  if (!chosen) {
    $("model-profile").innerHTML =
      '<h1>Model directory</h1><a href="models.html">Choose a published model profile</a>';
    return;
  }
  document.title = chosen.name + " · RWSP";
  const protocols = uniq(
    data.rows.filter((r) => r.model === m).map((r) => r.protocol),
  );
  $("model-profile").innerHTML =
    '<div class="pagehead"><span class="eyebrow">' +
    esc(chosen.provider) +
    " / Model profile</span><h1>" +
    esc(chosen.name) +
    '</h1><p class="lead">Published outcomes by protocol, reasoning configuration and measurement unit.</p></div>' +
    protocols
      .map((p) => {
        const rows = data.rows.filter((r) => r.model === m && r.protocol === p),
          h = rows[0].kind === "historical",
          opt = rows[0].kind === "optimization";
        return (
          '<section class="article-section"><div class="eyebrow">' +
          esc(rows[0].version) +
          " · " +
          (h ? "Historical" : "Experimental") +
          "</div><h2>" +
          esc(displayProtocol(p)) +
          "</h2>" +
          (h
            ? table(
                "Archived measurements",
                ["Role", "Budget", "Round", "Registered result"],
                rows.map((r) => [
                  esc(r.role),
                  esc(r.budget),
                  esc(r.round),
                  esc(r.result),
                ]),
              )
            : table(
                "Scheduled constructions",
                [
                  "Build",
                  "Execution status",
                  opt
                    ? "Budgeted legal-optimal rate"
                    : "Stream loss · bits/episode",
                  "Settled USD",
                ],
                rows.map((r) => [
                  esc(r.representation) + " " + r.attempt,
                  esc(statusText[r.status] || r.status),
                  opt ? pct(r.accuracy) : fmt(r.loss),
                  fmt(r.cost, 7),
                ]),
              )) +
          '<a href="' +
          boardLink(p) +
          "&amp;model=" +
          encodeURIComponent(m) +
          '">Open protocol comparison</a></section>'
        );
      })
      .join("");
}
function scaling() {
  const d = findSet("optimization"),
    host = $("scaling");
  const names = Object.fromEntries([
    ...d.references.map((r) => [r.id, r.name]),
    ...d.rows
      .filter(executed)
      .map((r) => [r.id, modelName(r.model) + " build " + r.attempt]),
  ]);
  host.innerHTML =
    '<div class="detailbox"><h2>Size, width and reuse</h2>' +
    select(
      "solver",
      "Method ",
      Object.entries(names),
      d.rows.find(executed).id,
    ) +
    '<div id="scale-output"></div></div>' +
    table(
      "Organizer references · validated controls",
      ["Reference method", "In-budget legal optima", "Rate"],
      d.references.map((r) => [
        esc(r.name),
        fmt(r.successes) + " / " + fmt(r.queries),
        pct(r.accuracy),
      ]),
    );
  function draw() {
    const id = $("solver").value;
    $("scale-output").innerHTML =
      table(
        "Shared 72-graph panel",
        [
          "Vertices",
          "Width",
          "Graphs passed",
          "Budgeted optima",
          "Median query fuel",
          "Median query ms",
        ],
        d.strata
          .filter((r) => r.method === id)
          .map((r) => [
            fmt(r.vertices),
            fmt(r.width),
            r.graphsPassed + " / " + r.graphs,
            r.successes + " / " + r.queries,
            fmt(r.queryFuel),
            fmt(r.latency),
          ]),
      ) +
      table(
        "Amortized deployment time per returned query",
        ["Reuse", "Warm ms", "Cold-inclusive ms", "Eligible graphs"],
        d.reuse
          .filter((r) => r.method === id)
          .map((r) => [
            fmt(r.queries),
            fmt(r.warmMs),
            fmt(r.coldMs),
            fmt(r.graphs),
          ]),
      ) +
      note(
        "Prefix timings require all returns for that prefix. The primary success rate charges preparation overruns. " +
          source("mwis-r1"),
      );
  }
  $("solver").onchange = draw;
  draw();
}
