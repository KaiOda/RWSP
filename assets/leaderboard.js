"use strict";
function outcome(r) {
  if (r.kind === "historical") return esc(r.result);
  if (!executed(r)) return tag("Unavailable");
  if (r.kind === "optimization")
    return (
      r.legalOptimal.toLocaleString("en-US") +
      " / " +
      r.queries.toLocaleString("en-US") +
      " legal optima"
    );
  return r.exact ? tag("Exact posterior", true) : tag("Infinite stream loss");
}
function facts(items) {
  return (
    "<dl>" +
    items
      .map(
        ([label, value]) => "<dt>" + esc(label) + "</dt><dd>" + value + "</dd>",
      )
      .join("") +
    "</dl>"
  );
}
function inspect(r) {
  let items;
  if (r.kind === "historical") {
    items = [
      ["Evaluation round", esc(r.round)],
      ["Eligible comparison", esc(r.eligibility)],
      ["Evidence member", esc(r.scoreMember)],
      ...Object.entries(r.metrics).map(([k, v]) => [
        k.replaceAll("_", " "),
        esc(typeof v === "object" ? JSON.stringify(v) : v),
      ]),
    ];
  } else {
    const opt = r.kind === "optimization";
    const tokens = opt
      ? [r.inputTokens, r.outputTokens, r.reasoningTokens]
      : [r.tokens?.input, r.tokens?.output, r.tokens?.reasoning];
    items = [
      [
        "Construction outcome",
        esc(r.reason || statusText[r.status] || r.status),
      ],
      [
        "Input / output / reasoning tokens",
        tokens.map((n) => fmt(n)).join(" / "),
      ],
      ["Settled USD / unresolved USD", fmt(r.cost, 7) + " / " + fmt(r.held, 7)],
      [
        "Preparation / compilation / loading (ms)",
        [r.prepMs ?? r.prepareMs, r.compileMs, r.loadMs]
          .map((x) => fmt(x))
          .join(" / "),
      ],
      [
        opt ? "Programmer source bytes" : "Serialized artifact bytes",
        fmt(r.bytes),
      ],
      [
        opt
          ? "Peak specialist worker RSS (bytes)"
          : "Peak service commit (bytes)",
        fmt(r.memory),
      ],
      ["Median warm dispatch (ms)", fmt(r.latency, 5)],
    ];
    if (opt && executed(r))
      items.push(
        ["Reviewed algorithm", esc(r.algorithm)],
        [
          "Returned / scheduled objectives",
          fmt(r.returned) + " / " + fmt(r.queries),
        ],
        ["Compiled specialist bytes (median)", fmt(r.wasmBytes)],
        ["Teardown (ms)", fmt(r.teardownMs)],
      );
    if (!opt && executed(r))
      items.push(
        ["Stream loss 95% episode interval", bounds(r.interval)],
        ["Expected Bayesian KL regret (bits/episode)", fmt(r.regret)],
        ["Realized excess stream bits/episode", fmt(r.realizedExcess)],
        [
          "Valid stream / ordinary probe / masked calls",
          [r.streamValid, r.probeValid, r.maskedValid]
            .map((x) => fmt(x))
            .join(" / "),
        ],
        ["Generator source bytes", fmt(r.generatorBytes)],
        ["Compiled native bytes if reported", fmt(r.compiledBytes)],
      );
  }
  let curves = "";
  if (r.streamCurve?.length) {
    curves =
      table(
        "Original stream events",
        ["Event", "Bits", "95% episode interval"],
        r.streamCurve.map((m, i) => [
          String(i + 1),
          fmt(m.value),
          bounds(m.interval),
        ]),
      ) +
      table(
        "Fixed withheld probe",
        ["Reveals", "Bits", "95% episode interval"],
        r.probeCurve.map((m, i) => [
          String(i),
          fmt(m.value),
          bounds(m.interval),
        ]),
      );
  }
  return (
    "<details><summary>Inspect</summary>" + facts(items) + curves + "</details>"
  );
}
function pareto(rows, opt) {
  const metrics = opt
    ? [
        ["latency", "Query time · ms"],
        ["bytes", "Programmer source · bytes"],
        ["memory", "Peak worker RSS · bytes"],
      ]
    : [
        ["latency", "Median stream time · ms"],
        ["bytes", "Serialized artifact · bytes"],
        ["memory", "Peak service commit · bytes"],
      ];
  return (
    '<section id="resources" class="plot-section"><h2>Quality and resource efficiency</h2><p>Compare observed builds within this protocol. A build is on the frontier when no eligible build achieves equal or better quality and resource use, with a strict improvement on at least one axis.</p>' +
    select("resource", "Resource to minimize ", metrics, "latency") +
    '<div id="pareto-table"></div></section>'
  );
}
function drawPareto(rows, opt) {
  const key = $("resource").value;
  const valid = rows.filter(
    (r) => executed(r) && r[key] != null && (opt ? r.accuracy : r.loss) != null,
  );
  const quality = (r) => (opt ? -r.accuracy : Number(r.loss));
  const nondominated = (r) =>
    !valid.some(
      (s) =>
        quality(s) <= quality(r) &&
        s[key] <= r[key] &&
        (quality(s) < quality(r) || s[key] < r[key]),
    );
  $("pareto-table").innerHTML = valid.length
    ? table(
        "Pareto comparison · selected constructions",
        [
          "Build",
          opt ? "Budgeted optimum rate" : "Stream loss · bits/episode",
          $("resource").selectedOptions[0].text,
          "Observed set",
        ],
        [...valid]
          .sort((a, b) => numSort(a[key], b[key]))
          .map((r) => [
            modelLink(r.model) +
              " · " +
              esc(r.representation) +
              " " +
              r.attempt,
            opt ? pct(r.accuracy) : fmt(r.loss),
            fmt(r[key], 5),
            nondominated(r) ? tag("Pareto frontier", true) : "Dominated",
          ]),
      ) +
      note(
        "Quality uses the full registered behavioral endpoint. Missing resource or quality excludes a build from this comparison. Host-specific timings are point measurements.",
      )
    : "<p>No measured pairs for the selected filters.</p>";
}
function board() {
  const host = $("board");
  const wanted = params.get("p"),
    first = data.protocols[wanted] ? wanted : "learn-r2";
  const state = {
    protocol: first,
    model: params.get("model") || "",
    provider: "",
    effort: "",
    rep: "",
    sort: "original",
    order: "asc",
  };
  const protocols = () =>
    Object.keys(data.protocols).filter(
      (p) => data.protocols[p].version === state.version,
    );
  state.version = data.protocols[first].version;
  function controls() {
    const all = data.rows.filter((r) => r.protocol === state.protocol),
      opt = all[0].kind === "optimization",
      old = all[0].kind === "historical";
    const chooser = (id, label, values) =>
      select(
        id,
        label,
        [
          ["", "All"],
          ...uniq(values).map((k) => [k, id === "model" ? modelName(k) : k]),
        ],
        state[id],
      );
    const metrics = old
      ? [
          ["cost", "Reported cost · USD"],
          ...uniq(
            all.flatMap((r) =>
              Object.entries(r.metrics)
                .filter(
                  ([k, v]) => typeof v === "number" && !k.endsWith("_nusd"),
                )
                .map(([k]) => k),
            ),
          ).map((k) => ["metrics." + k, k.replaceAll("_", " ")]),
        ]
      : [
          ...(opt
            ? [["accuracy", "Budgeted legal-optimal rate"]]
            : [
                ["loss", "Stream loss · bits/episode"],
                ["regret", "Expected KL regret · bits/episode"],
              ]),
          ["latency", "Median dispatch · ms"],
          [
            "bytes",
            opt ? "Programmer source · bytes" : "Serialized artifact · bytes",
          ],
          [
            "memory",
            opt ? "Peak worker RSS · bytes" : "Peak service commit · bytes",
          ],
          ["cost", "Settled construction · USD"],
        ];
    host.innerHTML =
      '<div class="filters">' +
      select(
        "version",
        "Benchmark version",
        uniq(data.rows.map((r) => r.version)).map((k) => [k, k]),
        state.version,
      ) +
      select(
        "protocol",
        "Registered protocol",
        protocols().map((p) => [p, displayProtocol(p)]),
        state.protocol,
      ) +
      chooser(
        "provider",
        "Provider",
        all.map((r) => r.provider),
      ) +
      chooser(
        "model",
        "Model",
        all.map((r) => r.model),
      ) +
      chooser(
        "effort",
        "Reasoning effort",
        all.map((r) => r.effort),
      ) +
      chooser(
        "rep",
        old ? "Role" : "Representation",
        all.map((r) => (old ? r.role : r.representation)),
      ) +
      '</div><div id="board-results"></div>';
    ["version", "protocol", "provider", "model", "effort", "rep"].forEach(
      (id) => {
        $(id).onchange = () => {
          state[id] = $(id).value;
          if (id === "version") state.protocol = protocols()[0];
          if (id === "version" || id === "protocol") {
            Object.assign(state, {
              model: "",
              effort: "",
              rep: "",
              provider: "",
              sort: "original",
              order: "asc",
            });
            controls();
          } else update();
          const url = new URL(location.href);
          url.searchParams.set("p", state.protocol);
          if (state.model) url.searchParams.set("model", state.model);
          else url.searchParams.delete("model");
          history.replaceState(null, "", url);
        };
      },
    );
    function update() {
      const rows = all.filter(
        (r) =>
          (!state.model || r.model === state.model) &&
          (!state.provider || r.provider === state.provider) &&
          (!state.effort || r.effort === state.effort) &&
          (!state.rep || (old ? r.role : r.representation) === state.rep),
      );
      const record = data.protocols[state.protocol];
      const dateText = record.date
        ? record.date + " · " + record.dateKind
        : "Evaluation date unavailable in the public record";
      const context =
        (old
          ? "Historical"
          : opt || state.protocol === "learn-r2"
            ? "Experimental · Dispatch interrupted"
            : "Experimental") +
        " · " +
        dateText;
      let html =
        '<p class="statusline">' +
        esc(context) +
        " · " +
        source(state.protocol) +
        "</p>";
      if (!rows.length) {
        $("board-results").innerHTML =
          html + '<p role="status">No records match these filters.</p>';
        return;
      }
      let renderSummary;
      if (!old) {
        const summary = uniq(rows.map((r) => r.model)).map((m) => {
          const g = rows.filter((r) => r.model === m),
            runs = g.filter(executed);
          const quality = runs.length
            ? (opt
                ? runs.reduce((n, r) => n + r.accuracy, 0)
                : runs.reduce((n, r) => n + Number(r.loss), 0)) / runs.length
            : null;
          return {
            model: m,
            scheduled: g.length,
            executing: runs.length,
            reliability: runs.length / g.length,
            exact: g.filter((r) => r.exact).length,
            qualified: g.filter((r) => r.qualified === true).length,
            quality,
            settled: g.reduce((n, r) => n + (r.cost ?? 0), 0),
            held: g.reduce((n, r) => n + (r.held ?? 0), 0),
          };
        });
        const summaryKeys = [
          ["reliability", "Execution rate · highest first"],
          [
            "yield",
            opt
              ? "Qualification yield · highest first"
              : "Exact yield · highest first",
          ],
          [
            "quality",
            opt
              ? "Budgeted optimum rate · highest first"
              : "Stream loss · lowest first",
          ],
          ["settled", "Settled charges · lowest first"],
        ];
        html +=
          '<div class="chart-controls"><h2>Configuration comparison</h2>' +
          select(
            "summary-sort",
            "Compare models by ",
            summaryKeys,
            "reliability",
          ) +
          '</div><div id="model-comparison"></div>';
        renderSummary = () => {
          const key = $("summary-sort").value;
          const value = (r) =>
            key === "yield"
              ? (opt ? r.qualified : r.exact) / r.scheduled
              : r[key];
          const sorted = [...summary].sort((a, b) =>
            numSort(
              value(a),
              value(b),
              key === "reliability" ||
                key === "yield" ||
                (key === "quality" && opt),
            ),
          );
          $("model-comparison").innerHTML = table(
            "Selected scheduled slots · valid-only quality is conditional on execution",
            [
              "Model",
              "Executing / scheduled",
              opt ? "Qualified / scheduled" : "Exact / scheduled",
              opt ? "Qualified / executing" : "Exact / executing",
              opt ? "Mean budgeted optimum rate" : "Mean stream bits / episode",
              "Settled USD",
              "Held USD",
            ],
            sorted.map((r) => [
              modelLink(r.model),
              r.executing + " / " + r.scheduled,
              (opt ? r.qualified : r.exact) + " / " + r.scheduled,
              r.executing
                ? (opt ? r.qualified : r.exact) + " / " + r.executing
                : "Unavailable",
              opt ? pct(r.quality) : fmt(r.quality),
              fmt(r.settled, 7),
              fmt(r.held, 7),
            ]),
          );
        };
        if (!opt) {
          const cells = record.cells.filter(
            (c) =>
              (!state.model || c.model === state.model) &&
              (!state.rep || c.representation === state.rep),
          );
          html +=
            "<details><summary>Construction yield and 95% intervals by representation</summary>" +
            table(
              "Exact stream yield · two-sided binomial interval",
              [
                "Model",
                "Representation",
                "Exact stream / scheduled",
                "95% interval",
              ],
              cells.map((c) => [
                modelLink(c.model),
                esc(c.representation),
                c.exactStream + " / " + c.scheduled,
                c.interval.map(pct).join(" – "),
              ]),
            ) +
            "</details>";
        }
      }
      html +=
        '<div class="plot-section"><h2>' +
        (old ? "Original profile rows" : "Individual constructions") +
        '</h2><div class="chart-controls">' +
        select(
          "sort",
          "Sort by ",
          [["original", "Published order"], ...metrics],
          state.sort,
        ) +
        select(
          "order",
          "Order ",
          [
            ["asc", "Low to high"],
            ["desc", "High to low"],
          ],
          state.order,
        ) +
        '</div><div id="build-table"></div></div>';
      if (old)
        html += note(
          'The same protocol can contain distinct roles and allowances. Inspect the eligibility field before interpreting comparisons. Cost labels retain the original accounting stage. <a href="history.html">Historical disposition</a>.',
        );
      else
        html +=
          pareto(rows, opt) +
          (opt
            ? '<a href="efficiency.html">Explore size, width, baselines and reuse</a>'
            : '<a href="learning.html">Explore learning curves and probe uncertainty</a>');
      $("board-results").innerHTML = html;
      if (renderSummary) {
        $("summary-sort").onchange = renderSummary;
        renderSummary();
      }
      function builds() {
        const key = state.sort;
        const get = (r) =>
          key.startsWith("metrics.") ? r.metrics[key.slice(8)] : r[key];
        const sorted =
          key === "original"
            ? rows
            : [...rows].sort((a, b) =>
                numSort(get(a), get(b), state.order === "desc"),
              );
        const sortCol =
          key !== "original" ? [metrics.find((x) => x[0] === key)[1]] : [];
        $("build-table").innerHTML = table(
          old
            ? "Published historical measurements"
            : "All selected construction opportunities",
          old
            ? [
                "Model",
                "Role and budget",
                "Registered outcome",
                "Original cost",
                ...sortCol,
                "Record",
              ]
            : [
                "Model",
                "Build",
                "Status",
                "Behavior",
                opt ? "Success rate" : "Stream bits / episode",
                ...(opt ? [] : ["KL bits / episode"]),
                "Settled USD",
                ...sortCol,
                "Record",
              ],
          sorted.map((r) => {
            const v =
              key === "original"
                ? []
                : [
                    key === "accuracy"
                      ? pct(get(r))
                      : fmt(get(r), key === "cost" ? 7 : 4),
                  ];
            if (old)
              return [
                modelLink(r.model),
                esc(r.role) + "<br>" + esc(r.budget),
                outcome(r),
                esc(r.costLabel),
                ...v,
                inspect(r),
              ];
            return [
              modelLink(r.model),
              esc(r.representation) + " " + r.attempt,
              esc(statusText[r.status] || r.status),
              outcome(r),
              opt ? pct(r.accuracy) : fmt(r.loss),
              ...(opt ? [] : [fmt(r.regret)]),
              fmt(r.cost, 7),
              ...v,
              inspect(r),
            ];
          }),
        );
      }
      for (const id of ["sort", "order"])
        $(id).onchange = () => {
          state[id] = $(id).value;
          builds();
        };
      builds();
      if (!old) {
        $("resource").onchange = () => drawPareto(rows, opt);
        drawPareto(rows, opt);
      }
    }
    update();
  }
  controls();
}
