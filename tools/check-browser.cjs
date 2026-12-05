// Serve the site first. Browser QA dependencies are development-only.
const { chromium } = require("playwright-core");
const AxeBuilder = require("@axe-core/playwright").default;
const assert = require("node:assert/strict");
const base = process.env.SITE_URL || "http://127.0.0.1:8934/";
(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_BIN,
  });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    colorScheme: "light",
  });
  const tab = await context.newPage(),
    errors = [];
  tab.on("pageerror", (e) => errors.push(e.message));
  const pages = [
    "index",
    "leaderboard",
    "models",
    "model",
    "learning",
    "construction",
    "neural",
    "efficiency",
    "generalization",
    "research",
    "methodology",
    "participate",
    "history",
  ];
  for (const width of [1440, 390, 320]) {
    await tab.setViewportSize({ width, height: 900 });
    for (const name of pages) {
      await tab.goto(
        base + name + ".html" + (name === "model" ? "?id=sol" : ""),
      );
      if (
        [
          "index",
          "leaderboard",
          "models",
          "model",
          "learning",
          "efficiency",
        ].includes(name)
      )
        await tab.waitForSelector('html[data-loaded="true"]');
      assert.equal(await tab.locator("h1").count(), 1, name);
      const overflow = await tab.evaluate(
        () => document.documentElement.scrollWidth > innerWidth + 1,
      );
      assert.equal(overflow, false, "Viewport overflow " + name + " " + width);
      if (width === 1440 && process.env.SITE_SHOT && name === "index")
        await tab.screenshot({ path: process.env.SITE_SHOT });
      if (width === 390 && process.env.MOBILE_SHOT && name === "index")
        await tab.screenshot({ path: process.env.MOBILE_SHOT });
      if (width !== 320) {
        const audit = await new AxeBuilder({ page: tab })
          .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
          .analyze();
        assert.deepEqual(
          audit.violations.map((v) => [v.id, v.nodes.map((n) => n.target)]),
          [],
          name + " " + width,
        );
      }
    }
  }
  await tab.goto(base + "leaderboard.html?p=learn-r2");
  await tab.waitForSelector("#build-table > .table-wrap > table > tbody > tr");
  assert.equal(
    await tab
      .locator("#build-table > .table-wrap > table > tbody > tr")
      .count(),
    12,
  );
  await tab.selectOption("#summary-sort", "quality");
  assert.match(
    await tab.locator("#model-comparison tbody tr").first().innerText(),
    /Sol/,
  );
  await tab.selectOption("#model", "luna");
  assert.equal(
    await tab
      .locator("#build-table > .table-wrap > table > tbody > tr")
      .count(),
    6,
  );
  await tab.selectOption("#rep", "Neural");
  assert.equal(
    await tab
      .locator("#build-table > .table-wrap > table > tbody > tr")
      .count(),
    3,
  );
  await tab.selectOption("#sort", "loss");
  assert.match(
    await tab
      .locator("#build-table > .table-wrap > table > tbody > tr")
      .first()
      .innerText(),
    /7\.142/,
  );
  await tab.selectOption("#resource", "bytes");
  assert.match(await tab.locator("#pareto-table").innerText(), /31,033/);
  await tab.locator("#theme").click();
  assert.equal(await tab.locator("html").getAttribute("data-theme"), "dark");
  await tab.selectOption("#protocol", "mwis-r1");
  assert.equal(
    await tab
      .locator("#build-table > .table-wrap > table > tbody > tr")
      .count(),
    6,
  );
  await tab.selectOption("#version", "v1");
  await tab.selectOption("#protocol", "mixed-v7");
  assert.equal(
    await tab
      .locator("#build-table > .table-wrap > table > tbody > tr")
      .count(),
    4,
  );
  await tab.goto(base + "learning.html");
  await tab.selectOption("#curve-round", "learn-r1");
  await tab.selectOption("#curve-type", "streamCurve");
  assert.equal(await tab.locator("#curve-output tbody tr").count(), 5);
  await tab.goto(base + "efficiency.html");
  await tab.selectOption("#solver", "all_masks");
  assert.equal(await tab.locator("#scale-output tbody tr").count(), 12);
  await tab.goto(base + "index.html#profile");
  await tab.waitForURL("**/v1-preview.html#profile");
  await tab.goto(base + "leaderboard.html?p=learn-r2");
  await tab.waitForSelector("#build-table");
  assert.equal(await tab.locator("html").getAttribute("data-theme"), "dark");
  assert.deepEqual(
    (
      await new AxeBuilder({ page: tab })
        .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
        .analyze()
    ).violations.map((v) => v.id),
    [],
  );
  assert.deepEqual(errors, []);
  await browser.close();
  console.log(
    "Verified all 13 routes at 1440, 390 and 320px, WCAG A/AA automated checks, dark mode and evidence interactions.",
  );
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
