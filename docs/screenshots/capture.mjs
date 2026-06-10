// Throwaway screenshot capture for the README. Run from docs/screenshots/:
//   npx --yes playwright@latest install chromium
//   node capture.mjs [baseUrl]
// Captures /, /equity, /failures, /live as full-page PNGs.
import { chromium } from "playwright";

const base = process.argv[2] ?? "https://dashboard-three-kappa-58.vercel.app";
const pages = [
  ["/", "overview.png"],
  ["/equity", "equity.png"],
  ["/failures", "failures.png"],
  ["/live", "live.png"],
];

const browser = await chromium.launch();
const ctx = await browser.newContext({
  viewport: { width: 1280, height: 900 },
  deviceScaleFactor: 2,
  colorScheme: "dark",
});
const page = await ctx.newPage();
for (const [path, file] of pages) {
  await page.goto(base + path, { waitUntil: "networkidle", timeout: 60000 });
  await page.waitForTimeout(1200); // let charts animate in
  await page.screenshot({ path: file, fullPage: true });
  console.log("wrote", file);
}
await browser.close();
