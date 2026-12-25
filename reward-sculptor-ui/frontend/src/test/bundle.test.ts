// @vitest-environment node
import path from "node:path";

import { build, type Rollup } from "vite";
import { beforeAll, expect, test } from "vitest";

/** Libraries that only some screens need. */
const HEAVY = /node_modules\/(three|recharts|d3-[a-z]+|react-window|monaco-editor|@monaco-editor\/[a-z]+)\//;

let output: Rollup.RollupOutput["output"];

beforeAll(async () => {
  const root = path.resolve(__dirname, "../..");
  const result = await build({
    root,
    configFile: path.join(root, "vite.config.ts"),
    logLevel: "silent",
    // Minifying does not change which chunk imports which.
    build: { write: false, minify: false, reportCompressedSize: false },
  });
  output = (result as Rollup.RollupOutput).output;
}, 300_000);

/** Heavy libraries that load together with the chunks `start` selects. */
function heavyLibraries(start: (chunk: Rollup.OutputChunk) => boolean): string[] {
  const chunks = output.filter((item) => item.type === "chunk");
  const queue = chunks.filter(start);
  expect(queue).not.toHaveLength(0);
  const seen = new Set(queue);
  // A Set visits members added during iteration, so this walks every static import.
  for (const chunk of seen) {
    for (const name of chunk.imports) {
      const next = chunks.find((item) => item.fileName === name);
      if (next) seen.add(next);
    }
  }
  const found = [...seen]
    .flatMap((chunk) => chunk.moduleIds)
    .flatMap((id) => HEAVY.exec(id)?.[1] ?? []);
  return [...new Set(found)].sort();
}

test("the first load has no 3D, chart, editor or list library", () => {
  expect(heavyLibraries((chunk) => chunk.isEntry)).toEqual([]);
});

test("the Training and Results tabs do not bring in the chart library", () => {
  expect(heavyLibraries((chunk) => chunk.name === "RunsTab"))
    .toEqual(["react-window"]);
  expect(heavyLibraries((chunk) => chunk.name === "ReportsTab")).toEqual([]);
});

test("the heavy libraries are still in the build, each behind an import()", () => {
  const all = heavyLibraries(() => true);
  expect(all).toEqual(expect.arrayContaining(
    ["@monaco-editor/react", "react-window", "recharts", "three"]));
});

test("no stylesheet from another host can block the first paint", () => {
  const html = output.find((item) => item.fileName === "index.html");
  const source = String((html as Rollup.OutputAsset).source);
  const links = source.match(/<link\b[^>]*>/g) ?? [];
  const external = links.filter((tag) =>
    /rel="stylesheet"/.test(tag) && /href="(https?:)?\/\//.test(tag));
  expect(external).not.toHaveLength(0);
  for (const tag of external) expect(tag).toContain('media="print"');
});
