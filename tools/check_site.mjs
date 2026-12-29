/*
 * Does the browser build give the numbers the tested toolkit gives?
 *
 *   node tools/check_site.mjs site
 *
 * Starts the site's own Python engine, solves every bundled example in it, and
 * compares with the same call made by ordinary Python on this machine.
 */
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const site = resolve(process.argv[2] ?? "site");
const engine = join(site, "engine");
const manifest = JSON.parse(readFileSync(join(engine, "manifest.json"), "utf8"));
const read = (name) => new Uint8Array(readFileSync(join(engine, name.split("?")[0])));

const { loadPyodide } = await import(pathToFileURL(join(engine, "pyodide.mjs")));
const pyodide = await loadPyodide({ indexURL: engine });
pyodide.unpackArchive(read(manifest.numpy), "wheel");
pyodide.unpackArchive(read(manifest.app), "zip", { extractDir: "/home/pyodide" });

const script = `
import json, sys, time
sys.path.insert(0, "/home/pyodide")
from cmtool.ui.bridge import call
from cmtool.ui.model import PRESETS
out = {}
for name in PRESETS:
    params = json.loads(call("preset", json.dumps({"name": name})))["result"]
    started = time.time()
    solved = json.loads(call("solve", json.dumps(params)))["result"]
    seconds = time.time() - started
    f = solved["feasibility"]
    out[name] = {
        "seconds": seconds,
        "numbers": [
            solved["comparison"]["prbm"]["peak_torque_nmm"],
            solved["comparison"]["fea"]["peak_torque_nmm"],
            solved["comparison"]["fea"]["peak_strain"],
            solved["comparison"]["fea"]["path_offset_max_mm"],
            f["max_utilisation"],
            *[j["stiffness_nmm_per_rad"] for j in f["joints"].values()],
        ],
        "words": [f["binding_joint"], f["feasible"], f["why"]],
    }
result = json.dumps(out)
`;
const browser = JSON.parse(pyodide.runPython(script + "\nresult"));
const python = process.env.PYTHON ?? "python";
const native = JSON.parse(
  execFileSync(python, ["-c", script + "\nprint(result)"], { encoding: "utf8" })
);

let worst = 0;
for (const [name, here] of Object.entries(browser)) {
  const there = native[name];
  if (JSON.stringify(here.words) !== JSON.stringify(there.words)) {
    throw new Error(`${name}: ${here.words} is not ${there.words}`);
  }
  here.numbers.forEach((value, i) => {
    worst = Math.max(worst, Math.abs(value / there.numbers[i] - 1));
  });
  console.log(`${name}: ${here.seconds.toFixed(2)} s in the browser engine`);
}
console.log(`largest relative difference from native Python: ${worst.toExponential(1)}`);
if (worst > 1e-6) process.exit(1);
