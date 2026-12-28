/*
 * The toolkit's own Python, running in the visitor's browser.
 *
 * Everything loaded here is served from this site: the Python interpreter
 * (Pyodide), numpy, and a zip holding cmtool, its configs and PyYAML. Nothing is
 * sent anywhere. `../engine/manifest.json` is written by tools/build_site.py.
 */
const engine = new URL("../engine/", import.meta.url);
const queue = [];
let call = null;

/*
 * The interpreter is a 9 MB file that packs down to 3.5 MB. Not every host compresses
 * .wasm, so the site carries a packed copy and unpacks it here on the way in.
 */
if (typeof DecompressionStream === "function") {
  const plain = self.fetch.bind(self);
  self.fetch = async (resource, options) => {
    const url = String(resource.url ?? resource);
    if (!url.endsWith("/pyodide.asm.wasm")) return plain(resource, options);
    const packed = await plain(url + ".gz", options);
    if (!packed.ok) return plain(resource, options);
    return new Response(packed.body.pipeThrough(new DecompressionStream("gzip")), {
      headers: { "Content-Type": "application/wasm" },
    });
  };
}

function stage(text, fraction) {
  self.postMessage({ type: "stage", text, fraction });
}

function answer({ id, name, payload }) {
  self.postMessage({ id, reply: call(name, payload) });
}

self.onmessage = (event) => {
  if (call) answer(event.data);
  else queue.push(event.data);
};

async function boot() {
  stage("Loading Python", 0.05);
  const manifest = await (await fetch(new URL("manifest.json", engine))).json();
  /* Fetch the big pieces side by side, so the browser cache is warm for the loader. */
  const early = [manifest.numpy, manifest.app].map((name) =>
    fetch(new URL(name, engine)).then((response) => {
      if (!response.ok) throw new Error(name + ": " + response.status);
      return response.arrayBuffer();
    })
  );
  const { loadPyodide } = await import(new URL("pyodide.mjs", engine));
  const pyodide = await loadPyodide({ indexURL: engine.href });
  stage("Loading numpy", 0.6);
  const [numpy, app] = await Promise.all(early);
  pyodide.unpackArchive(numpy, "wheel");
  pyodide.unpackArchive(app, "zip", { extractDir: "/home/pyodide" });
  stage("Starting the solver", 0.85);
  pyodide.runPython(
    "import os, sys\n" +
      "os.environ['CMTOOL_COMMIT'] = " + JSON.stringify(manifest.commit) + "\n" +
      "sys.path.insert(0, '/home/pyodide')\n" +
      "from cmtool.ui.bridge import call\n"
  );
  call = pyodide.globals.get("call");
  self.postMessage({ type: "ready" });
  queue.splice(0).forEach(answer);
}

boot().catch((error) => {
  console.error(error);
  self.postMessage({
    type: "failed",
    error: "The solver could not load. Check the connection and reload the page. " +
      "The example above still plays.",
  });
});
