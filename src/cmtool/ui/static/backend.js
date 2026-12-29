/*
 * Where the numbers come from. The page asks for things by name and gets plain
 * data back, from one of two places running the same Python:
 *
 *   local    `cmtool ui` on this machine, over HTTP
 *   browser  the same package inside Pyodide, in a worker, so the page never freezes
 *
 * Exposes window.CmtoolBackend = { mode, call(name, payload), ready, onStage(fn) }.
 */
(function () {
  "use strict";

  var tag = document.querySelector('meta[name="cmtool-mode"]');
  var mode = tag && tag.content === "browser" ? "browser" : "local";
  var listeners = [];

  function stage(text, fraction) {
    listeners.forEach(function (fn) { fn(text, fraction); });
  }

  function unwrap(reply) {
    if (!reply.ok) throw new Error(reply.error);
    return reply.result;
  }

  var backend = {
    mode: mode,
    onStage: function (fn) { listeners.push(fn); },
  };

  if (mode === "local") {
    backend.ready = Promise.resolve();
    backend.call = function (name, payload) {
      return fetch("api/call/" + name, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload || {}),
      }).then(function (response) {
        if (!response.ok) throw new Error("The local server answered " + response.status + ".");
        return response.json();
      }, function () {
        throw new Error("The local server is not answering. Is `cmtool ui` still running?");
      }).then(unwrap);
    };
  } else {
    var waiting = {};
    var next = 1;
    var worker = null;
    var failed = null;
    var settle;
    backend.ready = new Promise(function (resolve, reject) {
      settle = { resolve: resolve, reject: reject };
    });
    /* Nobody may be listening yet when this rejects. */
    backend.ready.catch(function () {});

    var fail = function (message) {
      failed = new Error(message);
      settle.reject(failed);
      Object.keys(waiting).forEach(function (id) { waiting[id].reject(failed); });
      waiting = {};
    };

    var start = function () {
      if (worker || failed) return;
      try {
        worker = new Worker("static/worker.js", { type: "module" });
      } catch (error) {
        fail("This browser cannot run the solver. The example above still plays.");
        return;
      }
      worker.onerror = function () {
        fail("The solver could not start in this browser. The example above still plays.");
      };
      worker.onmessage = function (event) {
        var message = event.data;
        if (message.type === "stage") return stage(message.text, message.fraction);
        if (message.type === "ready") return settle.resolve();
        if (message.type === "failed") return fail(message.error);
        var job = waiting[message.id];
        delete waiting[message.id];
        if (!job) return undefined;
        try {
          job.resolve(unwrap(JSON.parse(message.reply)));
        } catch (error) {
          job.reject(error);
        }
        return undefined;
      };
    };

    backend.start = start;
    backend.call = function (name, payload) {
      start();
      if (failed) return Promise.reject(failed);
      return new Promise(function (resolve, reject) {
        var id = next++;
        waiting[id] = { resolve: resolve, reject: reject };
        worker.postMessage({ id: id, name: name, payload: JSON.stringify(payload || {}) });
      });
    };
  }

  window.CmtoolBackend = backend;
})();
