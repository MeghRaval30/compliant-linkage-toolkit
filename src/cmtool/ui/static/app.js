/*
 * The page. Every number shown comes from the backend (see backend.js), which runs
 * the same convert / simulate / build_scene path as the command line. What is done
 * here is drawing, and reading link lengths off a joint while it is dragged.
 */
(function () {
  "use strict";

  var S = window.CmtoolScene;
  var B = window.CmtoolBackend;
  var $ = function (id) { return document.getElementById(id); };
  var REPO = "https://github.com/MeghRaval30/compliant-linkage-toolkit";

  var meta = null;      /* examples, defaults, assumed values, drawing style */
  var params = null;    /* the design being edited */
  var quick = null;     /* pins and springs only: fast, follows a drag */
  var full = null;      /* with the beam model */
  var flex = null;      /* first-order matrices */
  var version = 0;      /* goes up on every edit, so stale answers are dropped */
  var position = 0.5;   /* where in the swing the drawing is, 0 to 1 */
  var playing = false;
  var dragging = null;
  var box = null;       /* visible area in mm, [x0, y0, x1, y1] */
  var outline = false;
  var trueWidth = false;
  var flexView = { joint: null, at: "middle", kind: "stiffness" };

  /* ------------------------------------------------------------ controls */

  var GROUPS = [
    { title: "Link lengths", fields: [
      { id: "ground_mm", label: "Ground, A to D", unit: "mm", min: 10, max: 150, step: 0.5 },
      { id: "input_mm", label: "Input, A to B", unit: "mm", min: 10, max: 150, step: 0.5 },
      { id: "coupler_mm", label: "Coupler, B to C", unit: "mm", min: 10, max: 150, step: 0.5 },
      { id: "output_mm", label: "Output, C to D", unit: "mm", min: 10, max: 150, step: 0.5 },
    ] },
    { title: "Motion", fields: [
      { id: "input_angle_deg", label: "Input angle as printed", unit: "°", min: 0, max: 180, step: 1 },
      { id: "swing_deg", label: "Input swing, end to end", unit: "°", min: 2, max: 90, step: 1 },
    ] },
    { title: "Flexures and material", fields: [
      { id: "thickness_mm", label: "Flexure thickness", unit: "mm", min: 0.2, max: 2, step: 0.05, assumed: true },
      { id: "youngs_modulus_mpa", label: "Young's modulus", unit: "MPa", min: 500, max: 10000, step: 50, assumed: true },
      { id: "allowable_strain", label: "Allowable strain", unit: "%", min: 0.1, max: 5, step: 0.05, scale: 100, assumed: true },
    ] },
    { title: "More options", closed: true, fields: [
      { id: "flexure_length_mm", label: "Same length for all flexures", unit: "mm", min: 1, max: 60, step: 0.5, empty: "auto" },
      { id: "width_mm", label: "Part depth", unit: "mm", min: 1, max: 20, step: 0.5, assumed: true },
      { id: "strain_safety_factor", label: "Safety factor on strain", unit: "", min: 1, max: 4, step: 0.1 },
      { id: "coupler_x_mm", label: "Tracked point P, x", unit: "mm", min: -150, max: 250, step: 0.5 },
      { id: "coupler_y_mm", label: "Tracked point P, y", unit: "mm", min: -150, max: 250, step: 0.5 },
    ] },
  ];
  var FIELDS = {};

  function node(name, attributes, text) {
    var el = document.createElement(name);
    Object.keys(attributes || {}).forEach(function (k) { el.setAttribute(k, attributes[k]); });
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function tidy(value, step) {
    var digits = step >= 1 ? 1 : 2;
    return String(Number(Number(value).toFixed(digits)));
  }

  function buildControls() {
    GROUPS.forEach(function (group) {
      var wrap = group.closed ? node("details", { class: "group" }) : node("fieldset", { class: "group" });
      wrap.appendChild(node(group.closed ? "summary" : "legend", {}, group.title));
      group.fields.forEach(function (field) {
        FIELDS[field.id] = field;
        var row = node("div", { class: "field" });
        var label = node("label", { for: field.id }, field.label);
        if (field.assumed) {
          field.badge = node("span", { class: "badge", id: field.id + "-badge" });
          label.appendChild(field.badge);
        }
        var number = node("input", {
          type: "text", inputmode: "decimal", id: field.id, "aria-describedby": field.id + "-unit",
        });
        if (field.empty) number.setAttribute("placeholder", field.empty);
        var range = node("input", {
          type: "range", min: field.min, max: field.max, step: field.step,
          "aria-label": field.label, tabindex: "-1",
        });
        var value = node("span", { class: "value" });
        value.appendChild(number);
        value.appendChild(node("span", { class: "unit", id: field.id + "-unit" }, field.unit));
        row.appendChild(label);
        row.appendChild(value);
        row.appendChild(range);
        field.number = number;
        field.range = range;
        number.addEventListener("input", function () { typed(field, number.value); });
        number.addEventListener("blur", showParams);
        number.addEventListener("keydown", function (event) {
          var way = event.key === "ArrowUp" ? 1 : event.key === "ArrowDown" ? -1 : 0;
          if (!way || shown(field) === "") return;
          event.preventDefault();
          var next = Number(shown(field)) + way * field.step * (event.shiftKey ? 10 : 1);
          number.value = tidy(Math.max(field.min > 0 ? Math.min(field.min, field.step) : -1e9, next), field.step);
          typed(field, number.value);
        });
        range.addEventListener("input", function () { typed(field, range.value); showParams(); });
        wrap.appendChild(row);
      });
      if (group.closed) {
        var flip = node("button", { type: "button", id: "flip" }, "Flip the linkage over");
        flip.addEventListener("click", function () { edit({ branch: -params.branch }); fit(); });
        wrap.appendChild(flip);
      }
      $("groups").appendChild(wrap);
    });
  }

  /* What a field displays: the typed value, else the assumed one, else nothing. */
  function shown(field) {
    var value = params[field.id];
    if (value === null || value === undefined) value = field.assumed ? meta.assumed[field.id] : "";
    return value === "" ? "" : tidy(value * (field.scale || 1), field.step);
  }

  function typed(field, text) {
    var clean = String(text).trim().replace(",", ".");
    var bad = clean !== "" && !isFinite(Number(clean));
    field.number.setAttribute("aria-invalid", bad ? "true" : "false");
    var change = {};
    if (clean === "") {
      /* Emptying a field that has a default goes back to it. */
      if (!field.assumed && !field.empty) return refuse(field.label + " is empty. Type a number.");
      change[field.id] = null;
    } else if (bad) {
      return refuse(field.label + " has to be a number.");
    } else {
      change[field.id] = Number(clean) / (field.scale || 1);
    }
    return edit(change);
  }

  function showParams() {
    Object.keys(FIELDS).forEach(function (id) {
      var field = FIELDS[id];
      var text = shown(field);
      if (document.activeElement !== field.number) {
        field.number.value = text;
        field.number.setAttribute("aria-invalid", "false");
      }
      field.range.value = text === "" ? field.min : text;
      if (field.badge) {
        var own = params[id] !== null && params[id] !== undefined;
        field.badge.textContent = own ? "your value" : "assumed";
        field.badge.className = own ? "badge own" : "badge";
      }
    });
  }

  /* ------------------------------------------------------------- solving */

  var busy = false;
  var pending = null;
  var settleTimer = null;

  function edit(change, keepExample) {
    params = Object.assign({}, params, change, { arc_start_deg: null, arc_end_deg: null });
    if (!keepExample) $("preset").value = "";
    version += 1;
    showParams();
    ask();
    return undefined;
  }

  /* One request at a time, always for the newest design. While a joint is being
   * dragged only the quick model runs; the beam model follows once things rest. */
  function ask() {
    clearTimeout(settleTimer);
    pending = { version: version, params: params, solvers: ["rigid", "prbm"] };
    pump();
    settleTimer = setTimeout(function () {
      pending = { version: version, params: params, solvers: ["rigid", "prbm", "fea"] };
      pump();
      remember();
    }, 300);
  }

  function pump() {
    if (busy || !pending) return;
    var job = pending;
    pending = null;
    busy = true;
    var whole = job.solvers.length === 3;
    if (whole) say("Running the beam model");
    var started = performance.now();
    B.call("solve", Object.assign({}, job.params, { solvers: job.solvers })).then(function (result) {
      /* Mid-drag the design has always moved on by the time an answer is back.
       * Show it anyway: a joint 60 ms behind the finger beats one that waits. */
      if (job.version !== version && !(dragging && !whole)) return undefined;
      if (!whole) {
        quick = result;
        full = null;
        if (!dragging) fit();
        renderAll();
        return undefined;
      }
      full = result;
      quick = result;
      fit();
      renderAll();
      var seconds = (performance.now() - started) / 1000;
      say("Both models solved" + (seconds > 0.05 ? " in " + seconds.toFixed(1) + " s" : "") + (B.mode === "browser" ? ", in your browser" : ""));
      return B.call("flexures", job.params).then(function (answer) {
        if (job.version !== version) return;
        flex = answer;
        renderFlexures();
      });
    }).catch(function (error) {
      if (job.version === version) refuse(error.message, whole);
    }).then(function () {
      busy = false;
      pump();
    });
  }

  function say(text) {
    $("status").textContent = text;
    $("status").className = "status";
  }

  function refuse(message, beamOnly) {
    clearTimeout(settleTimer);
    var partial = beamOnly && quick && !full;
    $("verdict").className = "verdict stop";
    $("verdict-title").textContent = partial ? "The beam model could not solve this" : "This design does not work yet";
    $("verdict-why").textContent = message;
    say(partial ? "Showing the pseudo-rigid-body result only" : "The drawing shows the last design that worked");
  }

  function active() { return full || quick; }

  /* ------------------------------------------------------------- drawing */

  function lerp(a, b, f) { return a + (b - a) * f; }

  /* Blend two solved states for smooth playback. Display only: every readout and
   * chart uses solved states. */
  function blend(first, second, f) {
    var line = function (p, q) {
      return p.map(function (v, i) { return [lerp(v[0], q[i][0], f), lerp(v[1], q[i][1], f)]; });
    };
    var out = { output: [lerp(first.output[0], second.output[0], f), lerp(first.output[1], second.output[1], f)], links: {} };
    Object.keys(first.links).forEach(function (k) { out.links[k] = line(first.links[k], second.links[k]); });
    if (first.flexures) {
      out.flexures = {};
      out.strain = {};
      Object.keys(first.flexures).forEach(function (k) {
        out.flexures[k] = line(first.flexures[k], second.flexures[k]);
        out.strain[k] = first.strain[k].map(function (v, i) { return lerp(v, second.strain[k][i], f); });
      });
    }
    return out;
  }

  function at(scene) {
    var last = scene.input_angles_deg.length - 1;
    var x = position * last;
    var i = Math.min(Math.floor(x), last - 1);
    return { i: i, f: x - i, nearest: Math.round(x) };
  }

  /* Fit the drawing to the sheet, leaving room to drag and to label. */
  function fit() {
    var result = active();
    if (!result) return;
    var b = result.scene.bounds_mm;
    var rect = $("sheet").getBoundingClientRect();
    var aspect = rect.width / Math.max(rect.height, 1) || 1.5;
    var w = (b[2] - b[0]) * 1.22;
    var h = (b[3] - b[1]) * 1.26;
    if (w / h < aspect) w = h * aspect; else h = w / aspect;
    var cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
  }

  /* A real 10 mm grid, so size can be read straight off the drawing. */
  function grid(svg) {
    var layer = S.el("g", { class: "mm-grid" });
    var step = box[2] - box[0] > 260 ? 20 : 10;
    var x, y;
    for (x = Math.ceil(box[0] / step) * step; x <= box[2]; x += step) {
      layer.appendChild(S.el("line", { x1: x, x2: x, y1: box[1], y2: box[3] }));
    }
    var flip = box[1] + box[3];
    for (y = Math.ceil(box[1] / step) * step; y <= box[3]; y += step) {
      layer.appendChild(S.el("line", { x1: box[0], x2: box[2], y1: flip - y, y2: flip - y }));
    }
    svg.insertBefore(layer, svg.firstChild);
    var unit = (box[2] - box[0]) / Math.max($("sheet").clientWidth, 1);
    var text = S.el("text", { x: box[0] + 12 * unit, y: box[3] - 12 * unit, "font-size": 13 * unit, class: "grid-label" });
    text.textContent = "one square is " + step + " mm";
    svg.appendChild(text);
  }

  function draw() {
    var result = active();
    if (!result || !box) return;
    var scene = result.scene;
    var where = at(scene);
    var models = {};
    Object.keys(scene.models).forEach(function (key) {
      var m = scene.models[key];
      models[key] = Object.assign({}, m, m.frames
        ? { frames: [blend(m.frames[where.i], m.frames[where.i + 1], where.f)] } : {});
    });
    var picture = Object.assign({}, scene, { bounds_mm: box, models: models });
    S.drawMechanism($("view"), picture, meta.style, 0, {
      host: $("sheet"),
      show: { fea: true, paths: true, rigid: outline || !full, prbm: false, trueScale: trueWidth },
      solid: full ? null : "rigid",
      pathOnly: outline ? null : ["rigid"],
      linkWidthMm: Math.min(3.6, scene.link_width_mm) * Math.max(1, (box[2] - box[0]) / 190),
      marks: false,
      flexureEdge: (box[2] - box[0]) / 260,
    });
    $("view").style.aspectRatio = "auto";
    grid($("view"));
    placeHandles(models);
    var angle = lerp(scene.input_angles_deg[where.i], scene.input_angles_deg[where.i + 1], where.f);
    var away = lerp(scene.input_sweep_deg[where.i], scene.input_sweep_deg[where.i + 1], where.f);
    $("angle").textContent = angle.toFixed(1) + "°, " +
      (Math.abs(away) < 0.05 ? "as printed" : (away > 0 ? "+" : "−") + Math.abs(away).toFixed(1) + "° from as printed");
    $("slider").value = String(position);
    $("slider").setAttribute("aria-valuetext", $("angle").textContent);
  }

  /* ------------------------------------------------------------- handles */

  /* The joints live in their own layer: the drawing underneath is rebuilt every
   * frame, and rebuilding a node that has the pointer or the focus would drop it. */
  var HANDLES = {
    B: "Joint B, between input and coupler",
    C: "Joint C, between coupler and output",
    D: "Joint D, on the ground. It moves along the base line only",
    P: "Tracked point P, on the coupler",
  };
  var handles = {};

  function buildHandles() {
    ["A", "B", "C", "D", "P"].forEach(function (name) {
      var movable = name !== "A";
      var g = S.el("g", movable
        ? { class: "handle", tabindex: "0", role: "button", "aria-label": HANDLES[name] + ". Use the arrow keys to move it." }
        : { class: "fixed" });
      var parts = {
        g: g,
        hit: S.el("circle", { fill: "transparent" }),
        ring: S.el("circle", { class: "ring" }),
        label: S.el("text", { class: "joint-label" }),
      };
      parts.label.textContent = name;
      g.appendChild(parts.hit);
      g.appendChild(parts.ring);
      g.appendChild(parts.label);
      $("handles").appendChild(g);
      handles[name] = parts;
      if (!movable) return;
      g.addEventListener("pointerdown", function (event) { grab(event, name); });
      g.addEventListener("keydown", function (event) { nudge(event, name); });
      g.addEventListener("focus", function () { if (g.matches(":focus-visible")) toPrinted(); });
    });
  }

  function printed() {
    var a = params.input_angle_deg * Math.PI / 180;
    var bx = params.input_mm * Math.cos(a), by = params.input_mm * Math.sin(a);
    return { A: [0, 0], B: [bx, by], D: [params.ground_mm, 0], P: [params.coupler_x_mm, params.coupler_y_mm] };
  }

  /* Joint positions as solved, at the drawn pose. */
  function solvedJoints(models) {
    var pins = (models.rigid || models.prbm).frames[0].links;
    return { A: pins.input[0], B: pins.input[1], C: pins.output[0], D: pins.output[1],
             P: (models.fea || models.rigid).frames[0].output };
  }

  var lastJoints = null;
  var held = {};

  function placeHandles(models) {
    var svg = $("handles");
    svg.setAttribute("viewBox", box[0] + " " + box[1] + " " + (box[2] - box[0]) + " " + (box[3] - box[1]));
    var unit = (box[2] - box[0]) / Math.max(svg.clientWidth, 1);
    var flip = box[1] + box[3];
    var joints = solvedJoints(models);
    var middle = [(joints.A[0] + joints.C[0]) / 2, (joints.A[1] + joints.C[1]) / 2];
    lastJoints = joints;
    /* A held joint sticks to the pointer; the links follow as soon as they are solved. */
    if (dragging) joints = Object.assign({}, joints, held);
    Object.keys(handles).forEach(function (name) {
      var h = handles[name];
      var p = joints[name];
      var away = [p[0] - middle[0], p[1] - middle[1]];
      var size = Math.hypot(away[0], away[1]) || 1;
      [h.hit, h.ring].forEach(function (c) { c.setAttribute("cx", p[0]); c.setAttribute("cy", flip - p[1]); });
      h.hit.setAttribute("r", 22 * unit);
      h.ring.setAttribute("r", (name === "P" ? 6 : 9) * unit);
      h.ring.setAttribute("stroke-width", 2 * unit);
      h.label.setAttribute("x", p[0] + away[0] / size * 24 * unit);
      h.label.setAttribute("y", flip - p[1] - away[1] / size * 24 * unit + 5 * unit);
      h.label.setAttribute("font-size", 16 * unit);
    });
  }

  function toPrinted() {
    pause();
    position = 0.5;
    draw();
    crosshairs();
  }

  /* Read the new link lengths off the joint positions; the solver does the rest. */
  function moveJoint(name, x, y, start) {
    var p = Object.assign(printed(), { C: start.C });
    if (name === "D") y = 0;
    p[name] = [x, y];
    var gap = function (a, b) { return Math.hypot(p[a][0] - p[b][0], p[a][1] - p[b][1]); };
    var round = function (v) { return Math.round(v * 100) / 100; };
    if (name === "P") return edit({ coupler_x_mm: round(x), coupler_y_mm: round(y) });
    if (name === "D" && x < 1) return undefined;
    var side = (p.D[0] - p.B[0]) * (p.C[1] - p.B[1]) - (p.D[1] - p.B[1]) * (p.C[0] - p.B[0]);
    return edit({
      ground_mm: round(gap("A", "D")), input_mm: round(gap("A", "B")),
      coupler_mm: round(gap("B", "C")), output_mm: round(gap("C", "D")),
      input_angle_deg: round(Math.atan2(p.B[1], p.B[0]) * 180 / Math.PI),
      branch: side >= 0 ? 1 : -1,
    });
  }

  function pointer(event) {
    var svg = $("handles");
    var pt = svg.createSVGPoint();
    pt.x = event.clientX;
    pt.y = event.clientY;
    var at_ = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [at_.x, box[1] + box[3] - at_.y];
  }

  function grab(event, name) {
    if (!B.live) return;
    event.preventDefault();
    toPrinted();
    var g = handles[name].g;
    var from = pointer(event);
    var start = lastJoints;
    var origin = start[name].slice();
    dragging = name;
    g.setPointerCapture(event.pointerId);
    g.classList.add("held");
    $("drag-hint").classList.add("used");
    var move = function (ev) {
      var now = pointer(ev);
      var target = [origin[0] + now[0] - from[0], name === "D" ? 0 : origin[1] + now[1] - from[1]];
      held = {};
      held[name] = target;
      moveJoint(name, target[0], target[1], start);
      draw();
    };
    var drop = function () {
      g.removeEventListener("pointermove", move);
      g.removeEventListener("pointerup", drop);
      g.removeEventListener("pointercancel", drop);
      g.classList.remove("held");
      dragging = null;
      held = {};
      fit();
      draw();
    };
    g.addEventListener("pointermove", move);
    g.addEventListener("pointerup", drop);
    g.addEventListener("pointercancel", drop);
  }

  function nudge(event, name) {
    var step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (!step || !B.live) return;
    event.preventDefault();
    var size = event.shiftKey ? 5 : 1;
    var start = lastJoints;
    moveJoint(name, start[name][0] + step[0] * size, start[name][1] + step[1] * size, start);
  }

  /* ------------------------------------------------------------- playback */

  var phase = 0;
  var lastTick = 0;

  function tick(now) {
    if (!playing) return;
    /* Ease in and out like a hand working the lever, and never jump: a flexure
     * mechanism cannot snap from one end of its swing to the other. */
    phase += Math.min(now - lastTick, 100) / 3200;
    lastTick = now;
    position = 0.5 + 0.5 * Math.sin(phase * 2 * Math.PI);
    draw();
    crosshairs();
    requestAnimationFrame(tick);
  }

  function play() {
    if (playing) return;
    playing = true;
    phase = Math.asin(Math.max(-1, Math.min(1, position * 2 - 1))) / (2 * Math.PI);
    lastTick = performance.now();
    $("play").setAttribute("aria-label", "Pause");
    $("play").classList.add("on");
    requestAnimationFrame(tick);
  }

  function pause() {
    playing = false;
    $("play").setAttribute("aria-label", "Play");
    $("play").classList.remove("on");
  }

  /* ------------------------------------------------------------- results */

  function renderAll() {
    showVerdict();
    showKey();
    showComparison();
    showJoints();
    draw();
    charts();
    reachTables();
  }

  function showVerdict() {
    var r = active();
    var f = r.feasibility;
    var beam = r.comparison.fea;
    var over = f.feasible && beam && beam.strain_margin !== null && beam.strain_margin < 1;
    var title = !f.feasible ? "Cannot be built like this" : over ? "Over the strain limit in the beam model" : "Can be built";
    var why = f.why;
    if (over) {
      why = "The sizing rule passes, but the beam model finds " + (beam.peak_strain * 100).toFixed(2) +
        "% strain at joint " + beam.peak_strain_joint + ", above the limit of " +
        (r.used.allowable_strain * 100).toFixed(2) + "%. Reduce the swing or raise the safety factor.";
    } else if (f.feasible && r.is_physical === false) {
      why += " This rests on an " + (params.allowable_strain === null || params.allowable_strain === undefined ? "assumed" : "unverified") +
        " strain limit of " + (r.used.allowable_strain * 100).toFixed(2) + "%.";
    }
    $("verdict").className = "verdict " + (f.feasible && !over ? "go" : "stop");
    $("verdict-title").textContent = title;
    $("verdict-why").textContent = why;
  }

  function swatch(key) {
    var s = meta.style.series[key];
    return '<i class="line" style="border-top:3px ' + (s.dash ? "dashed" : "solid") + " " +
      S.colourOf(meta.style, key, $("sheet")) + '"></i>';
  }

  function showKey() {
    var ramp = S.ramp(meta.style, $("sheet"));
    var limit = (active().used.allowable_strain * 100).toFixed(2) + "%";
    $("key").innerHTML =
      "<span>" + swatch("fea") + "path, beam model</span>" +
      "<span>" + swatch("rigid") + "path with pins</span>" +
      '<span>strain 0 <i class="ramp" style="background:linear-gradient(90deg,' + ramp.join(",") + ')"></i> ' + limit + "</span>" +
      '<button type="button" id="t-outline" aria-pressed="' + outline + '">Show pin-jointed outline</button>' +
      '<button type="button" id="t-width" aria-pressed="' + trueWidth + '">Draw flexures at true thickness</button>' +
      "<span>Links are drawn slimmer than in the model (8 mm).</span>";
    $("t-outline").onclick = function () { outline = !outline; showKey(); draw(); $("t-outline").focus(); };
    $("t-width").onclick = function () { trueWidth = !trueWidth; showKey(); draw(); $("t-width").focus(); };
  }

  function table(id, head, rows) {
    var html = "<thead><tr>" + head.map(function (h) { return '<th scope="col">' + h + "</th>"; }).join("") + "</tr></thead><tbody>";
    rows.forEach(function (row) {
      html += "<tr" + (row.cls ? ' class="' + row.cls + '"' : "") + ">" + row.cells.map(function (c, i) {
        return i ? "<td>" + c + "</td>" : '<th scope="row">' + c + "</th>";
      }).join("") + "</tr>";
    });
    $(id).innerHTML = html + "</tbody>";
  }

  /* A table wider than the screen scrolls sideways; let the keyboard reach it too. */
  function reachTables() {
    Array.prototype.forEach.call(document.querySelectorAll(".scroll"), function (box_) {
      if (box_.scrollWidth > box_.clientWidth + 1) {
        box_.setAttribute("tabindex", "0");
        box_.setAttribute("role", "group");
        box_.setAttribute("aria-label", "Table, scrolls sideways");
      } else {
        ["tabindex", "role", "aria-label"].forEach(function (a) { box_.removeAttribute(a); });
      }
    });
  }

  function showComparison() {
    var c = active().comparison;
    var p = c.prbm, b = c.fea;
    var wait = '<span class="wait">running</span>';
    var gap = function (key) {
      if (!b || !p[key]) return b ? "" : wait;
      var d = 100 * (p[key] / b[key] - 1);
      return (d > 0 ? "+" : "−") + Math.abs(d).toFixed(1) + "%";
    };
    table("compare", ["Quantity", "Pseudo-rigid-body", "Beam model", "Difference"], [
      { cells: ["Peak input torque", p.peak_torque_nmm.toFixed(1) + " N·mm", b ? b.peak_torque_nmm.toFixed(1) + " N·mm" : wait, gap("peak_torque_nmm")] },
      { cells: ["Peak strain", (p.peak_strain * 100).toFixed(2) + "%, joint " + p.peak_strain_joint,
        b ? (b.peak_strain * 100).toFixed(2) + "%, joint " + b.peak_strain_joint : wait, gap("peak_strain")] },
      { cells: ["Largest offset from the pin-jointed path", (p.path_offset_max_mm || 0).toFixed(3) + " mm",
        b ? b.path_offset_max_mm.toFixed(3) + " mm" : wait, ""] },
    ]);
  }

  function showJoints() {
    var f = active().feasibility;
    table("joints", ["Joint", "Turns, end to end", "Flexure length", "Shortest that survives", "Longest that fits", "Room used", "Spring stiffness"],
      Object.keys(f.joints).map(function (name) {
        var j = f.joints[name];
        return {
          cls: (name === f.binding_joint ? "tight" : "") + (j.feasible ? "" : " bad"),
          cells: [name + (name === f.binding_joint ? " (tightest)" : ""), j.excursion_deg.toFixed(1) + "°", j.length_mm.toFixed(1) + " mm",
            j.min_length_strain_mm.toFixed(1) + " mm", j.max_length_geometric_mm.toFixed(1) + " mm",
            (j.utilisation * 100).toFixed(0) + "%", j.stiffness_nmm_per_rad.toFixed(1) + " N·mm/rad"],
        };
      }));
  }

  function charts() {
    if (!full) {
      ["torque", "offset", "strain"].forEach(function (id) { $(id).classList.add("stale"); });
      return;
    }
    ["torque", "offset", "strain"].forEach(function (id) { $(id).classList.remove("stale"); });
    crosshairs();
  }

  function crosshairs() {
    if (!full) return;
    var scene = full.scene;
    var i = at(scene).nearest;
    var options = function (id) { return { host: $(id), width: $(id).clientWidth || 360, ratio: 0.5, tags: false }; };
    S.drawTorque($("torque"), scene, meta.style, i, options("torque"));
    S.drawDeviation($("offset"), scene, meta.style, i, options("offset"));
    S.drawStrain($("strain"), scene, meta.style, i, Object.assign(options("strain"), { limitLabel: "strain limit" }));
    var item = function (key, text) { return "<span>" + swatch(key) + text + "</span>"; };
    var m = scene.models;
    $("torque-live").innerHTML = item("prbm", "pseudo-rigid-body " + Math.abs(m.prbm.torque_nmm[i]).toFixed(1)) +
      item("fea", "beam " + Math.abs(m.fea.torque_nmm[i]).toFixed(1));
    $("offset-live").innerHTML = item("prbm", "pseudo-rigid-body " + m.prbm.deviation_mm[i].toFixed(3)) +
      item("fea", "beam " + m.fea.deviation_mm[i].toFixed(3));
    var ramp = S.ramp(meta.style, $("strain"));
    $("strain-live").innerHTML = scene.joints.map(function (j, n) {
      return '<span><i class="line" style="width:14px;border-top:3px solid ' + ramp[Math.min(n + 1, ramp.length - 1)] + '"></i>' + j + " " + (Math.max.apply(null, m.fea.frames[i].strain[j]) * 100).toFixed(2) + "</span>";
    }).join("");
  }

  function wireCharts() {
    ["torque", "offset", "strain"].forEach(function (id) {
      var svg = $(id);
      var scrub = function (event) {
        if (!full || (event.type === "pointermove" && event.pointerType !== "mouse" && !event.buttons)) return;
        var r = svg.getBoundingClientRect();
        var scale = r.width / svg.viewBox.baseVal.width;
        var left = r.left + 56 * scale, right = r.right - 16 * scale;
        pause();
        position = Math.max(0, Math.min(1, (event.clientX - left) / (right - left)));
        draw();
        crosshairs();
      };
      svg.addEventListener("pointermove", scrub);
      svg.addEventListener("pointerdown", scrub);
    });
  }

  /* --------------------------------------------------- first-order matrices */

  function sci(value) {
    if (Math.abs(value) < 1e-12) return "0";
    var size = Math.abs(value);
    if (size >= 0.01 && size < 1e5) return String(Number(value.toPrecision(4)));
    var parts = value.toExponential(3).split("e");
    return parts[0] + "×10<sup>" + Number(parts[1]) + "</sup>";
  }

  function choice(name, label, options, current, set) {
    var group = node("div", { role: "radiogroup", "aria-label": label, class: "choice" });
    options.forEach(function (o) {
      var id = "r-" + name + "-" + o[0];
      var input = node("input", { type: "radio", name: name, id: id, value: o[0] });
      input.checked = o[0] === current;
      input.addEventListener("change", function () { set(o[0]); renderFlexures(true); });
      group.appendChild(input);
      group.appendChild(node("label", { for: id }, o[1]));
    });
    return group;
  }

  function renderFlexures(keepChoices) {
    if (!flex) return;
    var names = Object.keys(flex.joints);
    if (names.indexOf(flexView.joint) < 0) flexView.joint = names[0];
    if (!keepChoices) {
      var bar = $("flex-choices");
      bar.innerHTML = "";
      bar.appendChild(choice("joint", "Flexure", names.map(function (n) { return [n, "Joint " + n]; }), flexView.joint, function (v) { flexView.joint = v; }));
      bar.appendChild(choice("kind", "Matrix", [["stiffness", "Stiffness"], ["compliance", "Compliance"]], flexView.kind, function (v) { flexView.kind = v; }));
      bar.appendChild(choice("at", "Load point", [["middle", "At the middle"], ["end", "At the free end"]], flexView.at, function (v) { flexView.at = v; }));
    }
    var j = flex.joints[flexView.joint];
    var data = j.at[flexView.at];
    var stiff = flexView.kind === "stiffness";
    var rows = stiff ? ["Force along x (N)", "Force along y (N)", "Moment (N·mm)"] : ["Moves along x (mm)", "Moves along y (mm)", "Turns (rad)"];
    var head = stiff ? ["Load needed", "per mm along x", "per mm along y", "per rad of turn"] : ["The end", "per N along x", "per N along y", "per N·mm of moment"];
    table("matrix", head, data[flexView.kind].map(function (line, r) {
      return { cells: [rows[r]].concat(line.map(sci)) };
    }));
    var end = j.at.end.compliance;
    $("flex-words").textContent = "In words: this flexure is " + j.length_mm.toFixed(1) + " mm long, " +
      j.thickness_mm + " mm thick and " + j.width_mm + " mm deep. A sideways push of 0.1 N on its free end moves that end " +
      (end[1][1] * 0.1).toFixed(2) + " mm and turns it " + (end[2][1] * 0.1 * 180 / Math.PI).toFixed(2) +
      "°. The same pull along its length stretches it " + (end[0][0] * 0.1 * 1000).toFixed(2) + " micrometres.";
    var worst = Math.max.apply(null, ["middle", "end"].map(function (k) { return j.at[k].largest_gap; }));
    $("flex-check").innerHTML = "The matrix is standard small-deflection beam theory in closed form, bending and stretching, no shear. " +
      "The beam solver, loaded separately, gives the same numbers to " + (worst < 1e-9 ? "better than one part in a billion" : (worst * 100).toPrecision(2) + "%") +
      ". It holds near the printed shape only: after a few degrees of bending, use the beam model above.";
    sketch(j);
    reachTables();
  }

  function sketch(j) {
    var svg = $("flex-sketch");
    S.clear(svg);
    var x0 = 50, x1 = 230, y = 88;
    var add = function (name, attributes, text) {
      var n = S.el(name, attributes);
      if (text) n.textContent = text;
      svg.appendChild(n);
    };
    add("rect", { x: 14, y: y - 34, width: x0 - 14, height: 68, class: "clamp" });
    add("rect", { x: x0, y: y - 4, width: x1 - x0, height: 8, class: "strip" });
    add("rect", { x: x1, y: y - 20, width: 22, height: 40, class: "body" });
    var load = flexView.at === "middle" ? (x0 + x1) / 2 : x1;
    add("path", { d: "M" + load + " " + y + "h46m-7-4l7 4l-7 4", class: "arrow" });
    add("path", { d: "M" + load + " " + y + "v-46m-4 7l4-7l4 7", class: "arrow" });
    add("circle", { cx: load, cy: y, r: 4, class: "dot" });
    add("text", { x: load + 50, y: y + 18 }, "x");
    add("text", { x: load + 8, y: y - 40 }, "y");
    add("path", { d: "M" + x0 + " 138H" + x1 + "M" + x0 + " 132v12M" + x1 + " 132v12", class: "dim" });
    add("text", { x: (x0 + x1) / 2, y: 158, "text-anchor": "middle" }, "L = " + j.length_mm.toFixed(1) + " mm");
  }

  /* ----------------------------------------------------- published cases */

  function figure(value, unit) {
    if (value === null) return "";
    if (unit && unit.charAt(0) === "%") return value.toFixed(1) + "%";
    if (Math.abs(value) < 1e-12) return "0";
    return Math.abs(value) >= 1e-3 && Math.abs(value) < 1e4 ? value.toPrecision(4) : value.toExponential(2);
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; });
  }

  function showCases(cases) {
    $("cases").innerHTML = cases.map(function (c) {
      var rows = c.rows.map(function (r) {
        var d = r.difference_pct;
        var models = r.unit.charAt(0) === "%";
        return "<tr><th scope=\"row\">" + escapeHtml(r.quantity) + (r.note ? "<small>" + escapeHtml(r.note) + "</small>" : "") + "</th><td>" +
          escapeHtml(models ? "" : r.unit) + "</td><td>" + figure(r.published, r.unit) + "</td><td>" + figure(r.ours, r.unit) + "</td><td>" +
          (d === null ? "" : Math.abs(d) < 0.05 ? "under 0.05%" : (d > 0 ? "+" : "−") + Math.abs(d).toFixed(1) + "%") + "</td></tr>";
      }).join("");
      return '<details class="case"><summary><span class="case-title">' + escapeHtml(c.title) + '</span><span class="case-result ' +
        (c.status === "agrees" ? "yes" : "part") + '">' + escapeHtml(c.status) + '</span><span class="case-summary">' + escapeHtml(c.summary) +
        '</span></summary><p>' + escapeHtml(c.source.citation) + ' <a href="https://doi.org/' + c.source.doi + '">doi:' + escapeHtml(c.source.doi) +
        "</a>. Compared with: " + escapeHtml(c.where) + '.</p><div class="scroll"><table class="data"><thead><tr><th scope="col">Quantity</th><th scope="col">Unit</th>' +
        '<th scope="col">Published</th><th scope="col">This tool</th><th scope="col">Difference</th></tr></thead><tbody>' + rows + "</tbody></table></div><ul>" +
        c.notes.map(function (n) { return "<li>" + escapeHtml(n) + "</li>"; }).join("") +
        (c.missing.length ? "<li>Not given in the paper, or not available to us: " + escapeHtml(c.missing.join("; ")) + ".</li>" : "") + "</ul></details>";
    }).join("");
    Array.prototype.forEach.call(document.querySelectorAll(".case"), function (d) { d.addEventListener("toggle", reachTables); });
  }

  function showReferences() {
    $("cite").textContent = "M. Raval and contributors, compliant-linkage-toolkit (cmtool), version " + meta.version +
      ", Pandit Deendayal Energy University, 2026. " + REPO;
    $("sources").innerHTML = [
      "L. L. Howell, <cite>Compliant Mechanisms</cite>, Wiley, 2001: the pseudo-rigid-body model. Here each flexure sees mostly moment, so the pin sits at its middle with stiffness EI/L per radian between the two bodies.",
      "Co-rotational Euler-Bernoulli beam elements with Newton iteration: the beam model, written for this tool.",
      'O. Sorgonà et al., 2024, <a href="https://doi.org/10.1007/s11044-024-10014-4">doi:10.1007/s11044-024-10014-4</a>: the closed-form compliance of a curved flexure, used in the published checks.',
    ].map(function (t) { return "<li>" + t + "</li>"; }).join("");
    $("repo").innerHTML = 'Source code, physics notes and tests: <a href="' + REPO + '">GitHub repository</a>, MIT licence.';
    $("build").textContent = "Version " + meta.version + ", commit " + meta.commit.slice(0, 10) + ". " +
      (B.mode === "browser" ? "The solver runs inside this page. Your design is not sent anywhere." : "Running on this computer only.");
  }

  /* --------------------------------------------------- files and the link */

  function save(text, name, type) {
    var blob = text instanceof Blob ? text : new Blob([text], { type: type });
    var url = URL.createObjectURL(blob);
    var a = node("a", { href: url, download: name });
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  var IN_LINK = ["ground_mm", "input_mm", "coupler_mm", "output_mm", "coupler_x_mm", "coupler_y_mm", "input_angle_deg", "swing_deg", "branch",
    "thickness_mm", "flexure_length_mm", "width_mm", "youngs_modulus_mpa", "allowable_strain", "strain_safety_factor"];

  function link() {
    var parts = IN_LINK.filter(function (k) { return params[k] !== null && params[k] !== undefined; })
      .map(function (k) { return k + "=" + encodeURIComponent(params[k]); });
    return location.origin + location.pathname + "#" + parts.join("&");
  }

  function fromLink() {
    if (location.hash.indexOf("ground_mm=") < 0) return null;
    var out = {};
    location.hash.slice(1).split("&").forEach(function (pair) {
      var kv = pair.split("=");
      if (IN_LINK.indexOf(kv[0]) >= 0 && kv[1] !== undefined && isFinite(Number(decodeURIComponent(kv[1])))) {
        out[kv[0]] = Number(decodeURIComponent(kv[1]));
      }
    });
    return out;
  }

  /* Keep the address bar in step, so a reload or a shared link keeps the design. */
  function remember() {
    if (!$("preset").value) history.replaceState(null, "", link());
    else if (location.hash.indexOf("ground_mm=") >= 0) history.replaceState(null, "", location.pathname);
  }

  function open(next, example) {
    params = Object.assign({}, meta.defaults, next);
    if (params.swing_deg === null) params.swing_deg = 20;
    edit({}, example);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
  }

  function wireFiles() {
    $("preset").addEventListener("change", function () {
      B.call("preset", { name: this.value }).then(function (p) { open(p, true); }, function (e) { refuse(e.message); });
    });
    $("copy-link").addEventListener("click", function () {
      var button = this;
      var done = function () {
        button.textContent = "Link copied";
        setTimeout(function () { button.textContent = "Copy link to this design"; }, 2000);
      };
      if (navigator.clipboard) navigator.clipboard.writeText(link()).then(done, function () { prompt("Copy this link", link()); });
      else prompt("Copy this link", link());
    });
    $("save").addEventListener("click", function () {
      B.call("design", params).then(function (d) { save(JSON.stringify(d, null, 2) + "\n", d.name + ".json", "application/json"); },
        function (e) { refuse(e.message); });
    });
    $("csv").addEventListener("click", function () {
      B.call("csv", params).then(function (t) { save(t, (params.name || "design") + "_results.csv", "text/csv"); },
        function (e) { refuse(e.message); });
    });
    $("open").addEventListener("click", function () { $("file").click(); });
    $("file").addEventListener("change", function () {
      var file = this.files && this.files[0];
      this.value = "";
      if (!file) return;
      file.text().then(function (text) {
        var data;
        try { data = JSON.parse(text); } catch (error) { throw new Error("That file is not a saved design: it is not JSON."); }
        return B.call("load", data);
      }).then(function (p) { open(p); }).catch(function (e) { refuse(e.message); });
    });
    Array.prototype.forEach.call(document.querySelectorAll(".cad"), function (button) {
      button.addEventListener("click", function () {
        var kind = button.dataset.kind;
        fetch("api/export/" + kind, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) })
          .then(function (r) {
            if (!r.ok) return r.json().then(function (b) { throw new Error(b.detail); });
            return r.blob();
          })
          .then(function (blob) { save(blob, params.name + { stl: ".stl", step: ".step", sheet: "_print_sheet.md" }[kind]); })
          .catch(function (e) { refuse(e.message); });
      });
    });
  }

  /* ------------------------------------------------------------- start */

  function begin(first) {
    meta = first.meta;
    B.live = B.mode === "local";
    buildControls();
    buildHandles();
    meta.presets.forEach(function (p) { $("preset").appendChild(node("option", { value: p.id }, p.label)); });
    $("preset").insertBefore(node("option", { value: "", disabled: "", hidden: "" }, "Your own design"), $("preset").firstChild);
    $("preset").value = first.name;
    params = Object.assign({}, meta.defaults, first.params);
    var cad = Boolean(meta.cad_available);
    Array.prototype.forEach.call(document.querySelectorAll(".cad"), function (b) { b.hidden = !cad; });
    $("cad-note").textContent = cad ? "" : B.mode === "browser"
      ? "3D files (STL, STEP) for printing come from the version you install. Save the design here and open it there."
      : "To export STL and STEP, install the CAD extra: uv sync --extra ui --extra cad";
    showParams();
    showReferences();
    wireFiles();
    wireCharts();
    $("play").addEventListener("click", function () { if (playing) pause(); else play(); });
    $("slider").addEventListener("input", function () { pause(); position = Number(this.value); draw(); crosshairs(); });
    $("controls").addEventListener("submit", function (e) { e.preventDefault(); });
    var redraw = function () { fit(); draw(); crosshairs(); if (active()) showKey(); reachTables(); };
    window.addEventListener("resize", redraw);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

    if (first.solved) {
      full = quick = first.solved;
      flex = first.flexures;
      fit();
      renderAll();
      renderFlexures();
    }
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
    fetch("static/validation.json").then(function (r) { return r.json(); }).then(showCases);

    var own = fromLink();
    if (B.mode === "browser") {
      $("controls").inert = true;
      $("controls").classList.add("waiting");
      B.onStage(function (text) { say(text + ". The example plays meanwhile. You can change it as soon as this has loaded."); });
      B.start();
      B.ready.then(function () {
        B.live = true;
        $("controls").inert = false;
        $("controls").classList.remove("waiting");
        document.body.classList.add("live");
        say("Ready. Drag a joint or move a slider.");
        if (own) open(own);
      }, function (error) { say(error.message); $("controls").classList.add("dead"); });
    } else {
      document.body.classList.add("live");
      open(own || params, !own);
    }
  }

  /* The public page ships one solved example, so something real moves at once. */
  var opening = B.mode === "browser"
    ? fetch("static/first.json").then(function (r) { return r.json(); })
    : B.call("meta").then(function (m) {
      return B.call("preset", { name: m.presets[0].id }).then(function (p) { return { meta: m, name: m.presets[0].id, params: p }; });
    });
  opening.then(begin).catch(function (error) {
    console.error(error);
    $("status").textContent = "The page could not start: " + error.message;
  });
})();
