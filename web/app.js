"use strict";
const $ = (s) => document.querySelector(s);
const main = $("#main");
const SECTIONS = [
  ["clinical_assessment", "Clinical assessment", "Add statement"],
  ["relevant_findings", "Relevant findings", "Add finding"],
  ["problems", "Problem-wise summary", "Add problem"],
  ["follow_up", "Suggested follow-up considerations", "Add consideration"],
];
const SOURCES = { groq: "", biogpt: "BioGPT draft", rule: "Value check", doctor: "Added by you" };
let current = null;      // the case on screen
let status = null;
let timer = null, saving = Promise.resolve(), dirty = false;

// All patient and model text goes in through textContent, never as HTML.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k.startsWith("aria-")) node.setAttribute(k, v);
    else node[k] = v;
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== ""));
  return node;
}

async function api(path, method = "GET", body) {
  let r;
  try {
    r = await fetch("/api" + path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body && JSON.stringify(body) });
  } catch { throw new Error("The app's server is not responding. Check that it is still running."); }
  if (r.ok) return r.status === 204 ? null : (r.headers.get("content-type") || "").includes("json") ? r.json() : r.text();
  const detail = await r.json().then((d) => d.detail, () => null);
  throw new Error(typeof detail === "string" ? detail : "One of the fields is too long or not valid.");
}

function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 3500);
}

const ICONS = {
  warn: "M12 4 2.8 20h18.4L12 4zM12 10v4M12 17v.01",
  gap: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 8v5M12 16v.01",
  up: "M12 19V5M6 11l6-6 6 6",
  down: "M12 5v14M6 13l6 6 6-6",
  info: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 11v5M12 8v.01",
};
function icon(name) {
  const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg"), path = document.createElementNS(NS, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

// ---------- sidebar ----------
async function showStatus() {
  status = await api("/status");
  const { state, detail, percent } = status.biogpt;
  const busy = state === "loading" || state === "downloading";
  const name = { ready: "ready", loading: "loading", downloading: `downloading ${percent ?? 0}%`, error: "failed to load", off: "not set up" }[state];
  $("#status").replaceChildren(...[
    el("div", { className: "line " + (state === "ready" ? "on" : busy ? "busy" : state === "error" ? "bad" : "") }, "BioGPT + LoRA: " + name),
    percent != null ? el("progress", { max: 100, value: percent, "aria-label": "BioGPT download" }) : "",
    state !== "ready" ? el("p", {}, detail) : "",
    busy && status.groq ? el("p", {}, "You can use Groq in the meantime.") : "",
    el("div", { className: "line " + (status.groq ? "on" : "") }, "Groq: " + (status.groq ? "key added" : "no key")),
  ].filter(Boolean));
  if (busy) setTimeout(() => showStatus().catch(() => {}), 2000);
}

async function showCases() {
  const list = await api("/cases");
  $("#cases").replaceChildren(...list.map((c) =>
    el("button", { onclick: () => leave(() => openCase(c.id)), "aria-current": String(current?.id === c.id) },
      el("i", { className: c.status }),
      el("span", {}, el("b", {}, c.label),
        el("small", {}, (c.status === "signed" ? "Signed" : "Draft") + ", " +
          new Date(c.updated).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }))))));
}

// Save pending edits before moving away from a case.
async function leave(next) {
  try { await flush(); await next(); } catch (e) { toast(e.message); }
}

// ---------- new case ----------
function livePanel(form) {
  const panel = el("div", { className: "live card" });
  const idle = () => panel.replaceChildren(el("h3", {}, "Note check"),
    el("p", { className: "hint" }, "As you write, this lists missing information and values outside the typical range. The check runs on this computer."));
  let wait, latest = 0;
  const check = async () => {
    const fields = Object.fromEntries(new FormData(form));
    const turn = ++latest;
    if ((fields.notes + fields.symptoms + fields.diagnosis + fields.labs).trim().length < 15) return idle();
    let got;
    try { got = await api("/check", "POST", fields); } catch { return; }
    if (turn !== latest || panel.dataset.busy) return;
    const { missing, abnormal } = got;
    panel.replaceChildren(...[
      abnormal.length ? el("h3", {}, "Outside typical range") : "",
      abnormal.length ? el("ul", {}, abnormal.map((a) => el("li", { className: a.critical ? "crit" : "out" }, icon(a.direction === "high" ? "up" : "down"),
        el("span", {}, `${a.name} ${a.value}${a.critical ? ", may need prompt attention" : ""}`)))) : "",
      el("h3", {}, missing.length ? `Not documented yet (${missing.length})` : "Not documented yet"),
      missing.length ? el("ul", {}, missing.map((m) => el("li", {}, icon("gap"), el("span", {}, m.item, el("br"), el("small", {}, m.about ? `For ${m.about}` : m.why)))))
        : el("p", { className: "hint" }, "No gaps found. The check covers common items only."),
    ].filter(Boolean));
  };
  form.addEventListener("input", () => { clearTimeout(wait); wait = setTimeout(check, 350); });
  idle();
  return {
    panel, check,
    busy(on) {
      if (!on) { delete panel.dataset.busy; return check(); }
      panel.dataset.busy = "1";
      const steps = [status?.groq && status.cases ? (status.biogpt.state === "ready" ? "BioGPT finds similar past cases" : "Similar past cases are found") : "",
        status?.groq ? "Groq writes the plan from the note" : status?.biogpt.state === "ready" ? "BioGPT drafts the plan" : "",
        "Quotes and numbers are checked"].filter(Boolean);
      panel.replaceChildren(el("h3", {}, "Working on it"),
        el("ul", { className: "steps" }, el("li", { className: "now" }, "Request sent"), steps.map((t) => el("li", {}, t))),
        el("p", { className: "hint" }, status?.groq ? "" : "Without Groq, BioGPT writes the draft itself. This can take a minute."));
    },
  };
}

async function newCase() {
  current = null;
  const field = (name, title, hint, rows) => el("label", {}, title,
    el("textarea", { name, rows, placeholder: hint, maxLength: { notes: 12000, labs: 6000 }[name] || 4000 }));
  const error = el("p", { className: "error", hidden: true, role: "alert" });
  const go = el("button", { className: "primary", type: "submit" }, "Generate draft");
  const samples = el("div", { className: "samples" });
  const form = el("form", { className: "form card" },
    el("label", {}, "Case label", el("input", { name: "label", maxLength: 80, placeholder: "Your own reference. It stays on this computer." })),
    field("notes", "Clinical notes", "Age, sex, history, medicines, allergies, vitals and examination", 8),
    el("div", { className: "pair" },
      field("symptoms", "Symptoms", "Include duration and important negatives", 4),
      field("diagnosis", "Diagnosis", "Confirmed or suspected", 4)),
    field("labs", "Laboratory findings", "Include units. Add imaging and ECG results here too.", 4),
    error,
    el("div", { className: "go" }, go,
      el("p", { className: "hint" }, "Titled names, phone numbers, emails, IDs and full dates are removed before anything goes to Groq. Other names can slip through. " +
        "Do not enter real patient data without your organisation's approval.")));
  const live = livePanel(form);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    error.hidden = true;
    go.disabled = true;
    go.textContent = "Generating…";
    const body = Object.fromEntries(new FormData(form));
    live.busy(true);
    try {
      const made = await api("/cases", "POST", body);
      // The doctor may have opened another case while this one was generated.
      if (form.isConnected) { show(made); scrollTo(0, 0); } else toast("Draft ready: " + made.label);
      await showCases();
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
      live.busy(false);
    } finally {
      go.disabled = false;
      go.textContent = "Generate draft";
    }
  });
  main.replaceChildren(
    el("div", { className: "intro" }, el("h2", {}, "From clinical note to reviewed plan"),
      el("p", {}, "Paste what you have. You get a structured draft with its sources, ready to check, edit and sign.")),
    samples, el("div", { className: "compose" }, form, live.panel));
  await showCases();
  for (const x of await api("/examples")) {
    const name = x.label.replace("Example: ", "");
    samples.append(el("button", { type: "button", onclick: () => {
      for (const [k, v] of Object.entries(x)) form.elements[k].value = v;
      live.check();
    } }, el("b", {}, name[0].toUpperCase() + name.slice(1)), el("span", {}, "Made-up example")));
  }
}

// ---------- review ----------
async function openCase(id) {
  show(await api("/cases/" + id));
  await showCases();
}

function changed() {
  dirty = true;
  setSaved("Saving…");
  clearTimeout(timer);
  timer = setTimeout(() => flush().catch((e) => { setSaved("Not saved"); toast(e.message); }), 700);
}

function flush() {
  clearTimeout(timer);
  saving = saving.catch(() => {}).then(async () => {
    if (!dirty || !current) return;
    const target = current;
    dirty = false;
    try {
      const saved = await api("/cases/" + target.id, "PUT", { revision: target.revision, plan: target.plan });
      target.revision = saved.revision;
      if (!dirty) setSaved("All changes saved");
    } catch (e) { dirty = true; throw e; }
  });
  return saving;
}

function setSaved(text) { const s = $("#saved"); if (s) s.textContent = text; }

// The four headings the app adds are styled; everything else is shown as written.
function noteParts(text) {
  return text.split(/^(HISTORY OF PRESENT ILLNESS|SYMPTOMS|DIAGNOSIS|RESULTS)\n/m).map((p, i) =>
    i % 2 ? el("strong", {}, { "HISTORY OF PRESENT ILLNESS": "Clinical notes", SYMPTOMS: "Symptoms", DIAGNOSIS: "Diagnosis", RESULTS: "Laboratory findings" }[p]) : p).filter(Boolean);
}

function highlight(quote) {
  const pre = $("#note"), note = current.meta.note;
  // Match loosely on spaces and case, the way the server checked it.
  const words = quote.trim().replace(/^[\s.,;:"“”]+|[\s.,;:"“”]+$/g, "").split(/\s+/)
    .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/['’]/g, "['’]").replace(/[-‑–]/g, "[-‑–]"));
  const m = new RegExp(words.join("\\s+"), "i").exec(note);
  if (!m) return pre.replaceChildren(...noteParts(note));
  const mark = el("mark", {}, m[0]);
  pre.replaceChildren(...noteParts(note.slice(0, m.index)), mark, ...noteParts(note.slice(m.index + m[0].length)));
  mark.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function grow(area) { area.style.height = "auto"; area.style.height = area.scrollHeight + 2 + "px"; }

function itemCard(key, item, locked) {
  const card = el("div", { className: "item" });
  const accept = el("button", { className: "link ok", onclick: () => {
    item.state = item.state === "pending" ? "accepted" : "pending";
    paint(); changed();
  } });
  const paint = () => {
    card.classList.toggle("done", item.state !== "pending");
    card.classList.toggle("flagged", item.state === "pending" && item.flags.length > 0);
    accept.classList.toggle("yes", item.state !== "pending");
    accept.textContent = item.state === "pending" ? "Accept" : item.state === "edited" ? "Edited ✓" : "Accepted ✓";
    count();
  };
  const input = (tag, prop, label) => el(tag, { value: item[prop], readOnly: locked, "aria-label": label, rows: 1, oninput: (e) => {
    item[prop] = e.target.value;
    if (item.source !== "doctor") item.state = "edited";
    if (tag === "textarea") grow(e.target);
    paint(); changed();
  } });
  card.append(el("div", {}, key === "problems" ? input("input", "title", "Problem") : "", input("textarea", "text", "Text")));
  if (!locked) card.append(el("div", { className: "actions" }, accept,
    el("button", { className: "link danger", onclick: () => {
      const list = current.plan[key];
      list.splice(list.indexOf(item), 1);
      card.remove(); count(); changed();
    } }, "Remove")));
  const facts = [
    item.tag && el("span", { className: "tag " + item.tag }, { possible: "possible, not stated in the note" }[item.tag] || item.tag),
    SOURCES[item.source] && el("span", {}, SOURCES[item.source]),
    ...item.evidence.map((e) => el("button", {
      className: "quote" + (e.found ? "" : " lost"), title: e.found ? "Show in the note" : "This text is not in the note",
      onclick: () => (e.found ? highlight(e.quote) : toast("This text is not in the note.")) }, "“" + e.quote + "”")),
    ...item.flags.map((f) => el("span", { className: "flag" }, icon("warn"), f)),
  ].filter(Boolean);
  if (facts.length) card.append(el("div", { className: "meta" }, facts));
  paint();
  return card;
}

function sectionBlock([key, title, addLabel], locked) {
  const list = current.plan[key];
  const box = el("div", {}, list.map((i) => itemCard(key, i, locked)));
  if (!list.length) box.append(el("p", { className: "empty" }, "Nothing generated for this section."));
  const redraw = () => { box.replaceChildren(...current.plan[key].map((i) => itemCard(key, i, locked))); box.querySelectorAll("textarea").forEach(grow); };
  return el("section", {},
    el("header", {}, el("h3", {}, title), locked ? "" : el("div", { className: "row" },
      el("button", { className: "link", title: "Items with a warning must be accepted one at a time", onclick: () => {
        const open = current.plan[key].filter((i) => i.state === "pending");
        const plain = open.filter((i) => !i.flags.length);
        plain.forEach((i) => (i.state = "accepted"));
        if (plain.length) { redraw(); changed(); }
        const left = open.length - plain.length;
        if (left) toast(`${left} item${left > 1 ? "s have" : " has"} a warning. Check and accept individually.`);
      } }, "Accept unflagged"),
      el("button", { className: "link", onclick: () => {
        const item = { id: crypto.randomUUID().slice(0, 8), title: "", text: "", tag: "", evidence: [], flags: [], source: "doctor", state: "accepted" };
        current.plan[key].push(item);
        redraw();
        box.lastElementChild.querySelector("input, textarea").focus();
        changed();
      } }, addLabel))), box);
}

function missingBlock(locked) {
  const list = current.plan.missing;
  if (!list.length) return el("section", { className: "missing" }, el("h3", {}, "Missing information"),
    el("p", {}, "The checks found no gaps. They cover common items only."));
  const heading = el("h3", {});
  const name = () => { const n = list.filter((m) => !m.resolved).length; heading.textContent = n ? `Missing information (${n})` : "Missing information: all addressed"; };
  name();
  return el("section", { className: "missing" }, el("header", {}, heading), el("div", { className: "gaps" }, list.map((m) => {
    const row = el("div", { className: "gap" + (m.resolved ? " done" : "") });
    const box = el("input", { value: m.response, readOnly: locked, placeholder: "Add", "aria-label": "Information for " + m.item,
      oninput: () => { m.response = box.value; m.resolved = !!box.value.trim(); update(); } });
    const skip = el("button", { className: "link", onclick: () => { m.resolved = !m.resolved; update(); } });
    const update = () => { row.classList.toggle("done", m.resolved); skip.textContent = m.resolved ? "Undo" : "Not needed"; skip.hidden = !!m.response.trim(); name(); changed(); };
    skip.textContent = m.resolved ? "Undo" : "Not needed";
    skip.hidden = !!m.response.trim();
    row.append(el("p", {}, el("b", {}, m.item), el("span", { className: "hint" }, (m.about ? `For ${m.about}. ` : "") + m.why)),
      el("div", { className: "row" }, box, locked ? "" : skip));
    return row;
  })));
}

function count() {
  const s = $("#left");
  if (!s || !current) return;
  const all = SECTIONS.flatMap(([k]) => current.plan[k]), n = all.filter((i) => i.state === "pending").length;
  s.textContent = n ? `${all.length - n} of ${all.length} items reviewed` : "Every item has been reviewed";
  $("#progress").max = all.length || 1;
  $("#progress").value = all.length - n;
  $("#sign").disabled = n > 0;
}

function signBlock() {
  const name = el("input", { placeholder: "Doctor's name", "aria-label": "Doctor's name", maxLength: 80 });
  return el("div", { className: "sign" }, el("div", { className: "prog" }, el("p", { id: "left" }), el("progress", { id: "progress", "aria-label": "Items reviewed" })),
    el("div", { className: "row" }, name, el("button", { id: "sign", className: "primary", onclick: async () => {
      if (name.value.trim().length < 2) { name.focus(); return toast("Enter your name to sign."); }
      try {
        await flush();
        show(await api(`/cases/${current.id}/sign`, "POST", { revision: current.revision, plan: current.plan, name: name.value }));
        scrollTo(0, 0);
        toast("Signed");
        await showCases();
      } catch (e) { toast(e.message); }
    } }, "Sign plan")));
}

function show(c) {
  current = c;
  dirty = false;
  const locked = c.status === "signed", meta = c.meta;
  const copy = el("button", { onclick: async () => {
    try { await flush(); await navigator.clipboard.writeText(await api(`/cases/${c.id}/text`)); toast("Copied as text"); }
    catch (e) { toast(e.message || "Could not copy."); }
  } }, "Copy as text");
  const remove = el("button", { className: "link danger", onclick: async () => {
    if (!confirm(`Delete "${c.label}" and all its saved versions? This cannot be undone.`)) return;
    try { clearTimeout(timer); dirty = false; await saving.catch(() => {}); await api("/cases/" + c.id, "DELETE"); await newCase(); } catch (e) { toast(e.message); }
  } }, "Delete");
  const reopen = el("button", { onclick: async () => {
    try { show(await api(`/cases/${c.id}/reopen`, "POST", { revision: c.revision })); await showCases(); } catch (e) { toast(e.message); }
  } }, "Reopen to edit");

  main.replaceChildren(...[
    el("div", { className: "top" },
      el("div", { className: "row" }, el("h2", {}, c.label),
        el("span", { className: "pill" + (locked ? " signed" : "") }, locked ? `Signed by ${c.signed_by}` : "Draft, not reviewed")),
      el("div", { className: "row" }, el("span", { id: "saved", className: "hint" }), copy, locked ? reopen : "", remove)),
    meta.critical.length ? el("div", { className: "banner critical", role: "alert" }, icon("warn"), el("div", {}, el("b", {}, "Values that may need prompt attention"),
      el("ul", {}, meta.critical.map((t) => el("li", {}, t))))) : "",
    ...meta.notices.map((n) => el("div", { className: "banner" }, icon("info"), el("p", {}, n))),
    el("div", { className: "review" },
      el("div", { className: "source card" }, el("h3", {}, "Note used"),
        el("p", { className: "hint" }, "Select a quote to find it here." + (meta.redactions ? ` ${meta.redactions} identifier${meta.redactions > 1 ? "s" : ""} removed.` : "")),
        el("pre", { id: "note" }, noteParts(meta.note))),
      el("div", {},
        missingBlock(locked),
        SECTIONS.map((s) => sectionBlock(s, locked)),
        meta.cases?.length ? el("details", {}, el("summary", {}, `Similar past cases Groq learned from (${meta.cases.length})`),
          el("div", { className: "body card" },
            el("p", { className: "hint" }, "Public, de-identified notes of other patients. They guide what to consider; nothing in the plan should come from them as fact."),
            meta.cases.map((c, n) => el("div", { className: "past" }, el("b", {}, `Case ${n + 1}`), el("p", {}, c.note), el("p", {}, el("b", {}, "Doctor's plan: "), c.plan))))) : "",
        meta.rejected?.length ? el("details", {}, el("summary", {}, `Left out of BioGPT's draft (${meta.rejected.length})`),
          el("div", { className: "body" }, meta.rejected.map((r) => el("p", {}, el("b", {}, r.text), " ", r.reason)))) : "",
        meta.draft ? el("details", {}, el("summary", {}, "BioGPT's original draft"), el("div", { className: "body" }, meta.draft)) : "",
        el("details", {}, el("summary", {}, `History (${c.history.length})`), el("div", { className: "body" },
          c.history.map((h) => el("p", {}, `${new Date(h.at).toLocaleString()}: ${h.action}${h.by ? " by " + h.by : ""}`)),
          el("p", { className: "hint" }, "Generated with " + (meta.models.join(" and ") || "fixed checks only")))),
        locked ? "" : signBlock())),
  ].filter(Boolean));
  main.querySelectorAll(".item textarea").forEach(grow);
  count();
}

$("#new").addEventListener("click", () => leave(async () => { await newCase(); scrollTo(0, 0); }));
addEventListener("resize", () => main.querySelectorAll(".item textarea").forEach(grow));
addEventListener("beforeunload", (e) => { if (dirty) e.preventDefault(); });
Promise.all([showStatus(), newCase()]).catch((e) => toast(e.message));
