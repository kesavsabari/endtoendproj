const form = document.getElementById("form");
const go = document.getElementById("go");
const status = document.getElementById("status");
const out = document.getElementById("out");

// cheap way to escape html so model output can't inject markup
function escape(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

form.onsubmit = async (e) => {
  e.preventDefault();
  const topic = document.getElementById("topic").value.trim();
  if (!topic) return;

  go.disabled = true;
  out.innerHTML = "";
  status.className = "";
  status.textContent = "Designing your path...";

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic })
    });
    const raw = await res.text();
    if (!raw) {
      throw new Error(`Empty response (HTTP ${res.status}). Is uvicorn running and are you on http://127.0.0.1:8000?`);
    }
    let data;
    try { data = JSON.parse(raw); }
    catch { throw new Error(`Server didn't return JSON (HTTP ${res.status}): ${raw.slice(0, 200)}`); }
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    show(data);
    status.textContent = "";
  } catch (err) {
    status.className = "error";
    status.textContent = "Error: " + err.message;
  }
  go.disabled = false;
};

async function showBadge(topic) {
  try {
    const res = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic })
    });
    if (!res.ok) return;
    const { label, confidence } = await res.json();
    const el = document.querySelector(".overview .topic");
    if (el) el.insertAdjacentHTML("beforebegin",
      `<span class="badge">${escape(label.replace("_", " "))} · ${Math.round(confidence * 100)}%</span>`);
  } catch { /* badge is optional, ignore failures */ }
}

function show(path) {
  let html = `<div class="overview">
    <h2 class="topic">${escape(path.topic)}</h2>
    <p class="desc">${escape(path.overview)}</p>
  </div>`;

  const phaseFor = {};
  for (const p of path.phases || []) {
    for (const n of p.session_numbers || []) phaseFor[n] = p.name;
  }

  let current = null;
  for (const s of path.sessions || []) {
    if (phaseFor[s.number] && phaseFor[s.number] !== current) {
      current = phaseFor[s.number];
      html += `<div class="phase">${escape(current)}</div>`;
    }
    html += `<div class="session">
      <h3><span class="num">${s.number}.</span>${escape(s.title)}</h3>
      <div class="meta">${escape(s.objective)} · ~${s.estimated_minutes} min</div>
      <div class="tags">${(s.topics || []).map(t => `<span class="tag">${escape(t)}</span>`).join("")}</div>
      ${(s.exercises || []).map(ex => `
        <div class="ex">
          <div class="diff">${escape(ex.difficulty)}</div>
          <div class="ex-title">${escape(ex.title)}</div>
          <div class="ex-desc">${escape(ex.description)}</div>
        </div>`).join("")}
    </div>`;
  }
  out.innerHTML = html;
  showBadge(path.topic);
}
