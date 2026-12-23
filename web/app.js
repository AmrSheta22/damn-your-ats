const $ = (sel) => document.querySelector(sel);

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setStatus(msg, isError = false) {
  const el = $("#status");
  if (!msg) {
    el.classList.add("hidden");
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
}

function setBusy(busy) {
  $("#btn-fetch-job").disabled = busy;
  $("#btn-optimize").disabled = busy;
}

// File labels
$("#resume-file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  $("#resume-file-label").textContent = f ? f.name : "Upload PDF / DOCX";
});
$("#jd-file").addEventListener("change", (e) => {
  const f = e.target.files[0];
  $("#jd-file-label").textContent = f ? f.name : "Upload file";
});

async function readJsonSafe(res) {
  const raw = await res.text();
  let data = null;
  try {
    data = raw ? JSON.parse(raw) : {};
  } catch {
    const snippet = raw.replace(/\s+/g, " ").trim().slice(0, 220);
    throw new Error(`Server error (HTTP ${res.status}): ${snippet || "Unexpected non-JSON response"}`);
  }
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

// Fetch Job URL (LinkedIn, Indeed, Wuzzuf)
$("#btn-fetch-job").addEventListener("click", async () => {
  const url = $("#job-url").value.trim();
  if (!url) {
    setStatus("Enter a LinkedIn, Indeed, or Wuzzuf job URL first.", true);
    return;
  }
  setBusy(true);
  setStatus("Fetching job details...");
  try {
    const fd = new FormData();
    fd.append("job_url", url);
    const res = await fetch("/api/scrape-job", { method: "POST", body: fd });
    const data = await readJsonSafe(res);
    if (data.description) $("#jd-text").value = data.description;
    if (data.company && !$("#company-name").value.trim()) $("#company-name").value = data.company;
    setStatus(`Fetched "${data.title || "Job"}"${data.company ? ` at ${data.company}` : ""} from ${data.source_site}.`);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    setBusy(false);
  }
});

function renderCompanyIntel(data) {
  const section = $("#company-section");
  if (!data) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  $("#company-meta").textContent = `${data.company || ""}${data.target_title ? ` · ${data.target_title}` : ""}`;
  $("#m-profiles").textContent = String(data.total_profiles_found ?? (data.profiles || []).length);
  $("#m-title").textContent = String(data.title_matches_count ?? 0);
  $("#m-jobs").textContent = String((data.hidden_jobs || []).length);
  $("#m-skills").textContent = String((data.hidden_skills || []).length);

  const tsSummary = (data.tech_stack_summary || "").trim();
  const tsSources = data.tech_stack_sources || [];
  $("#tech-stack-wrap").classList.toggle("hidden", !tsSummary && tsSources.length === 0);
  $("#tech-stack-summary").textContent = tsSummary;
  $("#tech-stack-sources").innerHTML = tsSources
    .map(
      (src) => `<div class="item">
        <div class="item-head">
          <a href="${esc(src.url)}" target="_blank" rel="noopener noreferrer">${esc(src.title || src.url)}</a>
        </div>
        <p>${esc(src.snippet || "")}</p>
      </div>`
    )
    .join("");

  const hs = data.hidden_skills || [];
  $("#hidden-skills-wrap").classList.toggle("hidden", hs.length === 0);
  $("#hidden-skills").innerHTML = hs
    .map((s) => `<span class="tag${s.in_resume ? "" : " tag-strong"}">${esc(s.skill)} (${s.frequency})</span>`)
    .join("");

  const hj = data.hidden_jobs || [];
  $("#hidden-jobs-wrap").classList.toggle("hidden", hj.length === 0);
  $("#hidden-jobs").innerHTML = hj
    .map(
      (h) => `<div class="item">
        <div class="item-head">
          <strong>${esc(h.title)}</strong>
          <span class="item-meta">${h.evidence_count} employee(s) · ${h.avg_skill_overlap_pct}% overlap</span>
        </div>
        <p>${esc(h.rationale)}</p>
      </div>`
    )
    .join("");

  const profs = data.profiles || [];
  $("#profiles-wrap").classList.toggle("hidden", profs.length === 0);
  $("#profiles").innerHTML = profs.length
    ? profs
        .map(
          (p) => `<div class="item">
            <div class="item-head">
              <a href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">${esc(p.name)}</a>
              <span class="item-meta">${p.title_match ? "Title match" : "Skill match"} · ${p.skill_overlap_pct}% overlap</span>
            </div>
            <p><strong>${esc(p.headline)}</strong></p>
            <p>${esc(p.snippet)}</p>
            ${(p.extra_company_skills || []).length ? `<p>Extra skills: ${esc(p.extra_company_skills.join(", "))}</p>` : ""}
          </div>`
        )
        .join("")
    : `<p class="meta">No public LinkedIn profiles found. ${(data.warnings || []).map(esc).join(" ")}</p>`;
}

function renderOptimization(data) {
  $("#optimize-section").classList.remove("hidden");
  const b = data.before_eval;
  const a = data.after_eval;

  $("#o-overall").textContent = `${a.overall_ats_score.toFixed(1)}`;
  $("#o-overall-sub").textContent = `from ${b.overall_ats_score.toFixed(1)}`;
  $("#o-explicit").textContent = `${a.explicit_keyword_coverage.toFixed(0)}%`;
  $("#o-explicit-sub").textContent = `from ${b.explicit_keyword_coverage.toFixed(0)}%`;
  $("#o-hidden").textContent = `${a.hidden_keyword_coverage.toFixed(0)}%`;
  $("#o-hidden-sub").textContent = `from ${b.hidden_keyword_coverage.toFixed(0)}%`;
  $("#o-read").textContent = a.readability.human_readable_pass ? "Pass" : "Review";
  $("#o-read-sub").textContent = `${a.readability.word_count} words`;

  const dlContainer = $("#download-links");
  // Revoke any previous Blob URLs to avoid leaking memory across runs
  if (window._furatsBlobUrls) {
    window._furatsBlobUrls.forEach((u) => URL.revokeObjectURL(u));
  }
  window._furatsBlobUrls = [];

  const embedded = data.embedded_downloads || {};
  const urls = data.download_urls || {};
  dlContainer.innerHTML = "";
  ["pdf", "docx", "md", "zip"].forEach((k) => {
    const a = document.createElement("a");
    a.className = "dl-link";
    a.textContent = `Download ${k.toUpperCase()}`;
    if (embedded[k] && embedded[k].b64) {
      const bin = atob(embedded[k].b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      const blob = new Blob([bytes], { type: embedded[k].mime || "application/octet-stream" });
      const blobUrl = URL.createObjectURL(blob);
      window._furatsBlobUrls.push(blobUrl);
      a.href = blobUrl;
      a.download = embedded[k].filename || `DamnYourATS_${data.run_id || "resume"}.${k}`;
      dlContainer.appendChild(a);
    } else if (urls[k]) {
      a.href = urls[k];
      a.download = `DamnYourATS_${data.run_id || "resume"}.${k}`;
      dlContainer.appendChild(a);
    }
  });

  $("#resume-output").textContent = data.optimized_markdown || "";

  const afterMap = Object.fromEntries(a.engines.map((e) => [e.engine_id, e]));
  $("#engines-table").innerHTML = `<table>
    <thead><tr><th>Engine</th><th>Before</th><th>After</th><th>Raw</th></tr></thead>
    <tbody>
      ${b.engines
        .map((eb) => {
          const ea = afterMap[eb.engine_id] || eb;
          return `<tr><td>${esc(eb.library)}</td><td>${eb.ats_score_100.toFixed(1)}</td><td><strong>${ea.ats_score_100.toFixed(1)}</strong></td><td>${ea.raw_score.toFixed(2)}</td></tr>`;
        })
        .join("")}
    </tbody>
  </table>`;

  $("#adaptations-list").innerHTML = (data.project_adaptations || [])
    .map(
      (pa) => `<div class="item">
        <div class="item-head"><strong>${esc(pa.project_name)}</strong><span class="item-meta">${esc((pa.integrated_keywords || []).join(", "))}</span></div>
        <p>${esc(pa.rationale)}</p>
      </div>`
    )
    .join("") || `<p class="meta">No project adaptations recorded.</p>`;

  $("#kw-explicit").innerHTML = (data.keyword_intel.explicit_keywords || [])
    .map((k) => `<span class="tag">${esc(k.term)}</span>`)
    .join("");
  $("#kw-hidden").innerHTML = (data.keyword_intel.hidden_keywords || [])
    .map((k) => `<span class="tag">${esc(k.term)}</span>`)
    .join("");
}

const PROGRESS_ORDER = ["parse", "company", "keywords", "baseline", "round1", "round2", "export"];
let _progressTimer = null;
let _progressStartMs = 0;
let _progressPct = 0;
let _activeStep = null;

function updateProgressMeta() {
  const elapsed = Math.max(0, Math.floor((Date.now() - _progressStartMs) / 1000));
  $("#progress-meta").textContent = `${Math.round(_progressPct)}% · ${elapsed}s`;
  $("#progress-bar-role").setAttribute("aria-valuenow", String(Math.round(_progressPct)));
}

function resetProgress() {
  if (_progressTimer) clearInterval(_progressTimer);
  _progressStartMs = Date.now();
  _progressPct = 4;
  _activeStep = "parse";
  const panel = $("#progress-panel");
  panel.classList.remove("hidden");
  panel.classList.add("is-running");
  $("#progress-label").textContent = "Starting optimization...";
  $("#progress-fill").style.width = "4%";
  PROGRESS_ORDER.forEach((stepId, idx) => {
    const li = panel.querySelector(`li[data-step="${stepId}"]`);
    if (!li) return;
    li.classList.remove("active", "done", "error");
    if (idx === 0) li.classList.add("active");
    const det = li.querySelector(".step-detail");
    if (det) det.textContent = "";
  });
  updateProgressMeta();
  _progressTimer = setInterval(updateProgressMeta, 1000);
}

function setProgress(percent, stepId, message) {
  _progressPct = Math.max(_progressPct, Math.min(100, Number(percent) || 0));
  $("#progress-fill").style.width = `${_progressPct}%`;
  if (message) $("#progress-label").textContent = message;

  const panel = $("#progress-panel");
  const idx = PROGRESS_ORDER.indexOf(stepId);
  if (idx >= 0) {
    _activeStep = stepId;
    PROGRESS_ORDER.forEach((id, i) => {
      const li = panel.querySelector(`li[data-step="${id}"]`);
      if (!li) return;
      li.classList.remove("active", "done", "error");
      if (i < idx) li.classList.add("done");
      else if (i === idx) li.classList.add("active");
    });
    const curLi = panel.querySelector(`li[data-step="${stepId}"]`);
    const det = curLi ? curLi.querySelector(".step-detail") : null;
    if (det && message) det.textContent = message;
  }
  updateProgressMeta();
}

function finishProgress(label) {
  if (_progressTimer) {
    clearInterval(_progressTimer);
    _progressTimer = null;
  }
  _progressPct = 100;
  $("#progress-fill").style.width = "100%";
  const panel = $("#progress-panel");
  panel.classList.remove("is-running");
  PROGRESS_ORDER.forEach((id) => {
    const li = panel.querySelector(`li[data-step="${id}"]`);
    if (!li) return;
    li.classList.remove("active", "error");
    li.classList.add("done");
  });
  if (label) $("#progress-label").textContent = label;
  updateProgressMeta();
}

function failProgress(errMsg) {
  if (_progressTimer) {
    clearInterval(_progressTimer);
    _progressTimer = null;
  }
  const panel = $("#progress-panel");
  panel.classList.remove("is-running");
  $("#progress-label").textContent = "Optimization stopped";
  if (_activeStep) {
    const li = panel.querySelector(`li[data-step="${_activeStep}"]`);
    if (li) {
      li.classList.remove("active", "done");
      li.classList.add("error");
    }
  }
  updateProgressMeta();
  setStatus(errMsg, true);
}

// Unified Optimize flow with real-time NDJSON progress streaming
$("#main-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  setBusy(true);
  setStatus("");
  $("#company-section").classList.add("hidden");
  $("#optimize-section").classList.add("hidden");
  resetProgress();
  try {
    const fd = new FormData();
    const rf = $("#resume-file").files[0];
    const jf = $("#jd-file").files[0];
    if (rf) fd.append("resume_file", rf);
    fd.append("resume_text", $("#resume-text").value);
    if (jf) fd.append("jd_file", jf);
    fd.append("jd_text", $("#jd-text").value);
    fd.append("job_url", $("#job-url").value.trim());
    fd.append("company_name", $("#company-name").value.trim());

    const res = await fetch("/api/optimize-stream", { method: "POST", body: fd });
    const ctype = (res.headers.get("content-type") || "").toLowerCase();

    let finalData = null;
    if (!res.ok) {
      await readJsonSafe(res); // throws descriptive server error
    } else if (res.body && ctype.includes("ndjson")) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) continue;
          let evt = null;
          try {
            evt = JSON.parse(line);
          } catch {
            continue;
          }
          if (evt.type === "progress") {
            setProgress(evt.percent, evt.step, evt.message);
          } else if (evt.type === "company_intel" && evt.data) {
            renderCompanyIntel(evt.data);
          } else if (evt.type === "error") {
            throw new Error(evt.message || "Optimization failed.");
          } else if (evt.type === "result") {
            finalData = evt.data;
          }
        }
      }
      if (!finalData && buffer.trim()) {
        try {
          const tail = JSON.parse(buffer.trim());
          if (tail.type === "result") finalData = tail.data;
          else if (tail.type === "error") throw new Error(tail.message || "Optimization failed.");
        } catch (tailErr) {
          if (tailErr.message && tailErr.name !== "SyntaxError") throw tailErr;
        }
      }
      if (!finalData) {
        throw new Error("Connection closed before optimization completed. Please retry.");
      }
    } else {
      finalData = await readJsonSafe(res);
    }

    if (finalData.scraped_job && finalData.scraped_job.company && !$("#company-name").value.trim()) {
      $("#company-name").value = finalData.scraped_job.company;
    }
    if (finalData.company_intel) renderCompanyIntel(finalData.company_intel);
    renderOptimization(finalData);
    const summary = `Complete — ATS score ${finalData.before_eval.overall_ats_score.toFixed(1)} → ${finalData.after_eval.overall_ats_score.toFixed(1)}`;
    finishProgress(summary);
    setStatus(`Done. ATS score improved from ${finalData.before_eval.overall_ats_score.toFixed(1)} to ${finalData.after_eval.overall_ats_score.toFixed(1)}.`);
  } catch (err) {
    failProgress(err.message || "Optimization failed.");
  } finally {
    setBusy(false);
  }
});
