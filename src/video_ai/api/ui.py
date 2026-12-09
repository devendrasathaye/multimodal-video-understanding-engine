"""Modern light-theme timeline viewer and timestamp-grounded QA Studio UI."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["ui"])

_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Video AI Studio — Multimodal Understanding Engine</title>
  <style>
    :root {
      --bg: #f4f7fb;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: #eff6ff;
      --ok-bg: #dcfce7;
      --ok-text: #166534;
      --warn-bg: #fef3c7;
      --warn-text: #92400e;
      --err-bg: #fee2e2;
      --err-text: #991b1b;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow-md: 0 6px 20px rgba(15, 23, 42, 0.06);
      --radius: 14px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
      color: var(--text);
      line-height: 1.5;
      min-height: 100vh;
    }
    header {
      background: rgba(255, 255, 255, 0.9);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 0.9rem 1.75rem;
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.75rem;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 0.7rem;
    }
    .brand-mark {
      width: 34px;
      height: 34px;
      border-radius: 10px;
      background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
      color: #fff;
      display: grid;
      place-items: center;
      font-weight: 700;
      font-size: 0.95rem;
      box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    .brand h1 { font-size: 1.05rem; margin: 0; font-weight: 700; letter-spacing: -0.01em; }
    .brand p { margin: 0; font-size: 0.78rem; color: var(--muted); }
    .container {
      max-width: 1340px;
      margin: 0 auto;
      padding: 1.35rem 1.5rem 2rem;
      display: grid;
      grid-template-columns: 1.08fr 0.92fr;
      gap: 1.25rem;
      align-items: start;
    }
    @media (max-width: 980px) { .container { grid-template-columns: 1fr; } }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.15rem 1.2rem;
      margin-bottom: 1.1rem;
      box-shadow: var(--shadow-md);
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      margin-bottom: 0.85rem;
    }
    .card h2 {
      font-size: 0.95rem;
      font-weight: 700;
      margin: 0;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 0.45rem;
    }
    .step-pill {
      font-size: 0.72rem;
      font-weight: 700;
      background: var(--accent-soft);
      color: var(--accent);
      padding: 0.15rem 0.5rem;
      border-radius: 999px;
    }
    label { display: block; font-size: 0.8rem; font-weight: 600; color: var(--muted); margin-bottom: 0.3rem; }
    input[type="text"], input[type="number"], select {
      width: 100%;
      padding: 0.55rem 0.75rem;
      border-radius: 9px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text);
      font-size: 0.9rem;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    input:focus, select:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    button {
      background: var(--accent);
      color: #ffffff;
      border: 0;
      border-radius: 9px;
      padding: 0.55rem 0.95rem;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, transform 0.08s;
    }
    button:hover { background: var(--accent-hover); }
    button:active { transform: translateY(1px); }
    button.secondary {
      background: var(--surface-alt);
      color: var(--text);
      border: 1px solid var(--border-strong);
    }
    button.secondary:hover { background: #e2e8f0; }
    button.danger { background: var(--err-bg); color: var(--err-text); }
    button.danger:hover { background: #fecaca; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .row { display: flex; gap: 0.55rem; align-items: center; flex-wrap: wrap; }
    .dropzone {
      border: 2px dashed var(--border-strong);
      border-radius: 12px;
      padding: 1.15rem;
      text-align: center;
      background: var(--surface-alt);
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
      margin-bottom: 0.85rem;
    }
    .dropzone:hover, .dropzone.dragover {
      border-color: var(--accent);
      background: var(--accent-soft);
    }
    .dropzone input[type="file"] { display: none; }
    .dropzone-title { font-weight: 600; font-size: 0.92rem; color: var(--text); }
    .dropzone-sub { font-size: 0.8rem; color: var(--muted); margin-top: 0.2rem; }
    video {
      width: 100%;
      border-radius: 10px;
      background: #0f172a;
      max-height: 360px;
      box-shadow: var(--shadow-sm);
    }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 0.18rem 0.58rem;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 600;
      background: #f1f5f9;
      color: #334155;
      border: 1px solid var(--border);
    }
    .badge.ok { background: var(--ok-bg); color: var(--ok-text); border-color: #bbf7d0; }
    .badge.warn { background: var(--warn-bg); color: var(--warn-text); border-color: #fde68a; }
    .badge.err { background: var(--err-bg); color: var(--err-text); border-color: #fecaca; }
    .timeline-list {
      max-height: 620px;
      overflow-y: auto;
      display: grid;
      gap: 0.6rem;
      padding-right: 0.2rem;
    }
    .seg-item {
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 0.72rem;
      background: var(--surface-alt);
      display: flex;
      gap: 0.8rem;
      align-items: flex-start;
      transition: border-color 0.15s, background 0.15s, box-shadow 0.15s;
    }
    .seg-item:hover {
      border-color: #93c5fd;
      background: #ffffff;
      box-shadow: var(--shadow-sm);
    }
    .seg-item.active {
      border-color: var(--accent);
      background: var(--accent-soft);
      box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12);
    }
    .seg-item img {
      width: 96px;
      height: 60px;
      object-fit: cover;
      border-radius: 7px;
      border: 1px solid var(--border);
      flex-shrink: 0;
      cursor: pointer;
    }
    .ts-btn {
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid #bfdbfe;
      font-size: 0.76rem;
      font-weight: 700;
      padding: 0.2rem 0.52rem;
      border-radius: 6px;
      cursor: pointer;
    }
    .ts-btn:hover { background: #dbeafe; }
    .muted { color: var(--muted); font-size: 0.83rem; }
    .qa-answer-box {
      margin-top: 0.9rem;
      padding: 0.9rem;
      border-radius: 11px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
    }
    .frame-thumb {
      width: 100px;
      height: 62px;
      object-fit: cover;
      border-radius: 7px;
      border: 1px solid var(--border-strong);
      cursor: pointer;
      transition: transform 0.12s;
    }
    .frame-thumb:hover { transform: scale(1.04); }
    .nav-link {
      color: var(--accent);
      text-decoration: none;
      font-size: 0.85rem;
      font-weight: 600;
      padding: 0.35rem 0.7rem;
      border-radius: 8px;
      background: var(--accent-soft);
    }
    .nav-link:hover { background: #dbeafe; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-mark">VA</div>
      <div>
        <h1>Video AI Studio</h1>
        <p>Multimodal Timeline &amp; Timestamp-Grounded Question Answering</p>
      </div>
    </div>
    <div class="row">
      <a class="nav-link" href="/docs">OpenAPI Docs</a>
      <span id="healthBadge" class="badge">checking...</span>
    </div>
  </header>

  <main class="container">
    <section>
      <div class="card">
        <div class="card-header">
          <h2><span class="step-pill">1</span> Upload &amp; Analyze Video</h2>
          <span id="uploadStatus" class="muted"></span>
        </div>
        <form id="uploadForm">
          <label class="dropzone" id="dropzone" for="videoFile">
            <input id="videoFile" type="file" accept="video/*" required />
            <div class="dropzone-title" id="fileLabel">Drop a video here or click to browse</div>
            <div class="dropzone-sub">Supports .mp4, .mov, .mkv, .webm &mdash; audio, scenes, keyframes &amp; search index</div>
          </label>
          <div class="row" style="justify-content: space-between;">
            <label class="row" style="margin: 0; font-size: 0.82rem; font-weight: 500; color: var(--muted); cursor: pointer;">
              <input id="authorizedCheck" type="checkbox" required />
              I confirm I am authorized to process this video.
            </label>
            <button id="uploadBtn" type="submit">Upload &amp; Process</button>
          </div>
        </form>
      </div>

      <div class="card">
        <div class="card-header">
          <h2><span class="step-pill">2</span> Video Workspace &amp; Player</h2>
        </div>
        <div class="row" style="margin-bottom: 0.75rem;">
          <select id="jobSelect" style="flex: 1;"></select>
          <button type="button" class="secondary" onclick="refreshJobs()">Refresh</button>
          <button type="button" class="secondary" onclick="processSelected(false)">Process</button>
          <button type="button" class="secondary" onclick="processSelected(true)">Rebuild</button>
          <button type="button" class="danger" onclick="deleteSelected()">Delete</button>
        </div>
        <div id="stageBadges" class="row" style="margin-bottom: 0.8rem;"></div>
        <video id="videoPlayer" controls preload="metadata"></video>
      </div>

      <div class="card">
        <div class="card-header">
          <h2><span class="step-pill">3</span> Ask a Question</h2>
          <span class="muted">Timestamp-grounded answers</span>
        </div>
        <form id="askForm">
          <label for="questionInput">Question</label>
          <input id="questionInput" type="text" placeholder="Ask about events, dialogue, or moments in this video..." required />
          <div class="row" style="margin-top: 0.65rem;">
            <div style="flex: 1;">
              <label for="startTs">Window Start (s, optional)</label>
              <input id="startTs" type="number" step="0.1" min="0" placeholder="0.0" />
            </div>
            <div style="flex: 1;">
              <label for="endTs">Window End (s, optional)</label>
              <input id="endTs" type="number" step="0.1" min="0" placeholder="End" />
            </div>
            <div style="align-self: flex-end;">
              <button type="submit">Ask Video</button>
            </div>
          </div>
        </form>
        <div id="qaResult"></div>
      </div>
    </section>

    <section>
      <div class="card">
        <div class="card-header">
          <h2><span class="step-pill">4</span> Synchronized Timeline <span id="segCount" class="muted"></span></h2>
          <label class="row" style="margin: 0; font-size: 0.8rem; color: var(--muted); cursor: pointer;">
            <input id="speechOnlyToggle" type="checkbox" onchange="renderTimeline()" />
            Speech only
          </label>
        </div>
        <div style="margin-bottom: 0.75rem;">
          <input id="timelineFilter" type="text" placeholder="Filter timeline text or speaker..." oninput="renderTimeline()" />
        </div>
        <div id="timelineContainer" class="timeline-list">
          <p class="muted">Upload or select a video job to inspect its synchronized timeline.</p>
        </div>
      </div>
    </section>
  </main>

  <script>
    const player = document.getElementById("videoPlayer");
    const jobSelect = document.getElementById("jobSelect");
    const stageBadges = document.getElementById("stageBadges");
    const timelineContainer = document.getElementById("timelineContainer");
    const qaResult = document.getElementById("qaResult");
    const uploadStatus = document.getElementById("uploadStatus");
    const segCount = document.getElementById("segCount");
    const speechOnlyToggle = document.getElementById("speechOnlyToggle");
    const timelineFilter = document.getElementById("timelineFilter");
    const fileInput = document.getElementById("videoFile");
    const fileLabel = document.getElementById("fileLabel");
    const dropzone = document.getElementById("dropzone");
    const uploadBtn = document.getElementById("uploadBtn");

    let currentTimeline = null;
    let currentJobId = null;
    let pollTimer = null;

    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) {
        const f = fileInput.files[0];
        const mb = (f.size / (1024 * 1024)).toFixed(2);
        fileLabel.textContent = `${f.name} (${mb} MB)`;
      }
    });

    ["dragenter", "dragover"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        fileInput.dispatchEvent(new Event("change"));
      }
    });

    function seekTo(seconds) {
      if (!isNaN(seconds)) {
        player.currentTime = seconds;
        player.play().catch(() => {});
      }
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    player.addEventListener("timeupdate", () => {
      if (!currentTimeline || !currentTimeline.segments) return;
      const t = player.currentTime;
      document.querySelectorAll(".seg-item").forEach((el) => {
        const start = parseFloat(el.dataset.start);
        const end = parseFloat(el.dataset.end);
        el.classList.toggle("active", t >= start && t <= end);
      });
    });

    function renderTimeline() {
      if (!currentTimeline || !currentTimeline.segments || !currentTimeline.segments.length) {
        segCount.textContent = "";
        timelineContainer.innerHTML = '<p class="muted">No segments found.</p>';
        return;
      }
      const speechOnly = speechOnlyToggle.checked;
      const term = timelineFilter.value.trim().toLowerCase();
      const segments = currentTimeline.segments.filter((s) => {
        if (speechOnly && !(s.transcript_text && s.transcript_text.trim())) return false;
        if (term) {
          const hay = `${s.transcript_text || ""} ${(s.speakers || []).join(" ")} ${s.segment_id}`.toLowerCase();
          if (!hay.includes(term)) return false;
        }
        return true;
      });
      segCount.textContent = `(${segments.length}/${currentTimeline.segments.length})`;
      if (!segments.length) {
        timelineContainer.innerHTML = '<p class="muted">No segments matched your filter.</p>';
        return;
      }
      timelineContainer.innerHTML = segments.map((seg) => {
        let kf = null;
        if (seg.keyframes && seg.keyframes.length) {
          kf = seg.keyframes.find((k) => k.image_path === seg.preview_frame_path) || seg.keyframes[0];
        }
        const imgHtml = kf
          ? `<img src="/videos/${encodeURIComponent(currentJobId)}/frames/${encodeURIComponent(kf.frame_id)}" alt="${kf.frame_id}" onclick="seekTo(${seg.start_seconds})" />`
          : "";
        const speakers = seg.speakers && seg.speakers.length
          ? `<span class="badge">${seg.speakers.map(escapeHtml).join(", ")}</span>`
          : "";
        const captions = (seg.keyframes || [])
          .map((k) => k.caption)
          .filter(Boolean);
        const captionHtml = captions.length
          ? `<div class="muted" style="font-size: 0.8rem; margin-top: 0.25rem;"><strong>Visual:</strong> ${escapeHtml(captions[0])}</div>`
          : "";
        const textHtml = seg.transcript_text
          ? escapeHtml(seg.transcript_text)
          : captions.length
          ? ""
          : '<span class="muted">Visual scene segment</span>';
        return `
          <div class="seg-item" data-start="${seg.start_seconds}" data-end="${seg.end_seconds}">
            ${imgHtml}
            <div style="flex: 1;">
              <div class="row" style="margin-bottom: 0.3rem;">
                <button type="button" class="ts-btn" onclick="seekTo(${seg.start_seconds})">
                  ${seg.start_seconds.toFixed(2)}s &ndash; ${seg.end_seconds.toFixed(2)}s
                </button>
                <span class="muted">${seg.segment_id}</span>
                ${speakers}
              </div>
              <div style="font-size: 0.9rem;">${textHtml}</div>
              ${captionHtml}
            </div>
          </div>
        `;
      }).join("");
    }

    async function checkHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        const badge = document.getElementById("healthBadge");
        badge.textContent = `${data.status} v${data.version}`;
        badge.className = "badge ok";
      } catch {
        const badge = document.getElementById("healthBadge");
        badge.textContent = "offline";
        badge.className = "badge err";
      }
    }

    async function refreshJobs(selectId = null) {
      const res = await fetch("/videos");
      const data = await res.json();
      jobSelect.innerHTML = "";
      if (!data.jobs.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No video jobs yet";
        jobSelect.appendChild(opt);
        stageBadges.innerHTML = "";
        currentTimeline = null;
        currentJobId = null;
        segCount.textContent = "";
        timelineContainer.innerHTML = '<p class="muted">Upload a video to begin.</p>';
        return;
      }
      for (const job of data.jobs) {
        const opt = document.createElement("option");
        opt.value = job.media_job_id;
        opt.textContent = `${job.source_filename} (${job.overall_status})`;
        jobSelect.appendChild(opt);
      }
      if (selectId) {
        jobSelect.value = selectId;
      }
      await loadSelectedJob();
    }

    function renderStageBadges(stages) {
      stageBadges.innerHTML = Object.entries(stages)
        .map(([name, rec]) => {
          const cls =
            rec.status === "completed"
              ? "ok"
              : rec.status === "failed"
              ? "err"
              : rec.status === "running"
              ? "warn"
              : "";
          return `<span class="badge ${cls}">${name.replace(/_/g, " ")}: ${rec.status}</span>`;
        })
        .join("");
    }

    function stopPolling() {
      if (pollTimer !== null) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    }

    async function pollUntilDone(jobId) {
      stopPolling();
      let inFlight = false;
      const checkOnce = async () => {
        if (inFlight) return true;
        inFlight = true;
        try {
          const res = await fetch(`/videos/${encodeURIComponent(jobId)}/status`);
          if (!res.ok) {
            return false;
          }
          const st = await res.json();
          renderStageBadges(st.stages);
          if (st.overall_status === "completed") {
            uploadStatus.textContent = "Ready!";
            await refreshJobs(jobId);
            return false;
          }
          if (st.overall_status === "failed") {
            const firstErr = Object.values(st.errors || {})[0] || "Stage failed";
            uploadStatus.textContent = `Processing failed: ${firstErr}`;
            await refreshJobs(jobId);
            return false;
          }
          const running = Object.entries(st.stages)
            .filter(([, r]) => r.status === "running")
            .map(([n]) => n.replace(/_/g, " "));
          uploadStatus.textContent = running.length
            ? `Running: ${running.join(" + ")}...`
            : "Processing in background...";
          return true;
        } finally {
          inFlight = false;
        }
      };

      if (await checkOnce()) {
        pollTimer = setInterval(async () => {
          if (!(await checkOnce())) {
            stopPolling();
          }
        }, 1000);
      }
    }

    async function loadSelectedJob() {
      const jobId = jobSelect.value;
      if (!jobId) return;
      player.src = `/videos/${encodeURIComponent(jobId)}/media/video`;

      const statusRes = await fetch(`/videos/${encodeURIComponent(jobId)}/status`);
      if (statusRes.ok) {
        const st = await statusRes.json();
        renderStageBadges(st.stages);
      }

      const tlRes = await fetch(`/videos/${encodeURIComponent(jobId)}/timeline`);
      if (!tlRes.ok) {
        currentTimeline = null;
        currentJobId = jobId;
        segCount.textContent = "";
        timelineContainer.innerHTML = '<p class="muted">Timeline not generated yet. Click Process.</p>';
        return;
      }
      currentJobId = jobId;
      currentTimeline = await tlRes.json();
      renderTimeline();
    }

    async function processSelected(force = false) {
      const jobId = jobSelect.value;
      if (!jobId) return;
      uploadStatus.textContent = force
        ? "Queuing rebuild..."
        : "Queuing background processing...";
      const url = `/videos/${encodeURIComponent(jobId)}/process?async_mode=true${force ? "&force=true" : ""}`;
      const res = await fetch(url, { method: "POST" });
      if (res.ok) {
        await pollUntilDone(jobId);
      } else {
        let msg = `Processing failed (${res.status})`;
        try {
          const err = await res.json();
          if (err.detail) msg = `Processing failed: ${err.detail}`;
        } catch {}
        uploadStatus.textContent = msg;
        await refreshJobs(jobId);
      }
    }

    async function deleteSelected() {
      const jobId = jobSelect.value;
      if (!jobId) return;
      await fetch(`/videos/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      qaResult.innerHTML = "";
      await refreshJobs();
    }

    document.getElementById("uploadForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!fileInput.files.length) return;
      const formData = new FormData();
      formData.append("file", fileInput.files[0]);
      formData.append(
        "authorized",
        document.getElementById("authorizedCheck").checked ? "true" : "false"
      );

      uploadBtn.disabled = true;
      uploadStatus.textContent = "Uploading video...";
      try {
        const upRes = await fetch("/videos", { method: "POST", body: formData });
        if (!upRes.ok) {
          const err = await upRes.json();
          uploadStatus.textContent = `Upload failed: ${err.detail || upRes.status}`;
          return;
        }
        const upData = await upRes.json();
        uploadStatus.textContent = "Queuing parallel audio & vision extraction...";
        const procRes = await fetch(
          `/videos/${encodeURIComponent(upData.media_job_id)}/process?async_mode=true`,
          { method: "POST" }
        );
        if (procRes.ok) {
          await refreshJobs(upData.media_job_id);
          await pollUntilDone(upData.media_job_id);
        } else {
          let msg = `Processing failed (${procRes.status})`;
          try {
            const err = await procRes.json();
            if (err.detail) msg = `Processing failed: ${err.detail}`;
          } catch {}
          uploadStatus.textContent = msg;
          await refreshJobs(upData.media_job_id);
        }
      } finally {
        uploadBtn.disabled = false;
      }
    });

    document.getElementById("askForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const jobId = jobSelect.value;
      if (!jobId) return;
      const payload = { question: document.getElementById("questionInput").value.trim() };
      const startTs = document.getElementById("startTs").value;
      const endTs = document.getElementById("endTs").value;
      if (startTs !== "") payload.start_ts = parseFloat(startTs);
      if (endTs !== "") payload.end_ts = parseFloat(endTs);

      qaResult.innerHTML = '<div class="qa-answer-box muted">Retrieving multimodal evidence...</div>';
      const res = await fetch(`/videos/${encodeURIComponent(jobId)}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        qaResult.innerHTML = `<div class="qa-answer-box"><span class="badge err">${escapeHtml(data.detail || "Error")}</span></div>`;
        return;
      }
      const statusBadge = data.insufficient_evidence
        ? '<span class="badge warn">Insufficient Evidence</span>'
        : '<span class="badge ok">Grounded Answer</span>';
      const cites = (data.citations || []).map((c) =>
        `<button type="button" class="ts-btn" onclick="seekTo(${c.start_seconds})">[${c.start_seconds.toFixed(2)}s &ndash; ${c.end_seconds.toFixed(2)}s]</button>`
      ).join(" ");
      const frames = (data.frame_references || []).map((f) =>
        `<img class="frame-thumb" src="/videos/${encodeURIComponent(jobId)}/frames/${encodeURIComponent(f.frame_id)}" title="${f.timestamp_seconds.toFixed(2)}s" onclick="seekTo(${f.timestamp_seconds})" />`
      ).join("");
      const snippets = (data.transcript_snippets || []).map((s) =>
        `<div class="muted" style="margin-top:0.35rem;"><strong>[${s.start_seconds.toFixed(2)}s]</strong> ${escapeHtml(s.text)}</div>`
      ).join("");
      const modeTip = data.model_name === "extractive:grounded"
        ? `<div class="muted" style="font-size:0.77rem;margin-top:0.45rem;">Extractive mode (set <code>VIDEO_AI_VLM_BACKEND=openai_compatible</code> or <code>hf</code> in <code>.env</code> for generative VLM answers).</div>`
        : "";
      qaResult.innerHTML = `
        <div class="qa-answer-box">
          <div class="row" style="margin-bottom: 0.45rem;">${statusBadge} <span class="muted">${escapeHtml(data.model_name)}</span></div>
          <p style="margin: 0.35rem 0 0.55rem; font-size: 0.94rem;">${escapeHtml(data.answer)}</p>
          <div class="row">${cites}</div>
          ${frames ? `<div class="row" style="margin-top: 0.6rem;">${frames}</div>` : ""}
          ${snippets}
          ${modeTip}
        </div>
      `;
    });

    jobSelect.addEventListener("change", loadSelectedJob);
    checkHealth();
    refreshJobs();
  </script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def timeline_qa_ui() -> HTMLResponse:
    """Serve the light-theme timeline viewer and grounded QA Studio UI."""
    return HTMLResponse(content=_UI_HTML)
