/* KneeKinematics 2D — Interactive Video Overlay, Plotly Telemetry, Manual Calibration & Live Sidebar */

(() => {
  "use strict";

  const MARKER_COLORS = {
    HIP: "#00E5FF",
    KNEE: "#10B981",
    ANKLE: "#F59E0B",
  };
  const CALIBRATION_ORDER = [
    { key: "HIP", label: "#1 HIP (Greater Trochanter)" },
    { key: "KNEE", label: "#2 KNEE (Lateral Femoral Epicondyle)" },
    { key: "ANKLE", label: "#3 ANKLE (Lateral Malleolus)" },
  ];

  // State
  let session = null;
  let currentFrameIdx = 0;
  let rafId = null;
  let lastGraphCursorUpdateMs = 0;

  // Zoom & Pan state
  let zoomLevel = 1.0;
  let panX = 0;
  let panY = 0;
  let isPanning = false;
  let panStartX = 0;
  let panStartY = 0;

  // Manual calibration state
  let calibrationActive = false;
  let calibrationFrameIdx = 0;
  let calibrationClicks = {}; // { HIP: [x,y], KNEE: [x,y], ANKLE: [x,y] }

  // DOM Elements
  const el = (id) => document.getElementById(id);
  const video = el("analysisVideo");
  const canvas = el("overlayCanvas");
  const ctx = canvas.getContext("2d");
  const zoomStage = el("zoomStage");
  const viewportContainer = el("viewportContainer");
  const frameSlider = el("frameSlider");

  // Format helpers
  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
    return Number(v).toFixed(digits);
  }
  function fmtSigned(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
    const n = Number(v);
    return (n >= 0 ? "+" : "") + n.toFixed(digits);
  }

  function showLoading(title, desc) {
    el("loadingTitle").textContent = title || "Processing Video Frame-by-Frame...";
    el("loadingDesc").textContent =
      desc ||
      "Extracting native timestamps, tracking HIP / KNEE / ANKLE physical markers, and computing exact sagittal joint kinematics.";
    el("loadingOverlay").style.display = "flex";
  }

  function hideLoading() {
    el("loadingOverlay").style.display = "none";
  }

  // Binary search frame index closest to video currentTime
  function findFrameByTime(tSec) {
    if (!session || !session.frames || session.frames.length === 0) return 0;
    const frames = session.frames;
    let lo = 0;
    let hi = frames.length - 1;
    if (tSec <= frames[0].timestamp_s) return 0;
    if (tSec >= frames[hi].timestamp_s) return hi;

    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const mt = frames[mid].timestamp_s;
      if (mt < tSec) lo = mid + 1;
      else if (mt > tSec) hi = mid - 1;
      else return mid;
    }
    if (lo >= frames.length) return frames.length - 1;
    if (lo <= 0) return 0;
    const prevDiff = Math.abs(frames[lo - 1].timestamp_s - tSec);
    const currDiff = Math.abs(frames[lo].timestamp_s - tSec);
    return prevDiff <= currDiff ? lo - 1 : lo;
  }

  // Seek video and UI to exact frame index
  function seekToFrame(frameIdx, updateGraphCursor = true) {
    if (!session || !session.frames.length) return;
    const clamped = Math.max(0, Math.min(session.frames.length - 1, Math.round(frameIdx)));
    if (!video.paused) {
      video.pause();
      updatePlayButtonLabel();
    }
    currentFrameIdx = clamped;
    const targetTime = session.frames[clamped].timestamp_s;
    // Small +0.4ms epsilon avoids landing just prior to keyframe/PTS boundary in H.264 decoders
    video.currentTime = Math.max(0, targetTime + 0.0004);
    renderCurrentFrameState(updateGraphCursor);
  }

  // Update Play/Pause button text
  function updatePlayButtonLabel() {
    el("btnPlayPause").textContent = video.paused ? "▶ Play" : "⏸ Pause";
  }

  // Apply CSS transform for Zoom & Pan
  function applyZoomTransform() {
    if (zoomLevel <= 1.001) {
      zoomLevel = 1.0;
      panX = 0;
      panY = 0;
    }
    zoomStage.style.transform = `translate(${panX}px, ${panY}px) scale(${zoomLevel})`;
    el("zoomReadout").textContent = `${zoomLevel.toFixed(1)}×`;
    viewportContainer.style.cursor = calibrationActive
      ? "crosshair"
      : zoomLevel > 1.0
      ? isPanning
        ? "grabbing"
        : "grab"
      : "default";
  }

  // Render vector skeletal overlay, markers, angle arc, trails & calibration points on Canvas
  function drawCanvasOverlay(record) {
    if (!session) return;
    const vw = session.video.width;
    const vh = session.video.height;
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }
    ctx.clearRect(0, 0, vw, vh);

    const scale = Math.max(0.75, Math.min(1.8, Math.min(vw, vh) / 900));

    // If Manual Calibration Mode is active, draw user-clicked calibration markers
    if (calibrationActive) {
      const hipPt = calibrationClicks.HIP;
      const kneePt = calibrationClicks.KNEE;
      const anklePt = calibrationClicks.ANKLE;

      ctx.lineWidth = 4 * scale;
      if (hipPt && kneePt) {
        ctx.strokeStyle = "#00E5FF";
        ctx.beginPath();
        ctx.moveTo(hipPt[0], hipPt[1]);
        ctx.lineTo(kneePt[0], kneePt[1]);
        ctx.stroke();
      }
      if (kneePt && anklePt) {
        ctx.strokeStyle = "#10B981";
        ctx.beginPath();
        ctx.moveTo(kneePt[0], kneePt[1]);
        ctx.lineTo(anklePt[0], anklePt[1]);
        ctx.stroke();
      }

      for (const m of ["HIP", "KNEE", "ANKLE"]) {
        const pt = calibrationClicks[m];
        if (!pt) continue;
        const col = MARKER_COLORS[m];
        const r = 16 * scale;
        ctx.strokeStyle = col;
        ctx.lineWidth = 3 * scale;
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 5 * scale, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = `bold ${Math.round(16 * scale)}px Consolas, monospace`;
        ctx.fillStyle = "#070A0F";
        ctx.fillRect(pt[0] + r + 6, pt[1] - 14 * scale, 205 * scale, 24 * scale);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(pt[0] + r + 6, pt[1] - 14 * scale, 205 * scale, 24 * scale);
        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(`${m} (${pt[0].toFixed(0)}, ${pt[1].toFixed(0)})`, pt[0] + r + 12, pt[1] + 4 * scale);
      }
      return;
    }

    if (!record) return;

    const showSkeleton = el("chkShowSkeleton").checked;
    const showLabels = el("chkShowLabels").checked;
    const showTrails = el("chkShowTrails").checked;

    // 1. Optional recent trajectory trail (past 25 frames)
    if (showTrails) {
      const trailStart = Math.max(0, record.frame_index - 25);
      for (const m of ["HIP", "KNEE", "ANKLE"]) {
        ctx.strokeStyle = MARKER_COLORS[m];
        ctx.lineWidth = 2.2 * scale;
        ctx.globalAlpha = 0.48;
        ctx.beginPath();
        let started = false;
        for (let i = trailStart; i <= record.frame_index; i++) {
          const obs = session.frames[i].markers[m];
          if (obs && obs.x !== null && obs.y !== null) {
            if (!started) {
              ctx.moveTo(obs.x, obs.y);
              started = true;
            } else {
              ctx.lineTo(obs.x, obs.y);
            }
          } else {
            started = false;
          }
        }
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }
    }

    const hip = record.markers.HIP;
    const knee = record.markers.KNEE;
    const ankle = record.markers.ANKLE;
    const hasHip = hip && hip.x !== null && hip.y !== null;
    const hasKnee = knee && knee.x !== null && knee.y !== null;
    const hasAnkle = ankle && ankle.x !== null && ankle.y !== null;

    // 2. Skeletal lines: HIP -> KNEE and KNEE -> ANKLE + Live Angle Arc
    if (showSkeleton) {
      ctx.lineCap = "round";
      if (hasHip && hasKnee) {
        ctx.strokeStyle = "rgba(0, 229, 255, 0.92)";
        ctx.lineWidth = 4.5 * scale;
        ctx.beginPath();
        ctx.moveTo(hip.x, hip.y);
        ctx.lineTo(knee.x, knee.y);
        ctx.stroke();
      }
      if (hasKnee && hasAnkle) {
        ctx.strokeStyle = "rgba(16, 185, 129, 0.92)";
        ctx.lineWidth = 4.5 * scale;
        ctx.beginPath();
        ctx.moveTo(knee.x, knee.y);
        ctx.lineTo(ankle.x, ankle.y);
        ctx.stroke();
      }

      // Draw knee included angle sector & live flexion degree text at knee
      if (record.is_valid_geometry && hasHip && hasKnee && hasAnkle && record.flexion_angle_deg !== null) {
        const a1 = Math.atan2(hip.y - knee.y, hip.x - knee.x);
        const a2 = Math.atan2(ankle.y - knee.y, ankle.x - knee.x);
        let diff = a2 - a1;
        while (diff <= -Math.PI) diff += Math.PI * 2;
        while (diff > Math.PI) diff -= Math.PI * 2;

        const arcRadius = 46 * scale;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(knee.x, knee.y);
        ctx.arc(knee.x, knee.y, arcRadius, a1, a1 + diff, diff < 0);
        ctx.closePath();
        ctx.fillStyle = "rgba(0, 229, 255, 0.22)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(knee.x, knee.y, arcRadius, a1, a1 + diff, diff < 0);
        ctx.strokeStyle = "#00E5FF";
        ctx.lineWidth = 2.6 * scale;
        ctx.stroke();
        ctx.restore();

        const midAng = a1 + diff * 0.5;
        const tx = knee.x + Math.cos(midAng) * (arcRadius + 28 * scale);
        const ty = knee.y + Math.sin(midAng) * (arcRadius + 16 * scale);
        ctx.font = `bold ${Math.round(17 * scale)}px "JetBrains Mono", Consolas, monospace`;
        const angleTxt = `${record.flexion_angle_deg.toFixed(1)}° flex`;
        const tw = ctx.measureText(angleTxt).width;
        const bx = Math.max(10, Math.min(vw - tw - 22, tx - tw / 2));
        const by = Math.max(28 * scale, Math.min(vh - 18, ty));

        ctx.fillStyle = "rgba(7, 10, 15, 0.84)";
        ctx.fillRect(bx - 7, by - 18 * scale, tw + 14, 24 * scale);
        ctx.strokeStyle = "rgba(0, 229, 255, 0.7)";
        ctx.lineWidth = 1.4;
        ctx.strokeRect(bx - 7, by - 18 * scale, tw + 14, 24 * scale);
        ctx.fillStyle = "#00E5FF";
        ctx.fillText(angleTxt, bx, by);
      }
    }

    // 3. Physical marker rings, center points, and labels
    for (const m of ["HIP", "KNEE", "ANKLE"]) {
      const obs = record.markers[m];
      if (!obs || obs.x === null || obs.y === null) continue;
      const baseCol = MARKER_COLORS[m];
      const ringCol = obs.status === "PARTIAL_OCCLUSION" ? "#FB923C" : baseCol;
      const rOuter = 16 * scale;
      const rInner = 6.5 * scale;

      // Dark halo + colored confidence ring
      ctx.beginPath();
      ctx.arc(obs.x, obs.y, rOuter, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(7, 10, 15, 0.9)";
      ctx.lineWidth = 5 * scale;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(obs.x, obs.y, rOuter, 0, Math.PI * 2);
      ctx.strokeStyle = ringCol;
      ctx.lineWidth = 2.6 * scale;
      ctx.stroke();

      // Center point
      ctx.beginPath();
      ctx.arc(obs.x, obs.y, rInner, 0, Math.PI * 2);
      ctx.fillStyle = "#FFFFFF";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(obs.x, obs.y, rInner * 0.68, 0, Math.PI * 2);
      ctx.fillStyle = baseCol;
      ctx.fill();

      // Label tag: HIP / KNEE / ANKLE + (X, Y) + Confidence
      if (showLabels) {
        const label = `${m} (${obs.x.toFixed(0)}, ${obs.y.toFixed(0)}) ${obs.confidence_pct.toFixed(0)}%`;
        ctx.font = `bold ${Math.round(14.5 * scale)}px "JetBrains Mono", Consolas, monospace`;
        const lw = ctx.measureText(label).width;
        const placeLeft = obs.x > vw * 0.66;
        const lx = placeLeft
          ? Math.max(10, obs.x - rOuter - lw - 18)
          : Math.min(vw - lw - 18, obs.x + rOuter + 10);
        const ly = Math.max(26 * scale, Math.min(vh - 14, obs.y + 5 * scale));

        ctx.fillStyle = "rgba(10, 15, 23, 0.85)";
        ctx.fillRect(lx - 6, ly - 16 * scale, lw + 12, 22 * scale);
        ctx.strokeStyle = ringCol;
        ctx.lineWidth = 1.3;
        ctx.strokeRect(lx - 6, ly - 16 * scale, lw + 12, 22 * scale);
        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(label, lx, ly);
      }
    }
  }

  // Update HUD, Timeline, Right Sidebar Section 1 & Section 5, and Warning Banner for current frame
  function renderCurrentFrameState(updateGraphCursor = false) {
    if (!session || !session.frames.length) return;
    const rec = session.frames[currentFrameIdx];
    if (!rec) return;

    frameSlider.value = String(rec.frame_index);

    // Viewport HUD
    el("hudFrame").textContent = String(rec.frame_index).padStart(4, "0");
    el("hudTime").textContent = `${rec.timestamp_s.toFixed(3)} s`;
    el("hudConf").textContent = `${rec.mean_confidence_pct.toFixed(1)}%`;
    el("hudPhase").textContent = rec.phase.toUpperCase();
    el("hudFlexion").textContent = rec.flexion_angle_deg !== null ? `${rec.flexion_angle_deg.toFixed(1)}°` : "INVALID";
    el("hudIncluded").textContent = rec.included_angle_deg !== null ? `${rec.included_angle_deg.toFixed(1)}°` : "—";

    // Warning banner when markers are occluded/lost or frame is unreliable
    const warnBanner = el("frameWarningBanner");
    if (rec.warnings && rec.warnings.length > 0) {
      warnBanner.textContent = `⚠ FRAME ${rec.frame_index} FLAG: ${rec.warnings.join(" | ")}`;
      warnBanner.style.display = "block";
    } else {
      warnBanner.style.display = "none";
    }

    // Sidebar Section 1 — Current Frame
    el("sbFrameNum").textContent = `${rec.frame_index} / ${session.frames.length - 1}`;
    el("sbTimestamp").textContent = rec.timestamp_s.toFixed(3);
    el("sbFlexionAngle").textContent = fmtNum(rec.flexion_angle_deg, 2);
    el("sbIncludedAngle").textContent = fmtNum(rec.included_angle_deg, 2);
    el("sbInstVelocity").textContent = fmtSigned(rec.angular_velocity_deg_s, 2);
    el("sbInstAccel").textContent = fmtSigned(rec.angular_acceleration_deg_s2, 1);
    el("sbPhaseBadge").textContent = rec.phase;

    // Sidebar Section 3 — Current Angular Velocity live mirror
    el("sbCurrVel2").textContent = fmtSigned(rec.angular_velocity_deg_s, 2);

    // Sidebar Section 5 — Live Marker Coordinates Table
    for (const [mKey, prefix] of [["HIP", "hip"], ["KNEE", "knee"], ["ANKLE", "ankle"]]) {
      const obs = rec.markers[mKey];
      const row = el(`rowMarker${mKey}`);
      row.classList.remove("row-lost", "row-partial");
      if (!obs || obs.status === "LOST" || obs.x === null) {
        row.classList.add("row-lost");
        el(`${prefix}X`).textContent = "LOST";
        el(`${prefix}Y`).textContent = "LOST";
        el(`${prefix}Conf`).textContent = "0.0%";
      } else {
        if (obs.status === "PARTIAL_OCCLUSION") row.classList.add("row-partial");
        el(`${prefix}X`).textContent = obs.x.toFixed(1);
        el(`${prefix}Y`).textContent = obs.y.toFixed(1);
        el(`${prefix}Conf`).textContent = `${obs.confidence_pct.toFixed(1)}%`;
      }
    }

    // Redraw vector Canvas
    drawCanvasOverlay(rec);

    // Synchronize vertical cursor across time-series graphs (throttled during fast 60fps playback)
    const now = performance.now();
    if (updateGraphCursor || now - lastGraphCursorUpdateMs > 95) {
      lastGraphCursorUpdateMs = now;
      updatePlotlyPlayheadLine(rec.timestamp_s);
    }
  }

  function updatePlotlyPlayheadLine(timeSec) {
    const cursorShape = {
      type: "line",
      xref: "x",
      yref: "paper",
      x0: timeSec,
      x1: timeSec,
      y0: 0,
      y1: 1,
      line: { color: "rgba(0, 229, 255, 0.72)", width: 1.5, dash: "dot" },
    };

    for (const [divId, figKey] of [
      ["plotAngle", "angle"],
      ["plotVelocity", "velocity"],
      ["plotAcceleration", "acceleration"],
    ]) {
      const node = el(divId);
      if (!node || !node.data || !session || !session.figures[figKey]) continue;
      const baseShapes = (session.figures[figKey].layout && session.figures[figKey].layout.shapes) || [];
      Plotly.relayout(node, { shapes: [...baseShapes, cursorShape] });
    }
  }

  // Populate static summary metrics (Sections 2, 3, 4), Repetition Table, Quality Audit, Timeline Track, and 5 Graphs
  function populateSessionDashboard(data) {
    session = data;
    window.__lastSession = data;
    currentFrameIdx = 0;

    el("emptyStateCard").style.display = "none";
    el("videoAnalysisSection").style.display = "block";
    el("graphsAnalysisSection").style.display = "flex";
    el("btnManualCalibrate").disabled = false;

    document.querySelectorAll(".btn-export").forEach((b) => {
      b.disabled = !data.summary.has_valid_data;
    });

    const v = data.video;
    el("videoMetaBadge").textContent = `${v.filename} • ${v.width}×${v.height} • ${v.fps.toFixed(2)} FPS • ${v.total_frames} frames (${v.duration_s.toFixed(2)}s)`;

    frameSlider.min = "0";
    frameSlider.max = String(Math.max(0, data.frames.length - 1));
    frameSlider.value = "0";

    // Build visual timeline flag bar (repetition bands + occlusion warning ticks)
    buildTimelineFlagTrack(data);

    // Populate Right Sidebar Sections 2, 3, 4
    const s = data.summary;
    if (s && s.has_valid_data) {
      const rom = s.rom;
      const vel = s.velocity;
      const acc = s.acceleration;
      const dur = s.duration;
      const qObj = s.quality.objective;
      const qHeu = s.quality.heuristic;

      // Section 2 — ROM
      el("sbMaxFlexion").textContent = fmtNum(rom.max_flexion_deg, 2);
      el("sbMinFlexion").textContent = fmtNum(rom.min_flexion_deg, 2);
      el("sbTotalRom").textContent = fmtNum(rom.total_rom_deg, 2);
      el("sbAvgAngle").textContent = fmtNum(rom.average_angle_deg, 2);
      el("sbInitialAngle").textContent = fmtNum(rom.initial_angle_deg, 2);
      el("sbFinalAngle").textContent = fmtNum(rom.final_angle_deg, 2);

      // Section 3 — Movement Speed & Acceleration
      el("sbMaxVel").textContent = fmtSigned(vel.max_angular_velocity_deg_s, 1);
      el("sbMinVel").textContent = fmtSigned(vel.min_angular_velocity_deg_s, 1);
      el("sbAvgVel").textContent = `${fmtNum(vel.average_angular_speed_deg_s, 1)} (${fmtSigned(vel.average_signed_velocity_deg_s, 1)})`;
      el("sbMaxAcc").textContent = fmtSigned(acc.max_angular_acceleration_deg_s2, 0);
      el("sbMinAvgAcc").textContent = `${fmtSigned(acc.min_angular_acceleration_deg_s2, 0)} / ${fmtNum(acc.average_abs_acceleration_deg_s2, 0)} °/s²`;

      // Section 4 — Movement Performance
      el("sbTotalDuration").textContent = `${fmtNum(dur.total_video_duration_s, 2)}s / ${fmtNum(dur.active_movement_duration_s, 2)}s`;
      el("sbFlexDuration").textContent = `${fmtNum(dur.flexion_phase_duration_s, 3)} s`;
      el("sbExtDuration").textContent = `${fmtNum(dur.extension_phase_duration_s, 3)} s`;
      el("sbTimeToMax").textContent = `${fmtNum(dur.time_to_max_flexion_s, 3)} s`;
      el("sbNumReps").textContent = String(dur.completed_cycles);
      el("sbSmoothness").textContent =
        qObj.sparc_spectral_arc_length !== null
          ? `${qObj.sparc_spectral_arc_length.toFixed(2)} (${fmtNum(qHeu.smoothness_index_0_100, 0)}/100)`
          : "N/A";
      el("sbRomConsistency").textContent =
        qObj.rom_cv_pct !== null
          ? `CV ${qObj.rom_cv_pct.toFixed(1)}% (${fmtNum(qHeu.rom_consistency_index_0_100, 0)}/100)`
          : "Single/0 Cycle (N/A)";
    } else {
      [
        "sbMaxFlexion", "sbMinFlexion", "sbTotalRom", "sbAvgAngle", "sbInitialAngle", "sbFinalAngle",
        "sbMaxVel", "sbMinVel", "sbAvgVel", "sbMaxAcc", "sbMinAvgAcc",
        "sbTotalDuration", "sbFlexDuration", "sbExtDuration", "sbTimeToMax", "sbNumReps", "sbSmoothness", "sbRomConsistency"
      ].forEach((id) => { el(id).textContent = "N/A"; });
    }

    populateRepetitionTable(data.repetitions);
    populateQualityAuditTable(data.summary);
    renderAllPlotlyGraphs(data.figures);

    // Load browser-compatible H.264 video stream
    zoomLevel = 1.0;
    panX = 0;
    panY = 0;
    applyZoomTransform();

    video.src = `${data.preview_video_url}?t=${Date.now()}`;
    video.playbackRate = parseFloat(el("speedSelect").value) || 1.0;
    video.load();

    video.onloadedmetadata = () => {
      seekToFrame(0, true);
      if (data.tracking && data.tracking.requires_manual_calibration) {
        enterManualCalibrationMode(0);
      }
    };
  }

  function buildTimelineFlagTrack(data) {
    const track = el("timelineFlagTrack");
    track.innerHTML = "";
    const total = Math.max(1, data.frames.length - 1);

    // Completed repetition spans in emerald/teal
    (data.repetitions || []).forEach((rep) => {
      const seg = document.createElement("div");
      const leftPct = (rep.start_frame / total) * 100;
      const widthPct = Math.max(0.5, ((rep.end_frame - rep.start_frame) / total) * 100);
      seg.style.cssText = `position:absolute;top:0;bottom:0;left:${leftPct}%;width:${widthPct}%;background:rgba(16,185,129,0.45);`;
      track.appendChild(seg);
    });

    // Flagged / lost frames in amber or coral
    data.frames.forEach((f) => {
      if (!f.is_valid_geometry) {
        const tick = document.createElement("div");
        const leftPct = (f.frame_index / total) * 100;
        tick.style.cssText = `position:absolute;top:0;bottom:0;left:${leftPct}%;width:${Math.max(0.4, 100 / total)}%;background:#F43F5E;`;
        track.appendChild(tick);
      } else if (!f.is_reliable) {
        const tick = document.createElement("div");
        const leftPct = (f.frame_index / total) * 100;
        tick.style.cssText = `position:absolute;top:0;bottom:0;left:${leftPct}%;width:${Math.max(0.35, 100 / total)}%;background:#F59E0B;`;
        track.appendChild(tick);
      }
    });
  }

  function populateRepetitionTable(reps) {
    const tbody = el("repetitionTableBody");
    tbody.innerHTML = "";
    if (!reps || reps.length === 0) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="8" style="color:#94A3B8;text-align:center;">No completed baseline-to-peak-to-baseline movement cycles detected.</td>`;
      tbody.appendChild(tr);
      return;
    }
    reps.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>Rep ${r.rep_number}</strong></td>
        <td>${r.max_flexion_deg.toFixed(2)}°</td>
        <td>${r.min_flexion_deg.toFixed(2)}°</td>
        <td style="color:#00E5FF;font-weight:700;">${r.rom_deg.toFixed(2)}°</td>
        <td>${r.duration_s.toFixed(3)} s</td>
        <td>${r.flexion_duration_s.toFixed(2)}s / ${r.extension_duration_s.toFixed(2)}s</td>
        <td>${r.symmetry_ratio !== null ? r.symmetry_ratio.toFixed(2) : "N/A"}</td>
        <td><button class="btn btn-sm btn-secondary" data-seek="${r.peak_frame}">Frame ${r.peak_frame}</button></td>
      `;
      tr.querySelector("button").addEventListener("click", () => seekToFrame(r.peak_frame, true));
      tbody.appendChild(tr);
    });
  }

  function populateQualityAuditTable(summary) {
    const tbody = el("qualityAuditBody");
    tbody.innerHTML = "";
    if (!summary || !summary.quality) return;
    const o = summary.quality.objective || {};
    const h = summary.quality.heuristic || {};

    const rows = [
      ["OBJECTIVE", "SPARC Spectral Arc Length (Smoothness)", o.sparc_spectral_arc_length !== null ? o.sparc_spectral_arc_length.toFixed(3) : "N/A"],
      ["OBJECTIVE", "RMS Angular Jerk", o.rms_angular_jerk_deg_s3 !== null ? `${o.rms_angular_jerk_deg_s3.toFixed(1)} °/s³` : "N/A"],
      ["OBJECTIVE", "Peak Flexion Velocity CV", o.vel_peak_cv_pct !== null ? `${o.vel_peak_cv_pct.toFixed(2)}%` : "N/A (<2 reps)"],
      ["OBJECTIVE", "Rep-to-Rep ROM Variation (SD / CV)", o.rom_cv_pct !== null ? `±${o.rom_sd_deg.toFixed(2)}° (${o.rom_cv_pct.toFixed(2)}%)` : "N/A (<2 reps)"],
      ["OBJECTIVE", "Movement Cycle Symmetry (Flex / Ext)", o.cycle_flex_ext_symmetry_ratio !== null ? o.cycle_flex_ext_symmetry_ratio.toFixed(3) : "N/A"],
      ["OBJECTIVE", "Valid Geometry / High-Confidence Coverage", `${fmtNum(o.valid_frame_coverage_pct, 1)}% / ${fmtNum(o.reliable_frame_pct, 1)}%`],
      ["OBJECTIVE", "Apparent 2D Segment Length CV (Thigh / Shank)", `${fmtNum(o.apparent_thigh_length_cv_pct, 2)}% / ${fmtNum(o.apparent_shank_length_cv_pct, 2)}%`],
      ["HEURISTIC", "Smoothness Composite Index (0–100)", h.smoothness_index_0_100 !== null ? `${h.smoothness_index_0_100.toFixed(1)} / 100` : "N/A"],
      ["HEURISTIC", "ROM Consistency Index (0–100)", h.rom_consistency_index_0_100 !== null ? `${h.rom_consistency_index_0_100.toFixed(1)} / 100` : "N/A"],
      ["HEURISTIC", "Tracking Stability Index (0–100)", h.tracking_quality_index_0_100 !== null ? `${h.tracking_quality_index_0_100.toFixed(1)} / 100` : "N/A"],
    ];

    rows.forEach(([kind, label, val]) => {
      const tr = document.createElement("tr");
      const badgeClass = kind === "OBJECTIVE" ? "badge-obj" : "badge-heu";
      tr.innerHTML = `
        <td><span class="${badgeClass}">${kind}</span></td>
        <td style="font-family:var(--font-sans);">${label}</td>
        <td>${val}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Render all 5 interactive Plotly graphs and attach click-to-seek handlers
  function renderAllPlotlyGraphs(figures) {
    const plotConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
    };

    const mapping = [
      ["plotAngle", figures.angle],
      ["plotVelocity", figures.velocity],
      ["plotAcceleration", figures.acceleration],
      ["plotTrajectory", figures.trajectory],
      ["plotRepetitions", figures.repetitions],
    ];

    mapping.forEach(([divId, figSpec]) => {
      const target = el(divId);
      if (!target || !figSpec) return;
      const clonedData = JSON.parse(JSON.stringify(figSpec.data || []));
      const clonedLayout = JSON.parse(JSON.stringify(figSpec.layout || {}));

      Plotly.react(target, clonedData, clonedLayout, plotConfig).then(() => {
        target.removeAllListeners && target.removeAllListeners("plotly_click");
        target.on("plotly_click", (evt) => {
          if (!evt || !evt.points || evt.points.length === 0) return;
          const pt = evt.points[0];
          let targetFrame = null;
          if (Array.isArray(pt.customdata) && typeof pt.customdata[0] === "number") {
            targetFrame = pt.customdata[0];
          } else if (typeof pt.x === "number" && divId !== "plotTrajectory") {
            targetFrame = findFrameByTime(pt.x);
          } else if (typeof pt.pointNumber === "number") {
            targetFrame = pt.pointNumber;
          }
          if (targetFrame !== null) {
            seekToFrame(targetFrame, true);
          }
        });
      });
    });
  }

  // Video playback animation loop for 60Hz overlay & sidebar updates
  function startPlaybackSyncLoop() {
    if (rafId !== null) cancelAnimationFrame(rafId);
    const tick = () => {
      if (!video.paused && !video.ended && session) {
        const idx = findFrameByTime(video.currentTime);
        if (idx !== currentFrameIdx) {
          currentFrameIdx = idx;
          renderCurrentFrameState(false);
        }
        rafId = requestAnimationFrame(tick);
      }
    };
    rafId = requestAnimationFrame(tick);
  }

  // Interactive Manual 3-Point Calibration Mode
  function enterManualCalibrationMode(frameIdx = 0) {
    if (!session) return;
    calibrationActive = true;
    calibrationFrameIdx = frameIdx;
    calibrationClicks = {};
    seekToFrame(frameIdx, true);
    el("calibrationBanner").style.display = "flex";
    el("btnCalApply").disabled = true;
    updateCalibrationPrompt();
    applyZoomTransform();
    drawCanvasOverlay(session.frames[currentFrameIdx]);
  }

  function exitManualCalibrationMode() {
    calibrationActive = false;
    calibrationClicks = {};
    el("calibrationBanner").style.display = "none";
    applyZoomTransform();
    if (session) renderCurrentFrameState(true);
  }

  function updateCalibrationPrompt() {
    const nextItem = CALIBRATION_ORDER.find((item) => !calibrationClicks[item.key]);
    if (nextItem) {
      el("calPromptText").innerHTML = `Frame ${calibrationFrameIdx}: Click <b>${nextItem.label}</b> directly on the video.`;
      el("btnCalApply").disabled = true;
    } else {
      el("calPromptText").innerHTML = `All 3 anatomical markers placed (HIP, KNEE, ANKLE). Click <b>Initialize Tracking</b> to track all frames.`;
      el("btnCalApply").disabled = false;
    }
  }

  async function submitManualCalibration() {
    if (!session || !calibrationClicks.HIP || !calibrationClicks.KNEE || !calibrationClicks.ANKLE) return;
    const cutoff = parseFloat(el("cutoffInput").value) || 6.0;
    showLoading(
      "Re-Tracking from Manual Calibration...",
      `Initializing optical marker models at Frame ${calibrationFrameIdx} and computing full biomechanical analysis.`
    );
    try {
      const resp = await fetch(`/api/sessions/${session.session_id}/calibrate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame_index: calibrationFrameIdx,
          markers: calibrationClicks,
          cutoff_hz: cutoff,
        }),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.detail || "Manual calibration failed.");
      calibrationActive = false;
      el("calibrationBanner").style.display = "none";
      populateSessionDashboard(payload);
    } catch (err) {
      alert(`Calibration Error: ${err.message}`);
    } finally {
      hideLoading();
    }
  }

  // API Upload & Sample Analyze Actions
  async function uploadAndAnalyzeFile(file) {
    if (!file) return;
    const mode = el("detectorModeSelect").value;
    const cutoff = parseFloat(el("cutoffInput").value) || 6.0;
    const formData = new FormData();
    formData.append("file", file);
    formData.append("detector_mode", mode);
    formData.append("cutoff_hz", String(cutoff));

    showLoading(
      `Analyzing ${file.name}...`,
      "Decoding frames, detecting HIP / KNEE / ANKLE physical markers, running multi-cue optical tracking, and computing sagittal kinematics."
    );
    try {
      const resp = await fetch("/api/analyze/upload?async_job=true", {
        method: "POST",
        body: formData,
      });
      let payload = await resp.json();
      if (!resp.ok) throw new Error(payload.detail || "Upload analysis failed.");

      if (payload.job_id && payload.status === "processing") {
        el("loadingTitle").textContent = `Processing ${file.name} on Biomechanics Engine...`;
        while (payload.status === "processing") {
          await new Promise((r) => setTimeout(r, 1500));
          const pollResp = await fetch(`/api/jobs/${payload.job_id}`);
          const pollData = await pollResp.json();
          if (!pollResp.ok) throw new Error(pollData.detail || "Job status check failed.");
          if (pollData.status === "failed") throw new Error(pollData.detail || "Video analysis failed.");
          if (pollData.status === "completed" && pollData.result) {
            payload = pollData.result;
            break;
          }
        }
      }

      exitManualCalibrationMode();
      populateSessionDashboard(payload);
    } catch (err) {
      alert(`Analysis Error: ${err.message}`);
    } finally {
      hideLoading();
    }
  }

  async function analyzeSampleVideo(filename) {
    if (!filename) return;
    const mode = el("detectorModeSelect").value;
    const cutoff = parseFloat(el("cutoffInput").value) || 6.0;
    showLoading(
      `Analyzing Workspace Video (${filename})...`,
      "Running frame-by-frame physical marker detection, optical flow + fiducial tracking, and biomechanical cycle analysis."
    );
    try {
      const resp = await fetch("/api/analyze/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename,
          detector_mode: mode,
          cutoff_hz: cutoff,
        }),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.detail || "Sample video analysis failed.");
      exitManualCalibrationMode();
      populateSessionDashboard(payload);
    } catch (err) {
      alert(`Analysis Error: ${err.message}`);
    } finally {
      hideLoading();
    }
  }

  // Trigger file downloads cleanly (showing feedback during Annotated Video rendering)
  async function handleExportDownload(kind) {
    if (!session) return;
    const url = session.exports[kind === "video" ? "annotated_video" : kind];
    if (!url) return;

    if (kind === "video" || kind === "pdf") {
      showLoading(
        kind === "video" ? "Rendering H.264 Annotated Video..." : "Generating Scientific PDF Report...",
        kind === "video"
          ? "Drawing tracked physical markers, skeletal vectors, knee angle arcs, and telemetry HUD across every frame."
          : "Compiling methodology, kinematic tables, embedded high-DPI charts, and tracking quality audit."
      );
    }
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || `Export (${kind}) failed.`);
      }
      const blob = await resp.blob();
      const disp = resp.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="?([^"]+)"?/);
      const fallbackExt = kind === "excel" ? "xlsx" : kind === "video" ? "mp4" : kind;
      const dlName = match ? match[1] : `knee_biomechanics.${fallbackExt}`;

      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = dlName;
      document.body.appendChild(a);
      a.click();
      setTimeout(() => {
        URL.revokeObjectURL(a.href);
        a.remove();
      }, 1500);
    } catch (err) {
      alert(`Export Error: ${err.message}`);
    } finally {
      hideLoading();
    }
  }

  // Event Listeners Setup
  function bindEvents() {
    el("videoFileInput").addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) uploadAndAnalyzeFile(f);
      e.target.value = "";
    });

    // Drag & Drop support on hero dropzone
    const dz = el("emptyStateCard");
    ["dragenter", "dragover"].forEach((evName) => {
      dz.addEventListener(evName, (e) => {
        e.preventDefault();
        dz.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evName) => {
      dz.addEventListener(evName, (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
      });
    });
    dz.addEventListener("drop", (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) uploadAndAnalyzeFile(f);
    });

    el("btnLoadSample").addEventListener("click", () => {
      analyzeSampleVideo(el("sampleVideoSelect").value);
    });
    el("btnHeroSample").addEventListener("click", () => {
      analyzeSampleVideo(el("sampleVideoSelect").value);
    });

    // Transport Controls
    el("btnPlayPause").addEventListener("click", () => {
      if (!session) return;
      if (calibrationActive) exitManualCalibrationMode();
      if (video.paused || video.ended) {
        if (video.ended) video.currentTime = 0;
        video.play();
      } else {
        video.pause();
      }
      updatePlayButtonLabel();
    });

    video.addEventListener("play", () => {
      updatePlayButtonLabel();
      startPlaybackSyncLoop();
    });
    video.addEventListener("pause", () => {
      updatePlayButtonLabel();
      renderCurrentFrameState(true);
    });
    video.addEventListener("ended", () => {
      updatePlayButtonLabel();
      if (session) {
        currentFrameIdx = session.frames.length - 1;
        renderCurrentFrameState(true);
      }
    });
    video.addEventListener("seeked", () => {
      if (video.paused && session) {
        renderCurrentFrameState(false);
      }
    });

    el("btnPrevFrame").addEventListener("click", () => seekToFrame(currentFrameIdx - 1, true));
    el("btnNextFrame").addEventListener("click", () => seekToFrame(currentFrameIdx + 1, true));
    el("btnReplay").addEventListener("click", () => {
      if (!session) return;
      if (calibrationActive) exitManualCalibrationMode();
      currentFrameIdx = 0;
      video.currentTime = 0;
      video.play();
    });

    frameSlider.addEventListener("input", () => {
      const idx = parseInt(frameSlider.value, 10);
      if (!Number.isNaN(idx)) seekToFrame(idx, false);
    });
    frameSlider.addEventListener("change", () => {
      const idx = parseInt(frameSlider.value, 10);
      if (!Number.isNaN(idx)) seekToFrame(idx, true);
    });

    el("speedSelect").addEventListener("change", () => {
      video.playbackRate = parseFloat(el("speedSelect").value) || 1.0;
    });

    // Overlay visibility checkboxes
    ["chkShowSkeleton", "chkShowLabels", "chkShowTrails"].forEach((id) => {
      el(id).addEventListener("change", () => {
        if (session) drawCanvasOverlay(session.frames[currentFrameIdx]);
      });
    });

    // Zoom & Pan controls
    el("btnZoomIn").addEventListener("click", () => {
      zoomLevel = Math.min(5.0, zoomLevel + 0.5);
      applyZoomTransform();
    });
    el("btnZoomOut").addEventListener("click", () => {
      zoomLevel = Math.max(1.0, zoomLevel - 0.5);
      applyZoomTransform();
    });
    el("btnZoomReset").addEventListener("click", () => {
      zoomLevel = 1.0;
      panX = 0;
      panY = 0;
      applyZoomTransform();
    });

    viewportContainer.addEventListener(
      "wheel",
      (e) => {
        if (!session) return;
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.25 : -0.25;
        zoomLevel = Math.max(1.0, Math.min(5.0, zoomLevel + delta));
        applyZoomTransform();
      },
      { passive: false }
    );

    // Canvas click for Manual Calibration OR drag-to-pan when zoomed
    viewportContainer.addEventListener("mousedown", (e) => {
      if (!session) return;
      if (calibrationActive) return;
      if (zoomLevel > 1.0 && e.button === 0) {
        isPanning = true;
        panStartX = e.clientX - panX;
        panStartY = e.clientY - panY;
        applyZoomTransform();
      }
    });
    window.addEventListener("mousemove", (e) => {
      if (!isPanning) return;
      panX = e.clientX - panStartX;
      panY = e.clientY - panStartY;
      applyZoomTransform();
    });
    window.addEventListener("mouseup", () => {
      if (isPanning) {
        isPanning = false;
        applyZoomTransform();
      }
    });

    canvas.addEventListener("click", (e) => {
      if (!calibrationActive || !session) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const xPx = ((e.clientX - rect.left) / rect.width) * session.video.width;
      const yPx = ((e.clientY - rect.top) / rect.height) * session.video.height;

      const nextItem = CALIBRATION_ORDER.find((item) => !calibrationClicks[item.key]);
      if (!nextItem) return;
      calibrationClicks[nextItem.key] = [
        Math.max(0, Math.min(session.video.width - 1, xPx)),
        Math.max(0, Math.min(session.video.height - 1, yPx)),
      ];
      updateCalibrationPrompt();
      drawCanvasOverlay(session.frames[currentFrameIdx]);
    });

    // Manual Calibration Toolbar Buttons
    el("btnManualCalibrate").addEventListener("click", () => {
      if (!session) return;
      enterManualCalibrationMode(currentFrameIdx);
    });
    el("btnCalReset").addEventListener("click", () => {
      calibrationClicks = {};
      updateCalibrationPrompt();
      if (session) drawCanvasOverlay(session.frames[currentFrameIdx]);
    });
    el("btnCalCancel").addEventListener("click", exitManualCalibrationMode);
    el("btnCalApply").addEventListener("click", submitManualCalibration);

    // Export Buttons
    document.querySelectorAll(".btn-export").forEach((btn) => {
      btn.addEventListener("click", () => {
        const kind = btn.getAttribute("data-export");
        if (kind) handleExportDownload(kind);
      });
    });

    // Keyboard shortcuts (Space = Play/Pause, Left/Right = -1/+1 Frame)
    window.addEventListener("keydown", (e) => {
      if (!session) return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        el("btnPlayPause").click();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        seekToFrame(currentFrameIdx - 1, true);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        seekToFrame(currentFrameIdx + 1, true);
      }
    });
  }

  async function initWorkspaceVideos() {
    try {
      const resp = await fetch("/api/sample-videos");
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.videos && data.videos.length > 0) {
        const sel = el("sampleVideoSelect");
        sel.innerHTML = "";
        data.videos.forEach((v) => {
          const opt = document.createElement("option");
          opt.value = v.filename;
          opt.textContent = `${v.filename} (${v.size_mb} MB)`;
          sel.appendChild(opt);
        });
        el("sampleLoaderWrap").style.display = "flex";
        const heroBtn = el("btnHeroSample");
        heroBtn.style.display = "inline-flex";
        heroBtn.textContent = `Analyze Reference Video (${data.videos[0].filename})`;
      }
    } catch (_) {
      // Ignore if offline before first load
    }
  }

  bindEvents();
  initWorkspaceVideos();
})();
