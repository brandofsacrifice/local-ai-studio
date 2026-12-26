/*
 * Shared UI state, safe DOM utilities, lightbox helpers, and locally calibrated
 * per-GPU generation time estimator (zero telemetry — stored in browser localStorage).
 */
let currentMode = 'image';
let parseTimer = null;
let pollTimer = null;
let selectedVideoImagePath = '';
let selectedVideoImageB64 = '';
let selectedExtendVideoPath = '';
let selectedRefImagePath = '';
let selectedRefImageB64 = '';
let selectedRemixImagePath = '';
let selectedRemixImageB64 = '';
let lastGallerySig = '';
let lastFolderSynced = '';
let lastExtraModelsSynced = null;
let lastCkptSig = '';
let lastLoraSig = '';
let statusInFlight = false;
let rawGalleryItems = [];
let galleryFilterMode = 'all';
let gallerySearchQuery = '';
let activeGpuState = {
  gpu_name: '',
  loaded_model: 'idle',
  image_model: ''
};

const PERF_STORAGE_KEY = 'graphless_perf_v1';
const observedPerfJobIds = new Set();

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function stripUrlTokenIfPresent() {
  if (window.location.search && window.location.search.includes('token=')) {
    window.history.replaceState(null, '', window.location.pathname);
  }
}

function setMode(m) {
  currentMode = m;
  document.getElementById('tabImg').classList.toggle('active', m === 'image');
  document.getElementById('tabVid').classList.toggle('active', m === 'video');
  document.getElementById('panelImage').classList.toggle('hidden', m !== 'image');
  document.getElementById('panelVideo').classList.toggle('hidden', m !== 'video');
}

function setImgStatus(msg, isError = false) {
  const el = document.getElementById('imgStatusMsg');
  if (!el) return;
  el.textContent = msg || '';
  el.classList.toggle('err', !!isError);
}

function setVideoStatus(msg, isError = false) {
  const el = document.getElementById('videoStatusMsg');
  if (!el) return;
  el.textContent = msg || '';
  el.classList.toggle('err', !!isError);
}

function setRefStatus(msg, isError = false) {
  const el = document.getElementById('refStatusMsg');
  if (!el) return;
  el.textContent = msg || '';
  el.classList.toggle('err', !!isError);
}

function syncSelectOptions(selectEl, items, emptyLabel) {
  if (!selectEl) return;
  const prev = selectEl.value;
  selectEl.innerHTML = '';
  if (emptyLabel !== null) {
    const opt0 = document.createElement('option');
    opt0.value = '';
    opt0.textContent = emptyLabel;
    selectEl.appendChild(opt0);
  }
  for (const name of items) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = name;
    selectEl.appendChild(opt);
  }
  if (prev && items.includes(prev)) {
    selectEl.value = prev;
  }
}

function openLightbox(kind, url) {
  const lb = document.getElementById('lightbox');
  delete lb.dataset.lockBackdrop;
  const el = document.createElement(kind === 'video' ? 'video' : 'img');
  el.src = url;
  if (kind === 'video') {
    el.controls = true;
    el.autoplay = true;
    el.loop = true;
  }
  lb.replaceChildren(el);
  lb.classList.remove('hidden');
}

function closeLightbox() {
  const lb = document.getElementById('lightbox');
  delete lb.dataset.lockBackdrop;
  lb.classList.add('hidden');
  lb.replaceChildren();
}

function _readPerfMap() {
  try {
    const raw = window.localStorage.getItem(PERF_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : null;
    return (parsed && typeof parsed === 'object') ? parsed : {};
  } catch (_) {
    return {};
  }
}

function _writePerfMap(mapObj) {
  try {
    window.localStorage.setItem(PERF_STORAGE_KEY, JSON.stringify(mapObj));
  } catch (_) {}
}

function loadPerfProfile(gpuName) {
  const key = (gpuName || '').trim();
  if (!key) return null;
  const mapObj = _readPerfMap();
  return mapObj[key] || null;
}

function updateAdaptiveTabLabel() {
  const tab = document.getElementById('tabImg');
  if (!tab) return;
  const gpuName = (activeGpuState.gpu_name || '').trim();
  if (!gpuName || /checking gpu/i.test(gpuName)) {
    tab.textContent = 'Image Generation (SDXL / Illustrious)';
    return;
  }
  if (/cpu/i.test(gpuName)) {
    tab.textContent = 'Image Generation (SDXL • CPU Mode)';
    return;
  }
  const prof = loadPerfProfile(gpuName);
  if (prof && prof.secPerMpStep > 0) {
    // Reference baseline: 864x1152 (~1.0 MP) at 24 steps warm
    const estOne = Math.max(0.5, 24 * 0.995328 * prof.secPerMpStep);
    const labelSec = estOne >= 10 ? Math.round(estOne) : estOne.toFixed(1);
    tab.textContent = `Image Generation (SDXL • ~${labelSec}s/img)`;
  } else {
    tab.textContent = 'Image Generation (SDXL / Illustrious)';
  }
}

function recordCompletedJobTiming(jobs, gpuName) {
  const key = (gpuName || '').trim();
  if (!key || !Array.isArray(jobs)) return false;
  let updated = false;
  const mapObj = _readPerfMap();
  const prof = mapObj[key] || {
    secPerMpStep: 0,
    coldLoadSec: 0,
    ctrlOverheadSec: 0,
    samples: 0
  };

  for (const j of jobs) {
    if (!j || j.status !== 'done' || j.kind !== 'image' || !j.perf || observedPerfJobIds.has(j.id)) {
      continue;
    }
    observedPerfJobIds.add(j.id);
    const p = j.perf;
    const mpSteps = Math.max(1, Number(p.count) || 1) * Math.max(1, Number(p.steps) || 24) * (Math.max(65536, Number(p.pixels) || 995328) / 1000000);
    const sampleSec = Number(p.sample_sec) || 0;
    if (sampleSec > 0.05 && mpSteps > 0) {
      // ControlNet applies extra UNet residuals per step (~1.35x); normalize back to base rate
      const rateObs = (sampleSec / mpSteps) / (p.has_control ? 1.35 : 1.0);
      prof.secPerMpStep = prof.secPerMpStep > 0 ? (prof.secPerMpStep * 0.65 + rateObs * 0.35) : rateObs;
      prof.samples = (prof.samples || 0) + 1;
      updated = true;
    }
    if (p.cold_load && Number(p.load_sec) > 0.5) {
      const lSec = Number(p.load_sec);
      prof.coldLoadSec = prof.coldLoadSec > 0 ? (prof.coldLoadSec * 0.6 + lSec * 0.4) : lSec;
      updated = true;
    }
    if (p.has_control && Number(p.ctrl_prep_sec) > 0.1) {
      const cSec = Number(p.ctrl_prep_sec);
      prof.ctrlOverheadSec = prof.ctrlOverheadSec > 0 ? (prof.ctrlOverheadSec * 0.6 + cSec * 0.4) : cSec;
      updated = true;
    }
  }

  if (updated) {
    mapObj[key] = prof;
    _writePerfMap(mapObj);
    updateAdaptiveTabLabel();
  }
  return updated;
}

function formatEstimatedImageTime(count, width, height) {
  const gpuName = (activeGpuState.gpu_name || '').trim();
  if (/cpu/i.test(gpuName)) {
    return 'CPU fallback (several min/img)';
  }
  const stepsEl = document.getElementById('stepsInput');
  const ckptEl = document.getElementById('ckptSelect');
  const steps = Math.max(8, parseInt((stepsEl && stepsEl.value) || '24', 10) || 24);
  const chosenCkpt = (ckptEl && ckptEl.value) || '';
  const hasControl = !!(selectedRefImagePath || selectedRefImageB64);
  const needsColdLoad = (
    activeGpuState.loaded_model !== 'sdxl' ||
    (chosenCkpt && activeGpuState.image_model && chosenCkpt !== activeGpuState.image_model)
  );

  const prof = loadPerfProfile(gpuName);
  if (!prof || !(prof.secPerMpStep > 0)) {
    return needsColdLoad
      ? '1st run loads model & calibrates ETA'
      : 'Calibrates to your GPU on 1st run';
  }

  const mp = Math.max(65536, (Number(width) || 864) * (Number(height) || 1152)) / 1000000;
  const ctrlMult = hasControl ? 1.35 : 1.0;
  const sampleEst = Math.max(1, Number(count) || 1) * steps * mp * prof.secPerMpStep * ctrlMult;
  const ctrlPrep = hasControl ? (prof.ctrlOverheadSec > 0 ? prof.ctrlOverheadSec : 3.0) : 0;
  const loadEst = needsColdLoad ? (prof.coldLoadSec > 0 ? prof.coldLoadSec : 11.0) : 0;
  const total = Math.max(0.5, sampleEst + ctrlPrep + loadEst);
  const fmt = total >= 12 ? `${Math.round(total)}s` : `${total.toFixed(1)}s`;
  const notes = [];
  if (needsColdLoad) notes.push('incl. model load');
  if (hasControl) notes.push('pose/depth');
  return notes.length ? `~${fmt} (${notes.join(' + ')})` : `~${fmt} on your GPU`;
}
