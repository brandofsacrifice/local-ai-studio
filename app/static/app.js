/*
 * Main application controller for Graphless:
 * prompt parser preview, folder & external model authorization actions, ControlNet pose/depth
 * previewing, Img2Img Remix controls, Image & Wan 2.2 Video job submission, status polling,
 * and DOM event wiring.
 */
function useExampleWithPreset(txt, presetId) {
  if (presetId) {
    document.getElementById('presetSelect').value = presetId;
  }
  document.getElementById('promptInput').value = txt;
  scheduleParse();
}

function scheduleParse() {
  clearTimeout(parseTimer);
  parseTimer = setTimeout(runParsePreview, 180);
}

async function runParsePreview() {
  const prompt = document.getElementById('promptInput').value;
  if (!prompt.trim()) return;
  const countVal = parseInt(document.getElementById('countInput').value || '0', 10);
  const res = await fetch('/api/parse', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt,
      preset: document.getElementById('presetSelect').value,
      count: countVal > 0 ? countVal : null,
      aspect: document.getElementById('aspectSelect').value || null
    })
  });
  const data = await res.json();
  if (!data.ok) return;
  const p = data.parsed;
  const etaText = formatEstimatedImageTime(p.count, p.width, p.height);
  document.getElementById('parsedChips').innerHTML =
    `<span class="chip">Batch: <strong>${p.count} image${p.count > 1 ? 's' : ''}</strong></span>` +
    `<span class="chip">Size: <strong>${p.width}×${p.height} (${escapeHtml(p.aspect)})</strong></span>` +
    `<span class="chip">Preset: <strong>${escapeHtml(p.preset)}</strong></span>` +
    `<span class="chip">Est. Time: <strong>${escapeHtml(etaText)}</strong></span>`;
  document.getElementById('compiledPreview').textContent = 'Compiled tags: ' + p.compiled_prompt;
}

async function browseFolder() {
  const res = await fetch('/api/pick-folder', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}'
  });
  const data = await res.json();
  if (data.ok && data.output_dir) {
    document.getElementById('folderInput').value = data.output_dir;
    if (data.gallery) renderGallery(data.gallery);
  }
}

async function saveFolderManual() {
  const output_dir = document.getElementById('folderInput').value.trim();
  const res = await fetch('/api/set-folder', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ output_dir })
  });
  const data = await res.json();
  if (data.ok) {
    document.getElementById('folderInput').value = data.output_dir;
    renderGallery(data.gallery || []);
  } else {
    alert(data.error || 'Could not set folder');
  }
}

async function openFolder() {
  await fetch('/api/open-folder', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}'
  });
}

async function browseExtraModels() {
  const res = await fetch('/api/pick-extra-models', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}'
  });
  const data = await res.json();
  if (!data.ok) {
    setImgStatus(data.error || 'Could not link external model library', true);
    return;
  }
  if (!data.cancelled) {
    document.getElementById('extraModelsInput').value = data.extra_model_dir || '';
    lastExtraModelsSynced = data.extra_model_dir || '';
    lastCkptSig = '';
    lastLoraSig = '';
    setImgStatus(`Linked external model library (${(data.checkpoints || []).length} checkpoint(s), ${(data.loras || []).length} LoRA(s) available).`);
    refreshStatus();
  }
}

async function saveExtraModelsManual(clearIt = false) {
  const input = document.getElementById('extraModelsInput');
  const extra_model_dir = clearIt ? '' : (input ? input.value.trim() : '');
  const res = await fetch('/api/set-extra-models', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ extra_model_dir })
  });
  const data = await res.json();
  if (data.ok) {
    if (input) input.value = data.extra_model_dir || '';
    lastExtraModelsSynced = data.extra_model_dir || '';
    lastCkptSig = '';
    lastLoraSig = '';
    setImgStatus(
      data.extra_model_dir
        ? `Linked external model library (${(data.checkpoints || []).length} checkpoint(s), ${(data.loras || []).length} LoRA(s)).`
        : 'Cleared external model library link.'
    );
    refreshStatus();
  } else {
    setImgStatus(data.error || 'Could not link external model folder', true);
  }
}

function updateRemixBadge() {
  const active = !!(selectedRemixImagePath || selectedRemixImageB64);
  const badge = document.getElementById('remixActiveBadge');
  if (badge) badge.classList.toggle('hidden', !active);
}

function loadRemixFile(f) {
  if (!f) return;
  if (!f.type || !f.type.startsWith('image/')) {
    setImgStatus('Please pick or drop a PNG/JPG/WebP image for Remix.', true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    selectedRemixImagePath = '';
    selectedRemixImageB64 = reader.result;
    document.getElementById('remixSourceLabel').textContent = 'Img2Img Remix source: ' + f.name;
    const img = document.getElementById('remixPreviewImg');
    img.src = reader.result;
    img.classList.remove('hidden');
    document.getElementById('proImageDetails').open = true;
    updateRemixBadge();
    setImgStatus('Remix image loaded — adjust Variation Denoise (0.35 = subtle polish, 0.60 = restyle) and hit Generate!');
  };
  reader.readAsDataURL(f);
}

function clearRemixImage() {
  selectedRemixImagePath = '';
  selectedRemixImageB64 = '';
  const img = document.getElementById('remixPreviewImg');
  img.removeAttribute('src');
  img.classList.add('hidden');
  document.getElementById('remixSourceLabel').innerHTML =
    'Drop an image here, pick from PC, or click <strong>Remix</strong> on any gallery card to create variations or restyle an image.';
  updateRemixBadge();
  setImgStatus('');
}

function sendToRemix(filePath, fileName) {
  selectedRemixImagePath = filePath;
  selectedRemixImageB64 = '';
  document.getElementById('remixSourceLabel').textContent = 'Remixing gallery image: ' + fileName;
  const img = document.getElementById('remixPreviewImg');
  img.src = '/api/file?path=' + encodeURIComponent(filePath);
  img.classList.remove('hidden');
  document.getElementById('proImageDetails').open = true;
  updateRemixBadge();
  setMode('image');
  const dn = Number(document.getElementById('remixDenoiseSlider').value).toFixed(2);
  setImgStatus(`Img2Img Remix ready from ${fileName} (Denoise ${dn}). Describe your variation or hit Reuse to load its prompt!`);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function generateImages() {
  const prompt = document.getElementById('promptInput').value.trim();
  if (!prompt) { alert('Type what you want to generate first!'); return; }
  const countVal = parseInt(document.getElementById('countInput').value || '0', 10);
  try {
    const payload = {
      prompt,
      output_dir: document.getElementById('folderInput').value.trim(),
      checkpoint: document.getElementById('ckptSelect').value || '',
      lora_name: document.getElementById('imgLoraSelect').value || '',
      lora_strength: parseFloat(document.getElementById('imgLoraStrength').value || '0.80'),
      lora2_name: document.getElementById('imgLora2Select').value || '',
      lora2_strength: parseFloat(document.getElementById('imgLora2Strength').value || '0.70'),
      preset: document.getElementById('presetSelect').value,
      count: countVal > 0 ? countVal : null,
      aspect: document.getElementById('aspectSelect').value || null,
      seed: parseInt(document.getElementById('seedInput').value || '0', 10),
      steps: parseInt(document.getElementById('stepsInput').value || '24', 10),
      cfg: parseFloat(document.getElementById('cfgInput').value || '6.0'),
      sampler_preset: document.getElementById('samplerSelect').value || 'euler_a',
      negative_prompt: document.getElementById('negInput').value.trim(),
      embed_recipe: document.getElementById('embedRecipeCheck') ? document.getElementById('embedRecipeCheck').checked : true
    };
    if (selectedRemixImagePath || selectedRemixImageB64) {
      payload.remix_image_path = selectedRemixImagePath;
      payload.remix_image_b64 = selectedRemixImageB64;
      payload.denoise = parseFloat(document.getElementById('remixDenoiseSlider').value || '0.55');
    }
    if (selectedRefImagePath || selectedRefImageB64) {
      payload.control_image_path = selectedRefImagePath;
      payload.control_image_b64 = selectedRefImageB64;
      payload.control_mode = document.getElementById('refModeSelect').value || 'pose';
      payload.control_strength = parseFloat(document.getElementById('refStrengthSlider').value || '0.80');
      payload.control_end_percent = 0.85;
    }
    const res = await fetch('/api/generate-image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!data.ok) {
      setImgStatus(data.error || 'Failed to start generation', true);
    } else {
      setImgStatus('Queued on local GPU — watch live step progress below!');
    }
    refreshStatus();
  } catch (err) {
    setImgStatus('Request failed: ' + (err && err.message ? err.message : String(err)), true);
  }
}

function loadRefFile(f) {
  if (!f) return;
  if (!f.type || !f.type.startsWith('image/')) {
    setRefStatus('Please pick or drop a PNG/JPG/WebP image file.', true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    selectedRefImagePath = '';
    selectedRefImageB64 = reader.result;
    document.getElementById('refSourceLabel').textContent = 'Pose Reference loaded: ' + f.name;
    document.getElementById('refOrigImg').src = reader.result;
    document.getElementById('refPreviewRow').classList.remove('hidden');
    scheduleParse();
    refreshControlPreview();
  };
  reader.onerror = () => setRefStatus('Could not read that reference image.', true);
  reader.readAsDataURL(f);
}

function clearPoseRef() {
  selectedRefImagePath = '';
  selectedRefImageB64 = '';
  document.getElementById('refOrigImg').removeAttribute('src');
  document.getElementById('refCtrlImg').removeAttribute('src');
  document.getElementById('refPreviewRow').classList.add('hidden');
  document.getElementById('refSourceLabel').innerHTML =
    'Drag &amp; drop ANY pose picture here, click to pick from PC, or click <strong>Pose Ref</strong> on a gallery image!';
  setRefStatus('');
  scheduleParse();
}

function sendToPoseRef(filePath, fileName) {
  selectedRefImagePath = filePath;
  selectedRefImageB64 = '';
  document.getElementById('refSourceLabel').textContent = 'Pose Reference from gallery: ' + fileName;
  document.getElementById('refOrigImg').src = '/api/file?path=' + encodeURIComponent(filePath);
  document.getElementById('refPreviewRow').classList.remove('hidden');
  setMode('image');
  window.scrollTo({ top: 0, behavior: 'smooth' });
  scheduleParse();
  refreshControlPreview();
}

async function refreshControlPreview() {
  if (!selectedRefImagePath && !selectedRefImageB64) return;
  const mode = document.getElementById('refModeSelect').value || 'pose';
  const aspect = document.getElementById('aspectSelect').value || null;
  setRefStatus('Extracting ' + mode + ' control map (runs on CPU, 0 GPU VRAM)...');
  try {
    const res = await fetch('/api/preview-control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_path: selectedRefImagePath,
        image_b64: selectedRefImageB64,
        mode,
        aspect
      })
    });
    const data = await res.json();
    if (!data.ok) {
      setRefStatus(data.error || 'Could not extract control map.', true);
      return;
    }
    document.getElementById('refCtrlImg').src = data.preview_b64;
    const modeTitle = mode === 'depth' ? '3D Depth Silhouette' : (mode === 'edges' ? 'Outline Edges' : 'DWPose Skeleton');
    document.getElementById('refCtrlTitle').textContent = `${modeTitle} (${data.width}×${data.height})`;
    const note = data.meta && data.meta.note ? data.meta.note : 'Control map ready.';
    setRefStatus(`${note}  •  Auto-aspect: ${data.aspect} (${data.width}×${data.height}).`);
  } catch (err) {
    setRefStatus('Preview error: ' + (err && err.message ? err.message : String(err)), true);
  }
}

function updateVideoDurationNote() {
  const el = document.getElementById('vidDurationNote');
  if (!el) return;
  const f = parseInt(document.getElementById('framesSelect').value || '81', 10);
  const fps = parseInt(document.getElementById('vidFpsSelect').value || '16', 10);
  const segs = parseInt(document.getElementById('vidSegmentsSelect').value || '1', 10);
  const totalFrames = f + Math.max(0, segs - 1) * Math.max(1, f - 1);
  const sec = (totalFrames / Math.max(1, fps)).toFixed(1);
  const modeTag = selectedExtendVideoPath ? 'Extending existing clip by ' : 'Total output: ';
  const driftWarn = segs >= 6 ? '  •  Note: long chains (>20s) can gradually drift — use || in the prompt for story beats.' : '';
  el.textContent = `${modeTag}${segs} segment${segs > 1 ? 's' : ''} = ~${sec}s (${totalFrames} frames @ ${fps}fps)${driftWarn}`;
}

function loadVideoFile(f) {
  if (!f) return;
  if (!f.type || !f.type.startsWith('image/')) {
    setVideoStatus('Please pick or drop a PNG/JPG/WebP image file.', true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    selectedVideoImagePath = '';
    selectedVideoImageB64 = reader.result;
    selectedExtendVideoPath = '';
    document.getElementById('videoSourceLabel').textContent = 'Loaded image: ' + f.name;
    const img = document.getElementById('videoPreviewImg');
    img.src = reader.result;
    img.classList.remove('hidden');
    updateVideoDurationNote();
    setVideoStatus('Image ready — click "Animate to MP4 Video" to queue on your GPU.');
  };
  reader.onerror = () => setVideoStatus('Could not read that image file.', true);
  reader.readAsDataURL(f);
}

function clearVideoImage() {
  selectedVideoImagePath = '';
  selectedVideoImageB64 = '';
  selectedExtendVideoPath = '';
  const img = document.getElementById('videoPreviewImg');
  img.removeAttribute('src');
  img.classList.add('hidden');
  document.getElementById('videoSourceLabel').innerHTML =
    'Drag &amp; drop an image here, click to choose from PC, OR click <strong>Animate</strong> / <strong>Extend</strong> in your Gallery below!';
  updateVideoDurationNote();
  setVideoStatus('');
}

function sendToVideoTab(filePath, fileName) {
  selectedVideoImagePath = filePath;
  selectedVideoImageB64 = '';
  selectedExtendVideoPath = '';
  document.getElementById('videoSourceLabel').textContent = 'Selected from gallery: ' + fileName;
  const img = document.getElementById('videoPreviewImg');
  img.src = '/api/file?path=' + encodeURIComponent(filePath);
  img.classList.remove('hidden');
  updateVideoDurationNote();
  setVideoStatus('Loaded from gallery — pick segments & click "Animate to MP4 Video"!');
  setMode('video');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function sendVideoToExtend(videoPath, fileName) {
  selectedVideoImagePath = '';
  selectedVideoImageB64 = '';
  selectedExtendVideoPath = videoPath;
  document.getElementById('videoSourceLabel').textContent = 'Extending video (continuing from last frame): ' + fileName;
  setMode('video');
  updateVideoDurationNote();
  setVideoStatus('Extracting final frame from ' + fileName + '...');
  window.scrollTo({ top: 0, behavior: 'smooth' });
  try {
    const res = await fetch('/api/extract-last-frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video_path: videoPath })
    });
    const data = await res.json();
    if (data.ok && data.preview_b64) {
      const img = document.getElementById('videoPreviewImg');
      img.src = data.preview_b64;
      img.classList.remove('hidden');
      setVideoStatus(`Ready to extend ${fileName} (${data.width}×${data.height}) — describe what happens next!`);
    } else {
      setVideoStatus(data.error || 'Could not extract last frame.', true);
    }
  } catch (err) {
    setVideoStatus('Extract failed: ' + (err && err.message ? err.message : String(err)), true);
  }
}

async function generateVideo() {
  if (!selectedVideoImagePath && !selectedVideoImageB64 && !selectedExtendVideoPath) {
    setVideoStatus('Pick/drop an image first (or click Animate / Extend in your gallery)!', true);
    return;
  }
  const btn = document.getElementById('animateBtn');
  if (btn) btn.disabled = true;
  setVideoStatus('Queueing video job on local GPU...');
  try {
    const res = await fetch('/api/generate-video', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        output_dir: document.getElementById('folderInput').value.trim(),
        source_image_path: selectedVideoImagePath,
        source_image_b64: selectedVideoImageB64,
        extend_video_path: selectedExtendVideoPath,
        motion_prompt: document.getElementById('motionInput').value.trim(),
        negative_prompt: document.getElementById('vidNegInput').value.trim(),
        frames: parseInt(document.getElementById('framesSelect').value || '81', 10),
        fps: parseInt(document.getElementById('vidFpsSelect').value || '16', 10),
        segments: parseInt(document.getElementById('vidSegmentsSelect').value || '1', 10),
        orientation: document.getElementById('videoOrientSelect').value || 'auto',
        video_engine: document.getElementById('vidEngineSelect').value || 'auto',
        quality_steps: parseInt(document.getElementById('vidStepsSelect').value || '4', 10),
        lora_name: document.getElementById('vidLoraSelect').value || '',
        lora_strength: parseFloat(document.getElementById('vidLoraStrength').value || '0.80'),
        lora2_name: document.getElementById('vidLora2Select').value || '',
        lora2_strength: parseFloat(document.getElementById('vidLora2Strength').value || '0.70'),
        seed: parseInt(document.getElementById('vidSeedInput').value || '0', 10)
      })
    });
    const data = await res.json();
    if (!data.ok) {
      setVideoStatus(data.error || 'Failed to queue video job.', true);
      return;
    }
    setVideoStatus('Queued! Switching GPU to Wan 2.2 video engine — watch live step progress below!');
    refreshStatus();
    const jobsCard = document.getElementById('jobsCard');
    if (jobsCard) jobsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (err) {
    setVideoStatus('Request failed: ' + (err && err.message ? err.message : String(err)), true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function scheduleNextPoll(delayMs) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(refreshStatus, delayMs);
}

async function refreshStatus() {
  if (statusInFlight) return;
  statusInFlight = true;
  let nextDelay = 2500;
  try {
    const res = await fetch('/api/status');
    if (res.status === 401) {
      const pill = document.getElementById('gpuPill');
      pill.classList.add('offline');
      pill.textContent = 'Auth locked — open tokenized launch URL';
      return;
    }
    const data = await res.json();
    if (!data.ok) return;

    const licBtn = document.getElementById('btnLicenses');
    if (licBtn && data.version) licBtn.textContent = `Licenses • v${data.version}`;

    const prevLoaded = activeGpuState.loaded_model;
    const prevGpuName = activeGpuState.gpu_name;
    activeGpuState = {
      gpu_name: data.gpu.gpu_name || '',
      loaded_model: data.gpu.loaded_model || 'idle',
      image_model: data.gpu.image_model || ''
    };
    const perfChanged = recordCompletedJobTiming(data.jobs, activeGpuState.gpu_name);
    if (prevGpuName !== activeGpuState.gpu_name) {
      updateAdaptiveTabLabel();
    }
    if (perfChanged || prevLoaded !== activeGpuState.loaded_model || prevGpuName !== activeGpuState.gpu_name) {
      if (document.getElementById('promptInput').value.trim()) {
        scheduleParse();
      }
    }

    const pill = document.getElementById('gpuPill');
    pill.classList.remove('offline');
    pill.textContent = `${data.gpu.gpu_name}  •  Model: ${data.gpu.loaded_model}  •  $0 Local`;

    const refPill = document.getElementById('refReadyPill');
    if (refPill) {
      refPill.textContent = data.gpu.controlnet_ready ? 'Ready (ControlNet Union SDXL ProMax)' : 'ControlNet model missing';
      refPill.className = data.gpu.controlnet_ready ? 'pill-ok' : 'pill-err';
    }

    const ckpts = data.gpu.checkpoints || [];
    const banner = document.getElementById('setupBanner');
    if (banner) {
      const noModels = ckpts.length === 0 && !data.gpu.wan14b_ready && !data.gpu.wan5b_ready;
      banner.classList.toggle('hidden', !noModels);
    }

    const ckptSig = ckpts.join('|');
    if (ckptSig !== lastCkptSig) {
      lastCkptSig = ckptSig;
      syncSelectOptions(document.getElementById('ckptSelect'), ckpts, ckpts.length ? null : 'No checkpoints found');
    }
    const loras = data.gpu.loras || [];
    const loraSig = loras.join('|');
    if (loraSig !== lastLoraSig) {
      lastLoraSig = loraSig;
      syncSelectOptions(document.getElementById('imgLoraSelect'), loras, 'None (Drop .safetensors in models/loras)');
      syncSelectOptions(document.getElementById('imgLora2Select'), loras, 'None');
      syncSelectOptions(document.getElementById('vidLoraSelect'), loras, 'None (Drop Motion LoRA in models/loras)');
      syncSelectOptions(document.getElementById('vidLora2Select'), loras, 'None');
    }
    const noteEl = document.getElementById('vidEngineStatusNote');
    if (noteEl) {
      noteEl.textContent = data.gpu.wan14b_ready
        ? 'Wan 2.2 14B I2V + LightX2V Ready! Offloads cleanly between High/Low experts on 16 GB VRAM.'
        : (data.gpu.wan5b_ready
            ? 'Wan 2.2 5B Ready (run download_models.py --pack video-14b for higher 14B video quality).'
            : 'No Wan video models installed — run scripts/download_models.py --pack video-14b.');
    }
    const folderInput = document.getElementById('folderInput');
    if (document.activeElement !== folderInput && lastFolderSynced !== data.output_dir) {
      folderInput.value = data.output_dir;
      lastFolderSynced = data.output_dir;
    }
    const extraInput = document.getElementById('extraModelsInput');
    const extraVal = data.extra_model_dir || '';
    if (extraInput && document.activeElement !== extraInput && lastExtraModelsSynced !== extraVal) {
      extraInput.value = extraVal;
      lastExtraModelsSynced = extraVal;
    }
    const hasActive = renderJobs(data.jobs);
    if (hasActive) nextDelay = 850;
    renderGallery(data.gallery);
  } catch (e) {
    const pill = document.getElementById('gpuPill');
    if (pill) {
      pill.classList.add('offline');
      pill.textContent = 'Server offline — run LAUNCH_STUDIO.bat / ./launch.sh';
    }
  } finally {
    statusInFlight = false;
    scheduleNextPoll(nextDelay);
  }
}

function wireEvents() {
  document.getElementById('btnBrowseFolder').addEventListener('click', browseFolder);
  document.getElementById('btnSaveFolder').addEventListener('click', saveFolderManual);
  document.getElementById('btnOpenFolder').addEventListener('click', openFolder);
  document.getElementById('btnBrowseExtraModels').addEventListener('click', browseExtraModels);
  document.getElementById('btnSaveExtraModels').addEventListener('click', () => saveExtraModelsManual(false));
  document.getElementById('btnClearExtraModels').addEventListener('click', () => saveExtraModelsManual(true));
  document.getElementById('btnDoctor').addEventListener('click', openDoctorModal);
  document.getElementById('btnBannerDoctor').addEventListener('click', openDoctorModal);
  document.getElementById('btnLicenses').addEventListener('click', openLicensesModal);

  document.getElementById('tabImg').addEventListener('click', () => setMode('image'));
  document.getElementById('tabVid').addEventListener('click', () => setMode('video'));

  const promptInput = document.getElementById('promptInput');
  promptInput.addEventListener('input', scheduleParse);
  promptInput.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      generateImages();
    }
  });

  document.querySelectorAll('.ex-pill[data-prompt]').forEach(btn => {
    btn.addEventListener('click', () => {
      useExampleWithPreset(btn.dataset.prompt || '', btn.dataset.preset || '');
    });
  });

  document.getElementById('btnPickRef').addEventListener('click', () => document.getElementById('refFileInput').click());
  document.getElementById('btnClearRef').addEventListener('click', clearPoseRef);
  document.getElementById('refModeSelect').addEventListener('change', refreshControlPreview);
  document.getElementById('refStrengthSlider').addEventListener('input', (e) => {
    document.getElementById('refStrengthVal').textContent = Number(e.target.value).toFixed(2);
  });

  document.getElementById('ckptSelect').addEventListener('change', scheduleParse);
  document.getElementById('stepsInput').addEventListener('change', scheduleParse);
  document.getElementById('presetSelect').addEventListener('change', scheduleParse);
  document.getElementById('countInput').addEventListener('change', scheduleParse);
  document.getElementById('aspectSelect').addEventListener('change', () => {
    scheduleParse();
    refreshControlPreview();
  });

  document.getElementById('btnGenerateImg').addEventListener('click', generateImages);
  document.getElementById('stopImgBtn').addEventListener('click', () => stopJob(''));
  document.getElementById('stopVidBtn').addEventListener('click', () => stopJob(''));
  document.getElementById('stopQueueBtn').addEventListener('click', () => stopJob(''));
  document.getElementById('btnRefreshGallery').addEventListener('click', refreshStatus);

  document.getElementById('btnPickRemix').addEventListener('click', (e) => {
    e.stopPropagation();
    document.getElementById('remixFileInput').click();
  });
  document.getElementById('btnOpenRemixInpaint').addEventListener('click', (e) => {
    e.stopPropagation();
    openInpaintModal({
      filePath: selectedRemixImagePath,
      imageB64: selectedRemixImageB64,
      fileName: selectedRemixImagePath ? selectedRemixImagePath.split(/[\\/]/).pop() : 'Remix Image'
    });
  });
  document.getElementById('btnClearRemix').addEventListener('click', (e) => {
    e.stopPropagation();
    clearRemixImage();
  });
  document.getElementById('remixDenoiseSlider').addEventListener('input', (e) => {
    document.getElementById('remixDenoiseVal').textContent = Number(e.target.value).toFixed(2);
  });

  document.getElementById('btnPickVidImg').addEventListener('click', () => document.getElementById('videoFileInput').click());
  document.getElementById('btnClearVidImg').addEventListener('click', clearVideoImage);
  document.getElementById('vidEngineSelect').addEventListener('change', (e) => {
    document.getElementById('vidStepsWrap').classList.toggle('hidden', e.target.value === 'wan_5b');
  });
  document.getElementById('framesSelect').addEventListener('change', updateVideoDurationNote);
  document.getElementById('vidFpsSelect').addEventListener('change', updateVideoDurationNote);
  document.getElementById('vidSegmentsSelect').addEventListener('change', updateVideoDurationNote);
  document.getElementById('animateBtn').addEventListener('click', generateVideo);

  const motionInput = document.getElementById('motionInput');
  motionInput.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      generateVideo();
    }
  });

  const fileInput = document.getElementById('videoFileInput');
  const refFileInput = document.getElementById('refFileInput');
  const remixFileInput = document.getElementById('remixFileInput');
  fileInput.addEventListener('change', (e) => { loadVideoFile(e.target.files[0]); e.target.value = ''; });
  refFileInput.addEventListener('change', (e) => { loadRefFile(e.target.files[0]); e.target.value = ''; });
  remixFileInput.addEventListener('change', (e) => { loadRemixFile(e.target.files[0]); e.target.value = ''; });

  const bindDropzone = (zone, picker, onFile, clickable = true) => {
    if (!zone || !picker) return;
    if (clickable) zone.addEventListener('click', () => picker.click());
    zone.addEventListener('dragenter', (e) => { e.preventDefault(); e.stopPropagation(); zone.classList.add('dragover'); });
    zone.addEventListener('dragover', (e) => { e.preventDefault(); e.stopPropagation(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', (e) => { if (e.target === zone) zone.classList.remove('dragover'); });
    zone.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      zone.classList.remove('dragover');
      const f = e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files[0] : null;
      onFile(f);
    });
  };
  bindDropzone(document.getElementById('videoDropzone'), fileInput, loadVideoFile, true);
  bindDropzone(document.getElementById('refDropzone'), refFileInput, loadRefFile, true);
  bindDropzone(document.getElementById('remixDropzone'), remixFileInput, loadRemixFile, false);

  document.getElementById('jobList').addEventListener('click', (e) => {
    const target = e.target.closest('[data-action="stop-job"]');
    if (target) stopJob(target.dataset.jobId || '');
  });

  const filterBar = document.getElementById('galleryFilterBar');
  if (filterBar) {
    filterBar.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-filter]');
      if (!btn) return;
      galleryFilterMode = btn.dataset.filter || 'all';
      filterBar.querySelectorAll('.filter-pill').forEach(p => p.classList.toggle('active', p === btn));
      renderGallery(null, true);
    });
  }
  const searchInput = document.getElementById('gallerySearchInput');
  if (searchInput) {
    searchInput.addEventListener('input', () => {
      gallerySearchQuery = searchInput.value || '';
      renderGallery(null, true);
    });
  }

  const grid = document.getElementById('galleryGrid');
  grid.addEventListener('click', (e) => {
    const target = e.target.closest('[data-action]');
    if (!target) return;
    const action = target.dataset.action;
    if (action === 'animate') sendToVideoTab(target.dataset.path || '', target.dataset.filename || '');
    else if (action === 'extend-video') sendVideoToExtend(target.dataset.path || '', target.dataset.filename || '');
    else if (action === 'pose-ref') sendToPoseRef(target.dataset.path || '', target.dataset.filename || '');
    else if (action === 'inpaint') openInpaintModal({ filePath: target.dataset.path || '', fileName: target.dataset.filename || '' });
    else if (action === 'upscale') upscaleFromGallery(target.dataset.path || '', target.dataset.filename || '');
    else if (action === 'fav') toggleGalleryFavorite(target.dataset.path || '');
    else if (action === 'remix') sendToRemix(target.dataset.path || '', target.dataset.filename || '');
    else if (action === 'reuse') reuseRecipeFromGallery(target.dataset.path || '', target.dataset.filename || '');
    else if (action === 'lightbox') openLightbox(target.dataset.kind || 'image', target.dataset.url || '');
    else if (action === 'delete') handleGalleryDelete(target, e.shiftKey);
  });
  grid.addEventListener('mouseover', (e) => {
    const vid = e.target.closest('video.media-thumb');
    if (vid) vid.play().catch(() => {});
  });
  grid.addEventListener('mouseout', (e) => {
    const vid = e.target.closest('video.media-thumb');
    if (vid) vid.pause();
  });

  const lb = document.getElementById('lightbox');
  lb.addEventListener('click', (e) => {
    if (e.target === lb && !lb.dataset.lockBackdrop) closeLightbox();
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeLightbox();
  });
}

document.addEventListener('DOMContentLoaded', () => {
  stripUrlTokenIfPresent();
  wireEvents();
  updateVideoDurationNote();
  updateAdaptiveTabLabel();
  refreshStatus();
});
