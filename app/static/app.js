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
  document.getElementById('parsedChips').innerHTML =
    `<span class="chip">Batch: <strong>${p.count} image${p.count > 1 ? 's' : ''}</strong></span>` +
    `<span class="chip">Size: <strong>${p.width}×${p.height} (${escapeHtml(p.aspect)})</strong></span>` +
    `<span class="chip">Preset: <strong>${escapeHtml(p.preset)}</strong></span>` +
    `<span class="chip">Est. Time: <strong>~${p.count * 4}s on local GPU</strong></span>`;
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

async function reuseRecipeFromGallery(filePath, fileName) {
  try {
    const res = await fetch('/api/recipe?path=' + encodeURIComponent(filePath));
    const data = await res.json();
    if (!data.ok || !data.recipe) {
      setMode('image');
      setImgStatus(data.error || ('No embedded recipe found in ' + fileName), true);
      window.scrollTo({ top: 0, behavior: 'smooth' });
      return;
    }
    const r = data.recipe;
    setMode('image');
    if (r.prompt) document.getElementById('promptInput').value = r.prompt;
    if (r.preset) document.getElementById('presetSelect').value = r.preset;
    document.getElementById('aspectSelect').value = r.aspect || '';
    document.getElementById('seedInput').value = r.seed || 0;
    document.getElementById('stepsInput').value = r.steps || 24;
    document.getElementById('cfgInput').value = r.cfg || 6.0;
    if (r.sampler_preset) document.getElementById('samplerSelect').value = r.sampler_preset;
    document.getElementById('negInput').value = r.negative_prompt || '';
    if (r.checkpoint) {
      const ck = document.getElementById('ckptSelect');
      if ([...ck.options].some(o => o.value === r.checkpoint)) ck.value = r.checkpoint;
    }
    if (r.lora_name !== undefined) {
      const l1 = document.getElementById('imgLoraSelect');
      if ([...l1.options].some(o => o.value === r.lora_name)) l1.value = r.lora_name;
    }
    if (r.lora_strength !== undefined) document.getElementById('imgLoraStrength').value = r.lora_strength;
    if (r.lora2_name !== undefined) {
      const l2 = document.getElementById('imgLora2Select');
      if ([...l2.options].some(o => o.value === r.lora2_name)) l2.value = r.lora2_name;
    }
    if (r.lora2_strength !== undefined) document.getElementById('imgLora2Strength').value = r.lora2_strength;
    scheduleParse();
    setImgStatus(`Restored prompt, sampler (${r.sampler_preset || 'euler_a'}), and seed ${r.seed} from ${fileName}!`);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  } catch (err) {
    setImgStatus('Could not load recipe: ' + (err && err.message ? err.message : String(err)), true);
  }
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
}

function sendToPoseRef(filePath, fileName) {
  selectedRefImagePath = filePath;
  selectedRefImageB64 = '';
  document.getElementById('refSourceLabel').textContent = 'Pose Reference from gallery: ' + fileName;
  document.getElementById('refOrigImg').src = '/api/file?path=' + encodeURIComponent(filePath);
  document.getElementById('refPreviewRow').classList.remove('hidden');
  setMode('image');
  window.scrollTo({ top: 0, behavior: 'smooth' });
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

async function stopJob(jobId) {
  if (currentMode === 'video') setVideoStatus('Stopping current GPU generation...');
  else setImgStatus('Stopping current GPU generation...');
  try {
    const res = await fetch('/api/cancel-job', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_id: jobId || '' })
    });
    const data = await res.json();
    if (!data.ok && currentMode === 'video') {
      setVideoStatus(data.error || 'Could not stop job.', true);
    }
    refreshStatus();
  } catch (err) {
    if (currentMode === 'video') {
      setVideoStatus('Stop request failed: ' + (err && err.message ? err.message : String(err)), true);
    }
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

async function openInpaintModal(opts) {
  const srcPath = opts.filePath || '';
  const srcB64 = opts.imageB64 || '';
  const srcName = opts.fileName || 'Selected Image';
  if (!srcPath && !srcB64) {
    setImgStatus('Choose or drop a Remix image first (or click Inpaint on any gallery image)!', true);
    return;
  }
  const imgUrl = srcB64 || ('/api/file?path=' + encodeURIComponent(srcPath));

  // Pre-fetch embedded recipe prompt if available so user only edits what they want changed
  let initialPrompt = document.getElementById('promptInput').value.trim();
  let recipePreset = document.getElementById('presetSelect').value;
  let recipeCkpt = document.getElementById('ckptSelect').value || '';
  if (srcPath && srcPath.toLowerCase().endsWith('.png')) {
    try {
      const rRes = await fetch('/api/recipe?path=' + encodeURIComponent(srcPath));
      const rData = await rRes.json();
      if (rData.ok && rData.recipe) {
        if (rData.recipe.prompt) initialPrompt = rData.recipe.prompt;
        if (rData.recipe.preset) recipePreset = rData.recipe.preset;
        if (rData.recipe.checkpoint) recipeCkpt = rData.recipe.checkpoint;
      }
    } catch (_) {}
  }

  const lb = document.getElementById('lightbox');
  lb.dataset.lockBackdrop = '1';
  const card = document.createElement('div');
  card.className = 'modal-card inpaint-modal';

  const head = document.createElement('div');
  head.className = 'section-head';
  const title = document.createElement('div');
  title.className = 'section-title-gold';
  title.textContent = `BRUSH INPAINT / REPAIR — ${srcName}`;
  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'btn-compact';
  cancelBtn.textContent = 'Cancel';
  cancelBtn.addEventListener('click', closeLightbox);
  head.append(title, cancelBtn);

  const hint = document.createElement('div');
  hint.className = 'sub-hint';
  hint.textContent = 'Paint magenta over the area you want to repair or replace (e.g. hand, eyes, outfit). Everything left unpainted stays 100% untouched.';

  const toolbar = document.createElement('div');
  toolbar.className = 'inpaint-toolbar';

  const btnBrush = document.createElement('button');
  btnBrush.type = 'button';
  btnBrush.className = 'btn-compact tool-btn active';
  btnBrush.textContent = 'Paint Brush';

  const btnErase = document.createElement('button');
  btnErase.type = 'button';
  btnErase.className = 'btn-compact tool-btn';
  btnErase.textContent = 'Eraser';

  const sizeField = document.createElement('div');
  sizeField.className = 'range-wrap';
  const sizeLbl = document.createElement('span');
  sizeLbl.textContent = 'Size: 44px';
  const sizeSlider = document.createElement('input');
  sizeSlider.type = 'range';
  sizeSlider.min = '8';
  sizeSlider.max = '160';
  sizeSlider.value = '44';
  sizeField.append(sizeLbl, sizeSlider);

  const btnUndo = document.createElement('button');
  btnUndo.type = 'button';
  btnUndo.className = 'btn-compact';
  btnUndo.textContent = 'Undo';

  const btnClearMask = document.createElement('button');
  btnClearMask.type = 'button';
  btnClearMask.className = 'btn-compact';
  btnClearMask.textContent = 'Clear Mask';

  const dnField = document.createElement('div');
  dnField.className = 'range-wrap';
  const dnLbl = document.createElement('span');
  dnLbl.textContent = 'Strength: 0.85';
  const dnSlider = document.createElement('input');
  dnSlider.type = 'range';
  dnSlider.min = '0.30';
  dnSlider.max = '1.00';
  dnSlider.step = '0.02';
  dnSlider.value = '0.85';
  dnField.append(dnLbl, dnSlider);

  toolbar.append(btnBrush, btnErase, sizeField, btnUndo, btnClearMask, dnField);

  const canvasWrap = document.createElement('div');
  canvasWrap.className = 'inpaint-canvas-wrap';
  const stage = document.createElement('div');
  stage.className = 'inpaint-stage';
  const bgImg = document.createElement('img');
  bgImg.className = 'inpaint-bg-img';
  bgImg.alt = 'Inpaint source';
  const overlayCanvas = document.createElement('canvas');
  overlayCanvas.className = 'inpaint-overlay-canvas';
  stage.append(bgImg, overlayCanvas);
  canvasWrap.appendChild(stage);

  const promptBox = document.createElement('textarea');
  promptBox.className = 'inpaint-prompt-input';
  promptBox.placeholder = 'Describe the fixed image or what should appear in the painted area...';
  promptBox.value = initialPrompt;

  const foot = document.createElement('div');
  foot.className = 'section-head';
  const statusSpan = document.createElement('div');
  statusSpan.className = 'sub-hint';
  statusSpan.textContent = 'Tip: 0.50–0.68 = subtle face/hand polish • 0.75–0.85 = fix anatomy or restyle outfit • 0.95+ = full replacement.';
  const runBtn = document.createElement('button');
  runBtn.type = 'button';
  runBtn.className = 'primary';
  runBtn.textContent = 'Generate Inpaint';
  foot.append(statusSpan, runBtn);

  card.append(head, hint, toolbar, canvasWrap, promptBox, foot);
  lb.replaceChildren(card);
  lb.classList.remove('hidden');

  // Offscreen pure black/white mask canvas
  const maskCanvas = document.createElement('canvas');
  const overlayCtx = overlayCanvas.getContext('2d', { willReadFrequently: true });
  const maskCtx = maskCanvas.getContext('2d', { willReadFrequently: true });
  const undoStack = [];
  let toolMode = 'brush';
  let brushRadius = 44;
  let drawing = false;
  let lastPt = null;
  let hasPainted = false;

  btnBrush.addEventListener('click', () => {
    toolMode = 'brush';
    btnBrush.classList.add('active');
    btnErase.classList.remove('active');
  });
  btnErase.addEventListener('click', () => {
    toolMode = 'erase';
    btnErase.classList.add('active');
    btnBrush.classList.remove('active');
  });
  sizeSlider.addEventListener('input', () => {
    brushRadius = Number(sizeSlider.value) || 44;
    sizeLbl.textContent = `Size: ${brushRadius}px`;
  });
  dnSlider.addEventListener('input', () => {
    dnLbl.textContent = `Strength: ${Number(dnSlider.value).toFixed(2)}`;
  });

  function pushUndo() {
    if (!overlayCanvas.width || !overlayCanvas.height) return;
    if (undoStack.length >= 15) undoStack.shift();
    undoStack.push({
      ov: overlayCtx.getImageData(0, 0, overlayCanvas.width, overlayCanvas.height),
      mk: maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height),
      painted: hasPainted
    });
  }

  btnUndo.addEventListener('click', () => {
    const snap = undoStack.pop();
    if (!snap) return;
    overlayCtx.putImageData(snap.ov, 0, 0);
    maskCtx.putImageData(snap.mk, 0, 0);
    hasPainted = snap.painted;
  });

  btnClearMask.addEventListener('click', () => {
    if (!overlayCanvas.width) return;
    pushUndo();
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    maskCtx.fillStyle = '#000000';
    maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);
    hasPainted = false;
  });

  function canvasCoords(ev) {
    const rect = overlayCanvas.getBoundingClientRect();
    const scaleX = overlayCanvas.width / Math.max(1, rect.width);
    const scaleY = overlayCanvas.height / Math.max(1, rect.height);
    return {
      x: (ev.clientX - rect.left) * scaleX,
      y: (ev.clientY - rect.top) * scaleY,
      scale: (scaleX + scaleY) * 0.5
    };
  }

  function strokeSegment(fromPt, toPt) {
    const r = Math.max(4, brushRadius * (toPt.scale || 1) * 0.5);
    overlayCtx.save();
    overlayCtx.lineCap = 'round';
    overlayCtx.lineJoin = 'round';
    overlayCtx.lineWidth = r * 2;
    if (toolMode === 'erase') {
      overlayCtx.globalCompositeOperation = 'destination-out';
      overlayCtx.strokeStyle = 'rgba(0,0,0,1)';
    } else {
      overlayCtx.globalCompositeOperation = 'source-over';
      overlayCtx.strokeStyle = '#f472b6';
      hasPainted = true;
    }
    overlayCtx.beginPath();
    overlayCtx.moveTo(fromPt.x, fromPt.y);
    overlayCtx.lineTo(toPt.x, toPt.y);
    overlayCtx.stroke();
    overlayCtx.restore();

    maskCtx.save();
    maskCtx.lineCap = 'round';
    maskCtx.lineJoin = 'round';
    maskCtx.lineWidth = r * 2;
    maskCtx.globalCompositeOperation = 'source-over';
    maskCtx.strokeStyle = toolMode === 'erase' ? '#000000' : '#ffffff';
    maskCtx.beginPath();
    maskCtx.moveTo(fromPt.x, fromPt.y);
    maskCtx.lineTo(toPt.x, toPt.y);
    maskCtx.stroke();
    maskCtx.restore();
  }

  overlayCanvas.addEventListener('pointerdown', (ev) => {
    if (!overlayCanvas.width) return;
    ev.preventDefault();
    overlayCanvas.setPointerCapture(ev.pointerId);
    pushUndo();
    drawing = true;
    const pt = canvasCoords(ev);
    lastPt = pt;
    strokeSegment(pt, pt);
  });
  overlayCanvas.addEventListener('pointermove', (ev) => {
    if (!drawing || !lastPt) return;
    ev.preventDefault();
    const pt = canvasCoords(ev);
    strokeSegment(lastPt, pt);
    lastPt = pt;
  });
  const endStroke = () => { drawing = false; lastPt = null; };
  overlayCanvas.addEventListener('pointerup', endStroke);
  overlayCanvas.addEventListener('pointercancel', endStroke);

  bgImg.addEventListener('load', () => {
    const w = bgImg.naturalWidth || 864;
    const h = bgImg.naturalHeight || 1152;
    overlayCanvas.width = w;
    overlayCanvas.height = h;
    maskCanvas.width = w;
    maskCanvas.height = h;
    overlayCtx.clearRect(0, 0, w, h);
    maskCtx.fillStyle = '#000000';
    maskCtx.fillRect(0, 0, w, h);
  });
  bgImg.src = imgUrl;

  runBtn.addEventListener('click', async () => {
    const promptTxt = promptBox.value.trim();
    if (!promptTxt) {
      statusSpan.textContent = 'Enter a prompt describing what to generate in the masked region.';
      return;
    }
    // Check that mask actually contains white pixels
    const mData = maskCtx.getImageData(0, 0, maskCanvas.width || 1, maskCanvas.height || 1).data;
    let anyWhite = false;
    for (let i = 0; i < mData.length; i += 16) {
      if (mData[i] > 16) { anyWhite = true; break; }
    }
    if (!hasPainted || !anyWhite) {
      statusSpan.textContent = 'Paint over the area you want to repair or change first!';
      return;
    }

    runBtn.disabled = true;
    runBtn.textContent = 'Queueing Inpaint...';
    try {
      const payload = {
        prompt: promptTxt,
        output_dir: document.getElementById('folderInput').value.trim(),
        checkpoint: document.getElementById('ckptSelect').value || recipeCkpt,
        lora_name: document.getElementById('imgLoraSelect').value || '',
        lora_strength: parseFloat(document.getElementById('imgLoraStrength').value || '0.80'),
        lora2_name: document.getElementById('imgLora2Select').value || '',
        lora2_strength: parseFloat(document.getElementById('imgLora2Strength').value || '0.70'),
        preset: recipePreset || document.getElementById('presetSelect').value,
        count: 1,
        seed: parseInt(document.getElementById('seedInput').value || '0', 10),
        steps: parseInt(document.getElementById('stepsInput').value || '24', 10),
        cfg: parseFloat(document.getElementById('cfgInput').value || '6.0'),
        sampler_preset: document.getElementById('samplerSelect').value || 'euler_a',
        negative_prompt: document.getElementById('negInput').value.trim(),
        embed_recipe: document.getElementById('embedRecipeCheck') ? document.getElementById('embedRecipeCheck').checked : true,
        remix_image_path: srcPath,
        remix_image_b64: srcB64,
        inpaint_mask_b64: maskCanvas.toDataURL('image/png'),
        denoise: parseFloat(dnSlider.value || '0.85')
      };
      const res = await fetch('/api/generate-image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!data.ok) {
        statusSpan.textContent = data.error || 'Inpaint request failed';
        runBtn.disabled = false;
        runBtn.textContent = 'Generate Inpaint';
        return;
      }
      closeLightbox();
      setMode('image');
      setImgStatus(`Brush Inpaint queued for ${srcName} — watch live step progress below!`);
      refreshStatus();
    } catch (err) {
      statusSpan.textContent = 'Inpaint failed: ' + (err && err.message ? err.message : String(err));
      runBtn.disabled = false;
      runBtn.textContent = 'Generate Inpaint';
    }
  });
}

async function upscaleFromGallery(filePath, fileName) {
  if (!filePath) return;
  try {
    setImgStatus(`Queueing 2× Hi-Res Upscale for ${fileName}...`);
    const res = await fetch('/api/upscale-image', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_path: filePath,
        scale: 2.0,
        output_dir: document.getElementById('folderInput').value.trim(),
        checkpoint: document.getElementById('ckptSelect').value || '',
        embed_recipe: document.getElementById('embedRecipeCheck') ? document.getElementById('embedRecipeCheck').checked : true
      })
    });
    const data = await res.json();
    if (!data.ok) {
      setImgStatus(data.error || 'Failed to queue 2× upscale', true);
    } else {
      setImgStatus(`2× Hi-Res Upscale queued for ${fileName} — watch live progress below!`);
    }
    refreshStatus();
  } catch (err) {
    setImgStatus('Upscale failed: ' + (err && err.message ? err.message : String(err)), true);
  }
}

async function toggleGalleryFavorite(filePath) {
  if (!filePath) return;
  try {
    const res = await fetch('/api/toggle-favorite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: filePath })
    });
    const data = await res.json();
    if (data.ok && data.gallery) {
      lastGallerySig = '';
      renderGallery(data.gallery);
    }
  } catch (_) {}
}

async function openDoctorModal() {
  const lb = document.getElementById('lightbox');
  const card = document.createElement('div');
  card.className = 'modal-card';
  card.textContent = 'Running system diagnostics...';
  lb.replaceChildren(card);
  lb.classList.remove('hidden');
  try {
    const res = await fetch('/api/diagnostics');
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Diagnostics failed');
    const d = data.diagnostics;
    card.replaceChildren();
    const head = document.createElement('div');
    head.className = 'section-head';
    const title = document.createElement('div');
    title.className = 'section-title-cyan';
    title.textContent = `SYSTEM DOCTOR (v${d.version} • ${d.os} • ${d.overall.toUpperCase()})`;
    const closeBtn = document.createElement('button');
    closeBtn.className = 'btn-compact';
    closeBtn.textContent = 'Close';
    closeBtn.addEventListener('click', closeLightbox);
    head.append(title, closeBtn);
    card.appendChild(head);

    for (const c of d.checks) {
      const row = document.createElement('div');
      row.className = 'modal-row';
      const top = document.createElement('div');
      const badge = document.createElement('strong');
      badge.className = c.status === 'ok' ? 'st-done' : (c.status === 'error' ? 'st-err' : 'st-cancel');
      badge.textContent = `[${c.status.toUpperCase()}] ${c.id}: `;
      const sum = document.createElement('span');
      sum.textContent = c.summary;
      top.append(badge, sum);
      row.appendChild(top);
      if (c.remediation) {
        const fix = document.createElement('div');
        fix.className = 'job-fix';
        fix.textContent = 'Fix -> ' + c.remediation;
        row.appendChild(fix);
      }
      card.appendChild(row);
    }
  } catch (err) {
    card.textContent = 'Could not run diagnostics: ' + (err && err.message ? err.message : String(err));
  }
}

async function openLicensesModal() {
  const lb = document.getElementById('lightbox');
  const card = document.createElement('div');
  card.className = 'modal-card';
  card.textContent = 'Loading active runtime & model licenses...';
  lb.replaceChildren(card);
  lb.classList.remove('hidden');
  try {
    const res = await fetch('/api/licenses');
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Could not load licenses');
    card.replaceChildren();
    const head = document.createElement('div');
    head.className = 'section-head';
    const title = document.createElement('div');
    title.className = 'section-title-gold';
    title.textContent = `CODE & MODEL LICENSES (v${data.licenses.version})`;
    const closeBtn = document.createElement('button');
    closeBtn.className = 'btn-compact';
    closeBtn.textContent = 'Close';
    closeBtn.addEventListener('click', closeLightbox);
    head.append(title, closeBtn);
    card.appendChild(head);

    for (const item of data.licenses.items) {
      const row = document.createElement('div');
      row.className = 'modal-row';
      const line1 = document.createElement('div');
      const strong = document.createElement('strong');
      strong.textContent = item.component + ' ';
      const cat = document.createElement('span');
      cat.className = item.installed ? 'st-done' : 'muted-empty';
      cat.textContent = `[${item.category} • ${item.installed ? 'Installed' : 'Not Installed'}]`;
      line1.append(strong, cat);
      const line2 = document.createElement('div');
      line2.textContent = 'License: ' + item.license + ' ';
      if (item.url && /^https:\/\//i.test(item.url)) {
        const link = document.createElement('a');
        link.href = item.url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = '(Upstream Terms)';
        line2.appendChild(link);
      }
      row.append(line1, line2);
      card.appendChild(row);
    }
  } catch (err) {
    card.textContent = 'Could not load licenses: ' + (err && err.message ? err.message : String(err));
  }
}

function renderJobs(jobs) {
  const hasActive = !!(jobs && jobs.some(j => j.status === 'running' || j.status === 'queued'));
  ['stopImgBtn', 'stopVidBtn', 'stopQueueBtn'].forEach(id => {
    const btn = document.getElementById(id);
    if (btn) btn.classList.toggle('hidden', !hasActive);
  });
  const el = document.getElementById('jobList');
  if (!jobs || !jobs.length) {
    el.innerHTML = '<div class="muted-empty">Idle — ready on your local GPU.</div>';
    return hasActive;
  }
  el.innerHTML = jobs.slice(0, 6).map(j => {
    const isActive = j.status === 'running' || j.status === 'queued';
    const stClass = j.status === 'error'
      ? 'st-err'
      : (j.status === 'done' ? 'st-done' : (j.status === 'cancelled' ? 'st-cancel' : 'st-run'));
    const stopBtn = isActive
      ? `<button type="button" class="danger btn-tiny" data-action="stop-job" data-job-id="${escapeHtml(j.id)}">Stop</button>`
      : '';
    const timerTxt = (j.elapsed_sec && j.elapsed_sec > 0) ? ` • ${Number(j.elapsed_sec).toFixed(1)}s` : '';
    const fixHtml = j.remediation
      ? `<div class="job-fix">Fix -&gt; ${escapeHtml(j.remediation)}</div>`
      : '';
    const pct = Math.max(0, Math.min(100, Number(j.progress) || 0));
    return `
      <div class="job-item">
        <div class="job-top">
          <strong class="job-title">[${escapeHtml(j.kind.toUpperCase())}] ${escapeHtml(j.raw_prompt || 'Job')}</strong>
          ${stopBtn}
          <span class="${stClass}">${escapeHtml(j.status.toUpperCase())} (${pct}%${escapeHtml(timerTxt)})</span>
        </div>
        <div class="job-msg">${escapeHtml(j.message)}</div>
        ${fixHtml}
        <progress class="job-bar" max="100" value="${pct}"></progress>
      </div>
    `;
  }).join('');
  return hasActive;
}

function renderGallery(items, forceRender = false) {
  if (Array.isArray(items)) {
    rawGalleryItems = items;
  }
  const source = rawGalleryItems || [];
  const grid = document.getElementById('galleryGrid');
  if (!source.length) {
    if (lastGallerySig !== '__empty__') {
      lastGallerySig = '__empty__';
      grid.innerHTML = '<div class="muted-empty">No images or videos in this folder yet. Type a prompt above and hit Generate!</div>';
    }
    return;
  }

  const q = (gallerySearchQuery || '').trim().toLowerCase();
  const filtered = source.filter(it => {
    if (galleryFilterMode === 'fav' && !it.favorite) return false;
    if (galleryFilterMode === 'image' && it.kind !== 'image') return false;
    if (galleryFilterMode === 'video' && it.kind !== 'video') return false;
    if (q) {
      const hay = `${it.filename || ''} ${it.prompt || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sig = `${galleryFilterMode}|${q}|` + filtered.map(it => `${it.path}|${it.mtime}|${it.size_kb}|${it.favorite ? 1 : 0}`).join(';');
  if (!forceRender && sig === lastGallerySig) return;
  lastGallerySig = sig;

  if (!filtered.length) {
    grid.innerHTML = '<div class="muted-empty">No creations match the active gallery filter or search query.</div>';
    return;
  }

  grid.innerHTML = filtered.map(it => {
    const url = '/api/file?path=' + encodeURIComponent(it.path);
    const escUrl = escapeHtml(url);
    const escPath = escapeHtml(it.path);
    const escName = escapeHtml(it.filename);
    const escKind = escapeHtml(it.kind);
    const isFav = !!it.favorite;
    const starBtn = `<button type="button" class="fav-star-btn${isFav ? ' active' : ''}" data-action="fav" data-path="${escPath}" title="${isFav ? 'Unstar favorite' : 'Star as ★ Favorite (locks against accidental delete)'}">${isFav ? '★' : '☆'}</button>`;
    const mediaHtml = it.kind === 'video'
      ? `<video class="media-thumb video" src="${escUrl}" preload="metadata" muted loop playsinline data-action="lightbox" data-kind="video" data-url="${escUrl}"></video>`
      : `<img class="media-thumb" src="${escUrl}" loading="lazy" data-action="lightbox" data-kind="image" data-url="${escUrl}" />`;
    const reuseBtn = it.has_recipe
      ? `<button type="button" data-action="reuse" data-path="${escPath}" data-filename="${escName}" title="Restore exact prompt, seed, sampler & LoRAs">Reuse</button>`
      : '';
    const actionBtns = it.kind === 'image'
      ? `<button type="button" class="secondary" data-action="animate" data-path="${escPath}" data-filename="${escName}">Animate</button>` +
        `<button type="button" data-action="pose-ref" data-path="${escPath}" data-filename="${escName}">Pose Ref</button>` +
        `<button type="button" class="accent" data-action="inpaint" data-path="${escPath}" data-filename="${escName}" title="Paint brush mask to repair hands, faces, or outfits">Inpaint</button>` +
        `<button type="button" class="secondary" data-action="upscale" data-path="${escPath}" data-filename="${escName}" title="1-click 2× Hi-Res detail upscale">2×</button>` +
        `<button type="button" data-action="remix" data-path="${escPath}" data-filename="${escName}" title="Create Img2Img variations or restyle">Remix</button>` +
        reuseBtn
      : `<button type="button" class="secondary" data-action="extend-video" data-path="${escPath}" data-filename="${escName}">Extend</button>` +
        `<button type="button" data-action="lightbox" data-kind="${escKind}" data-url="${escUrl}">View</button>`;
    const delBtn = isFav
      ? `<button type="button" disabled title="Starred ★ Favorite — unstar first before deleting">★ Locked</button>`
      : `<button type="button" class="danger" data-action="delete" data-path="${escPath}" title="Click twice to delete (or Shift+Click for instant delete)">Delete</button>`;
    const promptHint = it.prompt
      ? `<div class="media-prompt-hint" title="${escapeHtml(it.prompt)}">${escapeHtml(it.prompt)}</div>`
      : '';
    return `
      <div class="media-card${isFav ? ' is-fav' : ''}">
        <div class="thumb-wrap">
          ${starBtn}
          ${mediaHtml}
        </div>
        <div class="media-meta">
          <div class="media-name">${escName}<br/>${escapeHtml(it.mtime)} • ${escapeHtml(it.size_kb)} KB</div>
          ${promptHint}
          <div class="media-actions">
            ${actionBtns}
            ${delBtn}
          </div>
        </div>
      </div>
    `;
  }).join('');
}

async function handleGalleryDelete(btn, instant) {
  const filePath = btn.dataset.path || '';
  if (!filePath) return;
  if (!instant && !btn.classList.contains('armed')) {
    btn.classList.add('armed');
    btn.textContent = 'Sure?';
    setTimeout(() => {
      if (btn.isConnected && btn.classList.contains('armed')) {
        btn.classList.remove('armed');
        btn.textContent = 'Delete';
      }
    }, 2600);
    return;
  }
  btn.disabled = true;
  btn.textContent = '...';
  try {
    const res = await fetch('/api/delete-file', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: filePath })
    });
    const data = await res.json();
    if (!data.ok) {
      alert(data.error || 'Could not delete file.');
      btn.disabled = false;
      btn.classList.remove('armed');
      btn.textContent = 'Delete';
      return;
    }
    if (selectedVideoImagePath === filePath || selectedExtendVideoPath === filePath) clearVideoImage();
    if (selectedRefImagePath === filePath) clearPoseRef();
    if (selectedRemixImagePath === filePath) clearRemixImage();
    lastGallerySig = '';
    renderGallery(data.gallery || []);
  } catch (err) {
    alert('Delete request failed: ' + (err && err.message ? err.message : String(err)));
    btn.disabled = false;
    btn.classList.remove('armed');
    btn.textContent = 'Delete';
  }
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
  refreshStatus();
});
