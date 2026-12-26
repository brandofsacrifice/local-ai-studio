/*
 * Interactive HTML5 Canvas Brush & Eraser Inpainting Modal for Graphless.
 * Maintains a pure black/white offscreen mask canvas, 15-step undo history,
 * and pre-fills embedded PNG recipes when editing gallery creations.
 */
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
