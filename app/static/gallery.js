/*
 * Output Gallery rendering, Favorites & Filtering, PNG Recipe restoration,
 * 2x Hi-Res Upscale triggers, GPU Job Queue view, and Doctor / Licenses modals.
 */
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
