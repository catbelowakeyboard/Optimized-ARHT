'use strict';
// Skew-T Lab (web/skewt-lab, a copy of the standalone editor) in an overlay.  It gets the setup's sounding as
// SHARPpy text (SndEdit.sharppyText), read with Skew-T Lab's own reader: by default as the run will get it, with the
// Atmosphere tab's changes (surface heating, mix, scale winds and the Advanced ones: moistening, EML, mid-level
// moisture, cap, jet, winds aloft) in the profile (the user, 2026-11-13: "the changes done on the advanced settings
// are also reflected on the Skew T Lab"); "With the Atmosphere tab's changes" off, the profile itself, as before.
// "Use this sounding" takes its SHARPpy export and loads it as pasted text is (loadSounding({text})).  When the
// changes were in the profile they are turned off then (they are in it: applied again they would count twice), as
// the sounding editor's "Bake in" does; otherwise they apply on top again.  Unedited, nothing changes.

const SkewTLabView = (() => {
  const SRC = '/static/skewt-lab/index.html';
  let isOpen = false, ready = null, startText = '', baseTitle = '', baked = false;
  const el = id => document.getElementById(id);

  const frame = () => el('stlFrame');
  const lab = () => { const w = frame().contentWindow; return w && w.SkewTLab && w.Sharppy ? w : null; };

  function say(text, bad) {
    el('stlMsg').textContent = text || '';
    el('stlMsg').classList.toggle('bad', !!bad);
  }

  // the iframe is loaded on first use and kept, so Skew-T Lab's own settings (parcel, brush) persist
  function whenReady() {
    if (lab()) return Promise.resolve(lab());
    if (!ready) {
      ready = new Promise((resolve, reject) => {
        const f = frame();
        const t = setTimeout(() => { ready = null; reject(new Error('Skew-T Lab did not load.')); }, 20000);
        f.addEventListener('load', function done() {
          f.removeEventListener('load', done);
          clearTimeout(t);
          const w = lab();
          if (!w) { ready = null; reject(new Error('Skew-T Lab loaded without its SkewTLab handle.')); return; }
          hookKeys(w);
          resolve(w);
        });
        f.src = SRC;
      });
    }
    return ready;
  }

  // Esc inside the iframe closes its own dialog first, then the overlay
  function hookKeys(w) {
    w.document.addEventListener('keydown', e => {
      if (!isOpen || e.key !== 'Escape') return;
      const m = w.document.getElementById('modal');
      if (m && !m.hidden) { m.hidden = true; return; }
      e.preventDefault();
      close(false);
    });
  }

  async function open() {
    if (!S.snd) { alert('Load a sounding first.'); return; }
    el('stlOverlay').classList.remove('hidden');
    isOpen = true;
    el('stlUse').disabled = true;
    say('Loading the sounding…');
    let text;
    const names = soundingModNames();
    baked = el('stlMods').checked && names.length > 0;
    el('stlMods').disabled = !names.length;
    try {
      // as the run gets it (the Atmosphere tab's changes in the profile), or the profile itself, the changes on top
      const spec = baked ? { ...baseSpec(S.setup.sounding), ...soundingMods() }
                         : { ...baseSpec(S.setup.sounding), ice_cap: false };
      const base = await getJSON('/api/sounding/load', { spec });
      baseTitle = base.sounding.title || S.snd.sounding.title || 'Sounding';
      text = SndEdit.sharppyText(base.sounding, baseTitle);
    } catch (e) { say('Could not read the sounding: ' + e.message, true); return; }
    let w;
    try { w = await whenReady(); } catch (e) { say(e.message, true); return; }
    if (!isOpen) return;
    try {
      const r = w.Sharppy.fromText(text);
      r.meta.station = 'OARHT';
      r.meta.time = '000000/0000';
      w.SkewTLab.load({ levels: r.levels, meta: r.meta });
      const pre = w.document.getElementById('preset');
      if (pre) pre.value = '';
      const res = w.document.getElementById('resolution');
      if (res) res.value = '';
    } catch (e) { say('Skew-T Lab could not read the sounding: ' + e.message, true); return; }
    el('stlTitle').textContent = baseTitle;
    startText = w.SkewTLab.exportText();
    el('stlUse').disabled = false;
    const n = w.SkewTLab.state.prof.levels.length;
    say(baked ? `${n} levels, as the run gets it: with ${names.join(', ')}. Using an edited one turns those changes off on the Atmosphere tab (they are in the profile).`
      : names.length ? `${n} levels: the profile itself. The Atmosphere tab's ${names.join(', ')} apply on top, as they do to any sounding.`
      : `${n} levels. The Atmosphere tab has no changes on.`);
    w.SkewTLab.relayout();
    setTimeout(() => { if (isOpen && lab()) lab().SkewTLab.relayout(); }, 60);
    frame().focus();
  }

  const edited = () => { const w = lab(); return !!w && !!startText && w.SkewTLab.exportText() !== startText; };

  function close(force) {
    if (!isOpen) return;
    if (!force && edited() && !confirm('Close Skew-T Lab and lose your changes to the sounding?')) return;
    isOpen = false;
    el('stlOverlay').classList.add('hidden');
  }

  async function use() {
    const w = lab();
    if (!w) { say('Skew-T Lab is not loaded.', true); return; }
    if (!edited()) { close(true); return; }          // unchanged: keep the sounding as it was (its file)
    let text;
    try {
      text = w.SkewTLab.exportText();
      w.Sharppy.fromText(text);                      // throws on a profile it cannot read back
    } catch (e) { say('Could not export the sounding: ' + e.message, true); return; }
    const title = /\((edited|Skew-T Lab)\)$/.test(baseTitle) ? baseTitle : `${baseTitle} (Skew-T Lab)`;
    el('stlUse').disabled = true;
    say('Applying…');
    const was = baked ? clearSoundingMods({ heating: true }) : null;     // they are in the profile now
    const ok = await loadSounding({ text, title }, e => say('The viewer could not use this sounding: ' + e.message, true));
    if (!ok && was) restoreSoundingMods(was);
    el('stlUse').disabled = false;
    if (ok) { $('sndText').value = text; close(true); }
  }

  function init() {
    el('stlClose').onclick = () => close(false);
    el('stlCancel').onclick = () => close(false);
    el('stlUse').onclick = use;
    el('stlReload').onclick = () => { if (!edited() || confirm('Discard your changes and load the setup\'s sounding again?')) open(); };
    el('stlMods').onchange = () => {
      if (edited() && !confirm('Discard your changes and load the sounding again?')) { el('stlMods').checked = !el('stlMods').checked; return; }
      open();
    };
    el('stlOverlay').addEventListener('mousedown', e => { if (e.target === el('stlOverlay')) close(false); });
    // while it is open the map's keys (Space, arrows) are off; Esc closes it
    document.addEventListener('keydown', e => {
      if (!isOpen) return;
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(false); return; }
      if (!['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) e.stopPropagation();
    }, true);
  }

  return { init, open, close, isOpen: () => isOpen };
})();

window.SkewTLabView = SkewTLabView;
