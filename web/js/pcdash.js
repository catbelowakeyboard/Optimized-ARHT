// The PC dashboard (phones, tablets and the Android app signed in to the PC -- not the PC itself): the PC's CPU,
// each core, memory, GPU, disk, network, OARHT's own process and the run's pace, live, with the last 10 minutes.
// Data: /api/system (sysmon.py), one sample every 2 s while this is open.
'use strict';

const PcDash = (() => {
  const el = id => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  let samples = [], info = null, timer = null, open = false;

  // ---------------------------------------------------------------- formatting
  const GB = 1024 ** 3;
  const pct = v => v == null ? '–' : `${Math.round(v)}%`;
  const gb = v => v == null ? '–' : (v / GB).toFixed(v >= 100 * GB ? 0 : 1);
  const rate = v => {                                   // bytes/s
    if (v == null) return '–';
    if (v >= 1e9) return `${(v / 1e9).toFixed(1)} GB/s`;
    if (v >= 1e6) return `${(v / 1e6).toFixed(1)} MB/s`;
    if (v >= 1e3) return `${(v / 1e3).toFixed(0)} KB/s`;
    return `${Math.round(v)} B/s`;
  };
  const ago = t => { const s = Math.max(0, Math.round(Date.now() / 1000 - t)); return s < 60 ? `${s} s ago` : `${Math.floor(s / 60)} min ${s % 60} s ago`; };
  const g = s => s.gpu || {};

  // ---------------------------------------------------------------- the tiles: label, value, detail, trend
  // each `series` gives one number per sample (null: none); `fmt` writes it for the tooltip
  const TILES = [
    { id: 'cpu', label: 'CPU', series: s => s.cpu, max: 100, fmt: pct,
      value: s => pct(s.cpu), sub: () => info && info.threads ? `${info.threads} threads` : '' },
    { id: 'gpu', label: 'GPU', series: s => g(s).util, max: 100, fmt: pct, gpu: true,
      value: s => pct(g(s).util), sub: s => g(s).clock ? `${Math.round(g(s).clock)} MHz` : '' },
    { id: 'mem', label: 'Memory', series: s => s.mem_total ? 100 * s.mem_used / s.mem_total : null, max: 100, fmt: pct,
      value: s => s.mem_total ? `${gb(s.mem_used)} / ${gb(s.mem_total)} GB` : '–', sub: s => s.mem_total ? pct(100 * s.mem_used / s.mem_total) : '' },
    { id: 'vram', label: 'GPU memory', gpu: true, series: s => g(s).mem_total ? 100 * g(s).mem_used / g(s).mem_total : null, max: 100, fmt: pct,
      value: s => g(s).mem_total ? `${(g(s).mem_used / 1024).toFixed(1)} / ${(g(s).mem_total / 1024).toFixed(0)} GB` : '–',
      sub: s => g(s).mem_total ? pct(100 * g(s).mem_used / g(s).mem_total) : '' },
    { id: 'temp', label: 'GPU temperature', gpu: true, series: s => g(s).temp, fmt: v => v == null ? '–' : `${Math.round(v)} °C`,
      value: s => g(s).temp == null ? '–' : `${Math.round(g(s).temp)} °C`, sub: s => g(s).fan == null ? '' : `fan ${Math.round(g(s).fan)}%`,
      status: s => g(s).temp >= 87 ? 'critical' : g(s).temp >= 80 ? 'warning' : null },
    { id: 'power', label: 'GPU power', gpu: true, series: s => g(s).power, fmt: v => v == null ? '–' : `${Math.round(v)} W`,
      value: s => g(s).power == null ? '–' : `${Math.round(g(s).power)} W`, sub: s => g(s).power_limit ? `of ${Math.round(g(s).power_limit)} W` : '' },
    { id: 'disk', label: 'Disk', series: s => s.disk_read == null ? null : s.disk_read + s.disk_write, fmt: rate,
      value: s => s.disk_read == null ? '–' : rate(s.disk_read + s.disk_write), sub: s => s.disk_read == null ? '' : `read ${rate(s.disk_read)} · write ${rate(s.disk_write)}` },
    { id: 'net', label: 'Network', series: s => s.net_rx == null ? null : s.net_rx + s.net_tx, fmt: rate,
      value: s => s.net_rx == null ? '–' : rate(s.net_rx + s.net_tx), sub: s => s.net_rx == null ? '' : `↓ ${rate(s.net_rx)} · ↑ ${rate(s.net_tx)}` },
    { id: 'speed', label: 'Run speed', series: s => s.sim ? s.sim.speed : null, fmt: v => v == null ? '–' : `${v.toFixed(1)}×`,
      value: s => s.sim ? `${s.sim.speed >= 100 ? s.sim.speed.toFixed(0) : s.sim.speed.toFixed(1)}× real time` : 'No run',
      sub: s => s.sim ? `${s.sim.status} · step ${s.sim.step_seconds.toFixed(2)} s` : '' },
    { id: 'proc', label: 'OARHT itself', series: s => s.proc_cpu, max: 100, fmt: pct,
      value: s => s.proc_cpu == null ? '–' : `CPU ${pct(s.proc_cpu)}`, sub: s => s.proc_mem == null ? '' : `${gb(s.proc_mem)} GB memory` },
  ];

  function build() {
    const grid = el('pcTiles');
    grid.innerHTML = '';
    for (const tile of TILES) {
      const d = document.createElement('div');
      d.className = 'pc-tile';
      d.id = 'pcT-' + tile.id;
      d.innerHTML = '<div class="pc-label"></div><div class="pc-value"></div><div class="pc-sub"></div>' +
        '<div class="pc-status hidden" role="status"></div><div class="pc-spark"></div>';
      d.querySelector('.pc-label').textContent = tile.label;
      grid.appendChild(d);
      bindSpark(d.querySelector('.pc-spark'), tile);
    }
  }

  // ---------------------------------------------------------------- the trend: one series, a 2 px line over a 10% wash
  function spark(box, tile) {
    const W = box.clientWidth || 200, H = 40, pad = 3;
    const vals = samples.map(tile.series);
    const real = vals.filter(v => v != null);
    box.innerHTML = '';
    if (real.length < 2) return;
    const hi = tile.max != null ? tile.max : Math.max(...real) * 1.15 || 1;
    const n = vals.length, X = i => (n > 1 ? i / (n - 1) : 0) * W, Y = v => H - pad - (Math.min(v, hi) / hi) * (H - 2 * pad);
    let line = '', area = '', first = null, last = null;
    vals.forEach((v, i) => {
      if (v == null) return;
      line += `${first == null ? 'M' : 'L'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`;
      if (first == null) first = i;
      last = i;
    });
    area = `${line}L${X(last).toFixed(1)},${H}L${X(first).toFixed(1)},${H}Z`;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('width', W); svg.setAttribute('height', H);
    svg.setAttribute('aria-hidden', 'true');
    svg.innerHTML = `<path class="pc-area" d="${area}"/><path class="pc-line" d="${line}"/>` +
      `<circle class="pc-dot" cx="${X(last)}" cy="${Y(vals[last])}" r="4"/>` +
      '<line class="pc-cross hidden" y1="0" y2="40"/><circle class="pc-hot hidden" r="4"/>';
    box.appendChild(svg);
    box._geom = { X, Y, vals, n, W };
  }

  // the crosshair finds the time: tap or hover anywhere on the trend
  function bindSpark(box, tile) {
    const tip = el('pcTip');
    const show = e => {
      const geo = box._geom;
      if (!geo) return;
      const r = box.getBoundingClientRect(), x = Math.min(Math.max(e.clientX - r.left, 0), r.width);
      let i = Math.round(x / r.width * (geo.n - 1));
      while (i > 0 && geo.vals[i] == null) i--;
      const v = geo.vals[i];
      if (v == null) return;
      const svg = box.querySelector('svg'), cross = svg.querySelector('.pc-cross'), hot = svg.querySelector('.pc-hot');
      cross.setAttribute('x1', geo.X(i)); cross.setAttribute('x2', geo.X(i)); cross.classList.remove('hidden');
      hot.setAttribute('cx', geo.X(i)); hot.setAttribute('cy', geo.Y(v)); hot.classList.remove('hidden');
      tip.innerHTML = '<b></b><span></span>';
      tip.querySelector('b').textContent = tile.fmt(v);
      tip.querySelector('span').textContent = `${tile.label} · ${ago(samples[i].t)}`;
      tip.classList.remove('hidden');
      const tw = tip.offsetWidth, left = Math.min(Math.max(8, e.clientX - tw / 2), window.innerWidth - tw - 8);
      tip.style.left = `${left}px`; tip.style.top = `${r.top - tip.offsetHeight - 6}px`;
    };
    const hide = () => {
      tip.classList.add('hidden');
      const svg = box.querySelector('svg');
      if (svg) svg.querySelectorAll('.pc-cross, .pc-hot').forEach(n => n.classList.add('hidden'));
    };
    box.style.touchAction = 'pan-y';
    box.addEventListener('pointerdown', show);
    box.addEventListener('pointermove', show);
    box.addEventListener('pointerleave', hide);
    box.addEventListener('pointercancel', hide);
    box.addEventListener('pointerup', e => { if (e.pointerType !== 'mouse') setTimeout(hide, 1500); });
  }

  // ---------------------------------------------------------------- each core: columns, one hue (magnitude)
  function cores(s) {
    const box = el('pcCores'), cs = s.cores || [];
    el('pcCoresHead').textContent = cs.length ? `CPU cores (${cs.length})` : 'CPU cores';
    if (!cs.length) { box.textContent = 'Not available on this PC.'; return; }
    if (box.childElementCount !== cs.length) {
      box.innerHTML = '';
      cs.forEach((_, i) => {
        const b = document.createElement('div');
        b.className = 'pc-core';
        b.tabIndex = 0;
        b.innerHTML = '<i></i>';
        const say = () => {
          const tip = el('pcTip'), r = b.getBoundingClientRect();
          tip.innerHTML = '<b></b><span></span>';
          tip.querySelector('b').textContent = pct(+b.dataset.v);
          tip.querySelector('span').textContent = `Core ${i}`;
          tip.classList.remove('hidden');
          tip.style.left = `${Math.min(Math.max(8, r.left + r.width / 2 - tip.offsetWidth / 2), window.innerWidth - tip.offsetWidth - 8)}px`;
          tip.style.top = `${r.top - tip.offsetHeight - 6}px`;
        };
        b.addEventListener('pointerenter', say); b.addEventListener('pointerdown', say); b.addEventListener('focus', say);
        b.addEventListener('pointerleave', () => el('pcTip').classList.add('hidden'));
        b.addEventListener('blur', () => el('pcTip').classList.add('hidden'));
        box.appendChild(b);
      });
    }
    [...box.children].forEach((b, i) => {
      b.dataset.v = cs[i];
      b.firstChild.style.height = `${Math.max(2, cs[i])}%`;
      b.setAttribute('aria-label', `Core ${i}: ${pct(cs[i])}`);
    });
  }

  // ---------------------------------------------------------------- the drive: a meter, severity in the fill
  function drive(s) {
    if (!s.drive_total) { el('pcDrive').classList.add('hidden'); return; }
    el('pcDrive').classList.remove('hidden');
    const p = 100 * s.drive_used / s.drive_total, lvl = p >= 95 ? 'critical' : p >= 85 ? 'warning' : '';
    el('pcDriveFill').style.width = `${p.toFixed(1)}%`;
    el('pcDriveFill').className = 'pc-meter-fill ' + lvl;
    el('pcDriveText').textContent = `${info ? info.drive : ''} ${gb(s.drive_used)} of ${gb(s.drive_total)} GB used (${pct(p)})` +
      (lvl === 'critical' ? ' · almost full' : lvl === 'warning' ? ' · getting full' : '');
  }

  // ---------------------------------------------------------------- every number (the table view)
  function table(s) {
    const gg = g(s), rows = [
      ['CPU', info && info.cpu], ['CPU use', pct(s.cpu)], ['Memory', s.mem_total ? `${gb(s.mem_used)} / ${gb(s.mem_total)} GB` : '–'],
      ['Committed memory', s.commit_total ? `${gb(s.commit_used)} / ${gb(s.commit_total)} GB` : '–'],
      ['GPU', gpuName()], ['GPU driver', info && info.driver], ['GPU use', pct(gg.util)],
      ['GPU memory', gg.mem_total ? `${Math.round(gg.mem_used)} / ${Math.round(gg.mem_total)} MiB` : '–'],
      ['GPU temperature', gg.temp == null ? '–' : `${gg.temp.toFixed(1)} °C`], ['GPU power', gg.power == null ? '–' : `${gg.power.toFixed(1)} / ${gg.power_limit} W`],
      ['GPU clock', gg.clock == null ? '–' : `${gg.clock} / ${gg.clock_max} MHz`], ['GPU fan', pct(gg.fan)],
      ['Disk read', rate(s.disk_read)], ['Disk write', rate(s.disk_write)], ['Download', rate(s.net_rx)], ['Upload', rate(s.net_tx)],
      ['OARHT CPU', pct(s.proc_cpu)], ['OARHT memory', s.proc_mem == null ? '–' : `${gb(s.proc_mem)} GB`],
      ['Run', s.sim ? `${s.sim.status}, ${s.sim.speed}× real time, step ${s.sim.step_seconds} s, ${s.sim.cells.toLocaleString()} cells` : 'none'],
      ['System', info && `${info.os}, Python ${info.python}`], ['Sampled', ago(s.t)],
    ];
    const tb = el('pcTable');
    tb.innerHTML = '';
    for (const [k, v] of rows) {
      const tr = document.createElement('tr');
      const th = document.createElement('th'), td = document.createElement('td');
      th.textContent = k; td.textContent = v == null ? '–' : v;
      tr.append(th, td); tb.appendChild(tr);
    }
  }

  const gpuName = () => (info && info.gpu) || 'No NVIDIA GPU';

  function render() {
    const s = samples[samples.length - 1];
    el('pcSub').textContent = info ? `${info.cpu} · ${gpuName()}` : '';
    if (!s) { el('pcEmpty').classList.remove('hidden'); return; }
    el('pcEmpty').classList.add('hidden');
    for (const tile of TILES) {
      const d = el('pcT-' + tile.id);
      d.classList.toggle('hidden', !!tile.gpu && !s.gpu);
      d.querySelector('.pc-value').textContent = tile.value(s);
      d.querySelector('.pc-sub').textContent = tile.sub(s) || '';
      const st = tile.status && tile.status(s), badge = d.querySelector('.pc-status');
      badge.className = 'pc-status ' + (st || 'hidden');
      badge.textContent = st === 'critical' ? '⛔ Too hot' : st === 'warning' ? '⚠ Hot' : '';
      spark(d.querySelector('.pc-spark'), tile);
    }
    cores(s); drive(s); table(s);
    el('pcAge').textContent = `Updated ${ago(s.t)}`;
  }

  async function poll() {
    if (!open) return;
    try {
      const since = samples.length ? samples[samples.length - 1].t : 0;
      const r = await fetch('/api/system?since=' + since);
      if (r.ok) {
        const d = await r.json();
        info = d.info;
        samples = samples.concat(d.samples).slice(-(info.keep || 300));
        render();
      } else {
        // 404: the page is newer than the OARHT running on the PC (it serves this page from disk, its API from memory)
        const why = r.status === 404 ? 'OARHT on the PC is an older version: restart it there (close its window, start OARHT.cmd), then reopen this.'
          : `The PC did not answer (${r.status}).`;
        el('pcEmpty').textContent = why; el('pcEmpty').classList.remove('hidden'); el('pcAge').textContent = '';
      }
    } catch (e) { el('pcEmpty').textContent = 'The PC is not answering.'; el('pcEmpty').classList.remove('hidden'); }
    if (open) timer = setTimeout(poll, 2000);
  }

  function show(on) {
    open = on;
    el('pcDash').classList.toggle('hidden', !on);
    el('pcTip').classList.add('hidden');
    clearTimeout(timer);
    if (on) { if (!el('pcTiles').childElementCount) build(); poll(); }
  }

  function init(role) {
    // on the PC itself the dashboard is Task Manager's job: only other devices get the button
    const remote = role === 'control' || role === 'watch';
    el('pcBtn').classList.toggle('hidden', !remote);
    if (!remote) return;
    el('pcBtn').onclick = () => show(true);
    el('pcX').onclick = () => show(false);
    document.addEventListener('keydown', e => { if (open && e.key === 'Escape') show(false); });
    window.addEventListener('resize', () => { if (open) render(); });
  }

  return { init, show };
})();
window.PcDash = PcDash;
