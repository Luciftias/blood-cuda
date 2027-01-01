/* ==========================================================================
   Blood CUDA v0.1.0 — Interactive Instruments & Verified Data Controller
   Pure Vanilla ES6 · Zero external runtime dependencies
   ========================================================================== */
'use strict';

(() => {
  /* ------------------------------------------------------------------------
     Utility Helpers
     ------------------------------------------------------------------------ */
  const escHtml = (s) =>
    String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  const formatInline = (s) =>
    escHtml(s)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/ -&gt; /g, ' &rarr; ');

  const fmtHex64 = (baseBigInt, offsetNum) => {
    const addr = baseBigInt + BigInt(offsetNum);
    const hex = addr.toString(16).toUpperCase().padStart(16, '0');
    return `0x${hex.slice(0, 8)}_${hex.slice(8)}`;
  };

  /**
   * Lightweight Blood syntax highlighter for static code lines.
   * Tokenizes comments, strings, numbers, keywords, and common types safely.
   */
  const highlightBloodLine = (rawLine) => {
    const trimmed = rawLine.trim();
    if (trimmed.startsWith('//')) {
      return `<span class="tok-cm">${escHtml(rawLine)}</span>`;
    }
    const tokenRe =
      /(\/\/.*$|c?"(?:[^"\\]|\\.)*"|\b(?:let|mut|defer|move|fn|priv|pub|needs|fails|for|in|if|else|return|catch|fail|match|is|const|namespace)\b|\b(?:Driver|Device|PrimaryCtx|Context|Module|Function|DeviceBuffer|KernelParams|Grid|Block|BlasLib|BlasContext|FftLib|FftPlan|NvrtcLib|NvvmLib|Vec|CStr|Error|f32|f64|u64|u32|u16|u8|i32|str)\b|\b\d+(?:\.\d+)?(?:u64|u32|u16|u8|i32|f32|f64)?\b)/g;

    let out = '';
    let last = 0;
    let m;
    while ((m = tokenRe.exec(rawLine)) !== null) {
      if (m.index > last) {
        out += escHtml(rawLine.slice(last, m.index));
      }
      const tok = m[0];
      if (tok.startsWith('//')) {
        out += `<span class="tok-cm">${escHtml(tok)}</span>`;
      } else if (tok.startsWith('"') || tok.startsWith('c"')) {
        out += `<span class="tok-str">${escHtml(tok)}</span>`;
      } else if (/^\d/.test(tok)) {
        out += `<span class="tok-num">${escHtml(tok)}</span>`;
      } else if (
        /^(let|mut|defer|move|fn|priv|pub|needs|fails|for|in|if|else|return|catch|fail|match|is|const|namespace)$/.test(
          tok
        )
      ) {
        out += `<span class="tok-kw">${escHtml(tok)}</span>`;
      } else {
        out += `<span class="tok-ty">${escHtml(tok)}</span>`;
      }
      last = tokenRe.lastIndex;
    }
    if (last < rawLine.length) {
      out += escHtml(rawLine.slice(last));
    }
    return out || '&nbsp;';
  };

  const renderCodeLines = (container, lines, highlights = {}) => {
    container.innerHTML = lines
      .map((line, idx) => {
        const lineNo = idx + 1;
        const cls = highlights[lineNo] ? ` is-${highlights[lineNo]}` : '';
        return `<div class="code-line${cls}"><span class="line-num">${lineNo}</span><span class="line-text">${highlightBloodLine(
          line
        )}</span></div>`;
      })
      .join('');
  };

  const copyText = async (text, btn, idleLabel = 'Copy') => {
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = 'Copied!';
      btn.classList.add('is-copied');
      setTimeout(() => {
        btn.textContent = idleLabel;
        btn.classList.remove('is-copied');
      }, 1500);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      btn.textContent = 'Copied!';
      btn.classList.add('is-copied');
      setTimeout(() => {
        btn.textContent = idleLabel;
        btn.classList.remove('is-copied');
      }, 1500);
    }
  };

  /* ------------------------------------------------------------------------
     Mobile Navigation Drawer & Scroll Spy
     ------------------------------------------------------------------------ */
  const initNav = () => {
    const toggle = document.getElementById('menu-toggle');
    const drawer = document.getElementById('mobile-drawer');
    if (toggle && drawer) {
      const closeDrawer = () => {
        drawer.classList.remove('is-open');
        toggle.setAttribute('aria-expanded', 'false');
      };
      toggle.addEventListener('click', () => {
        const open = drawer.classList.toggle('is-open');
        toggle.setAttribute('aria-expanded', String(open));
        if (open) {
          const firstLink = drawer.querySelector('a');
          if (firstLink) firstLink.focus();
        }
      });
      const closeOutside = (e) => {
        if (drawer.classList.contains('is-open') && !drawer.contains(e.target) && !toggle.contains(e.target)) {
          closeDrawer();
        }
      };
      document.addEventListener('focusin', closeOutside);
      document.addEventListener('click', closeOutside);
      window.matchMedia('(max-width: 1160px)').addEventListener('change', closeDrawer);
      drawer.querySelectorAll('a').forEach((link) => {
        link.addEventListener('click', closeDrawer);
      });
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && drawer.classList.contains('is-open')) {
          closeDrawer();
          toggle.focus();
        }
      });
    }

    const navLinks = document.querySelectorAll('#desktop-nav a, .mobile-nav-link');
    const sections = document.querySelectorAll('main > section[id]');

    if ('IntersectionObserver' in window && sections.length) {
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              const id = `#${entry.target.id}`;
              navLinks.forEach((a) => {
                a.setAttribute('aria-current', a.getAttribute('href') === id ? 'true' : 'false');
              });
            }
          });
        },
        { rootMargin: '-25% 0px -65% 0px', threshold: 0 }
      );
      sections.forEach((sec) => io.observe(sec));
    }
  };

  // The portrait film includes visible subtitles. A separate English CC track
  // is available on request, and the transcript also works offline.
  const initIntro = () => {
    const dialog = document.getElementById('intro-dialog');
    if (!dialog.showModal) return;

    const watch = document.getElementById('watch-intro');
    const video = dialog.querySelector('video');
    const track = video.querySelector('track');
    const chapters = Array.from(dialog.querySelectorAll('[data-start]'));
    const fallback = dialog.querySelector('.intro-fallback');

    const play = () => {
      // If automatic playback is blocked, the native play control remains available.
      video.play().catch(() => {
        if (video.error) fallback.hidden = false;
      });
    };

    watch.addEventListener('click', (e) => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      dialog.showModal();
      if (!video.src || video.error) {
        fallback.hidden = true;
        video.src = watch.href;
        // Browsers treat file:// caption files as an opaque cross-origin resource.
        if (location.protocol !== 'file:') track.src = track.dataset.src;
      }
      play();
    });
    video.addEventListener('error', () => {
      fallback.hidden = false;
    });
    chapters.forEach((button) => {
      button.addEventListener('click', () => {
        video.currentTime = Number(button.dataset.start);
        play();
      });
    });
    video.addEventListener('timeupdate', () => {
      const active = chapters.findLast((button) => Number(button.dataset.start) <= video.currentTime);
      for (const button of chapters) {
        if (button === active) button.setAttribute('aria-current', 'time');
        else button.removeAttribute('aria-current');
      }
    });
    dialog.querySelector('.intro-close').addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) dialog.close();
    });
    dialog.addEventListener('close', () => {
      video.pause();
      watch.focus({ preventScroll: true });
    });
  };

  /* ------------------------------------------------------------------------
     LAB 1: KernelParams 4,096-Byte Pinned-Host Arena Simulator (ADR 0008)
     ------------------------------------------------------------------------ */
  const initArenaLab = () => {
    const ARENA_CAP = 4096;
    const PTR_TABLE_BYTES = 512;
    const MAX_ARGS = 64;
    const BASE_ADDR = 0x0000020410000000n;

    const TYPE_SPECS = {
      DevicePtr: { size: 8, align: 8, method: 'push_device_ptr' },
      u64: { size: 8, align: 8, method: 'push_u64' },
      f64: { size: 8, align: 8, method: 'push_f64' },
      u32: { size: 4, align: 4, method: 'push_u32' },
      i32: { size: 4, align: 4, method: 'push_i32' },
      f32: { size: 4, align: 4, method: 'push_f32' },
      u16: { size: 2, align: 2, method: 'push_u16' },
      u8: { size: 1, align: 1, method: 'push_u8' },
    };

    let entries = [];
    let cursor = PTR_TABLE_BYTES;
    let activeIdx = -1;

    const ptrGrid = document.getElementById('arena-ptr-grid');
    const payloadWrap = document.getElementById('arena-payload-wrap');
    const calcLive = document.getElementById('arena-calc-live');
    const capStats = document.getElementById('arena-capacity-stats');
    const segDir = document.getElementById('cap-seg-dir');
    const segVal = document.getElementById('cap-seg-val');
    const segPad = document.getElementById('cap-seg-pad');
    const errToast = document.getElementById('arena-error-toast');

    const inspSlot = document.getElementById('insp-slot');
    const inspType = document.getElementById('insp-type');
    const inspSize = document.getElementById('insp-size');
    const inspPad = document.getElementById('insp-pad');
    const inspOffset = document.getElementById('insp-offset');
    const inspAddr = document.getElementById('insp-addr');

    const pushBtns = Array.from(document.querySelectorAll('[data-push]'));
    const presetSumBtn = document.getElementById('preset-sum');
    const presetMixedBtn = document.getElementById('preset-mixed');
    const presetClearBtn = document.getElementById('preset-clear');

    const showToast = (msg) => {
      if (!msg) {
        errToast.classList.add('is-hidden');
        errToast.textContent = '';
        return;
      }
      errToast.textContent = msg;
      errToast.classList.remove('is-hidden');
    };

    const pushArg = (typeName, customLabel = null) => {
      showToast('');
      const spec = TYPE_SPECS[typeName];
      if (!spec) return false;

      if (entries.length >= MAX_ARGS) {
        showToast(
          'Error.InvalidArgument: pointer directory full (64 / 64 slots occupied in [B+0x000 .. B+0x200)).'
        );
        return false;
      }

      const uBefore = cursor;
      const offset = Math.floor((uBefore + spec.align - 1) / spec.align) * spec.align;
      const pad = offset - uBefore;
      if (offset > ARENA_CAP || spec.size > ARENA_CAP - offset) {
        showToast(
          `Error.InvalidArgument: arena exhausted (offset ${offset} + ${spec.size} B exceeds 4,096 B capacity).`
        );
        return false;
      }

      const slotIndex = entries.length;
      const entry = {
        k: slotIndex,
        type: typeName,
        label: customLabel || `arg${slotIndex}`,
        size: spec.size,
        align: spec.align,
        method: spec.method,
        uBefore,
        pad,
        offset,
        uAfter: offset + spec.size,
      };

      entries.push(entry);
      cursor = entry.uAfter;
      activeIdx = slotIndex;
      return true;
    };

    const updateInspector = (idx) => {
      const e = entries[idx];
      if (!e) {
        inspSlot.textContent = 'Empty';
        inspType.textContent = '—';
        inspSize.textContent = '—';
        inspPad.textContent = '0 B';
        inspOffset.textContent = '+512 B (0x200)';
        inspAddr.textContent = fmtHex64(BASE_ADDR, PTR_TABLE_BYTES);
        calcLive.innerHTML =
          'Arena cleared. Next push begins at <strong>u<sub>0</sub> = 512 B (0x200)</strong> immediately after the 64-slot <code>void**</code> pointer table.';
        return;
      }

      inspSlot.textContent = `Ptr[${e.k}] (${e.label})`;
      inspType.textContent = `${e.type} (${e.method})`;
      inspSize.textContent = `${e.size} B / align ${e.align}`;
      inspPad.textContent = e.pad > 0 ? `+${e.pad} B padding` : '0 B (aligned)';
      inspPad.style.color = e.pad > 0 ? 'var(--amber-soft)' : 'var(--cuda-bright)';
      inspOffset.textContent = `+${e.offset} B (0x${e.offset.toString(16).toUpperCase()})`;
      inspAddr.textContent = fmtHex64(BASE_ADDR, e.offset);

      const padNote =
        e.pad > 0
          ? `<span style="color: var(--amber-soft); font-weight: 700;">+${e.pad} B alignment padding</span> inserted`
          : `<span style="color: var(--cuda-bright);">0 B padding</span>`;

      calcLive.innerHTML =
        `Slot <strong>k=${e.k}</strong> (<code>${e.label}: ${e.type}</code>): ` +
        `<code>&lfloor;(${e.uBefore} + ${e.align} &minus; 1) / ${e.align}&rfloor; &middot; ${e.align} = ${e.offset} B</code> ` +
        `(${padNote}) &rarr; <code>mem[B+${e.k * 8}] = ${fmtHex64(BASE_ADDR, e.offset)}</code> &rarr; <code>u<sub>${
          e.k + 1
        }</sub> = ${e.uAfter} B</code>`;
    };

    const setHighlight = (idx) => {
      activeIdx = idx;
      ptrGrid.querySelectorAll('.ptr-slot').forEach((el) => {
        el.classList.toggle('is-highlighted', Number(el.dataset.idx) === idx);
      });
      payloadWrap.querySelectorAll('.payload-block').forEach((el) => {
        el.classList.toggle('is-highlighted', Number(el.dataset.idx) === idx);
      });
      updateInspector(idx);
    };

    const renderArena = () => {
      // 1. Pointer Directory
      if (entries.length === 0) {
        ptrGrid.innerHTML = '<div class="empty-state-msg">No pointers written &middot; 64 free 8-byte slots</div>';
      } else {
        const itemsHtml = entries
          .map(
            (e) =>
              `<button class="ptr-slot${e.k === activeIdx ? ' is-highlighted' : ''}" type="button" data-idx="${e.k}">` +
              `<span class="ptr-slot-idx">Ptr[${e.k}]</span>` +
              `<span class="ptr-slot-target">B + ${e.offset} (0x${e.offset.toString(16).toUpperCase()})</span>` +
              `</button>`
          )
          .join('');
        const remaining = MAX_ARGS - entries.length;
        const tailHtml =
          remaining > 0
            ? `<div class="ptr-slot-empty">..[${entries.length}..63] (${remaining} free)</div>`
            : '';
        ptrGrid.innerHTML = itemsHtml + tailHtml;
      }

      // 2. Payload Region
      const payloadUsed = cursor - PTR_TABLE_BYTES;
      const totalPad = entries.reduce((acc, e) => acc + e.pad, 0);
      const totalVal = entries.reduce((acc, e) => acc + e.size, 0);
      const freeTail = ARENA_CAP - cursor;

      if (entries.length === 0) {
        payloadWrap.innerHTML =
          '<div class="empty-state-msg">Payload free: 3,584 B available [B+0x200 .. B+0x1000)</div>';
      } else {
        const blocks = [];
        entries.forEach((e) => {
          if (e.pad > 0) {
            blocks.push(
              `<div class="payload-pad" title="Alignment padding before ${e.label}: ${e.pad} bytes">` +
                `<span>PAD</span><span>+${e.pad} B</span></div>`
            );
          }
          const flexGrow = Math.max(1, Math.min(3, e.size / 2));
          blocks.push(
            `<button class="payload-block${e.k === activeIdx ? ' is-highlighted' : ''}" type="button" data-idx="${
              e.k
            }" style="flex-grow: ${flexGrow};">` +
              `<span class="payload-block-name">${escHtml(e.label)}: ${e.type}</span>` +
              `<span class="payload-block-off">${e.size} B @ +${e.offset}</span>` +
              `</button>`
          );
        });
        blocks.push(
          `<div class="payload-tail">Free Tail: ${freeTail.toLocaleString()} B</div>`
        );
        payloadWrap.innerHTML = blocks.join('');
      }

      // Bind cross-highlight hover & click
      ptrGrid.querySelectorAll('.ptr-slot').forEach((el) => {
        const idx = Number(el.dataset.idx);
        el.addEventListener('mouseenter', () => setHighlight(idx));
        el.addEventListener('focus', () => setHighlight(idx));
        el.addEventListener('click', () => setHighlight(idx));
      });
      payloadWrap.querySelectorAll('.payload-block').forEach((el) => {
        const idx = Number(el.dataset.idx);
        el.addEventListener('mouseenter', () => setHighlight(idx));
        el.addEventListener('focus', () => setHighlight(idx));
        el.addEventListener('click', () => setHighlight(idx));
      });

      // 3. Capacity Telemetry
      capStats.innerHTML =
        `<span>args: <strong>${entries.length} / ${MAX_ARGS}</strong></span>` +
        `<span>payload used: <strong>${payloadUsed.toLocaleString()} / 3,584 B</strong></span>` +
        `<span>padding bytes: <strong style="color: ${
          totalPad > 0 ? 'var(--amber-soft)' : 'var(--cuda-bright)'
        };">${totalPad} B</strong></span>` +
        `<span>total arena: <strong>4,096 B</strong> (<code>cuMemFreeHost</code> on <code>close</code>)</span>`;

      segDir.style.width = `${(PTR_TABLE_BYTES / ARENA_CAP) * 100}%`;
      segVal.style.width = `${(totalVal / ARENA_CAP) * 100}%`;
      segPad.style.width = `${(totalPad / ARENA_CAP) * 100}%`;

      // Disable push buttons when full
      pushBtns.forEach((btn) => {
        const spec = TYPE_SPECS[btn.dataset.push];
        const nextOff = Math.floor((cursor + spec.align - 1) / spec.align) * spec.align;
        btn.disabled = entries.length >= MAX_ARGS || nextOff + spec.size > ARENA_CAP;
      });

      updateInspector(activeIdx);
    };

    const setActivePreset = (activeBtn) => {
      [presetSumBtn, presetMixedBtn, presetClearBtn].forEach((b) => {
        b.classList.remove('is-cuda', 'is-active');
      });
      if (activeBtn) {
        activeBtn.classList.add('is-cuda', 'is-active');
      }
    };

    const loadSumPreset = () => {
      entries = [];
      cursor = PTR_TABLE_BYTES;
      activeIdx = -1;
      pushArg('DevicePtr', 'bx');
      pushArg('DevicePtr', 'by');
      pushArg('DevicePtr', 'bo');
      pushArg('u32', 'n');
      setActivePreset(presetSumBtn);
      renderArena();
    };

    const loadMixedPreset = () => {
      entries = [];
      cursor = PTR_TABLE_BYTES;
      activeIdx = -1;
      pushArg('u8', 'flags');
      pushArg('f64', 'alpha');
      pushArg('u16', 'stride');
      pushArg('u32', 'count');
      setActivePreset(presetMixedBtn);
      renderArena();
    };

    const clearArena = () => {
      entries = [];
      cursor = PTR_TABLE_BYTES;
      activeIdx = -1;
      showToast('');
      setActivePreset(presetClearBtn);
      renderArena();
    };

    pushBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        setActivePreset(null);
        if (pushArg(btn.dataset.push)) {
          renderArena();
        }
      });
    });

    presetSumBtn.addEventListener('click', loadSumPreset);
    presetMixedBtn.addEventListener('click', loadMixedPreset);
    presetClearBtn.addEventListener('click', clearArena);

    // Mode Toggle (Interactive vs Reference SVG)
    const btnSim = document.getElementById('arena-mode-sim');
    const btnSvg = document.getElementById('arena-mode-svg');
    const viewSim = document.getElementById('arena-sim-view');
    const viewSvg = document.getElementById('arena-svg-view');

    btnSim.addEventListener('click', () => {
      btnSim.classList.add('is-active');
      btnSim.setAttribute('aria-selected', 'true');
      btnSvg.classList.remove('is-active');
      btnSvg.setAttribute('aria-selected', 'false');
      viewSim.classList.remove('is-hidden');
      viewSvg.classList.add('is-hidden');
    });

    btnSvg.addEventListener('click', () => {
      btnSvg.classList.add('is-active');
      btnSvg.setAttribute('aria-selected', 'true');
      btnSim.classList.remove('is-active');
      btnSim.setAttribute('aria-selected', 'false');
      viewSvg.classList.remove('is-hidden');
      viewSim.classList.add('is-hidden');
    });

    // Pre-load sum_sm61 immediately on page load
    loadSumPreset();
  };

  /* ------------------------------------------------------------------------
     LAB 2: Compile-Time Linear Resource Ownership Checker (ADR 0002)
     ------------------------------------------------------------------------ */
  const initLinearLab = () => {
    const SCENARIOS = {
      valid: {
        filename: 'launch_valid.blood',
        tag: 'ALL PATHS VERIFIED',
        tagColor: 'var(--cuda-bright)',
        status: 'EXIT 0',
        ok: true,
        visited: ['S0', 'S1', 'S2', 'S3'],
        halt: null,
        caption:
          'Every linear handle transitions S0 -> S1 -> S2 (borrowed ptr) -> S3 (consumed via `defer move`) on both normal return and early `?` error unwinding.',
        lines: [
          'priv fn add_buffers(d: Driver, xs: [f32], ys: [f32])',
          '    -> Vec<f32> needs { std.Unsafe, cuda.sys.CuCall } fails { Error } {',
          '    let n = xs.len()',
          '    let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '    defer cuda.memory.DeviceBuffer.free(d, move bx)?',
          '    let bo = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '    defer cuda.memory.DeviceBuffer.free(d, move bo)?',
          '',
          '    // Borrow Copy views (Gamma) without moving owning handles (Delta)',
          '    cuda.memory.copy_htod_f32(d, bx.ptr(), xs)?',
          '    cuda.context.Context.synchronize(d)?',
          '    let out: Vec<f32> = Vec.filled(n, 0.0f32)',
          '    cuda.memory.copy_dtoh_f32(d, bo.ptr(), mut out.items.slice_mut(0u64, n))?',
          '    out  // LIFO defer consumes bo, then bx',
          '}',
        ],
        highlights: { 5: 'ok', 7: 'ok', 10: 'ok', 14: 'ok' },
        terminal:
          `<span class="term-ok">ok: check</span> <span class="term-dim">(launch_valid.blood · 0 errors, 0 warnings)</span>\n\n` +
          `<span class="term-dim">linear flow verified:</span>\n` +
          `  bx : linear DeviceBuffer&lt;f32&gt;  -> consumed line 5 (defer)\n` +
          `  bo : linear DeviceBuffer&lt;f32&gt;  -> consumed line 7 (defer)\n` +
          `  bx.ptr(), bo.ptr() : Copy      -> non-owning views (Gamma)`,
      },
      leak: {
        filename: 'launch_leak.blood',
        tag: 'ERROR: LINEAR_NOT_CONSUMED',
        tagColor: 'var(--crimson-soft)',
        status: 'EXIT 1',
        ok: false,
        visited: ['S0', 'S1', 'S2'],
        halt: 'S1',
        caption:
          'HALT in S1: linear value `bo` remains live in Delta at function exit. Unlike C++ or Rust `mem::forget`, Blood refuses to emit an executable.',
        lines: [
          'priv fn add_buffers(d: Driver, xs: [f32])',
          '    -> Vec<f32> needs { std.Unsafe, cuda.sys.CuCall } fails { Error } {',
          '    let n = xs.len()',
          '    let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '    defer cuda.memory.DeviceBuffer.free(d, move bx)?',
          '    let bo = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '    // BUG: forgot `defer cuda.memory.DeviceBuffer.free(d, move bo)?`',
          '',
          '    cuda.memory.copy_htod_f32(d, bx.ptr(), xs)?',
          '    let out: Vec<f32> = Vec.filled(n, 0.0f32)',
          '    cuda.memory.copy_dtoh_f32(d, bo.ptr(), mut out.items.slice_mut(0u64, n))?',
          '    out',
          '}',
        ],
        highlights: { 6: 'warn', 12: 'error', 13: 'error' },
        terminal:
          `<span class="term-err">[check] error[linear_not_consumed]:</span>\n` +
          `  linear value 'bo' is not consumed before scope exit\n` +
          `  <span class="term-dim">--></span> launch_leak.blood:6:9\n` +
          `   <span class="term-dim">|</span>\n` +
          ` 6 <span class="term-dim">|</span>     let bo = DeviceBuffer.zeroed&lt;f32&gt;(d, n)?\n` +
          `   <span class="term-dim">|</span>         <span class="term-err">^^ linear handle introduced here</span>\n` +
          `13 <span class="term-dim">|</span> }\n` +
          `   <span class="term-dim">|</span> <span class="term-err">^ scope exits while 'bo' is live in Delta</span>\n\n` +
          `<span class="term-hint">help:</span> add defer DeviceBuffer.free(d, move bo)? on line 7.`,
      },
      double_free: {
        filename: 'launch_double_free.blood',
        tag: 'ERROR: USE_AFTER_MOVE',
        tagColor: 'var(--crimson-soft)',
        status: 'EXIT 1',
        ok: false,
        visited: ['S0', 'S1', 'S3'],
        halt: 'S3',
        caption:
          'HALT in S3: `bx` was already removed from Delta by `move bx` at line 9. Attempting a second `free(d, move bx)` is caught statically before touching VRAM.',
        lines: [
          'priv fn cleanup_twice(d: Driver, n: u64)',
          '    needs { std.Unsafe, cuda.sys.CuCall } fails { Error } {',
          '    let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '',
          '    // Copyable view is fine while bx is still live in S1',
          '    let ptr = bx.ptr()',
          '    let _ = ptr',
          '',
          '    cuda.memory.DeviceBuffer.free(d, move bx)?',
          '    // BUG: attempting to free the same linear GPU allocation again',
          '    cuda.memory.DeviceBuffer.free(d, move bx)?',
          '}',
        ],
        highlights: { 9: 'warn', 11: 'error' },
        terminal:
          `<span class="term-err">[check] error[use_after_move]:</span>\n` +
          `  linear value 'bx' was already moved at line 9\n` +
          `  <span class="term-dim">--></span> launch_double_free.blood:11:30\n` +
          `   <span class="term-dim">|</span>\n` +
          ` 9 <span class="term-dim">|</span>     DeviceBuffer.free(d, move bx)?\n` +
          `   <span class="term-dim">|</span>                          <span class="term-dim">------- moved into free()</span>\n` +
          `11 <span class="term-dim">|</span>     DeviceBuffer.free(d, move bx)?\n` +
          `   <span class="term-dim">|</span>                               <span class="term-err">^^ use of moved 'bx'</span>\n\n` +
          `<span class="term-hint">help:</span> remove duplicate free; use defer to consume once.`,
      },
      early_q: {
        filename: 'launch_early_question.blood',
        tag: 'ERROR: EARLY ? BEFORE DEFER',
        tagColor: 'var(--crimson-soft)',
        status: 'EXIT 1',
        ok: false,
        visited: ['S0', 'S1'],
        halt: 'S1',
        caption:
          'HALT in S1: real Blood pitfall documented in `docs/milestones.md`! If `by` fails at line 6 (`?`), execution exits before line 8 registers `defer free(d, move bx)`.',
        lines: [
          'priv fn alloc_pair_bad(d: Driver, n: u64)',
          '    needs { std.Unsafe, cuda.sys.CuCall } fails { Error } {',
          '    let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '',
          '    // BUG: `?` on `by` can return early BEFORE `bx` has a `defer`!',
          '    let by = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          '',
          '    defer cuda.memory.DeviceBuffer.free(d, move bx)?',
          '    defer cuda.memory.DeviceBuffer.free(d, move by)?',
          '    cuda.context.Context.synchronize(d)?',
          '}',
        ],
        highlights: { 3: 'warn', 6: 'error', 8: 'warn' },
        terminal:
          `<span class="term-err">[check] error[linear_not_consumed]:</span>\n` +
          `  '?' at line 6 exits before 'bx' is paired with defer\n` +
          `  <span class="term-dim">--></span> launch_early_question.blood:6:44\n` +
          `   <span class="term-dim">|</span>\n` +
          ` 3 <span class="term-dim">|</span>     let bx = DeviceBuffer.zeroed&lt;f32&gt;(d, n)?\n` +
          `   <span class="term-dim">|</span>         <span class="term-dim">-- linear handle active on error edge</span>\n` +
          ` 6 <span class="term-dim">|</span>     let by = DeviceBuffer.zeroed&lt;f32&gt;(d, n)?\n` +
          `   <span class="term-dim">|</span>                                            <span class="term-err">^ leaks 'bx'</span>\n\n` +
          `<span class="term-hint">help:</span> pair each alloc with defer on the very next line.`,
      },
    };

    const tabs = Array.from(document.querySelectorAll('[data-scenario]'));
    const filenameEl = document.getElementById('linear-filename');
    const fileTagEl = document.getElementById('linear-file-tag');
    const codeLinesEl = document.getElementById('linear-code-lines');
    const termStatusEl = document.getElementById('linear-term-status');
    const termOutEl = document.getElementById('linear-term-output');
    const captionEl = document.getElementById('automaton-caption');
    const stateNodes = Array.from(document.querySelectorAll('#automaton-states .state-node'));

    const selectScenario = (key) => {
      const sc = SCENARIOS[key];
      if (!sc) return;

      tabs.forEach((btn) => {
        const active = btn.dataset.scenario === key;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', String(active));
      });

      filenameEl.textContent = sc.filename;
      fileTagEl.textContent = sc.tag;
      fileTagEl.style.color = sc.tagColor;
      renderCodeLines(codeLinesEl, sc.lines, sc.highlights);

      termStatusEl.textContent = sc.status;
      termStatusEl.className = `terminal-status ${sc.ok ? 'ok' : 'err'}`;
      termOutEl.innerHTML = sc.terminal;
      captionEl.innerHTML = formatInline(sc.caption);

      stateNodes.forEach((node) => {
        const sid = node.dataset.state;
        node.classList.remove('is-visited', 'is-halt');
        if (sc.halt === sid) {
          node.classList.add('is-halt');
        } else if (sc.visited.includes(sid)) {
          node.classList.add('is-visited');
        }
      });
    };

    tabs.forEach((btn) => {
      btn.addEventListener('click', () => selectScenario(btn.dataset.scenario));
    });

    selectScenario('valid');
  };

  /* ------------------------------------------------------------------------
     Architecture 4-Layer Stack Inspector
     ------------------------------------------------------------------------ */
  const initArchExplorer = () => {
    const LAYERS = {
      '3': {
        kicker: 'Layer 3 · Application & Test Composition Root',
        title: 'Explicit Effect Provisioning (`provide { ... }`)',
        desc: 'Executable entry points (`examples/*`, live GPU test harnesses) are the ONLY place in the dependency graph where `allow_ffi: true` and host OS capabilities are wired into the runtime context.',
        kvs: [
          { label: 'Capabilities', val: 'std.sys.Stdio, std.sys.Env, allow_ffi: true' },
          { label: 'Provided Services', val: 'std.Unsafe, *.WinKernel, *Call' },
          { label: 'Runnable Apps', val: '6 examples (635 LOC) + 61 tests' },
          { label: 'Graceful Degradation', val: 'DriverUnavailable -> clean SKIP / message' },
        ],
        bullets: [
          '<strong>Zero hidden ambient authority:</strong> Callers visibly see which FFI services a binary grants inside its top-level <code>provide</code> block.',
          '<strong>No global mutable singletons:</strong> The opened linear <code>Driver</code> or <code>*Lib</code> handle is passed explicitly to every GPU operation and closed via <code>defer</code>.',
          '<strong>Offline checkable:</strong> <code>blood check</code> and <code>blood lint</code> verify all 6 examples and 7 libraries with zero NVIDIA hardware present.',
        ],
      },
      '2': {
        kicker: 'Layer 2 · Checked Public Library Packages',
        title: '7 Zero-Capability Libraries (`caps: []`)',
        desc: 'All seven public packages (`cuda`, `cuda.runtime`, `cuda.blas`, `cuda.fft`, `cuda.nvrtc`, `cuda.nvvm`, `cuda.ptx`) enforce handle validation, subtraction-ordered bounds checks, and linear ownership before crossing into FFI.',
        kvs: [
          { label: 'Package Policy', val: 'caps: [] (no FS, net, or subprocess)' },
          { label: 'Handle Model', val: 'linear struct + Copy view refs' },
          { label: 'Error Surface', val: 'fails { Error } preserving raw codes' },
          { label: 'Pure Traits', val: 'DeviceCopy & BlasDatatype (no needs)' },
        ],
        bullets: [
          '<strong>Overflow-proof slice checks:</strong> Every copy verifies <code>offset &le; len &amp;&amp; count &le; len - offset &amp;&amp; count &le; u64::MAX / sizeof(T)</code> before calling native code.',
          '<strong>Zero <code>std.Unsafe</code> leakage:</strong> Scalar out-params use <code>mut x: T</code> directly on ops; <code>std.Unsafe</code> is confined to C strings, <code>KernelParams</code>, and <code>from_raw</code>.',
          '<strong>Pure Blood package:</strong> <code>cuda.ptx</code> (1,566 LOC, 15 tests) requires zero DLLs and zero FFI.',
        ],
      },
      '1': {
        kicker: 'Layer 1 · Sealed *.sys FFI Boundary',
        title: 'Private `@indirect` Ops & Exact Export Resolution',
        desc: 'Raw FFI lives strictly inside package-private `*.sys` modules. Startup calls `LoadLibraryExA(dll, 0, 0x1000)` and resolves every exact versioned export (`cuMemAlloc_v2`, `cuCtxCreate_v4`) via `GetProcAddress`.',
        kvs: [
          { label: 'Resolved Symbols', val: '208 total (131 nvcuda + 77 compute)' },
          { label: 'Loader Flags', val: 'LOAD_LIBRARY_SEARCH_DEFAULT_DIRS (0x1000)' },
          { label: 'ABI Verification', val: '@repr(C) structs matched to cuda.h 13.x' },
          { label: 'Failure Atomicity', val: 'Missing symbol -> FreeLibrary + fail' },
        ],
        bullets: [
          '<strong>Exact <code>ffi.symbols</code> allowlist:</strong> Each package manifest enumerates the exact native <code>kernel32</code> symbols it may import — nothing undeclared.',
          '<strong>Exceeds <code>cust</code> baseline:</strong> <code>cuda.sys</code> resolves <strong>131 <code>cu*</code> exports</strong> (155 typed ops), covering 114.9% of upstream <code>rust-cuda</code> <code>cust</code> (114 symbols).',
          '<strong>No C compiler or bindgen:</strong> Zero <code>.c</code> files, zero <code>cuda.lib</code>, zero build scripts.',
        ],
      },
      '0': {
        kicker: 'Layer 0 · NVIDIA User-Mode DLLs & Pascal Silicon',
        title: 'CUDA 13.0 Driver + CUDA 12.9 Wheels on GTX 1060',
        desc: 'Blood CUDA invokes NVIDIA user-mode libraries directly without touching kernel-mode WDDM internals or PCIe BARs. Tested live on Windows 10 x86-64 with an NVIDIA GeForce GTX 1060 6 GB (`sm_61`, 10 SMs).',
        kvs: [
          { label: 'Driver DLL', val: 'nvcuda.dll (Driver 582.66 · 717 cu*)' },
          { label: 'Compute DLLs', val: 'cudart64_12, cublas64_12, cufft64_11, nvrtc, nvvm' },
          { label: 'Silicon Baseline', val: 'GeForce GTX 1060 6 GB (Pascal sm_61)' },
          { label: 'Live Test Status', val: '61 / 61 passing · 0 skipped on GPU' },
        ],
        bullets: [
          '<strong>Hybrid baseline (ADR 0007):</strong> Keeps full CUDA 13.0 driver API coverage while loading CUDA 12.9 compute wheels so <code>sm_61</code> Pascal hardware executes live.',
          '<strong>Real callbacks &amp; VMM:</strong> Live-tested <code>@c_fn</code> stream callbacks (<code>cuStreamAddCallback</code>) and 2 MiB WDDM D3DKMT shareable VMM page mappings.',
          '<strong>No NVIDIA binary redistribution:</strong> Users supply their own NVIDIA display driver and official CUDA 12.9 wheels.',
        ],
      },
    };

    const layerBtns = Array.from(document.querySelectorAll('.layer-btn[data-layer]'));
    const panel = document.getElementById('layer-detail-panel');

    const renderLayer = (id) => {
      const data = LAYERS[id];
      if (!data) return;

      layerBtns.forEach((btn) => {
        const active = btn.dataset.layer === id;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', String(active));
      });

      panel.innerHTML =
        `<div>` +
        `<div class="layer-detail-kicker">${formatInline(data.kicker)}</div>` +
        `<h3 class="layer-detail-title">${formatInline(data.title)}</h3>` +
        `<p class="layer-detail-desc">${formatInline(data.desc)}</p>` +
        `</div>` +
        `<div class="layer-kv-grid">` +
        data.kvs
          .map(
            (kv) =>
              `<div class="layer-kv"><div class="layer-kv-label">${escHtml(
                kv.label
              )}</div><div class="layer-kv-val">${formatInline(kv.val)}</div></div>`
          )
          .join('') +
        `</div>` +
        `<ul class="layer-bullets">${data.bullets.map((b) => `<li>${b}</li>`).join('')}</ul>`;
    };

    layerBtns.forEach((btn) => {
      btn.addEventListener('click', () => renderLayer(btn.dataset.layer));
    });

    renderLayer('3');
  };

  /* ------------------------------------------------------------------------
     LAB 3A: Interactive SIMT Grid & Warp Calculator
     ------------------------------------------------------------------------ */
  const initSimtCalculator = () => {
    let N = 1000;
    let Dx = 256;

    const slider = document.getElementById('simt-n-slider');
    const numInput = document.getElementById('simt-n-input');
    const nDisp = document.getElementById('simt-n-display');
    const dxDisp = document.getElementById('simt-dx-display');

    const gxEl = document.getElementById('simt-gx');
    const warpsEl = document.getElementById('simt-warps');
    const totalEl = document.getElementById('simt-total');
    const tailEl = document.getElementById('simt-tail');

    const warpTitle = document.getElementById('warp-vis-title');
    const warpRows = document.getElementById('warp-rows');
    const warpFoot = document.getElementById('warp-vis-foot');

    const presetBtns = Array.from(document.querySelectorAll('[data-simt-n]'));
    const dxBtns = Array.from(document.querySelectorAll('[data-simt-dx]'));

    const update = () => {
      N = Math.max(1, Math.min(65536, Math.floor(Number(N) || 1)));
      const Gx = Math.ceil(N / Dx);
      const warpsPerBlock = Math.ceil(Dx / 32);
      const totalThreads = Gx * Dx;
      const tailMasked = totalThreads - N;
      const utilPct = ((N / totalThreads) * 100).toFixed(1);

      slider.value = String(N);
      numInput.value = String(N);
      nDisp.textContent = N.toLocaleString();
      dxDisp.textContent = String(Dx);

      gxEl.textContent = Gx.toLocaleString();
      warpsEl.textContent = String(warpsPerBlock);
      totalEl.textContent = totalThreads.toLocaleString();
      tailEl.textContent = `${tailMasked.toLocaleString()} (${utilPct}% active)`;

      presetBtns.forEach((b) => {
        const active = Number(b.dataset.simtN) === N;
        b.classList.toggle('is-cuda', active);
        b.classList.toggle('is-active', active);
      });
      dxBtns.forEach((b) => {
        const active = Number(b.dataset.simtDx) === Dx;
        b.classList.toggle('is-cuda', active);
        b.classList.toggle('is-active', active);
      });

      // Render warps of the final block b_x = Gx - 1
      const lastBlockIdx = Gx - 1;
      const blockStart = lastBlockIdx * Dx;
      const blockEnd = blockStart + Dx - 1;
      const activeInLastBlock = N - blockStart;

      warpTitle.textContent = `Final Block b_x = ${lastBlockIdx} (global i = ${blockStart.toLocaleString()}..${blockEnd.toLocaleString()})`;

      const rowsHtml = [];
      for (let w = 0; w < warpsPerBlock; w++) {
        const lanes = [];
        for (let lane = 0; lane < 32; lane++) {
          const localTid = w * 32 + lane;
          if (localTid >= Dx) break;
          const globalI = blockStart + localTid;
          const masked = globalI >= N;
          lanes.push(
            `<span class="warp-lane${masked ? ' is-masked' : ''}" title="Warp ${w}, lane ${lane}: i = ${globalI} (${
              masked ? 'masked i >= N' : 'active'
            })"></span>`
          );
        }
        rowsHtml.push(
          `<div class="warp-row"><span class="warp-row-label">Warp ${String(w).padStart(
            2,
            '0'
          )}</span><div class="warp-lanes">${lanes.join('')}</div></div>`
        );
      }
      warpRows.innerHTML = rowsHtml.join('');

      warpFoot.innerHTML =
        `<span>Last block active: <strong style="color: var(--cuda-bright);">${activeInLastBlock} / ${Dx}</strong></span>` +
        `<span>Blood call: <code>Grid.x(${Gx}u32), Block.x(${Dx}u32)</code></span>`;
    };

    slider.addEventListener('input', () => {
      N = Number(slider.value);
      update();
    });
    numInput.addEventListener('input', () => {
      if (numInput.value !== '') {
        N = Number(numInput.value);
        update();
      }
    });
    presetBtns.forEach((b) => {
      b.addEventListener('click', () => {
        N = Number(b.dataset.simtN);
        update();
      });
    });
    dxBtns.forEach((b) => {
      b.addEventListener('click', () => {
        Dx = Number(b.dataset.simtDx);
        update();
      });
    });

    update();
  };

  /* ------------------------------------------------------------------------
     LAB 3B: 6-Example Verified Blood Code Explorer
     ------------------------------------------------------------------------ */
  const initCodeExplorer = () => {
    const EXAMPLES = {
      nvrtc_add: {
        cmd: 'blood run nvrtc_add.main',
        pkgs: 'cuda · cuda.nvrtc',
        url: 'https://github.com/Luciftias/blood-cuda/blob/main/examples/nvrtc_add/main.blood',
        stdout: 'nvrtc_add: NVRTC 12.9 compiled vadd -> PTX, 256 elements -- OK',
        note: 'Runtime CUDA C -> compute_61 PTX -> Driver Launch',
        lines: [
          '// examples/nvrtc_add/main.blood — NVRTC 12.9 CUDA C -> PTX -> GTX 1060 launch',
          'let opts: Vec<std.ffi.CStr> = [c"--gpu-architecture=compute_61"]',
          'let ptx = cuda.nvrtc.NvrtcLib.compile_to_ptx(l, VADD_CU, c"vadd.cu", opts.view_of())?',
          '',
          'let d = cuda.sys.Driver.open()?',
          'defer cuda.sys.Driver.close(move d)',
          'cuda.init(d)?',
          'let dev = cuda.device.Device.get(d, 0u64)?',
          'let pctx = cuda.context.PrimaryCtx.retain(d, dev)?',
          'let pref = cuda.context.PrimaryCtx.context(pctx)',
          'defer cuda.context.PrimaryCtx.release(d, move pctx)?',
          'cuda.context.Context.set_current(d, pref)?',
          '',
          'let m = cuda.module.Module.from_ptx(d, ptx)?',
          'defer cuda.module.Module.unload(d, move m)?',
          'let f = cuda.module.Module.function(d, m, c"vadd")?',
          '',
          'let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, 256u64)?',
          'defer cuda.memory.DeviceBuffer.free(d, move bx)?',
          'let by = cuda.memory.DeviceBuffer.zeroed<f32>(d, 256u64)?',
          'defer cuda.memory.DeviceBuffer.free(d, move by)?',
          'let bo = cuda.memory.DeviceBuffer.zeroed<f32>(d, 256u64)?',
          'defer cuda.memory.DeviceBuffer.free(d, move bo)?',
          'cuda.memory.copy_htod_f32(d, bx.ptr(), xs.view_of())?',
          'cuda.memory.copy_htod_f32(d, by.ptr(), ys.view_of())?',
          '',
          'let params = cuda.function.KernelParams.new(d)?',
          'defer cuda.function.KernelParams.close(d, move params)?',
          'cuda.function.KernelParams.push_device_ptr(mut params, bx.ptr())?',
          'cuda.function.KernelParams.push_device_ptr(mut params, by.ptr())?',
          'cuda.function.KernelParams.push_device_ptr(mut params, bo.ptr())?',
          'cuda.function.KernelParams.push_u32(mut params, 256u32)?',
          '',
          'cuda.function.Function.launch(d, f, cuda.function.Grid.x(2u32),',
          '    cuda.function.Block.x(128u32), 0u32, .None, params)?',
          'cuda.context.Context.synchronize(d)?',
        ],
      },
      add_kernel: {
        cmd: 'blood run add_kernel.main',
        pkgs: 'cuda (nvcuda.dll only)',
        url: 'https://github.com/Luciftias/blood-cuda/blob/main/examples/add_kernel/main.blood',
        stdout: 'add_kernel: 1024 elements, out[i] == x[i] + y[i] -- OK',
        note: 'Smallest end-to-end Driver API + embedded PTX 6.1 kernel',
        lines: [
          '// examples/add_kernel/main.blood — PTX 6.1 sum kernel on nvcuda.dll only',
          'let d = cuda.sys.Driver.open()?',
          'defer cuda.sys.Driver.close(move d)',
          'cuda.init(d)?',
          'let dev = cuda.device.Device.get(d, 0u64)?',
          'let pctx = cuda.context.PrimaryCtx.retain(d, dev)?',
          'let pref = cuda.context.PrimaryCtx.context(pctx)',
          'defer cuda.context.PrimaryCtx.release(d, move pctx)?',
          'cuda.context.Context.set_current(d, pref)?',
          '',
          'let m = cuda.module.Module.from_ptx(d, SUM_PTX)?',
          'defer cuda.module.Module.unload(d, move m)?',
          'let f = cuda.module.Module.function(d, m, c"sum")?',
          '',
          'let n: u64 = 1024u64',
          'let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          'defer cuda.memory.DeviceBuffer.free(d, move bx)?',
          'let by = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          'defer cuda.memory.DeviceBuffer.free(d, move by)?',
          'let bo = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          'defer cuda.memory.DeviceBuffer.free(d, move bo)?',
          '',
          'let params = cuda.function.KernelParams.new(d)?',
          'defer cuda.function.KernelParams.close(d, move params)?',
          'cuda.function.KernelParams.push_device_ptr(mut params, bx.ptr())?',
          'cuda.function.KernelParams.push_device_ptr(mut params, by.ptr())?',
          'cuda.function.KernelParams.push_device_ptr(mut params, bo.ptr())?',
          'cuda.function.KernelParams.push_u32(mut params, n.to_u32())?',
          '',
          'cuda.function.Function.launch(d, f, cuda.function.Grid.x(4u32),',
          '    cuda.function.Block.x(256u32), 0u32, .None, params)?',
          'cuda.context.Context.synchronize(d)?',
        ],
      },
      gemm: {
        cmd: 'blood run gemm.main',
        pkgs: 'cuda · cuda.blas',
        url: 'https://github.com/Luciftias/blood-cuda/blob/main/examples/gemm/main.blood',
        stdout: 'gemm: 64x64 f32 cuBLAS gemm vs CPU reference, max |diff| = 0.0 -- OK',
        note: 'cuBLAS 12.9 generic gemm<f32> dispatched via pure BlasDatatype trait',
        lines: [
          '// examples/gemm/main.blood — 64x64 f32 column-major GEMM vs f64 CPU reference',
          'let n: u64 = 64u64',
          'let nn: u64 = n * n',
          '// column-major exact integer inputs: a[i+j*n] = (5i+3j)%7, b[i+j*n] = (2i+11j)%5',
          'let da = cuda.memory.DeviceBuffer.zeroed<f32>(d, nn)?',
          'defer cuda.memory.DeviceBuffer.free(d, move da)?',
          'let db = cuda.memory.DeviceBuffer.zeroed<f32>(d, nn)?',
          'defer cuda.memory.DeviceBuffer.free(d, move db)?',
          'let dc = cuda.memory.DeviceBuffer.zeroed<f32>(d, nn)?',
          'defer cuda.memory.DeviceBuffer.free(d, move dc)?',
          'cuda.memory.copy_htod_f32(d, da.ptr(), av.view_of())?',
          'cuda.memory.copy_htod_f32(d, db.ptr(), bv.view_of())?',
          '',
          '// Generic cuBLAS call using zero-copy DevicePtr handles from `cuda`',
          'let g = cuda.blas.gemm<f32>(',
          '    l, c, cuda.blas.CUBLAS_OP_N, cuda.blas.CUBLAS_OP_N,',
          '    n, n, n,',
          '    1.0f32, da.ptr(), n, db.ptr(), n,',
          '    0.0f32, dc.ptr(), n,',
          ') catch { e => { let _ = e; return -1.0f64 } }',
          'let _ = g',
          'cuda.context.Context.synchronize(d)?',
          '',
          'let got: Vec<f32> = Vec.filled(nn, 0.0f32)',
          'cuda.memory.copy_dtoh_f32(d, dc.ptr(), mut got.items.slice_mut(0u64, nn))?',
        ],
      },
      fft: {
        cmd: 'blood run fft.main',
        pkgs: 'cuda · cuda.fft',
        url: 'https://github.com/Luciftias/blood-cuda/blob/main/examples/fft/main.blood',
        stdout: 'fft: C2C n=16 f32 vs naive DFT, max |diff| = 9.596490713192907e-7 -- OK',
        note: 'cuFFT 11.4.1 1-D C2C transform verified against host f64 DFT',
        lines: [
          '// examples/fft/main.blood — cuFFT 11.4.1 1-D C2C (N = 16) vs host f64 DFT',
          'let n: u64 = 16u64',
          'let nn: u64 = 2u64 * n   // interleaved (re, im) f32 pairs',
          'let din = cuda.memory.DeviceBuffer.zeroed<f32>(d, nn)?',
          'defer cuda.memory.DeviceBuffer.free(d, move din)?',
          'let dout = cuda.memory.DeviceBuffer.zeroed<f32>(d, nn)?',
          'defer cuda.memory.DeviceBuffer.free(d, move dout)?',
          'cuda.memory.copy_htod_f32(d, din.ptr(), xf.view_of())?',
          '',
          'let p = cuda.fft.FftLib.plan_1d(l, n, cuda.fft.CUFFT_C2C, 1u64) catch {',
          '    e => { let _ = e; return -1.0f64 }',
          '}',
          'defer close_plan(l, move p)',
          '',
          'let ex = cuda.fft.FftPlan.exec(l, p, din.ptr(), dout.ptr(), cuda.fft.CUFFT_FORWARD) catch {',
          '    e => { let _ = e; return -1.0f64 }',
          '}',
          'let _ = ex',
          'cuda.context.Context.synchronize(d)?',
          '',
          'let got: Vec<f32> = Vec.filled(nn, 0.0f32)',
          'cuda.memory.copy_dtoh_f32(d, dout.ptr(), mut got.items.slice_mut(0u64, nn))?',
          'let want: Vec<f64> = naive_dft(xd.view_of(), n)',
        ],
      },
      nvvm_scale: {
        cmd: 'blood run nvvm_scale.main',
        pkgs: 'cuda · cuda.nvvm',
        url: 'https://github.com/Luciftias/blood-cuda/blob/main/examples/nvvm_scale/main.blood',
        stdout: 'nvvm_scale: NVVM 2.0 compiled dscale -> PTX (sm_61), 8 elements -- OK',
        note: 'libNVVM 12.9 compiles NVVM IR 2.0 -> PTX (compute_61) -> Driver Launch',
        lines: [
          '// examples/nvvm_scale/main.blood — libNVVM 12.9 IR 2.0 -> PTX -> GTX 1060',
          'let opts: Vec<std.ffi.CStr> = [c"-opt=3", c"-arch=compute_61"]',
          'let ptx = cuda.nvvm.NvvmLib.compile_to_ptx(l, DSCALE_IR, c"dscale.ll", opts.view_of())?',
          '',
          'let m = cuda.module.Module.from_ptx(d, ptx)?',
          'defer cuda.module.Module.unload(d, move m)?',
          'let f = cuda.module.Module.function(d, m, c"dscale")?',
          '',
          'let n: u64 = 8u64',
          'let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          'defer cuda.memory.DeviceBuffer.free(d, move bx)?',
          'let bo = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?',
          'defer cuda.memory.DeviceBuffer.free(d, move bo)?',
          'cuda.memory.copy_htod_f32(d, bx.ptr(), xs.view_of())?',
          '',
          'let params = cuda.function.KernelParams.new(d)?',
          'defer cuda.function.KernelParams.close(d, move params)?',
          'cuda.function.KernelParams.push_device_ptr(mut params, bx.ptr())?',
          'cuda.function.KernelParams.push_device_ptr(mut params, bo.ptr())?',
          'cuda.function.KernelParams.push_u32(mut params, n.to_u32())?',
          '',
          'cuda.function.Function.launch(d, f, cuda.function.Grid.x(1u32),',
          '    cuda.function.Block.x(8u32), 0u32, .None, params)?',
          'cuda.context.Context.synchronize(d)?',
        ],
      },
      ptx_lex: {
        cmd: 'blood run ptx_lex.main',
        pkgs: 'cuda.ptx (pure Blood · 0 DLL · 0 GPU)',
        url: 'https://github.com/Luciftias/blood-cuda/blob/main/examples/ptx_lex/main.blood',
        stdout: 'ptx_lex: 46 tokens, 9 directives, 4 instructions, first kind TokenKind.Directive -- OK',
        note: 'Zero FFI · Runs cleanly on any machine without an NVIDIA GPU',
        lines: [
          '// examples/ptx_lex/main.blood — Pure-Blood PTX tokenizer (zero FFI, no GPU)',
          'pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {',
          '    let bytes: Vec<u8> = std.bytes.of_str(SAMPLE)',
          '    let toks = cuda.ptx.tokenize(bytes.view_of()) catch { e => {',
          '        std.sys.Stdio.write_out("ptx_lex: lex error at byte ${e.at}: ${e.msg}\\n")?',
          '        return',
          '    } }',
          '    let directives: u64 = 0u64',
          '    let instructions: u64 = 0u64',
          '    for t in toks.view_of() {',
          '        match t.kind {',
          '            .Directive => { directives += 1u64 },',
          '            .Instruction => { instructions += 1u64 },',
          '            _ => (),',
          '        }',
          '    }',
          '    std.sys.Stdio.write_out(',
          '        "ptx_lex: ${toks.len()} tokens, ${directives} directives, ${instructions} instructions, first kind ${toks[0].kind} -- OK\\n"',
          '    )?',
          '}',
        ],
      },
    };

    let currentKey = 'nvrtc_add';
    const tabs = Array.from(document.querySelectorAll('.example-tab[data-example]'));
    const cmdEl = document.getElementById('example-cmd');
    const pkgsEl = document.getElementById('example-pkgs');
    const srcLinkEl = document.getElementById('example-source-link');
    const linesEl = document.getElementById('example-code-lines');
    const stdoutEl = document.getElementById('example-stdout');
    const noteEl = document.getElementById('example-note');
    const copyBtn = document.getElementById('copy-example-btn');

    const selectExample = (key) => {
      const ex = EXAMPLES[key];
      if (!ex) return;
      currentKey = key;

      tabs.forEach((b) => {
        const active = b.dataset.example === key;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-selected', String(active));
      });

      cmdEl.textContent = ex.cmd;
      pkgsEl.textContent = ex.pkgs;
      srcLinkEl.href = ex.url;
      stdoutEl.textContent = ex.stdout;
      noteEl.textContent = ex.note;
      renderCodeLines(linesEl, ex.lines);
    };

    tabs.forEach((b) => b.addEventListener('click', () => selectExample(b.dataset.example)));
    copyBtn.addEventListener('click', () => {
      copyText(EXAMPLES[currentKey].lines.join('\n'), copyBtn, 'Copy Code');
    });

    selectExample('nvrtc_add');
  };

  /* ------------------------------------------------------------------------
     Workspace Package Matrix Filter
     ------------------------------------------------------------------------ */
  const initPackagesTable = () => {
    const PACKAGES = [
      {
        name: 'cuda',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'nvcuda.dll (13.0)',
        exports: '131 (155 ops)',
        loc: '4,781',
        tests: '23',
        scope:
          'Upstream cust + cust_raw: devices, primary/legacy contexts, PTX/cubin/fatbin modules, KernelParams arena, streams (+ BatchOps & @c_fn callbacks), events, memory, JIT linker, CUDA Graphs + DOT export, 2D arrays, texture/surface objects, VMM (WIN32_KMT), external mem & semaphores.',
      },
      {
        name: 'cuda.ptx',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'None (pure Blood)',
        exports: '0',
        loc: '1,566',
        tests: '15',
        scope:
          'Upstream ptx: complete PTX lexer + generated keyword tables (30 directives, 120 instructions, 93 options, 26 reserved types); zero FFI. (AST parser not yet ported.)',
      },
      {
        name: 'cuda.blas',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'cublas64_12.dll (12.9)',
        exports: '21',
        loc: '785',
        tests: '6',
        scope:
          'Upstream blastoff: BlasLib/BlasContext, pure BlasDatatype trait (f32/f64), generic gemm<T>, gemm_strided_batched<T>, dot/axpy/nrm2/iamax/scal, StreamRef interop.',
      },
      {
        name: 'cuda.runtime',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'cudart64_12.dll (12.9)',
        exports: '26',
        loc: '697',
        tests: '4',
        scope:
          'Upstream cust_raw (runtime): RuntimeLib, RuntimeBuffer (sync/async malloc, memcpy, memset), RuntimeStream, RuntimeEvent, zero-copy Driver interop via raw().',
      },
      {
        name: 'cuda.fft',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'cufft64_11.dll (11.4.1)',
        exports: '8',
        loc: '473',
        tests: '5',
        scope:
          'New in Blood CUDA: FftLib/FftPlan, 1-D plan_1d & exec (C2C, Z2Z, R2C, C2R), StreamRef interop — verified against host f64 DFT.',
      },
      {
        name: 'cuda.nvvm',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'nvvm64_40_0.dll (12.9)',
        exports: '11',
        loc: '433',
        tests: '4',
        scope:
          'Upstream nvvm: NvvmLib/Program (add_module, verify, compile, ptx, log), one-shot compile_to_ptx — compiles NVVM IR 2.0 -> sm_61 PTX and launches live.',
      },
      {
        name: 'cuda.nvrtc',
        group: 'implemented',
        status: 'Implemented',
        statusClass: 'implemented',
        dll: 'nvrtc64_120_0.dll (12.9)',
        exports: '11',
        loc: '417',
        tests: '4',
        scope:
          'Replaces device Rust crates: runtime CUDA C -> PTX & cubin compilation (with builtins preloading) and structured NvrtcError.CompileFailed { log }.',
      },
      {
        name: 'examples/*',
        group: 'example',
        status: '6 Apps',
        statusClass: 'example',
        dll: 'Uses workspace libs',
        exports: '—',
        loc: '635',
        tests: '6 apps',
        scope:
          'Runnable end-to-end programs covered by blood check & lint: add_kernel, nvrtc_add, gemm, fft, nvvm_scale, and pure-Blood ptx_lex.',
      },
      {
        name: 'cuda.cudnn',
        group: 'roadmap',
        status: 'Planned (M7)',
        statusClass: 'planned',
        dll: 'cudnn64_9.dll',
        exports: '—',
        loc: '—',
        tests: '—',
        scope:
          'Upstream cudnn + cudnn-sys. Constrained on GTX 1060 Pascal: current cuDNN 9.29 requires Compute Capability 7.5+ (Turing+).',
      },
      {
        name: 'cuda.optix',
        group: 'roadmap',
        status: 'Planned (M9)',
        statusClass: 'planned',
        dll: 'nvoptix_7_host.dll',
        exports: '—',
        loc: '—',
        tests: '—',
        scope:
          'Upstream optix + optix-sys: host-side OptiX 7.x / 8.x ray-tracing host bindings (OptiX 7.1/8.1 allow Maxwell+).',
      },
      {
        name: 'cuda.nvptx',
        group: 'roadmap',
        status: 'Deferred',
        statusClass: 'deferred',
        dll: 'Static .lib only',
        exports: '—',
        loc: '—',
        tests: '—',
        scope:
          'Upstream ptx_compiler: no Windows DLL distributed (static libnvptxcompiler_static.lib only); offline PTX -> cubin covered by ptxas 12.9 (ADR 0007).',
      },
    ];

    const tbody = document.getElementById('packages-tbody');
    const countLabel = document.getElementById('pkg-count-label');
    const filterBtns = Array.from(document.querySelectorAll('[data-pkg-filter]'));

    const render = (filter) => {
      const rows = PACKAGES.filter((p) => filter === 'all' || p.group === filter);
      countLabel.textContent =
        filter === 'example'
          ? 'Showing 1 bundle row (6 runnable apps · 635 LOC)'
          : `Showing ${rows.length} of ${PACKAGES.length} entries`;

      tbody.innerHTML = rows
        .map(
          (p) =>
            `<tr>` +
            `<td class="col-dim"><code>${escHtml(p.name)}</code></td>` +
            `<td><span class="status-chip ${p.statusClass}">${escHtml(p.status)}</span></td>` +
            `<td class="mono" style="font-size: 0.79rem; color: var(--ink-secondary); white-space: nowrap;">${escHtml(
              p.dll
            )}</td>` +
            `<td class="num-cell">${escHtml(p.exports)}</td>` +
            `<td class="num-cell">${escHtml(p.loc)}</td>` +
            `<td class="num-cell">${escHtml(p.tests)}</td>` +
            `<td style="color: var(--ink-secondary);">${formatInline(p.scope)}</td>` +
            `</tr>`
        )
        .join('');

      filterBtns.forEach((btn) => {
        btn.classList.toggle('is-active', btn.dataset.pkgFilter === filter);
      });
    };

    filterBtns.forEach((btn) => {
      btn.addEventListener('click', () => render(btn.dataset.pkgFilter));
    });

    render('all');
  };

  /* ------------------------------------------------------------------------
     Milestones Roadmap & Empirical Hardware Findings Accordion
     ------------------------------------------------------------------------ */
  const initRoadmapAndFindings = () => {
    const MILESTONES = [
      { id: 'M0', name: 'Toolchain, Scaffold & Spike', desc: 'Blood v0.0.28 + LLVM 23 linker bootstrap, KernelParams spike, live nvcuda.dll smoke test', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M1', name: 'cuda Core Driver API', desc: 'Device, context, module, function, stream, event, memory, link, error + KernelParams arena', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M3', name: 'cuda.ptx + cuda.nvrtc (MVP)', desc: 'Pure-Blood PTX lexer/tables (15 tests) + NVRTC 12.9 CUDA C -> PTX/cubin live launch', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M2', name: 'cuda Extended Driver Surface', desc: 'CUDA Graphs + DOT, 2D arrays, texture/surface, BatchOps, @c_fn callbacks, VMM KMT, ext sync', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M4', name: 'cuda.runtime', desc: '26 cudart64_12.dll exports, RuntimeBuffer, streams, events, zero-copy Driver interop', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M5', name: 'cuda.blas', desc: '21 cublas64_12.dll exports, pure BlasDatatype trait, generic gemm, batched & Level-1', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M6', name: 'cuda.fft', desc: '8 cufft64_11.dll exports, 1-D C2C / Z2Z / R2C / C2R verified vs host f64 DFT', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M8', name: 'cuda.nvvm', desc: '11 nvvm64_40_0.dll exports, NVVM IR 2.0 -> PTX (compute_61) -> live launch', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M10', name: 'Examples, Parity Matrix & Docs', desc: '6 runnable examples, item-by-item docs/parity.md with test evidence, docs drift pass', status: 'Complete', cls: 'implemented', done: true },
      { id: 'M7', name: 'cuda.cudnn', desc: 'cuDNN 9.x bindings & safe wrapper (CC 7.5+ Pascal gap recorded)', status: 'Next', cls: 'planned', done: false },
      { id: 'M9', name: 'cuda.optix', desc: 'Host-side OptiX 7.x / 8.x bindings (nvoptix_7_host.dll)', status: 'Planned', cls: 'deferred', done: false },
    ];

    const FINDINGS = [
      {
        code: 'CC 7.5+ GAP',
        title: 'cuDNN 9.29 Pascal Hardware Constraint (M7)',
        body: 'Current NVIDIA cuDNN 9.29 requires Compute Capability 7.5+ (Turing or newer). The verified development GPU is an NVIDIA GeForce GTX 1060 6 GB (Pascal sm_61), so live cuDNN kernel execution cannot be verified on this board until Turing+ hardware or an older compatible DLL is targeted.',
      },
      {
        code: 'CUresult = 1',
        title: 'cuMemcpyHtoA_v2 / cuMemcpyAtoH_v2 on WDDM',
        body: '1-D array host copies return CUDA_ERROR_INVALID_VALUE (1) on NVIDIA Windows Driver 582.66 under WDDM. Full 2-D array copies (cuMemcpy2D_v2) succeed reliably and are used and live-tested instead.',
      },
      {
        code: 'CUresult = 801',
        title: '64-Bit Stream Memory Operations Unsupported',
        body: 'write_value64, wait_value64, and 64-bit BatchOps return CUDA_ERROR_NOT_SUPPORTED (801) on driver 582.66 even though CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS reports 1. 32-bit value ops (value32) and GPU memory barriers pass live tests.',
      },
      {
        code: 'PTX TEX',
        title: 'tex.1d.v4.f32.f32 vs tex.1d.v4.f32.s32 Fetch',
        body: 'Float-coordinate 1-D linear texture fetch (tex.1d.v4.f32.f32) returns 0.0 on driver 582.66 / sm_61. Integer texel fetch tex.1d.v4.f32.s32 (matching tex1Dfetch) succeeds and is verified live alongside surface read/write (sust / suld).',
      },
      {
        code: 'CUresult = 101',
        title: 'cuMemPrefetchAsync_v2 Under WDDM',
        body: 'Managed memory prefetching via cuMemPrefetchAsync_v2 returns CUDA_ERROR_INVALID_DEVICE (101) under Windows WDDM; cuMemAdvise_v2 and managed unified buffer transfers succeed and are verified live.',
      },
      {
        code: 'EXT SYNC',
        title: 'External Semaphores & Remaining Unwrapped Sub-APIs',
        body: 'External semaphore failure paths are verified live (OPAQUE_WIN32 NT handle -> 999, KMT -> 1); signal_async / wait_async are compile-checked because no in-process D3D12 fence producer runs in the test harness. Unwrapped sub-APIs (cublasLt, cufftPlanMany, stream capture, cuMemPool*, cuda.ptx AST parser) are tracked transparently in docs/parity.md §8.',
      },
    ];

    const msEl = document.getElementById('milestone-list');
    msEl.innerHTML = MILESTONES.map(
      (m) =>
        `<div class="milestone-row${m.done ? ' is-done' : ''}">` +
        `<span class="milestone-id">${escHtml(m.id)}</span>` +
        `<div><div class="milestone-name">${escHtml(m.name)}</div><div class="milestone-desc">${formatInline(
          m.desc
        )}</div></div>` +
        `<span class="status-chip ${m.cls}">${escHtml(m.status)}</span>` +
        `</div>`
    ).join('');

    const accEl = document.getElementById('findings-accordion');
    accEl.innerHTML = FINDINGS.map(
      (f, idx) =>
        `<div class="finding-item${idx < 3 ? ' is-open' : ''}">` +
        `<button class="finding-trigger" type="button" aria-expanded="${idx < 3 ? 'true' : 'false'}">` +
        `<span class="finding-left"><span class="finding-code">${escHtml(f.code)}</span><span>${escHtml(
          f.title
        )}</span></span>` +
        `<span class="finding-chevron" aria-hidden="true">&#x25B8;</span>` +
        `</button>` +
        `<div class="finding-body">${formatInline(f.body)}</div>` +
        `</div>`
    ).join('');

    const toggleAllBtn = document.getElementById('toggle-all-findings');
    const syncToggleAllLabel = () => {
      if (!toggleAllBtn) return;
      const items = Array.from(accEl.querySelectorAll('.finding-item'));
      const allOpen = items.every((it) => it.classList.contains('is-open'));
      toggleAllBtn.textContent = allOpen ? 'Collapse All' : 'Expand All';
    };

    accEl.querySelectorAll('.finding-trigger').forEach((btn) => {
      btn.addEventListener('click', () => {
        const item = btn.closest('.finding-item');
        const isOpen = item.classList.toggle('is-open');
        btn.setAttribute('aria-expanded', String(isOpen));
        syncToggleAllLabel();
      });
    });

    if (toggleAllBtn) {
      toggleAllBtn.addEventListener('click', () => {
        const items = Array.from(accEl.querySelectorAll('.finding-item'));
        const allOpen = items.every((it) => it.classList.contains('is-open'));
        items.forEach((it) => {
          it.classList.toggle('is-open', !allOpen);
          const trigger = it.querySelector('.finding-trigger');
          if (trigger) trigger.setAttribute('aria-expanded', String(!allOpen));
        });
        syncToggleAllLabel();
      });
      syncToggleAllLabel();
    }
  };

  /* ------------------------------------------------------------------------
     Copy Buttons & Telemetry SVG Lightbox Modal
     ------------------------------------------------------------------------ */
  const initUtilities = () => {
    document.querySelectorAll('[data-copy-target]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        if (target) {
          copyText(target.textContent.trim(), btn, 'Copy');
        }
      });
    });

    const modal = document.getElementById('telemetry-modal');
    const openBtn = document.getElementById('open-telemetry-modal');
    const openHeaderBtn = document.getElementById('open-telemetry-modal-btn');
    const closeBtn = document.getElementById('close-telemetry-modal');

    if (modal && openBtn && closeBtn) {
      let lastOpener = openBtn;
      const openModal = (opener) => {
        lastOpener = opener || openBtn;
        modal.classList.remove('is-hidden');
        document.body.style.overflow = 'hidden';
        closeBtn.focus();
      };
      const closeModal = () => {
        modal.classList.add('is-hidden');
        document.body.style.overflow = '';
        lastOpener.focus();
      };

      openBtn.addEventListener('click', () => openModal(openBtn));
      if (openHeaderBtn) {
        openHeaderBtn.addEventListener('click', () => openModal(openHeaderBtn));
      }

      closeBtn.addEventListener('click', closeModal);
      modal.addEventListener('click', (e) => {
        if (e.target === modal) closeModal();
      });
      document.addEventListener('keydown', (e) => {
        if (modal.classList.contains('is-hidden')) return;
        if (e.key === 'Escape') {
          closeModal();
          return;
        }
        // Focus trap: cycle Tab within the open dialog.
        if (e.key === 'Tab') {
          const focusables = Array.from(
            modal.querySelectorAll(
              'a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])'
            )
          );
          if (!focusables.length) return;
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          const active = document.activeElement;
          if (e.shiftKey && (active === first || !modal.contains(active))) {
            e.preventDefault();
            last.focus();
          } else if (!e.shiftKey && active === last) {
            e.preventDefault();
            first.focus();
          }
        }
      });
    }
  };

  /* ------------------------------------------------------------------------
     Bootstrap All Instruments
     ------------------------------------------------------------------------ */
  document.addEventListener('DOMContentLoaded', () => {
    initNav();
    initIntro();
    initArenaLab();
    initLinearLab();
    initArchExplorer();
    initSimtCalculator();
    initCodeExplorer();
    initPackagesTable();
    initRoadmapAndFindings();
    initUtilities();
  });
})();
