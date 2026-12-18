// src/js/retention.js
// High-retention interactive layer for Ruichis Lab:
// 1. Deterministic Daily 4x4 Mini Sudoku warm-up (solvable in ~60 seconds)
// 2. Live Daily Ritual checklist & streak sync across localStorage
// 3. AI Encyclopedia reading progress tracker (EN/ES synced by canonical ID)
// 4. Daily Curated AI Monograph spotlight picker
// 5. Subtle scroll-reveal observer
// Zero emojis — bespoke SVG icons via window.RuichisIcons.

(function () {
  'use strict';

  const LANG = document.documentElement.lang === 'es' ? 'es' : 'en';
  const IS_EN = LANG === 'en';
  const ic = (name, cls) =>
    window.RuichisIcons && typeof window.RuichisIcons.svg === 'function'
      ? window.RuichisIcons.svg(name, cls || 'rl-icon-xs')
      : '';

  const KEYS = {
    miniDaily: 'ruichis_mini_daily_v1',
    sudokuDaily: 'ruichis_sudoku_daily_history_v1',
    gymStats: 'ruichis_gym_stats',
    iaRead: 'ruichis_ia_read_v1',
    iaLastRead: 'ruichis_ia_last_read_v1'
  };

  function todayKey(d = new Date()) {
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  }

  function safeJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (e) {
      return fallback;
    }
  }

  function saveJson(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch (e) {}
  }

  function seedRng(seedStr) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < seedStr.length; i++) {
      h ^= seedStr.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return () => {
      h += 0x6d2b79f5;
      let t = Math.imul(h ^ (h >>> 15), 1 | h);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function playChime(freq, dur) {
    try {
      if (localStorage.getItem('ruichis_gym_sound') === 'off') return;
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx();
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, ctx.currentTime);
      g.gain.setValueAtTime(0.035, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + dur);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + dur);
    } catch (e) {}
  }

  // =========================================================================
  // 1. DETERMINISTIC DAILY 4x4 MINI SUDOKU (UNIQUE SOLUTION VERIFIED)
  // =========================================================================
  function countSolutions4(grid, limit = 2) {
    let count = 0;
    const g = grid.map((r) => [...r]);

    const ok = (r, c, v) => {
      for (let i = 0; i < 4; i++) {
        if (g[r][i] === v || g[i][c] === v) return false;
      }
      const br = Math.floor(r / 2) * 2;
      const bc = Math.floor(c / 2) * 2;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) {
          if (g[br + dr][bc + dc] === v) return false;
        }
      }
      return true;
    };

    const bt = () => {
      if (count >= limit) return;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          if (g[r][c] === 0) {
            for (let v = 1; v <= 4; v++) {
              if (ok(r, c, v)) {
                g[r][c] = v;
                bt();
                g[r][c] = 0;
              }
            }
            return;
          }
        }
      }
      count++;
    };
    bt();
    return count;
  }

  function buildDailyMiniPuzzle(dateStr) {
    const rng = seedRng(`ruichis-mini4-${dateStr}`);
    const base = [
      [1, 2, 3, 4],
      [3, 4, 1, 2],
      [2, 1, 4, 3],
      [4, 3, 2, 1]
    ];
    // Permute digits 1..4
    const digits = [1, 2, 3, 4];
    for (let i = 3; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [digits[i], digits[j]] = [digits[j], digits[i]];
    }
    let sol = base.map((row) => row.map((v) => digits[v - 1]));

    // Swap rows inside bands and columns inside stacks
    if (rng() > 0.5) [sol[0], sol[1]] = [sol[1], sol[0]];
    if (rng() > 0.5) [sol[2], sol[3]] = [sol[3], sol[2]];
    if (rng() > 0.5) { sol = [sol[2], sol[3], sol[0], sol[1]]; }
    if (rng() > 0.5) sol.forEach((r) => { [r[0], r[1]] = [r[1], r[0]]; });
    if (rng() > 0.5) sol.forEach((r) => { [r[2], r[3]] = [r[3], r[2]]; });
    if (rng() > 0.5) sol.forEach((r) => { [r[0], r[2]] = [r[2], r[0]]; [r[1], r[3]] = [r[3], r[1]]; });

    // Remove cells while keeping a unique solution (aim for 7-8 empty cells = ~8-9 givens)
    const puzzle = sol.map((r) => [...r]);
    const coords = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) coords.push([r, c]);
    }
    for (let i = coords.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [coords[i], coords[j]] = [coords[j], coords[i]];
    }
    let removed = 0;
    for (const [r, c] of coords) {
      if (removed >= 8) break;
      const keep = puzzle[r][c];
      puzzle[r][c] = 0;
      if (countSolutions4(puzzle, 2) !== 1) {
        puzzle[r][c] = keep;
      } else {
        removed++;
      }
    }
    return { solution: sol, initial: puzzle };
  }

  function calcStreakFromList(datesArr) {
    const set = new Set(Array.isArray(datesArr) ? datesArr : []);
    let streak = 0;
    const cursor = new Date();
    if (!set.has(todayKey(cursor))) cursor.setDate(cursor.getDate() - 1);
    while (set.has(todayKey(cursor))) {
      streak++;
      cursor.setDate(cursor.getDate() - 1);
    }
    return streak;
  }

  function initMiniDailySudoku() {
    const gridEl = document.getElementById('mini-sudoku-grid');
    if (!gridEl) return;

    const timerEl = document.getElementById('mini-sudoku-timer');
    const msgEl = document.getElementById('mini-sudoku-msg');
    const doneBox = document.getElementById('mini-sudoku-done');
    const resetBtn = document.getElementById('mini-sudoku-reset');
    const dateLabel = document.getElementById('ritual-today-date');

    const tKey = todayKey();
    if (dateLabel) dateLabel.textContent = tKey;

    const { solution, initial } = buildDailyMiniPuzzle(tKey);
    let board = initial.map((r) => [...r]);
    let selected = null;
    let seconds = 0;
    let timerId = null;
    let started = false;
    let solved = false;

    const formatTime = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;

    const setMsg = (txt, cls) => {
      if (!msgEl) return;
      msgEl.textContent = txt;
      msgEl.className = `mini-sudoku-msg${cls ? ' ' + cls : ''}`;
    };

    const startTimer = () => {
      if (started || solved) return;
      started = true;
      timerId = setInterval(() => {
        seconds++;
        if (timerEl) timerEl.textContent = formatTime(seconds);
      }, 1000);
    };

    const render = () => {
      gridEl.innerHTML = '';
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'mini-cell';
          const isGiven = initial[r][c] !== 0;
          const val = board[r][c];
          if (isGiven) btn.classList.add('is-given');
          else if (val !== 0) {
            btn.classList.add('is-user');
            if (val !== solution[r][c]) btn.classList.add('is-error');
          }
          if (selected && selected.r === r && selected.c === c) {
            btn.classList.add('is-selected');
          }
          btn.textContent = val === 0 ? '' : String(val);
          btn.setAttribute('aria-label', `${IS_EN ? 'Row' : 'Fila'} ${r + 1}, ${IS_EN ? 'Column' : 'Columna'} ${c + 1}`);
          btn.addEventListener('click', () => {
            if (solved) return;
            selected = { r, c };
            render();
          });
          gridEl.appendChild(btn);
        }
      }
    };

    const selectFirstEmpty = () => {
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          if (board[r][c] === 0) {
            selected = { r, c };
            return;
          }
        }
      }
    };

    const checkWin = () => {
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          if (board[r][c] !== solution[r][c]) return false;
        }
      }
      return true;
    };

    const placeDigit = (num) => {
      if (solved) return;
      if (!selected) selectFirstEmpty();
      if (!selected) return;
      const { r, c } = selected;
      if (initial[r][c] !== 0) {
        setMsg(IS_EN ? 'Choose an empty cell.' : 'Elige una celda vacía.', '');
        return;
      }
      startTimer();
      board[r][c] = num;
      if (num === 0) {
        setMsg('', '');
      } else if (num !== solution[r][c]) {
        playChime(210, 0.14);
        setMsg(IS_EN ? 'Conflict detected — try another digit.' : 'No coincide — prueba otro número.', 'is-error');
      } else {
        playChime(520 + num * 45, 0.09);
        setMsg(IS_EN ? 'Good placement.' : 'Buen movimiento.', '');
      }
      render();

      if (checkWin()) {
        solved = true;
        if (timerId) clearInterval(timerId);
        playChime(659.25, 0.18);
        setTimeout(() => playChime(880, 0.25), 95);

        const data = safeJson(KEYS.miniDaily, { dates: [], bestSec: null });
        if (!Array.isArray(data.dates)) data.dates = [];
        if (!data.dates.includes(tKey)) data.dates.push(tKey);
        if (data.bestSec === null || seconds < data.bestSec) data.bestSec = seconds;
        saveJson(KEYS.miniDaily, data);

        setMsg(
          IS_EN ? `Warm-up solved in ${formatTime(seconds)}. Ready for 9x9?` : `Completado en ${formatTime(seconds)}. Listo para el 9x9?`,
          'is-success'
        );
        if (doneBox) doneBox.hidden = false;
        initRetentionProgress();
      }
    };

    document.querySelectorAll('[data-mini-digit]').forEach((btn) => {
      btn.addEventListener('click', () => {
        placeDigit(parseInt(btn.getAttribute('data-mini-digit'), 10));
      });
    });

    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        if (timerId) clearInterval(timerId);
        board = initial.map((r) => [...r]);
        seconds = 0;
        started = false;
        solved = false;
        if (timerEl) timerEl.textContent = '00:00';
        if (doneBox) doneBox.hidden = true;
        selectFirstEmpty();
        setMsg(IS_EN ? 'Select any empty cell and enter 1-4.' : 'Toca una celda vacía e ingresa del 1 al 4.', '');
        render();
      });
    }

    document.addEventListener('keydown', (e) => {
      if (!selected || solved) return;
      const tag = e.target && e.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key >= '1' && e.key <= '4') {
        placeDigit(parseInt(e.key, 10));
      } else if (e.key === 'Backspace' || e.key === 'Delete') {
        placeDigit(0);
      }
    });

    // Restore completed state if user already finished today
    const saved = safeJson(KEYS.miniDaily, { dates: [] });
    if (Array.isArray(saved.dates) && saved.dates.includes(tKey)) {
      board = solution.map((r) => [...r]);
      solved = true;
      setMsg(IS_EN ? 'Today\'s warm-up complete. Great focus.' : 'Calentamiento de hoy completado.', 'is-success');
      if (doneBox) doneBox.hidden = false;
    } else {
      selectFirstEmpty();
    }
    render();
  }

  // =========================================================================
  // 2. LIVE DAILY RITUAL CHECKLIST & PROGRESS SYNC
  // =========================================================================
  function initRetentionProgress() {
    const tKey = todayKey();
    const miniData = safeJson(KEYS.miniDaily, { dates: [] });
    const miniDone = Array.isArray(miniData.dates) && miniData.dates.includes(tKey);
    const sudokuDailyArr = safeJson(KEYS.sudokuDaily, []);
    const sudokuDone = Array.isArray(sudokuDailyArr) && sudokuDailyArr.includes(tKey);
    const iaReadArr = safeJson(KEYS.iaRead, []);
    const iaReadCount = Array.isArray(iaReadArr) ? iaReadArr.length : 0;

    const miniRow = document.getElementById('ritual-row-mini');
    const miniMeta = document.getElementById('ritual-meta-mini');
    if (miniRow) {
      miniRow.classList.toggle('is-done', miniDone);
      const dot = miniRow.querySelector('.ritual-status-dot');
      if (dot) dot.innerHTML = miniDone ? ic('check', 'rl-icon-xs') : '';
    }
    if (miniMeta) miniMeta.textContent = miniDone ? (IS_EN ? 'DONE' : 'LISTO') : (IS_EN ? '60 SEC' : '60 SEG');

    const sudRow = document.getElementById('ritual-row-sudoku');
    const sudMeta = document.getElementById('ritual-meta-sudoku');
    if (sudRow) {
      sudRow.classList.toggle('is-done', sudokuDone);
      const dot = sudRow.querySelector('.ritual-status-dot');
      if (dot) dot.innerHTML = sudokuDone ? ic('check', 'rl-icon-xs') : '';
    }
    if (sudMeta) sudMeta.textContent = sudokuDone ? (IS_EN ? 'DONE' : 'LISTO') : (IS_EN ? 'PLAY 9x9' : 'JUGAR 9x9');

    const iaRow = document.getElementById('ritual-row-ia');
    const iaMeta = document.getElementById('ritual-meta-ia');
    if (iaRow) {
      const doneAny = iaReadCount > 0;
      iaRow.classList.toggle('is-done', doneAny);
      const dot = iaRow.querySelector('.ritual-status-dot');
      if (dot) dot.innerHTML = doneAny ? ic('check', 'rl-icon-xs') : '';
    }
    if (iaMeta) iaMeta.textContent = `${iaReadCount} / 30 ${IS_EN ? 'READ' : 'LEÍDAS'}`;

    const streakVal = document.getElementById('ritual-streak-val');
    if (streakVal) {
      const combined = new Set([...(miniData.dates || []), ...(Array.isArray(sudokuDailyArr) ? sudokuDailyArr : [])]);
      const st = calcStreakFromList(Array.from(combined));
      streakVal.textContent = `${st} ${st === 1 ? (IS_EN ? 'day' : 'día') : (IS_EN ? 'days' : 'días')}`;
    }

    // Update Home encyclopedia progress bar
    const homeFill = document.getElementById('home-ia-progress-fill');
    const homeTxt = document.getElementById('home-ia-progress-text');
    if (homeFill) homeFill.style.width = `${Math.min(100, Math.round((iaReadCount / 30) * 100))}%`;
    if (homeTxt) homeTxt.textContent = `${iaReadCount} / 30 ${IS_EN ? 'guides read' : 'monografías leídas'}`;
  }

  // =========================================================================
  // 3. DAILY CURATED AI MONOGRAPH SPOTLIGHT (Home)
  // =========================================================================
  function initDailyReadSpotlight() {
    const titleEl = document.getElementById('daily-ia-title');
    if (!titleEl || !Array.isArray(window.ENCICLOPEDIA_IA_ARTICULOS) || !window.ENCICLOPEDIA_IA_ARTICULOS.length) return;

    const list = window.ENCICLOPEDIA_IA_ARTICULOS;
    const tKey = todayKey();
    const parts = tKey.split('-').map(Number);
    const dayIndex = (parts[0] * 372 + parts[1] * 31 + parts[2]) % list.length;
    const pick = list[dayIndex];

    const base = IS_EN ? '/encyclopedia/' : '/enciclopedia/';
    const slug = IS_EN ? pick.enId : pick.id;
    const title = IS_EN ? pick.tituloEn : pick.titulo;
    const summary = IS_EN ? pick.resumenEn : pick.resumen;
    const cat = IS_EN ? pick.categoriaLabelEn : pick.categoriaLabel;
    const time = IS_EN ? pick.tiempoLecturaEn : pick.tiempoLectura;

    const metaEl = document.getElementById('daily-ia-meta');
    const descEl = document.getElementById('daily-ia-desc');
    const ctaEl = document.getElementById('daily-ia-cta');
    const resumeEl = document.getElementById('daily-ia-resume');

    if (metaEl) metaEl.textContent = `${cat} - ${time}`;
    titleEl.textContent = title;
    if (descEl) descEl.textContent = summary;
    if (ctaEl) ctaEl.setAttribute('href', `${base}${slug}.html`);

    const last = safeJson(KEYS.iaLastRead, null);
    if (resumeEl && last && last.id) {
      const match = list.find((a) => a.id === last.id);
      if (match && match.id !== pick.id) {
        const mSlug = IS_EN ? match.enId : match.id;
        const mTitle = IS_EN ? match.tituloEn : match.titulo;
        resumeEl.href = `${base}${mSlug}.html`;
        resumeEl.textContent = `${IS_EN ? 'Continue:' : 'Continuar:'} ${mTitle}`;
        resumeEl.hidden = false;
      }
    }
  }

  // =========================================================================
  // 4. AI ENCYCLOPEDIA READING TRACKER (Index & Monographs)
  // =========================================================================
  function initReadingTracker() {
    const article = document.getElementById('ia-static-article');
    if (article) {
      const canonicalId = article.getAttribute('data-canonical-id') || article.getAttribute('data-article-id');
      if (canonicalId) {
        saveJson(KEYS.iaLastRead, { id: canonicalId, ts: Date.now() });
        const markRead = () => {
          const arr = safeJson(KEYS.iaRead, []);
          const list = Array.isArray(arr) ? arr : [];
          if (!list.includes(canonicalId)) {
            list.push(canonicalId);
            saveJson(KEYS.iaRead, list);
          }
        };
        const onScroll = () => {
          const docH = document.documentElement.scrollHeight - window.innerHeight;
          const pct = docH > 0 ? (window.scrollY || 0) / docH : 1;
          if (pct >= 0.35) {
            markRead();
            window.removeEventListener('scroll', onScroll);
          }
        };
        window.addEventListener('scroll', onScroll, { passive: true });
        setTimeout(markRead, 9000);
      }
    }

    // Update Encyclopedia Index curriculum bar & read states
    const grid = document.getElementById('ia-articles-grid');
    if (grid) {
      const readList = safeJson(KEYS.iaRead, []);
      const readSet = new Set(Array.isArray(readList) ? readList : []);
      const cards = grid.querySelectorAll('.ia-article-card');
      cards.forEach((c) => {
        const cid = c.getAttribute('data-canonical-id') || c.getAttribute('data-article-id');
        if (cid && readSet.has(cid)) c.classList.add('is-read');
      });
      const fill = document.getElementById('ia-curriculum-fill');
      const label = document.getElementById('ia-curriculum-text');
      const count = readSet.size;
      if (fill) fill.style.width = `${Math.min(100, Math.round((count / 30) * 100))}%`;
      if (label) label.textContent = `${count} / 30 ${IS_EN ? 'monographs read' : 'monografías leídas'}`;
    }
  }

  // =========================================================================
  // 5. SUBTLE SCROLL REVEAL
  // =========================================================================
  function initScrollReveal() {
    const items = document.querySelectorAll('.reveal-on-scroll');
    if (!items.length || !('IntersectionObserver' in window)) {
      items.forEach((el) => el.classList.add('is-visible'));
      return;
    }
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: '0px 0px -30px 0px' }
    );
    items.forEach((el) => obs.observe(el));
  }

  document.documentElement.classList.add('js-ready');

  document.addEventListener('DOMContentLoaded', () => {
    initMiniDailySudoku();
    initRetentionProgress();
    initDailyReadSpotlight();
    initReadingTracker();
    initScrollReveal();
  });
})();
