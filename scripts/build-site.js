#!/usr/bin/env node
// scripts/build-site.js
// Single source of truth static site generator for Ruichis Lab (ruichislab.com)
// Produces 100% bilingual (EN default + ES mirror), multi-page SEO HTML with zero emojis,
// bespoke inline SVG icons, full JSON-LD @graph, reciprocal hreflang, sitemap.xml, and llms.txt.

'use strict';

const fs = require('fs');
const path = require('path');

const crypto = require('crypto');

const ROOT = path.resolve(__dirname, '..');
const SITE = 'https://ruichislab.com';
const TODAY = '2026-12-18';
const TODAY_RFC822 = 'Fri, 18 Dec 2026 12:00:00 GMT';
const ORG_LOGO = `${SITE}/assets/icons/icon-512.png`;
const OG_EN = `${SITE}/assets/og/ruichis-lab-og-en.jpg`;
const OG_ES = `${SITE}/assets/og/ruichis-lab-og-es.jpg`;
const OG_APP = `${SITE}/assets/og/mental-games-og.jpg`;

const IMAGE_DIMS = {
  '/assets/og/ruichis-lab-og-en.jpg': { w: 1200, h: 630, type: 'image/jpeg' },
  '/assets/og/ruichis-lab-og-es.jpg': { w: 1200, h: 630, type: 'image/jpeg' },
  '/assets/og/mental-games-og.jpg': { w: 1200, h: 630, type: 'image/jpeg' },
  '/assets/icons/icon-512.png': { w: 512, h: 512, type: 'image/png' },
  '/src/assets/covers/the-big-book-of-sudoku.jpg': { w: 800, h: 1199, type: 'image/jpeg' },
  '/src/assets/covers/asymmetric-productivity-en.jpg': { w: 600, h: 804, type: 'image/jpeg' },
  '/src/assets/covers/productividad-asimetrica-es.jpg': { w: 600, h: 804, type: 'image/jpeg' },
  '/src/assets/covers/herramientas-asimetricas.jpg': { w: 600, h: 803, type: 'image/jpeg' },
  '/src/assets/covers/100-sopas-cultura-general.jpg': { w: 600, h: 973, type: 'image/jpeg' },
  '/src/assets/covers/100-sopas-cultura-wrap.jpg': { w: 1200, h: 938, type: 'image/jpeg' },
  '/src/assets/covers/100-sopas-biologia.jpg': { w: 600, h: 973, type: 'image/jpeg' },
  '/src/assets/covers/100-sopas-biologia-wrap.jpg': { w: 1200, h: 938, type: 'image/jpeg' },
  '/src/assets/apps/juegos-mentales-chess-3d.jpg': { w: 720, h: 1438, type: 'image/jpeg' },
  '/src/assets/apps/juegos-mentales-menu.jpg': { w: 540, h: 960, type: 'image/jpeg' },
  '/src/assets/apps/juegos-mentales-sudoku-pro.jpg': { w: 720, h: 1452, type: 'image/jpeg' }
};

function getOgMeta(ogUrl) {
  const rel = ogUrl.startsWith(SITE) ? ogUrl.slice(SITE.length) : ogUrl;
  return IMAGE_DIMS[rel] || { w: 1200, h: 630, type: 'image/jpeg' };
}

function webpSibling(relSrc) {
  if (!relSrc || !/\.jpe?g$/i.test(relSrc)) return '';
  const candidate = relSrc.replace(/\.jpe?g$/i, '.webp');
  const full = path.join(ROOT, candidate.replace(/^\/+/, ''));
  return fs.existsSync(full) ? candidate : '';
}

function pictureHtml(relSrc, alt, imgAttrs = '') {
  const webp = webpSibling(relSrc);
  const imgTag = `<img src="${esc(relSrc)}" alt="${esc(alt)}"${imgAttrs ? ' ' + imgAttrs : ''}>`;
  if (!webp) return imgTag;
  return `<picture><source type="image/webp" srcset="${esc(webp)}">${imgTag}</picture>`;
}

function fitTitle(raw, suffix = ' | Ruichis Lab', max = 62) {
  const clean = String(raw || '').replace(/\s+/g, ' ').trim();
  const full = suffix && !clean.endsWith(suffix.trim()) ? `${clean}${suffix}` : clean;
  if (full.length <= max) return full;
  if (!suffix) return clean.slice(0, max - 3).replace(/\s+\S*$/, '') + '...';
  const budget = max - suffix.length;
  let cut = clean.slice(0, budget);
  const lastSpace = cut.lastIndexOf(' ');
  if (lastSpace > budget * 0.6) cut = cut.slice(0, lastSpace);
  cut = cut.replace(/[,:;—–-]+$/, '').trim();
  return `${cut}${suffix}`;
}

function fitDescription(raw, max = 158) {
  const clean = String(raw || '').replace(/\s+/g, ' ').trim();
  if (clean.length <= max) return clean;
  let cut = clean.slice(0, max - 1);
  const lastSpace = cut.lastIndexOf(' ');
  if (lastSpace > max * 0.65) cut = cut.slice(0, lastSpace);
  return cut.replace(/[,;:\s—–-]+$/, '') + '.';
}

function pad2(n) {
  return String(n).padStart(2, '0');
}

function ensureDescRange(raw, padText, min = 120, max = 158) {
  let clean = String(raw || '').replace(/\s+/g, ' ').trim();
  if (clean.length < min && padText) {
    clean = `${clean}${/[.!?]$/.test(clean) ? '' : '.'} ${padText}`.replace(/\s+/g, ' ').trim();
  }
  return fitDescription(clean, max);
}

function parseMinutesToIso(str) {
  const m = String(str || '').match(/(\d+)/);
  return `PT${m ? m[1] : '5'}M`;
}

function countWords(md) {
  return String(md || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/^:::(?:quickcheck|answer|exercise|solution)?[^\n]*/gim, ' ')
    .replace(/[#>*_`[\]()|—–-]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 0).length;
}

function minifyCssSafe(css) {
  // Token-protect quoted strings and url(...) (preserves inline SVG data URIs verbatim)
  const tokens = [];
  const stash = (m) => {
    const idx = tokens.length;
    tokens.push(m);
    return `__RLCSS_${idx}__`;
  };
  let out = css
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/url\((?:[^()'"]|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")*\)/gi, stash)
    .replace(/'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"/g, stash);
  out = out
    .replace(/\s+/g, ' ')
    .replace(/\s*([{};,>])\s*/g, '$1')
    .replace(/:\s+/g, ':')
    .replace(/;}/g, '}')
    .trim();
  out = out.replace(/__RLCSS_(\d+)__/g, (_, i) => tokens[Number(i)]);
  return out;
}

function buildCssBundle() {
  const files = ['variables.css', 'components.css', 'modules.css', 'main.css', 'editorial.css'];
  let rawTotal = 0;
  const combined = files
    .map((f) => {
      const txt = fs.readFileSync(path.join(ROOT, 'src', 'estilos', f), 'utf8');
      rawTotal += Buffer.byteLength(txt, 'utf8');
      return txt;
    })
    .join('\n');
  const min = minifyCssSafe(combined);
  fs.writeFileSync(path.join(ROOT, 'src', 'estilos', 'bundle.min.css'), min, 'utf8');
  const hash = crypto.createHash('sha1').update(min).digest('hex').slice(0, 8);
  const minBytes = Buffer.byteLength(min, 'utf8');
  console.log(`CSS bundle built: ${(rawTotal / 1024).toFixed(1)}KB -> ${(minBytes / 1024).toFixed(1)}KB (${Math.round((1 - minBytes / rawTotal) * 100)}% saved, v=${hash})`);
  return hash;
}

const CSS_BUNDLE_VER = buildCssBundle();

const icons = require(path.join(ROOT, 'src', 'js', 'icons.js'));
const catalogo = require(path.join(ROOT, 'src', 'js', 'catalogo-datos.js'));
const encData = require(path.join(ROOT, 'src', 'js', 'enciclopedia-datos.js'));
const legalData = require(path.join(ROOT, 'src', 'js', 'legal-pages-data.js'));

const ic = (name, cls) => icons.svg(name, cls || 'rl-icon-sm');

const LIBROS = catalogo.libros;
const APPS = catalogo.apps;
const JM = APPS.juegosMentales;
const ED = catalogo.editorialInfo;
const IA_CATS = encData.categorias;
const IA_RUTAS = encData.rutas || [];
const IA_ARTS = encData.articulos;
const IA_BY_ID = Object.fromEntries(IA_ARTS.map((a) => [a.id, a]));
const LEGAL_PAGES = legalData.pages || [];

const sitemapEntries = [];
let generatedCount = 0;

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function writeFile(relPath, content) {
  const full = path.join(ROOT, relPath);
  ensureDir(path.dirname(full));
  fs.writeFileSync(full, content, 'utf8');
  generatedCount++;
}

function esc(s) {
  return String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function slugify(str) {
  return String(str || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '') || 'section';
}

function inlineMd(text) {
  const stashed = [];
  const stash = (val) => {
    const idx = stashed.length;
    stashed.push(val);
    return `@@RLTOK${idx}@@`;
  };

  let raw = String(text || '');
  // 1. Protect inline code spans first
  raw = raw.replace(/`([^`]+)`/g, (_, code) => stash(`<code class="ia-inline-code">${esc(code)}</code>`));
  // 2. Protect single-line display math if present inline
  raw = raw.replace(/\$\$([^$\n]+?)\$\$/g, (_, math) => stash(`$$${esc(math)}$$`));
  // 3. Protect inline LaTeX $...$ spans before emphasis transforms (skip currency/empty)
  raw = raw.replace(/(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)/g, (full, math) => {
    if (!math.trim() || /^\d[\d,.\s]*(?:million|billion|thousand|k|m|b)?\s/i.test(math)) {
      return full;
    }
    return stash(`$${esc(math)}$`);
  });

  // 4. Escape non-stashed prose
  let out = esc(raw);

  // 5. Markdown emphasis & links
  out = out.replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>');
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, '$1<em>$2</em>');
  out = out.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => {
    let target = href.trim().replace(/&amp;/g, '&');
    if (/^[a-z0-9-]+\.md$/i.test(target)) {
      target = target.replace(/\.md$/i, '.html');
    } else if (/^file:\/\/.*\/([a-z0-9-]+)\.md$/i.test(target)) {
      const m = target.match(/\/([a-z0-9-]+)\.md$/i);
      if (m) target = m[1] + '.html';
    }
    const isExt = /^https?:\/\//i.test(target);
    return `<a href="${esc(target)}"${isExt ? ' target="_blank" rel="noopener noreferrer"' : ''}>${label}</a>`;
  });

  // 6. Restore stashed inline code and LaTeX math
  out = out.replace(/@@RLTOK(\d+)@@/g, (_, i) => stashed[Number(i)]);
  return out;
}

function classifyCallout(kind) {
  const k = String(kind || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  if (k.startsWith('defin')) return 'ia-callout-def';
  if (k.startsWith('theor') || k.startsWith('teor') || k.startsWith('propos') || k.startsWith('lem') || k.startsWith('corol')) {
    return 'ia-callout-theorem';
  }
  if (k.startsWith('key insight') || k.startsWith('idea clave')) return 'ia-callout-insight';
  if (k.startsWith('failure mode') || k.startsWith('modo de fallo')) return 'ia-callout-warn';
  return 'ia-callout-insight';
}

function parseBlocks(lines, opts) {
  const {
    copyLabel,
    lang,
    toc,
    usedIds,
    collectToc,
    currentDepth = 'builder',
    inReferencesSection: initRefSec = false,
    refCounter = null
  } = opts;
  const isEn = lang !== 'es';
  const html = [];
  let inCode = false;
  let codeLang = '';
  let codeBuf = [];
  let inMath = false;
  let mathBuf = [];
  let inList = false;
  let listTag = 'ul';
  let inTable = false;
  let tableRows = [];
  let inReferencesSection = Boolean(initRefSec);

  const uniqueId = (raw) => {
    const base = slugify(raw);
    const count = usedIds.get(base) || 0;
    usedIds.set(base, count + 1);
    return count === 0 ? base : `${base}-${count + 1}`;
  };

  const flushList = () => {
    if (inList) {
      html.push(`</${listTag}>`);
      inList = false;
    }
  };

  const flushTable = () => {
    if (!inTable || !tableRows.length) return;
    const parseRow = (r) => {
      const s = r.replace(/^\|/, '').replace(/\|$/, '');
      const cells = [];
      let cur = '';
      let inCodeTick = false;
      let inInlineMath = false;
      for (let k = 0; k < s.length; k++) {
        const ch = s[k];
        if (ch === '\\' && k + 1 < s.length && s[k + 1] === '|') {
          cur += inInlineMath ? '\\|' : '|';
          k++;
          continue;
        }
        if (ch === '`' && !inInlineMath) {
          inCodeTick = !inCodeTick;
          cur += ch;
          continue;
        }
        if (ch === '$' && !inCodeTick && (k === 0 || s[k - 1] !== '\\')) {
          inInlineMath = !inInlineMath;
          cur += ch;
          continue;
        }
        if (ch === '|' && !inCodeTick && !inInlineMath) {
          cells.push(cur.trim());
          cur = '';
          continue;
        }
        cur += ch;
      }
      cells.push(cur.trim());
      return cells;
    };
    const header = parseRow(tableRows[0]);
    const bodyStart = tableRows.length > 1 && /^[\s|:-]+$/.test(tableRows[1]) ? 2 : 1;
    let t = '<div class="ia-table-wrap"><table class="ia-table"><thead><tr>';
    header.forEach((h) => { t += `<th>${inlineMd(h)}</th>`; });
    t += '</tr></thead><tbody>';
    for (let j = bodyStart; j < tableRows.length; j++) {
      const cols = parseRow(tableRows[j]);
      t += '<tr>';
      cols.forEach((c) => { t += `<td>${inlineMd(c)}</td>`; });
      t += '</tr>';
    }
    t += '</tbody></table></div>';
    html.push(t);
    inTable = false;
    tableRows = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    // 1. Code fences (highest precedence)
    if (!inMath && trimmed.startsWith('```')) {
      flushList();
      flushTable();
      if (!inCode) {
        inCode = true;
        codeLang = trimmed.slice(3).trim() || 'text';
        codeBuf = [];
      } else {
        html.push(
          `<div class="ia-code-block"><div class="ia-code-header"><span>${esc(codeLang.toUpperCase())}</span>` +
          `<button type="button" class="btn-ia-copy-code">${ic('copy', 'rl-icon-xs')} ${esc(copyLabel)}</button></div>` +
          `<pre><code class="language-${esc(codeLang)}">${esc(codeBuf.join('\n'))}</code></pre></div>`
        );
        inCode = false;
      }
      continue;
    }
    if (inCode) {
      codeBuf.push(line);
      continue;
    }

    // 2. Display math blocks ($$ ... $$) — no inlineMd transforms inside math!
    if (inMath) {
      if (trimmed === '$$') {
        html.push(`<div class="ia-math-block">$$\n${esc(mathBuf.join('\n'))}\n$$</div>`);
        inMath = false;
        mathBuf = [];
      } else if (trimmed.endsWith('$$')) {
        mathBuf.push(line.replace(/\$\$\s*$/, ''));
        html.push(`<div class="ia-math-block">$$\n${esc(mathBuf.join('\n'))}\n$$</div>`);
        inMath = false;
        mathBuf = [];
      } else {
        mathBuf.push(line);
      }
      continue;
    }

    const singleLineMath = trimmed.match(/^\$\$(.+)\$\$$/);
    if (singleLineMath) {
      flushList();
      flushTable();
      html.push(`<div class="ia-math-block">$$\n${esc(singleLineMath[1].trim())}\n$$</div>`);
      continue;
    }
    if (trimmed === '$$' || (trimmed.startsWith('$$') && !trimmed.slice(2).includes('$$'))) {
      flushList();
      flushTable();
      inMath = true;
      mathBuf = [];
      const after = trimmed.slice(2).trim();
      if (after) mathBuf.push(after);
      continue;
    }

    // 3A. Plain-language intuition checks (:::quickcheck ... :::answer ... :::)
    if (/^:::quickcheck\b/i.test(trimmed)) {
      flushList();
      flushTable();
      const qcTitle = trimmed.replace(/^:::quickcheck\b/i, '').trim()
        || (isEn ? '1-Minute Intuition Check' : 'Comprobación Rápida');
      const promptLines = [];
      const answerLines = [];
      let inAns = false;
      let nestedCode = false;
      i++;
      while (i < lines.length) {
        const cur = lines[i];
        const curT = cur.trim();
        if (curT.startsWith('```')) nestedCode = !nestedCode;
        if (!nestedCode && /^:::answer\b/i.test(curT)) {
          inAns = true;
          i++;
          continue;
        }
        if (!nestedCode && /^:::\s*$/.test(curT)) {
          break;
        }
        if (inAns) answerLines.push(cur);
        else promptLines.push(cur);
        i++;
      }
      const promptHtml = parseBlocks(promptLines, { copyLabel, lang, toc, usedIds, collectToc: false, currentDepth });
      const answerHtml = answerLines.length
        ? parseBlocks(answerLines, { copyLabel, lang, toc, usedIds, collectToc: false, currentDepth })
        : '';
      html.push(
        `<div class="course-quickcheck">` +
        `<div class="course-quickcheck-header"><span class="course-quickcheck-label">${isEn ? 'QUICK CHECK · NO MATH' : 'COMPROBACIÓN · SIN MATEMÁTICAS'}</span><h4 class="course-quickcheck-title">${inlineMd(qcTitle)}</h4></div>` +
        `<div class="course-quickcheck-body">${promptHtml}</div>` +
        (answerHtml
          ? `<details class="course-quickcheck-answer"><summary>${isEn ? 'Check Answer' : 'Ver Respuesta'}</summary><div class="course-quickcheck-answer-body">${answerHtml}</div></details>`
          : '') +
        `</div>`
      );
      continue;
    }

    // 3B. Collapsible seminar exercises (:::exercise ... :::solution ... :::)
    if (/^:::exercise\b/i.test(trimmed)) {
      flushList();
      flushTable();
      const exTitle = trimmed.replace(/^:::exercise\b/i, '').trim()
        || (isEn ? 'Seminar Self-Check' : 'Autoevaluación de Seminario');
      const promptLines = [];
      const solutionLines = [];
      let inSol = false;
      let nestedCode = false;
      i++;
      while (i < lines.length) {
        const cur = lines[i];
        const curT = cur.trim();
        if (curT.startsWith('```')) nestedCode = !nestedCode;
        if (!nestedCode && /^:::solution\b/i.test(curT)) {
          inSol = true;
          i++;
          continue;
        }
        if (!nestedCode && /^:::\s*$/.test(curT)) {
          break;
        }
        if (inSol) solutionLines.push(cur);
        else promptLines.push(cur);
        i++;
      }
      const promptHtml = parseBlocks(promptLines, { copyLabel, lang, toc, usedIds, collectToc: false, currentDepth });
      const solutionHtml = solutionLines.length
        ? parseBlocks(solutionLines, { copyLabel, lang, toc, usedIds, collectToc: false, currentDepth })
        : '';
      html.push(
        `<div class="ia-exercise">` +
        `<div class="ia-exercise-header"><span class="ia-exercise-badge">${isEn ? 'EXERCISE' : 'EJERCICIO'}</span><h4 class="ia-exercise-title">${inlineMd(exTitle)}</h4></div>` +
        `<div class="ia-exercise-body">${promptHtml}</div>` +
        (solutionHtml
          ? `<details class="ia-exercise-solution"><summary>${isEn ? 'Show Worked Solution' : 'Ver Solución Desarrollada'}</summary><div class="ia-exercise-solution-body">${solutionHtml}</div></details>`
          : '') +
        `</div>`
      );
      continue;
    }

    // Guard against stray fence lines
    if (/^:::(?:solution|answer|quickcheck|exercise|end)?\s*$/i.test(trimmed)) {
      continue;
    }

    if (!trimmed) {
      if (inList && listTag === 'ol' && inReferencesSection) {
        let nextIdx = i + 1;
        while (nextIdx < lines.length && !lines[nextIdx].trim()) nextIdx++;
        if (nextIdx < lines.length && /^\d+\.\s+/.test(lines[nextIdx].trim())) {
          continue;
        }
      }
      flushList();
      flushTable();
      continue;
    }
    if (/^([-*_])\1{2,}$/.test(trimmed)) {
      flushList();
      flushTable();
      html.push('<hr>');
      continue;
    }
    if (trimmed.startsWith('|') && trimmed.includes('|')) {
      flushList();
      inTable = true;
      tableRows.push(trimmed);
      continue;
    } else {
      flushTable();
    }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      flushList();
      const lvl = hMatch[1].length;
      const rawText = hMatch[2].trim();
      if (lvl === 2 && !initRefSec) {
        inReferencesSection = /references|referencias|literatura|bibliography|bibliograf/i.test(rawText);
      }
      const hid = uniqueId(rawText);
      html.push(`<h${lvl} id="${hid}">${inlineMd(rawText)}</h${lvl}>`);
      if (collectToc && (lvl === 2 || lvl === 3)) {
        const tocText = rawText
          .replace(/\$\$([^$]+)\$\$/g, '$1')
          .replace(/\$([^$]+)\$/g, (_, inner) =>
            inner
              .replace(/\\(?:text|mathrm|mathbf|mathcal|mathbb)\{([^}]*)\}/g, '$1')
              .replace(/\\ell_(\d+)/g, 'L$1')
              .replace(/\\ell\b/g, 'L')
              .replace(/\^\{\*\}/g, '*')
              .replace(/\^\*/g, '*')
              .replace(/[{}\\]/g, '')
          )
          .replace(/\*\*([^*]+)\*\*/g, '$1')
          .replace(/\*([^*]+)\*/g, '$1')
          .replace(/`([^`]+)`/g, '$1')
          .replace(/\s+/g, ' ')
          .trim();
        toc.push({ id: hid, text: tocText, level: lvl, depth: currentDepth });
      }
      continue;
    }

    if (trimmed.startsWith('>')) {
      flushList();
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      i--;
      const firstIdx = quoteLines.findIndex((ql) => ql.trim().length > 0);
      const firstLine = firstIdx >= 0 ? quoteLines[firstIdx].trim() : '';
      const calloutMatch = firstLine.match(
        /^\*\*(Definition|Definici[oó]n|Theorem|Teorema|Proposition|Proposici[oó]n|Lemma|Lema|Corollary|Corolario|Key Insight|Idea clave|Failure Mode|Modo de fallo)(\s*\([^)]*\))?[:.]?\*\*[:.]?\s*(.*)$/i
      );
      if (calloutMatch) {
        const calloutCls = classifyCallout(calloutMatch[1]);
        const labelText = (calloutMatch[1] + (calloutMatch[2] || '')).trim();
        const restFirst = (calloutMatch[3] || '').trim();
        const bodyLines = [];
        if (restFirst) bodyLines.push(restFirst);
        for (let q = firstIdx + 1; q < quoteLines.length; q++) {
          bodyLines.push(quoteLines[q]);
        }
        const innerHtml = parseBlocks(bodyLines, { copyLabel, lang, toc, usedIds, collectToc: false, currentDepth });
        html.push(
          `<div class="ia-callout ${calloutCls}">` +
          `<div class="ia-callout-title">${esc(labelText)}</div>` +
          `<div class="ia-callout-body">${innerHtml}</div>` +
          `</div>`
        );
      } else if (quoteLines.some((ql) => ql.trim().startsWith('$$'))) {
        const innerHtml = parseBlocks(quoteLines, { copyLabel, lang, toc, usedIds, collectToc: false, currentDepth });
        html.push(`<blockquote>${innerHtml}</blockquote>`);
      } else {
        html.push(`<blockquote>${quoteLines.map(inlineMd).join('<br>')}</blockquote>`);
      }
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    const olMatch = trimmed.match(/^(\d+)\.\s+(.+)$/);
    if (ulMatch || olMatch) {
      const nextTag = ulMatch ? 'ul' : 'ol';
      if (!inList || listTag !== nextTag) {
        flushList();
        inList = true;
        listTag = nextTag;
        const listCls = inReferencesSection ? ' class="ia-references-list"' : '';
        const startNum = olMatch ? parseInt(olMatch[1], 10) : 1;
        const startAttr = nextTag === 'ol' && startNum > 1 ? ` start="${startNum}"` : '';
        html.push(`<${listTag}${listCls}${startAttr}>`);
      }
      if (nextTag === 'ol' && inReferencesSection && refCounter) {
        refCounter.count++;
      }
      const contLines = [];
      while (i + 1 < lines.length) {
        const peekRaw = lines[i + 1];
        const peekTrim = peekRaw.trim();
        if (!peekTrim) break;
        if (
          /^(?: {2,}|\t)/.test(peekRaw) &&
          !/^[-*]\s+/.test(peekTrim) &&
          !/^\d+\.\s+/.test(peekTrim) &&
          !/^(?:#{1,4}\s+|```|:::|>|\||\$\$)/.test(peekTrim)
        ) {
          contLines.push(peekTrim);
          i++;
        } else {
          break;
        }
      }
      const mainText = inlineMd(ulMatch ? ulMatch[1] : olMatch[2]);
      let itemBody = mainText;
      if (contLines.length) {
        const contHtml = inlineMd(contLines.join(' '));
        itemBody =
          nextTag === 'ol' && inReferencesSection
            ? `${mainText}<span class="ia-bib-note">${contHtml}</span>`
            : `${mainText} ${contHtml}`;
      }
      html.push(`<li>${itemBody}</li>`);
      continue;
    }

    flushList();
    html.push(`<p>${inlineMd(trimmed)}</p>`);
  }
  if (inMath && mathBuf.length) {
    html.push(`<div class="ia-math-block">$$\n${esc(mathBuf.join('\n'))}\n$$</div>`);
  }
  flushList();
  flushTable();
  return html.join('\n');
}

function trimTrailingDividers(arr) {
  const out = [...arr];
  while (out.length && (!out[out.length - 1].trim() || /^([-*_])\1{2,}$/.test(out[out.length - 1].trim()))) {
    out.pop();
  }
  return out;
}

function splitByHeadingLevel(lines, hashes) {
  const prefixRe = new RegExp(`^${hashes}\\s+`);
  const lead = [];
  const groups = [];
  let current = null;
  let inCode = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('```')) inCode = !inCode;
    if (!inCode && prefixRe.test(trimmed)) {
      current = { headingLine: line, bodyLines: [] };
      groups.push(current);
    } else if (current) {
      current.bodyLines.push(line);
    } else {
      lead.push(line);
    }
  }
  return { lead, groups };
}

function parseMarkdown(md, copyLabel, lang = 'en', options = {}) {
  const lines = String(md).replace(/\r\n/g, '\n').split('\n');
  const toc = [];
  const usedIds = new Map();
  const refCounter = { count: 0 };
  const isEn = lang !== 'es';

  if (!options.courseLayers) {
    const html = parseBlocks(lines, { copyLabel, lang, toc, usedIds, collectToc: true, refCounter });
    return { html, toc, refCount: refCounter.count };
  }

  const { lead: introLines, groups: h2Groups } = splitByHeadingLevel(lines, '##');
  const parts = [];
  let bridgeEmitted = false;

  const cleanIntro = trimTrailingDividers(introLines);
  if (cleanIntro.length) {
    const introHtml = parseBlocks(cleanIntro, {
      copyLabel,
      lang,
      toc,
      usedIds,
      collectToc: false,
      currentDepth: 'zero'
    });
    parts.push(`<div class="course-lesson-intro">\n${introHtml}\n</div>`);
  }

  const emitDepthBridge = () => {
    if (bridgeEmitted) return;
    bridgeEmitted = true;
    parts.push(
      `<div id="course-depth-bridge" class="course-depth-bridge">` +
      `<div class="course-bridge-kicker">${isEn ? 'LEVEL 02 · ENGINEERING &amp; RESEARCH DEPTH' : 'NIVEL 02 · PROFUNDIDAD DE INGENIERÍA E INVESTIGACIÓN'}</div>` +
      `<h3 class="course-bridge-title">${isEn ? 'From Everyday Intuition to Formal Foundations' : 'De la Intuición Cotidiana a los Fundamentos Formales'}</h3>` +
      `<p class="course-bridge-desc">${isEn
        ? 'You now have the clear mental model. From here onward, this lesson climbs smoothly into formal history, mathematical derivations, production code, seminar exercises, and annotated research literature.'
        : 'Ya tienes el modelo mental claro. A partir de aquí, esta lección avanza paso a paso hacia el contexto formal, las derivaciones matemáticas, código de producción, ejercicios y bibliografía anotada.'}</p>` +
      `</div>`
    );
  };

  for (const grp of h2Groups) {
    const hTrim = grp.headingLine.trim();
    const numMatch = hTrim.match(/^##\s+(\d+)\./);
    const secNum = numMatch ? Number(numMatch[1]) : null;
    const isBib = secNum === 6 || /references|referencias|literatura|bibliography|bibliograf/i.test(hTrim);
    const cleanBody = trimTrailingDividers(grp.bodyLines);

    if (secNum === 0) {
      const innerHtml = parseBlocks([grp.headingLine, ...cleanBody], {
        copyLabel,
        lang,
        toc,
        usedIds,
        collectToc: true,
        currentDepth: 'zero'
      });
      parts.push(
        `<section class="course-layer course-layer-zero" data-depth="zero">\n` +
        `<span class="course-tier-badge tier-zero">${isEn ? 'LEVEL 01 · FROM ZERO (NO MATH)' : 'NIVEL 01 · DESDE CERO (SIN MATEMÁTICAS)'}</span>\n` +
        `${innerHtml}\n</section>`
      );
      continue;
    }

    if (!bridgeEmitted) {
      emitDepthBridge();
    }

    if (isBib) {
      const headHtml = parseBlocks([grp.headingLine], {
        copyLabel,
        lang,
        toc,
        usedIds,
        collectToc: true,
        currentDepth: 'research',
        inReferencesSection: true,
        refCounter
      });
      const { lead: bibLead, groups: bibSubgroups } = splitByHeadingLevel(cleanBody, '###');
      const bibInner = [headHtml];
      if (bibLead.some((l) => l.trim())) {
        bibInner.push(
          parseBlocks(bibLead, {
            copyLabel,
            lang,
            toc,
            usedIds,
            collectToc: false,
            currentDepth: 'research',
            inReferencesSection: true,
            refCounter
          })
        );
      }
      if (bibSubgroups.length) {
        for (const sub of bibSubgroups) {
          const subHtml = parseBlocks([sub.headingLine, ...trimTrailingDividers(sub.bodyLines)], {
            copyLabel,
            lang,
            toc,
            usedIds,
            collectToc: true,
            currentDepth: 'research',
            inReferencesSection: true,
            refCounter
          });
          bibInner.push(`<div class="ia-bib-group">\n${subHtml}\n</div>`);
        }
      }
      parts.push(
        `<section class="course-layer course-layer-research ia-bibliography-section" data-depth="research">\n` +
        `<span class="course-tier-badge tier-research">${isEn ? 'RESEARCH PRO · PRIMARY LITERATURE &amp; BIBLIOGRAPHY' : 'INVESTIGACIÓN PRO · LITERATURA PRIMARIA Y BIBLIOGRAFÍA'}</span>\n` +
        `${bibInner.join('\n')}\n</section>`
      );
      continue;
    }

    const isResearch = secNum === 2 || secNum === 5;
    const depth = isResearch ? 'research' : 'builder';
    const layerCls = isResearch ? 'course-layer course-layer-research' : 'course-layer course-layer-builder';
    let badgeHtml = '';
    if (secNum === 1) {
      badgeHtml = `<span class="course-tier-badge tier-builder">${isEn ? 'BUILDER · CONTEXT &amp; FORMULATION' : 'PRÁCTICO · CONTEXTO Y FORMULACIÓN'}</span>\n`;
    } else if (secNum === 2) {
      badgeHtml = `<span class="course-tier-badge tier-research">${isEn ? 'RESEARCH PRO · FORMAL MATH &amp; COMPLEXITY' : 'INVESTIGACIÓN PRO · MATEMÁTICA FORMAL'}</span>\n`;
    } else if (secNum === 3) {
      badgeHtml = `<span class="course-tier-badge tier-builder">${isEn ? 'BUILDER · SYSTEMS &amp; PRODUCTION CODE' : 'PRÁCTICO · SISTEMAS Y CÓDIGO'}</span>\n`;
    } else if (secNum === 5) {
      badgeHtml = `<span class="course-tier-badge tier-research">${isEn ? 'RESEARCH PRO · SEMINAR PROBLEMS' : 'INVESTIGACIÓN PRO · EJERCICIOS DE SEMINARIO'}</span>\n`;
    }

    const innerHtml = parseBlocks([grp.headingLine, ...cleanBody], {
      copyLabel,
      lang,
      toc,
      usedIds,
      collectToc: true,
      currentDepth: depth
    });
    parts.push(`<section class="${layerCls}" data-depth="${depth}">\n${badgeHtml}${innerHtml}\n</section>`);
  }

  return { html: parts.join('\n'), toc, refCount: refCounter.count };
}

function orgJsonLd() {
  return {
    '@type': 'Organization',
    '@id': `${SITE}/#organization`,
    name: 'Ruichis Lab',
    url: `${SITE}/`,
    email: ED.email,
    logo: ORG_LOGO,
    address: {
      '@type': 'PostalAddress',
      addressLocality: 'Bogota',
      addressCountry: 'CO'
    },
    sameAs: [ED.githubUrl, ED.amazonAuthorSearch, ED.googlePlayUrl]
  };
}

function breadcrumbJsonLd(items) {
  return {
    '@type': 'BreadcrumbList',
    itemListElement: items.map((item, idx) => ({
      '@type': 'ListItem',
      position: idx + 1,
      name: item.name,
      item: item.url.startsWith('http') ? item.url : `${SITE}${item.url}`
    }))
  };
}

function renderBreadcrumbHtml(items) {
  return `<div class="container"><nav class="editorial-breadcrumb" aria-label="Breadcrumb">${items
    .map((item, idx) => {
      const last = idx === items.length - 1;
      if (last) return `<span aria-current="page">${esc(item.name)}</span>`;
      return `<a href="${esc(item.url)}">${esc(item.name)}</a><span class="bc-sep" aria-hidden="true">/</span>`;
    })
    .join('')}</nav></div>`;
}

function navLinks(lang, activeNav) {
  if (lang === 'en') {
    return [
      { id: 'home', href: '/', label: 'HOME' },
      { id: 'books', href: '/books/', label: 'BOOKS', badge: String(LIBROS.length) },
      { id: 'gym', href: '/mental-gym/', label: 'MENTAL GYM', pill: 'FREE', cls: 'nav-pill-games' },
      { id: 'android', href: '/games/ruichis-lab-mental-games.html', label: 'ANDROID' },
      { id: 'software', href: '/software/', label: 'SOFTWARE' },
      { id: 'courses', href: '/courses/', label: 'COURSES', badge: String(IA_ARTS.length) },
      { id: 'about', href: '/about/', label: 'STUDIO' },
      { id: 'contact', href: '/contact/', label: 'CONTACT' }
    ].map((item) => {
      const cls = ['nav-link', item.cls || '', activeNav === item.id ? 'active' : ''].filter(Boolean).join(' ');
      const extra = item.badge
        ? `<span class="nav-count-badge">${esc(item.badge)}</span>`
        : item.pill
          ? `<span class="nav-free-badge">${esc(item.pill)}</span>`
          : '';
      return `<li><a href="${item.href}" class="${cls}"><span class="nav-text">${item.label}</span>${extra}</a></li>`;
    }).join('\n          ');
  }
  return [
    { id: 'home', href: '/es/', label: 'INICIO' },
    { id: 'books', href: '/libros/', label: 'LIBROS', badge: String(LIBROS.length) },
    { id: 'gym', href: '/gimnasio-mental/', label: 'GIMNASIO', pill: 'GRATIS', cls: 'nav-pill-games' },
    { id: 'android', href: '/juegos/ruichis-lab-juegos-mentales.html', label: 'ANDROID' },
    { id: 'software', href: '/es/software/', label: 'SOFTWARE' },
    { id: 'courses', href: '/cursos/', label: 'CURSOS', badge: String(IA_ARTS.length) },
    { id: 'about', href: '/estudio/', label: 'ESTUDIO' },
    { id: 'contact', href: '/contacto/', label: 'CONTACTO' }
  ].map((item) => {
    const cls = ['nav-link', item.cls || '', activeNav === item.id ? 'active' : ''].filter(Boolean).join(' ');
    const extra = item.badge
      ? `<span class="nav-count-badge">${esc(item.badge)}</span>`
      : item.pill
        ? `<span class="nav-free-badge">${esc(item.pill)}</span>`
        : '';
    return `<li><a href="${item.href}" class="${cls}"><span class="nav-text">${item.label}</span>${extra}</a></li>`;
  }).join('\n          ');
}

function renderShell(opts) {
  const {
    lang,
    enPath,
    esPath,
    canonicalPath,
    title,
    description,
    ogType = 'website',
    ogImage = null,
    ogImageAlt = 'Ruichis Lab',
    activeNav = '',
    jsonLdGraph = [],
    bodyHtml,
    extraHead = '',
    extraScripts = '',
    preloadImage = '',
    robotsContent = 'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1',
    changefreq = 'weekly',
    priority = '0.8',
    registerSitemap = true
  } = opts;

  const isEn = lang === 'en';
  const finalOgImage = ogImage || (isEn ? OG_EN : OG_ES);
  const ogMeta = getOgMeta(finalOgImage);
  const enUrl = `${SITE}${enPath}`;
  const esUrl = `${SITE}${esPath}`;
  const canonicalUrl = `${SITE}${canonicalPath || (isEn ? enPath : esPath)}`;
  const rssHref = isEn ? '/feed.xml' : '/es/feed.xml';
  const rssTitle = isEn ? 'Ruichis Lab — Books, Puzzles & Free AI Courses' : 'Ruichis Lab — Libros, Retos y Cursos Gratis de IA';

  if (registerSitemap) {
    sitemapEntries.push({
      loc: canonicalUrl,
      enUrl,
      esUrl,
      changefreq,
      priority
    });
  }

  let preloadTag = '';
  if (preloadImage) {
    const webp = webpSibling(preloadImage);
    const pHref = webp || preloadImage;
    const pType = webp ? 'image/webp' : (/\.png$/i.test(pHref) ? 'image/png' : 'image/jpeg');
    preloadTag = `\n  <link rel="preload" as="image" href="${esc(pHref)}" type="${pType}">`;
  }

  const deferredExtraScripts = extraScripts
    ? extraScripts.replace(/<script\s+src="/g, '<script defer src="')
    : '';

  const ld = JSON.stringify({ '@context': 'https://schema.org', '@graph': jsonLdGraph }, null, 2);

  return `<!DOCTYPE html>
<html lang="${lang}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <script>(function(){try{var t=localStorage.getItem('ruichis_theme_pref');if(t==='light'||(!t&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches)){document.documentElement.classList.add('theme-light');}}catch(e){}})();</script>
  <script>window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('consent','default',{analytics_storage:'denied',ad_storage:'denied',ad_user_data:'denied',ad_personalization:'denied',functionality_storage:'granted',security_storage:'granted',wait_for_update:500});</script>
  <title>${esc(title)}</title>
  <meta name="description" content="${esc(description)}">
  <meta name="author" content="Ruichis Lab">
  <meta name="robots" content="${esc(robotsContent)}">
  <link rel="canonical" href="${canonicalUrl}">
  <link rel="alternate" hreflang="en" href="${enUrl}">
  <link rel="alternate" hreflang="es" href="${esUrl}">
  <link rel="alternate" hreflang="x-default" href="${enUrl}">
  <link rel="alternate" type="application/rss+xml" title="${esc(rssTitle)}" href="${SITE}${rssHref}">

  <meta property="og:site_name" content="Ruichis Lab">
  <meta property="og:locale" content="${isEn ? 'en_US' : 'es_ES'}">
  <meta property="og:locale:alternate" content="${isEn ? 'es_ES' : 'en_US'}">
  <meta property="og:type" content="${ogType}">
  <meta property="og:title" content="${esc(title)}">
  <meta property="og:description" content="${esc(description)}">
  <meta property="og:url" content="${canonicalUrl}">
  <meta property="og:image" content="${finalOgImage}">
  <meta property="og:image:width" content="${ogMeta.w}">
  <meta property="og:image:height" content="${ogMeta.h}">
  <meta property="og:image:type" content="${ogMeta.type}">
  <meta property="og:image:alt" content="${esc(ogImageAlt)}">

  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="${esc(title)}">
  <meta name="twitter:description" content="${esc(description)}">
  <meta name="twitter:image" content="${finalOgImage}">
  <meta name="theme-color" content="#09090B">
  <link rel="manifest" href="/manifest.webmanifest">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect width='100' height='100' rx='20' fill='%2309090B' stroke='%233B82F6' stroke-width='6'/><text x='50' y='68' font-family='Georgia,serif' font-size='52' font-weight='bold' fill='%23F4F4F5' text-anchor='middle'>R</text></svg>">${preloadTag}

  <link rel="stylesheet" href="/src/estilos/bundle.min.css?v=${CSS_BUNDLE_VER}">

  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;0,800;1,600;1,700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  ${extraHead}
  <script type="application/ld+json">
${ld}
  </script>
</head>
<body>
  <div id="reading-progress-bar" class="reading-progress-bar" aria-hidden="true"></div>
  <a href="#main" class="skip-to-content">${isEn ? 'Skip to main content' : 'Saltar al contenido principal'}</a>

  <div class="editorial-topbar">
    <div class="container">
      <div class="topbar-left">
        <span class="topbar-colophon">${isEn ? 'RUICHIS LAB — BOGOTA, COLOMBIA' : 'RUICHIS LAB — BOGOTÁ, COLOMBIA'}</span>
      </div>
      <div class="topbar-right">
        <div class="lang-switcher" role="group" aria-label="${isEn ? 'Language' : 'Idioma'}">
          <a href="${enPath}" class="lang-switch-btn${isEn ? ' active' : ''}" data-set-lang="en" hreflang="en"${isEn ? ' aria-current="true"' : ''}>EN</a>
          <a href="${esPath}" class="lang-switch-btn${!isEn ? ' active' : ''}" data-set-lang="es" hreflang="es"${!isEn ? ' aria-current="true"' : ''}>ES</a>
        </div>
        <button type="button" id="theme-reader-toggle" class="theme-toggle-btn" title="${isEn ? 'Switch between Dark and Light mode' : 'Alternar entre Modo Oscuro y Modo Claro'}">
          <span id="theme-toggle-icon">${ic('sun', 'rl-icon-sm')}</span>
          <span id="theme-toggle-label">${isEn ? 'Light Mode' : 'Modo Claro'}</span>
        </button>
      </div>
    </div>
  </div>

  <header class="header-cyber">
    <div class="container header-editorial-inner">
      <a href="${isEn ? '/' : '/es/'}" class="brand-identity" aria-label="Ruichis Lab ${isEn ? 'Home' : 'Inicio'}">
        <div class="brand-monogram">RL</div>
        <div class="brand-titles">
          <span class="logo-text">RUICHIS LAB</span>
          <p class="logo-subtitle">${isEn ? 'BOOKS - PUZZLES - APPS' : 'LIBROS - JUEGOS - APPS'}</p>
        </div>
      </a>

      <button type="button" id="mobile-nav-toggle" class="mobile-nav-toggle" aria-label="${isEn ? 'Open navigation menu' : 'Abrir menú de navegación'}" aria-expanded="false" aria-controls="main-nav-drawer">
        <span class="hamburger-line"></span>
        <span class="hamburger-line"></span>
        <span class="hamburger-line"></span>
      </button>

      <nav id="main-nav-drawer" class="nav-cyber nav-editorial" aria-label="${isEn ? 'Main Navigation' : 'Navegación Principal'}">
        <ul class="nav-list">
          ${navLinks(lang, activeNav)}
        </ul>
      </nav>
    </div>
  </header>

  <main id="main" class="main-editorial">
    ${bodyHtml}
  </main>

  <footer class="footer-cyber">
    <div class="container">
      <div class="footer-content">
        <div class="footer-section">
          <h3>RUICHIS LAB</h3>
          <p>${isEn
            ? 'Independent studio publishing deep-focus books, large-print puzzle collections, ad-free web games, and offline Android apps designed to protect your attention.'
            : 'Estudio independiente enfocado en libros de foco profundo, cuadernos de pasatiempos, juegos web sin anuncios y apps Android offline para proteger tu atención.'}</p>
          <p style="color:var(--primary-color);font-family:var(--font-mono);font-size:0.78rem;">${isEn ? 'Available on Amazon, Google Play & Microsoft Store' : 'Disponible en Amazon, Google Play y Microsoft Store'}</p>
        </div>

        <div class="footer-section">
          <h3>${isEn ? 'EXPLORE' : 'EXPLORAR'}</h3>
          <p><a href="${isEn ? '/books/' : '/libros/'}">${ic('books', 'rl-icon-xs')} ${isEn ? 'Books Catalog (5 Titles)' : 'Catálogo de Libros (5 Títulos)'}</a></p>
          <p><a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}">${ic('grid-sudoku', 'rl-icon-xs')} ${isEn ? 'Free Online Sudoku' : 'Sudoku Online Gratis'}</a></p>
          <p><a href="${isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html'}">${ic('search-grid', 'rl-icon-xs')} ${isEn ? 'Free Word Search' : 'Sopas de Letras Gratis'}</a></p>
          <p><a href="${isEn ? '/guides/how-to-play-sudoku.html' : '/guias/como-jugar-sudoku.html'}">${ic('book', 'rl-icon-xs')} ${isEn ? 'How to Play Sudoku Guide' : 'Guía: Cómo Jugar Sudoku'}</a></p>
          <p><a href="${isEn ? '/guides/offline-brain-training-games.html' : '/guias/juegos-mentales-sin-internet.html'}">${ic('wifi-off', 'rl-icon-xs')} ${isEn ? 'Offline Brain Games Guide' : 'Juegos Mentales sin Internet'}</a></p>
          <p><a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}">${ic('android', 'rl-icon-xs')} ${isEn ? 'Mental Games Android App' : 'App Android: Juegos mentales'}</a></p>
          <p><a href="${isEn ? '/courses/' : '/cursos/'}">${ic('graduation-cap', 'rl-icon-xs')} ${isEn ? 'Free AI Courses (30 Lessons)' : 'Cursos Gratis de IA (30 Lecciones)'}</a></p>
          <p><a href="${isEn ? '/software/' : '/es/software/'}">${ic('shield-lock', 'rl-icon-xs')} ${isEn ? 'Software & Privacy' : 'Software y Privacidad'}</a></p>
        </div>

        <div class="footer-section">
          <h3>${isEn ? 'CONTACT & STORES' : 'CONTACTO Y TIENDAS'}</h3>
          <p>${ic('mail', 'rl-icon-xs')} <a href="mailto:${ED.email}" style="color:var(--primary-color);text-decoration:none;">${ED.email}</a></p>
          <p>${ic('map-pin', 'rl-icon-xs')} ${isEn ? 'Bogota, D.C., Colombia' : 'Bogotá, D.C., Colombia'}</p>
          <div class="social-links" style="margin-top:0.85rem;flex-wrap:wrap;gap:0.5rem;">
            <a href="${ED.amazonAuthorSearch}" class="btn-editorial outline" style="padding:0.45rem 0.85rem;font-size:0.78rem;" target="_blank" rel="noopener noreferrer">${ic('amazon', 'rl-icon-xs')} Amazon</a>
            <a href="${ED.googlePlayUrl}" class="btn-editorial outline" style="padding:0.45rem 0.85rem;font-size:0.78rem;" target="_blank" rel="noopener noreferrer">${ic('google-play', 'rl-icon-xs')} Google Play</a>
            <a href="${ED.githubUrl}" class="btn-editorial outline" style="padding:0.45rem 0.85rem;font-size:0.78rem;" target="_blank" rel="noopener noreferrer">${ic('github', 'rl-icon-xs')} GitHub</a>
          </div>
        </div>
      </div>

      <div class="footer-legal-row" aria-label="${isEn ? 'Legal and compliance links' : 'Enlaces legales y de privacidad'}">
        <a href="${isEn ? '/legal/privacy-policy.html' : '/legal/politica-de-privacidad.html'}">${isEn ? 'Privacy Policy' : 'Política de Privacidad'}</a>
        <a href="${isEn ? '/legal/cookies.html' : '/legal/politica-de-cookies.html'}">${isEn ? 'Cookie Policy' : 'Política de Cookies'}</a>
        <a href="${isEn ? '/legal/terms.html' : '/legal/terminos-y-condiciones.html'}">${isEn ? 'Terms of Use' : 'Términos de Uso'}</a>
        <a href="${isEn ? '/juegosmentales/privacy.html' : '/juegosmentales/privacidad.html'}">${isEn ? 'Android App Privacy' : 'Privacidad App Android'}</a>
        <a href="${rssHref}">RSS</a>
        <button type="button" class="footer-legal-btn" data-open-cookie-settings>${ic('sliders', 'rl-icon-xs')} ${isEn ? 'Cookie Settings' : 'Configurar Cookies'}</button>
      </div>

      <div class="footer-bottom">
        <p>&copy; 2026 Ruichis Lab. ${isEn ? 'All rights reserved.' : 'Todos los derechos reservados.'} ${isEn ? 'Bogota, Colombia.' : 'Bogotá, Colombia.'}</p>
      </div>
    </div>
  </footer>

  <button type="button" id="btn-back-to-top" class="btn-back-to-top" aria-label="${isEn ? 'Back to top' : 'Volver arriba'}" title="${isEn ? 'Back to top' : 'Volver arriba'}">${ic('arrow-up', 'rl-icon-sm')}</button>

  <script defer src="/src/js/icons.js"></script>
  ${deferredExtraScripts}
  <script defer src="/src/js/consent-analytics.js"></script>
  <script defer src="/src/js/retention.js"></script>
  <script defer src="/src/js/site.js"></script>
</body>
</html>
`;
}

function renderSectionMarker(num, label) {
  return `<div class="editorial-section-marker"><span class="editorial-section-num">${esc(num)} / ${esc(label)}</span><span class="editorial-section-rule" aria-hidden="true"></span></div>`;
}

function renderAppTrio(lang, interactiveLightbox = false) {
  const isEn = lang === 'en';
  const wrap = (shot, cls, extraW) => {
    const alt = esc(isEn ? shot.altEn : shot.altEs);
    const cap = esc(isEn ? shot.captionEn : shot.captionEs);
    if (interactiveLightbox) {
      const pic = pictureHtml(shot.src, isEn ? shot.altEn : shot.altEs, `width="${extraW}" height="${extraW * 2}" decoding="async"`);
      return `<figure class="trio-phone ${cls}" style="margin:0;"><button type="button" class="phone-frame-btn" data-lightbox-src="${shot.src}" data-lightbox-alt="${alt}" data-lightbox-caption="${cap}" aria-label="${cap}">${pic}</button></figure>`;
    }
    const pic = pictureHtml(shot.src, isEn ? shot.altEn : shot.altEs, `loading="lazy" decoding="async" width="${extraW}" height="${extraW * 2}"`);
    return `<div class="trio-phone ${cls}">${pic}</div>`;
  };
  return `<div class="app-stage-trio">
    ${wrap(JM.screenshots[0], 'left', 148)}
    ${wrap(JM.screenshots[1], 'center', 178)}
    ${wrap(JM.screenshots[2], 'right', 148)}
  </div>`;
}

function renderRetentionNext(lang, items) {
  const isEn = lang === 'en';
  return `<section class="retention-next-strip reveal-on-scroll">
    <span class="editorial-section-num">${isEn ? 'KEEP EXPLORING' : 'SIGUE EXPLORANDO'}</span>
    <div class="retention-next-grid">
      ${items.map((it) => `<a href="${it.href}" class="retention-next-card"${it.external ? ' target="_blank" rel="noopener noreferrer"' : ''}>
        <span class="retention-next-kicker">${esc(it.kicker)}</span>
        <h3>${esc(it.title)}</h3>
        <p>${esc(it.desc)}</p>
      </a>`).join('\n      ')}
    </div>
  </section>`;
}

function renderBookCard(book, lang, featured = false) {
  const isEn = lang === 'en';
  const loc = book[lang];
  const basePath = isEn ? '/books/' : '/libros/';
  const href = `${basePath}${book.id}.html`;
  const searchStr = [loc.titulo, loc.subtitulo, loc.categoriaLabel, loc.sello, loc.sinopsis, book.asin || ''].join(' ').toLowerCase();
  const asinPill = book.asin
    ? `<span class="book-asin-badge">ASIN: ${esc(book.asin)}</span>`
    : `<span class="book-asin-badge">${esc(loc.badgeEspecial)}</span>`;
  const pic = pictureHtml(book.portada, `${loc.titulo} cover`, `loading="lazy" decoding="async" width="${featured ? 280 : 240}" height="${featured ? 420 : 360}"`);

  if (featured) {
    return `
      <article class="book-card is-featured-wide" data-book-id="${book.id}" data-category="${book.categoria}" data-search="${esc(searchStr)}">
        <div class="book-card-media">
          <a href="${href}" class="book-cover-frame book-3d-stage" aria-label="${esc(loc.titulo)}">
            <div class="book-3d-spine"></div>
            <span class="book-lang-pill">${esc(book.idiomaBadge)}</span>
            ${pic}
          </a>
        </div>
        <div class="book-card-body">
          <div class="book-badges-row">
            <span class="book-imprint-tag">${isEn ? 'FEATURED EDITION - ' : 'EDICIÓN DESTACADA - '}${esc(loc.categoriaLabel)}</span>
            ${asinPill}
          </div>
          <h3 class="book-title book-card-title"><a href="${href}">${esc(loc.titulo)}</a></h3>
          <p class="book-subtitle">${esc(loc.subtitulo)}</p>
          <div class="book-specs-row">
            <span class="book-format-badge">${ic('book', 'rl-icon-xs')} ${esc(loc.formato)}</span>
            <span class="book-author-badge">${isEn ? 'Language:' : 'Idioma:'} <strong>${esc(loc.idioma)}</strong></span>
          </div>
          <p class="book-synopsis book-card-desc">${esc(loc.sinopsis)}</p>
          <div class="book-card-actions">
            <a href="${href}" class="btn-book-detail">${ic('file-text', 'rl-icon-xs')} ${isEn ? 'Details & Excerpt' : 'Ficha y Extracto'}</a>
            <a href="${esc(book.amazonUrl)}" target="_blank" rel="noopener noreferrer" class="btn-book-amazon">${ic('amazon', 'rl-icon-xs')} ${isEn ? 'View on Amazon' : 'Ver en Amazon'}</a>
            <a href="${isEn ? '/guides/how-to-play-sudoku.html' : '/guias/como-jugar-sudoku.html'}" class="btn-puzzle-tool" style="text-decoration:none;">${ic('grid-sudoku', 'rl-icon-xs')} ${isEn ? 'Strategy Guide' : 'Guía Sudoku'}</a>
          </div>
        </div>
      </article>`;
  }

  return `
      <article class="book-card" data-book-id="${book.id}" data-category="${book.categoria}" data-search="${esc(searchStr)}">
        <div class="book-card-body">
          <div class="book-card-columns">
            <div class="book-cover-col">
              <a href="${href}" class="book-cover-frame book-3d-stage" aria-label="${esc(loc.titulo)}">
                <div class="book-3d-spine"></div>
                <span class="book-lang-pill">${esc(book.idiomaBadge)}</span>
                ${pic}
              </a>
            </div>
            <div class="book-meta-col">
              <div class="book-badges-row">
                <span class="book-imprint-tag">${esc(loc.categoriaLabel)}</span>
                ${asinPill}
              </div>
              <h3 class="book-title"><a href="${href}">${esc(loc.titulo)}</a></h3>
              <p class="book-subtitle">${esc(loc.subtitulo)}</p>
              <div class="book-specs-row">
                <span class="book-format-badge">${ic('book', 'rl-icon-xs')} ${esc(loc.formato)}</span>
                <span class="book-author-badge">${isEn ? 'Language:' : 'Idioma:'} <strong>${esc(loc.idioma)}</strong></span>
              </div>
              <p class="book-synopsis">${esc(loc.sinopsis)}</p>
              <div class="book-card-actions">
                <a href="${href}" class="btn-book-detail">${ic('file-text', 'rl-icon-xs')} ${isEn ? 'Details & Excerpt' : 'Ficha y Extracto'}</a>
                <a href="${esc(book.amazonUrl)}" target="_blank" rel="noopener noreferrer" class="btn-book-amazon">${ic('amazon', 'rl-icon-xs')} ${isEn ? 'View on Amazon' : 'Ver en Amazon'}</a>
              </div>
            </div>
          </div>
        </div>
      </article>`;
}

// ============================================================================
// 1. HOME PAGES (/ and /es/)
// ============================================================================
function buildHome(lang) {
  const isEn = lang === 'en';
  const baseBook = isEn ? '/books/' : '/libros/';
  const firstBook = LIBROS[0];
  const firstLoc = firstBook[lang];

  const autoDetectHead = isEn
    ? `<script>
    (function(){
      try {
        var h = location.hash || '';
        var hashMap = {
          '#gimnasio-mental': '/mental-gym/',
          '#sudoku': '/games/free-online-sudoku.html',
          '#sopa': '/games/free-word-search.html',
          '#enciclopedia-ia': '/courses/',
          '#cursos-ia': '/courses/',
          '#contacto': '/contact/',
          '#ruichis-lock': '/software/ruichis-lock.html',
          '#filosofia': '/about/',
          '#herramientas-web': '/software/'
        };
        if (hashMap[h]) { location.replace(hashMap[h]); return; }
        if (h === '#privacy' || location.search.indexOf('privacy') !== -1) { location.replace('/software/book-ranker.html'); return; }
        var ua = navigator.userAgent || '';
        if (/bot|crawl|spider|slurp|bingpreview|googlebot|duckduckbot|baiduspider|yandex|facebookexternalhit|twitterbot|linkedinbot/i.test(ua)) return;
        if (location.search.indexOf('lang=') !== -1) return;
        var pref = localStorage.getItem('ruichis_lang_pref');
        if (pref === 'en') return;
        var navLang = (navigator.language || (navigator.languages && navigator.languages[0]) || '').toLowerCase();
        if (pref === 'es' || (!pref && navLang.indexOf('es') === 0)) {
          if (!h || h === '#') location.replace('/es/');
        }
      } catch (e) {}
    })();
  </script>`
    : `<script>
    (function(){
      try {
        var h = location.hash || '';
        var hashMap = {
          '#gimnasio-mental': '/gimnasio-mental/',
          '#sudoku': '/juegos/sudoku-online-gratis.html',
          '#sopa': '/juegos/sopas-de-letras-gratis.html',
          '#enciclopedia-ia': '/cursos/',
          '#cursos-ia': '/cursos/',
          '#contacto': '/contacto/',
          '#ruichis-lock': '/es/software/ruichis-lock.html',
          '#filosofia': '/estudio/',
          '#herramientas-web': '/es/software/'
        };
        if (hashMap[h]) { location.replace(hashMap[h]); }
      } catch (e) {}
    })();
  </script>`;

  const thumbs = LIBROS.map(
    (b, idx) => `<button type="button" class="showcase-thumb${idx === 0 ? ' active' : ''}" data-showcase-idx="${idx}" data-webp="${esc(webpSibling(b.portada))}" title="${esc(b[lang].titulo)}">${pictureHtml(b.portada, b[lang].titulo, 'loading="lazy" width="60" height="90"')}</button>`
  ).join('\n            ');

  const bodyHtml = `
    <div class="editorial-home-wrapper">
      <section id="hero-editorial" class="hero-editorial">
        <div class="container">
          <div class="hero-editorial-grid">
            <div class="hero-copy-col">
              <div class="hero-kicker">
                <span>${isEn ? 'INDEPENDENT STUDIO - BOOKS, LOGIC & OFFLINE APPS' : 'ESTUDIO EDITORIAL - LIBROS, LÓGICA Y APPS OFFLINE'}</span>
              </div>
              <h1 class="hero-headline">
                ${isEn
                  ? 'Sharp Minds Need <span class="gold-italic">Calm Tools</span> and Better Puzzles.'
                  : 'Mentes Lúcidas Necesitan <span class="gold-italic">Herramientas Limpias</span> y Retos Reales.'}
              </h1>
              <p class="hero-lead">
                ${isEn
                  ? 'Deep-focus books, large-print puzzle editions like <strong>The Big Book of Sudoku</strong>, ad-free web games, and the offline Android suite <strong>Ruichis Lab: Mental Games</strong>.'
                  : 'Libros de foco profundo, ediciones impresas como <strong>The Big Book of Sudoku</strong>, juegos web sin anuncios y la app Android offline <strong>Ruichis Lab: Juegos mentales</strong>.'}
              </p>
              <div class="hero-actions">
                <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="btn-editorial primary">${ic('grid-sudoku', 'rl-icon-sm')} ${isEn ? 'Play Free Sudoku' : 'Jugar Sudoku Gratis'}</a>
                <a href="${baseBook}" class="btn-editorial outline">${ic('books', 'rl-icon-sm')} ${isEn ? 'Explore 5 Books' : 'Ver 5 Libros'}</a>
              </div>
              <div class="hero-proof-strip">
                <span class="hero-proof-item">${ic('book', 'rl-icon-xs')} ${isEn ? '5 Amazon Books' : '5 Libros en Amazon'}</span>
                <span class="hero-proof-item">${ic('wifi-off', 'rl-icon-xs')} ${isEn ? '6 MB Offline Android App' : 'App Android 6 MB Offline'}</span>
                <span class="hero-proof-item">${ic('shield-lock', 'rl-icon-xs')} ${isEn ? 'Zero Ads & Tracking' : 'Cero Anuncios'}</span>
                <span class="hero-proof-item">${ic('graduation-cap', 'rl-icon-xs')} ${isEn ? '30 Free AI Courses' : '30 Cursos Gratis IA'}</span>
              </div>
            </div>

            <aside class="hero-showcase-box" aria-label="${isEn ? 'Featured Book Showcase' : 'Vitrina Editorial'}">
              <div class="showcase-header">
                <span class="showcase-badge" id="showcase-badge">${esc(firstLoc.badgeEspecial)}</span>
                <div class="showcase-nav-arrows">
                  <span class="topbar-badge" id="showcase-lang">${esc(firstBook.idiomaBadge)} - KDP</span>
                  <button type="button" class="showcase-arrow-btn" id="showcase-prev-btn" aria-label="${isEn ? 'Previous book' : 'Libro anterior'}">${ic('chevron-left', 'rl-icon-sm')}</button>
                  <button type="button" class="showcase-arrow-btn" id="showcase-next-btn" aria-label="${isEn ? 'Next book' : 'Siguiente libro'}">${ic('chevron-right', 'rl-icon-sm')}</button>
                </div>
              </div>
              <div class="showcase-main">
                <a href="${baseBook}${firstBook.id}.html" class="showcase-cover-wrap book-3d-stage" id="showcase-cover-trigger">
                  <div class="book-3d-spine"></div>
                  ${pictureHtml(firstBook.portada, `${firstLoc.titulo} cover`, 'id="showcase-cover-img" width="180" height="270" fetchpriority="high"')}
                </a>
                <div class="showcase-info">
                  <h2 id="showcase-title" style="font-size:1.4rem;margin-bottom:0.35rem;">${esc(firstLoc.titulo)}</h2>
                  <div class="showcase-author" id="showcase-author">${esc(firstLoc.autor)} - ${esc(firstLoc.categoriaLabel)}</div>
                  <p class="showcase-desc" id="showcase-desc">${esc(firstLoc.descripcionCorta)}</p>
                  <div class="showcase-actions">
                    <a href="${baseBook}${firstBook.id}.html" class="btn-book-detail" id="showcase-btn-ficha">${ic('file-text', 'rl-icon-xs')} ${isEn ? 'Details' : 'Ver Ficha'}</a>
                    <a id="showcase-btn-amazon" href="${esc(firstBook.amazonUrl)}" target="_blank" rel="noopener noreferrer" class="btn-book-amazon">${ic('amazon', 'rl-icon-xs')} Amazon</a>
                  </div>
                </div>
              </div>
              <div class="showcase-thumbs" id="showcase-thumbs-container" aria-label="${isEn ? 'Select book' : 'Seleccionar libro'}">
                ${thumbs}
              </div>
            </aside>
          </div>
        </div>
      </section>

      <section id="daily-ritual" class="daily-ritual-band">
        <div class="container">
          ${renderSectionMarker('01', isEn ? 'DAILY RITUAL' : 'RITUAL DIARIO')}
          <div class="daily-ritual-card reveal-on-scroll">
            <div>
              <div class="ritual-date-tag">${ic('calendar', 'rl-icon-xs')} <span id="ritual-today-date">${TODAY}</span> - ${isEn ? 'STREAK:' : 'RACHA:'} <span id="ritual-streak-val">0 ${isEn ? 'days' : 'días'}</span></div>
              <h2 class="section-heading" style="margin-bottom:0.6rem;">${isEn ? '60-Second Focus Warm-Up' : 'Calentamiento Mental de 60 Segundos'}</h2>
              <p class="section-sub" style="margin-top:0;">${isEn
                ? 'Start your session right here with today\'s unique 4x4 Mini Sudoku. Progress stays privately in your browser so every visit picks up your streak.'
                : 'Arranca tu sesión aquí mismo con el Mini Sudoku 4x4 único de hoy. Tu progreso y racha se guardan de forma privada en tu navegador.'}</p>
              <div class="ritual-checklist">
                <a href="#daily-ritual" class="ritual-check-row" id="ritual-row-mini">
                  <span class="ritual-check-left"><span class="ritual-status-dot"></span>${isEn ? 'Daily 4x4 Mini Sudoku' : 'Mini Sudoku 4x4 del Día'}</span>
                  <span class="ritual-status-meta" id="ritual-meta-mini">${isEn ? '60 SEC' : '60 SEG'}</span>
                </a>
                <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="ritual-check-row" id="ritual-row-sudoku">
                  <span class="ritual-check-left"><span class="ritual-status-dot"></span>${isEn ? 'Full 9x9 Daily Sudoku' : 'Sudoku 9x9 Reto del Día'}</span>
                  <span class="ritual-status-meta" id="ritual-meta-sudoku">${isEn ? 'PLAY 9x9' : 'JUGAR 9x9'}</span>
                </a>
                <a href="${isEn ? '/courses/' : '/cursos/'}" class="ritual-check-row" id="ritual-row-ia">
                  <span class="ritual-check-left"><span class="ritual-status-dot"></span>${isEn ? 'AI Courses Progress' : 'Progreso Cursos IA'}</span>
                  <span class="ritual-status-meta" id="ritual-meta-ia">0 / 30</span>
                </a>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:0.75rem;">
                <a href="${isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html'}" class="btn-editorial outline" style="padding:0.65rem 1.15rem;font-size:0.84rem;">${ic('search-grid', 'rl-icon-xs')} ${isEn ? 'Word Search Pro' : 'Sopas de Letras Pro'}</a>
                <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="btn-editorial emerald" style="padding:0.65rem 1.15rem;font-size:0.84rem;">${ic('play', 'rl-icon-xs')} ${isEn ? 'Full 9x9 Sudoku' : 'Sudoku 9x9 Completo'}</a>
              </div>
            </div>

            <div class="mini-sudoku-shell" aria-label="${isEn ? 'Daily 4x4 Mini Sudoku' : 'Mini Sudoku 4x4 del día'}">
              <div class="mini-sudoku-topbar">
                <span>${isEn ? 'MINI SUDOKU 4x4' : 'MINI SUDOKU 4x4'}</span>
                <span class="mini-sudoku-timer">${ic('clock', 'rl-icon-xs')} <span id="mini-sudoku-timer">00:00</span></span>
              </div>
              <div id="mini-sudoku-grid" class="mini-sudoku-grid"></div>
              <div class="mini-sudoku-pad" role="group" aria-label="${isEn ? 'Digit pad' : 'Teclado numérico'}">
                <button type="button" class="mini-pad-btn" data-mini-digit="1">1</button>
                <button type="button" class="mini-pad-btn" data-mini-digit="2">2</button>
                <button type="button" class="mini-pad-btn" data-mini-digit="3">3</button>
                <button type="button" class="mini-pad-btn" data-mini-digit="4">4</button>
                <button type="button" class="mini-pad-btn" data-mini-digit="0" aria-label="${isEn ? 'Clear cell' : 'Borrar celda'}">${ic('eraser', 'rl-icon-sm')}</button>
              </div>
              <div id="mini-sudoku-msg" class="mini-sudoku-msg">${isEn ? 'Tap an empty cell and enter 1-4.' : 'Toca una celda vacía e ingresa 1-4.'}</div>
              <div id="mini-sudoku-done" class="mini-sudoku-done" hidden>
                <div style="display:flex;flex-wrap:wrap;gap:0.5rem;justify-content:center;">
                  <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="btn-editorial emerald" style="padding:0.55rem 0.95rem;font-size:0.78rem;">${isEn ? 'Try 9x9 Daily' : 'Probar 9x9'}</a>
                  <a href="${baseBook}the-big-book-of-sudoku.html" class="btn-editorial outline" style="padding:0.55rem 0.95rem;font-size:0.78rem;">${isEn ? '320-Puzzle Book' : 'Libro 320 Puzzles'}</a>
                  <button type="button" class="btn-puzzle-tool" id="mini-sudoku-reset">${ic('refresh', 'rl-icon-xs')}</button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="catalogo-libros" class="editorial-section">
        <div class="container">
          ${renderSectionMarker('02', isEn ? 'PUBLISHED EDITIONS' : 'EDICIONES PUBLICADAS')}
          <div class="section-header-editorial">
            <div>
              <h2 class="section-heading">${isEn ? 'Books Built for Real Focus' : 'Libros de Foco y Retos en Amazon'}</h2>
              <p class="section-sub">${isEn
                ? 'Five independent editions on Amazon: progressive Sudoku puzzles, themed word search volumes, and asymmetric productivity.'
                : 'Cinco obras independientes en Amazon: Sudoku progresivo, colecciones de sopas de letras y productividad asimétrica.'}</p>
            </div>
            <a href="${baseBook}" class="btn-editorial outline" style="flex-shrink:0;">${ic('books', 'rl-icon-sm')} ${isEn ? 'Full Catalog (5)' : 'Catálogo Completo (5)'}</a>
          </div>
          <div class="books-grid home-books-grid reveal-on-scroll">
            ${renderBookCard(LIBROS[0], lang, true)}
            ${LIBROS.slice(1).map((b) => renderBookCard(b, lang, false)).join('\n')}
          </div>
        </div>
      </section>

      <section id="gimnasio-mental" class="editorial-section gimnasio-mental-section">
        <div class="container">
          ${renderSectionMarker('03', isEn ? 'ANDROID & MENTAL GYM' : 'ANDROID Y GIMNASIO MENTAL')}
          <div class="home-app-banner reveal-on-scroll" style="margin-top:0;margin-bottom:2rem;">
            <div>
              <span class="section-kicker">${isEn ? 'NEW ON GOOGLE PLAY - ANDROID' : 'NUEVO EN GOOGLE PLAY - ANDROID'}</span>
              <h2 class="section-heading" style="margin-bottom:0.65rem;">${isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales'}</h2>
              <p style="color:var(--text-secondary);line-height:1.68;max-width:none;">${isEn
                ? 'Four classic strategy and logic games inside one ~6 MB offline Android app: Three.js 3D Chess, 3D Checkers, Sudoku Pro, and Word Search across 5 languages. Zero ads, zero tracking, zero INTERNET permission.'
                : 'Cuatro clásicos de estrategia y lógica en una app Android de ~6 MB que funciona 100% sin conexión: Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras en 5 idiomas. Cero anuncios y cero rastreo.'}</p>
              <div class="app-spec-pills">
                <span class="app-spec-pill">${ic('wifi-off', 'rl-icon-xs')} 100% Offline</span>
                <span class="app-spec-pill">${ic('shield-lock', 'rl-icon-xs')} ${isEn ? 'Zero Ads' : 'Sin Anuncios'}</span>
                <span class="app-spec-pill">${ic('download', 'rl-icon-xs')} ~6 MB</span>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:0.75rem;">
                <a href="${ED.googlePlayUrl}" target="_blank" rel="noopener noreferrer" class="btn-google-play">${ic('google-play', 'rl-icon-sm')} ${isEn ? 'Get it on Google Play' : 'Descargar en Google Play'}</a>
                <a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}" class="btn-editorial outline">${ic('smartphone', 'rl-icon-sm')} ${isEn ? 'See Screenshots' : 'Ver Capturas'}</a>
              </div>
            </div>
            ${renderAppTrio(lang, false)}
          </div>

          <div class="gym-hub-grid reveal-on-scroll" style="margin-bottom:0;grid-template-columns:repeat(auto-fit, minmax(min(290px, 100%), 1fr));">
            <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="gym-hub-card" style="text-decoration:none;">
              <div class="hub-card-header">
                <span class="hub-card-badge">${isEn ? 'PURE LOGIC - 9x9' : 'LÓGICA PURA - 9x9'}</span>
                <span class="hub-card-icon">${ic('grid-sudoku', 'rl-icon-lg')}</span>
              </div>
              <h3 class="hub-card-title">${isEn ? 'Sudoku Master Online' : 'Sudoku Maestro Online'}</h3>
              <p class="hub-card-desc">${isEn ? 'Daily Challenge, 4 difficulty levels, pencil notes, auto-candidates, 3-lives mode, logical hints, and clean printing.' : 'Reto del Día, 4 niveles, notas a lápiz, auto-candidatos, modo 3 vidas, pistas lógicas e impresión limpia.'}</p>
              <div class="hub-card-tags"><span>${isEn ? 'No Ads' : 'Sin Anuncios'}</span><span>${isEn ? 'Play Free' : 'Jugar Gratis'}</span></div>
            </a>

            <a href="${isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html'}" class="gym-hub-card" style="text-decoration:none;">
              <div class="hub-card-header">
                <span class="hub-card-badge">${isEn ? '8 DIRECTIONS - 5 THEMES' : '8 DIRECCIONES - 5 TEMAS'}</span>
                <span class="hub-card-icon">${ic('search-grid', 'rl-icon-lg')}</span>
              </div>
              <h3 class="hub-card-title">${isEn ? 'Word Search Pro' : 'Sopas de Letras Pro'}</h3>
              <p class="hub-card-desc">${isEn ? '12x12 to 16x16 grids, Daily Puzzle, curated glossary definitions, vector selection overlay, and printable sheets.' : 'Tableros 12x12 a 16x16, Sopa del Día, glosario editorial, trazado vectorial y hojas imprimibles.'}</p>
              <div class="hub-card-tags"><span>${isEn ? '100+ Words' : '100+ Palabras'}</span><span>${isEn ? 'Play Free' : 'Jugar Gratis'}</span></div>
            </a>
          </div>
        </div>
      </section>

      <section id="ecosistema-digital" class="editorial-section" style="border-bottom:none;">
        <div class="container">
          ${renderSectionMarker('04', isEn ? 'FREE AI COURSES & SOFTWARE' : 'CURSOS GRATIS IA Y SOFTWARE')}
          <div id="daily-ia-spotlight" class="daily-read-card reveal-on-scroll">
            <div>
              <span class="section-kicker">${isEn ? "TODAY'S FEATURED LESSON · ZERO TO RESEARCH" : 'LECCIÓN DESTACADA DE HOY · DE CERO A INVESTIGACIÓN'}</span>
              <div id="daily-ia-meta" style="font-family:var(--font-mono);font-size:0.74rem;color:var(--text-muted);margin-bottom:0.45rem;">${esc(isEn ? 'Lesson 01 - ' + IA_ARTS[0].categoriaLabelEn + ' - ' + IA_ARTS[0].tiempoLecturaEn : 'Lección 01 - ' + IA_ARTS[0].categoriaLabel + ' - ' + IA_ARTS[0].tiempoLectura)}</div>
              <h2 id="daily-ia-title" style="font-size:clamp(1.5rem,2.6vw,2.1rem);margin-bottom:0.65rem;">${esc(isEn ? IA_ARTS[0].tituloEn : IA_ARTS[0].titulo)}</h2>
              <p id="daily-ia-desc" style="color:var(--text-secondary);line-height:1.68;max-width:none;margin-bottom:1.25rem;">${esc(isEn ? IA_ARTS[0].resumenEn : IA_ARTS[0].resumen)}</p>
              <div style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;">
                <a id="daily-ia-cta" href="${isEn ? '/courses/' + IA_ARTS[0].enId + '.html' : '/cursos/' + IA_ARTS[0].id + '.html'}" class="btn-editorial primary">${ic('graduation-cap', 'rl-icon-sm')} ${isEn ? 'Start from Zero — Free' : 'Empezar Desde Cero — Gratis'}</a>
                <a id="daily-ia-resume" href="#" class="btn-editorial outline" hidden></a>
                <a href="${isEn ? '/courses/' : '/cursos/'}" class="topbar-link" style="text-decoration:none;">${isEn ? 'Explore all 30 free lessons' : 'Ver las 30 lecciones gratis'} ${ic('arrow-right', 'rl-icon-xs')}</a>
              </div>
            </div>
            <div>
              <div style="font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);font-weight:700;margin-bottom:0.55rem;letter-spacing:0.08em;">${isEn ? 'YOUR ACADEMY PROGRESS' : 'TU PROGRESO EN LOS CURSOS'}</div>
              <div class="ia-progress-track" style="height:9px;margin-bottom:0.65rem;"><div id="home-ia-progress-fill" class="ia-progress-fill"></div></div>
              <div id="home-ia-progress-text" style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-secondary);">0 / 30 ${isEn ? 'lessons completed' : 'lecciones completadas'}</div>
            </div>
          </div>

          <div class="digital-lab-grid reveal-on-scroll" style="grid-template-columns:repeat(auto-fit, minmax(min(300px, 100%), 1fr));">
            <article class="lab-tool-card">
              <div>
                <span class="lab-tool-badge">MICROSOFT STORE - WINDOWS</span>
                <h3>Ruichis Lock (AES-256)</h3>
                <p>${isEn ? 'Zero-knowledge desktop encryption vault using AES-256 to protect manuscripts, notes, and sensitive files on Windows 10 and 11.' : 'Bóveda de cifrado AES-256 para proteger manuscritos y archivos confidenciales en Windows 10 y 11 sin servidores externos.'}</p>
              </div>
              <div style="margin-top:1rem;"><a href="${isEn ? '/software/ruichis-lock.html' : '/es/software/ruichis-lock.html'}" class="btn-book-detail">${ic('lock', 'rl-icon-xs')} ${isEn ? 'View Specifications' : 'Ver Detalles y Descarga'}</a></div>
            </article>
            <article class="lab-tool-card">
              <div>
                <span class="lab-tool-badge">CHROME EXTENSION - AMAZON KDP</span>
                <h3>RuichisLab Book Ranker</h3>
                <p>${isEn ? '100% local browser utility for Amazon KDP authors to estimate royalties, printing costs, and BSR performance privately.' : 'Extensión 100% local para autores de Amazon KDP que estima regalías netas, impresión y BSR con total privacidad.'}</p>
              </div>
              <div style="margin-top:1rem;"><a href="${isEn ? '/software/book-ranker.html' : '/es/software/book-ranker.html'}" class="btn-book-detail">${ic('shield-lock', 'rl-icon-xs')} ${isEn ? 'Details & Privacy' : 'Detalles y Privacidad'}</a></div>
            </article>
          </div>
        </div>
      </section>
    </div>`;

  const ld = [
    orgJsonLd(),
    {
      '@type': 'WebSite',
      '@id': `${SITE}/#website`,
      url: `${SITE}/`,
      name: 'Ruichis Lab',
      inLanguage: lang,
      publisher: { '@id': `${SITE}/#organization` },
      potentialAction: {
        '@type': 'SearchAction',
        target: {
          '@type': 'EntryPoint',
          urlTemplate: `${SITE}/${isEn ? 'courses' : 'cursos'}/?q={search_term_string}`
        },
        'query-input': 'required name=search_term_string'
      }
    },
    {
      '@type': 'ItemList',
      name: isEn ? 'Ruichis Lab Books Catalog' : 'Catálogo de Libros de Ruichis Lab',
      itemListElement: LIBROS.map((b, i) => ({
        '@type': 'ListItem',
        position: i + 1,
        url: `${SITE}${baseBook}${b.id}.html`,
        name: b[lang].titulo
      }))
    }
  ];

  writeFile(
    isEn ? 'index.html' : 'es/index.html',
    renderShell({
      lang,
      enPath: '/',
      esPath: '/es/',
      title: isEn
        ? 'Ruichis Lab | Sudoku Book, Free Puzzles & Offline App'
        : 'Ruichis Lab | Libros, Sudoku Gratis y App Juegos mentales',
      description: isEn
        ? 'Explore The Big Book of Sudoku (320 puzzles), Asymmetric Productivity, ad-free web games, the 6 MB offline Android app, and 30 free AI courses.'
        : 'Descubre The Big Book of Sudoku, Productividad Asimétrica, juegos web gratis sin anuncios, app Android Juegos mentales y 30 cursos gratis de IA.',
      ogImage: isEn ? OG_EN : OG_ES,
      ogImageAlt: isEn ? 'Ruichis Lab — Books, Puzzles & Offline Apps' : 'Ruichis Lab — Libros, Juegos y Apps Offline',
      preloadImage: firstBook.portada,
      activeNav: 'home',
      jsonLdGraph: ld,
      bodyHtml,
      extraHead: autoDetectHead,
      extraScripts: '<script src="/src/js/catalogo-datos.js"></script>\n  <script src="/src/js/enciclopedia-datos.js"></script>',
      changefreq: 'weekly',
      priority: isEn ? '1.0' : '0.95'
    })
  );
}

// ============================================================================
// 2. BOOKS CATALOG (/books/ & /libros/) + 10 INDIVIDUAL BOOK PAGES
// ============================================================================
function buildBooks(lang) {
  const isEn = lang === 'en';
  const basePath = isEn ? '/books/' : '/libros/';
  const otherBase = isEn ? '/libros/' : '/books/';

  const prodCount = LIBROS.filter((b) => b.categoria === 'productividad').length;
  const puzzleCount = LIBROS.filter((b) => b.categoria === 'pasatiempos').length;

  const bcCatalog = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Books' : 'Libros', url: basePath }
  ];

  const catalogBody = `
    ${renderBreadcrumbHtml(bcCatalog)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'AMAZON KDP - PAPERBACK & KINDLE' : 'AMAZON KDP - TAPA BLANDA Y KINDLE'}</span>
        <h1>${isEn ? 'Books Catalog by Ruichis Lab' : 'Catálogo de Libros de Ruichis Lab'}</h1>
        <p class="subpage-lead">${isEn
          ? 'Five independent titles designed for deep focus and screen-free brain training, including The Big Book of Sudoku (320 progressive puzzles), Asymmetric Productivity (EN/ES), and the Letters & Challenges word search series.'
          : 'Cinco publicaciones independientes para el foco profundo y el entrenamiento mental sin pantallas, incluyendo The Big Book of Sudoku (320 sudokus), Productividad Asimétrica (ES/EN) y la Colección Letras y Retos.'}</p>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <div class="catalog-controls">
          <div class="filter-pills" id="catalog-filter-pills" role="tablist">
            <button type="button" class="filter-pill active" data-filter="todos">${isEn ? `All Books (${LIBROS.length})` : `Todos los Libros (${LIBROS.length})`}</button>
            <button type="button" class="filter-pill" data-filter="pasatiempos">${isEn ? `Puzzles & Sudoku (${puzzleCount})` : `Sudoku y Pasatiempos (${puzzleCount})`}</button>
            <button type="button" class="filter-pill" data-filter="productividad">${isEn ? `Asymmetric Productivity (${prodCount})` : `Productividad Asimétrica (${prodCount})`}</button>
          </div>
          <div class="catalog-search-wrap">
            <span class="catalog-search-icon">${ic('search', 'rl-icon-xs')}</span>
            <input type="search" id="catalog-search-input" class="catalog-search-input" placeholder="${isEn ? 'Search title, ASIN, or topic...' : 'Buscar título, ASIN o tema...'}" aria-label="${isEn ? 'Search books' : 'Buscar libros'}">
          </div>
        </div>
        <p id="catalog-results-count" style="font-family:var(--font-mono);font-size:0.78rem;color:var(--text-muted);margin-bottom:1.25rem;"></p>
        <div class="books-grid" id="catalog-books-grid">
          ${LIBROS.map((b) => renderBookCard(b, lang)).join('\n')}
        </div>
        <div id="catalog-empty-state" class="ia-empty-state" hidden>
          <h3>${isEn ? 'No books match your search' : 'No se encontraron libros'}</h3>
          <button type="button" class="btn-editorial outline" id="btn-reset-catalog-filter" style="margin-top:0.85rem;">${isEn ? 'Show All Books' : 'Ver Todos los Libros'}</button>
        </div>
      </div>
    </section>`;

  writeFile(
    isEn ? 'books/index.html' : 'libros/index.html',
    renderShell({
      lang,
      enPath: '/books/',
      esPath: '/libros/',
      title: isEn
        ? 'Books on Amazon: Sudoku & Productivity | Ruichis Lab'
        : 'Libros en Amazon: Sudoku y Productividad | Ruichis Lab',
      description: isEn
        ? 'Browse 5 Ruichis Lab books on Amazon: The Big Book of Sudoku (320 puzzles), Asymmetric Productivity (EN/ES), and 100 Grandes Sopas de Letras.'
        : 'Catálogo de 5 libros en Amazon: The Big Book of Sudoku (320 retos), Productividad Asimétrica (ES/EN) y 100 Grandes Sopas de Letras (Vol. I y II).',
      ogImage: isEn ? OG_EN : OG_ES,
      activeNav: 'books',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(bcCatalog),
        {
          '@type': 'CollectionPage',
          name: isEn ? 'Ruichis Lab Books Catalog' : 'Catálogo de Libros de Ruichis Lab',
          url: `${SITE}${basePath}`,
          inLanguage: lang
        }
      ],
      bodyHtml: catalogBody,
      changefreq: 'monthly',
      priority: '0.85'
    })
  );

  // Individual Book Pages
  for (const book of LIBROS) {
    const loc = book[lang];
    const bookPath = `${basePath}${book.id}.html`;
    const counterpartPath = `${otherBase}${book.id}.html`;
    const imgAbs = `${SITE}${book.portada}`;
    const altCover = book.portadaWrap || book.portadaAlternativa || null;
    const altLabel = book.portadaWrap
      ? (isEn ? 'View Full KDP Wrap Cover' : 'Ver Cubierta Completa KDP')
      : (isEn ? 'View Alternate Cover' : 'Ver Portada Alternativa');

    const gameUrl = book.juegoRelacionado && book.juegoRelacionado.tipo === 'sopa'
      ? (isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html')
      : (isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html');
    const gameLabel = book.juegoRelacionado && book.juegoRelacionado.tipo === 'sopa'
      ? (isEn ? 'Play Free Word Search' : 'Jugar Sopa de Letras Gratis')
      : (isEn ? 'Play Free Sudoku Online' : 'Jugar Sudoku Online Gratis');

    const bc = [
      { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
      { name: isEn ? 'Books' : 'Libros', url: basePath },
      { name: loc.titulo, url: bookPath }
    ];

    const bodyHtml = `
      ${renderBreadcrumbHtml(bc)}
      <section class="book-detail-section">
        <div class="container">
          <div class="book-detail-grid">
            <div class="book-detail-cover-col">
              <div class="book-detail-cover-frame">
                ${pictureHtml(book.portada, `${loc.titulo} cover`, 'id="book-detail-cover-img" width="320" height="480" fetchpriority="high"')}
              </div>
              ${altCover
                ? `<button type="button" class="btn-puzzle-tool" id="btn-toggle-wrap-cover" data-main-src="${esc(book.portada)}" data-alt-src="${esc(altCover)}" data-main-webp="${esc(webpSibling(book.portada))}" data-alt-webp="${esc(webpSibling(altCover))}" data-alt-label="${esc(altLabel)}" style="width:100%;justify-content:center;">${ic('book', 'rl-icon-sm')} ${esc(altLabel)}</button>`
                : ''}
              <div class="book-detail-meta-box">
                <div><strong>${isEn ? 'AUTHOR:' : 'AUTOR:'}</strong> ${esc(loc.autor)}</div>
                <div><strong>${isEn ? 'SERIES:' : 'COLECCIÓN:'}</strong> ${esc(loc.sello)}</div>
                <div><strong>${isEn ? 'LANGUAGE:' : 'IDIOMA:'}</strong> ${esc(loc.idioma)}</div>
                <div><strong>${isEn ? 'FORMAT:' : 'FORMATO:'}</strong> ${esc(loc.formato)}</div>
                ${book.asin ? `<div><strong>ASIN:</strong> ${esc(book.asin)}</div>` : ''}
              </div>
            </div>

            <div>
              <span class="section-kicker">${esc(loc.categoriaLabel)} - ${esc(loc.badgeEspecial)}</span>
              <h1 style="font-size:clamp(2rem,3.6vw,2.9rem);line-height:1.15;margin-bottom:0.5rem;">${esc(loc.titulo)}</h1>
              <p style="font-size:1.1rem;color:var(--primary-color);font-weight:600;max-width:none;margin-bottom:1.1rem;">${esc(loc.subtitulo)}</p>
              <p style="font-size:1rem;color:var(--text-secondary);line-height:1.75;max-width:none;">${esc(loc.sinopsis)}</p>

              <div class="book-detail-actions">
                <a href="${esc(book.amazonUrl)}" target="_blank" rel="noopener noreferrer" class="btn-editorial primary">${ic('amazon', 'rl-icon-sm')} ${isEn ? 'Buy on Amazon' : 'Comprar en Amazon'}</a>
                <a href="${gameUrl}" class="btn-editorial emerald">${ic(book.juegoRelacionado.tipo === 'sopa' ? 'search-grid' : 'grid-sudoku', 'rl-icon-sm')} ${gameLabel}</a>
                <a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}" class="btn-editorial outline">${ic('android', 'rl-icon-sm')} ${isEn ? 'Android App' : 'App Android'}</a>
              </div>

              <h2>${isEn ? 'What is included' : 'Qué incluye esta edición'}</h2>
              <ul class="book-detail-features">
                ${loc.caracteristicas.map((c) => `<li>${ic('check-circle', 'rl-icon-sm')}<span>${esc(c)}</span></li>`).join('\n                ')}
              </ul>

              <div class="book-detail-excerpt">
                <span class="section-kicker" style="margin-bottom:0.25rem;">${esc(loc.extractoTitulo)}</span>
                <blockquote>${esc(loc.extracto)}</blockquote>
              </div>

              <section style="margin-top:2.75rem;padding-top:1.75rem;border-top:1px solid var(--border-subtle);">
                <h2>${isEn ? 'More books from Ruichis Lab' : 'Otros libros de Ruichis Lab'}</h2>
                <div class="digital-lab-grid" style="margin-top:1rem;">
                  ${LIBROS.filter((b) => b.id !== book.id)
                    .map((b) => `<a href="${basePath}${b.id}.html" class="lab-tool-card" style="text-decoration:none;color:inherit;"><span class="lab-tool-badge">${esc(b.idiomaBadge)} - ${esc(b[lang].categoriaLabel)}</span><h3 style="font-size:1.05rem;margin-bottom:0.35rem;">${esc(b[lang].titulo)}</h3><p style="font-size:0.84rem;color:var(--text-secondary);margin:0;">${esc(b[lang].descripcionCorta)}</p></a>`)
                    .join('\n                  ')}
                </div>
              </section>
            </div>
          </div>
          ${renderRetentionNext(lang, [
            { href: gameUrl, kicker: isEn ? 'TRY IT FREE ONLINE' : 'PRUÉBALO GRATIS ONLINE', title: gameLabel, desc: isEn ? 'Jump straight into the browser edition with zero ads or downloads.' : 'Juega directamente desde el navegador sin anuncios ni descargas.' },
            { href: isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html', kicker: isEn ? 'ANDROID OFFLINE APP' : 'APP ANDROID OFFLINE', title: isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales', desc: isEn ? 'Carry 3D Chess, 3D Checkers, Sudoku Pro, and Word Search offline (~6 MB).' : 'Lleva Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras sin conexión (~6 MB).' }
          ])}
        </div>
      </section>`;

    const bookSchema = {
      '@type': 'Book',
      name: loc.titulo,
      alternateName: loc.subtitulo,
      description: loc.sinopsis,
      inLanguage: book.idiomaBadge === 'EN' ? 'en' : 'es',
      bookFormat: 'https://schema.org/Paperback',
      bookEdition: loc.formato,
      image: imgAbs,
      url: `${SITE}${bookPath}`,
      sameAs: book.amazonUrl,
      offers: {
        '@type': 'Offer',
        url: book.amazonUrl,
        availability: 'https://schema.org/InStock',
        seller: { '@type': 'Organization', name: 'Amazon' }
      },
      author: { '@id': `${SITE}/#organization` },
      publisher: { '@id': `${SITE}/#organization` }
    };
    if (book.asin) {
      bookSchema.identifier = {
        '@type': 'PropertyValue',
        propertyID: 'ASIN',
        value: book.asin
      };
    }

    const customBookTitle = {
      'the-big-book-of-sudoku': isEn
        ? 'The Big Book of Sudoku (320 Puzzles) | Ruichis Lab'
        : 'The Big Book of Sudoku: 320 Retos | Ruichis Lab',
      'asymmetric-productivity-en': isEn
        ? 'Asymmetric Productivity (English Edition) | Ruichis Lab'
        : 'Asymmetric Productivity (Edición Inglés) | Ruichis Lab',
      'productividad-asimetrica-es': isEn
        ? 'Productividad Asimétrica (Spanish Book) | Ruichis Lab'
        : 'Productividad Asimétrica: Libro en Amazon | Ruichis Lab',
      'sopas-cultura-general': isEn
        ? '100 Word Search: General Knowledge | Ruichis Lab'
        : '100 Sopas de Letras de Cultura General | Ruichis Lab',
      'sopas-biologia': isEn
        ? '100 Word Search: Biology Edition | Ruichis Lab'
        : '100 Grandes Sopas de Letras de Biología | Ruichis Lab'
    }[book.id] || fitTitle(loc.titulo, ' | Ruichis Lab', 62);

    const bookDesc = book.id === 'the-big-book-of-sudoku' && !isEn
      ? 'Libro en inglés con 320 sudokus progresivos (Fácil a Experto), letra grande, soluciones completas y guía de estrategias. Disponible en Amazon.'
      : fitDescription(loc.descripcionCorta, 158);

    writeFile(
      isEn ? `books/${book.id}.html` : `libros/${book.id}.html`,
      renderShell({
        lang,
        enPath: `/books/${book.id}.html`,
        esPath: `/libros/${book.id}.html`,
        title: customBookTitle,
        description: bookDesc,
        ogType: 'book',
        ogImage: imgAbs,
        ogImageAlt: `${loc.titulo} cover`,
        preloadImage: book.portada,
        activeNav: 'books',
        jsonLdGraph: [orgJsonLd(), bookSchema, breadcrumbJsonLd(bc)],
        bodyHtml,
        changefreq: 'monthly',
        priority: book.id === 'the-big-book-of-sudoku' ? '0.9' : '0.8'
      })
    );
  }
}

// ============================================================================
// 3. MENTAL GYM HUB + PLAYABLE SUDOKU + PLAYABLE WORD SEARCH
// ============================================================================
function renderSudokuMarkup(lang) {
  const isEn = lang === 'en';
  return `
    <div id="panel-juego-sudoku">
      <div class="gimnasio-toolbar">
        <div class="toolbar-group">
          <span style="font-size:0.8rem;font-weight:700;color:var(--text-secondary);">${isEn ? 'Mode:' : 'Modo:'}</span>
          <button type="button" class="btn-puzzle-tool" data-sudoku-diff="facil">${isEn ? 'Easy' : 'Fácil'}</button>
          <button type="button" class="btn-puzzle-tool active" data-sudoku-diff="medio">${isEn ? 'Medium' : 'Medio'}</button>
          <button type="button" class="btn-puzzle-tool" data-sudoku-diff="dificil">${isEn ? 'Hard' : 'Difícil'}</button>
          <button type="button" class="btn-puzzle-tool" data-sudoku-diff="experto">${isEn ? 'Expert' : 'Experto'}</button>
          <button type="button" class="btn-puzzle-tool btn-daily-challenge" data-sudoku-diff="diario">${ic('calendar', 'rl-icon-xs')} ${isEn ? 'Daily Challenge' : 'Reto del Día'}</button>
        </div>
        <div class="toolbar-group">
          <span class="puzzle-stat-pill" title="${isEn ? 'Elapsed time' : 'Tiempo'}">${ic('clock', 'rl-icon-xs')} <span id="sudoku-timer">00:00</span></span>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-pausa">${ic('pause', 'rl-icon-xs')} ${isEn ? 'Pause' : 'Pausar'}</button>
          <span class="puzzle-stat-pill" id="sudoku-best-pill">${ic('trophy', 'rl-icon-xs')} ${isEn ? 'Best:' : 'Mejor:'} <span id="sudoku-best-time">--:--</span></span>
          <span class="puzzle-stat-pill">${ic('bar-chart', 'rl-icon-xs')} <span id="sudoku-progress-counter">35 / 81</span></span>
          <span class="puzzle-stat-pill" id="sudoku-mistakes-pill">${ic('x', 'rl-icon-xs')} ${isEn ? 'Mistakes:' : 'Errores:'} <span id="sudoku-mistakes-count">0</span></span>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-lives-mode" aria-pressed="false">${ic('heart', 'rl-icon-xs')} ${isEn ? '3 Lives: OFF' : '3 Vidas: OFF'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-stats">${ic('bar-chart', 'rl-icon-xs')} ${isEn ? 'Stats' : 'Estadísticas'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-notas" aria-pressed="false">${ic('pencil', 'rl-icon-xs')} ${isEn ? 'Notes' : 'Notas'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-autocandidatos">${ic('sparkles', 'rl-icon-xs')} ${isEn ? 'Candidates' : 'Auto-Candidatos'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-deshacer">${ic('undo', 'rl-icon-xs')} ${isEn ? 'Undo' : 'Deshacer'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-borrar">${ic('eraser', 'rl-icon-xs')} ${isEn ? 'Clear' : 'Borrar'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-pista">${ic('lightbulb', 'rl-icon-xs')} ${isEn ? 'Hint' : 'Pista'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-verificar">${ic('check', 'rl-icon-xs')} ${isEn ? 'Verify' : 'Verificar'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-nuevo">${ic('refresh', 'rl-icon-xs')} ${isEn ? 'New' : 'Nuevo'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sudoku-imprimir">${ic('printer', 'rl-icon-xs')} ${isEn ? 'Print' : 'Imprimir'}</button>
        </div>
      </div>

      <div id="sudoku-daily-streak-bar" class="daily-streak-bar">
        <div class="daily-streak-info">
          <span>${ic('flame', 'rl-icon-xs')} ${isEn ? 'Daily Streak:' : 'Racha Reto del Día:'} <strong id="sudoku-daily-streak-val">0 ${isEn ? 'days' : 'días'}</strong></span>
        </div>
        <div id="sudoku-daily-calendar-7d" class="daily-calendar-strip" aria-label="${isEn ? 'Last 7 days history' : 'Historial de 7 días'}"></div>
      </div>

      <div id="sudoku-status-msg" class="puzzle-status-bar">
        ${isEn
          ? 'Select a cell and use the number pad (1-9), toggle <strong>Notes</strong>, or enable <strong>Fast Entry</strong> to fill digits quickly.'
          : 'Selecciona una celda y usa el teclado numérico (1-9), activa <strong>Notas</strong> o pulsa <strong>Entrada Rápida</strong> para rellenar dígitos al instante.'}
      </div>

      <div class="sudoku-workspace">
        <div class="sudoku-board-frame">
          <div id="sudoku-grid-board" class="sudoku-grid" aria-label="${isEn ? '9 by 9 Sudoku grid' : 'Tablero de Sudoku 9 por 9'}"></div>

          <div id="sudoku-pause-overlay" class="puzzle-victory-overlay" hidden aria-live="polite">
            <div class="puzzle-victory-card">
              <div class="victory-trophy">${ic('pause', 'rl-icon-xl')}</div>
              <h3>${isEn ? 'Game Paused' : 'Partida en Pausa'}</h3>
              <p>${isEn ? 'The timer is paused and the grid is hidden to keep it fair.' : 'El cronómetro está detenido y el tablero oculto para proteger tu concentración.'}</p>
              <div class="victory-actions">
                <button type="button" class="btn-hero-primary" id="btn-sudoku-resume">${ic('play', 'rl-icon-xs')} ${isEn ? 'Resume Game' : 'Reanudar Partida'}</button>
              </div>
            </div>
          </div>

          <div id="sudoku-gameover-overlay" class="puzzle-victory-overlay" hidden aria-live="polite">
            <div class="puzzle-victory-card">
              <div class="victory-trophy">${ic('heart', 'rl-icon-xl')}</div>
              <h3>${isEn ? '3-Mistake Limit Reached' : 'Límite de 3 Errores Alcanzado'}</h3>
              <p>${isEn ? 'Retry the same grid or start a brand-new Sudoku puzzle.' : 'El modo competitivo 3 Vidas ha terminado. ¿Reintentas este tablero o generas uno nuevo?'}</p>
              <div class="victory-actions">
                <button type="button" class="btn-hero-primary" id="btn-sudoku-retry-same">${ic('refresh', 'rl-icon-xs')} ${isEn ? 'Retry Same Board' : 'Reintentar Mismo Tablero'}</button>
                <button type="button" class="btn-puzzle-tool" id="btn-sudoku-gameover-new">${ic('grid-sudoku', 'rl-icon-xs')} ${isEn ? 'New Sudoku' : 'Nuevo Sudoku'}</button>
              </div>
            </div>
          </div>

          <div id="sudoku-victory-overlay" class="puzzle-victory-overlay" hidden aria-live="polite">
            <div class="puzzle-victory-card">
              <div class="victory-trophy">${ic('trophy', 'rl-icon-xl')}</div>
              <div id="sudoku-victory-record-badge" class="victory-record-badge" hidden>${ic('sparkles', 'rl-icon-xs')} ${isEn ? 'NEW PERSONAL BEST' : 'NUEVO RÉCORD PERSONAL'}</div>
              <h3>${isEn ? 'Sudoku Solved' : 'Sudoku Completado'}</h3>
              <p id="sudoku-victory-subtitle">${isEn ? 'You completed the board with logical precision.' : 'Has resuelto el tablero con precisión lógica.'}</p>
              <div class="victory-stats-row">
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'TIME' : 'TIEMPO'}</span><strong id="sudoku-victory-time">00:00</strong></div>
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'MISTAKES' : 'ERRORES'}</span><strong id="sudoku-victory-mistakes">0</strong></div>
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'LEVEL' : 'NIVEL'}</span><strong id="sudoku-victory-diff">${isEn ? 'Medium' : 'Medio'}</strong></div>
              </div>
              <div class="victory-actions">
                <button type="button" class="btn-hero-primary" id="btn-sudoku-victory-share">${ic('share', 'rl-icon-xs')} ${isEn ? 'Copy Result' : 'Copiar Resultado'}</button>
                <button type="button" class="btn-puzzle-tool" id="btn-sudoku-victory-new">${ic('refresh', 'rl-icon-xs')} ${isEn ? 'New Sudoku' : 'Nuevo Sudoku'}</button>
                <button type="button" class="btn-puzzle-tool" id="btn-sudoku-victory-view">${ic('eye', 'rl-icon-xs')} ${isEn ? 'View Board' : 'Ver Tablero'}</button>
              </div>
            </div>
          </div>

          <div id="sudoku-stats-overlay" class="puzzle-victory-overlay" hidden aria-live="polite">
            <div class="puzzle-victory-card sudoku-stats-card">
              <div class="victory-trophy">${ic('bar-chart', 'rl-icon-xl')}</div>
              <h3>${isEn ? 'Your Sudoku Stats' : 'Tus Estadísticas de Sudoku'}</h3>
              <div class="victory-stats-row">
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'SOLVED' : 'RESUELTOS'}</span><strong id="stats-sudoku-won">0</strong></div>
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'PERFECT' : 'PERFECTOS'}</span><strong id="stats-sudoku-perfect">0</strong></div>
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'DAILIES' : 'RETOS DÍA'}</span><strong id="stats-sudoku-daily">0</strong></div>
              </div>
              <div class="stats-best-list" id="stats-sudoku-best-list"></div>
              <div class="victory-actions" style="margin-top:1rem;">
                <button type="button" class="btn-hero-primary" id="btn-sudoku-stats-close">${isEn ? 'Close' : 'Cerrar'}</button>
              </div>
            </div>
          </div>
        </div>

        <div class="sudoku-controls-panel">
          <div class="sopa-words-panel">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.85rem;flex-wrap:wrap;">
              <strong style="font-family:var(--font-heading);font-size:1.05rem;">${isEn ? 'Number Pad' : 'Teclado Numérico'}</strong>
              <button type="button" class="btn-puzzle-tool" id="btn-sudoku-fast-mode" aria-pressed="false">${ic('bolt', 'rl-icon-xs')} ${isEn ? 'Fast Entry' : 'Entrada Rápida'}</button>
            </div>
            <div class="sudoku-numpad">
              ${[1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => `<button type="button" class="numpad-btn" data-sudoku-num="${n}"><span class="numpad-digit">${n}</span><span class="numpad-rem">9</span></button>`).join('\n              ')}
            </div>
          </div>

          <div class="companion-book-callout">
            <span class="section-kicker" style="margin:0;">${isEn ? 'SCREEN-FREE EDITION ON AMAZON' : 'EDICIÓN EN PAPEL EN AMAZON'}</span>
            <h4>The Big Book of Sudoku (ASIN: B0HT2HJG9D)</h4>
            <p>${isEn
              ? 'Enjoy 320 progressive Sudoku puzzles across 4 difficulty levels (2 per page), large easy-to-read print, a Strategy Guide, and full solutions.'
              : 'Disfruta 320 Sudokus progresivos en 4 niveles (2 por página), formato grande fácil de leer, guía de estrategia y soluciones completas.'}</p>
            <div style="display:flex;gap:0.65rem;margin-top:0.5rem;flex-wrap:wrap;">
              <a href="https://www.amazon.com/dp/B0HT2HJG9D" target="_blank" rel="noopener noreferrer" class="btn-book-amazon" style="flex:0 1 auto;padding:0.55rem 1rem;">${ic('amazon', 'rl-icon-xs')} ${isEn ? 'Buy on Amazon' : 'Ver en Amazon'}</a>
              <a href="${isEn ? '/books/the-big-book-of-sudoku.html' : '/libros/the-big-book-of-sudoku.html'}" class="btn-puzzle-tool">${isEn ? 'Book Details' : 'Ver Ficha'}</a>
            </div>
          </div>
        </div>
      </div>
    </div>`;
}

function renderSopaMarkup(lang) {
  const isEn = lang === 'en';
  return `
    <div id="panel-juego-sopa">
      <div class="gimnasio-toolbar">
        <div class="toolbar-group">
          <label for="sopa-tema-select" style="font-size:0.8rem;font-weight:700;color:var(--text-secondary);">${isEn ? 'Theme:' : 'Edición:'}</label>
          <select id="sopa-tema-select" class="puzzle-select">
            <option value="cultura_historia">${isEn ? 'World History & Civilizations' : 'Vol. I: Cultura General - Historia y Civilizaciones'}</option>
            <option value="cultura_arte">${isEn ? 'Art, Literature & Philosophy' : 'Vol. I: Cultura General - Arte, Literatura y Filosofía'}</option>
            <option value="biologia_celula">${isEn ? 'Cell Biology & Molecular Life' : 'Vol. II: Biología - Célula, Genética y Vida Molecular'}</option>
            <option value="biologia_ecosistemas">${isEn ? 'Botany, Ecology & Evolution' : 'Vol. II: Biología - Botánica, Zoología y Evolución'}</option>
            <option value="productividad_sistemas">${isEn ? 'Asymmetric Productivity & Deep Focus' : 'Especial: Productividad Asimétrica y Foco Profundo'}</option>
          </select>
        </div>
        <div class="toolbar-group" role="group" aria-label="${isEn ? 'Grid size' : 'Tamaño de tablero'}">
          <button type="button" class="btn-puzzle-tool" data-sopa-size="12">12x12</button>
          <button type="button" class="btn-puzzle-tool active" data-sopa-size="14">14x14</button>
          <button type="button" class="btn-puzzle-tool" data-sopa-size="16">16x16</button>
          <button type="button" class="btn-puzzle-tool" data-sopa-size="diario">${ic('calendar', 'rl-icon-xs')} ${isEn ? 'Daily Puzzle' : 'Sopa del Día'}</button>
        </div>
        <div class="toolbar-group">
          <span class="puzzle-stat-pill">${ic('clock', 'rl-icon-xs')} <span id="sopa-timer">00:00</span></span>
          <span class="puzzle-stat-pill">${ic('trophy', 'rl-icon-xs')} <span id="sopa-best-time">--:--</span></span>
          <span class="puzzle-stat-pill">${ic('target', 'rl-icon-xs')} <span id="sopa-found-counter">0 / 10</span></span>
          <button type="button" class="btn-puzzle-tool" id="btn-sopa-pista">${ic('lightbulb', 'rl-icon-xs')} ${isEn ? 'Hint' : 'Pista'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sopa-nueva">${ic('refresh', 'rl-icon-xs')} ${isEn ? 'New' : 'Nuevo'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sopa-resolver">${ic('eye', 'rl-icon-xs')} ${isEn ? 'Solve' : 'Solución'}</button>
          <button type="button" class="btn-puzzle-tool" id="btn-sopa-imprimir">${ic('printer', 'rl-icon-xs')} ${isEn ? 'Print' : 'Imprimir'}</button>
        </div>
      </div>

      <div class="sopa-topbar-feedback">
        <div id="sopa-status-msg" class="puzzle-status-bar" style="margin-bottom:0;flex:1;">
          ${isEn ? 'Drag across letters or click the first and last letter of each word (8 directions).' : 'Arrastra sobre las letras o haz clic en la primera y última letra de cada palabra (8 direcciones).'}
        </div>
        <div class="sopa-live-preview-pill" id="sopa-live-preview" aria-live="polite">
          <span class="preview-label">${isEn ? 'SELECTION:' : 'SELECCIÓN:'}</span>
          <span class="preview-letters" id="sopa-live-letters">-</span>
        </div>
      </div>

      <div class="sopa-workspace">
        <div class="sopa-board-frame">
          <div class="sopa-stage-inner">
            <svg id="sopa-svg-overlay" class="sopa-svg-overlay" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"></svg>
            <div id="sopa-grid-board" class="sopa-grid" aria-label="${isEn ? 'Word Search Grid' : 'Tablero de Sopa de Letras'}"></div>
          </div>

          <div id="sopa-victory-overlay" class="puzzle-victory-overlay" hidden aria-live="polite">
            <div class="puzzle-victory-card">
              <div class="victory-trophy">${ic('trophy', 'rl-icon-xl')}</div>
              <div id="sopa-victory-record-badge" class="victory-record-badge" hidden>${ic('sparkles', 'rl-icon-xs')} ${isEn ? 'NEW PERSONAL BEST' : 'NUEVO RÉCORD PERSONAL'}</div>
              <h3>${isEn ? 'Puzzle Completed' : 'Sopa Completada'}</h3>
              <p id="sopa-victory-subtitle">${isEn ? 'You found every hidden word on the grid.' : 'Has localizado todos los conceptos ocultos en la cuadrícula.'}</p>
              <div class="victory-stats-row">
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'TIME' : 'TIEMPO'}</span><strong id="sopa-victory-time">00:00</strong></div>
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'WORDS' : 'PALABRAS'}</span><strong id="sopa-victory-words">10 / 10</strong></div>
                <div class="victory-stat"><span class="victory-stat-label">${isEn ? 'MODE' : 'MODO'}</span><strong id="sopa-victory-mode">14x14</strong></div>
              </div>
              <div class="victory-actions">
                <button type="button" class="btn-hero-primary" id="btn-sopa-victory-share">${ic('share', 'rl-icon-xs')} ${isEn ? 'Copy Result' : 'Copiar Resultado'}</button>
                <button type="button" class="btn-puzzle-tool" id="btn-sopa-victory-new">${ic('refresh', 'rl-icon-xs')} ${isEn ? 'New Puzzle' : 'Nueva Sopa'}</button>
                <button type="button" class="btn-puzzle-tool" id="btn-sopa-victory-view">${ic('eye', 'rl-icon-xs')} ${isEn ? 'View Grid' : 'Ver Tablero'}</button>
              </div>
            </div>
          </div>
        </div>

        <div class="sopa-sidebar">
          <div class="sopa-words-panel">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong id="sopa-words-panel-title" style="font-family:var(--font-heading);font-size:1.08rem;">${isEn ? 'Words to Find (10)' : 'Palabras a Encontrar (10)'}</strong>
              <span style="font-family:var(--font-mono);font-size:0.72rem;color:var(--primary-color);">${isEn ? '8 WAYS' : '8 SENTIDOS'}</span>
            </div>
            <p id="sopa-tema-descripcion" style="font-size:0.82rem;color:var(--text-muted);margin:0.35rem 0 0;"></p>
            <div class="sopa-progress-bar"><div id="sopa-progress-fill" class="sopa-progress-fill"></div></div>
            <ul id="sopa-word-list" class="sopa-word-list"></ul>
          </div>

          <div class="companion-book-callout">
            <span class="section-kicker" style="margin:0;">${isEn ? 'PRINT COLLECTION ON AMAZON' : 'COLECCIÓN LETRAS Y RETOS EN AMAZON'}</span>
            <h4 id="sopa-libro-vinculado-titulo">100 Grandes Sopas de Letras de Cultura General (Vol. I)</h4>
            <p>${isEn
              ? 'Compact 5" x 8" Spanish pocket edition (132 pages, clear print) with 100 themed word search puzzles and 1,200 curated words.'
              : 'Edición física de bolsillo (5" x 8", 132 págs., letra clara) con 100 desafíos temáticos y 1.200 palabras en Amazon KDP.'}</p>
            <div style="display:flex;gap:0.65rem;margin-top:0.45rem;flex-wrap:wrap;">
              <a id="sopa-libro-vinculado-link" href="https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Cultura+General+Ruichis+Lab" target="_blank" rel="noopener noreferrer" class="btn-book-amazon" style="flex:0 1 auto;padding:0.55rem 1rem;">${ic('amazon', 'rl-icon-xs')} ${isEn ? 'View on Amazon' : 'Ver Libro en Amazon'}</a>
            </div>
          </div>
        </div>
      </div>
    </div>`;
}

function renderPerfBar(lang) {
  const isEn = lang === 'en';
  return `
    <div class="gym-performance-bar">
      <div class="gym-perf-stats">
        <div class="perf-metric">
          <span class="perf-metric-icon">${ic('flame', 'rl-icon-md')}</span>
          <div>
            <div class="perf-metric-label">${isEn ? 'Daily Streak' : 'Racha Diaria'}</div>
            <div class="perf-metric-val" id="gym-streak-count">1 ${isEn ? 'Day' : 'Día'}</div>
          </div>
        </div>
        <div class="perf-metric-divider"></div>
        <div class="perf-metric">
          <span class="perf-metric-icon">${ic('trophy', 'rl-icon-md')}</span>
          <div>
            <div class="perf-metric-label">${isEn ? 'Solved' : 'Desafíos Resueltos'}</div>
            <div class="perf-metric-val" id="gym-solved-count">0</div>
          </div>
        </div>
      </div>
      <div class="gym-perf-controls">
        <button type="button" class="btn-perf-tool" id="btn-install-pwa">${ic('download', 'rl-icon-xs')} ${isEn ? 'Install App' : 'Instalar App'}</button>
        <button type="button" class="btn-perf-tool" id="btn-toggle-sound"><span id="sound-icon">${ic('volume-on', 'rl-icon-xs')}</span> <span id="sound-text">${isEn ? 'Sound: ON' : 'Sonido: ON'}</span></button>
        <button type="button" class="btn-perf-tool" id="btn-toggle-zen-mode">${ic('maximize', 'rl-icon-xs')} ${isEn ? 'Focus Mode' : 'Modo Zen'}</button>
      </div>
    </div>`;
}

function renderAndroidPromoStrip(lang) {
  const isEn = lang === 'en';
  return `
    <div class="game-android-callout">
      <div>
        <span class="section-kicker" style="margin-bottom:0.2rem;">${isEn ? 'OFFLINE ANDROID APP - GOOGLE PLAY' : 'APP ANDROID OFFLINE - GOOGLE PLAY'}</span>
        <strong style="display:block;font-family:var(--font-heading);font-size:1.2rem;color:var(--text-primary);">${isEn ? 'Prefer playing offline on your phone?' : '¿Prefieres jugar sin internet en tu celular?'}</strong>
        <span style="font-size:0.88rem;color:var(--text-secondary);">${isEn ? 'Get Ruichis Lab: Mental Games (~6 MB): 3D Chess, 3D Checkers, Sudoku Pro, and Word Search. Zero ads.' : 'Descarga Ruichis Lab: Juegos mentales (~6 MB): Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras. Sin anuncios.'}</span>
      </div>
      <div style="display:flex;gap:0.65rem;flex-wrap:wrap;">
        <a href="${ED.googlePlayUrl}" target="_blank" rel="noopener noreferrer" class="btn-google-play" style="padding:0.65rem 1.15rem;font-size:0.84rem;">${ic('google-play', 'rl-icon-xs')} Google Play</a>
        <a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}" class="btn-puzzle-tool">${isEn ? 'See App' : 'Ver App'}</a>
      </div>
    </div>`;
}

function buildGames(lang) {
  const isEn = lang === 'en';

  // Mental Gym Hub
  const hubBc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Mental Gym' : 'Gimnasio Mental', url: isEn ? '/mental-gym/' : '/gimnasio-mental/' }
  ];
  const hubBody = `
    ${renderBreadcrumbHtml(hubBc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'AD-FREE COGNITIVE TRAINING' : 'ENTRENAMIENTO COGNITIVO SIN ANUNCIOS'}</span>
        <h1>${isEn ? 'Mental Gym by Ruichis Lab' : 'Gimnasio Mental de Ruichis Lab'}</h1>
        <p class="subpage-lead">${isEn
          ? 'Train sustained focus, pattern recognition, and logical deduction with zero pop-ups, zero tracking, and offline support in both your browser and Android.'
          : 'Entrena tu atención sostenida, reconocimiento visual y deducción lógica sin publicidad, sin rastreo y con soporte sin conexión en navegador y Android.'}</p>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <div class="digital-lab-grid">
          <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="lab-tool-card" style="text-decoration:none;color:inherit;">
            <div>
              <div class="app-game-icon-box" style="margin-bottom:1rem;">${ic('grid-sudoku', 'rl-icon-md')}</div>
              <span class="lab-tool-badge">${isEn ? 'WEB GAME - FREE' : 'JUEGO WEB - GRATIS'}</span>
              <h3>${isEn ? 'Sudoku Master 9x9' : 'Sudoku Maestro 9x9'}</h3>
              <p>${isEn ? 'Daily Challenge, 4 difficulty levels, pencil notes, auto-candidates, 3-lives mode, logical hints, and printable grids.' : 'Reto del Día, 4 niveles, notas a lápiz, auto-candidatos, modo 3 vidas, pistas lógicas e impresión limpia.'}</p>
            </div>
            <div style="margin-top:1.1rem;"><span class="btn-editorial emerald" style="padding:0.55rem 1rem;font-size:0.84rem;">${ic('play', 'rl-icon-xs')} ${isEn ? 'Play Sudoku' : 'Jugar Sudoku'}</span></div>
          </a>

          <a href="${isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html'}" class="lab-tool-card" style="text-decoration:none;color:inherit;">
            <div>
              <div class="app-game-icon-box" style="margin-bottom:1rem;">${ic('search-grid', 'rl-icon-md')}</div>
              <span class="lab-tool-badge">${isEn ? 'WEB GAME - FREE' : 'JUEGO WEB - GRATIS'}</span>
              <h3>${isEn ? 'Word Search Pro (8 Directions)' : 'Sopas de Letras Pro (8 Direcciones)'}</h3>
              <p>${isEn ? '5 themed word banks with glossary definitions, 12x12 to 16x16 grids, Daily Puzzle, and clean print sheets.' : '5 categorías temáticas con glosario, tableros 12x12 a 16x16, Sopa del Día y modo impresión.'}</p>
            </div>
            <div style="margin-top:1.1rem;"><span class="btn-editorial emerald" style="padding:0.55rem 1rem;font-size:0.84rem;">${ic('play', 'rl-icon-xs')} ${isEn ? 'Play Word Search' : 'Jugar Sopas'}</span></div>
          </a>

          <a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}" class="lab-tool-card" style="text-decoration:none;color:inherit;">
            <div>
              <div class="app-game-icon-box" style="margin-bottom:1rem;">${ic('android', 'rl-icon-md')}</div>
              <span class="lab-tool-badge">${isEn ? 'ANDROID APP - GOOGLE PLAY' : 'APP ANDROID - GOOGLE PLAY'}</span>
              <h3>${isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales'}</h3>
              <p>${isEn ? '3D Chess, 3D Checkers, Sudoku Pro, and Word Search in one ultra-light ~6 MB offline Android app across 5 languages.' : 'Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras en una app offline de ~6 MB en 5 idiomas.'}</p>
            </div>
            <div style="margin-top:1.1rem;"><span class="btn-google-play" style="padding:0.55rem 1rem;font-size:0.84rem;">${ic('google-play', 'rl-icon-xs')} ${isEn ? 'See Android App' : 'Ver App Android'}</span></div>
          </a>
        </div>

        <div style="margin-top:2.5rem;">
          <h2 style="margin-bottom:1rem;">${isEn ? 'Strategy Guides & Brain Training' : 'Guías de Estrategia y Entrenamiento'}</h2>
          <div class="retention-next-grid" style="margin-top:0;">
            <a href="${isEn ? '/guides/how-to-play-sudoku.html' : '/guias/como-jugar-sudoku.html'}" class="retention-next-card">
              <span class="retention-next-kicker">${isEn ? 'STRATEGY GUIDE' : 'GUÍA PASO A PASO'}</span>
              <h3>${isEn ? 'How to Play Sudoku: 6 Core Techniques' : 'Cómo Jugar Sudoku: 6 Técnicas Clave'}</h3>
              <p>${isEn ? 'Learn scanning, naked singles, hidden singles, pencil marks, naked pairs, and box-line reduction.' : 'Domina escaneo, sencillos desnudos y ocultos, notas a lápiz, pares desnudos y reducción caja-línea.'}</p>
            </a>
            <a href="${isEn ? '/guides/offline-brain-training-games.html' : '/guias/juegos-mentales-sin-internet.html'}" class="retention-next-card">
              <span class="retention-next-kicker">${isEn ? 'OFFLINE PLAY' : 'JUEGOS SIN INTERNET'}</span>
              <h3>${isEn ? 'Offline Brain Training Without Ads' : 'Juegos Mentales sin Internet ni Anuncios'}</h3>
              <p>${isEn ? 'Compare ad-free browser puzzles, our 6 MB Android suite, and large-print books for calm focus.' : 'Compara juegos web sin anuncios, nuestra app Android de 6 MB y libros impresos de letra grande.'}</p>
            </a>
          </div>
        </div>

        <div style="margin-top:2.5rem;">
          <h2 style="margin-bottom:1rem;">${isEn ? 'Companion Print Editions on Amazon' : 'Ediciones en Papel en Amazon'}</h2>
          <div class="books-grid">
            ${renderBookCard(LIBROS[0], lang)}
            ${renderBookCard(LIBROS[3], lang)}
          </div>
        </div>
      </div>
    </section>`;

  writeFile(
    isEn ? 'mental-gym/index.html' : 'gimnasio-mental/index.html',
    renderShell({
      lang,
      enPath: '/mental-gym/',
      esPath: '/gimnasio-mental/',
      title: isEn
        ? 'Mental Gym: Free Sudoku & Word Search | Ruichis Lab'
        : 'Gimnasio Mental: Sudoku y Sopas Gratis | Ruichis Lab',
      description: isEn
        ? 'Train focus and logic without ads: play Sudoku Master 9x9 and Word Search Pro free online or download Ruichis Lab: Mental Games on Google Play.'
        : 'Entrena foco y lógica sin anuncios: juega Sudoku Maestro 9x9 y Sopas de Letras Pro gratis o descarga Juegos mentales en Google Play.',
      ogImage: OG_APP,
      activeNav: 'gym',
      jsonLdGraph: [orgJsonLd(), breadcrumbJsonLd(hubBc)],
      bodyHtml: hubBody,
      changefreq: 'daily',
      priority: '0.9'
    })
  );

  // Playable Sudoku Page
  const sudPath = isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html';
  const sudBc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Mental Gym' : 'Gimnasio Mental', url: isEn ? '/mental-gym/' : '/gimnasio-mental/' },
    { name: isEn ? 'Free Online Sudoku' : 'Sudoku Online Gratis', url: sudPath }
  ];
  const sudFaqs = isEn
    ? [
        { q: 'Is Ruichis Lab Sudoku completely free and ad-free?', a: 'Yes. You can play unlimited 9x9 grids and the Daily Challenge with zero ads, zero pop-ups, and no account required.' },
        { q: 'Does every Sudoku board have a unique solution?', a: 'Yes. Every grid is generated and verified algorithmically for one unique logical solution.' },
        { q: 'Can I play Sudoku offline or in print?', a: 'Yes. Install this web app, download Ruichis Lab: Mental Games on Android, or get The Big Book of Sudoku (320 puzzles) on Amazon.' }
      ]
    : [
        { q: '¿El Sudoku de Ruichis Lab es gratis y sin anuncios?', a: 'Sí. Puedes jugar tableros 9x9 ilimitados y el Reto del Día sin publicidad, sin ventanas emergentes y sin registrarte.' },
        { q: '¿Cada tablero tiene solución única?', a: 'Sí. Cada Sudoku se valida algorítmicamente para garantizar una única solución lógica.' },
        { q: '¿Puedo jugar sin conexión o en papel?', a: 'Sí. Puedes instalar esta web app, descargar Ruichis Lab: Juegos mentales en Android o conseguir The Big Book of Sudoku (320 puzzles) en Amazon.' }
      ];

  const sudBody = `
    ${renderBreadcrumbHtml(sudBc)}
    <section class="editorial-section gimnasio-mental-section" style="padding-top:2rem;border-bottom:none;">
      <div class="container">
        <span class="section-kicker">${isEn ? 'FREE 9x9 SUDOKU - NO ADS - NO TRACKING' : 'SUDOKU 9x9 GRATIS - SIN ANUNCIOS'}</span>
        <h1 style="font-size:clamp(1.9rem,3.4vw,2.75rem);margin-bottom:0.55rem;">${isEn ? 'Free Online Sudoku Master' : 'Sudoku Maestro Online Gratis'}</h1>
        <p class="section-sub" style="margin-bottom:1.5rem;">${isEn
          ? 'Unique-solution 9x9 puzzles with Daily Challenge, pencil notes, auto-candidates, 3-lives mode, logical step hints, and clean print sheets.'
          : 'Tableros 9x9 con solución única, Reto del Día, notas a lápiz, auto-candidatos, modo 3 vidas, pistas lógicas e impresión limpia.'}</p>
        ${renderPerfBar(lang)}
        <div class="gimnasio-shell" id="gimnasio-mental-app" data-game-only="sudoku">
          ${renderSudokuMarkup(lang)}
        </div>
        ${renderAndroidPromoStrip(lang)}
        <article class="game-guide-section">
          <span class="section-kicker">${isEn ? 'RULES & SOLVING GUIDE' : 'REGLAS Y GUÍA DE SOLUCIÓN'}</span>
          <h2>${isEn ? 'How to Play 9x9 Sudoku Without Guessing' : 'Cómo Jugar Sudoku 9x9 sin Adivinar'}</h2>
          <p>${isEn
            ? 'Classic Sudoku uses a 9x9 grid divided into nine 3x3 boxes. Your goal is to place every digit from 1 to 9 exactly once in each row, each column, and each 3x3 box. Every board generated by Ruichis Lab Sudoku Master is mathematically verified to have one unique logical solution, so you never have to guess.'
            : 'El Sudoku clásico utiliza una cuadrícula de 9x9 dividida en nueve bloques de 3x3. El objetivo es colocar los dígitos del 1 al 9 exactamente una vez en cada fila, columna y bloque. Todos los tableros de Sudoku Maestro se verifican algorítmicamente para garantizar una única solución lógica, sin necesidad de adivinar.'}</p>

          <h3>${isEn ? 'Difficulty Levels Explained' : 'Niveles de Dificultad'}</h3>
          <table class="guide-level-table">
            <thead>
              <tr>
                <th>${isEn ? 'Level' : 'Nivel'}</th>
                <th>${isEn ? 'Typical Flow' : 'Enfoque Principal'}</th>
                <th>${isEn ? 'Recommended Tactics' : 'Técnicas Recomendadas'}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>${isEn ? 'Easy' : 'Fácil'}</strong></td>
                <td>${isEn ? 'Fast warm-up (3–6 min)' : 'Calentamiento rápido (3–6 min)'}</td>
                <td>${isEn ? 'Cross-hatching and naked singles.' : 'Escaneo por filas/columnas y sencillos desnudos.'}</td>
              </tr>
              <tr>
                <td><strong>${isEn ? 'Medium' : 'Medio'}</strong></td>
                <td>${isEn ? 'Balanced daily focus (7–12 min)' : 'Foco diario equilibrado (7–12 min)'}</td>
                <td>${isEn ? 'Hidden singles and selective pencil marks.' : 'Sencillos ocultos y notas a lápiz selectivas.'}</td>
              </tr>
              <tr>
                <td><strong>${isEn ? 'Hard' : 'Difícil'}</strong></td>
                <td>${isEn ? 'Structured deduction (12–20 min)' : 'Deducción estructurada (12–20 min)'}</td>
                <td>${isEn ? 'Auto-candidates, naked pairs, and pointing pairs.' : 'Auto-candidatos, pares desnudos y pares apuntadores.'}</td>
              </tr>
              <tr>
                <td><strong>${isEn ? 'Expert' : 'Experto'}</strong></td>
                <td>${isEn ? 'Deep logic session (20+ min)' : 'Sesión profunda de lógica (20+ min)'}</td>
                <td>${isEn ? 'Box-line reduction, locked candidates, and chain elimination.' : 'Reducción caja-línea, candidatos bloqueados y eliminación encadenada.'}</td>
              </tr>
            </tbody>
          </table>

          <h3>${isEn ? 'Practical Tips for Faster, Cleaner Solves' : 'Consejos Prácticos para Resolver Más Rápido'}</h3>
          <ul>
            <li>${isEn ? '<strong>Scan frequent digits first:</strong> Start with any number that already appears 5 or 6 times on the board to lock in easy boxes quickly.' : '<strong>Escanea primero los dígitos repetidos:</strong> Empieza por los números que ya aparecen 5 o 6 veces para cerrar bloques rápidamente.'}</li>
            <li>${isEn ? '<strong>Use Pencil Notes sparingly at first:</strong> Enable Notes mode only after exhausting obvious scans so the grid stays visually calm.' : '<strong>Usa las Notas a Lápiz con calma:</strong> Activa el modo Notas cuando agotes el escaneo directo para mantener el tablero despejado.'}</li>
            <li>${isEn ? '<strong>Learn with Logical Hints:</strong> Our Hint engine highlights the next valid logical step instead of just dropping random answers.' : '<strong>Aprende con Pistas Lógicas:</strong> El botón de Pista señala el siguiente paso deducible para mejorar tu intuición.'}</li>
            <li>${isEn ? '<strong>Switch to paper at night:</strong> Print any grid cleanly or continue with 320 progressive puzzles in The Big Book of Sudoku.' : '<strong>Descansa de la pantalla:</strong> Imprime cualquier tablero o continúa con los 320 retos progresivos de The Big Book of Sudoku.'}</li>
          </ul>
          <p style="margin-top:1.15rem;">
            ${isEn
              ? 'Want the full step-by-step manual? Read our <a href="/guides/how-to-play-sudoku.html">How to Play Sudoku: 6 Core Techniques</a> guide, explore <a href="/books/the-big-book-of-sudoku.html">The Big Book of Sudoku</a> on Amazon, or play offline inside <a href="/games/ruichis-lab-mental-games.html">Ruichis Lab: Mental Games</a> for Android.'
              : '¿Quieres el manual completo paso a paso? Lee nuestra guía <a href="/guias/como-jugar-sudoku.html">Cómo Jugar Sudoku: 6 Técnicas Clave</a>, descubre <a href="/libros/the-big-book-of-sudoku.html">The Big Book of Sudoku</a> en Amazon o juega sin internet en <a href="/juegos/ruichis-lab-juegos-mentales.html">Ruichis Lab: Juegos mentales</a> para Android.'}
          </p>
        </article>

        <section style="margin-top:2.75rem;">
          <h2>${isEn ? 'Frequently Asked Questions' : 'Preguntas frecuentes'}</h2>
          <div class="editorial-faq-list">
            ${sudFaqs.map((f) => `<details class="editorial-faq-item"><summary>${esc(f.q)}</summary><p>${esc(f.a)}</p></details>`).join('\n            ')}
          </div>
        </section>
      </div>
    </section>`;

  writeFile(
    isEn ? 'games/free-online-sudoku.html' : 'juegos/sudoku-online-gratis.html',
    renderShell({
      lang,
      enPath: '/games/free-online-sudoku.html',
      esPath: '/juegos/sudoku-online-gratis.html',
      title: isEn
        ? 'Free Online Sudoku (9x9, No Ads & Hints) | Ruichis Lab'
        : 'Sudoku Online Gratis sin Anuncios (9x9) | Ruichis Lab',
      description: isEn
        ? 'Play free Sudoku online with no ads. Unique-solution 9x9 boards, Daily Challenge, pencil notes, auto-candidates, 3-lives mode, and logical hints.'
        : 'Juega Sudoku online gratis y sin anuncios. Tableros 9x9 con solución única, Reto del Día, notas a lápiz, modo 3 vidas y pistas lógicas.',
      ogImage: isEn ? OG_EN : OG_ES,
      activeNav: 'gym',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(sudBc),
        {
          '@type': 'WebApplication',
          name: isEn ? 'Ruichis Lab Sudoku Master' : 'Sudoku Maestro Ruichis Lab',
          url: `${SITE}${sudPath}`,
          applicationCategory: 'GameApplication',
          operatingSystem: 'Web',
          inLanguage: lang,
          offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
          publisher: { '@id': `${SITE}/#organization` }
        },
        {
          '@type': 'FAQPage',
          mainEntity: sudFaqs.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } }))
        }
      ],
      bodyHtml: sudBody,
      extraScripts: '<script src="/src/js/juegos-mentales.js"></script>',
      changefreq: 'weekly',
      priority: '0.95'
    })
  );

  // Playable Word Search Page
  const wsPath = isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html';
  const wsBc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Mental Gym' : 'Gimnasio Mental', url: isEn ? '/mental-gym/' : '/gimnasio-mental/' },
    { name: isEn ? 'Free Word Search' : 'Sopas de Letras Gratis', url: wsPath }
  ];
  const wsFaqs = isEn
    ? [
        { q: 'Can words appear diagonally or backwards?', a: 'Yes. Word Search Pro hides terms across all 8 directions: horizontal, vertical, diagonal, and reversed.' },
        { q: 'Are the puzzles printable?', a: 'Yes. Click Print at any time to generate a clean ink-friendly sheet.' }
      ]
    : [
        { q: '¿Las palabras aparecen en diagonal o al revés?', a: 'Sí. Sopas de Letras Pro distribuye las palabras en las 8 direcciones reales, igual que nuestros libros impresos en Amazon.' },
        { q: '¿Puedo imprimir las sopas de letras gratis?', a: 'Sí. Usa el botón Imprimir para obtener una hoja limpia optimizada para papel.' }
      ];

  const wsBody = `
    ${renderBreadcrumbHtml(wsBc)}
    <section class="editorial-section gimnasio-mental-section" style="padding-top:2rem;border-bottom:none;">
      <div class="container">
        <span class="section-kicker">${isEn ? 'FREE WORD SEARCH - 8 DIRECTIONS - NO ADS' : 'SOPAS DE LETRAS GRATIS - 8 DIRECCIONES'}</span>
        <h1 style="font-size:clamp(1.9rem,3.4vw,2.75rem);margin-bottom:0.55rem;">${isEn ? 'Free Online Word Search Pro' : 'Sopas de Letras Pro Online Gratis'}</h1>
        <p class="section-sub" style="margin-bottom:1.5rem;">${isEn
          ? 'Five themed English word banks covering history, art, biology, ecology, and deep focus. Drag or click start and end letters across 12x12 to 16x16 grids.'
          : 'Cinco categorías temáticas en español de Cultura General, Biología y Productividad Asimétrica en tableros de 12x12 a 16x16.'}</p>
        ${renderPerfBar(lang)}
        <div class="gimnasio-shell" id="gimnasio-mental-app" data-game-only="sopa">
          ${renderSopaMarkup(lang)}
        </div>
        ${renderAndroidPromoStrip(lang)}
        <article class="game-guide-section">
          <span class="section-kicker">${isEn ? 'HOW TO PLAY & PUZZLE GUIDE' : 'REGLAS Y GUÍA DE BÚSQUEDA'}</span>
          <h2>${isEn ? 'Master 8-Direction Word Search Puzzles' : 'Domina las Sopas de Letras en 8 Direcciones'}</h2>
          <p>${isEn
            ? 'Every grid inside Ruichis Lab Word Search Pro places themed vocabulary across all eight real directions: left-to-right, right-to-left, top-to-bottom, bottom-to-top, and all four diagonals. Grids scale from relaxed 12x12 boards to dense 16x16 challenges with glossary definitions so every session sharpens both visual scanning and vocabulary.'
            : 'Cada tablero de Sopas de Letras Pro distribuye las palabras en las ocho direcciones reales: horizontal, vertical, diagonal y en sentido inverso. Puedes elegir entre cuadrículas cómodas de 12x12 hasta retos de 16x16 acompañados de definiciones editoriales para entrenar atención visual y vocabulario al mismo tiempo.'}</p>

          <h3>${isEn ? 'Smart Scanning Habits' : 'Técnicas de Escaneo Eficiente'}</h3>
          <ul>
            <li>${isEn ? '<strong>Hunt rare letters first:</strong> Look for distinctive characters (Q, Z, X, K, V, J) rather than common vowels like E or A.' : '<strong>Busca letras poco frecuentes primero:</strong> Fija la vista en consonantes distintivas (Q, Z, X, K, Ñ, J) en lugar de vocales comunes.'}</li>
            <li>${isEn ? '<strong>Sweep diagonally in pairs:</strong> Reverse diagonals are the most overlooked direction; scan top-left to bottom-right deliberately.' : '<strong>Barrido diagonal consciente:</strong> Las diagonales invertidas suelen ocultarse más; recorre la cuadrícula en franjas paralelas.'}</li>
            <li>${isEn ? '<strong>Click start and end letters:</strong> On touchscreens or trackpads, tapping the first and last letter locks the word cleanly with zero accidental drag misses.' : '<strong>Marca inicio y final:</strong> En móvil o portátil, toca la primera y última letra para trazar la palabra con precisión total.'}</li>
            <li>${isEn ? '<strong>Enjoy screen-free editions:</strong> Explore our large-print <a href="/books/sopas-cultura-general.html">General Knowledge</a> and <a href="/books/sopas-biologia.html">Biology</a> word search volumes on Amazon.' : '<strong>Disfruta en papel:</strong> Explora nuestros libros de letra grande de <a href="/libros/sopas-cultura-general.html">Cultura General</a> y <a href="/libros/sopas-biologia.html">Biología</a> en Amazon.'}</li>
          </ul>
          <p style="margin-top:1.15rem;">
            ${isEn
              ? 'Want zero-distraction puzzles when flying or commuting? Read our <a href="/guides/offline-brain-training-games.html">Offline Brain Training Games Guide</a> or download <a href="/games/ruichis-lab-mental-games.html">Ruichis Lab: Mental Games</a> on Google Play.'
              : '¿Buscas pasatiempos sin conexión para viajes o descansos? Lee nuestra guía <a href="/guias/juegos-mentales-sin-internet.html">Juegos Mentales sin Internet</a> o descarga <a href="/juegos/ruichis-lab-juegos-mentales.html">Ruichis Lab: Juegos mentales</a> en Google Play.'}
          </p>
        </article>

        <section style="margin-top:2.75rem;">
          <h2>${isEn ? 'Frequently Asked Questions' : 'Preguntas frecuentes'}</h2>
          <div class="editorial-faq-list">
            ${wsFaqs.map((f) => `<details class="editorial-faq-item"><summary>${esc(f.q)}</summary><p>${esc(f.a)}</p></details>`).join('\n            ')}
          </div>
        </section>
      </div>
    </section>`;

  writeFile(
    isEn ? 'games/free-word-search.html' : 'juegos/sopas-de-letras-gratis.html',
    renderShell({
      lang,
      enPath: '/games/free-word-search.html',
      esPath: '/juegos/sopas-de-letras-gratis.html',
      title: isEn
        ? 'Free Online Word Search (8 Directions) | Ruichis Lab'
        : 'Sopas de Letras Online Gratis (8 Dir.) | Ruichis Lab',
      description: isEn
        ? 'Play free online Word Search in 8 directions with no ads: 5 themed categories, 12x12 to 16x16 grids, Daily Puzzle, glossary notes, and print mode.'
        : 'Juega Sopas de Letras online gratis sin anuncios: 8 direcciones, 5 categorías temáticas, tableros 12x12 a 16x16, Sopa del Día y modo impresión.',
      ogImage: isEn ? OG_EN : OG_ES,
      activeNav: 'gym',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(wsBc),
        {
          '@type': 'WebApplication',
          name: isEn ? 'Ruichis Lab Word Search Pro' : 'Sopas de Letras Pro Ruichis Lab',
          url: `${SITE}${wsPath}`,
          applicationCategory: 'GameApplication',
          operatingSystem: 'Web',
          inLanguage: lang,
          offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
          publisher: { '@id': `${SITE}/#organization` }
        },
        {
          '@type': 'FAQPage',
          mainEntity: wsFaqs.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } }))
        }
      ],
      bodyHtml: wsBody,
      extraScripts: '<script src="/src/js/juegos-mentales.js"></script>',
      changefreq: 'weekly',
      priority: '0.9'
    })
  );
}

// ============================================================================
// 4. ANDROID APP PAGES (/games/ruichis-lab-mental-games.html & ES mirror)
// ============================================================================
function buildAndroidApp(lang) {
  const isEn = lang === 'en';
  const appPath = isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html';
  const bc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Mental Gym' : 'Gimnasio Mental', url: isEn ? '/mental-gym/' : '/gimnasio-mental/' },
    { name: isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales', url: appPath }
  ];

  const appFaqs = isEn
    ? [
        { q: 'Does Ruichis Lab: Mental Games really work without internet?', a: 'Yes. The app does not even request the Android INTERNET permission. Every game, AI engine, and saved match runs locally on your phone.' },
        { q: 'Are there ads, subscriptions, or hidden purchases?', a: 'No. There are zero banners, zero interstitial ads, and zero tracking SDKs.' },
        { q: 'Which languages are included?', a: 'The app supports 5 languages out of the box: Spanish (ES), English (EN), Portuguese (PT), French (FR), and German (DE).' }
      ]
    : [
        { q: '¿Ruichis Lab: Juegos mentales funciona realmente sin internet?', a: 'Sí. La app ni siquiera solicita el permiso INTERNET en Android. Todos los juegos, la IA y el autoguardado operan localmente en tu teléfono.' },
        { q: '¿Incluye anuncios, suscripciones o compras ocultas?', a: 'No. Cero banners, cero ventanas emergentes y cero SDKs de publicidad o rastreo.' },
        { q: '¿En qué idiomas está disponible?', a: 'Incluye 5 idiomas integrados: español (ES), inglés (EN), portugués (PT), francés (FR) y alemán (DE).' }
      ];

  const bodyHtml = `
    ${renderBreadcrumbHtml(bc)}
    <section class="subpage-hero">
      <div class="container">
        <div class="app-hero-grid">
          <div>
            <span class="section-kicker">${isEn ? 'ANDROID APP - GOOGLE PLAY - v1.0.0' : 'APP ANDROID - GOOGLE PLAY - v1.0.0'}</span>
            <h1>${isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales'}</h1>
            <p class="subpage-lead">${isEn
              ? 'Tired of 200 MB game apps packed with pop-up ads and invasive permissions? Ruichis Lab: Mental Games packs 3D Chess, 3D Checkers, Sudoku Pro, and Word Search into an ultra-light ~6 MB app that works 100% offline.'
              : '¿Cansado de apps pesadas llenas de anuncios y permisos invasivos? Ruichis Lab: Juegos mentales reúne Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras en una app ultra ligera de ~6 MB que funciona 100% sin conexión.'}</p>
            <div class="app-spec-pills">
              <span class="app-spec-pill">${ic('wifi-off', 'rl-icon-xs')} 100% Offline</span>
              <span class="app-spec-pill">${ic('shield-lock', 'rl-icon-xs')} ${isEn ? 'Zero Ads & Zero Tracking' : 'Sin Anuncios ni Rastreo'}</span>
              <span class="app-spec-pill">${ic('download', 'rl-icon-xs')} ~6 MB</span>
              <span class="app-spec-pill">${ic('globe', 'rl-icon-xs')} ${isEn ? '5 Languages' : '5 Idiomas'}</span>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:0.85rem;margin-top:1.25rem;">
              <a href="${ED.googlePlayUrl}" target="_blank" rel="noopener noreferrer" class="btn-google-play">${ic('google-play', 'rl-icon-sm')} ${isEn ? 'Download on Google Play' : 'Descargar en Google Play'}</a>
              <a href="${isEn ? '/juegosmentales/privacy.html' : '/juegosmentales/privacidad.html'}" class="btn-editorial outline">${ic('lock', 'rl-icon-sm')} ${isEn ? 'Privacy Policy' : 'Política de Privacidad'}</a>
            </div>
            <div class="app-lang-strip" aria-label="${isEn ? 'Supported languages' : 'Idiomas disponibles'}">
              ${JM.languages.map((l) => `<span class="app-lang-chip">${l}</span>`).join('')}
            </div>
          </div>
          <div style="display:flex;justify-content:center;">
            ${renderAppTrio(lang, true)}
          </div>
        </div>
      </div>
    </section>

    <section class="editorial-section">
      <div class="container">
        <span class="section-kicker">${isEn ? 'REAL SCREENSHOTS' : 'CAPTURAS REALES DE LA APP'}</span>
        <h2 class="section-heading">${isEn ? 'Inside the App' : 'Así se ve por dentro'}</h2>
        <p class="section-sub">${isEn ? 'Tap any screenshot to inspect it full size.' : 'Toca cualquier captura para ampliarla.'}</p>
        <div class="app-screenshots-grid">
          ${JM.screenshots.map((shot) => `
            <figure class="phone-frame">
              <button type="button" class="phone-frame-btn" data-lightbox-src="${shot.src}" data-lightbox-alt="${esc(isEn ? shot.altEn : shot.altEs)}" data-lightbox-caption="${esc(isEn ? shot.captionEn : shot.captionEs)}">
                ${pictureHtml(shot.src, isEn ? shot.altEn : shot.altEs, 'loading="lazy" decoding="async" width="320" height="640"')}
              </button>
              <figcaption>${esc(isEn ? shot.captionEn : shot.captionEs)}</figcaption>
            </figure>`).join('\n          ')}
        </div>
      </div>
    </section>

    <section class="editorial-section">
      <div class="container">
        <span class="section-kicker">${isEn ? '4 CLASSIC GAMES IN ONE SUITE' : '4 CLÁSICOS EN UNA SOLA SUITE'}</span>
        <h2 class="section-heading">${isEn ? 'Included Games' : 'Juegos Incluidos'}</h2>
        <div class="app-games-grid">
          ${JM.games.map((g) => `
            <article class="app-game-card">
              <div class="app-game-head">
                <div class="app-game-icon-box">${ic(g.icon, 'rl-icon-md')}</div>
                <span class="app-game-badge">${esc(g.badge)}</span>
              </div>
              <h3 style="font-size:1.3rem;margin-bottom:0.45rem;">${esc(g[lang].title)}</h3>
              <p style="color:var(--text-secondary);font-size:0.94rem;line-height:1.65;margin:0;max-width:none;">${esc(g[lang].desc)}</p>
            </article>`).join('\n          ')}
        </div>
      </div>
    </section>

    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <h2 style="margin-bottom:1.1rem;">${isEn ? 'Technical & Privacy Specifications' : 'Especificaciones Técnicas y Privacidad'}</h2>
        <div class="spec-table-wrap">
          <table class="spec-table">
            <tbody>
              <tr><th>${isEn ? 'Package Name' : 'Nombre del paquete'}</th><td><code>${JM.packageName}</code></td></tr>
              <tr><th>${isEn ? 'Platform' : 'Plataforma'}</th><td>Android (Google Play)</td></tr>
              <tr><th>${isEn ? 'Download Size' : 'Tamaño aproximado'}</th><td>${JM.size}</td></tr>
              <tr><th>${isEn ? 'Network Permissions' : 'Permiso de Internet'}</th><td>${isEn ? 'None (no INTERNET permission requested)' : 'Ninguno (no solicita permiso INTERNET)'}</td></tr>
              <tr><th>${isEn ? 'Permissions Used' : 'Permiso del sistema'}</th><td><code>android.permission.VIBRATE</code> (${isEn ? 'haptic feedback only' : 'solo respuesta háptica'})</td></tr>
              <tr><th>${isEn ? 'Ads & Trackers' : 'Publicidad y rastreo'}</th><td>${isEn ? 'Zero ads, zero analytics SDKs' : 'Cero anuncios y cero SDKs de analítica'}</td></tr>
              <tr><th>${isEn ? 'Local Autosave' : 'Autoguardado'}</th><td>${isEn ? 'Progress, stats, language, and 3D themes stored strictly on-device' : 'Partidas, estadísticas, idioma y temas 3D guardados solo en tu equipo'}</td></tr>
            </tbody>
          </table>
        </div>

        <div style="margin-top:2.75rem;">
          <h2>${isEn ? 'Frequently Asked Questions' : 'Preguntas frecuentes'}</h2>
          <div class="editorial-faq-list">
            ${appFaqs.map((f) => `<details class="editorial-faq-item"><summary>${esc(f.q)}</summary><p>${esc(f.a)}</p></details>`).join('\n            ')}
          </div>
        </div>

        <div style="margin-top:2.5rem;display:flex;flex-wrap:wrap;gap:0.85rem;align-items:center;">
          <a href="${ED.googlePlayUrl}" target="_blank" rel="noopener noreferrer" class="btn-google-play">${ic('google-play', 'rl-icon-sm')} ${isEn ? 'Get it on Google Play' : 'Descargar en Google Play'}</a>
          <a href="${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}" class="btn-editorial outline">${ic('grid-sudoku', 'rl-icon-sm')} ${isEn ? 'Play Sudoku on Web' : 'Jugar Sudoku en la Web'}</a>
          <a href="${isEn ? '/guides/offline-brain-training-games.html' : '/guias/juegos-mentales-sin-internet.html'}" class="btn-editorial outline">${ic('wifi-off', 'rl-icon-sm')} ${isEn ? 'Offline Games Guide' : 'Guía Juegos Offline'}</a>
          <a href="${isEn ? '/books/the-big-book-of-sudoku.html' : '/libros/the-big-book-of-sudoku.html'}" class="btn-editorial outline">${ic('book', 'rl-icon-sm')} The Big Book of Sudoku</a>
        </div>
      </div>
    </section>

    <div id="rl-lightbox-modal" class="rl-lightbox-modal" aria-hidden="true" role="dialog" aria-label="${isEn ? 'Screenshot viewer' : 'Visor de captura'}">
      <div class="rl-lightbox-inner">
        <button type="button" id="rl-lightbox-close" class="rl-lightbox-close" aria-label="${isEn ? 'Close' : 'Cerrar'}">${ic('x', 'rl-icon-sm')}</button>
        <img id="rl-lightbox-img" src="" alt="">
        <p id="rl-lightbox-caption" class="rl-lightbox-caption"></p>
      </div>
    </div>`;

  writeFile(
    isEn ? 'games/ruichis-lab-mental-games.html' : 'juegos/ruichis-lab-juegos-mentales.html',
    renderShell({
      lang,
      enPath: '/games/ruichis-lab-mental-games.html',
      esPath: '/juegos/ruichis-lab-juegos-mentales.html',
      title: isEn
        ? 'Ruichis Lab: Mental Games (Offline Android) | Ruichis Lab'
        : 'Juegos mentales: App Android Offline | Ruichis Lab',
      description: isEn
        ? 'Download Ruichis Lab: Mental Games on Google Play. 3D Chess, 3D Checkers, Sudoku Pro, and Word Search in ~6 MB, 100% offline, zero ads, 5 languages.'
        : 'Descarga Ruichis Lab: Juegos mentales en Google Play. Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras en ~6 MB, 100% offline y sin anuncios.',
      ogImage: OG_APP,
      ogImageAlt: 'Ruichis Lab: Mental Games — 3D Chess, Sudoku Pro & Word Search on Android',
      preloadImage: JM.screenshots[1].src,
      activeNav: 'android',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(bc),
        {
          '@type': 'MobileApplication',
          name: isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales',
          operatingSystem: 'Android',
          applicationCategory: 'GameApplication',
          downloadUrl: ED.googlePlayUrl,
          installUrl: ED.googlePlayUrl,
          softwareVersion: JM.version,
          fileSize: '6MB',
          inLanguage: ['es', 'en', 'pt', 'fr', 'de'],
          screenshot: JM.screenshots.map((s) => `${SITE}${s.src}`),
          offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
          publisher: { '@id': `${SITE}/#organization` }
        },
        {
          '@type': 'FAQPage',
          mainEntity: appFaqs.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } }))
        }
      ],
      bodyHtml,
      changefreq: 'monthly',
      priority: '0.92'
    })
  );
}

// ============================================================================
// 5. SOFTWARE HUB + RUICHIS LOCK + BOOK RANKER
// ============================================================================
function buildSoftware(lang) {
  const isEn = lang === 'en';
  const base = isEn ? '/software/' : '/es/software/';
  const bc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: 'Software', url: base }
  ];

  const hubBody = `
    ${renderBreadcrumbHtml(bc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'PRIVACY-FIRST SOFTWARE & APPS' : 'SOFTWARE Y APPS CON PRIVACIDAD LOCAL'}</span>
        <h1>${isEn ? 'Software & Applications' : 'Software y Aplicaciones'}</h1>
        <p class="subpage-lead">${isEn
          ? 'Focused tools built to run locally without ads or telemetry: our offline Android strategy suite, AES-256 Windows encryption vault, and KDP browser utility.'
          : 'Utilidades diseñadas para ejecutarse localmente sin anuncios ni telemetría: nuestra suite Android offline, bóveda AES-256 para Windows y extensión KDP.'}</p>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <div class="digital-lab-grid">
          <article class="lab-tool-card">
            <div>
              <div class="app-game-icon-box" style="margin-bottom:1rem;">${ic('android', 'rl-icon-md')}</div>
              <span class="lab-tool-badge">ANDROID - GOOGLE PLAY</span>
              <h3>${isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales'}</h3>
              <p>${isEn ? '3D Chess, 3D Checkers, Sudoku Pro, and Word Search. ~6 MB, 100% offline, zero ads.' : 'Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras. ~6 MB, 100% offline y sin anuncios.'}</p>
            </div>
            <div style="margin-top:1.1rem;"><a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}" class="btn-book-detail">${ic('smartphone', 'rl-icon-xs')} ${isEn ? 'Open App Page' : 'Ver App'}</a></div>
          </article>
          <article class="lab-tool-card">
            <div>
              <div class="app-game-icon-box" style="margin-bottom:1rem;">${ic('lock', 'rl-icon-md')}</div>
              <span class="lab-tool-badge">WINDOWS - MICROSOFT STORE</span>
              <h3>Ruichis Lock (AES-256)</h3>
              <p>${isEn ? 'Zero-knowledge AES-256 desktop file encryption for Windows 10 and 11.' : 'Cifrado local AES-256 con arquitectura de cero conocimiento para Windows 10 y 11.'}</p>
            </div>
            <div style="margin-top:1.1rem;"><a href="${base}ruichis-lock.html" class="btn-book-detail">${ic('shield-lock', 'rl-icon-xs')} ${isEn ? 'View Details' : 'Ver Detalles'}</a></div>
          </article>
          <article class="lab-tool-card">
            <div>
              <div class="app-game-icon-box" style="margin-bottom:1rem;">${ic('bar-chart', 'rl-icon-md')}</div>
              <span class="lab-tool-badge">CHROME EXTENSION - KDP</span>
              <h3>RuichisLab Book Ranker</h3>
              <p>${isEn ? 'Local Amazon KDP estimator for net royalties, printing costs, and BSR metrics.' : 'Utilidad local para autores Amazon KDP: regalías netas, costos de impresión y BSR.'}</p>
            </div>
            <div style="margin-top:1.1rem;"><a href="${base}book-ranker.html" class="btn-book-detail">${ic('file-text', 'rl-icon-xs')} ${isEn ? 'Details & Privacy' : 'Detalles y Privacidad'}</a></div>
          </article>
        </div>
      </div>
    </section>`;

  writeFile(
    isEn ? 'software/index.html' : 'es/software/index.html',
    renderShell({
      lang,
      enPath: '/software/',
      esPath: '/es/software/',
      title: isEn ? 'Software & Privacy-First Apps | Ruichis Lab' : 'Software y Apps de Privacidad | Ruichis Lab',
      description: isEn
        ? 'Explore Ruichis Lab software: Ruichis Lab: Mental Games (Android), Ruichis Lock AES-256 (Windows), and RuichisLab Book Ranker (Chrome).'
        : 'Explora el software de Ruichis Lab: Juegos mentales (Android), Ruichis Lock AES-256 (Windows) y RuichisLab Book Ranker (Chrome).',
      activeNav: 'software',
      jsonLdGraph: [orgJsonLd(), breadcrumbJsonLd(bc)],
      bodyHtml: hubBody,
      changefreq: 'monthly',
      priority: '0.8'
    })
  );

  // Ruichis Lock
  const rlBc = [...bc, { name: 'Ruichis Lock', url: `${base}ruichis-lock.html` }];
  const rlBody = `
    ${renderBreadcrumbHtml(rlBc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'DESKTOP SECURITY - WINDOWS 10 / 11' : 'SEGURIDAD DE ESCRITORIO - WINDOWS 10 / 11'}</span>
        <h1>Ruichis Lock: AES-256 File Encryption</h1>
        <p class="subpage-lead">${isEn
          ? 'Protect manuscripts, legal records, and private archives locally on Windows using industry-standard AES-256 encryption with a zero-knowledge workflow.'
          : 'Protege manuscritos, documentos legales y archivos confidenciales en Windows mediante cifrado AES-256 con política de cero conocimiento.'}</p>
        <div style="margin-top:1.35rem;display:flex;gap:0.75rem;flex-wrap:wrap;">
          <a href="${ED.microsoftStoreUrl}" target="_blank" rel="noopener noreferrer" class="btn-editorial primary">${ic('microsoft', 'rl-icon-sm')} ${isEn ? 'Get on Microsoft Store' : 'Obtener en Microsoft Store'}</a>
        </div>
      </div>
    </section>
    <section class="editorial-section">
      <div class="container">
        <h2>${isEn ? 'How It Works' : 'Cómo Funciona'}</h2>
        <div class="digital-lab-grid" style="margin-top:1.2rem;">
          <div class="lab-tool-card"><div class="app-game-icon-box" style="margin-bottom:0.85rem;">${ic('folder', 'rl-icon-md')}</div><h3>${isEn ? '1. Select' : '1. Selecciona'}</h3><p>${isEn ? 'Pick the file or folder you want to lock directly from Windows.' : 'Elige el archivo o carpeta que deseas resguardar desde tu equipo.'}</p></div>
          <div class="lab-tool-card"><div class="app-game-icon-box" style="margin-bottom:0.85rem;">${ic('key', 'rl-icon-md')}</div><h3>${isEn ? '2. Encrypt' : '2. Cifra'}</h3><p>${isEn ? 'Enter a strong password to generate an AES-256 encrypted container.' : 'Define una contraseña segura para generar un contenedor AES-256.'}</p></div>
          <div class="lab-tool-card"><div class="app-game-icon-box" style="margin-bottom:0.85rem;">${ic('shield-lock', 'rl-icon-md')}</div><h3>${isEn ? '3. Protect' : '3. Protege'}</h3><p>${isEn ? 'Only your password can unlock the original content. Nothing leaves your PC.' : 'Solo tu clave puede restaurar el archivo original. Nada sale de tu PC.'}</p></div>
        </div>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <h2 style="margin-bottom:1rem;">${isEn ? 'Technical Specifications' : 'Especificaciones Técnicas'}</h2>
        <div class="spec-table-wrap">
          <table class="spec-table">
            <tbody>
              <tr><th>${isEn ? 'Encryption Algorithm' : 'Algoritmo de cifrado'}</th><td>AES-256 (Advanced Encryption Standard)</td></tr>
              <tr><th>${isEn ? 'Mode of Operation' : 'Modo de operación'}</th><td>CBC (Cipher Block Chaining)</td></tr>
              <tr><th>${isEn ? 'Platform' : 'Plataforma'}</th><td>Windows 10 &amp; Windows 11 (64-bit native)</td></tr>
              <tr><th>${isEn ? 'Privacy Model' : 'Privacidad'}</th><td>${isEn ? 'Zero-Knowledge (100% offline processing)' : 'Cero Conocimiento (procesamiento 100% local)'}</td></tr>
              <tr><th>${isEn ? 'License' : 'Licencia'}</th><td>${isEn ? 'Freeware (Free)' : 'Freeware (Gratuito)'}</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>`;

  writeFile(
    isEn ? 'software/ruichis-lock.html' : 'es/software/ruichis-lock.html',
    renderShell({
      lang,
      enPath: '/software/ruichis-lock.html',
      esPath: '/es/software/ruichis-lock.html',
      title: isEn ? 'Ruichis Lock - AES-256 Encryption for Windows | Ruichis Lab' : 'Ruichis Lock - Cifrado AES-256 para Windows | Ruichis Lab',
      description: isEn
        ? 'Free AES-256 file encryption utility for Windows 10/11 with zero-knowledge local security. Available on Microsoft Store.'
        : 'Aplicación gratuita de cifrado AES-256 para Windows 10/11 con seguridad local de cero conocimiento. Disponible en Microsoft Store.',
      activeNav: 'software',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(rlBc),
        {
          '@type': 'SoftwareApplication',
          name: 'Ruichis Lock',
          operatingSystem: 'Windows 10, Windows 11',
          applicationCategory: 'SecurityApplication',
          downloadUrl: ED.microsoftStoreUrl,
          offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
          publisher: { '@id': `${SITE}/#organization` }
        }
      ],
      bodyHtml: rlBody,
      changefreq: 'monthly',
      priority: '0.75'
    })
  );

  // Book Ranker + Privacy Policy HTML
  const brBc = [...bc, { name: 'Book Ranker', url: `${base}book-ranker.html` }];
  const privacyEsMd = fs.readFileSync(path.join(ROOT, 'src', 'privacy.md'), 'utf8').replace(/^#\s+/m, '## ');
  const privacyEsHtml = parseMarkdown(privacyEsMd, 'Copiar').html;
  const privacyEnHtml = `
    <h2>Privacy Policy - RuichisLab Book Ranker</h2>
    <p><strong>Last updated:</strong> September 2026</p>
    <p>Ruichis Lab develops the RuichisLab Book Ranker browser extension. This policy explains with full transparency how technical information is handled while using the tool.</p>
    <ol>
      <li><strong>100% Local Operation:</strong> All calculations and interface overlays execute strictly inside local browser memory.</li>
      <li><strong>Zero Personal Data Collected:</strong> The extension does not collect, request, store, or transmit personal identifiers, accounts, financial details, or browsing history outside supported product pages.</li>
      <li><strong>Public Catalog Data Only:</strong> It reads only visible public fields inside Amazon product pages (list price, file size, BSR) solely to estimate net royalties and ad margins. Nothing is sent to external servers.</li>
      <li><strong>Technical Permissions:</strong> <code>activeTab</code> to run on the current book page, <code>storage</code> to save local UI preferences, and host permissions restricted to public Amazon domains.</li>
      <li><strong>No Remote Code:</strong> All source code is bundled locally inside the distributed extension.</li>
      <li><strong>Contact:</strong> <a href="mailto:${ED.email}">${ED.email}</a></li>
    </ol>`;

  const brBody = `
    ${renderBreadcrumbHtml(brBc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'CHROME EXTENSION - AMAZON KDP' : 'EXTENSIÓN CHROME - AMAZON KDP'}</span>
        <h1>RuichisLab Book Ranker</h1>
        <p class="subpage-lead">${isEn
          ? 'Real-time local royalty, printing cost, ad margin, and BSR estimation utility built for Amazon KDP authors and independent publishers.'
          : 'Utilidad especializada para autores y editores de Amazon KDP que estima regalías netas, costos de impresión, márgenes publicitarios y BSR de forma 100% local.'}</p>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <article class="ia-reader-article ia-markdown-body editorial-prose">
          ${isEn ? privacyEnHtml : privacyEsHtml}
        </article>
      </div>
    </section>`;

  writeFile(
    isEn ? 'software/book-ranker.html' : 'es/software/book-ranker.html',
    renderShell({
      lang,
      enPath: '/software/book-ranker.html',
      esPath: '/es/software/book-ranker.html',
      title: isEn ? 'Book Ranker: KDP Tool & Privacy | Ruichis Lab' : 'Book Ranker: Extensión KDP y Privacidad | Ruichis Lab',
      description: isEn
        ? '100% local Amazon KDP Chrome extension for estimating royalties, printing costs, ad margins, and BSR metrics. Read the full privacy policy.'
        : 'Extensión Chrome 100% local para autores de Amazon KDP: estima regalías, impresión y BSR. Consulta su funcionamiento y política de privacidad.',
      activeNav: 'software',
      jsonLdGraph: [orgJsonLd(), breadcrumbJsonLd(brBc)],
      bodyHtml: brBody,
      changefreq: 'monthly',
      priority: '0.7'
    })
  );
}

// ============================================================================
// 6. FREE AI COURSES ACADEMY HUB (/courses/ & /cursos/) + 60 LESSONS
// ============================================================================
function buildCourses(lang) {
  const isEn = lang === 'en';
  const basePath = isEn ? '/courses/' : '/cursos/';
  const academyName = isEn
    ? 'Free AI Courses: From Zero to Research'
    : 'Cursos Gratis de IA: De Cero a Investigación';
  const bcIdx = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Free AI Courses' : 'Cursos Gratis de IA', url: basePath }
  ];

  const firstLesson = IA_ARTS[0];
  const firstSlug = isEn ? firstLesson.enId : firstLesson.id;

  const pathCardsHtml = IA_RUTAS.map((ruta) => {
    const levelText = isEn ? ruta.badgeEn : ruta.badge;
    const shortTitle = isEn ? ruta.shortTitleEn : ruta.shortTitle;
    const outcome = isEn ? ruta.outcomeEn : ruta.outcome;
    return `
            <button type="button" class="academy-path-card" data-course-path="${ruta.id}" data-path-id="${ruta.id}" aria-pressed="false">
              <div class="academy-path-top">
                <span class="academy-path-num">${isEn ? 'PATH' : 'RUTA'} ${ruta.num}</span>
                <span class="academy-path-level">${esc(levelText)}</span>
              </div>
              <span class="academy-path-title">${esc(shortTitle)}</span>
              <span class="academy-path-outcome">${esc(outcome)}</span>
              <div class="academy-path-progress-row">
                <div class="academy-path-bar"><span class="academy-path-bar-fill"></span></div>
                <span class="academy-path-count">0 / ${ruta.lessons.length}</span>
              </div>
            </button>`;
  }).join('\n');

  const stageFilters = isEn
    ? [
        { v: 'todos', l: 'All Levels (30)' },
        { v: 'zero', l: 'From Zero' },
        { v: 'builder', l: 'Builder' },
        { v: 'research', l: 'Research Pro' }
      ]
    : [
        { v: 'todos', l: 'Todos los Niveles (30)' },
        { v: 'zero', l: 'Desde Cero' },
        { v: 'builder', l: 'Práctico' },
        { v: 'research', l: 'Investigación' }
      ];

  const renderLessonCard = (art) => {
    const slug = isEn ? art.enId : art.id;
    const title = isEn ? art.tituloEn : art.titulo;
    const catLabel = isEn ? art.categoriaLabelEn : art.categoriaLabel;
    const trackLabel = isEn ? (art.trackEn || art.track) : (art.trackEs || art.track);
    const stageLabel = isEn ? art.stageLabelEn : art.stageLabelEs;
    const time = isEn ? art.tiempoLecturaEn : art.tiempoLectura;
    const summary = isEn ? art.resumenEn : art.resumen;
    const tags = isEn ? art.tagsEn : art.tags;
    const numStr = pad2(art.lessonNum);
    const search = [
      `lesson ${numStr}`,
      `leccion ${numStr}`,
      art.courseCode || '',
      trackLabel || '',
      stageLabel || '',
      title,
      summary,
      catLabel,
      ...tags
    ].join(' ').toLowerCase();

    return `
              <a href="${basePath}${slug}.html" class="course-lesson-card ia-article-card" data-article-id="${slug}" data-canonical-id="${art.id}" data-path-id="${art.pathId}" data-course-path="${art.pathId}" data-lesson-num="${art.lessonNum}" data-stage="${art.stage}" data-cat="${art.categoria}" data-level="${art.stage}" data-search="${esc(search)}">
                <div class="course-card-top">
                  <div class="course-card-top-left">
                    <span class="course-num-badge">${numStr}</span>
                    <span class="stage-pill stage-${art.stage}">${esc(stageLabel)}</span>
                    <span class="course-done-badge" aria-hidden="true">${ic('check', 'rl-icon-xs')} ${isEn ? 'Done' : 'Lista'}</span>
                  </div>
                  <span class="course-time-badge">${ic('clock', 'rl-icon-xs')} ${esc(time)}</span>
                </div>
                <h3 class="course-card-title">${esc(title)}</h3>
                <p class="course-zero-hook">${esc(summary)}</p>
                <div class="ia-card-tags">${tags.slice(0, 3).map((t) => `<span>${esc(t)}</span>`).join('')}</div>
                <div class="course-card-footer">
                  <span class="ia-course-code">${esc(art.courseCode)}</span>
                  <span class="ia-card-cta">${isEn ? 'Open lesson' : 'Abrir lección'} ${ic('arrow-right', 'rl-icon-xs')}</span>
                </div>
              </a>`;
  };

  const pathGroupsHtml = IA_RUTAS.map((ruta) => {
    const groupLessons = IA_ARTS.filter((a) => a.pathId === ruta.id);
    const groupTitle = isEn ? ruta.tituloEn : ruta.titulo;
    const groupOutcome = isEn ? ruta.outcomeEn : ruta.outcome;
    const groupBadge = isEn ? ruta.badgeEn : ruta.badge;
    const firstNum = groupLessons.length ? pad2(groupLessons[0].lessonNum) : '01';
    const lastNum = groupLessons.length ? pad2(groupLessons[groupLessons.length - 1].lessonNum) : '06';
    return `
          <section class="academy-path-group" data-path-group="${ruta.id}" id="path-${ruta.id}">
            <div class="academy-path-group-header">
              <div class="academy-path-group-title-wrap">
                <span class="academy-group-kicker">${esc(groupBadge)}</span>
                <h2 class="academy-group-title">${esc(groupTitle)}</h2>
                <p class="academy-group-desc">${esc(groupOutcome)}</p>
              </div>
              <span class="academy-group-meta">${isEn ? `Lessons ${firstNum}–${lastNum}` : `Lecciones ${firstNum}–${lastNum}`}</span>
            </div>
            <div class="academy-lessons-grid">
              ${groupLessons.map(renderLessonCard).join('\n')}
            </div>
          </section>`;
  }).join('\n');

  const idxBody = `
    ${renderBreadcrumbHtml(bcIdx)}
    <section id="academy-hub" class="academy-hub-wrapper">
      <header class="academy-hero">
        <div class="container">
          <div class="academy-hero-grid">
            <div class="academy-hero-copy">
              <div class="academy-kicker">${ic('graduation-cap', 'rl-icon-xs')} ${isEn ? 'FREE AI ACADEMY · ZERO TO RESEARCH · RUICHIS LAB' : 'ACADEMIA GRATIS DE IA · DE CERO A INVESTIGACIÓN · RUICHIS LAB'}</div>
              <h1 class="academy-headline">${isEn ? 'Free AI Courses: <span class="accent">From Zero to Research</span>' : 'Cursos Gratis de IA: <span class="accent">De Cero a Investigación</span>'}</h1>
              <p class="academy-lead">${isEn
                ? 'Every single lesson starts with zero math and everyday analogies, then climbs smoothly into formal derivations, PyTorch implementations, interactive exercises, and deep annotated bibliographies.'
                : 'Cada lección empieza sin matemáticas y con analogías cotidianas, y asciende paso a paso hacia derivaciones formales, código PyTorch, ejercicios interactivos y bibliografía profunda anotada.'}</p>
              <div class="academy-hero-actions">
                <a id="academy-primary-cta" href="${basePath}${firstSlug}.html" class="btn-editorial primary">${ic('play', 'rl-icon-sm')} <span class="cta-label" data-cta-label>${isEn ? 'Start Free — Lesson 01' : 'Empezar Gratis — Lección 01'}</span></a>
                <a href="#academy-paths" class="btn-editorial outline">${ic('compass', 'rl-icon-sm')} ${isEn ? 'Explore 5 Guided Paths' : 'Ver las 5 Rutas'}</a>
              </div>
              <div class="academy-proof-badges">
                <span class="academy-proof-item">${isEn ? '100% Free · Zero Signup' : '100% Gratis · Sin Registro'}</span>
                <span class="academy-proof-item">${isEn ? '5 Paths · 30 Lessons' : '5 Rutas · 30 Lecciones'}</span>
                <span class="academy-proof-item">${isEn ? 'Zero-Math to Research Switch' : 'Selector Cero a Investigación'}</span>
                <span class="academy-proof-item">${isEn ? 'Bilingual EN / ES' : 'Bilingüe ES / EN'}</span>
              </div>
            </div>

            <aside id="academy-progress-card" class="academy-progress-card" aria-label="${isEn ? 'Your learning progress' : 'Tu progreso de aprendizaje'}">
              <div class="academy-progress-header">
                <span class="academy-progress-label">${isEn ? 'YOUR PROGRESS' : 'TU PROGRESO'}</span>
                <span id="academy-rank-pill" class="academy-rank-pill">${isEn ? 'Explorer' : 'Explorador'}</span>
              </div>
              <div class="academy-ring-row">
                <div class="academy-ring-wrap">
                  <svg class="academy-ring-svg" viewBox="0 0 120 120" width="108" height="108" aria-hidden="true">
                    <circle class="academy-ring-track" cx="60" cy="60" r="52"></circle>
                    <circle id="academy-ring-fill" class="academy-ring-fill" cx="60" cy="60" r="52" stroke-dasharray="326.73" stroke-dashoffset="326.73"></circle>
                  </svg>
                  <div class="academy-ring-center">
                    <span id="academy-pct-text" class="academy-pct-text">0%</span>
                  </div>
                </div>
                <div class="academy-progress-stats">
                  <div id="academy-done-count" class="academy-done-count">0 / 30</div>
                  <p class="academy-progress-caption">${isEn
                    ? 'Progress syncs privately in your browser across English and Spanish lessons.'
                    : 'Tu progreso se guarda en tu navegador y se sincroniza entre español e inglés.'}</p>
                </div>
              </div>
              <div class="academy-progress-footer">
                <div class="ia-progress-track" style="width:100%;height:6px;"><div id="ia-curriculum-fill" class="ia-progress-fill"></div></div>
                <div id="ia-curriculum-text" style="font-family:var(--font-mono);font-size:0.72rem;color:var(--text-muted);">0 / 30 ${isEn ? 'lessons completed' : 'lecciones completadas'}</div>
              </div>
            </aside>
          </div>
        </div>
      </header>

      <section id="academy-paths" class="editorial-section academy-paths-section" style="border-bottom:none;">
        <div class="container">
          <div class="academy-paths-header">
            <div>
              <span class="section-kicker" style="margin-bottom:0.25rem;">${isEn ? 'GUIDED SYLLABUS · STEP BY STEP' : 'PLAN DE ESTUDIOS GUIADO · PASO A PASO'}</span>
              <h2 class="academy-paths-title">${isEn ? '5 Learning Paths from Zero to Research' : '5 Rutas Guiadas de Cero a Investigación'}</h2>
            </div>
            <button type="button" class="filter-pill active" data-course-path="all" aria-pressed="true">${ic('layers', 'rl-icon-xs')} ${isEn ? 'All 5 Paths (30)' : 'Todas las Rutas (30)'}</button>
          </div>

          <div class="academy-paths-grid">
            ${pathCardsHtml}
          </div>

          <div class="ia-controls-panel" style="margin-top:1.75rem;">
            <div class="ia-search-row">
              <div class="ia-search-input-wrap">
                <span class="ia-search-icon" aria-hidden="true">${ic('search', 'rl-icon-xs')}</span>
                <input type="search" id="ia-search" class="ia-search-input" placeholder="${isEn ? 'Search topic, code, or skill (RL-301, Transformer, Prompt, LoRA, RAG)...' : 'Buscar tema, código o habilidad (RL-301, Transformer, Prompt, LoRA, RAG)...'}" autocomplete="off" aria-label="${isEn ? 'Search Free AI Courses' : 'Buscar en los Cursos Gratis de IA'}">
              </div>
              <div class="ia-quick-actions">
                <button type="button" class="btn-puzzle-tool" id="btn-ia-random">${ic('shuffle', 'rl-icon-xs')} ${isEn ? 'Random' : 'Aleatorio'}</button>
                <button type="button" class="btn-puzzle-tool" id="btn-ia-bookmarks" aria-pressed="false">${ic('bookmark', 'rl-icon-xs')} ${isEn ? 'Saved' : 'Guardados'} (<span id="ia-bookmarks-count">0</span>)</button>
                <button type="button" class="btn-puzzle-tool" id="btn-ia-completed" aria-pressed="false">${ic('check-circle', 'rl-icon-xs')} ${isEn ? 'Completed' : 'Completadas'} (<span id="ia-completed-count">0</span>)</button>
              </div>
            </div>
            <div class="ia-meta-bar">
              <div class="ia-level-filters" role="group" aria-label="${isEn ? 'Filter by learning stage' : 'Filtrar por nivel'}">
                ${stageFilters.map((st, idx) => `<button type="button" class="ia-level-btn${idx === 0 ? ' active' : ''}" data-course-stage="${st.v}" data-ia-level="${st.v}">${st.l}</button>`).join('\n                ')}
              </div>
              <div class="ia-results-count" id="ia-results-count">${isEn ? 'Showing 30 of 30 lessons' : 'Mostrando 30 de 30 lecciones'}</div>
            </div>
          </div>

          <div id="ia-articles-grid" class="academy-curriculum-groups">
            ${pathGroupsHtml}
          </div>

          <div id="ia-empty-state" class="ia-empty-state" hidden>
            <h3>${isEn ? 'No lessons match your filters' : 'No se encontraron lecciones con ese criterio'}</h3>
            <button type="button" class="btn-editorial outline" id="btn-ia-reset-filters" data-reset-academy-filters style="margin-top:0.85rem;">${isEn ? 'Show all 30 lessons' : 'Mostrar las 30 lecciones'}</button>
          </div>
        </div>
      </section>
    </section>`;

  const hubDesc = isEn
    ? 'Learn AI free from zero to research across 5 guided paths and 30 bilingual lessons with no-math intros, PyTorch code, exercises, and deep bibliographies.'
    : 'Aprende IA gratis de cero a investigación con 5 rutas guiadas y 30 lecciones bilingües: intuición sin fórmulas, código PyTorch, ejercicios y bibliografía.';

  writeFile(
    isEn ? 'courses/index.html' : 'cursos/index.html',
    renderShell({
      lang,
      enPath: '/courses/',
      esPath: '/cursos/',
      title: isEn
        ? 'Free AI Courses: Zero to Research | Ruichis Lab'
        : 'Cursos Gratis de IA: De Cero a Avanzado | Ruichis Lab',
      description: fitDescription(hubDesc, 158),
      activeNav: 'courses',
      extraScripts: '<script src="/src/js/enciclopedia-datos.js"></script>',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(bcIdx),
        {
          '@type': 'Course',
          name: academyName,
          description: fitDescription(hubDesc, 158),
          url: `${SITE}${basePath}`,
          inLanguage: lang,
          isAccessibleForFree: true,
          educationalLevel: 'Beginner to Graduate',
          provider: { '@id': `${SITE}/#organization` },
          offers: {
            '@type': 'Offer',
            category: 'Free',
            price: '0',
            priceCurrency: 'USD',
            availability: 'https://schema.org/InStock'
          },
          hasCourseInstance: {
            '@type': 'CourseInstance',
            courseMode: 'online',
            courseWorkload: 'PT10H'
          }
        },
        {
          '@type': 'ItemList',
          name: academyName,
          numberOfItems: IA_ARTS.length,
          itemListElement: IA_ARTS.map((a) => ({
            '@type': 'ListItem',
            position: a.lessonNum,
            url: `${SITE}${basePath}${isEn ? a.enId : a.id}.html`,
            name: `${isEn ? 'Lesson' : 'Lección'} ${pad2(a.lessonNum)}: ${isEn ? a.tituloEn : a.titulo}`
          }))
        }
      ],
      bodyHtml: idxBody,
      changefreq: 'weekly',
      priority: '0.95'
    })
  );

  const katexHead = `<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">`;
  const katexScripts = `<script src="/src/js/enciclopedia-datos.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <script>
    (function(){
      var done=false;
      function renderKatex(){
        if(done) return;
        var el=document.getElementById('ia-static-article');
        if(el && typeof window.renderMathInElement==='function'){
          done=true;
          window.renderMathInElement(el,{
            delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],
            ignoredTags:['script','noscript','style','textarea','pre','code'],
            throwOnError:false
          });
        }
      }
      document.addEventListener('DOMContentLoaded',renderKatex);
      window.addEventListener('load',renderKatex);
    })();
  </script>`;

  // 30 Sequential Lesson Pages per Language (60 Total)
  IA_ARTS.forEach((art, idx) => {
    const slug = isEn ? art.enId : art.id;
    const mdDir = isEn ? 'ia-en' : 'ia';
    const mdPath = path.join(ROOT, 'src', 'modulos', mdDir, `${slug}.md`);
    if (!fs.existsSync(mdPath)) {
      throw new Error(`Missing markdown file: ${mdPath}`);
    }
    const mdRaw = fs.readFileSync(mdPath, 'utf8');
    const parsed = parseMarkdown(mdRaw, isEn ? 'Copy' : 'Copiar', lang, { courseLayers: true });
    const title = isEn ? art.tituloEn : art.titulo;
    const trackLabel = isEn ? (art.trackEn || art.track) : (art.trackEs || art.track);
    const stageLabel = isEn ? art.stageLabelEn : art.stageLabelEs;
    const mathDepthLabel = isEn ? (art.mathDepthEn || art.mathDepth) : (art.mathDepthEs || art.mathDepth);
    const courseCode = art.courseCode || `RL-1${pad2(art.lessonNum)}`;
    const lessonNumStr = pad2(art.lessonNum);
    const time = isEn ? art.tiempoLecturaEn : art.tiempoLectura;
    const summary = isEn ? art.resumenEn : art.resumen;
    const wordCount = countWords(mdRaw);
    const refCount = parsed.refCount || 0;
    const timeRequired = parseMinutesToIso(time);
    const tagsArr = isEn ? art.tagsEn : art.tags;
    const ogCard = isEn ? OG_EN : OG_ES;

    const prevArt = idx > 0 ? IA_ARTS[idx - 1] : null;
    const nextArt = idx < IA_ARTS.length - 1 ? IA_ARTS[idx + 1] : null;

    const prereqChips = (art.prerrequisitos || [])
      .map((pid) => IA_BY_ID[pid])
      .filter(Boolean)
      .map((p) => {
        const pSlug = isEn ? p.enId : p.id;
        const pTitle = isEn ? p.tituloEn : p.titulo;
        return `<a href="${basePath}${pSlug}.html" class="ia-prereq-chip"><span>${esc(p.courseCode || '')}</span> ${esc(pTitle)}</a>`;
      })
      .join('\n                ');

    const relCards = (art.relacionados || [])
      .map((rid) => IA_BY_ID[rid])
      .filter(Boolean)
      .map((r) => {
        const rSlug = isEn ? r.enId : r.id;
        return `<a href="${basePath}${rSlug}.html" class="ia-related-card" style="text-decoration:none;color:inherit;">
          <span class="ia-rel-icon">${ic(r.icon, 'rl-icon-md')}</span>
          <div><strong>${esc(isEn ? r.tituloEn : r.titulo)}</strong><span>${esc(r.courseCode || '')} - ${esc(isEn ? r.tiempoLecturaEn : r.tiempoLectura)}</span></div>
        </a>`;
      })
      .join('\n                ');

    const tocHtml = parsed.toc
      .map((item) => `<li class="${item.level === 3 ? 'toc-sub' : 'toc-main'}" data-depth="${item.depth || 'builder'}"><a href="#${item.id}">${esc(item.text)}</a></li>`)
      .join('\n              ');

    const artPath = `${basePath}${slug}.html`;
    const canonicalArtUrl = `${SITE}${artPath}`;
    const citeKey = `ruichislab2026_${slug.replace(/[^a-z0-9]+/gi, '_')}`;
    const bibtexStr = [
      `@misc{${citeKey},`,
      `  author       = {{Ruichis Lab}},`,
      `  title        = {{${title}}},`,
      `  year         = {2026},`,
      `  howpublished = {${academyName} — Ruichis Lab (${canonicalArtUrl})},`,
      `  note         = {${isEn ? 'Lesson' : 'Lección'} ${lessonNumStr} (${courseCode})}`,
      `}`
    ].join('\n');
    const apaStr = isEn
      ? `Ruichis Lab. (2026). ${title} [Lesson ${lessonNumStr}, ${courseCode}]. ${academyName}. ${canonicalArtUrl}`
      : `Ruichis Lab. (2026). ${title} [Lección ${lessonNumStr}, ${courseCode}]. ${academyName}. ${canonicalArtUrl}`;

    const bc = [
      { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
      { name: isEn ? 'Free AI Courses' : 'Cursos Gratis de IA', url: basePath },
      { name: `${isEn ? 'Lesson' : 'Lección'} ${lessonNumStr}: ${title}`, url: artPath }
    ];

    const bodyHtml = `
      ${renderBreadcrumbHtml(bc)}
      <section class="editorial-section ia-encyclopedia-section" style="padding-top:1.75rem;border-bottom:none;">
        <div class="container">
          <div class="ia-reader-topbar" style="margin-bottom:1rem;">
            <a href="${basePath}" class="btn-puzzle-tool" style="text-decoration:none;">${ic('arrow-left', 'rl-icon-xs')} ${isEn ? 'All 30 Lessons' : 'Todas las Lecciones'}</a>
            <div class="ia-reader-badges">
              <span class="course-num-badge">${isEn ? 'Lesson' : 'Lección'} ${lessonNumStr} / 30</span>
              <span class="stage-pill stage-${art.stage}">${esc(stageLabel)}</span>
              <span class="ia-time-badge">${ic('clock', 'rl-icon-xs')} ${esc(time)}</span>
            </div>
            <div class="ia-reader-actions">
              <button type="button" class="btn-puzzle-tool" id="btn-ia-toggle-bookmark">${ic('bookmark', 'rl-icon-xs')} ${isEn ? 'Save' : 'Guardar'}</button>
              <button type="button" class="btn-puzzle-tool" id="btn-ia-share-article">${ic('copy', 'rl-icon-xs')} ${isEn ? 'Copy Link' : 'Copiar Enlace'}</button>
            </div>
          </div>

          <div id="course-depth-switcher" class="course-depth-switcher" role="group" aria-label="${isEn ? 'Reading depth mode' : 'Modo de profundidad de lectura'}">
            <span class="course-depth-label">${ic('sliders', 'rl-icon-xs')} ${isEn ? 'READING DEPTH' : 'NIVEL DE LECTURA'}</span>
            <div class="course-depth-buttons">
              <button type="button" class="course-depth-btn active" data-depth-mode="all" aria-pressed="true">${isEn ? 'Complete (Zero -&gt; Research)' : 'Completo (Cero -&gt; Investigación)'}</button>
              <button type="button" class="course-depth-btn" data-depth-mode="zero" aria-pressed="false">${isEn ? 'Start Simple (No Math)' : 'Solo Desde Cero'}</button>
              <button type="button" class="course-depth-btn" data-depth-mode="research" aria-pressed="false">${isEn ? 'Research Pro' : 'Investigación Pro'}</button>
            </div>
          </div>

          <div class="ia-course-meta-bar" aria-label="${isEn ? 'Lesson curriculum metadata' : 'Metadatos curriculares de la lección'}">
            <span class="ia-course-code">${esc(courseCode)}</span>
            <span class="ia-track-pill">${ic('graduation-cap', 'rl-icon-xs')} ${esc(trackLabel)}</span>
            <span class="ia-math-depth-pill">${isEn ? 'Depth:' : 'Rigor:'} ${esc(mathDepthLabel)}</span>
            <span class="ia-meta-stat">~${wordCount.toLocaleString('en-US')} ${isEn ? 'words' : 'palabras'}</span>
            <span class="ia-meta-stat">${ic('books', 'rl-icon-xs')} ${refCount} ${isEn ? 'References' : 'Referencias'}</span>
            <span class="ia-meta-stat">${ic('clock', 'rl-icon-xs')} ${esc(time)}</span>
          </div>
          ${prereqChips ? `<div class="ia-prereq-strip"><span class="ia-prereq-label">${isEn ? 'Prerequisites:' : 'Prerrequisitos:'}</span><div class="ia-prereq-chips">${prereqChips}</div></div>` : ''}

          <div class="ia-reader-layout">
            <nav class="ia-reader-toc-card" aria-label="${isEn ? 'Table of Contents' : 'Tabla de contenidos'}">
              <div class="ia-toc-title">${isEn ? 'LESSON OUTLINE' : 'CONTENIDO'}</div>
              <ul id="ia-reader-toc" class="ia-toc-list">
                ${tocHtml}
              </ul>
            </nav>

            <article id="ia-static-article" data-article-id="${slug}" data-canonical-id="${art.id}" data-lesson-num="${art.lessonNum}" data-path-id="${art.pathId}" class="ia-reader-article">
              <div class="ia-markdown-body">
                ${parsed.html}
              </div>

              <div id="course-unlock-research-banner" hidden>
                <div style="flex:1 1 280px;min-width:0;">
                  <span class="course-tier-badge tier-research">${isEn ? 'READY FOR FULL DEPTH?' : '¿LISTO PARA PROFUNDIZAR?'}</span>
                  <h3 style="margin:0 0 0.35rem;font-size:1.2rem;">${isEn ? 'Unlock Formal Math, Production Code & Annotated References' : 'Desbloquea Matemática Formal, Código y Bibliografía Anotada'}</h3>
                  <p style="margin:0;color:var(--text-secondary);font-size:0.9rem;line-height:1.55;">${isEn
                    ? 'You completed the zero-math foundation. Switch back to Complete Mode to explore equations, implementations, seminar problems, and primary papers.'
                    : 'Ya completaste la base sin matemáticas. Cambia al Modo Completo para explorar ecuaciones, código, ejercicios de seminario y literatura primaria.'}</p>
                </div>
                <button type="button" id="btn-unlock-research" class="btn-editorial primary">${ic('bolt', 'rl-icon-sm')} ${isEn ? 'Unlock Full Research View' : 'Ver Lección Completa'}</button>
              </div>

              <div class="course-complete-bar">
                <div class="course-complete-left">
                  <button type="button" id="btn-mark-lesson-complete" data-canonical-id="${art.id}" aria-pressed="false">${ic('check-circle', 'rl-icon-sm')} ${isEn ? 'Mark as Completed' : 'Marcar como Completada'}</button>
                  <span id="lesson-progress-mini">0 / 30</span>
                </div>
                <div class="course-complete-right">
                  ${nextArt
                    ? `<a href="${basePath}${isEn ? nextArt.enId : nextArt.id}.html" class="btn-editorial primary">${isEn ? `Next: Lesson ${pad2(nextArt.lessonNum)}` : `Siguiente: Lección ${pad2(nextArt.lessonNum)}`} ${ic('arrow-right', 'rl-icon-xs')}</a>`
                    : `<a href="${basePath}" class="btn-editorial primary">${ic('award', 'rl-icon-xs')} ${isEn ? 'Back to Academy Hub' : 'Volver a la Academia'}</a>`}
                </div>
              </div>

              <section id="ia-cite-box" class="ia-cite-box" aria-label="${isEn ? 'Cite this lesson' : 'Citar esta lección'}">
                <div class="ia-cite-header">
                  <h3>${ic('file-text', 'rl-icon-xs')} ${isEn ? 'Cite This Lesson' : 'Citar esta Lección'}</h3>
                  <div class="ia-cite-tabs" role="tablist">
                    <button type="button" class="ia-cite-tab active" data-cite-tab="bibtex" role="tab" aria-selected="true">BibTeX</button>
                    <button type="button" class="ia-cite-tab" data-cite-tab="apa" role="tab" aria-selected="false">APA</button>
                  </div>
                </div>
                <pre class="ia-cite-pre active" data-cite-panel="bibtex"><code>${esc(bibtexStr)}</code></pre>
                <pre class="ia-cite-pre" data-cite-panel="apa" hidden><code>${esc(apaStr)}</code></pre>
                <div class="ia-cite-actions">
                  <button type="button" id="btn-copy-citation" class="btn-puzzle-tool">${ic('copy', 'rl-icon-xs')} ${isEn ? 'Copy Citation' : 'Copiar Cita'}</button>
                </div>
              </section>

              ${relCards ? `<div class="ia-related-section"><h3>${isEn ? 'Related Lessons' : 'Lecciones Relacionadas'}</h3><div class="ia-related-grid">${relCards}</div></div>` : ''}

              <div class="ia-prev-next-nav">
                ${prevArt
                  ? `<a href="${basePath}${isEn ? prevArt.enId : prevArt.id}.html" class="ia-pn-btn" style="text-decoration:none;color:inherit;"><span>${ic('arrow-left', 'rl-icon-xs')} ${isEn ? `Lesson ${pad2(prevArt.lessonNum)}` : `Lección ${pad2(prevArt.lessonNum)}`}</span><strong>${esc(isEn ? prevArt.tituloEn : prevArt.titulo)}</strong></a>`
                  : '<div></div>'}
                ${nextArt
                  ? `<a href="${basePath}${isEn ? nextArt.enId : nextArt.id}.html" class="ia-pn-btn next" style="text-decoration:none;color:inherit;"><span>${isEn ? `Lesson ${pad2(nextArt.lessonNum)}` : `Lección ${pad2(nextArt.lessonNum)}`} ${ic('arrow-right', 'rl-icon-xs')}</span><strong>${esc(isEn ? nextArt.tituloEn : nextArt.titulo)}</strong></a>`
                  : ''}
              </div>
            </article>
          </div>
          ${renderRetentionNext(lang, [
            { href: isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html', kicker: isEn ? '3-MINUTE FOCUS RESET' : 'PAUSA COGNITIVA', title: isEn ? 'Play Free 9x9 Sudoku' : 'Jugar Sudoku 9x9 Gratis', desc: isEn ? 'Clear attention residue after studying with one quick ad-free puzzle.' : 'Despeja el residuo atencional tras estudiar con un tablero rápido sin anuncios.' },
            { href: isEn ? '/books/asymmetric-productivity-en.html' : '/libros/productividad-asimetrica-es.html', kicker: isEn ? 'FROM RUICHIS LAB PRESS' : 'EDITORIAL RUICHIS LAB', title: isEn ? 'Asymmetric Productivity' : 'Productividad Asimétrica', desc: isEn ? 'Learn the 2-hour deep execution system on Amazon Kindle and paperback.' : 'Conoce el protocolo de ejecución profunda en bloques de 2 horas en Amazon.' }
          ])}
        </div>
      </section>`;

    const lessonDesc = ensureDescRange(
      summary,
      isEn
        ? 'Free AI course lesson from zero intuition to research depth, code, and references.'
        : 'Lección gratis de IA desde intuición sin fórmulas hasta rigor de investigación y código.',
      120,
      158
    );

    writeFile(
      isEn ? `courses/${art.enId}.html` : `cursos/${art.id}.html`,
      renderShell({
        lang,
        enPath: `/courses/${art.enId}.html`,
        esPath: `/cursos/${art.id}.html`,
        title: fitTitle(title, ' | Ruichis Lab', 62),
        description: lessonDesc,
        ogType: 'article',
        ogImage: ogCard,
        ogImageAlt: title,
        activeNav: 'courses',
        extraHead: katexHead,
        extraScripts: katexScripts,
        jsonLdGraph: [
          orgJsonLd(),
          breadcrumbJsonLd(bc),
          {
            '@type': ['LearningResource', 'TechArticle'],
            headline: title,
            name: title,
            description: lessonDesc,
            inLanguage: lang,
            isAccessibleForFree: true,
            position: art.lessonNum,
            image: ogCard,
            wordCount,
            timeRequired,
            proficiencyLevel: art.mathDepthEn || 'Beginner to Graduate',
            educationalLevel: 'Beginner to Graduate',
            learningResourceType: 'Lesson',
            isPartOf: {
              '@type': 'Course',
              name: academyName,
              url: `${SITE}${basePath}`
            },
            keywords: Array.isArray(tagsArr) ? tagsArr.join(', ') : '',
            datePublished: '2026-10-01',
            dateModified: TODAY,
            author: { '@id': `${SITE}/#organization` },
            publisher: { '@id': `${SITE}/#organization` },
            mainEntityOfPage: { '@type': 'WebPage', '@id': `${SITE}${artPath}` }
          }
        ],
        bodyHtml,
        changefreq: 'monthly',
        priority: '0.82'
      })
    );
  });
}

// ============================================================================
// 7. STUDIO / ABOUT + CONTACT
// ============================================================================
function buildAboutAndContact(lang) {
  const isEn = lang === 'en';
  const aboutPath = isEn ? '/about/' : '/estudio/';
  const aboutBc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'About' : 'Estudio', url: aboutPath }
  ];
  const aboutBody = `
    ${renderBreadcrumbHtml(aboutBc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'INDEPENDENT STUDIO - BOGOTA, COLOMBIA' : 'ESTUDIO INDEPENDIENTE - BOGOTÁ, COLOMBIA'}</span>
        <h1>${isEn ? 'About Ruichis Lab' : 'Acerca de Ruichis Lab'}</h1>
        <p class="subpage-lead">${isEn
          ? 'We build books, ad-free logic puzzles, and offline software designed to restore deep focus and intellectual autonomy in a distracted digital world.'
          : 'Creamos libros, pasatiempos sin anuncios y software offline concebidos para devolver el foco profundo y la autonomía intelectual frente a la distracción digital.'}</p>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <div class="about-studio-card">
          <div class="about-studio-header">
            <div class="about-monogram">RL</div>
            <div class="about-header-text">
              <h2 class="about-studio-title">Ruichis Lab</h2>
              <span class="about-studio-tagline">${isEn ? 'Cognitive Engineering, Publishing & Offline Software' : 'Ingeniería Cognitiva, Publicaciones y Software Offline'}</span>
            </div>
          </div>
          <p class="about-studio-bio">${isEn
            ? 'Ruichis Lab develops independent publications on Amazon KDP alongside privacy-first digital tools. From Asymmetric Productivity and The Big Book of Sudoku to the offline Android app Ruichis Lab: Mental Games and our Free AI Courses academy (30 bilingual lessons from zero to research), every release shares one standard: respect the user\'s time, attention, and privacy.'
            : 'Ruichis Lab desarrolla obras independientes en Amazon KDP junto a utilidades digitales centradas en la privacidad. Desde Productividad Asimétrica y The Big Book of Sudoku hasta la app Android offline Juegos mentales y nuestros Cursos Gratis de IA (30 lecciones bilingües de cero a investigación), todo comparte una regla: respetar el tiempo, la atención y la privacidad del usuario.'}</p>
          <div class="about-pillars-grid">
            <div class="about-pillar-item">
              <div class="pillar-icon">${ic('bolt', 'rl-icon-lg')}</div>
              <h3 class="pillar-title">${isEn ? 'Asymmetric Productivity' : 'Productividad Asimétrica'}</h3>
              <p class="pillar-desc">${isEn ? 'Frameworks for compressing reactive workweeks into uninterrupted two-hour deep-focus blocks.' : 'Sistemas para concentrar semanas de trabajo reactivo en bloques puros de foco de dos horas.'}</p>
            </div>
            <div class="about-pillar-item">
              <div class="pillar-icon">${ic('grid-sudoku', 'rl-icon-lg')}</div>
              <h3 class="pillar-title">${isEn ? 'Ad-Free Brain Training' : 'Entrenamiento Sin Anuncios'}</h3>
              <p class="pillar-desc">${isEn ? 'Paper books, browser games, and offline mobile apps built without banners, pop-ups, or trackers.' : 'Libros en papel, juegos web y apps móviles offline sin banners, ventanas invasivas ni rastreadores.'}</p>
            </div>
            <div class="about-pillar-item">
              <div class="pillar-icon">${ic('shield-lock', 'rl-icon-lg')}</div>
              <h3 class="pillar-title">${isEn ? 'Local-First Privacy' : 'Privacidad Local'}</h3>
              <p class="pillar-desc">${isEn ? 'Software engineered to run cleanly on your own device without forcing cloud accounts or telemetry.' : 'Software pensado para funcionar en tu propio dispositivo sin cuentas obligatorias ni telemetría.'}</p>
            </div>
          </div>
        </div>
      </div>
    </section>`;

  writeFile(
    isEn ? 'about/index.html' : 'estudio/index.html',
    renderShell({
      lang,
      enPath: '/about/',
      esPath: '/estudio/',
      title: isEn ? 'About Ruichis Lab - Books, Logic Games & Offline Software' : 'Acerca de Ruichis Lab - Editorial y Software Independiente',
      description: isEn
        ? 'Learn about Ruichis Lab, an independent studio in Bogota building deep-focus books, puzzle collections, ad-free games, and offline privacy-first apps.'
        : 'Conoce Ruichis Lab, un estudio independiente en Bogotá dedicado a libros de foco profundo, pasatiempos, juegos sin anuncios y apps offline.',
      activeNav: 'about',
      jsonLdGraph: [orgJsonLd(), breadcrumbJsonLd(aboutBc), { '@type': 'AboutPage', name: 'Ruichis Lab', url: `${SITE}${aboutPath}`, inLanguage: lang }],
      bodyHtml: aboutBody,
      changefreq: 'monthly',
      priority: '0.75'
    })
  );

  // Contact Page
  const contactPath = isEn ? '/contact/' : '/contacto/';
  const contactBc = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'Contact' : 'Contacto', url: contactPath }
  ];
  const contactFaqs = isEn
    ? [
        { q: 'Where can I buy Ruichis Lab books?', a: 'All five books (including The Big Book of Sudoku and Asymmetric Productivity) are sold on Amazon in paperback and/or Kindle editions.' },
        { q: 'Where can I download the Mental Games Android app?', a: 'Ruichis Lab: Mental Games is available directly on Google Play with zero ads and 100% offline operation.' },
        { q: 'How can I report a bug or suggest a feature?', a: 'Write to contacto@ruichislab.com or use the contact form above with the app or book name.' }
      ]
    : [
        { q: '¿Dónde se consiguen los libros de Ruichis Lab?', a: 'Los cinco libros (incluyendo The Big Book of Sudoku y Productividad Asimétrica) están disponibles en Amazon en tapa blanda y/o Kindle.' },
        { q: '¿Dónde descargo la app Android de Juegos mentales?', a: 'Ruichis Lab: Juegos mentales está disponible directamente en Google Play, 100% sin conexión y sin anuncios.' },
        { q: '¿Cómo reporto un error o envío una sugerencia?', a: 'Escríbenos a contacto@ruichislab.com o usa el formulario indicando el libro o la app.' }
      ];

  const contactBody = `
    ${renderBreadcrumbHtml(contactBc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'DIRECT INQUIRIES & FEEDBACK' : 'CONSULTAS, PRENSA Y SOPORTE'}</span>
        <h1>${isEn ? 'Contact Ruichis Lab' : 'Contacto con Ruichis Lab'}</h1>
        <p class="subpage-lead">${isEn
          ? 'Reach out about our books on Amazon, the Mental Games Android app, software utilities, press, or collaborations.'
          : 'Escríbenos sobre nuestros libros en Amazon, la app Android Juegos mentales, software, prensa o colaboraciones.'}</p>
      </div>
    </section>
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <div class="editorial-contact-grid">
          <div class="editorial-form-card">
            <h2 style="margin-bottom:1.15rem;">${isEn ? 'Send a Message' : 'Enviar un Mensaje'}</h2>
            <form id="rl-contact-form" action="#" method="POST">
              <div class="editorial-form-field">
                <label for="contact-nombre">${isEn ? 'YOUR NAME' : 'TU NOMBRE'}</label>
                <input type="text" id="contact-nombre" name="nombre" class="editorial-input" placeholder="${isEn ? 'Full name' : 'Nombre completo'}" required>
              </div>
              <div class="editorial-form-field">
                <label for="contact-email">${isEn ? 'YOUR EMAIL' : 'TU CORREO'}</label>
                <input type="email" id="contact-email" name="email" class="editorial-input" placeholder="name@example.com" required>
              </div>
              <div class="editorial-form-field">
                <label for="contact-tipo">${isEn ? 'TOPIC' : 'TIPO DE CONSULTA'}</label>
                <select id="contact-tipo" name="tipo" class="editorial-input" required>
                  <option value="">${isEn ? 'Select a topic...' : 'Selecciona una opción...'}</option>
                  <option value="${isEn ? 'Books & Amazon KDP' : 'Libros y Amazon KDP'}">${isEn ? 'Books & Amazon KDP' : 'Libros y Amazon KDP'}</option>
                  <option value="${isEn ? 'Android App: Mental Games' : 'App Android: Juegos mentales'}">${isEn ? 'Android App: Mental Games' : 'App Android: Juegos mentales'}</option>
                  <option value="${isEn ? 'Web Mental Gym' : 'Gimnasio Mental Web'}">${isEn ? 'Web Mental Gym' : 'Gimnasio Mental Web'}</option>
                  <option value="${isEn ? 'Software (Ruichis Lock / Book Ranker)' : 'Software (Ruichis Lock / Book Ranker)'}">${isEn ? 'Software (Ruichis Lock / Book Ranker)' : 'Software (Ruichis Lock / Book Ranker)'}</option>
                  <option value="${isEn ? 'Press & Collaborations' : 'Prensa y Colaboraciones'}">${isEn ? 'Press & Collaborations' : 'Prensa y Colaboraciones'}</option>
                </select>
              </div>
              <div class="editorial-form-field">
                <label for="contact-mensaje">${isEn ? 'MESSAGE' : 'MENSAJE'}</label>
                <textarea id="contact-mensaje" name="mensaje" rows="5" class="editorial-input" placeholder="${isEn ? 'Tell us how we can help...' : 'Cuéntanos sobre tu consulta o sugerencia...'}" required></textarea>
              </div>
              <button type="submit" class="btn-editorial primary" style="width:100%;justify-content:center;">${ic('mail', 'rl-icon-sm')} ${isEn ? 'Prepare Email Message' : 'Preparar Mensaje de Correo'}</button>
              <div id="rl-contact-status" class="contact-status-banner" hidden aria-live="polite"></div>
            </form>
          </div>

          <aside class="editorial-info-card">
            <h2 style="margin-bottom:0.85rem;">${isEn ? 'Direct Channels' : 'Canales Oficiales'}</h2>
            <div class="contact-detail-row">${ic('mail', 'rl-icon-md')}<div><strong style="display:block;font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);">EMAIL</strong><a href="mailto:${ED.email}">${ED.email}</a></div></div>
            <div class="contact-detail-row">${ic('map-pin', 'rl-icon-md')}<div><strong style="display:block;font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);">${isEn ? 'LOCATION' : 'UBICACIÓN'}</strong><span>${isEn ? 'Bogota, D.C., Colombia' : 'Bogotá, D.C., Colombia'}</span></div></div>
            <div class="contact-detail-row">${ic('amazon', 'rl-icon-md')}<div><strong style="display:block;font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);">AMAZON</strong><a href="${ED.amazonAuthorSearch}" target="_blank" rel="noopener noreferrer">${isEn ? 'Ruichis Lab Catalog' : 'Catálogo Ruichis Lab'}</a></div></div>
            <div class="contact-detail-row">${ic('google-play', 'rl-icon-md')}<div><strong style="display:block;font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);">GOOGLE PLAY</strong><a href="${ED.googlePlayUrl}" target="_blank" rel="noopener noreferrer">${isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales'}</a></div></div>
            <div class="contact-detail-row">${ic('github', 'rl-icon-md')}<div><strong style="display:block;font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);">GITHUB</strong><a href="${ED.githubUrl}" target="_blank" rel="noopener noreferrer">github.com/ruichislab</a></div></div>
            <div class="contact-detail-row">${ic('microsoft', 'rl-icon-md')}<div><strong style="display:block;font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);">MICROSOFT STORE</strong><a href="${ED.microsoftStoreUrl}" target="_blank" rel="noopener noreferrer">Ruichis Lock</a></div></div>
          </aside>
        </div>

        <section style="margin-top:2.75rem;">
          <h2>${isEn ? 'Frequently Asked Questions' : 'Preguntas frecuentes'}</h2>
          <div class="editorial-faq-list">
            ${contactFaqs.map((f) => `<details class="editorial-faq-item"><summary>${esc(f.q)}</summary><p>${esc(f.a)}</p></details>`).join('\n            ')}
          </div>
        </section>
      </div>
    </section>`;

  writeFile(
    isEn ? 'contact/index.html' : 'contacto/index.html',
    renderShell({
      lang,
      enPath: '/contact/',
      esPath: '/contacto/',
      title: isEn ? 'Contact Ruichis Lab | Books, Apps & Support' : 'Contacto Editorial y Soporte | Ruichis Lab',
      description: isEn
        ? 'Contact Ruichis Lab at contacto@ruichislab.com for inquiries about our Amazon books, Mental Games Android app, software, or collaborations.'
        : 'Contacta a Ruichis Lab en contacto@ruichislab.com para consultas sobre libros, app Android Juegos mentales, software o colaboraciones.',
      activeNav: 'contact',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(contactBc),
        { '@type': 'ContactPage', name: isEn ? 'Contact Ruichis Lab' : 'Contacto Ruichis Lab', url: `${SITE}${contactPath}`, inLanguage: lang },
        { '@type': 'FAQPage', mainEntity: contactFaqs.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } })) }
      ],
      bodyHtml: contactBody,
      extraScripts: '<script src="/src/js/email-service.js"></script>',
      changefreq: 'monthly',
      priority: '0.75'
    })
  );
}

// ============================================================================
// 8. ANDROID PRIVACY POLICY (Keep exact URL /juegosmentales/privacidad intact!)
// ============================================================================
function buildAndroidPrivacy() {
  const esBody = `
    ${renderBreadcrumbHtml([{ name: 'Inicio', url: '/es/' }, { name: 'Juegos mentales', url: '/juegos/ruichis-lab-juegos-mentales.html' }, { name: 'Política de Privacidad', url: '/juegosmentales/privacidad.html' }])}
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container" style="max-width:860px;">
        <article class="ia-reader-article ia-markdown-body editorial-prose">
          <span class="section-kicker">RUICHIS LAB - JUEGOS MENTALES</span>
          <h1>Política de Privacidad</h1>
          <p>Aplicación móvil <strong>Ruichis Lab: Juegos mentales</strong> - Última actualización: 2026</p>
          <h2>1. Operación 100% Sin Conexión</h2>
          <p><strong>Ruichis Lab: Juegos mentales</strong> funciona completamente sin conexión a internet. La aplicación no solicita el permiso <code>INTERNET</code> ni <code>ACCESS_NETWORK_STATE</code> en Android, por lo que no puede conectarse ni transmitir información a servidores externos.</p>
          <h2>2. Cero Recolección de Datos</h2>
          <p>No recopilamos, almacenamos, compartimos ni vendemos datos personales, identificadores de dispositivo, ubicación, estadísticas de uso ni información publicitaria. La aplicación no incluye SDKs de analítica, publicidad ni rastreadores de terceros.</p>
          <h2>3. Almacenamiento Local en el Dispositivo</h2>
          <p>El progreso de las partidas (Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras), tus estadísticas y tus preferencias (idioma, tema visual 3D y sonido) se guardan únicamente en el almacenamiento local de tu dispositivo. Puedes eliminar estos datos en cualquier momento desde los ajustes de Android o desinstalando la aplicación.</p>
          <h2>4. Permisos del Sistema</h2>
          <ul><li><code>android.permission.VIBRATE</code>: Utilizado únicamente para ofrecer respuesta táctil (háptica) al interactuar con piezas, casillas o botones.</li></ul>
          <h2>5. Privacidad Infantil</h2>
          <p>Al operar completamente sin conexión y no recopilar ningún dato personal, la aplicación es apta y segura para usuarios de todas las edades.</p>
          <h2>6. Contacto</h2>
          <p>Si tienes preguntas sobre esta Política de Privacidad, puedes escribirnos a <a href="mailto:${ED.email}">${ED.email}</a>.</p>
        </article>
      </div>
    </section>`;

  writeFile(
    'juegosmentales/privacidad.html',
    renderShell({
      lang: 'es',
      enPath: '/juegosmentales/privacy.html',
      esPath: '/juegosmentales/privacidad.html',
      canonicalPath: '/juegosmentales/privacidad.html',
      title: 'Política de Privacidad - Ruichis Lab: Juegos mentales',
      description: 'Política de Privacidad oficial de la aplicación Android Ruichis Lab: Juegos mentales. Funciona 100% sin conexión y con cero recolección de datos.',
      activeNav: 'android',
      jsonLdGraph: [orgJsonLd()],
      bodyHtml: esBody,
      changefreq: 'yearly',
      priority: '0.5'
    })
  );

  const enBody = `
    ${renderBreadcrumbHtml([{ name: 'Home', url: '/' }, { name: 'Mental Games', url: '/games/ruichis-lab-mental-games.html' }, { name: 'Privacy Policy', url: '/juegosmentales/privacy.html' }])}
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container" style="max-width:860px;">
        <article class="ia-reader-article ia-markdown-body editorial-prose">
          <span class="section-kicker">RUICHIS LAB - MENTAL GAMES</span>
          <h1>Privacy Policy</h1>
          <p>Android application <strong>Ruichis Lab: Mental Games</strong> (<code>com.ruichislab.juegosmentales</code>) - Last updated: 2026</p>
          <h2>1. 100% Offline Operation</h2>
          <p><strong>Ruichis Lab: Mental Games</strong> runs completely offline. It does not request the Android <code>INTERNET</code> or <code>ACCESS_NETWORK_STATE</code> permissions, so it cannot connect to or transmit data to external servers.</p>
          <h2>2. Zero Data Collection</h2>
          <p>We do not collect, store, share, or sell personal data, device identifiers, location, usage telemetry, or advertising information. The app contains no analytics SDKs, ad networks, or third-party trackers.</p>
          <h2>3. Local On-Device Storage</h2>
          <p>Game progress (3D Chess, 3D Checkers, Sudoku Pro, and Word Search), personal stats, and preferences (language, 3D visual theme, and sound) are stored strictly in local device storage. You can erase this data anytime in Android settings or by uninstalling the app.</p>
          <h2>4. System Permissions</h2>
          <ul><li><code>android.permission.VIBRATE</code>: Used solely for subtle haptic feedback when interacting with pieces, squares, or controls.</li></ul>
          <h2>5. Children's Privacy</h2>
          <p>Because the app operates entirely offline and collects no personal data, it is safe for players of all ages.</p>
          <h2>6. Contact</h2>
          <p>If you have questions about this Privacy Policy, email <a href="mailto:${ED.email}">${ED.email}</a>.</p>
        </article>
      </div>
    </section>`;

  writeFile(
    'juegosmentales/privacy.html',
    renderShell({
      lang: 'en',
      enPath: '/juegosmentales/privacy.html',
      esPath: '/juegosmentales/privacidad.html',
      title: 'Privacy Policy - Ruichis Lab: Mental Games',
      description: 'Official Privacy Policy for Ruichis Lab: Mental Games on Android. 100% offline with zero data collection, zero ads, and no internet permission.',
      activeNav: 'android',
      jsonLdGraph: [orgJsonLd()],
      bodyHtml: enBody,
      changefreq: 'yearly',
      priority: '0.5'
    })
  );
}

// ============================================================================
// 8B. EVERGREEN PILLAR GUIDES (/guides/* & /guias/*) — +4 CANONICAL PAGES
// ============================================================================
function buildGuides(lang) {
  const isEn = lang === 'en';
  const homeUrl = isEn ? '/' : '/es/';
  const gymUrl = isEn ? '/mental-gym/' : '/gimnasio-mental/';
  const sudokuGameUrl = isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html';
  const wordSearchUrl = isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html';
  const appUrl = isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html';
  const sudokuBookUrl = isEn ? '/books/the-big-book-of-sudoku.html' : '/libros/the-big-book-of-sudoku.html';
  const wsBioUrl = isEn ? '/books/sopas-biologia.html' : '/libros/sopas-biologia.html';
  const wsCultUrl = isEn ? '/books/sopas-cultura-general.html' : '/libros/sopas-cultura-general.html';

  // --- Guide 1: How to Play Sudoku ---
  const g1EnPath = '/guides/how-to-play-sudoku.html';
  const g1EsPath = '/guias/como-jugar-sudoku.html';
  const g1Path = isEn ? g1EnPath : g1EsPath;
  const g1Bc = [
    { name: isEn ? 'Home' : 'Inicio', url: homeUrl },
    { name: isEn ? 'Mental Gym' : 'Gimnasio Mental', url: gymUrl },
    { name: isEn ? 'How to Play Sudoku' : 'Cómo Jugar Sudoku', url: g1Path }
  ];

  const g1Steps = isEn
    ? [
        { num: '01', name: 'Cross-Hatching (Scanning)', text: 'Pick a digit that already appears frequently on the grid. Trace its rows and columns mentally across neighboring 3x3 boxes to find the only empty square left where it fits.' },
        { num: '02', name: 'Naked Singles', text: 'Inspect any crowded row, column, or 3x3 box. When eight of the nine digits are already visible to an empty cell, the single missing number must go in that square.' },
        { num: '03', name: 'Hidden Singles', text: 'Even if a square has multiple candidate digits, check whether one of those candidates can only appear in that single spot within its row, column, or 3x3 box.' },
        { num: '04', name: 'Pencil Marks (Candidates)', text: 'Once direct scanning stalls, switch on Notes mode and write tiny candidate digits inside empty cells. Keeping candidates neat exposes patterns hidden to raw intuition.' },
        { num: '05', name: 'Naked Pairs', text: 'When two cells in the same row, column, or box share the exact same two candidates (for example 3 and 7), those two digits are locked there and can be erased from every other cell in that unit.' },
        { num: '06', name: 'Box/Line Reduction', text: 'If a candidate inside a 3x3 box is confined strictly to one row or column, remove that candidate from the rest of the same row or column outside the box to unlock new singles.' }
      ]
    : [
        { num: '01', name: 'Escaneo Cruzado (Cross-Hatching)', text: 'Elige un número que ya aparezca varias veces en el tablero. Sigue sus filas y columnas mentalmente sobre los bloques 3x3 vecinos hasta hallar la única casilla libre donde encaja.' },
        { num: '02', name: 'Sencillos Desnudos (Naked Singles)', text: 'Revisa las filas, columnas o bloques más llenos. Cuando ocho de los nueve dígitos ya inciden sobre una celda vacía, el único número faltante va obligatoriamente allí.' },
        { num: '03', name: 'Sencillos Ocultos (Hidden Singles)', text: 'Aunque una celda admita varios candidatos, comprueba si uno de ellos solo puede ubicarse en esa única posición dentro de su fila, columna o bloque 3x3.' },
        { num: '04', name: 'Notas a Lápiz (Candidatos)', text: 'Cuando el escaneo visual directo se detenga, activa el modo Notas y anota los posibles dígitos en pequeño. Mantener candidatos ordenados revela patrones ocultos.' },
        { num: '05', name: 'Pares Desnudos (Naked Pairs)', text: 'Si dos casillas de la misma fila, columna o bloque comparten exactamente los mismos dos candidatos (por ejemplo 3 y 7), esos dígitos quedan reservados allí y se eliminan del resto de la unidad.' },
        { num: '06', name: 'Reducción Caja-Línea', text: 'Si un candidato dentro de un bloque 3x3 solo aparece en una misma fila o columna, puedes borrar ese candidato del resto de dicha fila o columna fuera del bloque.' }
      ];

  const g1Faqs = isEn
    ? [
        { q: 'Do I ever need to guess in a valid Sudoku puzzle?', a: 'No. Every properly constructed Sudoku puzzle has exactly one unique logical solution. If you feel stuck, switching to structured Pencil Marks and checking Hidden Singles or Naked Pairs almost always reveals the next forced move.' },
        { q: 'Is there any math required to play Sudoku?', a: 'None at all. Although Sudoku uses the symbols 1 through 9, you never add, subtract, or multiply them. It is purely a pattern-recognition and logical elimination game.' },
        { q: 'How long does a typical 9x9 Sudoku take to solve?', a: 'Easy boards typically take 3 to 6 minutes, Medium puzzles take 7 to 12 minutes, and Hard or Expert grids can take 15 to 30+ minutes of calm, uninterrupted focus.' },
        { q: 'Where can I practice Sudoku without ads?', a: 'Play unlimited ad-free boards right now in Ruichis Lab Free Online Sudoku, download Ruichis Lab: Mental Games on Android for 100% offline play, or solve 320 progressive puzzles in print with The Big Book of Sudoku on Amazon.' }
      ]
    : [
        { q: '¿Es necesario adivinar en un Sudoku bien diseñado?', a: 'No. Todo Sudoku válido posee una única solución lógica. Si te sientes atascado, usar Notas a Lápiz ordenadas y buscar Sencillos Ocultos o Pares Desnudos suele desbloquear el siguiente paso.' },
        { q: '¿Hace falta saber matemáticas para resolver Sudokus?', a: 'En absoluto. Aunque se usan los dígitos del 1 al 9, nunca se suman ni multiplican. Es puramente un ejercicio de reconocimiento de patrones y eliminación lógica.' },
        { q: '¿Cuánto tiempo toma resolver un Sudoku 9x9?', a: 'Un nivel Fácil suele tomar entre 3 y 6 minutos, un Medio entre 7 y 12 minutos, y los tableros Difícil o Experto pueden ofrecer entre 15 y más de 30 minutos de concentración.' },
        { q: '¿Dónde puedo practicar Sudoku gratis sin anuncios?', a: 'Puedes jugar ahora mismo en Sudoku Online Gratis de Ruichis Lab, descargar Juegos mentales en Android para jugar 100% offline o disfrutar de 320 retos en papel con The Big Book of Sudoku en Amazon.' }
      ];

  const g1Body = `
    ${renderBreadcrumbHtml(g1Bc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'PILLAR STRATEGY GUIDE - LOGIC & FOCUS' : 'GUÍA DE ESTRATEGIA - LÓGICA Y FOCO'}</span>
        <h1>${isEn ? 'How to Play Sudoku: 6 Core Solving Techniques' : 'Cómo Jugar Sudoku: 6 Técnicas Esenciales Paso a Paso'}</h1>
        <p class="subpage-lead">${isEn
          ? 'Learn the exact rules of 9x9 Sudoku and six reliable deduction methods—from simple scanning to box/line reduction—so you can solve Easy through Expert puzzles without guessing.'
          : 'Aprende las reglas exactas del Sudoku 9x9 y seis métodos fiables de deducción—desde el escaneo cruzado hasta la reducción caja-línea—para resolver niveles Fácil a Experto sin adivinar.'}</p>
        <div style="display:flex;flex-wrap:wrap;gap:0.75rem;margin-top:1.35rem;">
          <a href="${sudokuGameUrl}" class="btn-editorial emerald">${ic('grid-sudoku', 'rl-icon-sm')} ${isEn ? 'Practice Free Sudoku 9x9' : 'Practicar Sudoku 9x9 Gratis'}</a>
          <a href="${sudokuBookUrl}" class="btn-editorial outline">${ic('book', 'rl-icon-sm')} The Big Book of Sudoku</a>
        </div>
      </div>
    </section>

    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <article class="seo-guide-prose">
          <h2>${isEn ? 'The One Rule Behind Every Sudoku Board' : 'La Regla Única Detrás de Cada Tablero'}</h2>
          <p>${isEn
            ? 'A standard Sudoku grid contains 81 squares arranged in a 9x9 square and subdivided into nine 3x3 boxes. You begin with a fixed set of given clues and fill the remaining squares so that <strong>every row, every column, and every 3x3 box contains the digits 1 through 9 exactly once</strong>.'
            : 'Un tablero clásico de Sudoku tiene 81 casillas organizadas en 9x9 y divididas en nueve bloques de 3x3. Partes de un conjunto fijo de pistas y rellenas las celdas vacías para que <strong>cada fila, cada columna y cada bloque 3x3 contengan los dígitos del 1 al 9 exactamente una vez</strong>.'}</p>

          <h2>${isEn ? '6 Core Techniques from Beginner to Expert' : '6 Técnicas Clave de Principiante a Experto'}</h2>
          <p>${isEn
            ? 'Most players hit a plateau only because they rely on random scanning. Work through these six techniques in order whenever a puzzle slows down:'
            : 'La mayoría de jugadores se estancan solo porque escanean sin orden. Aplica estas seis técnicas en secuencia cada vez que un tablero se resista:'}</p>

          <div class="strategy-steps-grid">
            ${g1Steps.map((s) => `
              <div class="strategy-step-card">
                <span class="strategy-step-num">${isEn ? 'TECHNIQUE' : 'TÉCNICA'} ${s.num}</span>
                <h3>${esc(s.name)}</h3>
                <p>${esc(s.text)}</p>
              </div>`).join('')}
          </div>

          <div class="guide-callout-box">
            <p>${isEn
              ? '<strong>Ready to practice these steps on real puzzles?</strong> Open our <a href="/games/free-online-sudoku.html">ad-free online 9x9 Sudoku</a> with built-in pencil notes and logical hints, carry Sudoku Pro offline in <a href="/games/ruichis-lab-mental-games.html">Ruichis Lab: Mental Games</a> for Android, or build a nightly screen-free habit with <a href="/books/the-big-book-of-sudoku.html">The Big Book of Sudoku</a> (320 progressive puzzles with full solutions).'
              : '<strong>¿Listo para practicar en tableros reales?</strong> Abre nuestro <a href="/juegos/sudoku-online-gratis.html">Sudoku online 9x9 sin anuncios</a> con notas a lápiz y pistas lógicas, lleva Sudoku Pro sin conexión en <a href="/juegos/ruichis-lab-juegos-mentales.html">Ruichis Lab: Juegos mentales</a> para Android, o crea un hábito nocturno sin pantallas con <a href="/libros/the-big-book-of-sudoku.html">The Big Book of Sudoku</a> (320 retos progresivos con soluciones completas).'}</p>
          </div>

          <h2>${isEn ? 'Difficulty Progression at a Glance' : 'Progresión por Nivel de Dificultad'}</h2>
          <table class="guide-level-table">
            <thead>
              <tr>
                <th>${isEn ? 'Difficulty' : 'Dificultad'}</th>
                <th>${isEn ? 'Primary Goal' : 'Objetivo'}</th>
                <th>${isEn ? 'Techniques Used' : 'Técnicas Necesarias'}</th>
              </tr>
            </thead>
            <tbody>
              <tr><td><strong>${isEn ? 'Easy' : 'Fácil'}</strong></td><td>${isEn ? 'Speed & rhythm' : 'Agilidad y ritmo'}</td><td>${isEn ? 'Scanning + Naked Singles' : 'Escaneo + Sencillos Desnudos'}</td></tr>
              <tr><td><strong>${isEn ? 'Medium' : 'Medio'}</strong></td><td>${isEn ? 'Pattern awareness' : 'Lectura de patrones'}</td><td>${isEn ? 'Hidden Singles + light notes' : 'Sencillos Ocultos + notas ligeras'}</td></tr>
              <tr><td><strong>${isEn ? 'Hard' : 'Difícil'}</strong></td><td>${isEn ? 'Candidate elimination' : 'Eliminación sistemática'}</td><td>${isEn ? 'Full Pencil Marks + Naked Pairs' : 'Notas completas + Pares Desnudos'}</td></tr>
              <tr><td><strong>${isEn ? 'Expert' : 'Experto'}</strong></td><td>${isEn ? 'Multi-unit deduction' : 'Deducción entre unidades'}</td><td>${isEn ? 'Box/Line Reduction + locked chains' : 'Reducción Caja-Línea + cadenas'}</td></tr>
            </tbody>
          </table>

          <h2>${isEn ? 'Frequently Asked Questions' : 'Preguntas Frecuentes'}</h2>
          <div class="faq-editorial-list">
            ${g1Faqs.map((f) => `<details class="faq-editorial-item"><summary>${esc(f.q)}</summary><p>${esc(f.a)}</p></details>`).join('\n            ')}
          </div>
        </article>

        ${renderRetentionNext(lang, [
          { href: sudokuGameUrl, kicker: isEn ? 'PLAY NOW' : 'JUGAR AHORA', title: isEn ? 'Free Online Sudoku Master' : 'Sudoku Maestro Online Gratis', desc: isEn ? 'Test scanning, pencil notes, and logical hints with zero ads.' : 'Pon a prueba escaneo, notas a lápiz y pistas lógicas sin anuncios.' },
          { href: sudokuBookUrl, kicker: isEn ? 'AMAZON PAPERBACK' : 'LIBRO EN AMAZON', title: 'The Big Book of Sudoku', desc: isEn ? '320 progressive puzzles from Easy to Expert with full solutions.' : '320 sudokus progresivos (Fácil a Experto) con soluciones completas.' }
        ])}
      </div>
    </section>`;

  writeFile(
    isEn ? 'guides/how-to-play-sudoku.html' : 'guias/como-jugar-sudoku.html',
    renderShell({
      lang,
      enPath: g1EnPath,
      esPath: g1EsPath,
      title: isEn
        ? 'How to Play Sudoku: 6 Core Techniques | Ruichis Lab'
        : 'Cómo Jugar Sudoku: 6 Técnicas Clave | Ruichis Lab',
      description: isEn
        ? 'Master 9x9 Sudoku without guessing. Learn scanning, naked singles, hidden singles, pencil marks, naked pairs, and box-line reduction step by step.'
        : 'Aprende cómo jugar Sudoku 9x9 sin adivinar: escaneo, sencillos desnudos y ocultos, notas a lápiz, pares desnudos y reducción caja-línea.',
      ogType: 'article',
      ogImage: isEn ? OG_EN : OG_ES,
      ogImageAlt: isEn ? 'How to Play Sudoku Strategy Guide' : 'Guía: Cómo Jugar Sudoku',
      activeNav: 'gym',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(g1Bc),
        {
          '@type': 'HowTo',
          name: isEn ? 'How to Play Sudoku: 6 Core Solving Techniques' : 'Cómo Jugar Sudoku: 6 Técnicas Esenciales',
          description: isEn
            ? 'Step-by-step logical guide to solving 9x9 Sudoku puzzles from Easy to Expert without guessing.'
            : 'Guía lógica paso a paso para resolver tableros de Sudoku 9x9 de nivel Fácil a Experto sin adivinar.',
          inLanguage: lang,
          totalTime: 'PT10M',
          image: isEn ? OG_EN : OG_ES,
          step: g1Steps.map((s, i) => ({
            '@type': 'HowToStep',
            position: i + 1,
            name: s.name,
            text: s.text,
            url: `${SITE}${g1Path}#step-${i + 1}`
          }))
        },
        {
          '@type': 'Article',
          headline: isEn ? 'How to Play Sudoku: 6 Core Solving Techniques' : 'Cómo Jugar Sudoku: 6 Técnicas Esenciales',
          inLanguage: lang,
          image: isEn ? OG_EN : OG_ES,
          datePublished: TODAY,
          dateModified: TODAY,
          author: { '@id': `${SITE}/#organization` },
          publisher: { '@id': `${SITE}/#organization` },
          mainEntityOfPage: { '@type': 'WebPage', '@id': `${SITE}${g1Path}` }
        },
        {
          '@type': 'FAQPage',
          mainEntity: g1Faqs.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } }))
        }
      ],
      bodyHtml: g1Body,
      changefreq: 'monthly',
      priority: '0.88'
    })
  );

  // --- Guide 2: Offline Brain Training Games ---
  const g2EnPath = '/guides/offline-brain-training-games.html';
  const g2EsPath = '/guias/juegos-mentales-sin-internet.html';
  const g2Path = isEn ? g2EnPath : g2EsPath;
  const g2Bc = [
    { name: isEn ? 'Home' : 'Inicio', url: homeUrl },
    { name: isEn ? 'Mental Gym' : 'Gimnasio Mental', url: gymUrl },
    { name: isEn ? 'Offline Brain Games' : 'Juegos Mentales sin Internet', url: g2Path }
  ];

  const g2Faqs = isEn
    ? [
        { q: 'Which brain games work genuinely offline without hidden data calls?', a: 'Ruichis Lab: Mental Games on Android does not even request the INTERNET permission. 3D Chess, 3D Checkers, Sudoku Pro, and Word Search run completely on your device with zero ads.' },
        { q: 'Why avoid ad-supported puzzle apps?', a: 'Constant pop-up video ads shatter sustained attention—the very mental skill puzzle games are supposed to train—while inflating app size and draining battery.' },
        { q: 'Can I also play offline in my web browser?', a: 'Yes. Install the Ruichis Lab web app from your browser menu; the service worker caches Sudoku Master 9x9 and Word Search Pro for offline access.' },
        { q: 'What is the best screen-free brain training option?', a: 'Print puzzle books like The Big Book of Sudoku (320 puzzles) and 100 Grandes Sopas de Letras give your eyes a complete break from screens, especially before sleep.' }
      ]
    : [
        { q: '¿Qué juegos mentales funcionan realmente sin internet?', a: 'Ruichis Lab: Juegos mentales para Android ni siquiera solicita el permiso INTERNET. Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras funcionan por completo en tu equipo sin anuncios.' },
        { q: '¿Por qué evitar apps de pasatiempos llenas de publicidad?', a: 'Los anuncios emergentes fragmentan la atención sostenida—justo la capacidad que buscas entrenar—además de inflar el peso de la app y consumir batería y datos.' },
        { q: '¿También puedo jugar sin conexión desde el navegador?', a: 'Sí. Al instalar la app web de Ruichis Lab desde tu navegador, el caché offline guarda Sudoku Maestro 9x9 y Sopas de Letras Pro para abrirlos sin conexión.' },
        { q: '¿Cuál es la mejor opción para entrenar la mente sin pantallas?', a: 'Los libros impresos como The Big Book of Sudoku (320 retos) y 100 Grandes Sopas de Letras permiten ejercitar la lógica descansando la vista, ideal antes de dormir.' }
      ];

  const g2Body = `
    ${renderBreadcrumbHtml(g2Bc)}
    <section class="subpage-hero">
      <div class="container">
        <span class="section-kicker">${isEn ? 'CALM TECHNOLOGY - OFFLINE PLAY' : 'TECNOLOGÍA TRANQUILA - JUEGOS OFFLINE'}</span>
        <h1>${isEn ? 'Offline Brain Training Games Without Ads' : 'Juegos Mentales sin Internet ni Anuncios'}</h1>
        <p class="subpage-lead">${isEn
          ? 'Most mobile puzzle apps weigh over 150 MB and interrupt every round with 30-second video ads. Here is how to build a calm, zero-tracking brain training kit across Android, web, and print.'
          : 'Muchas apps de pasatiempos superan los 150 MB e interrumpen cada partida con anuncios de 30 segundos. Así puedes armar un kit limpio y sin rastreo en Android, web y papel.'}</p>
        <div style="display:flex;flex-wrap:wrap;gap:0.75rem;margin-top:1.35rem;">
          <a href="${ED.googlePlayUrl}" target="_blank" rel="noopener noreferrer" class="btn-google-play">${ic('google-play', 'rl-icon-sm')} ${isEn ? 'Get Android App (~6 MB)' : 'Descargar App Android (~6 MB)'}</a>
          <a href="${gymUrl}" class="btn-editorial outline">${ic('grid-sudoku', 'rl-icon-sm')} ${isEn ? 'Open Web Mental Gym' : 'Abrir Gimnasio Web'}</a>
        </div>
      </div>
    </section>

    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <article class="seo-guide-prose">
          <h2>${isEn ? 'Why Offline & Ad-Free Matters for Focus' : 'Por Qué Importa Jugar Offline y sin Anuncios'}</h2>
          <p>${isEn
            ? 'Brain games only sharpen concentration when your mind stays inside the problem. Full-screen banners, countdown timers for extra lives, and forced internet connections turn relaxation into another attention trap. Choosing lightweight offline software keeps flights, commutes, and evening breaks quiet, private, and battery-friendly.'
            : 'Los juegos de lógica solo fortalecen la concentración cuando tu mente permanece inmersa en el problema. Los banners intrusivos, las vidas artificiales y la conexión obligatoria convierten un descanso en otra trampa atencional. Elegir software ligero y offline protege tus vuelos, trayectos y pausas.'}</p>

          <h2>${isEn ? 'Compare Your Three Ruichis Lab Formats' : 'Compara los Tres Formatos de Ruichis Lab'}</h2>
          <table class="guide-level-table">
            <thead>
              <tr>
                <th>${isEn ? 'Format' : 'Formato'}</th>
                <th>${isEn ? 'Included Games' : 'Juegos Incluidos'}</th>
                <th>${isEn ? 'Offline Status' : 'Uso Sin Internet'}</th>
                <th>${isEn ? 'Best For' : 'Ideal Para'}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong><a href="${appUrl}">${isEn ? 'Android App (~6 MB)' : 'App Android (~6 MB)'}</a></strong></td>
                <td>${isEn ? '3D Chess, 3D Checkers, Sudoku Pro, Word Search (5 languages)' : 'Ajedrez 3D, Damas 3D, Sudoku Pro, Sopa de Letras (5 idiomas)'}</td>
                <td>${isEn ? '100% offline (no INTERNET permission)' : '100% offline (sin permiso INTERNET)'}</td>
                <td>${isEn ? 'Flights, commuting, travel' : 'Vuelos, viajes y transporte'}</td>
              </tr>
              <tr>
                <td><strong><a href="${gymUrl}">${isEn ? 'Browser Mental Gym' : 'Gimnasio Mental Web'}</a></strong></td>
                <td>${isEn ? 'Sudoku Master 9x9, Word Search Pro, Daily Challenge' : 'Sudoku Maestro 9x9, Sopas de Letras Pro, Reto del Día'}</td>
                <td>${isEn ? 'Installable PWA with local cache' : 'PWA instalable con caché local'}</td>
                <td>${isEn ? 'Desktop breaks & printing' : 'Pausas en PC e impresión'}</td>
              </tr>
              <tr>
                <td><strong><a href="${sudokuBookUrl}">${isEn ? 'Print Books (Amazon)' : 'Libros Impresos (Amazon)'}</a></strong></td>
                <td>${isEn ? '320 Sudokus, 100 General Knowledge & 100 Biology Word Searches' : '320 Sudokus, 100 Sopas Cultura General y 100 Biología'}</td>
                <td>${isEn ? 'Zero battery, zero screens' : 'Sin batería ni pantallas'}</td>
                <td>${isEn ? 'Bedtime wind-down & gifts' : 'Antes de dormir y regalos'}</td>
              </tr>
            </tbody>
          </table>

          <h2>${isEn ? 'Inside Ruichis Lab: Mental Games (Android)' : 'Dentro de Ruichis Lab: Juegos mentales (Android)'}</h2>
          <ul>
            <li><strong>${isEn ? '3D Chess:' : 'Ajedrez 3D:'}</strong> ${isEn ? 'Three.js rendered board, multiple visual themes, smart local AI opponent, undo, and hints.' : 'Tablero renderizado en Three.js, temas visuales, motor de IA local, deshacer y pistas.'}</li>
            <li><strong>${isEn ? '3D Checkers:' : 'Damas 3D:'}</strong> ${isEn ? 'Full mandatory multi-capture rules on a tactile 3D board with adjustable tactical AI.' : 'Capturas múltiples obligatorias sobre tablero 3D con IA táctica ajustable.'}</li>
            <li><strong>Sudoku Pro:</strong> ${isEn ? 'Four difficulty tiers, Daily Challenge, pencil notes, error tracking, and local autosave.' : 'Cuatro niveles de dificultad, Reto Diario, notas a lápiz y autoguardado local.'}</li>
            <li><strong>${isEn ? 'Word Search Pro:' : 'Sopa de Letras Pro:'}</strong> ${isEn ? 'Eight-direction themed grids across English, Spanish, Portuguese, French, and German.' : 'Tableros temáticos en 8 direcciones en español, inglés, portugués, francés y alemán.'}</li>
          </ul>

          <div class="guide-callout-box">
            <p>${isEn
              ? '<strong>Want to sharpen your solving speed first?</strong> Check out our <a href="/guides/how-to-play-sudoku.html">How to Play Sudoku guide</a>, test <a href="/games/free-word-search.html">8-direction Word Search online</a>, or explore our print editions: <a href="/books/sopas-cultura-general.html">General Knowledge Word Search</a> and <a href="/books/sopas-biologia.html">Biology Word Search</a>.'
              : '<strong>¿Quieres mejorar tu técnica antes de viajar?</strong> Revisa nuestra <a href="/guias/como-jugar-sudoku.html">guía de Cómo Jugar Sudoku</a>, prueba <a href="/juegos/sopas-de-letras-gratis.html">Sopas de Letras en 8 direcciones</a> o explora nuestras ediciones impresas de <a href="/libros/sopas-cultura-general.html">Cultura General</a> y <a href="/libros/sopas-biologia.html">Biología</a>.'}</p>
          </div>

          <h2>${isEn ? 'Frequently Asked Questions' : 'Preguntas Frecuentes'}</h2>
          <div class="faq-editorial-list">
            ${g2Faqs.map((f) => `<details class="faq-editorial-item"><summary>${esc(f.q)}</summary><p>${esc(f.a)}</p></details>`).join('\n            ')}
          </div>
        </article>

        ${renderRetentionNext(lang, [
          { href: appUrl, kicker: isEn ? 'ANDROID APP' : 'APP ANDROID', title: isEn ? 'Ruichis Lab: Mental Games' : 'Ruichis Lab: Juegos mentales', desc: isEn ? 'Inspect screenshots, specs, and download from Google Play (~6 MB).' : 'Mira capturas reales, especificaciones y descarga en Google Play (~6 MB).' },
          { href: wordSearchUrl, kicker: isEn ? 'FREE WEB PUZZLE' : 'JUEGO WEB GRATIS', title: isEn ? 'Word Search Pro (8 Directions)' : 'Sopas de Letras Pro (8 Dir.)', desc: isEn ? 'Play 12x12 to 16x16 grids with glossary definitions and print support.' : 'Juega tableros de 12x12 a 16x16 con definiciones e impresión limpia.' }
        ])}
      </div>
    </section>`;

  writeFile(
    isEn ? 'guides/offline-brain-training-games.html' : 'guias/juegos-mentales-sin-internet.html',
    renderShell({
      lang,
      enPath: g2EnPath,
      esPath: g2EsPath,
      title: isEn
        ? 'Offline Brain Games Without Ads | Ruichis Lab'
        : 'Juegos Mentales sin Internet ni Anuncios | Ruichis Lab',
      description: isEn
        ? 'Build an ad-free offline brain training kit: compare 6 MB Android games (3D Chess, Sudoku, Word Search), browser PWAs, and large-print puzzle books.'
        : 'Arma un kit de juegos mentales sin internet ni anuncios: compara nuestra app Android de 6 MB, juegos web PWA y libros impresos de letra grande.',
      ogType: 'article',
      ogImage: OG_APP,
      ogImageAlt: isEn ? 'Offline Brain Training Games — Ruichis Lab' : 'Juegos Mentales sin Internet — Ruichis Lab',
      activeNav: 'gym',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(g2Bc),
        {
          '@type': 'Article',
          headline: isEn ? 'Offline Brain Training Games Without Ads' : 'Juegos Mentales sin Internet ni Anuncios',
          inLanguage: lang,
          image: OG_APP,
          datePublished: TODAY,
          dateModified: TODAY,
          author: { '@id': `${SITE}/#organization` },
          publisher: { '@id': `${SITE}/#organization` },
          mainEntityOfPage: { '@type': 'WebPage', '@id': `${SITE}${g2Path}` }
        },
        {
          '@type': 'FAQPage',
          mainEntity: g2Faqs.map((f) => ({ '@type': 'Question', name: f.q, acceptedAnswer: { '@type': 'Answer', text: f.a } }))
        }
      ],
      bodyHtml: g2Body,
      changefreq: 'monthly',
      priority: '0.88'
    })
  );
}

// ============================================================================
// 8C. BRANDED BILINGUAL 404.HTML (noindex, follow)
// ============================================================================
function buildCustom404() {
  const bodyHtml = `
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container">
        <div class="error-404-shell">
          <div class="error-404-code" aria-hidden="true">404</div>
          <span class="section-kicker">PAGE NOT FOUND / PÁGINA NO ENCONTRADA</span>
          <h1 style="font-size:clamp(1.8rem,3.4vw,2.6rem);margin-bottom:0.75rem;">This path is blank — pick a puzzle or course instead.</h1>
          <p style="color:var(--text-secondary);margin:0 auto;max-width:58ch;line-height:1.68;">The URL you requested may have moved during our bilingual site upgrade. Use either directory below to jump straight back to Ruichis Lab.</p>
          <div class="error-404-split">
            <div class="error-404-panel">
              <h2>English Directory</h2>
              <p>Jump to our English catalog, free puzzles, guides, or Free AI Courses.</p>
              <div class="error-404-links">
                <a href="/">Home (EN)</a>
                <a href="/books/">Books Catalog (5 Titles)</a>
                <a href="/games/free-online-sudoku.html">Free Online Sudoku</a>
                <a href="/guides/how-to-play-sudoku.html">How to Play Sudoku Guide</a>
                <a href="/games/ruichis-lab-mental-games.html">Android App: Mental Games</a>
                <a href="/courses/">Free AI Courses (30 Lessons)</a>
              </div>
            </div>
            <div class="error-404-panel">
              <h2>Directorio en Español</h2>
              <p>Accede al catálogo en español, juegos sin anuncios, guías y Cursos Gratis de IA.</p>
              <div class="error-404-links">
                <a href="/es/">Inicio (ES)</a>
                <a href="/libros/">Catálogo de Libros (5 Títulos)</a>
                <a href="/juegos/sudoku-online-gratis.html">Sudoku Online Gratis</a>
                <a href="/guias/como-jugar-sudoku.html">Guía: Cómo Jugar Sudoku</a>
                <a href="/juegos/ruichis-lab-juegos-mentales.html">App Android: Juegos mentales</a>
                <a href="/cursos/">Cursos Gratis de IA (30 Lecciones)</a>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>`;

  writeFile(
    '404.html',
    renderShell({
      lang: 'en',
      enPath: '/',
      esPath: '/es/',
      canonicalPath: '/404.html',
      title: 'Page Not Found (404) | Ruichis Lab',
      description: 'The requested page could not be found. Explore Ruichis Lab books, free online Sudoku, offline Android games, strategy guides, and Free AI Courses.',
      robotsContent: 'noindex, follow',
      registerSitemap: false,
      ogImage: OG_EN,
      jsonLdGraph: [orgJsonLd()],
      bodyHtml
    })
  );
}

// ============================================================================
// 9. LEGACY REDIRECTS (ZERO-404 STUBS, NO CLOAKING!)
// ============================================================================
function buildLegacyRedirects() {
  const redirects = [
    ['pages/gimnasio-mental.html', '/gimnasio-mental/', 'Gimnasio Mental - Ruichis Lab', 'es'],
    ['pages/enciclopedia.html', '/cursos/', 'Cursos Gratis de IA - Ruichis Lab', 'es'],
    ['pages/contacto.html', '/contacto/', 'Contacto - Ruichis Lab', 'es'],
    ['pages/filosofia.html', '/estudio/', 'Estudio - Ruichis Lab', 'es'],
    ['pages/ruichis-lock.html', '/es/software/ruichis-lock.html', 'Ruichis Lock - Ruichis Lab', 'es'],
    ['pages/herramientas.html', '/es/software/', 'Software - Ruichis Lab', 'es'],
    ['pages/godot-plugin.html', '/es/software/', 'Software - Ruichis Lab', 'es'],
    // 62 Zero-404 Legacy Encyclopedia -> Free AI Courses Redirect Stubs (2 hubs + 60 lessons)
    ['encyclopedia/index.html', '/courses/', 'Free AI Courses: From Zero to Research | Ruichis Lab', 'en'],
    ['enciclopedia/index.html', '/cursos/', 'Cursos Gratis de IA: De Cero a Investigación | Ruichis Lab', 'es'],
    ...IA_ARTS.map((a) => [
      `encyclopedia/${a.enId}.html`,
      `/courses/${a.enId}.html`,
      `${a.tituloEn} | Ruichis Lab`,
      'en'
    ]),
    ...IA_ARTS.map((a) => [
      `enciclopedia/${a.id}.html`,
      `/cursos/${a.id}.html`,
      `${a.titulo} | Ruichis Lab`,
      'es'
    ])
  ];

  for (const [file, target, title, rLang] of redirects) {
    const isEn = rLang === 'en';
    writeFile(
      file,
      `<!DOCTYPE html>
<html lang="${rLang}">
<head>
  <meta charset="UTF-8">
  <title>${esc(title)}</title>
  <meta name="robots" content="noindex, follow">
  <meta http-equiv="refresh" content="0;url=${target}">
  <link rel="canonical" href="${SITE}${target}">
  <script>window.location.replace('${target}');</script>
</head>
<body>
  <p>${isEn ? 'Redirecting to' : 'Redireccionando a'} <a href="${target}">${esc(title)}</a>...</p>
</body>
</html>
`
    );
  }
}

// ============================================================================
// 10. RSS 2.0 FEEDS (/feed.xml EN & /es/feed.xml ES)
// ============================================================================
function buildRssFeeds() {
  const buildFeed = (lang) => {
    const isEn = lang === 'en';
    const feedPath = isEn ? 'feed.xml' : 'es/feed.xml';
    const selfUrl = `${SITE}/${feedPath}`;
    const siteLink = isEn ? `${SITE}/` : `${SITE}/es/`;
    const channelTitle = isEn
      ? 'Ruichis Lab — Books, Puzzles & Free AI Courses'
      : 'Ruichis Lab — Libros, Retos y Cursos Gratis de IA';
    const channelDesc = isEn
      ? 'Latest books on Amazon, ad-free Sudoku and Word Search puzzles, offline Android app updates, strategy guides, and 30 free bilingual AI courses.'
      : 'Últimos libros en Amazon, Sudoku y Sopas de Letras sin anuncios, app Android offline, guías de estrategia y 30 cursos gratis de IA.';

    const items = [
      {
        title: isEn ? 'Free AI Courses: From Zero to Research (5 Paths, 30 Lessons)' : 'Cursos Gratis de IA: De Cero a Investigación (5 Rutas, 30 Lecciones)',
        link: `${SITE}${isEn ? '/courses/' : '/cursos/'}`,
        desc: isEn
          ? 'Learn AI free from scratch to research depth across 5 guided paths and 30 bilingual lessons with no-math intros, PyTorch code, and deep bibliographies.'
          : 'Aprende IA gratis desde cero hasta nivel investigación con 5 rutas guiadas y 30 lecciones bilingües: intuición sin fórmulas, código PyTorch y bibliografía.',
        category: isEn ? 'Free AI Courses' : 'Cursos Gratis de IA'
      },
      {
        title: isEn ? 'How to Play Sudoku: 6 Core Solving Techniques' : 'Cómo Jugar Sudoku: 6 Técnicas Esenciales',
        link: `${SITE}${isEn ? '/guides/how-to-play-sudoku.html' : '/guias/como-jugar-sudoku.html'}`,
        desc: isEn
          ? 'Step-by-step guide to solving 9x9 Sudoku puzzles without guessing: scanning, naked singles, hidden singles, pencil marks, naked pairs, and box-line reduction.'
          : 'Guía paso a paso para resolver Sudoku 9x9 sin adivinar: escaneo, sencillos desnudos y ocultos, notas a lápiz, pares desnudos y reducción caja-línea.',
        category: isEn ? 'Strategy Guide' : 'Guía de Estrategia'
      },
      {
        title: isEn ? 'Offline Brain Training Games Without Ads' : 'Juegos Mentales sin Internet ni Anuncios',
        link: `${SITE}${isEn ? '/guides/offline-brain-training-games.html' : '/guias/juegos-mentales-sin-internet.html'}`,
        desc: isEn
          ? 'Compare lightweight offline Android games, ad-free browser PWAs, and large-print Amazon puzzle books for calm focus.'
          : 'Compara juegos Android ligeros sin conexión, PWA web sin anuncios y libros impresos de letra grande para entrenar la concentración.',
        category: isEn ? 'Offline Play' : 'Juegos Offline'
      },
      {
        title: isEn ? 'Ruichis Lab: Mental Games (Android App)' : 'Ruichis Lab: Juegos mentales (App Android)',
        link: `${SITE}${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}`,
        desc: isEn
          ? '3D Chess, 3D Checkers, Sudoku Pro, and Word Search in ~6 MB, 100% offline, zero ads, and 5 languages on Google Play.'
          : 'Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras en ~6 MB, 100% offline, sin anuncios y en 5 idiomas en Google Play.',
        category: isEn ? 'Android App' : 'App Android'
      },
      {
        title: isEn ? 'Free Online Sudoku Master (9x9, No Ads)' : 'Sudoku Maestro Online Gratis (9x9, Sin Anuncios)',
        link: `${SITE}${isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html'}`,
        desc: isEn
          ? 'Unique-solution 9x9 Sudoku with Daily Challenge, pencil notes, auto-candidates, 3-lives mode, and logical hints.'
          : 'Tableros 9x9 de solución única con Reto del Día, notas a lápiz, auto-candidatos, modo 3 vidas y pistas lógicas.',
        category: isEn ? 'Web Game' : 'Juego Web'
      },
      {
        title: isEn ? 'Free Online Word Search Pro (8 Directions)' : 'Sopas de Letras Pro Online Gratis (8 Direcciones)',
        link: `${SITE}${isEn ? '/games/free-word-search.html' : '/juegos/sopas-de-letras-gratis.html'}`,
        desc: isEn
          ? 'Themed 12x12 to 16x16 word search grids in 8 directions with glossary definitions and clean print sheets.'
          : 'Sopas temáticas de 12x12 a 16x16 en 8 direcciones con glosario editorial e impresión limpia.',
        category: isEn ? 'Web Game' : 'Juego Web'
      },
      ...LIBROS.map((b) => ({
        title: b[lang].titulo,
        link: `${SITE}${isEn ? '/books/' : '/libros/'}${b.id}.html`,
        desc: b[lang].descripcionCorta,
        category: isEn ? 'Book' : 'Libro'
      })),
      ...IA_ARTS.map((a) => ({
        title: `${isEn ? 'Lesson' : 'Lección'} ${pad2(a.lessonNum)}: ${isEn ? a.tituloEn : a.titulo}`,
        link: `${SITE}${isEn ? '/courses/' + a.enId : '/cursos/' + a.id}.html`,
        desc: isEn ? a.resumenEn : a.resumen,
        category: isEn ? a.trackEn : a.trackEs
      }))
    ];

    const xml = [
      '<?xml version="1.0" encoding="UTF-8"?>',
      '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">',
      '  <channel>',
      `    <title>${esc(channelTitle)}</title>`,
      `    <link>${esc(siteLink)}</link>`,
      `    <description>${esc(channelDesc)}</description>`,
      `    <language>${isEn ? 'en-us' : 'es-es'}</language>`,
      `    <lastBuildDate>${TODAY_RFC822}</lastBuildDate>`,
      `    <atom:link href="${esc(selfUrl)}" rel="self" type="application/rss+xml"/>`,
      ...items.map((it) => [
        '    <item>',
        `      <title>${esc(it.title)}</title>`,
        `      <link>${esc(it.link)}</link>`,
        `      <guid isPermaLink="true">${esc(it.link)}</guid>`,
        `      <pubDate>${TODAY_RFC822}</pubDate>`,
        `      <category>${esc(it.category)}</category>`,
        `      <description>${esc(it.desc)}</description>`,
        '    </item>'
      ].join('\n')),
      '  </channel>',
      '</rss>',
      ''
    ].join('\n');

    writeFile(feedPath, xml);
  };

  buildFeed('en');
  buildFeed('es');
}

// ============================================================================
// 11. MULTILINGUAL SITEMAP.XML & LLMS.TXT
// ============================================================================
function buildSitemapAndLlms() {
  const xmlLines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">'
  ];
  for (const entry of sitemapEntries) {
    xmlLines.push(
      `  <url>` +
      `<loc>${entry.loc}</loc>` +
      `<xhtml:link rel="alternate" hreflang="en" href="${entry.enUrl}"/>` +
      `<xhtml:link rel="alternate" hreflang="es" href="${entry.esUrl}"/>` +
      `<xhtml:link rel="alternate" hreflang="x-default" href="${entry.enUrl}"/>` +
      `<lastmod>${TODAY}</lastmod>` +
      `<changefreq>${entry.changefreq}</changefreq>` +
      `<priority>${entry.priority}</priority>` +
      `</url>`
    );
  }
  xmlLines.push('</urlset>');
  writeFile('sitemap.xml', xmlLines.join('\n') + '\n');

  const llms = [
    '# Ruichis Lab',
    '',
    '> Independent publisher and software studio focused on deep focus, large-print puzzle books, ad-free web games, offline Android games, and Free AI Courses: From Zero to Research (5 guided paths, 30 bilingual lessons).',
    '',
    `Official site (English default): ${SITE}/`,
    `Spanish mirror: ${SITE}/es/`,
    `RSS Feeds: ${SITE}/feed.xml (EN) | ${SITE}/es/feed.xml (ES)`,
    `Contact: ${ED.email}`,
    'Location: Bogota, Colombia',
    '',
    '## Books on Amazon',
    `- [Books Catalog (EN)](${SITE}/books/) | [Catalogo (ES)](${SITE}/libros/)`,
    ...LIBROS.map((b) => `- [${b.en.titulo}](${SITE}/books/${b.id}.html) | [ES](${SITE}/libros/${b.id}.html): ${b.en.descripcionCorta}`),
    '',
    '## Mental Gym (Free & Ad-Free Web Games)',
    `- [Mental Gym (EN)](${SITE}/mental-gym/) | [Gimnasio Mental (ES)](${SITE}/gimnasio-mental/)`,
    `- [Free Online Sudoku (EN)](${SITE}/games/free-online-sudoku.html) | [Sudoku Online Gratis (ES)](${SITE}/juegos/sudoku-online-gratis.html)`,
    `- [Free Word Search (EN)](${SITE}/games/free-word-search.html) | [Sopas de Letras Gratis (ES)](${SITE}/juegos/sopas-de-letras-gratis.html)`,
    '',
    '## Strategy & Offline Guides',
    `- [How to Play Sudoku: 6 Core Techniques (EN)](${SITE}/guides/how-to-play-sudoku.html) | [Como Jugar Sudoku (ES)](${SITE}/guias/como-jugar-sudoku.html)`,
    `- [Offline Brain Training Games Without Ads (EN)](${SITE}/guides/offline-brain-training-games.html) | [Juegos Mentales sin Internet (ES)](${SITE}/guias/juegos-mentales-sin-internet.html)`,
    '',
    '## Android App (Google Play)',
    `- [Ruichis Lab: Mental Games (EN)](${SITE}/games/ruichis-lab-mental-games.html) | [Juegos mentales (ES)](${SITE}/juegos/ruichis-lab-juegos-mentales.html): 3D Chess, 3D Checkers, Sudoku Pro, Word Search (~6 MB, 100% offline, zero ads, 5 languages).`,
    `- Google Play: ${ED.googlePlayUrl}`,
    `- Privacy Policy (ES): ${SITE}/juegosmentales/privacidad.html | (EN): ${SITE}/juegosmentales/privacy.html`,
    '',
    '## Software & Tools',
    `- [Software Hub (EN)](${SITE}/software/) | [ES](${SITE}/es/software/)`,
    `- [Ruichis Lock AES-256 (EN)](${SITE}/software/ruichis-lock.html) | [ES](${SITE}/es/software/ruichis-lock.html)`,
    `- [RuichisLab Book Ranker (EN)](${SITE}/software/book-ranker.html) | [ES](${SITE}/es/software/book-ranker.html)`,
    '',
    '## Free AI Courses: From Zero to Research (5 Paths, 30 Bilingual Lessons)',
    `- [Free AI Courses Academy (EN)](${SITE}/courses/) | [Cursos Gratis de IA (ES)](${SITE}/cursos/)`,
    ...IA_ARTS.map((a) => `- [Lesson ${pad2(a.lessonNum)}: ${a.tituloEn}](${SITE}/courses/${a.enId}.html) | [Leccion ${pad2(a.lessonNum)}: ${a.titulo}](${SITE}/cursos/${a.id}.html)`),
    '',
    '## Legal & Compliance',
    ...LEGAL_PAGES.map((p) => `- [${p.en.h1} (EN)](${SITE}${p.enPath}) | [${p.es.h1} (ES)](${SITE}${p.esPath})`),
    ''
  ];
  writeFile('llms.txt', llms.join('\n'));
}

// ============================================================================
// 12. LEGAL & COMPLIANCE PAGES (6 CANONICAL PAGES: 3 EN + 3 ES)
// ============================================================================
function buildLegalPages(lang) {
  const isEn = lang === 'en';
  const homeUrl = isEn ? '/' : '/es/';

  for (const page of LEGAL_PAGES) {
    const loc = page[lang];
    if (!loc) continue;
    const pagePath = isEn ? page.enPath : page.esPath;
    const relOut = pagePath.replace(/^\/+/, '');
    const bc = [
      { name: isEn ? 'Home' : 'Inicio', url: homeUrl },
      { name: loc.breadcrumbLabel || loc.h1, url: pagePath }
    ];

    const bodyHtml = `
    ${renderBreadcrumbHtml(bc)}
    <section class="editorial-section" style="border-bottom:none;">
      <div class="container" style="max-width:920px;">
        ${loc.bodyHtml}
      </div>
    </section>`;

    writeFile(
      relOut,
      renderShell({
        lang,
        enPath: page.enPath,
        esPath: page.esPath,
        canonicalPath: pagePath,
        title: fitTitle(loc.title, ' | Ruichis Lab', 62),
        description: fitDescription(loc.description, 158),
        ogType: 'website',
        ogImage: isEn ? OG_EN : OG_ES,
        ogImageAlt: loc.h1,
        activeNav: '',
        jsonLdGraph: [
          orgJsonLd(),
          breadcrumbJsonLd(bc),
          {
            '@type': 'WebPage',
            name: loc.h1,
            description: fitDescription(loc.description, 158),
            url: `${SITE}${pagePath}`,
            inLanguage: lang,
            dateModified: page.lastUpdated || TODAY,
            publisher: { '@id': `${SITE}/#organization` }
          }
        ],
        bodyHtml,
        changefreq: 'yearly',
        priority: '0.5'
      })
    );
  }
}

// Execute full build
buildHome('en');
buildHome('es');
buildBooks('en');
buildBooks('es');
buildGames('en');
buildGames('es');
buildGuides('en');
buildGuides('es');
buildAndroidApp('en');
buildAndroidApp('es');
buildSoftware('en');
buildSoftware('es');
buildCourses('en');
buildCourses('es');
buildAboutAndContact('en');
buildAboutAndContact('es');
buildAndroidPrivacy();
buildLegalPages('en');
buildLegalPages('es');
buildCustom404();
buildLegacyRedirects();
buildRssFeeds();
buildSitemapAndLlms();

console.log(`Build complete: ${generatedCount} files written, ${sitemapEntries.length} canonical sitemap URLs.`);
