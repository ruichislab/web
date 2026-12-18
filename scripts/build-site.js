#!/usr/bin/env node
// scripts/build-site.js
// Single source of truth static site generator for Ruichis Lab (ruichislab.com)
// Produces 100% bilingual (EN default + ES mirror), multi-page SEO HTML with zero emojis,
// bespoke inline SVG icons, full JSON-LD @graph, reciprocal hreflang, sitemap.xml, and llms.txt.

'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const SITE = 'https://ruichislab.com';
const TODAY = '2026-12-18';
const ORG_LOGO = `${SITE}/assets/icons/icon-512.png`;

const icons = require(path.join(ROOT, 'src', 'js', 'icons.js'));
const catalogo = require(path.join(ROOT, 'src', 'js', 'catalogo-datos.js'));
const encData = require(path.join(ROOT, 'src', 'js', 'enciclopedia-datos.js'));

const ic = (name, cls) => icons.svg(name, cls || 'rl-icon-sm');

const LIBROS = catalogo.libros;
const APPS = catalogo.apps;
const JM = APPS.juegosMentales;
const ED = catalogo.editorialInfo;
const IA_CATS = encData.categorias;
const IA_ARTS = encData.articulos;
const IA_BY_ID = Object.fromEntries(IA_ARTS.map((a) => [a.id, a]));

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
  let out = esc(text);
  out = out.replace(/`([^`]+)`/g, '<code class="ia-inline-code">$1</code>');
  out = out.replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>');
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, '$1<em>$2</em>');
  out = out.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => {
    let target = href.trim();
    if (/^[a-z0-9-]+\.md$/i.test(target)) {
      target = target.replace(/\.md$/i, '.html');
    } else if (/^file:\/\/.*\/([a-z0-9-]+)\.md$/i.test(target)) {
      const m = target.match(/\/([a-z0-9-]+)\.md$/i);
      if (m) target = m[1] + '.html';
    }
    const isExt = /^https?:\/\//i.test(target);
    return `<a href="${esc(target)}"${isExt ? ' target="_blank" rel="noopener noreferrer"' : ''}>${label}</a>`;
  });
  return out;
}

function parseMarkdown(md, copyLabel) {
  const lines = String(md).replace(/\r\n/g, '\n').split('\n');
  const html = [];
  const toc = [];
  const usedIds = new Map();
  let inCode = false;
  let codeLang = '';
  let codeBuf = [];
  let inList = false;
  let listTag = 'ul';
  let inTable = false;
  let tableRows = [];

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
    const parseRow = (r) => r.replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
    const header = parseRow(tableRows[0]);
    const bodyStart = tableRows.length > 1 && /^[\s|:-]+$/.test(tableRows[1]) ? 2 : 1;
    let t = '<div class="ia-table-wrap"><table class="ia-table"><thead><tr>';
    header.forEach((h) => { t += `<th>${inlineMd(h)}</th>`; });
    t += '</tr></thead><tbody>';
    for (let i = bodyStart; i < tableRows.length; i++) {
      const cols = parseRow(tableRows[i]);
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
    if (line.trim().startsWith('```')) {
      flushList();
      flushTable();
      if (!inCode) {
        inCode = true;
        codeLang = line.trim().slice(3).trim() || 'text';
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

    const trimmed = line.trim();
    if (!trimmed) {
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
      const hid = uniqueId(rawText);
      html.push(`<h${lvl} id="${hid}">${inlineMd(rawText)}</h${lvl}>`);
      if (lvl === 2 || lvl === 3) {
        toc.push({ id: hid, text: rawText, level: lvl });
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
      html.push(`<blockquote>${quoteLines.map(inlineMd).join('<br>')}</blockquote>`);
      continue;
    }
    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (ulMatch || olMatch) {
      const nextTag = ulMatch ? 'ul' : 'ol';
      if (!inList || listTag !== nextTag) {
        flushList();
        inList = true;
        listTag = nextTag;
        html.push(`<${listTag}>`);
      }
      html.push(`<li>${inlineMd((ulMatch || olMatch)[1])}</li>`);
      continue;
    }

    flushList();
    html.push(`<p>${inlineMd(trimmed)}</p>`);
  }
  flushList();
  flushTable();
  return { html: html.join('\n'), toc };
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
      { id: 'encyclopedia', href: '/encyclopedia/', label: 'ENCYCLOPEDIA' },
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
    { id: 'encyclopedia', href: '/enciclopedia/', label: 'ENCICLOPEDIA' },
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
    ogImage = `${SITE}/src/assets/covers/the-big-book-of-sudoku.jpg`,
    ogImageAlt = 'Ruichis Lab',
    activeNav = '',
    jsonLdGraph = [],
    bodyHtml,
    extraHead = '',
    extraScripts = '',
    changefreq = 'weekly',
    priority = '0.8',
    registerSitemap = true
  } = opts;

  const isEn = lang === 'en';
  const enUrl = `${SITE}${enPath}`;
  const esUrl = `${SITE}${esPath}`;
  const canonicalUrl = `${SITE}${canonicalPath || (isEn ? enPath : esPath)}`;

  if (registerSitemap) {
    sitemapEntries.push({
      loc: canonicalUrl,
      enUrl,
      esUrl,
      changefreq,
      priority
    });
  }

  const ld = JSON.stringify({ '@context': 'https://schema.org', '@graph': jsonLdGraph }, null, 2);

  return `<!DOCTYPE html>
<html lang="${lang}">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${esc(title)}</title>
  <meta name="description" content="${esc(description)}">
  <meta name="author" content="Ruichis Lab">
  <meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1">
  <link rel="canonical" href="${canonicalUrl}">
  <link rel="alternate" hreflang="en" href="${enUrl}">
  <link rel="alternate" hreflang="es" href="${esUrl}">
  <link rel="alternate" hreflang="x-default" href="${enUrl}">

  <meta property="og:site_name" content="Ruichis Lab">
  <meta property="og:locale" content="${isEn ? 'en_US' : 'es_ES'}">
  <meta property="og:locale:alternate" content="${isEn ? 'es_ES' : 'en_US'}">
  <meta property="og:type" content="${ogType}">
  <meta property="og:title" content="${esc(title)}">
  <meta property="og:description" content="${esc(description)}">
  <meta property="og:url" content="${canonicalUrl}">
  <meta property="og:image" content="${ogImage}">
  <meta property="og:image:alt" content="${esc(ogImageAlt)}">

  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="${esc(title)}">
  <meta name="twitter:description" content="${esc(description)}">
  <meta name="twitter:image" content="${ogImage}">
  <meta name="theme-color" content="#D4AF37">
  <link rel="manifest" href="/manifest.webmanifest">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect width='100' height='100' rx='20' fill='%230B0F19' stroke='%23D4AF37' stroke-width='6'/><text x='50' y='68' font-family='Georgia,serif' font-size='52' font-weight='bold' fill='%23D4AF37' text-anchor='middle'>R</text></svg>">

  <link rel="stylesheet" href="/src/estilos/variables.css">
  <link rel="stylesheet" href="/src/estilos/components.css">
  <link rel="stylesheet" href="/src/estilos/modules.css">
  <link rel="stylesheet" href="/src/estilos/main.css">
  <link rel="stylesheet" href="/src/estilos/editorial.css">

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
        <button type="button" id="theme-reader-toggle" class="theme-toggle-btn" title="${isEn ? 'Toggle Obsidian Dark and Warm Paper mode' : 'Alternar entre Modo Oscuro Obsidiana y Modo Papel'}">
          <span id="theme-toggle-icon">${ic('sun', 'rl-icon-sm')}</span>
          <span id="theme-toggle-label">${isEn ? 'Paper Mode' : 'Modo Papel'}</span>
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
          <p><a href="${isEn ? '/games/ruichis-lab-mental-games.html' : '/juegos/ruichis-lab-juegos-mentales.html'}">${ic('android', 'rl-icon-xs')} ${isEn ? 'Mental Games Android App' : 'App Android: Juegos mentales'}</a></p>
          <p><a href="${isEn ? '/encyclopedia/' : '/enciclopedia/'}">${ic('brain', 'rl-icon-xs')} ${isEn ? 'AI Encyclopedia (30 Guides)' : 'Enciclopedia IA (30 Monografías)'}</a></p>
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
          <p style="margin-top:0.85rem;font-size:0.8rem;">
            <a href="${isEn ? '/juegosmentales/privacy.html' : '/juegosmentales/privacidad.html'}">${isEn ? 'Android App Privacy Policy' : 'Privacidad App Juegos mentales'}</a>
          </p>
        </div>
      </div>

      <div class="footer-bottom">
        <p>&copy; 2026 Ruichis Lab. ${isEn ? 'All rights reserved.' : 'Todos los derechos reservados.'} ${isEn ? 'Bogota, Colombia.' : 'Bogotá, Colombia.'}</p>
      </div>
    </div>
  </footer>

  <button type="button" id="btn-back-to-top" class="btn-back-to-top" aria-label="${isEn ? 'Back to top' : 'Volver arriba'}" title="${isEn ? 'Back to top' : 'Volver arriba'}">${ic('arrow-up', 'rl-icon-sm')}</button>

  <script src="/src/js/icons.js"></script>
  ${extraScripts}
  <script src="/src/js/retention.js"></script>
  <script src="/src/js/site.js"></script>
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
      return `<figure class="trio-phone ${cls}" style="margin:0;"><button type="button" class="phone-frame-btn" data-lightbox-src="${shot.src}" data-lightbox-alt="${alt}" data-lightbox-caption="${cap}" aria-label="${cap}"><img src="${shot.src}" alt="${alt}" width="${extraW}" height="${extraW * 2}"></button></figure>`;
    }
    return `<div class="trio-phone ${cls}"><img src="${shot.src}" alt="${alt}" loading="lazy" width="${extraW}" height="${extraW * 2}"></div>`;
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

function renderBookCard(book, lang) {
  const isEn = lang === 'en';
  const loc = book[lang];
  const basePath = isEn ? '/books/' : '/libros/';
  const href = `${basePath}${book.id}.html`;
  const searchStr = [loc.titulo, loc.subtitulo, loc.categoriaLabel, loc.sello, loc.sinopsis, book.asin || ''].join(' ').toLowerCase();
  const asinPill = book.asin
    ? `<span class="book-asin-badge">ASIN: ${esc(book.asin)}</span>`
    : `<span class="book-asin-badge">${esc(loc.badgeEspecial)}</span>`;

  return `
      <article class="book-card" data-book-id="${book.id}" data-category="${book.categoria}" data-search="${esc(searchStr)}">
        <div class="book-card-body">
          <div class="book-card-columns">
            <div class="book-cover-col">
              <a href="${href}" class="book-cover-frame book-3d-stage" aria-label="${esc(loc.titulo)}">
                <div class="book-3d-spine"></div>
                <span class="book-lang-pill">${esc(book.idiomaBadge)}</span>
                <img src="${esc(book.portada)}" alt="${esc(loc.titulo)} cover" loading="lazy" decoding="async" width="240" height="360">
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
          '#enciclopedia-ia': '/encyclopedia/',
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
          '#enciclopedia-ia': '/enciclopedia/',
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
    (b, idx) => `<button type="button" class="showcase-thumb${idx === 0 ? ' active' : ''}" data-showcase-idx="${idx}" title="${esc(b[lang].titulo)}"><img src="${esc(b.portada)}" alt="${esc(b[lang].titulo)}" loading="lazy" width="60" height="90"></button>`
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
                <span class="hero-proof-item">${ic('brain', 'rl-icon-xs')} ${isEn ? '30 AI Guides' : '30 Monografías IA'}</span>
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
                  <img id="showcase-cover-img" src="${esc(firstBook.portada)}" alt="${esc(firstLoc.titulo)} cover" width="180" height="270">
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
                <a href="${isEn ? '/encyclopedia/' : '/enciclopedia/'}" class="ritual-check-row" id="ritual-row-ia">
                  <span class="ritual-check-left"><span class="ritual-status-dot"></span>${isEn ? 'AI Encyclopedia Progress' : 'Progreso Enciclopedia IA'}</span>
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
          <div class="books-grid reveal-on-scroll">
            ${LIBROS.slice(0, 4).map((b) => renderBookCard(b, lang)).join('\n')}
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
          ${renderSectionMarker('04', isEn ? 'DAILY READ & SOFTWARE LAB' : 'LECTURA DIARIA Y SOFTWARE')}
          <div id="daily-ia-spotlight" class="daily-read-card reveal-on-scroll">
            <div>
              <span class="section-kicker">${isEn ? "TODAY'S 6-MINUTE AI READ" : 'LECTURA IA RECOMENDADA DE HOY'}</span>
              <div id="daily-ia-meta" style="font-family:var(--font-mono);font-size:0.74rem;color:var(--text-muted);margin-bottom:0.45rem;">${esc(isEn ? IA_ARTS[0].categoriaLabelEn + ' - ' + IA_ARTS[0].tiempoLecturaEn : IA_ARTS[0].categoriaLabel + ' - ' + IA_ARTS[0].tiempoLectura)}</div>
              <h2 id="daily-ia-title" style="font-size:clamp(1.5rem,2.6vw,2.1rem);margin-bottom:0.65rem;">${esc(isEn ? IA_ARTS[0].tituloEn : IA_ARTS[0].titulo)}</h2>
              <p id="daily-ia-desc" style="color:var(--text-secondary);line-height:1.68;max-width:none;margin-bottom:1.25rem;">${esc(isEn ? IA_ARTS[0].resumenEn : IA_ARTS[0].resumen)}</p>
              <div style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;">
                <a id="daily-ia-cta" href="${isEn ? '/encyclopedia/' + IA_ARTS[0].enId + '.html' : '/enciclopedia/' + IA_ARTS[0].id + '.html'}" class="btn-editorial primary">${ic('brain', 'rl-icon-sm')} ${isEn ? 'Read Today\'s Guide' : 'Leer Guía de Hoy'}</a>
                <a id="daily-ia-resume" href="#" class="btn-editorial outline" hidden></a>
                <a href="${isEn ? '/encyclopedia/' : '/enciclopedia/'}" class="topbar-link" style="text-decoration:none;">${isEn ? 'Browse all 30 guides' : 'Ver las 30 monografías'} ${ic('arrow-right', 'rl-icon-xs')}</a>
              </div>
            </div>
            <div>
              <div style="font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);font-weight:700;margin-bottom:0.55rem;letter-spacing:0.08em;">${isEn ? 'YOUR READING PROGRESS' : 'TU PROGRESO DE LECTURA'}</div>
              <div class="ia-progress-track" style="height:9px;margin-bottom:0.65rem;"><div id="home-ia-progress-fill" class="ia-progress-fill"></div></div>
              <div id="home-ia-progress-text" style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-secondary);">0 / 30 ${isEn ? 'guides read' : 'monografías leídas'}</div>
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
      publisher: { '@id': `${SITE}/#organization` }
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
        ? 'Ruichis Lab | The Big Book of Sudoku, Mental Games App & Free Puzzles'
        : 'Ruichis Lab | Libros en Amazon, Sudoku Gratis y App Juegos mentales',
      description: isEn
        ? 'Independent publisher of The Big Book of Sudoku (320 puzzles), Asymmetric Productivity, free ad-free web games, the offline Android app Ruichis Lab: Mental Games, and a 30-guide AI Encyclopedia.'
        : 'Editorial independiente: The Big Book of Sudoku (320 puzzles), Productividad Asimétrica, juegos web gratis sin anuncios, app Android Juegos mentales y Enciclopedia de IA con 30 monografías.',
      ogImage: `${SITE}/src/assets/covers/the-big-book-of-sudoku.jpg`,
      ogImageAlt: 'The Big Book of Sudoku - Ruichis Lab',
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
        ? 'Books on Amazon - Sudoku, Word Search & Productivity | Ruichis Lab'
        : 'Catálogo de Libros en Amazon - Sudoku, Sopas y Productividad | Ruichis Lab',
      description: isEn
        ? 'Browse all 5 Ruichis Lab books on Amazon: The Big Book of Sudoku (320 puzzles), Asymmetric Productivity (EN/ES), and 100 Grandes Sopas de Letras (Vol. I & II).'
        : 'Catálogo oficial de 5 libros de Ruichis Lab en Amazon: The Big Book of Sudoku (320 puzzles), Productividad Asimétrica (ES/EN) y 100 Grandes Sopas de Letras (Vol. I y II).',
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
                <img id="book-detail-cover-img" src="${esc(book.portada)}" alt="${esc(loc.titulo)} cover" width="320" height="480">
              </div>
              ${altCover
                ? `<button type="button" class="btn-puzzle-tool" id="btn-toggle-wrap-cover" data-main-src="${esc(book.portada)}" data-alt-src="${esc(altCover)}" data-alt-label="${esc(altLabel)}" style="width:100%;justify-content:center;">${ic('book', 'rl-icon-sm')} ${esc(altLabel)}</button>`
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
      image: imgAbs,
      url: `${SITE}${bookPath}`,
      sameAs: book.amazonUrl,
      author: { '@id': `${SITE}/#organization` },
      publisher: { '@id': `${SITE}/#organization` }
    };
    if (book.asin) bookSchema.isbn = undefined; // keep clean schema without fake ISBN

    writeFile(
      isEn ? `books/${book.id}.html` : `libros/${book.id}.html`,
      renderShell({
        lang,
        enPath: `/books/${book.id}.html`,
        esPath: `/libros/${book.id}.html`,
        title: isEn
          ? `${loc.titulo} - Book on Amazon | Ruichis Lab`
          : `${loc.titulo} - Libro en Amazon | Ruichis Lab`,
        description: loc.descripcionCorta,
        ogType: 'book',
        ogImage: imgAbs,
        ogImageAlt: `${loc.titulo} cover`,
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
        ? 'Mental Gym - Free Ad-Free Sudoku, Word Search & Android App | Ruichis Lab'
        : 'Gimnasio Mental Gratis - Sudoku, Sopas de Letras y App Android | Ruichis Lab',
      description: isEn
        ? 'Train focus and logic without ads: play Sudoku Master 9x9 and Word Search Pro free online or download Ruichis Lab: Mental Games on Google Play.'
        : 'Entrena foco y lógica sin anuncios: juega Sudoku Maestro 9x9 y Sopas de Letras Pro gratis o descarga Ruichis Lab: Juegos mentales en Google Play.',
      ogImage: `${SITE}/src/assets/apps/juegos-mentales-menu.jpg`,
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
        ? 'Free Online Sudoku Without Ads (9x9, Daily Challenge & Hints) | Ruichis Lab'
        : 'Sudoku Online Gratis sin Anuncios (9x9, Reto del Día y Pistas) | Ruichis Lab',
      description: isEn
        ? 'Play free Sudoku online with no ads at Ruichis Lab. Unique-solution 9x9 boards, Daily Challenge, pencil notes, auto-candidates, 3-lives mode, and logical hints.'
        : 'Juega Sudoku online gratis y sin anuncios en Ruichis Lab. Tableros 9x9 con solución única, Reto del Día, notas a lápiz, entrada rápida, modo 3 vidas y pistas lógicas.',
      ogImage: `${SITE}/src/assets/covers/the-big-book-of-sudoku.jpg`,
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
        ? 'Free Online Word Search (8 Directions, Printable & No Ads) | Ruichis Lab'
        : 'Sopas de Letras Online Gratis en 8 Direcciones (Imprimibles) | Ruichis Lab',
      description: isEn
        ? 'Play free online Word Search puzzles in 8 directions with no ads: 5 themed categories, 12x12 to 16x16 grids, Daily Puzzle, glossary notes, and print mode.'
        : 'Juega Sopas de Letras online gratis sin anuncios en Ruichis Lab: 8 direcciones, 5 categorías temáticas, tableros 12x12 a 16x16, Sopa del Día y modo impresión.',
      ogImage: `${SITE}/src/assets/covers/100-sopas-cultura-general.jpg`,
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
                <img src="${shot.src}" alt="${esc(isEn ? shot.altEn : shot.altEs)}" loading="lazy" width="320" height="640">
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
        ? 'Ruichis Lab: Mental Games (Android) - 3D Chess, Sudoku & Word Search Offline'
        : 'Ruichis Lab: Juegos mentales (Android) - Ajedrez 3D, Damas, Sudoku y Sopas Offline',
      description: isEn
        ? 'Download Ruichis Lab: Mental Games on Google Play. Four classic games (3D Chess, 3D Checkers, Sudoku Pro, Word Search) in ~6 MB, 100% offline, zero ads, and 5 languages.'
        : 'Descarga Ruichis Lab: Juegos mentales en Google Play. Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras en ~6 MB, 100% offline, sin anuncios y en 5 idiomas.',
      ogImage: `${SITE}/src/assets/apps/juegos-mentales-chess-3d.jpg`,
      ogImageAlt: 'Ruichis Lab: Mental Games 3D Chess on Android',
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
      title: isEn ? 'RuichisLab Book Ranker - Details & Privacy Policy | Ruichis Lab' : 'RuichisLab Book Ranker - Detalles y Política de Privacidad | Ruichis Lab',
      description: isEn
        ? '100% local Amazon KDP Chrome extension for estimating royalties, printing costs, and BSR. Read the full privacy policy.'
        : 'Extensión Chrome 100% local para autores de Amazon KDP. Consulta su funcionamiento y política de privacidad completa.',
      activeNav: 'software',
      jsonLdGraph: [orgJsonLd(), breadcrumbJsonLd(brBc)],
      bodyHtml: brBody,
      changefreq: 'monthly',
      priority: '0.7'
    })
  );
}

// ============================================================================
// 6. AI ENCYCLOPEDIA INDEX + 60 MONOGRAPHS (30 EN + 30 ES)
// ============================================================================
function buildEncyclopedia(lang) {
  const isEn = lang === 'en';
  const basePath = isEn ? '/encyclopedia/' : '/enciclopedia/';
  const bcIdx = [
    { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
    { name: isEn ? 'AI Encyclopedia' : 'Enciclopedia IA', url: basePath }
  ];

  const catPillsHtml = IA_CATS.map((c, idx) =>
    `<button type="button" class="filter-pill${idx === 0 ? ' active' : ''}" data-ia-cat="${c.id}">${ic(c.icon, 'rl-icon-xs')} ${esc(isEn ? c.nombreEn : c.nombre)}</button>`
  ).join('\n            ');

  const levels = isEn
    ? [{ v: 'todos', l: 'All Levels' }, { v: 'Essential', l: 'Essential' }, { v: 'Intermediate', l: 'Intermediate' }, { v: 'Advanced', l: 'Advanced' }]
    : [{ v: 'todos', l: 'Todos los niveles' }, { v: 'Esencial', l: 'Esencial' }, { v: 'Intermedio', l: 'Intermedio' }, { v: 'Avanzado', l: 'Avanzado' }];

  const cardsHtml = IA_ARTS.map((art) => {
    const slug = isEn ? art.enId : art.id;
    const title = isEn ? art.tituloEn : art.titulo;
    const catLabel = isEn ? art.categoriaLabelEn : art.categoriaLabel;
    const level = isEn ? art.nivelEn : art.nivel;
    const time = isEn ? art.tiempoLecturaEn : art.tiempoLectura;
    const summary = isEn ? art.resumenEn : art.resumen;
    const tags = isEn ? art.tagsEn : art.tags;
    const search = [title, summary, catLabel, ...tags].join(' ').toLowerCase();

    return `
          <a href="${basePath}${slug}.html" class="ia-article-card" data-article-id="${slug}" data-canonical-id="${art.id}" data-cat="${art.categoria}" data-level="${level}" data-search="${esc(search)}">
            <div class="ia-card-top">
              <span class="ia-card-icon-box">${ic(art.icon, 'rl-icon-md')}</span>
              <div class="ia-card-meta-pills">
                <span class="ia-level-badge level-${art.nivel.toLowerCase()}">${esc(level)}</span>
                <span class="ia-time-badge">${ic('clock', 'rl-icon-xs')} ${esc(time)}</span>
              </div>
            </div>
            <div class="ia-card-cat">${esc(catLabel)}</div>
            <h3 class="ia-card-title">${esc(title)}</h3>
            <p class="ia-card-desc">${esc(summary)}</p>
            <div class="ia-card-tags">${tags.slice(0, 3).map((t) => `<span>${esc(t)}</span>`).join('')}</div>
            <div class="ia-card-cta">${isEn ? 'Read monograph' : 'Leer monografía'} ${ic('arrow-right', 'rl-icon-xs')}</div>
          </a>`;
  }).join('\n');

  const idxBody = `
    ${renderBreadcrumbHtml(bcIdx)}
    <section class="editorial-section ia-encyclopedia-section" style="padding-top:2rem;border-bottom:none;">
      <div class="container">
        <header class="ia-hero-header">
          <div class="ia-hero-kicker">${isEn ? 'OPEN TECHNICAL LIBRARY - RUICHIS LAB' : 'BIBLIOTECA TÉCNICA ABIERTA - RUICHIS LAB'}</div>
          <h1 class="ia-hero-title">${isEn ? 'Universal AI Encyclopedia' : 'Enciclopedia Universal de Inteligencia Artificial'}</h1>
          <p class="ia-hero-subtitle">${isEn
            ? 'Thirty fact-checked monographs explained in clear language: from Machine Learning and Transformers to RAG, Autonomous Agents, Medicine, Robotics, Local Models, and AI Safety.'
            : 'Treinta monografías verificadas y explicadas en lenguaje claro: desde Machine Learning y Transformers hasta RAG, Agentes Autónomos, Medicina, Robótica, Modelos Locales y Seguridad.'}</p>
          <div class="ia-hero-stats">
            <div class="ia-stat-pill"><strong>30</strong> ${isEn ? 'Monographs' : 'Monografías'}</div>
            <div class="ia-stat-pill"><strong>8</strong> ${isEn ? 'Core Areas' : 'Áreas Clave'}</div>
            <div class="ia-stat-pill"><strong>EN / ES</strong> ${isEn ? 'Bilingual' : 'Bilingüe'}</div>
            <div class="ia-stat-pill"><strong>${isEn ? 'Free' : 'Gratis'}</strong> ${isEn ? 'No Ads' : 'Sin Anuncios'}</div>
          </div>
        </header>

        <div class="ia-curriculum-bar">
          <div style="font-family:var(--font-mono);font-size:0.74rem;color:var(--primary-color);font-weight:700;letter-spacing:0.08em;">${isEn ? 'YOUR PROGRESS' : 'TU PROGRESO'}</div>
          <div class="ia-progress-track"><div id="ia-curriculum-fill" class="ia-progress-fill"></div></div>
          <div id="ia-curriculum-text" style="font-family:var(--font-mono);font-size:0.76rem;color:var(--text-secondary);">0 / 30</div>
        </div>

        <div class="ia-controls-panel">
          <div class="ia-search-row">
            <div class="ia-search-input-wrap">
              <span class="ia-search-icon" aria-hidden="true">${ic('search', 'rl-icon-xs')}</span>
              <input type="search" id="ia-search" class="ia-search-input" placeholder="${isEn ? 'Search concept (Transformer, LoRA, RAG, MCP)...' : 'Buscar concepto (Transformer, LoRA, RAG, MCP)...'}" autocomplete="off" aria-label="${isEn ? 'Search AI Encyclopedia' : 'Buscar en la Enciclopedia IA'}">
            </div>
            <div class="ia-quick-actions">
              <button type="button" class="btn-puzzle-tool" id="btn-ia-random">${ic('shuffle', 'rl-icon-xs')} ${isEn ? 'Random' : 'Aleatorio'}</button>
              <button type="button" class="btn-puzzle-tool" id="btn-ia-bookmarks" aria-pressed="false">${ic('bookmark', 'rl-icon-xs')} ${isEn ? 'Saved' : 'Guardados'} (<span id="ia-bookmarks-count">0</span>)</button>
            </div>
          </div>
          <div class="ia-filter-row" id="ia-category-pills" role="tablist">
            ${catPillsHtml}
          </div>
          <div class="ia-meta-bar">
            <div class="ia-level-filters" role="group">
              ${levels.map((lv, idx) => `<button type="button" class="ia-level-btn${idx === 0 ? ' active' : ''}" data-ia-level="${lv.v}">${lv.l}</button>`).join('\n              ')}
            </div>
            <div class="ia-results-count" id="ia-results-count">${isEn ? 'Showing 30 of 30 monographs' : 'Mostrando 30 de 30 monografías'}</div>
          </div>
        </div>

        <div class="ia-articles-grid" id="ia-articles-grid">
          ${cardsHtml}
        </div>
        <div id="ia-empty-state" class="ia-empty-state" hidden>
          <h3>${isEn ? 'No monographs match your filters' : 'No se encontraron monografías con ese criterio'}</h3>
          <button type="button" class="btn-editorial outline" id="btn-ia-reset-filters" style="margin-top:0.85rem;">${isEn ? 'Show all 30 monographs' : 'Mostrar las 30 monografías'}</button>
        </div>
      </div>
    </section>`;

  writeFile(
    isEn ? 'encyclopedia/index.html' : 'enciclopedia/index.html',
    renderShell({
      lang,
      enPath: '/encyclopedia/',
      esPath: '/enciclopedia/',
      title: isEn
        ? 'Universal AI Encyclopedia (30 Fact-Checked Guides) | Ruichis Lab'
        : 'Enciclopedia Universal de Inteligencia Artificial (30 Monografías) | Ruichis Lab',
      description: isEn
        ? 'Learn Artificial Intelligence in clear language with 30 fact-checked guides on Machine Learning, Neural Networks, Transformers, LLMs, RAG, Agents, Robotics, and Safety.'
        : 'Aprende Inteligencia Artificial en lenguaje claro con 30 monografías verificadas sobre Machine Learning, Redes Neuronales, Transformers, LLMs, RAG, Agentes, Robótica y Seguridad.',
      activeNav: 'encyclopedia',
      jsonLdGraph: [
        orgJsonLd(),
        breadcrumbJsonLd(bcIdx),
        {
          '@type': 'CollectionPage',
          name: isEn ? 'Universal AI Encyclopedia' : 'Enciclopedia Universal de IA',
          url: `${SITE}${basePath}`,
          inLanguage: lang,
          isPartOf: { '@type': 'WebSite', name: 'Ruichis Lab', url: `${SITE}/` }
        }
      ],
      bodyHtml: idxBody,
      changefreq: 'weekly',
      priority: '0.9'
    })
  );

  // 30 Monograph Pages
  IA_ARTS.forEach((art, idx) => {
    const slug = isEn ? art.enId : art.id;
    const mdDir = isEn ? 'ia-en' : 'ia';
    const mdPath = path.join(ROOT, 'src', 'modulos', mdDir, `${slug}.md`);
    if (!fs.existsSync(mdPath)) {
      throw new Error(`Missing markdown file: ${mdPath}`);
    }
    const mdRaw = fs.readFileSync(mdPath, 'utf8');
    const parsed = parseMarkdown(mdRaw, isEn ? 'Copy' : 'Copiar');
    const title = isEn ? art.tituloEn : art.titulo;
    const catLabel = isEn ? art.categoriaLabelEn : art.categoriaLabel;
    const level = isEn ? art.nivelEn : art.nivel;
    const time = isEn ? art.tiempoLecturaEn : art.tiempoLectura;
    const summary = isEn ? art.resumenEn : art.resumen;

    const prevArt = idx > 0 ? IA_ARTS[idx - 1] : null;
    const nextArt = idx < IA_ARTS.length - 1 ? IA_ARTS[idx + 1] : null;

    const relCards = (art.relacionados || [])
      .map((rid) => IA_BY_ID[rid])
      .filter(Boolean)
      .map((r) => {
        const rSlug = isEn ? r.enId : r.id;
        return `<a href="${basePath}${rSlug}.html" class="ia-related-card" style="text-decoration:none;color:inherit;">
          <span class="ia-rel-icon">${ic(r.icon, 'rl-icon-md')}</span>
          <div><strong>${esc(isEn ? r.tituloEn : r.titulo)}</strong><span>${esc(isEn ? r.nivelEn : r.nivel)} - ${esc(isEn ? r.tiempoLecturaEn : r.tiempoLectura)}</span></div>
        </a>`;
      })
      .join('\n                ');

    const tocHtml = parsed.toc
      .map((item) => `<li class="${item.level === 3 ? 'toc-sub' : 'toc-main'}"><a href="#${item.id}">${esc(item.text)}</a></li>`)
      .join('\n              ');

    const artPath = `${basePath}${slug}.html`;
    const bc = [
      { name: isEn ? 'Home' : 'Inicio', url: isEn ? '/' : '/es/' },
      { name: isEn ? 'AI Encyclopedia' : 'Enciclopedia IA', url: basePath },
      { name: title, url: artPath }
    ];

    const bodyHtml = `
      ${renderBreadcrumbHtml(bc)}
      <section class="editorial-section ia-encyclopedia-section" style="padding-top:1.75rem;border-bottom:none;">
        <div class="container">
          <div class="ia-reader-topbar" style="margin-bottom:1.25rem;">
            <a href="${basePath}" class="btn-puzzle-tool" style="text-decoration:none;">${ic('arrow-left', 'rl-icon-xs')} ${isEn ? 'All 30 Monographs' : 'Todas las Monografías'}</a>
            <div class="ia-reader-badges">
              <span class="ia-level-badge level-${art.nivel.toLowerCase()}">${esc(level)}</span>
              <span class="ia-time-badge">${ic('clock', 'rl-icon-xs')} ${esc(time)}</span>
              <span class="ia-time-badge">${ic(art.icon, 'rl-icon-xs')} ${esc(catLabel)}</span>
            </div>
            <div class="ia-reader-actions">
              <button type="button" class="btn-puzzle-tool" id="btn-ia-toggle-bookmark">${ic('bookmark', 'rl-icon-xs')} ${isEn ? 'Save' : 'Guardar'}</button>
              <button type="button" class="btn-puzzle-tool" id="btn-ia-share-article">${ic('copy', 'rl-icon-xs')} ${isEn ? 'Copy Link' : 'Copiar Enlace'}</button>
            </div>
          </div>

          <div class="ia-reader-layout">
            <nav class="ia-reader-toc-card" aria-label="${isEn ? 'Table of Contents' : 'Tabla de contenidos'}">
              <div class="ia-toc-title">${isEn ? 'CONTENTS' : 'CONTENIDO'}</div>
              <ul id="ia-reader-toc" class="ia-toc-list">
                ${tocHtml}
              </ul>
            </nav>

            <article id="ia-static-article" data-article-id="${slug}" data-canonical-id="${art.id}" class="ia-reader-article">
              <div class="ia-markdown-body">
                ${parsed.html}
              </div>

              ${relCards ? `<div class="ia-related-section"><h3>${isEn ? 'Related Concepts' : 'Conceptos Relacionados'}</h3><div class="ia-related-grid">${relCards}</div></div>` : ''}

              <div class="ia-prev-next-nav">
                ${prevArt
                  ? `<a href="${basePath}${isEn ? prevArt.enId : prevArt.id}.html" class="ia-pn-btn" style="text-decoration:none;color:inherit;"><span>${ic('arrow-left', 'rl-icon-xs')} ${isEn ? 'Previous' : 'Anterior'}</span><strong>${esc(isEn ? prevArt.tituloEn : prevArt.titulo)}</strong></a>`
                  : '<div></div>'}
                ${nextArt
                  ? `<a href="${basePath}${isEn ? nextArt.enId : nextArt.id}.html" class="ia-pn-btn next" style="text-decoration:none;color:inherit;"><span>${isEn ? 'Next' : 'Siguiente'} ${ic('arrow-right', 'rl-icon-xs')}</span><strong>${esc(isEn ? nextArt.tituloEn : nextArt.titulo)}</strong></a>`
                  : ''}
              </div>
            </article>
          </div>
          ${renderRetentionNext(lang, [
            { href: isEn ? '/games/free-online-sudoku.html' : '/juegos/sudoku-online-gratis.html', kicker: isEn ? '3-MINUTE FOCUS RESET' : 'PAUSA COGNITIVA', title: isEn ? 'Play Free 9x9 Sudoku' : 'Jugar Sudoku 9x9 Gratis', desc: isEn ? 'Clear attention residue after reading with one quick ad-free puzzle.' : 'Despeja el residuo atencional tras leer con un tablero rápido sin anuncios.' },
            { href: isEn ? '/books/asymmetric-productivity-en.html' : '/libros/productividad-asimetrica-es.html', kicker: isEn ? 'FROM RUICHIS LAB PRESS' : 'EDITORIAL RUICHIS LAB', title: isEn ? 'Asymmetric Productivity' : 'Productividad Asimétrica', desc: isEn ? 'Learn the 2-hour deep execution system on Amazon Kindle and paperback.' : 'Conoce el protocolo de ejecución profunda en bloques de 2 horas en Amazon.' }
          ])}
        </div>
      </section>`;

    writeFile(
      isEn ? `encyclopedia/${art.enId}.html` : `enciclopedia/${art.id}.html`,
      renderShell({
        lang,
        enPath: `/encyclopedia/${art.enId}.html`,
        esPath: `/enciclopedia/${art.id}.html`,
        title: isEn
          ? `${title} - AI Encyclopedia | Ruichis Lab`
          : `${title} - Enciclopedia IA | Ruichis Lab`,
        description: summary,
        ogType: 'article',
        ogImage: ORG_LOGO,
        ogImageAlt: title,
        activeNav: 'encyclopedia',
        jsonLdGraph: [
          orgJsonLd(),
          breadcrumbJsonLd(bc),
          {
            '@type': 'TechArticle',
            headline: title,
            description: summary,
            inLanguage: lang,
            dateModified: TODAY,
            author: { '@id': `${SITE}/#organization` },
            publisher: { '@id': `${SITE}/#organization` },
            mainEntityOfPage: { '@type': 'WebPage', '@id': `${SITE}${artPath}` }
          }
        ],
        bodyHtml,
        changefreq: 'monthly',
        priority: '0.8'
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
            ? 'Ruichis Lab develops independent publications on Amazon KDP alongside privacy-first digital tools. From Asymmetric Productivity and The Big Book of Sudoku to the offline Android app Ruichis Lab: Mental Games and the 30-monograph AI Encyclopedia, every release shares one standard: respect the user\'s time, attention, and privacy.'
            : 'Ruichis Lab desarrolla obras independientes en Amazon KDP junto a utilidades digitales centradas en la privacidad. Desde Productividad Asimétrica y The Big Book of Sudoku hasta la app Android offline Juegos mentales y la Enciclopedia de IA con 30 monografías, todo comparte una regla: respetar el tiempo, la atención y la privacidad del usuario.'}</p>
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
      description: 'Official Privacy Policy for Ruichis Lab: Mental Games on Android. 100% offline with zero data collection or ads.',
      activeNav: 'android',
      jsonLdGraph: [orgJsonLd()],
      bodyHtml: enBody,
      changefreq: 'yearly',
      priority: '0.5'
    })
  );
}

// ============================================================================
// 9. LEGACY REDIRECTS (NO CLOAKING!)
// ============================================================================
function buildLegacyRedirects() {
  const redirects = [
    ['pages/gimnasio-mental.html', '/gimnasio-mental/', 'Gimnasio Mental - Ruichis Lab'],
    ['pages/enciclopedia.html', '/enciclopedia/', 'Enciclopedia IA - Ruichis Lab'],
    ['pages/contacto.html', '/contacto/', 'Contacto - Ruichis Lab'],
    ['pages/filosofia.html', '/estudio/', 'Estudio - Ruichis Lab'],
    ['pages/ruichis-lock.html', '/es/software/ruichis-lock.html', 'Ruichis Lock - Ruichis Lab'],
    ['pages/herramientas.html', '/es/software/', 'Software - Ruichis Lab'],
    ['pages/godot-plugin.html', '/es/software/', 'Software - Ruichis Lab']
  ];
  for (const [file, target, title] of redirects) {
    writeFile(
      file,
      `<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <title>${esc(title)}</title>
  <meta name="robots" content="noindex, follow">
  <meta http-equiv="refresh" content="0;url=${target}">
  <link rel="canonical" href="${SITE}${target}">
  <script>window.location.replace('${target}');</script>
</head>
<body>
  <p>Redireccionando a <a href="${target}">${esc(title)}</a>...</p>
</body>
</html>
`
    );
  }
}

// ============================================================================
// 10. MULTILINGUAL SITEMAP.XML & LLMS.TXT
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
    '> Independent publisher and software studio focused on deep focus, large-print puzzle books, ad-free web games, offline Android games, and a bilingual 30-monograph AI Encyclopedia.',
    '',
    `Official site (English default): ${SITE}/`,
    `Spanish mirror: ${SITE}/es/`,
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
    '## Universal AI Encyclopedia (30 Bilingual Monographs)',
    `- [AI Encyclopedia Index (EN)](${SITE}/encyclopedia/) | [Indice Enciclopedia IA (ES)](${SITE}/enciclopedia/)`,
    ...IA_ARTS.map((a) => `- [${a.tituloEn}](${SITE}/encyclopedia/${a.enId}.html) | [${a.titulo}](${SITE}/enciclopedia/${a.id}.html)`),
    ''
  ];
  writeFile('llms.txt', llms.join('\n'));
}

// Execute full build
buildHome('en');
buildHome('es');
buildBooks('en');
buildBooks('es');
buildGames('en');
buildGames('es');
buildAndroidApp('en');
buildAndroidApp('es');
buildSoftware('en');
buildSoftware('es');
buildEncyclopedia('en');
buildEncyclopedia('es');
buildAboutAndContact('en');
buildAboutAndContact('es');
buildAndroidPrivacy();
buildLegacyRedirects();
buildSitemapAndLlms();

console.log(`Build complete: ${generatedCount} files written, ${sitemapEntries.length} canonical sitemap URLs.`);
