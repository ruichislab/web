// src/js/site.js
// Unified multi-page runtime for Ruichis Lab (English default + Spanish mirror, zero emojis)

(function () {
  'use strict';

  const LANG = document.documentElement.lang === 'es' ? 'es' : 'en';
  const IS_EN = LANG === 'en';
  const icon = (name, cls) =>
    window.RuichisIcons && typeof window.RuichisIcons.svg === 'function'
      ? window.RuichisIcons.svg(name, cls || 'rl-icon-sm')
      : '';

  const T = IS_EN
    ? {
        lightLabel: 'Light Mode',
        darkLabel: 'Dark Mode',
        showAltCover: 'View Alternate Cover',
        showWrapCover: 'View Full KDP Wrap Cover',
        backToMainCover: 'Back to Front Cover',
        bookmarked: 'Saved',
        saveBookmark: 'Save',
        copied: 'Link Copied',
        codeCopied: 'Copied',
        citeCopied: 'Citation Copied',
        showingArticles: (a, b) => `Showing ${a} of ${b} monographs`,
        showingBooks: (a, b) => `Showing ${a} of ${b} books`,
        sending: 'Preparing message...',
        fallbackEmail: 'Please contact us directly at contacto@ruichislab.com.'
      }
    : {
        lightLabel: 'Modo Claro',
        darkLabel: 'Modo Oscuro',
        showAltCover: 'Ver Portada Alternativa',
        showWrapCover: 'Ver Cubierta Completa KDP',
        backToMainCover: 'Volver a Portada Principal',
        bookmarked: 'Guardado',
        saveBookmark: 'Guardar',
        copied: 'Enlace Copiado',
        codeCopied: 'Copiado',
        citeCopied: 'Cita Copiada',
        showingArticles: (a, b) => `Mostrando ${a} de ${b} monografías`,
        showingBooks: (a, b) => `Mostrando ${a} de ${b} libros`,
        sending: 'Preparando mensaje...',
        fallbackEmail: 'Por favor escribe directamente a contacto@ruichislab.com.'
      };

  // --- 1. Theme Switcher (Automatic System Polarity + Manual Override) ---
  function initThemeToggle() {
    const THEME_KEY = 'ruichis_theme_pref';
    const btn = document.getElementById('theme-reader-toggle');
    const iconEl = document.getElementById('theme-toggle-icon');
    const labelEl = document.getElementById('theme-toggle-label');
    const themeColorMeta = document.querySelector('meta[name="theme-color"]');
    const mediaQuery =
      typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-color-scheme: light)') : null;

    const readSavedPref = () => {
      try {
        const val = localStorage.getItem(THEME_KEY);
        return val === 'light' || val === 'dark' ? val : null;
      } catch (e) {
        return null;
      }
    };

    const applyTheme = (isLight) => {
      document.documentElement.classList.toggle('theme-light', isLight);
      document.body.classList.toggle('theme-light', isLight);
      document.documentElement.classList.remove('theme-paper');
      document.body.classList.remove('theme-paper');
      if (themeColorMeta) {
        themeColorMeta.setAttribute('content', isLight ? '#FAFAFB' : '#09090B');
      }
      if (iconEl) iconEl.innerHTML = icon(isLight ? 'moon' : 'sun', 'rl-icon-sm');
      if (labelEl) labelEl.textContent = isLight ? T.darkLabel : T.lightLabel;
      if (btn) btn.setAttribute('aria-pressed', isLight ? 'true' : 'false');
    };

    const saved = readSavedPref();
    const initialLight = saved ? saved === 'light' : Boolean(mediaQuery && mediaQuery.matches);
    applyTheme(initialLight);

    if (btn) {
      btn.addEventListener('click', () => {
        const nextLight = !document.documentElement.classList.contains('theme-light');
        applyTheme(nextLight);
        try {
          localStorage.setItem(THEME_KEY, nextLight ? 'light' : 'dark');
        } catch (e) {}
      });
    }

    if (mediaQuery) {
      const onSystemThemeChange = (e) => {
        if (readSavedPref() === null) {
          applyTheme(Boolean(e.matches));
        }
      };
      if (typeof mediaQuery.addEventListener === 'function') {
        mediaQuery.addEventListener('change', onSystemThemeChange);
      } else if (typeof mediaQuery.addListener === 'function') {
        mediaQuery.addListener(onSystemThemeChange);
      }
    }
  }

  // --- 2. Language Switcher Preference Persistence ---
  function initLangSwitcher() {
    document.querySelectorAll('[data-set-lang]').forEach((link) => {
      link.addEventListener('click', () => {
        const target = link.getAttribute('data-set-lang');
        if (target === 'en' || target === 'es') {
          try {
            localStorage.setItem('ruichis_lang_pref', target);
          } catch (e) {}
        }
      });
    });
  }

  // --- 3. Mobile Navigation Drawer ---
  function closeMobileNav() {
    const drawer = document.getElementById('main-nav-drawer');
    const toggle = document.getElementById('mobile-nav-toggle');
    if (drawer) drawer.classList.remove('nav-open');
    if (toggle) toggle.setAttribute('aria-expanded', 'false');
  }

  function initMobileNav() {
    const toggle = document.getElementById('mobile-nav-toggle');
    const drawer = document.getElementById('main-nav-drawer');
    if (!toggle || !drawer) return;

    toggle.addEventListener('click', () => {
      const open = drawer.classList.toggle('nav-open');
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });

    drawer.querySelectorAll('a').forEach((a) => {
      a.addEventListener('click', closeMobileNav);
    });
  }

  // --- 4. Reading Progress & Back-to-Top ---
  function initScrollUI() {
    const bar = document.getElementById('reading-progress-bar');
    const backBtn = document.getElementById('btn-back-to-top');
    const update = () => {
      const top = window.scrollY || document.documentElement.scrollTop || 0;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      if (bar) {
        const pct = max > 0 ? Math.min(100, Math.max(0, (top / max) * 100)) : 0;
        bar.style.width = `${pct}%`;
      }
      if (backBtn) backBtn.classList.toggle('visible', top > 380);
    };
    window.addEventListener('scroll', update, { passive: true });
    update();
    if (backBtn) {
      backBtn.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
    }
  }

  // --- 5. Hero 3D Book Showcase Carousel (Home EN & ES) ---
  function initHeroShowcase() {
    const thumbsContainer = document.getElementById('showcase-thumbs-container');
    if (!thumbsContainer || !window.RUICHIS_CATALOGO || !Array.isArray(window.RUICHIS_CATALOGO.libros)) return;

    const books = window.RUICHIS_CATALOGO.libros.filter((b) => b.destacado);
    if (!books.length) return;

    const boxEl = thumbsContainer.closest('.hero-showcase-box');
    const baseBookPath = IS_EN ? '/books/' : '/libros/';
    let currentIdx = 0;
    let swapTimer = null;
    let autoTimer = null;
    let pausedByUser = false;

    const applyBook = (idx) => {
      currentIdx = (idx + books.length) % books.length;
      const book = books[currentIdx];
      const loc = book[LANG] || book.en;

      const badgeEl = document.getElementById('showcase-badge');
      const langEl = document.getElementById('showcase-lang');
      const imgEl = document.getElementById('showcase-cover-img');
      const titleEl = document.getElementById('showcase-title');
      const authorEl = document.getElementById('showcase-author');
      const descEl = document.getElementById('showcase-desc');
      const btnFicha = document.getElementById('showcase-btn-ficha');
      const btnAmazon = document.getElementById('showcase-btn-amazon');
      const coverLink = document.getElementById('showcase-cover-trigger');

      const detailHref = `${baseBookPath}${book.id}.html`;
      if (badgeEl) badgeEl.textContent = loc.badgeEspecial || loc.categoriaLabel;
      if (langEl) langEl.textContent = `${book.idiomaBadge} - KDP`;
      if (imgEl) {
        imgEl.src = book.portada;
        imgEl.alt = `${loc.titulo} cover`;
        const pic = imgEl.closest('picture');
        const srcEl = pic ? pic.querySelector('source[type="image/webp"]') : null;
        if (srcEl) {
          const thumbEl = thumbsContainer.querySelector(`.showcase-thumb[data-showcase-idx="${currentIdx}"]`);
          const webpSrc = thumbEl ? thumbEl.getAttribute('data-webp') : '';
          if (webpSrc) {
            srcEl.setAttribute('srcset', webpSrc);
          } else {
            srcEl.removeAttribute('srcset');
          }
        }
      }
      if (titleEl) titleEl.textContent = loc.titulo;
      if (authorEl) authorEl.textContent = `${loc.autor} - ${loc.categoriaLabel}`;
      if (descEl) descEl.textContent = loc.descripcionCorta;
      if (btnFicha) btnFicha.setAttribute('href', detailHref);
      if (coverLink) coverLink.setAttribute('href', detailHref);
      if (btnAmazon) btnAmazon.setAttribute('href', book.amazonUrl);

      thumbsContainer.querySelectorAll('.showcase-thumb').forEach((t, i) => {
        t.classList.toggle('active', i === currentIdx);
      });
    };

    const update = (idx, animate = true) => {
      if (!animate || !boxEl) {
        applyBook(idx);
        return;
      }
      if (swapTimer) clearTimeout(swapTimer);
      boxEl.classList.add('is-swapping');
      swapTimer = setTimeout(() => {
        applyBook(idx);
        boxEl.classList.remove('is-swapping');
      }, 150);
    };

    const stopAuto = () => {
      pausedByUser = true;
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
      }
    };

    thumbsContainer.querySelectorAll('.showcase-thumb').forEach((btn) => {
      btn.addEventListener('click', () => {
        stopAuto();
        update(parseInt(btn.getAttribute('data-showcase-idx'), 10) || 0, true);
      });
    });

    const prevBtn = document.getElementById('showcase-prev-btn');
    const nextBtn = document.getElementById('showcase-next-btn');
    if (prevBtn) prevBtn.addEventListener('click', () => { stopAuto(); update(currentIdx - 1, true); });
    if (nextBtn) nextBtn.addEventListener('click', () => { stopAuto(); update(currentIdx + 1, true); });

    if (boxEl) {
      boxEl.addEventListener('mouseenter', stopAuto, { once: true });
      boxEl.addEventListener('focusin', stopAuto, { once: true });
    }

    update(0, false);

    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      autoTimer = setInterval(() => {
        if (!pausedByUser && !document.hidden) {
          update(currentIdx + 1, true);
        }
      }, 9000);
    }
  }

  // --- 6. Books Catalog Filter & Search (progressive enhancement over static HTML cards) ---
  function initCatalogFilter() {
    const grid = document.getElementById('catalog-books-grid');
    if (!grid) return;

    const cards = Array.from(grid.querySelectorAll('.book-card'));
    const pills = Array.from(document.querySelectorAll('#catalog-filter-pills .filter-pill'));
    const searchInput = document.getElementById('catalog-search-input');
    const countEl = document.getElementById('catalog-results-count');
    const emptyEl = document.getElementById('catalog-empty-state');
    const resetBtn = document.getElementById('btn-reset-catalog-filter');

    let activeFilter = 'todos';
    let query = '';

    const apply = () => {
      let visible = 0;
      cards.forEach((card) => {
        const cat = card.getAttribute('data-category') || '';
        const text = (card.getAttribute('data-search') || card.textContent || '').toLowerCase();
        const show = (activeFilter === 'todos' || cat === activeFilter) && (!query || text.includes(query));
        card.hidden = !show;
        if (show) visible++;
      });
      if (countEl) countEl.textContent = T.showingBooks(visible, cards.length);
      if (emptyEl) emptyEl.hidden = visible > 0;
    };

    pills.forEach((btn) => {
      btn.addEventListener('click', () => {
        activeFilter = btn.getAttribute('data-filter') || 'todos';
        pills.forEach((p) => p.classList.toggle('active', p === btn));
        apply();
      });
    });

    if (searchInput) {
      searchInput.addEventListener('input', (e) => {
        query = e.target.value.trim().toLowerCase();
        apply();
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        activeFilter = 'todos';
        query = '';
        if (searchInput) searchInput.value = '';
        pills.forEach((p) => p.classList.toggle('active', p.getAttribute('data-filter') === 'todos'));
        apply();
      });
    }

    apply();
  }

  // --- 7. Book Detail Alt/Wrap Cover Toggle ---
  function initBookCoverToggle() {
    const btn = document.getElementById('btn-toggle-wrap-cover');
    const img = document.getElementById('book-detail-cover-img');
    if (!btn || !img) return;

    const mainSrc = btn.getAttribute('data-main-src');
    const altSrc = btn.getAttribute('data-alt-src');
    const mainWebp = btn.getAttribute('data-main-webp') || '';
    const altWebp = btn.getAttribute('data-alt-webp') || '';
    const altLabel = btn.getAttribute('data-alt-label') || T.showAltCover;
    let showingAlt = false;

    btn.addEventListener('click', () => {
      showingAlt = !showingAlt;
      img.src = showingAlt ? altSrc : mainSrc;
      const pic = img.closest('picture');
      const srcEl = pic ? pic.querySelector('source[type="image/webp"]') : null;
      if (srcEl) {
        const nextWebp = showingAlt ? altWebp : mainWebp;
        if (nextWebp) srcEl.setAttribute('srcset', nextWebp);
        else srcEl.removeAttribute('srcset');
      }
      btn.innerHTML = `${icon('book', 'rl-icon-sm')} ${showingAlt ? T.backToMainCover : altLabel}`;
    });
  }

  // --- 8. AI Encyclopedia Index Filter (over static HTML cards) ---
  function initEncyclopediaIndex() {
    const grid = document.getElementById('ia-articles-grid');
    if (!grid) return;

    const BOOKMARKS_KEY = 'ruichis_ia_bookmarks_v1';
    const loadBookmarks = () => {
      try {
        const arr = JSON.parse(localStorage.getItem(BOOKMARKS_KEY) || '[]');
        return Array.isArray(arr) ? arr : [];
      } catch (e) {
        return [];
      }
    };

    const cards = Array.from(grid.querySelectorAll('.ia-article-card'));
    const catBtns = Array.from(document.querySelectorAll('#ia-category-pills [data-ia-cat]'));
    const levelBtns = Array.from(document.querySelectorAll('[data-ia-level]'));
    const searchInput = document.getElementById('ia-search');
    const bookmarksBtn = document.getElementById('btn-ia-bookmarks');
    const bookmarksCount = document.getElementById('ia-bookmarks-count');
    const randomBtn = document.getElementById('btn-ia-random');
    const countEl = document.getElementById('ia-results-count');
    const emptyEl = document.getElementById('ia-empty-state');
    const resetBtn = document.getElementById('btn-ia-reset-filters');

    let activeCat = 'todos';
    let activeLevel = 'todos';
    let onlySaved = false;
    let query = '';
    try {
      const qParam = new URLSearchParams(window.location.search).get('q');
      if (qParam && qParam.trim()) {
        query = qParam.trim().toLowerCase();
        if (searchInput) searchInput.value = qParam.trim();
      }
    } catch (e) {}

    const updateBookmarkCount = () => {
      const saved = loadBookmarks();
      if (bookmarksCount) bookmarksCount.textContent = String(saved.length);
      cards.forEach((card) => {
        const id = card.getAttribute('data-article-id');
        card.classList.toggle('is-bookmarked', saved.includes(id));
      });
      return saved;
    };

    const apply = () => {
      const saved = updateBookmarkCount();
      let visible = 0;
      cards.forEach((card) => {
        const cat = card.getAttribute('data-cat') || '';
        const level = card.getAttribute('data-level') || '';
        const id = card.getAttribute('data-article-id') || '';
        const text = (card.getAttribute('data-search') || card.textContent || '').toLowerCase();

        const show =
          (activeCat === 'todos' || cat === activeCat) &&
          (activeLevel === 'todos' || level === activeLevel) &&
          (!onlySaved || saved.includes(id)) &&
          (!query || text.includes(query));

        card.hidden = !show;
        if (show) visible++;
      });
      if (countEl) countEl.textContent = T.showingArticles(visible, cards.length);
      if (emptyEl) emptyEl.hidden = visible > 0;
    };

    catBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        activeCat = btn.getAttribute('data-ia-cat') || 'todos';
        catBtns.forEach((b) => b.classList.toggle('active', b === btn));
        apply();
      });
    });

    levelBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        activeLevel = btn.getAttribute('data-ia-level') || 'todos';
        levelBtns.forEach((b) => b.classList.toggle('active', b === btn));
        apply();
      });
    });

    if (searchInput) {
      searchInput.addEventListener('input', (e) => {
        query = e.target.value.trim().toLowerCase();
        apply();
      });
    }

    if (bookmarksBtn) {
      bookmarksBtn.addEventListener('click', () => {
        onlySaved = !onlySaved;
        bookmarksBtn.classList.toggle('active', onlySaved);
        bookmarksBtn.setAttribute('aria-pressed', onlySaved ? 'true' : 'false');
        apply();
      });
    }

    if (randomBtn && cards.length) {
      randomBtn.addEventListener('click', () => {
        const pick = cards[Math.floor(Math.random() * cards.length)];
        const href = pick.getAttribute('href');
        if (href) window.location.href = href;
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        activeCat = 'todos';
        activeLevel = 'todos';
        onlySaved = false;
        query = '';
        if (searchInput) searchInput.value = '';
        if (bookmarksBtn) {
          bookmarksBtn.classList.remove('active');
          bookmarksBtn.setAttribute('aria-pressed', 'false');
        }
        catBtns.forEach((b) => b.classList.toggle('active', b.getAttribute('data-ia-cat') === 'todos'));
        levelBtns.forEach((b) => b.classList.toggle('active', b.getAttribute('data-ia-level') === 'todos'));
        apply();
      });
    }

    apply();
  }

  // --- 9. Monograph Reader Enhancements (Bookmarks, Copy URL, Copy Code, Active TOC) ---
  function initMonographReader() {
    const article = document.getElementById('ia-static-article');
    if (!article) return;

    const BOOKMARKS_KEY = 'ruichis_ia_bookmarks_v1';
    const articleId = article.getAttribute('data-article-id') || '';
    const bookmarkBtn = document.getElementById('btn-ia-toggle-bookmark');
    const shareBtn = document.getElementById('btn-ia-share-article');

    const getSaved = () => {
      try {
        const arr = JSON.parse(localStorage.getItem(BOOKMARKS_KEY) || '[]');
        return Array.isArray(arr) ? arr : [];
      } catch (e) {
        return [];
      }
    };

    const syncBookmarkBtn = () => {
      if (!bookmarkBtn || !articleId) return;
      const saved = getSaved().includes(articleId);
      bookmarkBtn.classList.toggle('active', saved);
      bookmarkBtn.innerHTML = `${icon('bookmark', 'rl-icon-sm')} ${saved ? T.bookmarked : T.saveBookmark}`;
    };

    if (bookmarkBtn && articleId) {
      syncBookmarkBtn();
      bookmarkBtn.addEventListener('click', () => {
        const list = getSaved();
        const idx = list.indexOf(articleId);
        if (idx >= 0) list.splice(idx, 1);
        else list.push(articleId);
        try {
          localStorage.setItem(BOOKMARKS_KEY, JSON.stringify(list));
        } catch (e) {}
        syncBookmarkBtn();
      });
    }

    const fallbackTextareaCopy = (text) =>
      new Promise((resolve, reject) => {
        try {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.setAttribute('readonly', '');
          ta.style.position = 'fixed';
          ta.style.top = '0';
          ta.style.left = '-9999px';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.focus();
          ta.select();
          const ok = document.execCommand('copy');
          document.body.removeChild(ta);
          if (ok) resolve();
          else reject(new Error('copy failed'));
        } catch (err) {
          reject(err);
        }
      });

    const copyTextWithFallback = (text) => {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        return navigator.clipboard.writeText(text).catch(() => fallbackTextareaCopy(text));
      }
      return fallbackTextareaCopy(text);
    };

    if (shareBtn) {
      shareBtn.addEventListener('click', () => {
        const canonical = document.querySelector('link[rel="canonical"]');
        const url = canonical ? canonical.getAttribute('href') : window.location.href;
        copyTextWithFallback(url)
          .then(() => {
            const orig = shareBtn.innerHTML;
            shareBtn.innerHTML = `${icon('check', 'rl-icon-sm')} ${T.copied}`;
            setTimeout(() => {
              shareBtn.innerHTML = orig;
            }, 2000);
          })
          .catch(() => {});
      });
    }

    // Copy code buttons
    article.querySelectorAll('.btn-ia-copy-code').forEach((btn) => {
      btn.addEventListener('click', () => {
        const codeEl = btn.closest('.ia-code-block')?.querySelector('code');
        if (!codeEl) return;
        copyTextWithFallback(codeEl.textContent || '')
          .then(() => {
            const orig = btn.innerHTML;
            btn.innerHTML = `${icon('check', 'rl-icon-xs')} ${T.codeCopied}`;
            setTimeout(() => {
              btn.innerHTML = orig;
            }, 1800);
          })
          .catch(() => {});
      });
    });

    // Active TOC link highlighting on scroll
    const tocLinks = Array.from(document.querySelectorAll('#ia-reader-toc a'));
    const headings = tocLinks
      .map((a) => document.getElementById((a.getAttribute('href') || '').slice(1)))
      .filter(Boolean);

    if (tocLinks.length && headings.length && 'IntersectionObserver' in window) {
      const obs = new IntersectionObserver(
        (entries) => {
          const visible = entries.filter((e) => e.isIntersecting);
          if (!visible.length) return;
          const id = visible[0].target.id;
          tocLinks.forEach((a) => {
            a.classList.toggle('active', a.getAttribute('href') === `#${id}`);
          });
        },
        { rootMargin: '-20% 0px -65% 0px', threshold: 0 }
      );
      headings.forEach((h) => obs.observe(h));
    }

    // Cite This Monograph widget (#ia-cite-box: BibTeX / APA tabs + copy button)
    const citeBox = document.getElementById('ia-cite-box');
    if (citeBox) {
      const citeTabs = Array.from(citeBox.querySelectorAll('[data-cite-tab]'));
      const citePanels = Array.from(citeBox.querySelectorAll('[data-cite-panel]'));
      const singleOutput = citeBox.querySelector('[data-cite-output], pre code, pre');
      const copyCiteBtn = document.getElementById('btn-copy-citation') || citeBox.querySelector('[data-copy-citation]');

      const activateCiteTab = (format) => {
        if (!format) return;
        citeTabs.forEach((tab) => {
          const isMatch = tab.getAttribute('data-cite-tab') === format;
          tab.classList.toggle('active', isMatch);
          tab.setAttribute('aria-selected', isMatch ? 'true' : 'false');
        });
        if (citePanels.length) {
          citePanels.forEach((panel) => {
            const isMatch = panel.getAttribute('data-cite-panel') === format;
            panel.hidden = !isMatch;
            panel.classList.toggle('active', isMatch);
          });
        } else if (singleOutput) {
          const activeTab = citeTabs.find((t) => t.getAttribute('data-cite-tab') === format);
          const nextText =
            (activeTab && activeTab.getAttribute('data-cite-text')) ||
            citeBox.getAttribute(`data-cite-${format}`) ||
            citeBox.getAttribute(`data-${format}`) ||
            '';
          if (nextText) singleOutput.textContent = nextText;
        }
      };

      citeTabs.forEach((tab) => {
        tab.addEventListener('click', () => {
          activateCiteTab(tab.getAttribute('data-cite-tab'));
        });
      });

      const getCurrentCitationText = () => {
        if (citePanels.length) {
          const visiblePanel =
            citePanels.find((p) => !p.hidden) ||
            citePanels.find((p) => p.classList.contains('active')) ||
            citePanels[0];
          const codeNode = visiblePanel ? visiblePanel.querySelector('code, pre') || visiblePanel : null;
          return codeNode ? (codeNode.textContent || '').trim() : '';
        }
        return singleOutput ? (singleOutput.textContent || '').trim() : '';
      };

      if (copyCiteBtn) {
        let citeCopyTimer = null;
        const origCiteHtml = copyCiteBtn.innerHTML;
        copyCiteBtn.addEventListener('click', () => {
          const text = getCurrentCitationText();
          if (!text) return;
          copyTextWithFallback(text)
            .then(() => {
              if (citeCopyTimer) clearTimeout(citeCopyTimer);
              copyCiteBtn.classList.add('copied');
              copyCiteBtn.innerHTML = `${icon('check', 'rl-icon-xs')} ${T.citeCopied}`;
              citeCopyTimer = setTimeout(() => {
                copyCiteBtn.classList.remove('copied');
                copyCiteBtn.innerHTML = origCiteHtml;
              }, 1800);
            })
            .catch(() => {});
        });
      }
    }
  }

  // --- 10. Screenshot Lightbox (Android App Page) ---
  let closeLightboxRef = null;
  function initLightbox() {
    const triggers = document.querySelectorAll('[data-lightbox-src]');
    const modal = document.getElementById('rl-lightbox-modal');
    const imgEl = document.getElementById('rl-lightbox-img');
    const capEl = document.getElementById('rl-lightbox-caption');
    const closeBtn = document.getElementById('rl-lightbox-close');
    if (!triggers.length || !modal || !imgEl) return;

    const close = () => {
      modal.classList.remove('open');
      modal.setAttribute('aria-hidden', 'true');
      document.body.style.overflow = '';
    };
    closeLightboxRef = close;

    triggers.forEach((btn) => {
      btn.addEventListener('click', () => {
        imgEl.src = btn.getAttribute('data-lightbox-src') || '';
        imgEl.alt = btn.getAttribute('data-lightbox-alt') || '';
        if (capEl) capEl.textContent = btn.getAttribute('data-lightbox-caption') || '';
        modal.classList.add('open');
        modal.setAttribute('aria-hidden', 'false');
        document.body.style.overflow = 'hidden';
      });
    });

    if (closeBtn) closeBtn.addEventListener('click', close);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) close();
    });
  }

  // --- 11. Contact Form ---
  function initContactForm() {
    const form = document.getElementById('rl-contact-form');
    const statusBox = document.getElementById('rl-contact-status');
    if (!form) return;

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const submitBtn = form.querySelector('button[type="submit"]');
      const origHtml = submitBtn ? submitBtn.innerHTML : '';
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = T.sending;
      }

      const fd = new FormData(form);
      const params = {
        nombre: fd.get('nombre'),
        email: fd.get('email'),
        tipo: fd.get('tipo'),
        mensaje: fd.get('mensaje')
      };

      try {
        const svc = typeof window.EmailService === 'function' ? new window.EmailService(LANG) : null;
        const res = svc ? await svc.sendEmail(params) : { success: false, message: T.fallbackEmail };
        if (statusBox) {
          statusBox.hidden = false;
          statusBox.className = `contact-status-banner ${res.success ? 'success' : 'error'}`;
          statusBox.textContent = res.message;
        }
        if (res.success) form.reset();
      } catch (err) {
        if (statusBox) {
          statusBox.hidden = false;
          statusBox.className = 'contact-status-banner error';
          statusBox.textContent = T.fallbackEmail;
        }
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.innerHTML = origHtml;
        }
      }
    });
  }

  // --- 12. Mental Gym Auto-Init ---
  function initMentalGym() {
    const appEl = document.getElementById('gimnasio-mental-app');
    if (!appEl || typeof window.GimnasioMental !== 'function') return;
    window.gimnasioInstance = new window.GimnasioMental();
    window.gimnasioInstance.init();
  }

  // --- 13. PWA / Service Worker ---
  function initPWA() {
    const isStandalone =
      window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
    if (isStandalone) document.body.classList.add('pwa-standalone');

    window.__deferredPwaPrompt = null;
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      window.__deferredPwaPrompt = e;
      const btn = document.getElementById('btn-install-pwa');
      if (btn) btn.hidden = false;
    });
    window.addEventListener('appinstalled', () => {
      window.__deferredPwaPrompt = null;
      const btn = document.getElementById('btn-install-pwa');
      if (btn) btn.hidden = true;
    });

    if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
      window.addEventListener('load', () => {
        navigator.serviceWorker.register('/sw.js', { updateViaCache: 'none' })
          .then((reg) => { reg.update().catch(() => {}); })
          .catch(() => {});
      });
    }
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeMobileNav();
      if (closeLightboxRef) closeLightboxRef();
    }
  });

  document.addEventListener('DOMContentLoaded', () => {
    initThemeToggle();
    initLangSwitcher();
    initMobileNav();
    initScrollUI();
    initHeroShowcase();
    initCatalogFilter();
    initBookCoverToggle();
    initEncyclopediaIndex();
    initMonographReader();
    initLightbox();
    initContactForm();
    initMentalGym();
  });

  initPWA();
})();
