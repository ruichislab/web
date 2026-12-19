// src/js/consent-analytics.js
// Privacy-first Google Consent Mode v2 + Conditional Google Analytics 4 Loader for Ruichis Lab
// Zero dark patterns, zero pre-consent network requests, bilingual (EN/ES), zero Unicode emojis.

window.RUICHIS_ANALYTICS_CONFIG = {
  ga4MeasurementId: 'G-XXXXXXXXXX', // Replace with your real GA4 Measurement ID (e.g. G-ABC123DEF4)
  consentStorageKey: 'ruichis_consent_v1',
  consentVersion: '2026-12'
};

(function () {
  'use strict';

  const CONFIG = window.RUICHIS_ANALYTICS_CONFIG;
  const LANG = document.documentElement && document.documentElement.lang === 'es' ? 'es' : 'en';
  const IS_EN = LANG === 'en';

  const COPY = IS_EN
    ? {
        bannerAria: 'Cookie and privacy preferences',
        bannerEyebrow: 'PRIVACY & COOKIES',
        bannerTitle: 'Your Privacy, Your Choice',
        bannerBody:
          'Ruichis Lab runs without ads or trackers by default. Essential local storage saves your theme, language, and offline puzzle progress. With your consent, we use privacy-focused Google Analytics 4 (Consent Mode v2) to measure aggregate traffic.',
        cookiePolicyLabel: 'Cookie Policy',
        cookiePolicyHref: '/legal/cookies.html',
        privacyPolicyLabel: 'Privacy Policy',
        privacyPolicyHref: '/legal/privacy-policy.html',
        btnReject: 'Reject non-essential',
        btnCustomize: 'Customize',
        btnAccept: 'Accept all',
        modalTitle: 'Cookie & Privacy Preferences',
        modalCloseAria: 'Close privacy preferences',
        modalIntro:
          'Manage how Ruichis Lab uses local storage and optional measurement cookies. You can update or withdraw consent at any time without affecting access to books, games, or the AI Encyclopedia.',
        essentialTitle: 'Essential & Local Preferences',
        essentialBadge: 'Always Active',
        essentialDesc:
          'Strictly local browser storage (never sent to external servers) used for your Dark/Light theme, EN/ES language, Mental Gym puzzle streaks & autosaves, AI Encyclopedia bookmarks, and your consent record.',
        analyticsTitle: 'Analytics — Google Analytics 4',
        analyticsBadgeOptional: 'Optional',
        analyticsDesc:
          'Aggregated, anonymized pageviews and performance metrics via Google Analytics 4 under Google Consent Mode v2 (IP anonymization enabled; zero advertising or cross-site personalization cookies).',
        analyticsToggleAria: 'Enable optional Google Analytics 4 measurement',
        btnSave: 'Save preferences',
        btnRejectAll: 'Reject all',
        btnAcceptAll: 'Accept all'
      }
    : {
        bannerAria: 'Preferencias de cookies y privacidad',
        bannerEyebrow: 'PRIVACIDAD Y COOKIES',
        bannerTitle: 'Tu Privacidad, Tu Decisión',
        bannerBody:
          'Ruichis Lab funciona sin anuncios ni rastreadores por defecto. El almacenamiento local esencial guarda tu tema, idioma y progreso de juegos. Con tu permiso, usamos Google Analytics 4 (Consent Mode v2) para medir tráfico agregado.',
        cookiePolicyLabel: 'Política de Cookies',
        cookiePolicyHref: '/legal/politica-de-cookies.html',
        privacyPolicyLabel: 'Política de Privacidad',
        privacyPolicyHref: '/legal/politica-de-privacidad.html',
        btnReject: 'Rechazar no esenciales',
        btnCustomize: 'Personalizar',
        btnAccept: 'Aceptar todas',
        modalTitle: 'Preferencias de Cookies y Privacidad',
        modalCloseAria: 'Cerrar preferencias de privacidad',
        modalIntro:
          'Controla el almacenamiento local y las cookies opcionales de medición en Ruichis Lab. Puedes cambiar o revocar tu consentimiento en cualquier momento sin perder acceso a libros, juegos o la Enciclopedia IA.',
        essentialTitle: 'Esenciales y Preferencias Locales',
        essentialBadge: 'Siempre Activas',
        essentialDesc:
          'Almacenamiento estrictamente local en tu navegador (nunca se envía a servidores externos) para recordar tema Claro/Oscuro, idioma EN/ES, rachas y partidas del Gimnasio Mental, marcadores de la Enciclopedia IA y este registro de consentimiento.',
        analyticsTitle: 'Analítica — Google Analytics 4',
        analyticsBadgeOptional: 'Opcional',
        analyticsDesc:
          'Métricas agregadas de páginas vistas y rendimiento mediante Google Analytics 4 bajo Google Consent Mode v2 (anonimización de IP activa; cero cookies de publicidad o personalización entre sitios).',
        analyticsToggleAria: 'Activar medición opcional con Google Analytics 4',
        btnSave: 'Guardar preferencias',
        btnRejectAll: 'Rechazar no esenciales',
        btnAcceptAll: 'Aceptar todas'
      };

  const FALLBACK_SVGS = {
    'shield-lock':
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" class="rl-icon rl-icon-sm" aria-hidden="true"><path d="M12 2.8l7.5 3.1v5.8c0 4.6-3.2 8.2-7.5 9.5-4.3-1.3-7.5-4.9-7.5-9.5V5.9L12 2.8Z"/><rect x="9.5" y="11" width="5" height="4" rx="0.8"/><path d="M10.5 11V9.5a1.5 1.5 0 0 1 3 0V11"/></svg>',
    x: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" class="rl-icon rl-icon-sm" aria-hidden="true"><path d="M6 6l12 12"/><path d="M18 6L6 18"/></svg>',
    sliders:
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" class="rl-icon rl-icon-xs" aria-hidden="true"><path d="M6 4v10M6 18v2"/><circle cx="6" cy="16" r="2"/><path d="M12 4v4M12 12v8"/><circle cx="12" cy="10" r="2"/><path d="M18 4v12M18 20v0"/><circle cx="18" cy="18" r="2"/></svg>',
    check:
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" class="rl-icon rl-icon-xs" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19.5 7"/></svg>'
  };

  function icon(name, cls) {
    if (window.RuichisIcons && typeof window.RuichisIcons.svg === 'function') {
      return window.RuichisIcons.svg(name, cls || 'rl-icon-sm');
    }
    return FALLBACK_SVGS[name] || '';
  }

  // Ensure dataLayer and gtag exist; register Consent Mode v2 default-denied if not already set in <head>
  window.dataLayer = window.dataLayer || [];
  if (typeof window.gtag !== 'function') {
    window.gtag = function () {
      window.dataLayer.push(arguments);
    };
  }

  function hasDefaultConsentCommand() {
    for (let i = 0; i < window.dataLayer.length; i++) {
      const entry = window.dataLayer[i];
      if (entry && entry[0] === 'consent' && entry[1] === 'default') {
        return true;
      }
    }
    return false;
  }

  if (!hasDefaultConsentCommand()) {
    window.gtag('consent', 'default', {
      analytics_storage: 'denied',
      ad_storage: 'denied',
      ad_user_data: 'denied',
      ad_personalization: 'denied',
      functionality_storage: 'granted',
      security_storage: 'granted',
      wait_for_update: 500
    });
  }

  let ga4Injected = false;
  let previouslyGranted = false;
  let bannerEl = null;
  let modalEl = null;
  let lastFocusedEl = null;

  function isRealMeasurementId(id) {
    if (typeof id !== 'string') return false;
    const trimmed = id.trim();
    if (!trimmed || trimmed === 'G-XXXXXXXXXX' || /^G-X+$/i.test(trimmed)) return false;
    return /^G-[A-Z0-9]{6,}$/.test(trimmed);
  }

  function getConsent() {
    try {
      const raw = localStorage.getItem(CONFIG.consentStorageKey);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (
        !parsed ||
        typeof parsed !== 'object' ||
        parsed.version !== CONFIG.consentVersion ||
        typeof parsed.analytics !== 'boolean'
      ) {
        return null;
      }
      return {
        version: parsed.version,
        essential: true,
        analytics: parsed.analytics,
        updatedAt: parsed.updatedAt || null
      };
    } catch (e) {
      return null;
    }
  }

  function expireAnalyticsCookies() {
    if (typeof document === 'undefined' || !document.cookie) return;

    const cookieNames = document.cookie
      .split(';')
      .map((pair) => pair.trim().split('=')[0])
      .filter((name) => /^(_ga(_.*)?|_gid|_gat(_.*)?)$/.test(name));

    if (!cookieNames.length) return;

    const host = (window.location && window.location.hostname) || '';
    const hostParts = host.split('.').filter(Boolean);
    const domains = [''];

    if (host) {
      domains.push(host, '.' + host);
      for (let i = 1; i < hostParts.length - 1; i++) {
        const parent = hostParts.slice(i).join('.');
        if (domains.indexOf(parent) === -1) domains.push(parent);
        if (domains.indexOf('.' + parent) === -1) domains.push('.' + parent);
      }
      if (hostParts.length >= 2) {
        const rootDomain = hostParts.slice(-2).join('.');
        if (domains.indexOf(rootDomain) === -1) domains.push(rootDomain);
        if (domains.indexOf('.' + rootDomain) === -1) domains.push('.' + rootDomain);
      }
    }

    const paths = ['/'];
    const currentPath = (window.location && window.location.pathname) || '';
    if (currentPath && currentPath !== '/') {
      const dirPath = currentPath.replace(/\/[^/]*$/, '') || '/';
      if (paths.indexOf(dirPath) === -1) paths.push(dirPath);
    }

    const expiry = 'Thu, 01 Jan 1970 00:00:00 GMT';
    cookieNames.forEach((name) => {
      domains.forEach((dom) => {
        const domAttr = dom ? '; domain=' + dom : '';
        paths.forEach((p) => {
          document.cookie = name + '=; expires=' + expiry + '; Max-Age=0; path=' + p + domAttr + '; SameSite=Lax';
          document.cookie =
            name + '=; expires=' + expiry + '; Max-Age=0; path=' + p + domAttr + '; SameSite=Lax; Secure';
        });
      });
    });
  }

  function injectGA4IfAuthorized(analyticsGranted) {
    const id = CONFIG.ga4MeasurementId;
    if (!analyticsGranted || !isRealMeasurementId(id)) return;

    window['ga-disable-' + id] = false;

    if (ga4Injected || document.querySelector('script[data-ruichis-ga4="true"]')) {
      ga4Injected = true;
      return;
    }

    ga4Injected = true;
    const script = document.createElement('script');
    script.async = true;
    script.src = 'https://www.googletagmanager.com/gtag/js?id=' + encodeURIComponent(id);
    script.setAttribute('data-ruichis-ga4', 'true');
    document.head.appendChild(script);

    window.gtag('js', new Date());
    window.gtag('config', id, {
      anonymize_ip: true,
      allow_google_signals: false,
      allow_ad_personalization_signals: false,
      cookie_flags: 'SameSite=Lax;Secure'
    });
  }

  function applyConsentState(analyticsGranted, isRevocation) {
    const id = CONFIG.ga4MeasurementId;
    if (analyticsGranted) {
      previouslyGranted = true;
      window.gtag('consent', 'update', {
        analytics_storage: 'granted',
        ad_storage: 'denied',
        ad_user_data: 'denied',
        ad_personalization: 'denied'
      });
      injectGA4IfAuthorized(true);
    } else {
      window.gtag('consent', 'update', {
        analytics_storage: 'denied',
        ad_storage: 'denied',
        ad_user_data: 'denied',
        ad_personalization: 'denied'
      });
      if (isRealMeasurementId(id)) {
        window['ga-disable-' + id] = true;
      }
      if (isRevocation || previouslyGranted || ga4Injected) {
        expireAnalyticsCookies();
      }
      previouslyGranted = false;
    }
  }

  function hideBanner() {
    if (!bannerEl) return;
    bannerEl.classList.remove('is-visible');
    bannerEl.setAttribute('aria-hidden', 'true');
    bannerEl.hidden = true;
  }

  function closeModal() {
    if (!modalEl) return;
    modalEl.classList.remove('open');
    modalEl.setAttribute('aria-hidden', 'true');
    document.body.style.overflow = '';
    if (lastFocusedEl && typeof lastFocusedEl.focus === 'function') {
      try {
        lastFocusedEl.focus();
      } catch (e) {}
    }
    lastFocusedEl = null;
  }

  function saveConsent(input) {
    const analytics =
      typeof input === 'boolean'
        ? input
        : Boolean(input && typeof input === 'object' && input.analytics === true);

    const prev = getConsent();
    const wasGranted = previouslyGranted || Boolean(prev && prev.analytics === true);
    const record = {
      version: CONFIG.consentVersion,
      essential: true,
      analytics: analytics,
      updatedAt: new Date().toISOString()
    };

    try {
      localStorage.setItem(CONFIG.consentStorageKey, JSON.stringify(record));
    } catch (e) {}

    applyConsentState(analytics, wasGranted && !analytics);
    hideBanner();
    closeModal();

    const toggle = document.getElementById('rl-consent-analytics-toggle');
    if (toggle) toggle.checked = analytics;

    try {
      window.dispatchEvent(new CustomEvent('ruichis:consent-changed', { detail: record }));
    } catch (e) {}

    return record;
  }

  function ensureModal() {
    if (modalEl) return modalEl;

    const modal = document.createElement('div');
    modal.id = 'rl-cookie-modal';
    modal.className = 'rl-cookie-modal';
    modal.setAttribute('role', 'dialog');
    modal.setAttribute('aria-modal', 'true');
    modal.setAttribute('aria-labelledby', 'rl-cookie-modal-title');
    modal.setAttribute('aria-hidden', 'true');

    modal.innerHTML =
      '<div class="rl-cookie-modal-card">' +
      '  <div class="rl-cookie-modal-header">' +
      '    <h2 id="rl-cookie-modal-title">' +
      icon('shield-lock', 'rl-icon-sm') +
      ' ' +
      COPY.modalTitle +
      '</h2>' +
      '    <button type="button" class="rl-cookie-modal-close" data-cookie-modal-close aria-label="' +
      COPY.modalCloseAria +
      '">' +
      icon('x', 'rl-icon-sm') +
      '</button>' +
      '  </div>' +
      '  <div class="rl-cookie-modal-body">' +
      '    <p style="font-size:0.86rem;line-height:1.6;color:var(--text-secondary);margin:0 0 1rem;">' +
      COPY.modalIntro +
      ' <a href="' +
      COPY.cookiePolicyHref +
      '" class="rl-cookie-link">' +
      COPY.cookiePolicyLabel +
      '</a> &middot; <a href="' +
      COPY.privacyPolicyHref +
      '" class="rl-cookie-link">' +
      COPY.privacyPolicyLabel +
      '</a>.</p>' +
      '    <div class="rl-cookie-category">' +
      '      <div class="rl-cookie-category-info">' +
      '        <h3>' +
      COPY.essentialTitle +
      '</h3>' +
      '        <p>' +
      COPY.essentialDesc +
      '</p>' +
      '      </div>' +
      '      <span class="rl-cookie-badge-locked">' +
      COPY.essentialBadge +
      '</span>' +
      '    </div>' +
      '    <div class="rl-cookie-category">' +
      '      <div class="rl-cookie-category-info">' +
      '        <h3>' +
      COPY.analyticsTitle +
      '</h3>' +
      '        <p>' +
      COPY.analyticsDesc +
      '</p>' +
      '      </div>' +
      '      <label class="rl-cookie-switch" for="rl-consent-analytics-toggle">' +
      '        <input type="checkbox" id="rl-consent-analytics-toggle" aria-label="' +
      COPY.analyticsToggleAria +
      '">' +
      '        <span class="rl-cookie-slider" aria-hidden="true"></span>' +
      '      </label>' +
      '    </div>' +
      '  </div>' +
      '  <div class="rl-cookie-modal-footer rl-cookie-actions">' +
      '    <button type="button" class="rl-cookie-btn rl-cookie-btn-reject" data-cookie-action="reject">' +
      COPY.btnRejectAll +
      '</button>' +
      '    <button type="button" class="rl-cookie-btn rl-cookie-btn-save" data-cookie-action="save">' +
      COPY.btnSave +
      '</button>' +
      '    <button type="button" class="rl-cookie-btn rl-cookie-btn-accept" data-cookie-action="accept">' +
      COPY.btnAcceptAll +
      '</button>' +
      '  </div>' +
      '</div>';

    modal.addEventListener('click', (e) => {
      if (e.target === modal) {
        closeModal();
        return;
      }
      if (e.target.closest('[data-cookie-modal-close]')) {
        closeModal();
        return;
      }
      const actionBtn = e.target.closest('[data-cookie-action]');
      if (!actionBtn) return;
      const action = actionBtn.getAttribute('data-cookie-action');
      if (action === 'reject') {
        saveConsent({ analytics: false });
      } else if (action === 'accept') {
        saveConsent({ analytics: true });
      } else if (action === 'save') {
        const toggle = document.getElementById('rl-consent-analytics-toggle');
        saveConsent({ analytics: Boolean(toggle && toggle.checked) });
      }
    });

    document.body.appendChild(modal);
    modalEl = modal;
    return modalEl;
  }

  function openSettings() {
    if (!document.body) return;
    lastFocusedEl = document.activeElement || null;
    const modal = ensureModal();
    const current = getConsent();
    const toggle = document.getElementById('rl-consent-analytics-toggle');
    if (toggle) {
      toggle.checked = Boolean(current && current.analytics === true);
    }
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');
    document.body.style.overflow = 'hidden';

    const focusTarget = modal.querySelector('[data-cookie-modal-close]') || toggle;
    if (focusTarget && typeof focusTarget.focus === 'function') {
      try {
        focusTarget.focus();
      } catch (e) {}
    }
  }

  function renderBanner() {
    if (bannerEl || !document.body) return;

    const banner = document.createElement('aside');
    banner.id = 'rl-cookie-banner';
    banner.className = 'rl-cookie-banner is-visible';
    banner.setAttribute('role', 'region');
    banner.setAttribute('aria-label', COPY.bannerAria);
    banner.setAttribute('aria-live', 'polite');

    banner.innerHTML =
      '<div class="rl-cookie-banner-inner">' +
      '  <div class="rl-cookie-banner-copy">' +
      '    <div class="rl-cookie-banner-head">' +
      '      <span class="rl-cookie-icon" aria-hidden="true">' +
      icon('shield-lock', 'rl-icon-sm') +
      '</span>' +
      '      <span class="rl-cookie-eyebrow">' +
      COPY.bannerEyebrow +
      '</span>' +
      '      <strong class="rl-cookie-title">' +
      COPY.bannerTitle +
      '</strong>' +
      '    </div>' +
      '    <p class="rl-cookie-desc">' +
      COPY.bannerBody +
      ' <a href="' +
      COPY.cookiePolicyHref +
      '" class="rl-cookie-link">' +
      COPY.cookiePolicyLabel +
      '</a> &middot; <a href="' +
      COPY.privacyPolicyHref +
      '" class="rl-cookie-link">' +
      COPY.privacyPolicyLabel +
      '</a>.</p>' +
      '  </div>' +
      '  <div class="rl-cookie-actions">' +
      '    <button type="button" class="rl-cookie-btn rl-cookie-btn-reject" data-cookie-action="reject">' +
      COPY.btnReject +
      '</button>' +
      '    <button type="button" class="rl-cookie-btn rl-cookie-btn-customize" data-cookie-action="customize">' +
      COPY.btnCustomize +
      '</button>' +
      '    <button type="button" class="rl-cookie-btn rl-cookie-btn-accept" data-cookie-action="accept">' +
      COPY.btnAccept +
      '</button>' +
      '  </div>' +
      '</div>';

    banner.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-cookie-action]');
      if (!btn) return;
      const action = btn.getAttribute('data-cookie-action');
      if (action === 'reject') {
        saveConsent({ analytics: false });
      } else if (action === 'accept') {
        saveConsent({ analytics: true });
      } else if (action === 'customize') {
        openSettings();
      }
    });

    document.body.appendChild(banner);
    bannerEl = banner;
  }

  function initConsentRuntime() {
    const saved = getConsent();
    if (saved) {
      applyConsentState(saved.analytics === true, false);
    } else {
      renderBanner();
    }
  }

  // Global delegation for footer "Cookie Settings" and Cookie Policy button
  document.addEventListener('click', (e) => {
    const trigger = e.target && e.target.closest ? e.target.closest('[data-open-cookie-settings]') : null;
    if (!trigger) return;
    e.preventDefault();
    openSettings();
  });

  // Escape key closes the preferences modal
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && modalEl && modalEl.classList.contains('open')) {
      closeModal();
    }
  });

  window.RuichisConsent = {
    openSettings: openSettings,
    getConsent: getConsent,
    saveConsent: saveConsent
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initConsentRuntime);
  } else {
    initConsentRuntime();
  }
})();
