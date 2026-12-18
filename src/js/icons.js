// src/js/icons.js
// Bespoke editorial geometric stroke SVG icon library for Ruichis Lab (UMD: Browser + Node.js)
// Zero emojis — crisp 24x24 vector marks styled via currentColor.

(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
  if (typeof root !== 'undefined') {
    root.RuichisIcons = api;
  }
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';

  const RL_ICONS = {
    // Brand & Store Marks
    'amazon': '<path d="M4 17.5c4.6 3.1 10.6 3.1 15.2 0"/><path d="M17.5 16l2.5 1.1-.8 2.6"/><path d="M9.5 11.2c0-1.9 1.4-3.2 3.2-3.2 1.6 0 2.8 1 2.8 2.8V15"/><path d="M15.5 12c-1.8-.1-4.8.2-4.8 2 0 1 .9 1.6 2 1.6 1.5 0 2.8-.9 2.8-2.3"/>',
    'google-play': '<path d="M5 3.6v16.8a1 1 0 0 0 1.5.86l13.2-8.4a1 1 0 0 0 0-1.72L6.5 2.74A1 1 0 0 0 5 3.6Z"/><path d="M5.4 3.4l9.8 11.9"/><path d="M5.4 20.6l9.8-11.9"/>',
    'microsoft': '<rect x="3.5" y="3.5" width="7.5" height="7.5" rx="1"/><rect x="13" y="3.5" width="7.5" height="7.5" rx="1"/><rect x="3.5" y="13" width="7.5" height="7.5" rx="1"/><rect x="13" y="13" width="7.5" height="7.5" rx="1"/>',
    'github': '<path d="M9 19c-4.5 1.4-4.5-2.3-6-2.8"/><path d="M15 21v-3.3a3 3 0 0 0-.8-2.3c2.8-.3 5.8-1.4 5.8-6.2a4.8 4.8 0 0 0-1.3-3.3 4.5 4.5 0 0 0-.1-3.3s-1.1-.3-3.5 1.3a12 12 0 0 0-6.2 0C6.5 2.3 5.4 2.6 5.4 2.6a4.5 4.5 0 0 0-.1 3.3A4.8 4.8 0 0 0 4 9.2c0 4.8 3 5.9 5.8 6.2a3 3 0 0 0-.8 2.3V21"/>',
    'android': '<path d="M6.5 11.5h11v6.2a2.3 2.3 0 0 1-2.3 2.3H8.8a2.3 2.3 0 0 1-2.3-2.3v-6.2Z"/><path d="M7.5 11.5a4.5 4.5 0 0 1 9 0"/><path d="M9.4 6.6L8 4.5"/><path d="M14.6 6.6L16 4.5"/><path d="M3.8 12.2v4.5"/><path d="M20.2 12.2v4.5"/>',

    // Editorial & Books
    'book': '<path d="M4.5 19.5A2.5 2.5 0 0 1 7 17h12.5"/><path d="M7 2.5h12.5v19H7a2.5 2.5 0 0 1-2.5-2.5V5A2.5 2.5 0 0 1 7 2.5Z"/>',
    'books': '<path d="M4 5.5v13"/><path d="M8 4v16"/><path d="M12 6.5l3.5 13"/><rect x="15.5" y="4.5" width="4.5" height="15" rx="0.8"/>',
    'bookmark': '<path d="M6.5 4.5A2 2 0 0 1 8.5 2.5h7a2 2 0 0 1 2 2v17l-5.5-3.8-5.5 3.8v-17Z"/>',
    'file-text': '<path d="M14 2.5H6.5a2 2 0 0 0-2 2v15a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V8l-5.5-5.5Z"/><path d="M14 2.5V8h5.5"/><path d="M8.5 13h7"/><path d="M8.5 17h5"/>',
    'layers': '<path d="M12 3L3 7.8l9 4.7 9-4.7L12 3Z"/><path d="M3 12.2l9 4.7 9-4.7"/><path d="M3 16.6l9 4.7 9-4.7"/>',
    'feather': '<path d="M20.2 4.3a5.2 5.2 0 0 0-7.4 0L5.5 11.6V18.5h6.9l7.8-7.8a4.5 4.5 0 0 0 0-6.4Z"/><path d="M16 8L3.5 20.5"/><path d="M17.5 14.5H9.5"/>',

    // Games & Logic
    'grid-sudoku': '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18"/><path d="M15 3v18"/><path d="M3 9h18"/><path d="M3 15h18"/>',
    'search-grid': '<rect x="3.5" y="3.5" width="13" height="13" rx="2"/><path d="M8 3.5v13"/><path d="M12 3.5v13"/><path d="M3.5 8h13"/><path d="M3.5 12h13"/><path d="M15.2 15.2L20.5 20.5"/>',
    'chess-knight': '<path d="M6.5 20h11"/><path d="M8 20l1.1-4.8c-1.8-.9-2.8-2.6-2.5-4.7L8 6l1.7-2L12 5l4 1.5c1.6.7 2.4 2 2.4 3.8 0 1.4-.6 2.5-1.4 3.4L16 20"/><path d="M10.5 8.5h.01"/><path d="M11 11.5L15 10"/>',
    'checkers': '<ellipse cx="12" cy="9" rx="7.5" ry="3.2"/><path d="M4.5 9v3.2c0 1.8 3.4 3.3 7.5 3.3s7.5-1.5 7.5-3.3V9"/><path d="M4.5 12.2v3.3c0 1.8 3.4 3.3 7.5 3.3s7.5-1.5 7.5-3.3v-3.3"/>',
    'trophy': '<path d="M8 4h8v5a4 4 0 0 1-8 0V4Z"/><path d="M8 6H5.5a2 2 0 0 0 0 4H8"/><path d="M16 6h2.5a2 2 0 0 1 0 4H16"/><path d="M12 13v5"/><path d="M8.5 20.5h7"/><path d="M10 18h4"/>',
    'flame': '<path d="M12 3c1.6 3 4.8 4.8 4.8 9a4.8 4.8 0 0 1-9.6 0c0-1.9.8-3.5 1.8-4.8.2 1.2.9 2.2 2 2.5-.2-2.6.1-4.6 1-6.7Z"/>',
    'bar-chart': '<path d="M4 20h16"/><rect x="6" y="12" width="3" height="6" rx="0.5"/><rect x="10.5" y="7" width="3" height="11" rx="0.5"/><rect x="15" y="10" width="3" height="8" rx="0.5"/>',
    'heart': '<path d="M12 20s-7.5-4.8-7.5-10.2A4.3 4.3 0 0 1 12 6.8a4.3 4.3 0 0 1 7.5 3C19.5 15.2 12 20 12 20Z"/>',
    'sparkles': '<path d="M12 3l1.6 5.2L19 10l-5.4 1.8L12 17l-1.6-5.2L5 10l5.4-1.8L12 3Z"/><path d="M19 15l.7 2.2L22 18l-2.3.8L19 21l-.7-2.2L16 18l2.3-.8L19 15Z"/>',
    'bolt': '<path d="M13 2.5L4.8 13.2h6L10.8 21.5 19.2 10.8h-6L13 2.5Z"/>',
    'pencil': '<path d="M16.5 4.2a2.1 2.1 0 0 1 3 3L8.3 18.4l-4.1 1 1-4.1L16.5 4.2Z"/><path d="M14.5 6.2l3.3 3.3"/>',
    'lightbulb': '<path d="M9.5 18h5"/><path d="M10.5 21h3"/><path d="M12 3a6.5 6.5 0 0 0-3.9 11.7c.7.6 1.2 1.3 1.4 2.3h5c.2-1 .7-1.7 1.4-2.3A6.5 6.5 0 0 0 12 3Z"/>',
    'undo': '<path d="M4.5 8.5H14a5.5 5.5 0 0 1 0 11h-3"/><path d="M8.5 4.5L4.5 8.5l4 4"/>',
    'eraser': '<path d="M7.2 19.5h11.3"/><path d="M14.5 4.5l5 5-8.8 8.8a1.6 1.6 0 0 1-1.1.5H6.2l-2.5-2.5a1.6 1.6 0 0 1 0-2.3L14.5 4.5Z"/>',
    'pause': '<rect x="6.5" y="4.5" width="4" height="15" rx="1"/><rect x="13.5" y="4.5" width="4" height="15" rx="1"/>',
    'play': '<path d="M7 4.8l12 7.2-12 7.2V4.8Z"/>',
    'refresh': '<path d="M20 12a8 8 0 1 1-2.3-5.7"/><path d="M20 4.5v4.8h-4.8"/>',
    'printer': '<path d="M7 9V3.5h10V9"/><rect x="3.5" y="9" width="17" height="7.5" rx="1.8"/><rect x="7" y="14" width="10" height="6.5" rx="0.8"/>',
    'maximize': '<path d="M4.5 9.5v-5h5"/><path d="M14.5 4.5h5v5"/><path d="M19.5 14.5v5h-5"/><path d="M9.5 19.5h-5v-5"/>',
    'minimize': '<path d="M9.5 4.5v5h-5"/><path d="M19.5 9.5h-5v-5"/><path d="M14.5 19.5v-5h5"/><path d="M4.5 14.5h5v5"/>',
    'volume-on': '<path d="M4.5 9.5h4l5-4v13l-5-4h-4v-5Z"/><path d="M16.5 9a4.2 4.2 0 0 1 0 6"/><path d="M18.8 6.8a7.4 7.4 0 0 1 0 10.4"/>',
    'volume-off': '<path d="M4.5 9.5h4l5-4v13l-5-4h-4v-5Z"/><path d="M16.5 9.5l4.5 5"/><path d="M21 9.5l-4.5 5"/>',
    'check': '<path d="M5 12.5l4.5 4.5L19.5 7"/>',
    'check-circle': '<circle cx="12" cy="12" r="9"/><path d="M8.3 12.4l2.5 2.5 5-5"/>',
    'x': '<path d="M6 6l12 12"/><path d="M18 6L6 18"/>',
    'copy': '<rect x="9" y="9" width="11" height="11" rx="1.8"/><path d="M5 15H4.8A1.8 1.8 0 0 1 3 13.2V4.8A1.8 1.8 0 0 1 4.8 3h8.4A1.8 1.8 0 0 1 15 4.8V5"/>',
    'shuffle': '<path d="M16.5 4.5h3v3"/><path d="M4 19.5l5.5-5.5"/><path d="M19.5 4.5l-6 6"/><path d="M16.5 19.5h3v-3"/><path d="M4 4.5l15.5 15"/>',
    'target': '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1"/>',

    // Security & Tech
    'shield-lock': '<path d="M12 2.8l7.5 3.1v5.8c0 4.6-3.2 8.2-7.5 9.5-4.3-1.3-7.5-4.9-7.5-9.5V5.9L12 2.8Z"/><rect x="9.5" y="11" width="5" height="4" rx="0.8"/><path d="M10.5 11V9.5a1.5 1.5 0 0 1 3 0V11"/>',
    'lock': '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8.2 10.5V7.8a3.8 3.8 0 0 1 7.6 0v2.7"/>',
    'key': '<circle cx="8" cy="14" r="4"/><path d="M10.9 11.1L19.5 2.5"/><path d="M16.5 5.5l2.5 2.5"/><path d="M14 8l2 2"/>',
    'folder': '<path d="M3.5 6.8A1.8 1.8 0 0 1 5.3 5h4.2l2 2.2h7.2A1.8 1.8 0 0 1 20.5 9v8.5a1.8 1.8 0 0 1-1.8 1.8H5.3a1.8 1.8 0 0 1-1.8-1.8V6.8Z"/>',
    'cpu': '<rect x="6.5" y="6.5" width="11" height="11" rx="1.8"/><rect x="9.8" y="9.8" width="4.4" height="4.4" rx="0.6"/><path d="M9.5 3.5v3M14.5 3.5v3M9.5 17.5v3M14.5 17.5v3M3.5 9.5h3M3.5 14.5h3M17.5 9.5h3M17.5 14.5h3"/>',
    'brain': '<path d="M9.5 4.2a3 3 0 0 0-3 3c0 .3 0 .6.1.9A3.2 3.2 0 0 0 5 13.7 3.4 3.4 0 0 0 7.6 19a2.8 2.8 0 0 0 4.4-2.3V5.8a2.5 2.5 0 0 0-2.5-1.6Z"/><path d="M14.5 4.2a3 3 0 0 1 3 3c0 .3 0 .6-.1.9A3.2 3.2 0 0 1 19 13.7a3.4 3.4 0 0 1-2.6 5.3 2.8 2.8 0 0 1-4.4-2.3V5.8a2.5 2.5 0 0 1 2.5-1.6Z"/>',
    'code': '<path d="M8.5 8l-4 4 4 4"/><path d="M15.5 8l4 4-4 4"/><path d="M13.3 5.5l-2.6 13"/>',
    'database': '<ellipse cx="12" cy="6" rx="7" ry="2.8"/><path d="M5 6v6c0 1.6 3.1 2.8 7 2.8s7-1.2 7-2.8V6"/><path d="M5 12v6c0 1.6 3.1 2.8 7 2.8s7-1.2 7-2.8v-6"/>',
    'eye': '<path d="M2.5 12s3.5-6.5 9.5-6.5 9.5 6.5 9.5 6.5-3.5 6.5-9.5 6.5S2.5 12 2.5 12Z"/><circle cx="12" cy="12" r="2.8"/>',
    'mic': '<rect x="9" y="3.5" width="6" height="10" rx="3"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0"/><path d="M12 18v3"/><path d="M9 21h6"/>',
    'film': '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><path d="M8 4.5v15"/><path d="M16 4.5v15"/><path d="M3.5 9.5H8"/><path d="M3.5 14.5H8"/><path d="M16 9.5h4.5"/><path d="M16 14.5h4.5"/>',
    'scale': '<path d="M12 3.5v17"/><path d="M6.5 20.5h11"/><path d="M4.5 7.5h15"/><path d="M6 7.5l-2.5 6h5L6 7.5Z"/><path d="M18 7.5l-2.5 6h5L18 7.5Z"/>',
    'activity': '<path d="M3 12h3.5l2.4-6.5 4.2 13 2.4-6.5H21"/>',
    'graduation-cap': '<path d="M2.5 9.5L12 4.8l9.5 4.7-9.5 4.7L2.5 9.5Z"/><path d="M6.5 11.7v4.6c0 1.4 2.5 2.7 5.5 2.7s5.5-1.3 5.5-2.7v-4.6"/><path d="M20.5 10.5v5.5"/>',
    'briefcase': '<rect x="3.5" y="7" width="17" height="12.5" rx="2"/><path d="M8.5 7V5.2A1.7 1.7 0 0 1 10.2 3.5h3.6a1.7 1.7 0 0 1 1.7 1.7V7"/><path d="M3.5 12h17"/>',
    'server': '<rect x="4" y="4" width="16" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="16" height="6.5" rx="1.5"/><path d="M8 7.2h.01"/><path d="M8 16.8h.01"/>',
    'wifi-off': '<path d="M3.5 3.5l17 17"/><path d="M16.7 11.5A8 8 0 0 0 12 10c-.6 0-1.3.1-1.9.2"/><path d="M5 10.5a11.5 11.5 0 0 1 2.2-1.6"/><path d="M2 8.2a15.2 15.2 0 0 1 4.2-2.6"/><path d="M10.5 5a15.2 15.2 0 0 1 11.5 3.2"/><path d="M8.8 14.8a4.7 4.7 0 0 1 5.8-.5"/><path d="M12 18.5h.01"/>',
    'sliders': '<path d="M6 4v10M6 18v2"/><circle cx="6" cy="16" r="2"/><path d="M12 4v4M12 12v8"/><circle cx="12" cy="10" r="2"/><path d="M18 4v12M18 20v0"/><circle cx="18" cy="18" r="2"/>',
    'compass': '<circle cx="12" cy="12" r="9"/><path d="M15.8 8.2l-2.3 5.3-5.3 2.3 2.3-5.3 5.3-2.3Z"/>',

    // Navigation & UI Chrome
    'globe': '<circle cx="12" cy="12" r="9"/><path d="M3.2 12h17.6"/><path d="M12 3a13.5 13.5 0 0 1 0 18"/><path d="M12 3a13.5 13.5 0 0 0 0 18"/>',
    'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2.8v2.2M12 19v2.2M4.9 4.9l1.6 1.6M17.5 17.5l1.6 1.6M2.8 12H5M19 12h2.2M4.9 19.1l1.6-1.6M17.5 6.5l1.6-1.6"/>',
    'moon': '<path d="M20.2 14.5A8.2 8.2 0 1 1 9.5 3.8a6.6 6.6 0 0 0 10.7 10.7Z"/>',
    'mail': '<rect x="3" y="5.5" width="18" height="13" rx="2"/><path d="M3.6 6.5l8.4 6.2 8.4-6.2"/>',
    'map-pin': '<path d="M12 21s6.5-5.6 6.5-10.5a6.5 6.5 0 1 0-13 0C5.5 15.4 12 21 12 21Z"/><circle cx="12" cy="10.5" r="2.3"/>',
    'clock': '<circle cx="12" cy="12" r="9"/><path d="M12 7v5.2l3.4 2"/>',
    'external-link': '<path d="M14.5 4.5h5v5"/><path d="M10 14L19.5 4.5"/><path d="M19.5 14v3.8a1.7 1.7 0 0 1-1.7 1.7H6.2a1.7 1.7 0 0 1-1.7-1.7V6.2A1.7 1.7 0 0 1 6.2 4.5H10"/>',
    'arrow-left': '<path d="M19.5 12H4.8"/><path d="M10.5 6.2L4.8 12l5.7 5.8"/>',
    'arrow-right': '<path d="M4.5 12h14.7"/><path d="M13.5 6.2l5.7 5.8-5.7 5.8"/>',
    'arrow-up': '<path d="M12 19.5V4.8"/><path d="M6.2 10.5L12 4.8l5.8 5.7"/>',
    'chevron-left': '<path d="M15 6l-6 6 6 6"/>',
    'chevron-right': '<path d="M9 6l6 6-6 6"/>',
    'search': '<circle cx="11" cy="11" r="6.8"/><path d="M16 16l4.5 4.5"/>',
    'download': '<path d="M12 3.8v11.7"/><path d="M7.5 11L12 15.5 16.5 11"/><path d="M4.5 19.5h15"/>',
    'smartphone': '<rect x="6.5" y="2.8" width="11" height="18.4" rx="2.2"/><path d="M10.8 18h2.4"/>',
    'menu': '<path d="M4 7h16"/><path d="M4 12h16"/><path d="M4 17h16"/>',
    'calendar': '<rect x="3.5" y="5" width="17" height="15.5" rx="2"/><path d="M3.5 9.8h17"/><path d="M8 3.2v3.6"/><path d="M16 3.2v3.6"/>',
    'share': '<circle cx="18" cy="5.5" r="2.5"/><circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="18.5" r="2.5"/><path d="M8.2 10.8l7.6-4.1"/><path d="M8.2 13.2l7.6 4.1"/>',
    'award': '<circle cx="12" cy="9" r="5.5"/><path d="M8.8 13.8L7.5 21l4.5-2.6 4.5 2.6-1.3-7.2"/>',
    'info': '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4.5"/><path d="M12 8.2h.01"/>'
  };

  function svg(name, className, title) {
    const body = RL_ICONS[name] || RL_ICONS['sparkles'];
    const cls = className ? `rl-icon ${className}` : 'rl-icon';
    const a11y = title ? `role="img" aria-label="${String(title).replace(/"/g, '&quot;')}"` : 'aria-hidden="true"';
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" class="${cls}" ${a11y}>${body}</svg>`;
  }

  return {
    icons: RL_ICONS,
    svg: svg
  };
});
