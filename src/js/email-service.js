// src/js/email-service.js
// Bilingual contact form delivery via mailto fallback and clipboard copy (zero emojis).

(function (root) {
  'use strict';

  function getLang() {
    if (typeof document !== 'undefined' && document.documentElement) {
      return document.documentElement.lang === 'es' ? 'es' : 'en';
    }
    return 'en';
  }

  class EmailService {
    constructor(lang) {
      this.lang = lang || getLang();
      this.recipient = 'contacto@ruichislab.com';
    }

    buildPayload(params) {
      const isEs = this.lang === 'es';
      const subject = `[Ruichis Lab] ${params.tipo || (isEs ? 'Consulta' : 'Inquiry')} - ${params.nombre || ''}`.trim();
      const dateStr = new Date().toLocaleString(isEs ? 'es-CO' : 'en-US');
      const body = isEs
        ? `Nombre: ${params.nombre}\nEmail: ${params.email}\nTipo de consulta: ${params.tipo}\n\nMensaje:\n${params.mensaje}\n\n---\nEnviado desde ruichislab.com/contacto/\nFecha: ${dateStr}`
        : `Name: ${params.nombre}\nEmail: ${params.email}\nTopic: ${params.tipo}\n\nMessage:\n${params.mensaje}\n\n---\nSent from ruichislab.com/contact/\nDate: ${dateStr}`;
      return { subject, body };
    }

    async sendEmail(params) {
      const isEs = this.lang === 'es';
      const { subject, body } = this.buildPayload(params);
      const mailtoLink = `mailto:${this.recipient}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
      const plainCopy = isEs
        ? `Para: ${this.recipient}\nAsunto: ${subject}\n\n${body}`
        : `To: ${this.recipient}\nSubject: ${subject}\n\n${body}`;

      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(plainCopy);
        }
      } catch (e) {
        // Ignore clipboard errors in restricted browsers
      }

      try {
        window.location.href = mailtoLink;
        return {
          success: true,
          method: 'mailto',
          message: isEs
            ? 'Se abrió tu cliente de correo con el mensaje preparado (y copiamos una copia al portapapeles). También puedes escribir directamente a contacto@ruichislab.com.'
            : 'Your email client was opened with your message ready (and a copy was saved to your clipboard). You can also email contacto@ruichislab.com directly.'
        };
      } catch (e) {
        return {
          success: false,
          method: 'manual',
          message: isEs
            ? 'Por favor envía tu mensaje directamente a contacto@ruichislab.com.'
            : 'Please send your message directly to contacto@ruichislab.com.'
        };
      }
    }
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = EmailService;
  } else {
    root.EmailService = EmailService;
  }
})(typeof window !== 'undefined' ? window : globalThis);
