// src/js/legal-pages-data.js
// Publication-grade bilingual (EN + ES) legal compliance documents for Ruichis Lab (ruichislab.com).
// CommonJS module exporting { pages } consumed by scripts/build-site.js to emit 6 canonical legal pages.
// Zero Unicode emojis.

'use strict';

const EFFECTIVE_DATE_ISO = '2026-12-18';
const EFFECTIVE_DATE_EN = 'December 18, 2026';
const EFFECTIVE_DATE_ES = '18 de diciembre de 2026';

function metaStrip(items) {
  return (
    '<div class="legal-meta-strip">' +
    items
      .map(
        (it) =>
          '<span><strong>' + it.label + ':</strong> ' + it.value + '</span>'
      )
      .join('') +
    '</div>'
  );
}

const pages = [
  // =========================================================================
  // 1. PRIVACY POLICY / POLÍTICA DE PRIVACIDAD
  // =========================================================================
  {
    id: 'privacy-policy',
    enPath: '/legal/privacy-policy.html',
    esPath: '/legal/politica-de-privacidad.html',
    lastUpdated: EFFECTIVE_DATE_ISO,
    en: {
      title: 'Privacy Policy | Ruichis Lab',
      description:
        'Official Privacy Policy of Ruichis Lab covering GDPR, CCPA/CPRA, Colombia Ley 1581, local browser storage, and opt-in Google Analytics 4 consent.',
      breadcrumbLabel: 'Privacy Policy',
      kicker: 'LEGAL & PRIVACY GOVERNANCE',
      h1: 'Privacy Policy',
      subtitle:
        'How Ruichis Lab minimizes data collection, respects browser-local storage, and honors GDPR, CCPA/CPRA, and Colombian Habeas Data rights.',
      bodyHtml: `<article class="legal-doc-shell ia-reader-article ia-markdown-body editorial-prose">
  <span class="section-kicker">LEGAL &amp; PRIVACY GOVERNANCE</span>
  <h1>Privacy Policy</h1>
  <p>This Privacy Policy explains how <strong>Ruichis Lab</strong> collects, processes, protects, and limits information when you visit <a href="https://ruichislab.com/">ruichislab.com</a> and interact with our web publications, interactive puzzles, and Free AI Courses academy. Ruichis Lab is engineered on a privacy-by-design architecture: no user accounts, no advertising networks, no behavioral tracking, and zero analytics cookies prior to explicit opt-in consent.</p>
  ${metaStrip([
    { label: 'Effective Date', value: EFFECTIVE_DATE_EN },
    { label: 'Data Controller', value: 'Ruichis Lab (Bogotá D.C., Colombia)' },
    { label: 'Frameworks', value: 'GDPR &middot; CCPA/CPRA &middot; Colombia Ley 1581' },
    { label: 'Privacy Contact', value: '<a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>' }
  ])}

  <h2>1. Identity of the Data Controller</h2>
  <p>The Data Controller responsible for personal data processed through this website is <strong>Ruichis Lab</strong>, an independent digital publishing and software studio domiciled in <strong>Bogotá D.C., Republic of Colombia</strong>. All privacy inquiries, data-subject rights requests, and legal notices may be directed to <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <h2>2. Scope of This Policy &amp; Dedicated Product Policies</h2>
  <p>This Privacy Policy applies to the public website <code>ruichislab.com</code> (including its English and Spanish editions), our Books Catalog pages, the ad-free web Mental Gym (Sudoku, Word Search, and Daily Ritual), our Free AI Courses (<a href="/courses/">/courses/</a>), and direct correspondence sent to Ruichis Lab.</p>
  <p>Certain standalone Ruichis Lab software products operate under stricter offline architectures with dedicated privacy notices:</p>
  <ul>
    <li><strong>Ruichis Lab: Mental Games (Android Application):</strong> Operates 100% offline with zero network permissions and zero data collection. Review the dedicated <a href="/juegosmentales/privacy.html">Android App Privacy Policy</a>.</li>
    <li><strong>RuichisLab Book Ranker (Chrome Extension):</strong> Runs locally inside your browser without transmitting book or royalty data to external servers. Review the dedicated <a href="/software/book-ranker.html">Book Ranker Details &amp; Privacy Notice</a>.</li>
    <li><strong>Third-Party Marketplaces:</strong> Purchases or downloads made through Amazon KDP, Google Play, Microsoft Store, itch.io, or GitHub are governed exclusively by those platforms' respective privacy policies.</li>
  </ul>

  <h2>3. Categories of Information &amp; How They Are Processed</h2>
  <h3>3.1 Strictly Local Browser Storage (Essential Functionality)</h3>
  <p>To deliver a responsive, distraction-free experience without requiring registration or server-side accounts, <code>ruichislab.com</code> stores functional preferences solely inside your browser's local storage (<code>localStorage</code>). This includes your Dark/Light theme choice, preferred language, Mental Gym puzzle autosaves and personal statistics, daily streak progress, Free AI Courses bookmarks, reading depth mode, and lesson completion progress, and your privacy consent record. <strong>These local records remain exclusively on your device and are never transmitted to Ruichis Lab servers.</strong></p>

  <h3>3.2 Optional Aggregated Analytics (Google Analytics 4 &amp; Consent Mode v2)</h3>
  <p>By default, all analytics and advertising storage signals are set to <code>denied</code> through <strong>Google Consent Mode v2</strong>. The Google Analytics 4 script is <strong>never downloaded or executed</strong> unless you actively opt in through our Cookie Banner or Preferences Center. If you explicitly grant analytics consent (and a live measurement container is enabled), Google Analytics 4 collects aggregated, pseudonymized usage metrics (such as page views, referral source, general country/region, device class, and page performance) with IP anonymization enabled, <code>SameSite=Lax;Secure</code> cookie flags, and Google Signals / ad personalization disabled. Advertising signals (<code>ad_storage</code>, <code>ad_user_data</code>, <code>ad_personalization</code>) remain permanently <code>denied</code>.</p>
  <p>For a full technical table of every storage key and optional cookie, consult our <a href="/legal/cookies.html">Cookie Policy</a> or open <button type="button" class="footer-legal-btn" data-open-cookie-settings>Cookie Settings</button>.</p>

  <h3>3.3 Direct Contact &amp; Client-Side Contact Form</h3>
  <p>Our <a href="/contact/">Contact page</a> does not submit form fields to a backend database. Instead, submitting the form prepares a local <code>mailto:</code> draft in your own email application (with an optional clipboard copy for convenience). If you choose to email <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>, we receive only the information you voluntarily include (such as your name, email address, and message body) and use it exclusively to respond to your inquiry.</p>

  <h3>3.4 Static Hosting &amp; Infrastructure Security Logs</h3>
  <p>This website is hosted as a static site on <strong>GitHub Pages</strong> (operated by GitHub, Inc.). As part of standard internet delivery, GitHub's infrastructure automatically processes limited technical request metadata (such as your IP address, requested URL, HTTP status, browser user-agent, and timestamp) strictly for TLS encryption, content delivery, DDoS mitigation, and service security in accordance with the GitHub Privacy Statement.</p>

  <h2>4. Legal Bases for Processing (GDPR Article 6)</h2>
  <p>Where the EU General Data Protection Regulation (GDPR) or UK GDPR applies, Ruichis Lab relies on the following lawful bases:</p>
  <ul>
    <li><strong>Consent — Article 6(1)(a) GDPR:</strong> Strictly required before activating optional Google Analytics 4 measurement cookies. Consent is freely given, granular, recorded with a timestamp and policy version, and revocable at any time with equal ease.</li>
    <li><strong>Legitimate Interest — Article 6(1)(f) GDPR:</strong> Serving static web pages securely over HTTPS, protecting against automated abuse or denial-of-service attacks, storing strictly necessary user-selected interface state locally, and replying to direct inquiries you initiate by email.</li>
  </ul>

  <h2>5. Data Retention Periods</h2>
  <ul>
    <li><strong>Browser <code>localStorage</code> Preferences &amp; Game Progress:</strong> Retained solely on your device until you clear your browser storage or reset preferences.</li>
    <li><strong>Consent Preference Record (<code>ruichis_consent_v1</code>):</strong> Stored locally until you revise your choice, clear site data, or a material policy version update requires renewed notice.</li>
    <li><strong>Optional Google Analytics 4 Data (if consented):</strong> Aggregated event-level data is configured for up to 14 months retention, and browser cookies (<code>_ga</code>, <code>_ga_*</code>) carry a maximum 2-year lifetime unless you revoke consent earlier, in which case they are immediately expired by our runtime.</li>
    <li><strong>Email Correspondence:</strong> Retained only for the duration needed to resolve your inquiry and meet applicable legal or recordkeeping obligations, and generally deleted within 24 months of final resolution.</li>
  </ul>

  <h2>6. International Data Transfers</h2>
  <p>Because Ruichis Lab operates from Colombia and distributes static assets globally via GitHub Pages (United States) — and, only where you opt in, uses Google Analytics 4 operated by Google LLC (United States) — limited technical data may be processed outside the European Economic Area (EEA), the United Kingdom, or Colombia. Such transfers rely on recognized legal safeguards, including the European Commission's <strong>Standard Contractual Clauses (SCCs)</strong> and, where certified by the respective provider, the <strong>EU–U.S. Data Privacy Framework (DPF)</strong>, UK Extension, and Swiss–U.S. DPF.</p>

  <h2>7. Your Privacy Rights Across Jurisdictions</h2>
  <h3>7.1 European Economic Area (EEA) &amp; United Kingdom (GDPR / UK GDPR)</h3>
  <p>You have the right to request <strong>access</strong> to your personal data (Art. 15), <strong>rectification</strong> of inaccurate data (Art. 16), <strong>erasure</strong> ("right to be forgotten", Art. 17), <strong>restriction of processing</strong> (Art. 18), <strong>data portability</strong> (Art. 20), and to <strong>object</strong> to processing based on legitimate interests (Art. 21). Where processing relies on consent, you may <strong>withdraw consent at any time</strong> (Art. 7(3)) without affecting the lawfulness of prior processing. You also have the right to lodge a complaint with your local Data Protection Supervisory Authority.</p>

  <h3>7.2 California Residents (CCPA / CPRA)</h3>
  <p>Under the California Consumer Privacy Act as amended by the California Privacy Rights Act (CCPA/CPRA), California residents have the right to know what personal information is collected, the right to request deletion, the right to correct inaccurate personal information, and the right to non-discrimination for exercising privacy rights. <strong>Ruichis Lab explicitly states that it does NOT sell personal information and does NOT share personal information for cross-context behavioral advertising</strong>, nor does it process sensitive personal information for inferring consumer characteristics.</p>

  <h3>7.3 Republic of Colombia — Ley 1581 de 2012 (Habeas Data)</h3>
  <p>In compliance with <strong>Ley Estatutaria 1581 de 2012</strong>, <strong>Decreto 1377 de 2013</strong>, and Chapter 25 of Decreto Único Reglamentario 1074 de 2015, data subjects (<em>Titulares</em>) have the constitutional and statutory right to:</p>
  <ul>
    <li><strong>Conocer, actualizar y rectificar</strong> (know, update, and rectify) their personal data held by Ruichis Lab;</li>
    <li><strong>Solicitar prueba de la autorización</strong> (request proof of granted authorization) when applicable;</li>
    <li><strong>Ser informados</strong> (be informed) regarding the use given to their personal data;</li>
    <li><strong>Revocar la autorización y/o solicitar la supresión</strong> (revoke consent and/or request deletion of data) when constitutional or statutory principles are not observed or when processing relies on consent;</li>
    <li><strong>Presentar quejas ante la Superintendencia de Industria y Comercio (SIC)</strong> for violations of Colombian data protection law, after exhausting the direct inquiry or claim process with Ruichis Lab.</li>
  </ul>
  <p>Requests submitted to <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a> are answered within statutory timelines: up to <strong>10 business days</strong> for information inquiries (<em>consultas</em>) and up to <strong>15 business days</strong> for formal claims (<em>reclamos</em>).</p>

  <h2>8. Children's Privacy</h2>
  <p>Ruichis Lab does not knowingly collect personal data from children under the age of 13 (or under 16 where mandated by applicable EEA law). Our website requires no registration, displays zero advertisements, and our offline Android puzzle app collects no data whatsoever. If you are a parent or legal guardian and believe a minor has sent personal information via email, please contact <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a> for prompt deletion.</p>

  <h2>9. Technical &amp; Organizational Security Measures</h2>
  <p>We protect user privacy primarily through architectural minimization: serving static HTML/CSS/JS over enforced HTTPS/TLS, maintaining zero server-side user databases or authentication tokens, enforcing strict <code>SameSite=Lax;Secure</code> cookie attributes whenever analytics are consented, and gating all optional telemetry behind Consent Mode v2.</p>

  <h2>10. Changes to This Privacy Policy &amp; Contact</h2>
  <p>We may update this Privacy Policy periodically to reflect legal, technical, or operational developments. Any revision will carry a new Effective Date at the top of this page, and material changes affecting cookie consent will trigger a fresh consent prompt. For questions or to exercise your rights, write to <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <p class="legal-doc-actions">
    <button type="button" class="btn-editorial primary" data-open-cookie-settings>Manage Cookie Preferences</button>
    <a href="/legal/cookies.html" class="btn-editorial outline">Read Cookie Policy</a>
    <a href="/legal/terms.html" class="btn-editorial outline">Terms of Use</a>
  </p>
</article>`
    },
    es: {
      title: 'Política de Privacidad | Ruichis Lab',
      description:
        'Política de Privacidad oficial de Ruichis Lab: cumplimiento RGPD, CCPA/CPRA y Ley 1581 de Colombia, almacenamiento local y Google Analytics 4 opcional.',
      breadcrumbLabel: 'Política de Privacidad',
      kicker: 'GOBERNANZA LEGAL Y PRIVACIDAD',
      h1: 'Política de Privacidad',
      subtitle:
        'Cómo Ruichis Lab minimiza la recolección de datos, protege el almacenamiento local y garantiza derechos bajo RGPD, CCPA/CPRA y la Ley 1581 de Colombia.',
      bodyHtml: `<article class="legal-doc-shell ia-reader-article ia-markdown-body editorial-prose">
  <span class="section-kicker">GOBERNANZA LEGAL Y PRIVACIDAD</span>
  <h1>Política de Privacidad</h1>
  <p>Esta Política de Privacidad describe cómo <strong>Ruichis Lab</strong> trata, protege y limita la información cuando visitas <a href="https://ruichislab.com/es/">ruichislab.com</a> y utilizas nuestras publicaciones, juegos mentales web y cursos gratis de IA. Ruichis Lab adopta una arquitectura de privacidad desde el diseño: sin cuentas de usuario, sin redes publicitarias, sin perfilamiento conductual y cero cookies de analítica antes de obtener tu consentimiento explícito.</p>
  ${metaStrip([
    { label: 'Fecha de Vigencia', value: EFFECTIVE_DATE_ES },
    { label: 'Responsable del Tratamiento', value: 'Ruichis Lab (Bogotá D.C., Colombia)' },
    { label: 'Marcos Normativos', value: 'RGPD &middot; CCPA/CPRA &middot; Ley 1581 (Colombia)' },
    { label: 'Canal de Privacidad', value: '<a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>' }
  ])}

  <h2>1. Identificación del Responsable del Tratamiento</h2>
  <p>El Responsable del Tratamiento de los datos personales tratados en este sitio web es <strong>Ruichis Lab</strong>, estudio independiente de publicación editorial y software domiciliado en <strong>Bogotá D.C., República de Colombia</strong>. Toda consulta, petición o reclamo relacionado con privacidad y protección de datos puede enviarse al correo electrónico <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <h2>2. Alcance y Políticas Específicas de Productos</h2>
  <p>Esta Política aplica al sitio web <code>ruichislab.com</code> (en sus versiones en inglés y español), al catálogo editorial de libros, al Gimnasio Mental web sin anuncios (Sudoku, Sopa de Letras y Ritual Diario), a nuestros Cursos Gratis de IA (<a href="/cursos/">/cursos/</a>) y a las comunicaciones directas remitidas a Ruichis Lab.</p>
  <p>Nuestros productos de software independientes cuentan con arquitecturas locales y políticas dedicadas:</p>
  <ul>
    <li><strong>Ruichis Lab: Juegos mentales (Aplicación Android):</strong> Opera 100% sin conexión a internet, no solicita permisos de red y realiza cero recolección de datos. Consulta su <a href="/juegosmentales/privacidad.html">Política de Privacidad de la App Android</a>.</li>
    <li><strong>RuichisLab Book Ranker (Extensión para Chrome):</strong> Ejecuta cálculos de forma local en tu navegador sin enviar datos editoriales a servidores externos. Consulta los <a href="/es/software/book-ranker.html">Detalles y Política de Privacidad de Book Ranker</a>.</li>
    <li><strong>Tiendas y Plataformas Externas:</strong> Las compras o descargas realizadas en Amazon KDP, Google Play, Microsoft Store, itch.io o GitHub se rigen exclusivamente por los términos y políticas de privacidad de cada plataforma.</li>
  </ul>

  <h2>3. Información Tratada y Arquitectura de Minimización</h2>
  <h3>3.1 Almacenamiento Local del Navegador (Funcionalidad Esencial)</h3>
  <p>Para ofrecer una experiencia ágil sin cuentas ni servidores de sesión, <code>ruichislab.com</code> almacena preferencias funcionales estrictamente en el almacenamiento local de tu navegador (<code>localStorage</code>): modo visual Claro/Oscuro, idioma preferido, partidas guardadas y estadísticas del Gimnasio Mental, racha del Ritual Diario, marcadores, modo de profundidad y progreso de lecciones en los Cursos Gratis de IA, y tu registro de consentimiento de cookies. <strong>Estos datos permanecen exclusivamente en tu dispositivo y nunca se transmiten a servidores de Ruichis Lab.</strong></p>

  <h3>3.2 Analítica Agregada Opcional (Google Analytics 4 y Consent Mode v2)</h3>
  <p>Por defecto, todas las señales de almacenamiento analítico y publicitario permanecen en estado <code>denied</code> mediante <strong>Google Consent Mode v2</strong>. El script de Google Analytics 4 <strong>nunca se descarga ni se ejecuta</strong> hasta que otorgues consentimiento explícito desde nuestro banner o panel de preferencias. Si aceptas la analítica opcional (y existe un identificador GA4 activo), Google Analytics 4 recopila métricas agregadas y seudonimizadas (páginas vistas, origen de visita, país/región aproximada, tipo de dispositivo y rendimiento) con anonimización de IP, banderas <code>SameSite=Lax;Secure</code> y desactivación de Google Signals y personalización de anuncios. Las señales publicitarias (<code>ad_storage</code>, <code>ad_user_data</code>, <code>ad_personalization</code>) se mantienen siempre en <code>denied</code>.</p>
  <p>Consulta el inventario exacto de claves locales y cookies opcionales en nuestra <a href="/legal/politica-de-cookies.html">Política de Cookies</a> o abre <button type="button" class="footer-legal-btn" data-open-cookie-settings>Configurar Cookies</button>.</p>

  <h3>3.3 Contacto Directo y Formulario Local (mailto)</h3>
  <p>El formulario de la página de <a href="/contacto/">Contacto</a> no almacena registros en bases de datos de servidor: al enviarlo, prepara un borrador local mediante <code>mailto:</code> en tu cliente de correo (y opcionalmente copia el texto en tu portapapeles). Si nos escribes a <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>, trataremos únicamente los datos que decidas incluir (nombre, correo y mensaje) con el único fin de atender tu solicitud.</p>

  <h3>3.4 Registros Técnicos de Infraestructura (GitHub Pages)</h3>
  <p>Este sitio estático se aloja en <strong>GitHub Pages</strong> (GitHub, Inc.). Como parte normal de la entrega web segura, la infraestructura de GitHub puede procesar metadatos técnicos mínimos de conexión (dirección IP, ruta solicitada, código de estado HTTP, navegador y marca temporal) para cifrado TLS, entrega CDN, mitigación DDoS y seguridad de red conforme a la Declaración de Privacidad de GitHub.</p>

  <h2>4. Bases Legales del Tratamiento (Artículo 6 RGPD)</h2>
  <p>Cuando resulte aplicable el Reglamento General de Protección de Datos (RGPD / UK GDPR), el tratamiento se fundamenta en:</p>
  <ul>
    <li><strong>Consentimiento — Art. 6(1)(a) RGPD:</strong> Requisito previo obligatorio para activar cookies opcionales de medición en Google Analytics 4. El consentimiento es libre, granular, verificable y revocable en cualquier momento con la misma facilidad con que se otorgó.</li>
    <li><strong>Interés Legítimo — Art. 6(1)(f) RGPD:</strong> Entregar contenido estático seguro mediante HTTPS, prevenir abusos o ataques de denegación de servicio, conservar el estado técnico local elegido por el usuario y responder comunicaciones iniciadas voluntariamente por correo electrónico.</li>
  </ul>

  <h2>5. Plazos de Conservación</h2>
  <ul>
    <li><strong>Preferencias y Progreso Local (<code>localStorage</code>):</strong> Permanecen en tu dispositivo hasta que borres los datos del navegador o restablezcas las preferencias.</li>
    <li><strong>Registro de Consentimiento (<code>ruichis_consent_v1</code>):</strong> Se conserva localmente hasta que modifiques tu elección, limpies el almacenamiento del navegador o una nueva versión de la política requiera aviso renovado.</li>
    <li><strong>Datos de Google Analytics 4 (solo con consentimiento):</strong> Conservación agregada configurada hasta un máximo de 14 meses y vigencia máxima de cookies (<code>_ga</code>, <code>_ga_*</code>) de 2 años, salvo revocación previa, momento en el cual nuestro script las expira de forma inmediata.</li>
    <li><strong>Correspondencia por Correo Electrónico:</strong> Conservada únicamente durante el tiempo necesario para gestionar tu solicitud y cumplir deberes legales aplicables, eliminándose por regla general dentro de los 24 meses posteriores al cierre del caso.</li>
  </ul>

  <h2>6. Transferencias Internacionales de Datos</h2>
  <p>Dado que Ruichis Lab opera desde Colombia y sirve contenido estático global mediante GitHub Pages (Estados Unidos) —y, únicamente si otorgas consentimiento expreso, utiliza Google Analytics 4 de Google LLC (Estados Unidos)— ciertos datos técnicos pueden procesarse fuera del Espacio Económico Europeo (EEE), el Reino Unido o Colombia. Estas transferencias se amparan en garantías legales reconocidas, incluidas las <strong>Cláusulas Contractuales Tipo (SCC)</strong> de la Comisión Europea y, según certificación del proveedor, el marco <strong>EU–U.S. Data Privacy Framework (DPF)</strong> y sus extensiones vigentes.</p>

  <h2>7. Derechos de los Titulares por Jurisdicción</h2>
  <h3>7.1 Espacio Económico Europeo (EEE) y Reino Unido (RGPD / UK GDPR)</h3>
  <p>Tienes derecho a solicitar el <strong>acceso</strong> a tus datos personales (Art. 15), su <strong>rectificación</strong> (Art. 16), <strong>supresión</strong> (Art. 17), <strong>limitación del tratamiento</strong> (Art. 18), <strong>portabilidad</strong> (Art. 20) y a <strong>oponerte</strong> al tratamiento basado en interés legítimo (Art. 21). Asimismo, puedes <strong>retirar tu consentimiento en cualquier momento</strong> (Art. 7(3)) sin afectar la licitud del tratamiento previo, y presentar una reclamación ante la autoridad de control competente.</p>

  <h3>7.2 Residentes en California (CCPA / CPRA)</h3>
  <p>Conforme a la California Consumer Privacy Act modificada por la CPRA, los residentes en California tienen derecho a conocer los datos recopilados, solicitar su eliminación o corrección y no sufrir discriminación al ejercer sus derechos. <strong>Ruichis Lab declara expresamente que NO vende información personal ni comparte información personal para publicidad conductual entre contextos (cross-context behavioral advertising)</strong>.</p>

  <h3>7.3 República de Colombia — Ley Estatutaria 1581 de 2012 (Habeas Data)</h3>
  <p>En cumplimiento de la <strong>Ley 1581 de 2012</strong>, el <strong>Decreto 1377 de 2013</strong> y el Decreto Único Reglamentario 1074 de 2015, todo Titular de datos personales tiene derecho a:</p>
  <ul>
    <li><strong>Conocer, actualizar y rectificar</strong> sus datos personales frente a Ruichis Lab;</li>
    <li><strong>Solicitar prueba de la autorización</strong> otorgada, salvo las excepciones legales;</li>
    <li><strong>Ser informado</strong>, previa solicitud, respecto del uso que se ha dado a sus datos personales;</li>
    <li><strong>Revocar la autorización y/o solicitar la supresión</strong> del dato cuando no se respeten principios, derechos y garantías constitucionales y legales, o cuando el tratamiento dependa de consentimiento;</li>
    <li><strong>Presentar quejas ante la Superintendencia de Industria y Comercio (SIC)</strong> por infracciones a la normativa colombiana de protección de datos, previo trámite de consulta o reclamo ante Ruichis Lab.</li>
  </ul>
  <p>Las solicitudes remitidas a <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a> serán atendidas dentro de los términos de ley: hasta <strong>10 días hábiles</strong> para <em>consultas</em> y hasta <strong>15 días hábiles</strong> para <em>reclamos</em>.</p>

  <h2>8. Privacidad de Menores de Edad</h2>
  <p>Ruichis Lab no recopila deliberadamente datos personales de menores de 13 años (o menores de 16 años cuando así lo exija la legislación del EEE). El sitio no exige registro, no muestra anuncios y la aplicación Android funciona totalmente sin conexión. Si eres padre, madre o tutor legal y consideras que un menor nos ha enviado información por correo electrónico, escribe a <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a> para proceder con su supresión inmediata.</p>

  <h2>9. Medidas de Seguridad Técnicas y Organizativas</h2>
  <p>Protegemos la privacidad mediante minimización estructural: entrega íntegra sobre HTTPS/TLS, ausencia de bases de datos de usuarios o contraseñas en servidor, atributos estrictos <code>SameSite=Lax;Secure</code> cuando se autoriza analítica y bloqueo preventivo por defecto mediante Google Consent Mode v2.</p>

  <h2>10. Actualizaciones y Contacto</h2>
  <p>Podemos actualizar esta Política periódicamente para reflejar cambios normativos o técnicos. Cualquier actualización indicará su nueva Fecha de Vigencia en la parte superior y, si modifica el alcance de las cookies opcionales, renovará el aviso de consentimiento. Para ejercer tus derechos o resolver dudas, escribe a <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <p class="legal-doc-actions">
    <button type="button" class="btn-editorial primary" data-open-cookie-settings>Gestionar Preferencias de Cookies</button>
    <a href="/legal/politica-de-cookies.html" class="btn-editorial outline">Leer Política de Cookies</a>
    <a href="/legal/terminos-y-condiciones.html" class="btn-editorial outline">Términos de Uso</a>
  </p>
</article>`
    }
  },

  // =========================================================================
  // 2. COOKIE POLICY / POLÍTICA DE COOKIES
  // =========================================================================
  {
    id: 'cookies',
    enPath: '/legal/cookies.html',
    esPath: '/legal/politica-de-cookies.html',
    lastUpdated: EFFECTIVE_DATE_ISO,
    en: {
      title: 'Cookie Policy & Preferences | Ruichis Lab',
      description:
        'Transparent inventory of local browser storage and optional Google Analytics 4 cookies used by Ruichis Lab under Google Consent Mode v2. Manage preferences.',
      breadcrumbLabel: 'Cookie Policy',
      kicker: 'COOKIES & CONSENT TRANSPARENCY',
      h1: 'Cookie Policy',
      subtitle:
        'Complete inventory of browser-local storage keys, our strict Google Consent Mode v2 architecture, and one-click preference management.',
      bodyHtml: `<article class="legal-doc-shell ia-reader-article ia-markdown-body editorial-prose">
  <span class="section-kicker">COOKIES &amp; CONSENT TRANSPARENCY</span>
  <h1>Cookie Policy</h1>
  <p>This Cookie Policy explains how <strong>Ruichis Lab</strong> uses browser-local storage and optional analytics cookies on <a href="https://ruichislab.com/">ruichislab.com</a>, why zero tracking scripts execute before your consent, and how you can review or withdraw your choice at any time.</p>
  ${metaStrip([
    { label: 'Effective Date', value: EFFECTIVE_DATE_EN },
    { label: 'Consent Version', value: '<code>2026-12</code> (Consent Mode v2)' },
    { label: 'Default State', value: 'All Analytics &amp; Ads Denied' },
    { label: 'Controller', value: 'Ruichis Lab (Bogotá D.C., Colombia)' }
  ])}

  <p class="legal-doc-actions">
    <button type="button" class="btn-editorial primary" data-open-cookie-settings>Manage Cookie Preferences</button>
    <a href="/legal/privacy-policy.html" class="btn-editorial outline">Read Privacy Policy</a>
  </p>

  <h2>1. Cookies vs. Browser Local Storage</h2>
  <p>Modern websites use two distinct browser storage mechanisms:</p>
  <ul>
    <li><strong>HTTP Cookies:</strong> Small text files stored by your browser and transmitted in HTTP headers to the issuing domain. On Ruichis Lab, HTTP cookies are used <em>exclusively</em> if you explicitly opt in to optional Google Analytics 4 measurement.</li>
    <li><strong>Local Storage (<code>localStorage</code>):</strong> Client-side key-value storage that stays strictly on your own device and is never attached to network requests. Ruichis Lab uses <code>localStorage</code> so your theme, language, offline puzzle saves, and reading bookmarks work seamlessly without user accounts.</li>
  </ul>

  <h2>2. Google Consent Mode v2 Architecture</h2>
  <p>Ruichis Lab implements a strict, privacy-first <strong>Google Consent Mode v2</strong> workflow with zero dark patterns:</p>
  <ul>
    <li><strong>Default Denied Before Page Load:</strong> An inline script in every page header sets <code>analytics_storage: 'denied'</code>, <code>ad_storage: 'denied'</code>, <code>ad_user_data: 'denied'</code>, and <code>ad_personalization: 'denied'</code> before any external resource loads.</li>
    <li><strong>Zero Pre-Consent Requests:</strong> The Google Analytics 4 script (<code>googletagmanager.com/gtag/js</code>) is <strong>not injected or fetched</strong> unless you actively click "Accept all" or enable Analytics in Preferences (and a real Measurement ID is configured).</li>
    <li><strong>Zero Advertising Cookies:</strong> Ruichis Lab displays no behavioral advertising; <code>ad_storage</code>, <code>ad_user_data</code>, and <code>ad_personalization</code> remain permanently <code>denied</code> even when analytics are enabled.</li>
    <li><strong>Immediate Revocation &amp; Cookie Cleanup:</strong> If you later disable Analytics via Cookie Settings, Ruichis Lab immediately sends a Consent Mode <code>denied</code> update, sets the GA4 disable flag, and actively expires existing <code>_ga</code> and <code>_ga_*</code> cookies across the current and parent domains.</li>
  </ul>

  <h2>3. Complete Storage &amp; Cookie Inventory</h2>
  <p>Every storage key and optional cookie used across <code>ruichislab.com</code> is documented below:</p>

  <div class="legal-cookie-table-wrap">
    <table class="legal-cookie-table">
      <thead>
        <tr>
          <th>Key / Name</th>
          <th>Category</th>
          <th>Mechanism &amp; Provider</th>
          <th>Purpose</th>
          <th>Duration</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td data-label="Key / Name"><code>ruichis_consent_v1</code></td>
          <td data-label="Category">Essential</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Stores your cookie consent choice, policy version (<code>2026-12</code>), and timestamp so your preference is respected across visits.</td>
          <td data-label="Duration">Persistent until cleared or policy version changes</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>ruichis_theme_pref</code></td>
          <td data-label="Category">Essential / Functional</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Remembers your manual Dark or Light theme override (when unset, the site automatically matches your OS <code>prefers-color-scheme</code>).</td>
          <td data-label="Duration">Persistent until cleared</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>ruichis_lang_pref</code></td>
          <td data-label="Category">Essential / Functional</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Remembers your preferred interface language (English <code>en</code> or Spanish <code>es</code>).</td>
          <td data-label="Duration">Persistent until cleared</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>ruichis_ia_bookmarks_v1</code></td>
          <td data-label="Category">Essential / Functional</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Saves your bookmarked Free AI Courses lessons locally for quick study access.</td>
          <td data-label="Duration">Persistent until cleared</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>ruichis_ia_read_v1</code></td>
          <td data-label="Category">Essential / Functional</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Tracks which Free AI Courses lessons you have completed across English and Spanish editions (alongside <code>ruichis_ia_last_read_v1</code> and <code>ruichis_course_depth_pref</code>).</td>
          <td data-label="Duration">Persistent until cleared</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>ruichis_daily_ritual_v1</code></td>
          <td data-label="Category">Essential / Functional</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Tracks daily cognitive ritual completion and puzzle streak continuity on your device (alongside <code>ruichis_mini_daily_v1</code> and <code>ruichis_sudoku_daily_history_v1</code>).</td>
          <td data-label="Duration">Persistent until cleared</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>ruichis_gym_*</code></td>
          <td data-label="Category">Essential / Functional</td>
          <td data-label="Mechanism &amp; Provider"><code>localStorage</code> (Ruichis Lab, local only)</td>
          <td data-label="Purpose">Stores local Mental Gym game statistics, audio toggle, personal bests, and in-progress Sudoku/Word Search autosaves (<code>ruichis_gym_stats</code>, <code>ruichis_gym_sound</code>, <code>ruichis_sudoku_*</code>, <code>ruichis_sopa_*</code>).</td>
          <td data-label="Duration">Persistent until cleared</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>_ga</code></td>
          <td data-label="Category">Optional Analytics (Opt-in Only)</td>
          <td data-label="Mechanism &amp; Provider">First-party Cookie (Google Analytics 4)</td>
          <td data-label="Purpose">Distinguishes unique browser sessions to measure aggregated readership and page performance. Set <strong>only</strong> after explicit analytics consent and when GA4 is active.</td>
          <td data-label="Duration">2 years (expired immediately upon revocation)</td>
        </tr>
        <tr>
          <td data-label="Key / Name"><code>_ga_&lt;container-id&gt;</code></td>
          <td data-label="Category">Optional Analytics (Opt-in Only)</td>
          <td data-label="Mechanism &amp; Provider">First-party Cookie (Google Analytics 4)</td>
          <td data-label="Purpose">Persists GA4 session state and request sequencing. Set <strong>only</strong> after explicit analytics consent and when GA4 is active.</td>
          <td data-label="Duration">2 years (expired immediately upon revocation)</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h2>4. Managing or Revoking Your Preferences</h2>
  <p>You can change or withdraw your consent at any time without impacting access to any book preview, puzzle, or course lesson. Use the button below or click <strong>Cookie Settings</strong> in the footer of any page:</p>
  <p class="legal-doc-actions">
    <button type="button" class="btn-editorial primary" data-open-cookie-settings>Open Cookie Settings</button>
  </p>

  <h2>5. Browser-Level Cookie &amp; Storage Controls</h2>
  <p>You can also inspect, block, or delete cookies and <code>localStorage</code> directly in your web browser:</p>
  <ul>
    <li><strong>Google Chrome:</strong> Open <em>Settings &rarr; Privacy and security &rarr; Third-party cookies</em> or <em>Delete browsing data</em>, or inspect site storage via <em>Site settings &rarr; View permissions and data stored across sites</em>.</li>
    <li><strong>Mozilla Firefox:</strong> Open <em>Settings &rarr; Privacy &amp; Security &rarr; Cookies and Site Data</em> and choose <em>Manage Data</em> or <em>Clear Data</em>.</li>
    <li><strong>Apple Safari:</strong> On macOS open <em>Safari &rarr; Settings &rarr; Privacy &rarr; Manage Website Data</em>; on iOS open <em>Settings &rarr; Safari &rarr; Advanced &rarr; Website Data</em>.</li>
    <li><strong>Microsoft Edge:</strong> Open <em>Settings &rarr; Cookies and site permissions &rarr; Manage and delete cookies and site data &rarr; See all cookies and site data</em>.</li>
  </ul>
  <p>Note that clearing local browser storage will reset your local Sudoku/Word Search autosaves, daily streaks, theme override, and Free AI Courses progress and bookmarks stored on that device.</p>

  <h2>6. Questions &amp; Related Legal Documents</h2>
  <p>For questions about cookies or data protection, email <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>. You may also review our <a href="/legal/privacy-policy.html">Privacy Policy</a> and <a href="/legal/terms.html">Terms of Use</a>.</p>
</article>`
    },
    es: {
      title: 'Política de Cookies | Ruichis Lab',
      description:
        'Inventario completo de almacenamiento local y cookies opcionales de Google Analytics 4 en Ruichis Lab bajo Google Consent Mode v2. Gestiona tus preferencias.',
      breadcrumbLabel: 'Política de Cookies',
      kicker: 'TRANSPARENCIA DE COOKIES Y CONSENTIMIENTO',
      h1: 'Política de Cookies',
      subtitle:
        'Inventario exacto de almacenamiento local, nuestra arquitectura Google Consent Mode v2 y control directo de tus preferencias en un clic.',
      bodyHtml: `<article class="legal-doc-shell ia-reader-article ia-markdown-body editorial-prose">
  <span class="section-kicker">TRANSPARENCIA DE COOKIES Y CONSENTIMIENTO</span>
  <h1>Política de Cookies</h1>
  <p>Esta Política de Cookies detalla qué mecanismos de almacenamiento local y qué cookies opcionales de medición utiliza <strong>Ruichis Lab</strong> en <a href="https://ruichislab.com/es/">ruichislab.com</a>, por qué ningún script de rastreo se carga antes de tu permiso y cómo gestionar o revocar tus preferencias en cualquier momento.</p>
  ${metaStrip([
    { label: 'Fecha de Vigencia', value: EFFECTIVE_DATE_ES },
    { label: 'Versión de Consentimiento', value: '<code>2026-12</code> (Consent Mode v2)' },
    { label: 'Estado por Defecto', value: 'Analítica y Publicidad Denegadas' },
    { label: 'Responsable', value: 'Ruichis Lab (Bogotá D.C., Colombia)' }
  ])}

  <p class="legal-doc-actions">
    <button type="button" class="btn-editorial primary" data-open-cookie-settings>Gestionar Preferencias de Cookies</button>
    <a href="/legal/politica-de-privacidad.html" class="btn-editorial outline">Leer Política de Privacidad</a>
  </p>

  <h2>1. Diferencia entre Cookies y Almacenamiento Local</h2>
  <p>Los navegadores modernos ofrecen dos mecanismos distintos:</p>
  <ul>
    <li><strong>Cookies HTTP:</strong> Pequeños archivos almacenados por el navegador que se envían en las cabeceras de red al dominio correspondiente. En Ruichis Lab solo se utilizan cookies HTTP si activas voluntariamente la medición opcional con Google Analytics 4.</li>
    <li><strong>Almacenamiento Local (<code>localStorage</code>):</strong> Espacio clave-valor que permanece estrictamente en tu dispositivo y nunca viaja en solicitudes HTTP. Ruichis Lab utiliza <code>localStorage</code> para recordar tu tema visual, idioma, partidas guardadas y marcadores sin exigir registro ni cuentas.</li>
  </ul>

  <h2>2. Arquitectura Google Consent Mode v2</h2>
  <p>Ruichis Lab aplica un flujo estricto de <strong>Google Consent Mode v2</strong> sin patrones oscuros (<em>zero dark patterns</em>):</p>
  <ul>
    <li><strong>Bloqueo por Defecto Antes de Cargar:</strong> Cada página inicializa <code>analytics_storage: 'denied'</code>, <code>ad_storage: 'denied'</code>, <code>ad_user_data: 'denied'</code> y <code>ad_personalization: 'denied'</code> antes de cargar recursos externos.</li>
    <li><strong>Cero Solicitudes Previas al Consentimiento:</strong> La librería de Google Analytics 4 (<code>googletagmanager.com/gtag/js</code>) <strong>nunca se inyecta ni se descarga</strong> hasta que aceptes expresamente la analítica (y exista un ID real configurado).</li>
    <li><strong>Cero Cookies Publicitarias:</strong> Ruichis Lab no opera publicidad comportamental; <code>ad_storage</code>, <code>ad_user_data</code> y <code>ad_personalization</code> permanecen siempre en <code>denied</code> incluso cuando autorizas analítica.</li>
    <li><strong>Revocación y Limpieza Inmediata:</strong> Si desactivas la analítica en el panel de preferencias, Ruichis Lab envía de inmediato una actualización <code>denied</code> a Consent Mode v2, activa el bloqueo de GA4 y expira activamente las cookies <code>_ga</code> y <code>_ga_*</code> en el dominio actual y en sus dominios superiores.</li>
  </ul>

  <h2>3. Inventario Completo de Claves Locales y Cookies</h2>
  <p>A continuación se enumeran todas las claves locales y cookies opcionales utilizadas en <code>ruichislab.com</code>:</p>

  <div class="legal-cookie-table-wrap">
    <table class="legal-cookie-table">
      <thead>
        <tr>
          <th>Clave / Nombre</th>
          <th>Categoría</th>
          <th>Mecanismo y Proveedor</th>
          <th>Finalidad</th>
          <th>Duración</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_consent_v1</code></td>
          <td data-label="Categoría">Esencial</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Registra tu elección de consentimiento de cookies, la versión vigente (<code>2026-12</code>) y la fecha para respetar tu decisión entre visitas.</td>
          <td data-label="Duración">Persistente hasta borrado o cambio de versión</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_theme_pref</code></td>
          <td data-label="Categoría">Esencial / Funcional</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Guarda tu preferencia manual de Modo Claro u Oscuro (si no existe, el sitio sigue automáticamente el ajuste <code>prefers-color-scheme</code> del sistema).</td>
          <td data-label="Duración">Persistente hasta borrado</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_lang_pref</code></td>
          <td data-label="Categoría">Esencial / Funcional</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Recuerda tu idioma preferido de interfaz (español <code>es</code> o inglés <code>en</code>).</td>
          <td data-label="Duración">Persistente hasta borrado</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_ia_bookmarks_v1</code></td>
          <td data-label="Categoría">Esencial / Funcional</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Almacena localmente tus lecciones guardadas de los Cursos Gratis de IA para consulta rápida.</td>
          <td data-label="Duración">Persistente hasta borrado</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_ia_read_v1</code></td>
          <td data-label="Categoría">Esencial / Funcional</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Registra tu progreso de lecciones en los Cursos Gratis de IA sincronizado entre inglés y español (junto con <code>ruichis_ia_last_read_v1</code> y <code>ruichis_course_depth_pref</code>).</td>
          <td data-label="Duración">Persistente hasta borrado</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_daily_ritual_v1</code></td>
          <td data-label="Categoría">Esencial / Funcional</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Conserva el cumplimiento y la racha local del Ritual Diario cognitivo (junto con <code>ruichis_mini_daily_v1</code> y <code>ruichis_sudoku_daily_history_v1</code>).</td>
          <td data-label="Duración">Persistente hasta borrado</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>ruichis_gym_*</code></td>
          <td data-label="Categoría">Esencial / Funcional</td>
          <td data-label="Mecanismo y Proveedor"><code>localStorage</code> (Ruichis Lab, solo local)</td>
          <td data-label="Finalidad">Guarda estadísticas locales, estado de sonido, mejores tiempos y autoguardado de partidas de Sudoku y Sopa de Letras (<code>ruichis_gym_stats</code>, <code>ruichis_gym_sound</code>, <code>ruichis_sudoku_*</code>, <code>ruichis_sopa_*</code>).</td>
          <td data-label="Duración">Persistente hasta borrado</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>_ga</code></td>
          <td data-label="Categoría">Analítica Opcional (Solo Opt-in)</td>
          <td data-label="Mecanismo y Proveedor">Cookie propia (Google Analytics 4)</td>
          <td data-label="Finalidad">Distingue sesiones de navegador para estadísticas agregadas de tráfico y rendimiento. Se instala <strong>únicamente</strong> si otorgas consentimiento expreso y GA4 está activo.</td>
          <td data-label="Duración">2 años (expiración inmediata al revocar)</td>
        </tr>
        <tr>
          <td data-label="Clave / Nombre"><code>_ga_&lt;container-id&gt;</code></td>
          <td data-label="Categoría">Analítica Opcional (Solo Opt-in)</td>
          <td data-label="Mecanismo y Proveedor">Cookie propia (Google Analytics 4)</td>
          <td data-label="Finalidad">Mantiene el estado de sesión y secuencia de eventos en GA4. Se instala <strong>únicamente</strong> si otorgas consentimiento expreso y GA4 está activo.</td>
          <td data-label="Duración">2 años (expiración inmediata al revocar)</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h2>4. Cómo Cambiar o Revocar tus Preferencias</h2>
  <p>Puedes modificar o revocar tu decisión en cualquier momento sin perder acceso a ningún libro, juego ni lección de curso. Usa el botón siguiente o el enlace <strong>Configurar Cookies</strong> en el pie de página de todo el sitio:</p>
  <p class="legal-doc-actions">
    <button type="button" class="btn-editorial primary" data-open-cookie-settings>Abrir Configuración de Cookies</button>
  </p>

  <h2>5. Control de Cookies y Almacenamiento desde tu Navegador</h2>
  <p>También puedes revisar, bloquear o eliminar cookies y <code>localStorage</code> directamente desde la configuración de tu navegador:</p>
  <ul>
    <li><strong>Google Chrome:</strong> Abre <em>Configuración &rarr; Privacidad y seguridad &rarr; Cookies de terceros</em> o <em>Eliminar datos de navegación</em>, o revisa el almacenamiento en <em>Configuración de sitios &rarr; Ver permisos y datos almacenados en sitios</em>.</li>
    <li><strong>Mozilla Firefox:</strong> Abre <em>Ajustes &rarr; Privacidad y seguridad &rarr; Cookies y datos del sitio</em> y selecciona <em>Administrar datos</em> o <em>Limpiar datos</em>.</li>
    <li><strong>Apple Safari:</strong> En macOS ve a <em>Safari &rarr; Ajustes &rarr; Privacidad &rarr; Gestionar datos de sitios web</em>; en iOS ve a <em>Ajustes &rarr; Safari &rarr; Avanzado &rarr; Datos de sitios web</em>.</li>
    <li><strong>Microsoft Edge:</strong> Abre <em>Configuración &rarr; Cookies y permisos del sitio &rarr; Administrar y eliminar cookies y datos del sitio &rarr; Ver todas las cookies y datos del sitio</em>.</li>
  </ul>
  <p>Ten en cuenta que borrar el almacenamiento local eliminará las partidas guardadas de Sudoku/Sopa de Letras, tus rachas locales, tu preferencia manual de tema y tu progreso y marcadores de los Cursos Gratis de IA en ese dispositivo.</p>

  <h2>6. Consultas y Documentación Legal Relacionada</h2>
  <p>Si tienes dudas sobre cookies o privacidad, escribe a <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>. También puedes consultar nuestra <a href="/legal/politica-de-privacidad.html">Política de Privacidad</a> y los <a href="/legal/terminos-y-condiciones.html">Términos de Uso</a>.</p>
</article>`
    }
  },

  // =========================================================================
  // 3. TERMS OF USE & LEGAL NOTICE / TÉRMINOS DE USO Y AVISO LEGAL
  // =========================================================================
  {
    id: 'terms',
    enPath: '/legal/terms.html',
    esPath: '/legal/terminos-y-condiciones.html',
    lastUpdated: EFFECTIVE_DATE_ISO,
    en: {
      title: 'Terms of Use & Legal Notice | Ruichis Lab',
      description:
        'Terms of Use, Intellectual Property, Free AI Courses educational disclaimer, and third-party store disclosures for Ruichis Lab (Bogotá, Colombia).',
      breadcrumbLabel: 'Terms of Use',
      kicker: 'TERMS OF USE & LEGAL NOTICE',
      h1: 'Terms of Use & Legal Notice',
      subtitle:
        'Publisher identification, intellectual property & academic citation rules, third-party store disclosures, educational disclaimers, and governing law.',
      bodyHtml: `<article class="legal-doc-shell ia-reader-article ia-markdown-body editorial-prose">
  <span class="section-kicker">TERMS OF USE &amp; LEGAL NOTICE</span>
  <h1>Terms of Use &amp; Legal Notice</h1>
  <p>By accessing or using <a href="https://ruichislab.com/">ruichislab.com</a> (the "Site"), including its Books Catalog, Mental Gym web games, software pages, and Free AI Courses (<a href="/courses/">/courses/</a>), you agree to these Terms of Use and Legal Notice. If you do not agree with these terms, please discontinue use of the Site.</p>
  ${metaStrip([
    { label: 'Effective Date', value: EFFECTIVE_DATE_EN },
    { label: 'Publisher', value: 'Ruichis Lab — Independent Studio' },
    { label: 'Domicile', value: 'Bogotá D.C., Republic of Colombia' },
    { label: 'Official Contact', value: '<a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>' }
  ])}

  <h2>1. Identification of the Publisher</h2>
  <p>This Site is published and operated by <strong>Ruichis Lab</strong>, an independent publishing studio and software engineering workshop based in <strong>Bogotá D.C., Colombia</strong>, dedicated to deep-focus books, print puzzle collections, privacy-first web and mobile games, and open technical education. Official contact address: <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <h2>2. Acceptable Use</h2>
  <p>You may browse, read, study, and play the interactive tools on this Site for lawful personal, educational, and non-commercial research purposes. You agree not to:</p>
  <ul>
    <li>Disrupt, overload, or attempt unauthorized access to the Site's hosting infrastructure or source delivery;</li>
    <li>Use automated mass-scraping tools to mirror or commercially resell full books, course lessons, puzzle generators, or artwork without prior written permission;</li>
    <li>Misrepresent affiliation with Ruichis Lab or strip copyright, attribution, or authorship notices from cited materials;</li>
    <li>Use the Site for any unlawful, fraudulent, or malicious purpose.</li>
  </ul>

  <h2>3. Intellectual Property &amp; Academic Citation Terms</h2>
  <p>Unless explicitly stated otherwise (for example, in specific open-source repositories published under their own license on GitHub), all original content on this Site — including books (<em>The Big Book of Sudoku</em>, <em>Asymmetric Productivity</em>, <em>Productividad Asimétrica</em>, <em>Herramientas Asimétricas</em>, and <em>100 Sopas de Letras</em> collections), cover designs, typography layouts, bespoke SVG iconography, Mental Gym game engines, software documentation, and the 30 bilingual lessons of <strong>Free AI Courses: From Zero to Research</strong> — is the exclusive intellectual property of <strong>Ruichis Lab</strong>, protected under Colombian copyright law (Ley 23 de 1982 and Andean Decision 351) and international treaties including the Berne Convention.</p>
  <h3>3.1 Educational &amp; Academic Citation Permission</h3>
  <p>Students, educators, researchers, and engineers are warmly permitted to quote reasonable excerpts, reference equations, and cite Free AI Courses lessons in lectures, papers, syllabi, and technical notes, <strong>provided clear attribution is included</strong> (author: Ruichis Lab, lesson title, publication year, and canonical URL — facilitated by the built-in BibTeX and APA citation tool on each lesson). Reproducing complete lessons, translating them for commercial distribution, or bundling them into paid courses or datasets requires prior written consent from <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <h2>4. External Third-Party Stores &amp; Platforms Disclosure</h2>
  <p>Ruichis Lab distributes print/eBook editions, mobile applications, desktop utilities, and open-source tools through independent third-party marketplaces and platforms, including <strong>Amazon Kindle Direct Publishing (Amazon KDP)</strong>, <strong>Google Play</strong>, <strong>Microsoft Store</strong>, <strong>itch.io</strong>, and <strong>GitHub</strong>.</p>
  <ul>
    <li>All commercial transactions, pricing, currency conversions, taxes, billing, shipping, digital delivery, and refund requests occur strictly on the respective third-party platform and are governed solely by that platform's terms of sale and privacy policy.</li>
    <li>Ruichis Lab does not process, store, or have access to your payment card details on <code>ruichislab.com</code>.</li>
    <li>Outbound links to third-party stores and peer-reviewed literature (such as arXiv, ACM, IEEE, NeurIPS, or publisher portals) are provided for convenience and scholarly traceability; Ruichis Lab is not responsible for the availability or policies of external websites.</li>
  </ul>

  <h2>5. Educational &amp; Technical Disclaimer</h2>
  <p>All content in <strong>Free AI Courses</strong>, strategy guides, software notes, mathematical derivations, and reference code snippets is published strictly for <strong>educational, scholarly, and informational purposes</strong>:</p>
  <ul>
    <li><strong>No Professional Advice:</strong> Nothing on this Site constitutes medical, clinical, diagnostic, legal, regulatory, tax, investment, or financial advice. Always consult qualified licensed professionals before making decisions in regulated domains.</li>
    <li><strong>Reference Code "As Is":</strong> Algorithmic implementations and PyTorch/NumPy examples are written for conceptual clarity and progressive pedagogy; you are solely responsible for auditing, testing, and securing any code adapted for production or safety-critical systems.</li>
  </ul>

  <h2>6. Availability &amp; Limitation of Liability</h2>
  <p>This Site, its free browser games, and its educational resources are provided on an <strong>"as is" and "as available"</strong> basis without warranties of any kind, whether express or implied, including merchantability, fitness for a particular purpose, or uninterrupted availability.</p>
  <p>To the maximum extent permitted by applicable law, Ruichis Lab shall not be liable for any indirect, incidental, special, consequential, or punitive damages, loss of profits, or loss of browser-local game/bookmark data arising from device failure, browser cache resets, or inability to access the Site.</p>

  <h2>7. Governing Law &amp; Jurisdiction</h2>
  <p>These Terms of Use and Legal Notice are governed by and construed in accordance with the laws of the <strong>Republic of Colombia</strong>. Any dispute arising out of or relating to the Site shall be submitted to the competent courts of <strong>Bogotá D.C., Colombia</strong>, <strong>without prejudice to mandatory consumer protection and data privacy rights</strong> granted to visitors under the non-waivable laws of their country or state of residence.</p>

  <h2>8. Amendments &amp; Contact</h2>
  <p>Ruichis Lab reserves the right to revise these Terms at any time to reflect new publications, software releases, or legal requirements. Updated versions take effect upon posting with an updated Effective Date. For licensing, copyright, or legal inquiries, contact <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <p class="legal-doc-actions">
    <a href="/legal/privacy-policy.html" class="btn-editorial outline">Privacy Policy</a>
    <a href="/legal/cookies.html" class="btn-editorial outline">Cookie Policy</a>
    <a href="/contact/" class="btn-editorial outline">Contact Studio</a>
  </p>
</article>`
    },
    es: {
      title: 'Términos de Uso y Aviso Legal | Ruichis Lab',
      description:
        'Términos de Uso, propiedad intelectual, descargo educativo de Cursos Gratis de IA y avisos de tiendas externas de Ruichis Lab (Bogotá, Colombia).',
      breadcrumbLabel: 'Términos de Uso',
      kicker: 'TÉRMINOS DE USO Y AVISO LEGAL',
      h1: 'Términos de Uso y Aviso Legal',
      subtitle:
        'Identificación del editor, propiedad intelectual y citación académica, aviso de tiendas externas, descargo educativo y ley aplicable.',
      bodyHtml: `<article class="legal-doc-shell ia-reader-article ia-markdown-body editorial-prose">
  <span class="section-kicker">TÉRMINOS DE USO Y AVISO LEGAL</span>
  <h1>Términos de Uso y Aviso Legal</h1>
  <p>Al acceder o utilizar <a href="https://ruichislab.com/es/">ruichislab.com</a> (el «Sitio»), incluyendo su catálogo de libros, el Gimnasio Mental web, las páginas de software y los Cursos Gratis de IA (<a href="/cursos/">/cursos/</a>), aceptas estos Términos de Uso y Aviso Legal. Si no estás de acuerdo con alguna disposición, te solicitamos abstenerte de utilizar el Sitio.</p>
  ${metaStrip([
    { label: 'Fecha de Vigencia', value: EFFECTIVE_DATE_ES },
    { label: 'Editor', value: 'Ruichis Lab — Estudio Independiente' },
    { label: 'Domicilio', value: 'Bogotá D.C., República de Colombia' },
    { label: 'Contacto Oficial', value: '<a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>' }
  ])}

  <h2>1. Identificación del Editor</h2>
  <p>Este Sitio es publicado y operado por <strong>Ruichis Lab</strong>, estudio independiente de publicación editorial e ingeniería de software radicado en <strong>Bogotá D.C., Colombia</strong>, dedicado a libros de foco profundo, cuadernos de pasatiempos, juegos web y móviles enfocados en la privacidad y divulgación técnica avanzada. Correo electrónico oficial: <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <h2>2. Uso Aceptable del Sitio</h2>
  <p>Puedes consultar, leer, estudiar y disfrutar las herramientas interactivas del Sitio para fines personales, educativos y de investigación lícitos. Te comprometes a no:</p>
  <ul>
    <li>Interferir, sobrecargar o intentar accesos no autorizados sobre la infraestructura de alojamiento o entrega del Sitio;</li>
    <li>Emplear sistemas automatizados de extracción masiva (<em>scraping</em>) para replicar o comercializar libros, lecciones completas, motores de juego o material gráfico sin autorización previa y por escrito;</li>
    <li>Suplantar representación de Ruichis Lab o eliminar avisos de autoría, derechos de autor o atribución;</li>
    <li>Utilizar el Sitio para fines ilícitos, fraudulentos o perjudiciales para terceros.</li>
  </ul>

  <h2>3. Propiedad Intelectual y Citación Académica</h2>
  <p>Salvo indicación expresa en contrario (como repositorios de código abierto publicados bajo su propia licencia en GitHub), todos los contenidos originales del Sitio —incluyendo libros (<em>The Big Book of Sudoku</em>, <em>Asymmetric Productivity</em>, <em>Productividad Asimétrica</em>, <em>Herramientas Asimétricas</em> y la colección <em>100 Sopas de Letras</em>), portadas, diseño editorial, iconografía SVG, motores del Gimnasio Mental, documentación de software y las 30 lecciones bilingües de <strong>Cursos Gratis de IA: De Cero a Investigación</strong>— son propiedad intelectual de <strong>Ruichis Lab</strong>, protegidos por la Ley 23 de 1982 de Colombia, la Decisión Andina 351 y convenios internacionales como el Convenio de Berna.</p>
  <h3>3.1 Permiso de Citación Educativa y Académica</h3>
  <p>Estudiantes, docentes, investigadores e ingenieros pueden citar extractos breves, fórmulas y referencias de los Cursos Gratis de IA en clases, artículos, programas académicos y notas técnicas <strong>siempre que se incluya atribución clara</strong> (autor: Ruichis Lab, título de la lección, año y URL canónica, disponible en un clic mediante nuestra herramienta de citación BibTeX y APA). La reproducción íntegra de lecciones, su redistribución comercial o incorporación en cursos de pago requiere autorización escrita previa de <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <h2>4. Aviso sobre Tiendas y Plataformas de Terceros</h2>
  <p>Ruichis Lab distribuye sus libros impresos y digitales, aplicaciones móviles, utilidades de escritorio y proyectos abiertos mediante plataformas independientes de terceros: <strong>Amazon Kindle Direct Publishing (Amazon KDP)</strong>, <strong>Google Play</strong>, <strong>Microsoft Store</strong>, <strong>itch.io</strong> y <strong>GitHub</strong>.</p>
  <ul>
    <li>Toda compra, precio, impuesto, facturación, envío físico, entrega digital y política de devoluciones se tramita exclusivamente en la tienda correspondiente bajo sus propios términos y políticas de privacidad.</li>
    <li>Ruichis Lab no recopila ni procesa datos de tarjetas de pago en <code>ruichislab.com</code>.</li>
    <li>Los enlaces externos a tiendas y literatura científica revisada por pares (como arXiv, ACM, IEEE o portales editoriales) se ofrecen como referencia; Ruichis Lab no controla la disponibilidad ni las políticas de dichos sitios externos.</li>
  </ul>

  <h2>5. Descargo Educativo y Técnico</h2>
  <p>El contenido de <strong>Cursos Gratis de IA</strong>, guías de estrategia, notas de software, derivaciones matemáticas y fragmentos de código se publica exclusivamente con fines <strong>educativos, académicos e informativos</strong>:</p>
  <ul>
    <li><strong>No Constituye Asesoría Profesional:</strong> Ningún texto del Sitio constituye asesoría médica, clínica, jurídica, regulatoria, tributaria ni financiera. Consulta siempre a profesionales habilitados antes de tomar decisiones en ámbitos regulados.</li>
    <li><strong>Código de Referencia «Tal Cual»:</strong> Los ejemplos en PyTorch o NumPy buscan claridad pedagógica; cualquier adaptación a entornos productivos o críticos de seguridad requiere auditoría, validación y pruebas independientes bajo tu exclusiva responsabilidad.</li>
  </ul>

  <h2>6. Disponibilidad y Limitación de Responsabilidad</h2>
  <p>Este Sitio, sus juegos web gratuitos y sus materiales educativos se ofrecen <strong>«tal cual» y «según disponibilidad»</strong>, sin garantías expresas o implícitas de continuidad ininterrumpida o idoneidad para un propósito particular.</p>
  <p>En la máxima medida permitida por la ley aplicable, Ruichis Lab no será responsable por daños indirectos, incidentales, consecuenciales o pérdida de datos locales almacenados en el navegador derivados de fallos del dispositivo, limpieza de caché o indisponibilidad temporal de red.</p>

  <h2>7. Ley Aplicable y Jurisdicción</h2>
  <p>Estos Términos de Uso y Aviso Legal se rigen por las leyes de la <strong>República de Colombia</strong>. Toda controversia derivada del uso del Sitio se someterá a los jueces y tribunales competentes de <strong>Bogotá D.C., Colombia</strong>, <strong>sin perjuicio de los derechos irrenunciables de protección al consumidor y protección de datos</strong> que correspondan a los visitantes según la legislación imperativa de su país o estado de residencia.</p>

  <h2>8. Modificaciones y Contacto</h2>
  <p>Ruichis Lab podrá actualizar estos Términos cuando incorpore nuevas publicaciones, herramientas o cambios legales, reflejando siempre la nueva Fecha de Vigencia en el encabezado. Para licencias, propiedad intelectual o consultas legales, escribe a <a href="mailto:contacto@ruichislab.com">contacto@ruichislab.com</a>.</p>

  <p class="legal-doc-actions">
    <a href="/legal/politica-de-privacidad.html" class="btn-editorial outline">Política de Privacidad</a>
    <a href="/legal/politica-de-cookies.html" class="btn-editorial outline">Política de Cookies</a>
    <a href="/contacto/" class="btn-editorial outline">Contacto</a>
  </p>
</article>`
    }
  }
];

module.exports = { pages };
