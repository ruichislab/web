// src/js/catalogo-datos.js
// Bilingual Catalog of Books, Mobile Apps, and Software — Ruichis Lab (UMD: Browser + Node.js)

(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
  if (typeof root !== 'undefined') {
    root.RUICHIS_CATALOGO = api;
    root.RUICHIS_APPS = api.apps;
  }
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';

  const editorialInfo = {
    nombre: 'Ruichis Lab',
    ciudad: 'Bogota, Colombia',
    ciudadEs: 'Bogotá, Colombia',
    email: 'contacto@ruichislab.com',
    amazonAuthorSearch: 'https://www.amazon.com/s?k=Ruichis+Lab',
    googlePlayUrl: 'https://play.google.com/store/apps/details?id=com.ruichislab.juegosmentales',
    microsoftStoreUrl: 'https://apps.microsoft.com/detail/9p7kdpdpzm47?hl=es-ES&gl=CO',
    githubUrl: 'https://github.com/ruichislab/',
    itchUrl: 'https://ruichislab.itch.io/ruichis-lab-juegos-mentales'
  };

  const libros = [
    // 1. THE BIG BOOK OF SUDOKU (NEW — ENGLISH EDITION)
    {
      id: 'the-big-book-of-sudoku',
      asin: 'B0HT2HJG9D',
      amazonUrl: 'https://www.amazon.com/dp/B0HT2HJG9D',
      portada: '/src/assets/covers/the-big-book-of-sudoku.jpg',
      categoria: 'pasatiempos',
      idiomaBadge: 'EN',
      destacado: true,
      juegoRelacionado: { tipo: 'sudoku', dificultad: 'medio' },
      en: {
        titulo: 'The Big Book of Sudoku',
        subtitulo: 'Letters & Challenges Collection - 320 Progressive Puzzles - Easy to Expert (4 Levels)',
        descripcionCorta: '320 progressive Sudoku puzzles across 4 difficulty levels (Easy to Expert), 2 per page in a large easy-to-read format with full solutions and a strategy guide.',
        autor: 'Ruichis Lab',
        sello: 'Letters & Challenges Collection',
        categoriaLabel: 'Letters & Challenges Collection',
        idioma: 'English',
        formato: 'Paperback - Large Easy-to-Read Format - 2 Puzzles Per Page',
        paginas: '320 Puzzles - Full Solutions - Strategy Guide',
        badgeEspecial: '320 PUZZLES - ASIN: B0HT2HJG9D',
        sinopsis: 'Looking for a calm, screen-free way to relax, stay mentally sharp, and enjoy hours of rewarding logic? The Big Book of Sudoku brings together 320 carefully crafted puzzles progressing across four difficulty levels from Easy to Expert. Designed with a large, easy-to-read two-puzzles-per-page layout, a practical Strategy Guide, and complete solutions at the back, it suits beginners, seasoned enthusiasts, adults, and seniors alike.',
        caracteristicas: [
          '320 progressive Sudoku puzzles spanning 4 difficulty levels: Easy, Medium, Hard, and Expert.',
          'Large, easy-to-read print layout with 2 puzzles per page for comfortable solving without eye strain.',
          'Complete solution key at the back of the book plus an introductory Strategy Guide.',
          'Ideal for building concentration, logical reasoning, and problem-solving skills screen-free.',
          'Great companion for travel, quiet afternoons, daily brain training, or gifting to puzzle lovers.',
          'Available worldwide on Amazon (ASIN: B0HT2HJG9D).'
        ],
        extractoTitulo: 'Inside the Letters & Challenges Edition',
        extracto: 'Sudoku is more than a pastime. Moving steadily from Easy warm-ups to Expert grids builds sustained attention, reduces stress, and turns twenty quiet minutes a day into genuine screen-free mental training.'
      },
      es: {
        titulo: 'The Big Book of Sudoku',
        subtitulo: 'Letters & Challenges Collection - 320 Sudokus Progresivos - Fácil a Experto (4 Niveles)',
        descripcionCorta: '320 Sudokus progresivos en 4 niveles de dificultad (Fácil a Experto), 2 por página en formato grande fácil de leer, con soluciones completas y guía de estrategia. Edición en inglés.',
        autor: 'Ruichis Lab',
        sello: 'Letters & Challenges Collection',
        categoriaLabel: 'Colección Letras y Retos',
        idioma: 'Inglés (Universal numérico)',
        formato: 'Tapa Blanda - Formato Grande - 2 Sudokus por Página',
        paginas: '320 Sudokus - Soluciones - Guía de Estrategia',
        badgeEspecial: '320 PUZZLES - ASIN: B0HT2HJG9D',
        sinopsis: 'Una colección pensada para desconectarse de las pantallas, relajar la mente y mantener el pensamiento lógico afilado. The Big Book of Sudoku reúne 320 tableros progresivos repartidos en 4 niveles (Fácil, Medio, Difícil y Experto), presentados en formato grande con 2 sudokus por página, guía de estrategia y solucionario completo al final. Aunque la edición está en inglés, el Sudoku es un reto numérico universal apto para jugadores de cualquier idioma.',
        caracteristicas: [
          '320 Sudokus progresivos organizados en 4 niveles: Fácil, Medio, Difícil y Experto.',
          'Formato grande y fácil de leer con 2 tableros por página para resolver sin fatiga visual.',
          'Incluye guía de estrategia inicial y solucionario completo en la parte final.',
          'Ideal para mejorar la concentración, la deducción lógica y el foco lejos de las pantallas.',
          'Perfecto para viajes, tardes tranquilas, entrenamiento diario o como regalo.',
          'Disponible en Amazon (ASIN: B0HT2HJG9D).'
        ],
        extractoTitulo: 'Presentación de la edición en papel',
        extracto: 'El Sudoku es mucho más que un pasatiempo. Avanzar de forma progresiva desde tableros fáciles hasta retos de nivel experto entrena la atención sostenida, reduce el ruido mental y convierte veinte minutos al día en un verdadero ejercicio lógico sin pantallas.'
      }
    },

    // 2. ASYMMETRIC PRODUCTIVITY (ENGLISH EDITION)
    {
      id: 'asymmetric-productivity-en',
      asin: 'B0HJ42QFCV',
      amazonUrl: 'https://www.amazon.com/dp/B0HJ42QFCV',
      portada: '/src/assets/covers/asymmetric-productivity-en.jpg',
      categoria: 'productividad',
      idiomaBadge: 'EN',
      destacado: true,
      pairBookId: 'productividad-asimetrica-es',
      juegoRelacionado: { tipo: 'sudoku', dificultad: 'dificil' },
      en: {
        titulo: 'Asymmetric Productivity',
        subtitulo: 'The Art of Doing in Two Hours What Takes Others a Week',
        descripcionCorta: 'The international English edition on cognitive leverage, autonomous workflows, and eliminating attentional residue for high-output creators.',
        autor: 'Ruichis Lab',
        sello: 'Ruichis Lab',
        categoriaLabel: 'Asymmetric Productivity',
        idioma: 'English',
        formato: 'Kindle eBook & Paperback (5" x 8")',
        paginas: 'Pocket Edition 5" x 8"',
        badgeEspecial: 'ASIN: B0HJ42QFCV',
        sinopsis: "The English edition of Ruichis Lab's manifesto on cognitive leverage. Discover how high-output engineers, writers, and independent creators replace linear grind with asymmetric execution systems, cognitive isolation protocols, and autonomous workflows.",
        caracteristicas: [
          'Full English edition crafted for global professionals, builders, and independent creators.',
          'Includes the 2-Hour Deep Execution Protocol and Asymmetric Leverage Matrix.',
          'Eliminates productivity theater and attentional residue through modular workflow design.',
          'Available worldwide in Kindle eBook and 5" x 8" Paperback (ASIN: B0HJ42QFCV).'
        ],
        extractoTitulo: 'Excerpt - The Asymmetric Leverage Principle',
        extracto: 'In knowledge work, output is never proportional to hours logged. Two hours of uninterrupted architectural clarity, amplified by the right cognitive tools, routinely outperforms forty hours of fragmented, reactive busywork.'
      },
      es: {
        titulo: 'Asymmetric Productivity',
        subtitulo: 'The Art of Doing in Two Hours What Takes Others a Week (Edición en Inglés)',
        descripcionCorta: 'Edición internacional en inglés sobre apalancamiento cognitivo, flujos autónomos y eliminación del residuo atencional para creadores de alto impacto.',
        autor: 'Ruichis Lab',
        sello: 'Ruichis Lab',
        categoriaLabel: 'Productividad Asimétrica',
        idioma: 'Inglés',
        formato: 'Kindle eBook y Tapa Blanda (5" x 8")',
        paginas: 'Edición Bolsillo 5" x 8"',
        badgeEspecial: 'ASIN: B0HJ42QFCV',
        sinopsis: 'La edición en inglés del manifiesto de Ruichis Lab sobre apalancamiento cognitivo. Descubre cómo ingenieros, escritores y creadores independientes sustituyen el desgaste lineal por sistemas de ejecución asimétrica, protocolos de aislamiento cognitivo y flujos de trabajo autónomos.',
        caracteristicas: [
          'Edición completa en inglés diseñada para profesionales y creadores globales.',
          'Incluye el Protocolo de Ejecución Profunda de 2 horas y la Matriz de Apalancamiento Asimétrico.',
          'Disponible internacionalmente en Kindle eBook y Tapa Blanda 5" x 8" (ASIN: B0HJ42QFCV).'
        ],
        extractoTitulo: 'Extracto - The Asymmetric Leverage Principle',
        extracto: 'En el trabajo de conocimiento, el impacto real nunca es proporcional a las horas frente a la pantalla. Dos horas de claridad arquitectónica sin interrupciones superan con creces cuarenta horas de trabajo reactivo y fragmentado.'
      }
    },

    // 3. PRODUCTIVIDAD ASIMETRICA (SPANISH EDITION)
    {
      id: 'productividad-asimetrica-es',
      asin: 'B0HD2MY2HN',
      amazonUrl: 'https://www.amazon.com/dp/B0HD2MY2HN',
      portada: '/src/assets/covers/productividad-asimetrica-es.jpg',
      portadaAlternativa: '/src/assets/covers/herramientas-asimetricas.jpg',
      categoria: 'productividad',
      idiomaBadge: 'ES',
      destacado: true,
      pairBookId: 'asymmetric-productivity-en',
      juegoRelacionado: { tipo: 'sudoku', dificultad: 'medio' },
      en: {
        titulo: 'Productividad Asimétrica',
        subtitulo: 'Spanish Edition - The Art of Doing in Two Hours What Takes Others a Week',
        descripcionCorta: 'Deep cognitive isolation, algorithmic leverage, and modular systems to multiply impact inside 120-minute focus blocks. Spanish edition.',
        autor: 'Ruichis Lab',
        sello: 'Ruichis Lab',
        categoriaLabel: 'Asymmetric Productivity',
        idioma: 'Spanish',
        formato: 'Kindle eBook & Paperback (5" x 8")',
        paginas: 'Pocket Edition 5" x 8"',
        badgeEspecial: 'ASIN: B0HD2MY2HN',
        sinopsis: 'Most traditional productivity systems were built for the industrial era: they measure hours in front of a screen instead of real impact. Productividad Asimétrica (Spanish edition) explains how to combine deep cognitive isolation, technological leverage, and systems design to compress weeks of fragmented effort into focused two-hour blocks.',
        caracteristicas: [
          'Architecture of 120-minute deep-focus blocks free from attentional residue.',
          'Asymmetric leverage through automation, modular templates, and AI workflows.',
          'Systematic elimination of productivity theater and operational friction.',
          'Spanish edition available on Amazon (ASIN: B0HD2MY2HN).'
        ],
        extractoTitulo: 'Chapter 1: The Linear Lie of Time (Translated Excerpt)',
        extracto: 'The average worker is not exhausted by the complexity of their ideas, but by the friction of their environment. Every notification, context switch, and open tab charges a neurobiological tax called attention residue. Asymmetric productivity is not about running faster inside the maze; it is about building a catapult outside of it.'
      },
      es: {
        titulo: 'Productividad Asimétrica',
        subtitulo: 'El arte de hacer en dos horas lo que a otros les lleva una semana',
        descripcionCorta: 'Aislamiento cognitivo profundo, apalancamiento algorítmico y sistemas modulares para multiplicar el impacto en bloques de 120 minutos.',
        autor: 'Ruichis Lab',
        sello: 'Ruichis Lab',
        categoriaLabel: 'Productividad Asimétrica',
        idioma: 'Español',
        formato: 'Kindle eBook y Tapa Blanda (5" x 8")',
        paginas: 'Formato Bolsillo 5" x 8"',
        badgeEspecial: 'ASIN: B0HD2MY2HN',
        sinopsis: 'La mayoría de los sistemas de productividad tradicionales están diseñados para la era industrial: miden horas frente a una pantalla en lugar de impacto real. Productividad Asimétrica expone cómo combinar aislamiento cognitivo profundo, apalancamiento tecnológico y diseño de sistemas para comprimir semanas de trabajo fragmentado en bloques de ejecución de dos horas.',
        caracteristicas: [
          'Arquitectura de bloques de foco profundo de 120 minutos sin residuo atencional.',
          'Apalancamiento asimétrico mediante automatización, plantillas modulares y flujos de IA.',
          'Eliminación sistemática del teatro de la productividad y la fricción operativa.',
          'Edición en Español disponible en Amazon (ASIN: B0HD2MY2HN).'
        ],
        extractoTitulo: 'Capítulo 1: La Mentira Lineal del Tiempo',
        extracto: 'El trabajador promedio no está agotado por la complejidad de sus ideas, sino por la fricción de su entorno. Cada notificación, cada cambio de contexto y cada pestaña abierta cobra un impuesto neurobiológico que llamamos residuo de atención. La productividad asimétrica no consiste en correr más rápido dentro del laberinto; consiste en diseñar una catapulta fuera de él.'
      }
    },

    // 4. 100 GRANDES SOPAS DE LETRAS DE CULTURA GENERAL
    {
      id: 'sopas-cultura-general',
      asin: null,
      amazonUrl: 'https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Cultura+General+Ruichis+Lab',
      portada: '/src/assets/covers/100-sopas-cultura-general.jpg',
      portadaWrap: '/src/assets/covers/100-sopas-cultura-wrap.jpg',
      categoria: 'pasatiempos',
      idiomaBadge: 'ES',
      destacado: true,
      juegoRelacionado: { tipo: 'sopa', tema: 'cultura_historia' },
      en: {
        titulo: '100 Grandes Sopas de Letras de Cultura General',
        subtitulo: 'Letters & Challenges Collection (Vol. I) - History - Science - Art - Geography - Philosophy (Spanish Edition)',
        descripcionCorta: '100 themed Spanish word search puzzles with 1,200 curated words hidden in 8 directions. Pocket format with clear typography and full solutions.',
        autor: 'Ruichis Lab',
        sello: 'Letters & Challenges Collection',
        categoriaLabel: 'Letters & Challenges Collection',
        idioma: 'Spanish',
        formato: 'Pocket Edition 5" x 8" - 132 pages',
        paginas: '132 pages - Clear Type',
        badgeEspecial: 'VOLUME I - 1,200 WORDS',
        sinopsis: 'Challenge your mind and expand your Spanish vocabulary across 100 themed word search grids hidden in 8 directions. Spanning great historical civilizations, scientific milestones, world art, geography, and philosophical movements.',
        caracteristicas: [
          '100 unique themed challenges with 12 words per grid (1,200 cultural terms).',
          'Words placed in all 8 directions: horizontal, vertical, diagonal, and reversed.',
          'Compact 5" x 8" pocket edition (132 pages) with high-contrast, easy-to-read letters.',
          'Full solution key included at the back of the book.'
        ],
        extractoTitulo: 'From Volume I (Translated)',
        extracto: 'Training sustained attention in an era of digital fragmentation is an act of cognitive resistance. Each of the 100 grids in this first volume is built as an expedition through human knowledge: History, Science, Art, Geography, and Philosophy.'
      },
      es: {
        titulo: '100 Grandes Sopas de Letras de Cultura General',
        subtitulo: 'Colección Letras y Retos (Vol. I) - Historia - Ciencia - Arte - Geografía - Filosofía',
        descripcionCorta: '100 desafíos temáticos únicos con 1.200 palabras seleccionadas en 8 direcciones dinámicas. Formato bolsillo con letra clara y soluciones al final.',
        autor: 'Ruichis Lab',
        sello: 'Colección Letras y Retos',
        categoriaLabel: 'Colección Letras y Retos',
        idioma: 'Español',
        formato: 'Edición Bolsillo 5" x 8" - 132 págs.',
        paginas: '132 páginas - Letra Clara',
        badgeEspecial: 'VOLUMEN I - 1.200 PALABRAS',
        sinopsis: 'Desafía tu mente y amplía tu vocabulario con 100 tableros temáticos cuidadosamente diseñados en 8 direcciones. Desde las grandes civilizaciones de la historia y los hitos de la ciencia hasta el arte universal, la geografía del mundo y las corrientes filosóficas.',
        caracteristicas: [
          '100 desafíos temáticos únicos con 12 palabras por tablero (1.200 términos culturales).',
          'Palabras distribuidas en 8 direcciones: horizontal, vertical, diagonal e invertidas.',
          'Edición de bolsillo 5" x 8" (132 páginas) con tipografía de letra clara y alto contraste.',
          'Incluye solucionario completo en la sección final del libro.'
        ],
        extractoTitulo: 'Presentación de la Colección Letras y Retos (Vol. I)',
        extracto: 'Entrenar la atención sostenida en una época dominada por la fragmentación digital es un acto de resistencia cognitiva. Cada uno de los 100 tableros de este primer volumen ha sido construido como una expedición por el saber humano: Historia, Ciencia, Arte, Geografía y Filosofía.'
      }
    },

    // 5. 100 GRANDES SOPAS DE LETRAS DE BIOLOGIA
    {
      id: 'sopas-biologia',
      asin: null,
      amazonUrl: 'https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Biologia+Ruichis+Lab',
      portada: '/src/assets/covers/100-sopas-biologia.jpg',
      portadaWrap: '/src/assets/covers/100-sopas-biologia-wrap.jpg',
      categoria: 'pasatiempos',
      idiomaBadge: 'ES',
      destacado: true,
      juegoRelacionado: { tipo: 'sopa', tema: 'biologia_celula' },
      en: {
        titulo: '100 Grandes Sopas de Letras de Biología',
        subtitulo: 'Letters & Challenges Collection (Vol. II) - Cell Biology - Genetics - Botany - Zoology - Evolution (Spanish Edition)',
        descripcionCorta: '100 specialized biology word searches in Spanish featuring 1,200 rigorous life-science terms in comfortable, eye-friendly grids.',
        autor: 'Ruichis Lab',
        sello: 'Letters & Challenges Collection',
        categoriaLabel: 'Letters & Challenges Collection',
        idioma: 'Spanish',
        formato: 'Pocket Edition 5" x 8" - 132 pages',
        paginas: '132 pages - Clear Type',
        badgeEspecial: 'VOLUME II - LIFE SCIENCES',
        sinopsis: 'Explore the foundations of the life sciences while sharpening visual scanning and vocabulary. Volume II of the Letters & Challenges Collection gathers 1,200 essential Spanish terms from cellular biology, molecular genetics, botany, zoology, ecology, and evolution.',
        caracteristicas: [
          '100 themed puzzles dedicated to biological sciences and nature (1,200 terms).',
          'Built for students, educators, science readers, and Spanish puzzle enthusiasts.',
          'Compact 5" x 8" edition (132 pages) with crisp typography and full solutions.'
        ],
        extractoTitulo: 'From Volume II: The Lexicon of Life (Translated)',
        extracto: 'When scanning for terms like mitochondria, ribosome, chromosome, photosynthesis, or phylogeny inside interwoven grids, the brain simultaneously reinforces visual memory, spelling precision, and conceptual mastery of biology.'
      },
      es: {
        titulo: '100 Grandes Sopas de Letras de Biología',
        subtitulo: 'Colección Letras y Retos (Vol. II) - Célula - Genética - Botánica - Zoología - Evolución',
        descripcionCorta: '100 desafíos especializados en las ciencias de la vida. 1.200 términos científicos rigurosos en matrices cómodas sin fatiga visual.',
        autor: 'Ruichis Lab',
        sello: 'Colección Letras y Retos',
        categoriaLabel: 'Colección Letras y Retos',
        idioma: 'Español',
        formato: 'Edición Bolsillo 5" x 8" - 132 págs.',
        paginas: '132 páginas - Letra Clara',
        badgeEspecial: 'VOLUMEN II - CIENCIAS BIOLÓGICAS',
        sinopsis: 'Explora los fundamentos de las ciencias de la vida mientras ejercitas tu agilidad mental. El Volumen II de la Colección Letras y Retos reúne 1.200 términos esenciales de biología celular, genética molecular, botánica, zoología, ecología y evolución.',
        caracteristicas: [
          '100 desafíos temáticos dedicados a las ciencias biológicas y la naturaleza (1.200 palabras).',
          'Ideal para estudiantes, docentes, lectores científicos y amantes de los retos mentales.',
          'Formato compacto 5" x 8" de 132 páginas con diseño limpio de letra clara y soluciones incluidas.'
        ],
        extractoTitulo: 'Introducción al Volumen II: El Léxico de la Vida',
        extracto: 'Al rastrear términos como mitocondria, ribosoma, cromosoma, fotosíntesis o filogenia entre las letras entrelazadas, el cerebro refuerza simultáneamente la memoria visual, la precisión ortográfica y el dominio conceptual de la biología.'
      }
    }
  ];

  const apps = {
    juegosMentales: {
      id: 'ruichis-lab-mental-games',
      packageName: 'com.ruichislab.juegosmentales',
      googlePlayUrl: 'https://play.google.com/store/apps/details?id=com.ruichislab.juegosmentales',
      itchUrl: 'https://ruichislab.itch.io/ruichis-lab-juegos-mentales',
      version: '1.0.0',
      size: '~6 MB',
      languages: ['ES', 'EN', 'PT', 'FR', 'DE'],
      screenshots: [
        {
          src: '/src/assets/apps/juegos-mentales-menu.jpg',
          altEn: 'Ruichis Lab: Mental Games main menu showing 3D Chess, 3D Checkers, Sudoku Pro, and Word Search',
          altEs: 'Menú principal de Ruichis Lab: Juegos mentales con Ajedrez 3D, Damas 3D, Sudoku Pro y Sopa de Letras',
          captionEn: 'Main Hub - 4 classic games, 5 languages, 100% offline',
          captionEs: 'Menú principal - 4 juegos clásicos, 5 idiomas y 100% sin conexión'
        },
        {
          src: '/src/assets/apps/juegos-mentales-chess-3d.jpg',
          altEn: '3D Chess marble board in Ruichis Lab: Mental Games Android app',
          altEs: 'Tablero de Ajedrez 3D en mármol dentro de la app Ruichis Lab: Juegos mentales',
          captionEn: '3D Chess - Three.js marble board, tactical AI & hints',
          captionEs: 'Ajedrez 3D - Tablero Three.js en mármol, IA táctica y pistas'
        },
        {
          src: '/src/assets/apps/juegos-mentales-sudoku-pro.jpg',
          altEn: 'Sudoku Pro expert board inside Ruichis Lab: Mental Games Android app',
          altEs: 'Tablero de Sudoku Pro en nivel Experto dentro de la app Ruichis Lab: Juegos mentales',
          captionEn: 'Sudoku Pro - 4 levels, daily challenge, notes & timer',
          captionEs: 'Sudoku Pro - 4 niveles, reto diario, notas y cronómetro'
        }
      ],
      games: [
        {
          icon: 'chess-knight',
          badge: '3D',
          en: {
            title: '3D Chess',
            desc: 'Interactive Three.js 3D board with multiple visual themes (Wood, Marble, Cyberpunk, Crystal), tactical AI up to Grandmaster level, move hints, undo, and algebraic notation.'
          },
          es: {
            title: 'Ajedrez 3D',
            desc: 'Tablero 3D interactivo con motor Three.js, múltiples temas visuales (Madera, Mármol, Cyberpunk y Cristal), IA táctica hasta nivel Gran Maestro, pistas, deshacer y notación algebraica.'
          }
        },
        {
          icon: 'checkers',
          badge: '3D',
          en: {
            title: '3D Checkers',
            desc: 'Classic tabletop strategy rendered in a 3D scene with multiple-capture rules, smooth touch controls, and challenging tactical AI.'
          },
          es: {
            title: 'Damas 3D',
            desc: 'El clásico juego de mesa en escenario 3D con reglas de captura múltiple, controles táctiles fluidos e IA táctica desafiante.'
          }
        },
        {
          icon: 'grid-sudoku',
          badge: 'PRO',
          en: {
            title: 'Sudoku Pro',
            desc: 'Minimalist 9x9 grid with guaranteed unique solutions, 4 difficulty levels (Easy to Expert), Daily Challenge, streak tracking, pencil notes, and mistake counter.'
          },
          es: {
            title: 'Sudoku Pro',
            desc: 'Tablero minimalista 9x9 con solución única garantizada, 4 niveles (Fácil a Experto), Reto Diario, rachas, notas a lápiz y contador de errores.'
          }
        },
        {
          icon: 'search-grid',
          badge: 'PRO',
          en: {
            title: 'Word Search',
            desc: 'Dynamic 8-direction grids with Daily Challenge and full support across 5 languages: Spanish, English, Portuguese, French, and German.'
          },
          es: {
            title: 'Sopa de Letras',
            desc: 'Tableros dinámicos en 8 direcciones con Reto Diario y soporte completo en 5 idiomas: español, inglés, portugués, francés y alemán.'
          }
        }
      ]
    },
    ruichisLock: {
      microsoftStoreUrl: 'https://apps.microsoft.com/detail/9p7kdpdpzm47?hl=es-ES&gl=CO'
    },
    bookRanker: {
      privacyMdPath: '/src/privacy.md'
    }
  };

  return {
    editorialInfo: editorialInfo,
    libros: libros,
    apps: apps
  };
});
