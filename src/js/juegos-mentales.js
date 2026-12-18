// src/js/juegos-mentales.js
// Gimnasio Mental Ruichis Lab — Suite Cognitiva: Sopas de Letras Pro (8 Direcciones) & Sudoku Maestro 9x9

(function () {
  const PAGE_LANG = (typeof document !== "undefined" && document.documentElement && document.documentElement.lang === "en") ? "en" : "es";
  const IS_EN = PAGE_LANG === "en";
  const iconSvg = (name, cls) => (window.RuichisIcons && typeof window.RuichisIcons.svg === "function")
    ? window.RuichisIcons.svg(name, cls || "rl-icon-sm")
    : "";

  const I18N = {
    dayOne: IS_EN ? "Day" : "Día",
    dayMany: IS_EN ? "Days" : "Días",
    dayLowerOne: IS_EN ? "day" : "día",
    dayLowerMany: IS_EN ? "days" : "días",
    soundOn: IS_EN ? "Sound: ON" : "Sonido: ON",
    soundOff: IS_EN ? "Sound: OFF" : "Sonido: OFF",
    zenEnter: IS_EN ? "Focus Mode" : "Modo Zen",
    zenExit: IS_EN ? "Exit Focus" : "Salir de Modo Zen",
    wordsToFind: (n) => IS_EN ? `Words to Find (${n})` : `Palabras a Encontrar (${n})`,
    dailySopaBar: IS_EN
      ? "<strong>Daily Puzzle</strong>: the same grid and words for everyone today. Drag or click start and end letters."
      : "<strong>Sopa del Día</strong>: mismo tablero y palabras para toda la comunidad hoy. Arrastra o haz clic en inicio y fin.",
    defaultSopaBar: IS_EN
      ? "Drag across letters or click the first and last letter of each word (8 directions)."
      : "Arrastra sobre las letras o haz clic en la primera y última letra de cada palabra (8 direcciones).",
    findWordTitle: IS_EN ? "Find this word in the grid" : "Buscar esta palabra en el tablero",
    viewDefLabel: IS_EN ? "View definition" : "Ver significado",
    wordFoundMsg: (w) => IS_EN ? `Found <strong>${w}</strong>.` : `Excelente. Has encontrado <strong>${w}</strong>.`,
    sopaHintMsg: (w) => IS_EN ? `Hint: First letter of <strong>${w}</strong> highlighted on the grid.` : `Pista: Primera letra de <strong>${w}</strong> resaltada en la cuadrícula.`,
    sopaRevealConfirm: IS_EN ? "Reveal the full solution for this Word Search?" : "¿Deseas revelar la solución completa de esta Sopa de Letras?",
    sopaSolvedMsg: IS_EN ? "Board fully solved." : "Tablero resuelto por completo.",
    sopaVictoryMsg: (m, s) => IS_EN ? `Completed in <strong>${m}m ${s}s</strong>.` : `Has completado el reto en <strong>${m}m ${s}s</strong>.`,
    sopaCopied: IS_EN ? "Result Copied" : "Resultado Copiado",
    sopaModeLabel: (mode) => {
      const m = IS_EN
        ? { "12": "12x12 Standard", "14": "14x14 Challenge", "16": "16x16 Expert", "diario": "Daily Puzzle" }
        : { "12": "12x12 Normal", "14": "14x14 Desafío", "16": "16x16 Experto", "diario": "Sopa del Día" };
      return m[mode] || mode;
    },
    sopaShare: (theme, label, timeStr, total) => IS_EN
      ? `Word Search Pro - Ruichis Lab\nTheme: ${theme}\nMode: ${label}\nTime: ${timeStr} | Words: ${total}/${total}\nPlay free without ads: https://ruichislab.com/games/free-word-search.html`
      : `Sopas de Letras Pro - Ruichis Lab\nTema: ${theme}\nModo: ${label}\nTiempo: ${timeStr} | Palabras: ${total}/${total}\nJuega gratis sin anuncios: https://ruichislab.com/juegos/sopas-de-letras-gratis.html`,
    noteHeading: IS_EN ? "Ruichis Lab Glossary Note" : "Nota Editorial Ruichis Lab",
    livesOn: IS_EN ? "3 Lives: ON" : "3 Vidas: ON",
    livesOff: IS_EN ? "3 Lives: OFF" : "3 Vidas: OFF",
    dayLetters: IS_EN ? ["S", "M", "T", "W", "T", "F", "S"] : ["D", "L", "M", "X", "J", "V", "S"],
    completedLabel: IS_EN ? "Completed" : "Completado",
    todayLabel: IS_EN ? "Today" : "Hoy",
    pauseLabel: IS_EN ? "Pause" : "Pausar",
    resumeLabel: IS_EN ? "Resume" : "Reanudar",
    dailySudokuBar: (key) => IS_EN
      ? `<strong>Daily Challenge (${key})</strong> active. Aim for your fastest clean solve.`
      : `<strong>Reto del Día (${key})</strong> activo. Compite por el mejor tiempo sin errores.`,
    defaultSudokuBar: IS_EN
      ? "Select a cell and use the number pad (1-9), toggle <strong>Pencil Notes</strong>, or enable <strong>Fast Entry</strong> to fill digits quickly."
      : "Selecciona una celda y usa el teclado numérico (1-9), activa <strong>Notas (Lápiz)</strong> o pulsa <strong>Entrada Rápida</strong> para rellenar dígitos al instante.",
    conflictRuleMsg: (num, r, c) => IS_EN
      ? `The digit <strong>${num}</strong> at (${r}, ${c}) repeats a number in its row, column, or 3x3 box.`
      : `El número <strong>${num}</strong> en (${r}, ${c}) repite un dígito en su fila, columna o bloque 3x3.`,
    conflictWrongMsg: (num, r, c) => IS_EN
      ? `The digit <strong>${num}</strong> does not belong in (${r}, ${c}). Correct it or press <strong>Clear</strong>.`
      : `El número <strong>${num}</strong> no corresponde a la celda (${r}, ${c}). Puedes corregirlo o pulsar <strong>Borrar</strong>.`,
    cellFixedMsg: IS_EN ? "Cell corrected. Keep going." : "Celda corregida. Sigue completando el tablero.",
    autoCandidatesMsg: IS_EN
      ? "<strong>Auto-candidates generated</strong> for every empty cell."
      : "<strong>Auto-candidatos calculados</strong> para todas las celdas vacías.",
    hintSingleMsg: (r, c, n) => IS_EN
      ? `<strong>Logical Hint (Naked Single):</strong> Only <strong>${n}</strong> fits at (${r}, ${c}) because every other digit appears in its row, column, or 3x3 box.`
      : `<strong>Pista Lógica (Único Candidato):</strong> En (${r}, ${c}) solo cabe el <strong>${n}</strong> porque el resto ya aparece en su fila, columna o bloque 3x3.`,
    hintStratMsg: (r, c, n, cnt) => IS_EN
      ? `<strong>Strategic Hint:</strong> Cell (${r}, ${c}) solved with <strong>${n}</strong> (${cnt} candidates available).`
      : `<strong>Pista Estratégica:</strong> Celda (${r}, ${c}) completada con <strong>${n}</strong> (tenía ${cnt} candidatos posibles).`,
    verifyOkMsg: IS_EN
      ? "All entered cells are currently valid."
      : "Excelente. Todas las celdas ingresadas hasta ahora son 100% correctas.",
    verifyErrMsg: (n) => IS_EN
      ? `Found <strong>${n}</strong> incorrect cell(s), highlighted in red.`
      : `Se encontraron <strong>${n}</strong> celdas con errores (resaltadas en rojo).`,
    sudokuVictoryMsg: (m, s, err) => IS_EN
      ? `SUDOKU SOLVED. Time: <strong>${m}m ${s}s</strong> | Mistakes: <strong>${err}</strong>.`
      : `SUDOKU RESUELTO. Tiempo total: <strong>${m}m ${s}s</strong> | Errores: <strong>${err}</strong>.`,
    sudokuPerfectSub: IS_EN
      ? "Perfect solve with zero mistakes."
      : "Partida perfecta sin un solo error. Precisión lógica absoluta.",
    sudokuDoneSub: IS_EN
      ? "You completed all 81 cells correctly."
      : "Has completado las 81 celdas correctamente.",
    diffLabels: IS_EN
      ? { facil: "Easy", medio: "Medium", dificil: "Hard", experto: "Expert", diario: "Daily Challenge" }
      : { facil: "Fácil", medio: "Medio", dificil: "Difícil", experto: "Experto", diario: "Reto del Día" },
    sudokuShare: (label, timeStr, mistakes, isPerfect) => IS_EN
      ? `Sudoku Master - Ruichis Lab\nMode: ${label}\nTime: ${timeStr} | Mistakes: ${mistakes}${isPerfect ? " (Perfect)" : ""}\nPlay free without ads: https://ruichislab.com/games/free-online-sudoku.html`
      : `Sudoku Maestro - Ruichis Lab\nModo: ${label}\nTiempo: ${timeStr} | Errores: ${mistakes}${isPerfect ? " (Partida Perfecta)" : ""}\nJuega gratis sin anuncios: https://ruichislab.com/juegos/sudoku-online-gratis.html`,
    installIos: IS_EN
      ? "Install Ruichis Lab as a Web App on iOS:\n\n1. Tap Share in Safari.\n2. Choose Add to Home Screen.\n3. Launch full-screen offline anytime."
      : "Instalar Ruichis Lab como App en iOS:\n\n1. Toca el botón Compartir en Safari.\n2. Selecciona Agregar a pantalla de inicio.\n3. Ábrela en pantalla completa sin conexión.",
    installOther: IS_EN
      ? "Install Ruichis Lab as a Web App:\n\n- Chrome / Edge (desktop): click the Install icon in the address bar.\n- Android: open the browser menu and select Install app or Add to Home screen."
      : "Instalar Ruichis Lab como App:\n\n- Chrome / Edge (PC): haz clic en el icono Instalar en la barra de direcciones.\n- Android: abre el menú y elige Instalar aplicación o Agregar a pantalla principal.",
    printSopaImprint: IS_EN ? "RUICHIS LAB - LETTERS & CHALLENGES COLLECTION" : "RUICHIS LAB - COLECCIÓN LETRAS Y RETOS",
    printSopaFooter: (t) => IS_EN ? `Sample grid from <strong>${t}</strong> - Ruichis Lab - ruichislab.com` : `Muestra física del libro <strong>${t}</strong> - Ruichis Lab - ruichislab.com`,
    printSudokuImprint: IS_EN ? "RUICHIS LAB - DEEP FOCUS TRAINING" : "RUICHIS LAB - ENTRENAMIENTO DE FOCO PROFUNDO",
    printSudokuTitle: (d) => IS_EN ? `Sudoku Master 9x9 - Level: ${d}` : `Sudoku Maestro 9x9 - Nivel: ${d}`,
    printSudokuFooter: IS_EN
      ? "Generated free at <strong>Ruichis Lab</strong> - Explore The Big Book of Sudoku on Amazon - ruichislab.com"
      : "Generado gratis en <strong>Ruichis Lab</strong> - Descubre The Big Book of Sudoku en Amazon - ruichislab.com"
  };

  // =========================================================================
  // SISTEMA DE AUDIO HÁPTICO (WEB AUDIO API SINTETIZADA NATIVA)
  // =========================================================================
  const GymAudio = {
    ctx: null,
    enabled: true,
    init() {
      const saved = localStorage.getItem("ruichis_gym_sound");
      if (saved === "off") this.enabled = false;
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) this.ctx = new AudioCtx();
      } catch (e) {
        this.enabled = false;
      }
    },
    toggle() {
      this.enabled = !this.enabled;
      localStorage.setItem("ruichis_gym_sound", this.enabled ? "on" : "off");
      return this.enabled;
    },
    playTone(freq, type = "sine", duration = 0.08, gainVal = 0.04) {
      if (!this.enabled || !this.ctx) return;
      try {
        if (this.ctx.state === "suspended") this.ctx.resume();
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq, this.ctx.currentTime);
        gain.gain.setValueAtTime(gainVal, this.ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.0001, this.ctx.currentTime + duration);
        osc.connect(gain);
        gain.connect(this.ctx.destination);
        osc.start();
        osc.stop(this.ctx.currentTime + duration);
      } catch (e) {}
    },
    vibrate(pattern) {
      try {
        if (navigator.vibrate) navigator.vibrate(pattern);
      } catch (e) {}
    },
    click() { this.playTone(480, "sine", 0.03, 0.025); },
    cellSelect() {
      this.playTone(540, "sine", 0.04, 0.03);
      this.vibrate(6);
    },
    foundWord() {
      this.playTone(659.25, "triangle", 0.1, 0.07);
      setTimeout(() => this.playTone(880, "triangle", 0.18, 0.08), 85);
      this.vibrate([15, 25, 15]);
    },
    victory() {
      const notes = [523.25, 659.25, 783.99, 1046.50];
      notes.forEach((n, i) => setTimeout(() => this.playTone(n, "triangle", 0.28, 0.09), i * 110));
      this.vibrate([30, 40, 30, 40, 70]);
    },
    error() {
      this.playTone(190, "sawtooth", 0.12, 0.04);
      this.vibrate([30, 25, 30]);
    }
  };

  // =========================================================================
  // SISTEMA DE RACHAS Y ESTADÍSTICAS PERSISTENTES (LOCALSTORAGE)
  // =========================================================================
  const GymStats = {
    load() {
      try {
        const raw = localStorage.getItem("ruichis_gym_stats");
        const data = raw ? JSON.parse(raw) : {};
        return {
          solved: data.solved || 0,
          streak: data.streak || 1,
          lastDate: data.lastDate || new Date().toISOString().slice(0, 10),
          wordsTotal: data.wordsTotal || 0
        };
      } catch (e) {
        return { solved: 0, streak: 1, lastDate: "", wordsTotal: 0 };
      }
    },
    save(stats) {
      try {
        localStorage.setItem("ruichis_gym_stats", JSON.stringify(stats));
      } catch (e) {}
    },
    recordSolve() {
      const s = this.load();
      const today = new Date().toISOString().slice(0, 10);
      s.solved += 1;
      if (s.lastDate) {
        const diffDays = Math.floor((new Date(today) - new Date(s.lastDate)) / (1000 * 60 * 60 * 24));
        if (diffDays === 1) s.streak += 1;
        else if (diffDays > 1) s.streak = 1;
      }
      s.lastDate = today;
      this.save(s);
      return s;
    },
    recordWordFound() {
      const s = this.load();
      s.wordsTotal = (s.wordsTotal || 0) + 1;
      this.save(s);
      return s;
    }
  };

  // =========================================================================
  // TEMAS DE SOPA DE LETRAS PRO CON GLOSARIO EDUCATIVO (20+ PALABRAS POR TEMA)
  // =========================================================================
  const TEMAS_SOPA = {
    cultura_historia: {
      nombre: "Vol. I: Cultura General — Historia y Civilizaciones",
      libroTitulo: "100 Grandes Sopas de Letras de Cultura General (Vol. I)",
      libroUrl: "https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Cultura+General+Ruichis+Lab",
      libroId: "sopas-cultura-general",
      descripcion: "Rastrea conceptos clave de las grandes civilizaciones antiguas, la historia clásica y los hitos documentales de la humanidad.",
      palabras: [
        "MESOPOTAMIA", "ALEJANDRIA", "RENACIMIENTO", "IMPRENTA",
        "ACROPOLIS", "FILOSOFIA", "CARTAGO", "BIZANCIO",
        "CRONICA", "MANUSCRITO", "DINASTIA", "ORACULO",
        "BABILONIA", "ESPARTA", "PARTENON", "PERGAMINO",
        "REPUBLICA", "SENADO", "IMPERIO", "ARCHIVO"
      ],
      glosario: {
        MESOPOTAMIA: "Cuna de la escritura cuneiforme y los primeros códigos de leyes de la humanidad.",
        ALEJANDRIA: "Hogar de la mítica biblioteca y epicentro del saber clásico helenístico.",
        RENACIMIENTO: "Movimiento cultural que restauró el humanismo, el arte y la ciencia empírica.",
        IMPRENTA: "Revolución tipográfica de Gutenberg que multiplicó el acceso al conocimiento.",
        ACROPOLIS: "Cumbre fortificada de Atenas y emblema de la democracia clásica occidental.",
        FILOSOFIA: "Amor por la sabiduría: examen riguroso de la verdad, la ética y la lógica.",
        CARTAGO: "Gran potencia mercantil del Mediterráneo y rival histórica de la República Romana.",
        BIZANCIO: "Imperio Romano de Oriente que preservó el derecho y la herencia clásica por mil años.",
        CRONICA: "Registro testimonial ordenado en el tiempo que preserva los hechos históricos.",
        MANUSCRITO: "Documento redactado o iluminado a mano antes del surgimiento de la imprenta.",
        DINASTIA: "Cadena de gobernantes de un mismo linaje que definieron eras históricas.",
        ORACULO: "Centro sagrado donde se consultaba la voluntad divina en santuarios como Delfos.",
        BABILONIA: "Metrópoli antigua famosa por sus jardines colgantes y el Código de Hammurabi.",
        ESPARTA: "Polis griega célebre por su disciplina cívica, austeridad y entrenamiento militar.",
        PARTENON: "Templo dórico consagrado a Atenea en la Acrópolis, cumbre de la arquitectura clásica.",
        PERGAMINO: "Material de escritura elaborado con piel tratada que sustituyó progresivamente al papiro.",
        REPUBLICA: "Forma de gobierno basada en la ley, la magistratura y la representación ciudadana.",
        SENADO: "Asamblea deliberativa suprema que articuló la política de la antigua Roma.",
        IMPERIO: "Organización política extensa que integra múltiples territorios bajo una autoridad central.",
        ARCHIVO: "Repositorio institucional dedicado a conservar documentos históricos y legales."
      }
    },
    cultura_arte: {
      nombre: "Vol. I: Cultura General — Arte, Literatura y Filosofía",
      libroTitulo: "100 Grandes Sopas de Letras de Cultura General (Vol. I)",
      libroUrl: "https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Cultura+General+Ruichis+Lab",
      libroId: "sopas-cultura-general",
      descripcion: "Movimientos estéticos, géneros literarios y técnicas maestras del arte universal presentes en nuestro Volumen I.",
      palabras: [
        "VANGUARDIA", "BARROCO", "SIMBOLISMO", "METAFORA",
        "SONETO", "ESCULTURA", "PERSPECTIVA", "LIENZO",
        "ANTOLOGIA", "EPISTOLA", "ESTETICA", "RETABLO",
        "CLAROSCURO", "FRESCO", "ODISEA", "TRAGEDIA",
        "ENSAYO", "POETICA", "MUSEO", "CANON"
      ],
      glosario: {
        VANGUARDIA: "Corrientes rupturistas que revolucionaron las formas artísticas en el siglo XX.",
        BARROCO: "Estilo caracterizado por el claroscuro, el dinamismo y la tensión dramática.",
        SIMBOLISMO: "Búsqueda poética de correspondencias sensoriales más allá de la apariencia visible.",
        METAFORA: "Traslación de sentido entre dos conceptos para iluminar una idea oculta.",
        SONETO: "Estructura poética clásica de catorce versos endecasílabos en dos cuartetos y dos tercetos.",
        ESCULTURA: "Modelado tridimensional en piedra, madera o bronce que desafía al espacio.",
        PERSPECTIVA: "Geometría visual desarrollada en el Renacimiento para recrear profundidad espacial.",
        LIENZO: "Soporte textil tensado para óleo o acrílico fundamental en la pintura de caballete.",
        ANTOLOGIA: "Selección curada de las mejores piezas literarias de una época o autor.",
        EPISTOLA: "Composición literaria en forma de carta con propósito doctrinal o reflexivo.",
        ESTETICA: "Rama de la filosofía que estudia la belleza, el arte y la percepción sensorial.",
        RETABLO: "Estructura artística monumental situada detrás del altar en templos históricos.",
        CLAROSCURO: "Contraste intenso entre luces y sombras para modelar volumen y dramatismo.",
        FRESCO: "Técnica pictórica mural aplicada sobre mortero de cal aún húmedo.",
        ODISEA: "Epopeya clásica que narra el regreso, el ingenio y la resiliencia frente al destino.",
        TRAGEDIA: "Género dramático clásico que explora los dilemas morales y la catarsis humana.",
        ENSAYO: "Prosa reflexiva breve que examina una idea con libertad estilística y rigor.",
        POETICA: "Tratado o conjunto de principios que rigen la creación literaria y artística.",
        MUSEO: "Institución dedicada a custodiar, investigar y exhibir el patrimonio cultural.",
        CANON: "Conjunto de obras y reglas consideradas ejemplares dentro de una tradición."
      }
    },
    biologia_celula: {
      nombre: "Vol. II: Biología — Célula, Genética y Vida Molecular",
      libroTitulo: "100 Grandes Sopas de Letras de Biología (Vol. II)",
      libroUrl: "https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Biologia+Ruichis+Lab",
      libroId: "sopas-biologia",
      descripcion: "Explora la maquinaria microscópica de la vida: orgánulos celulares, genética molecular y bioquímica.",
      palabras: [
        "MITOCONDRIA", "RIBOSOMA", "CROMOSOMA", "GENOMA",
        "ENZIMA", "NUCLEOTIDO", "MEIOSIS", "PROTEINA",
        "SINAPSIS", "CLOROPLASTO", "CITOPLASMA", "OSMOSIS",
        "MEMBRANA", "LISOSOMA", "MUTACION", "MITOSIS",
        "GLUCOSA", "NEURONA", "TEJIDO", "NUCLEO"
      ],
      glosario: {
        MITOCONDRIA: "Orgánulo celular responsable de la respiración celular y la generación de ATP.",
        RIBOSOMA: "Complejo molecular encargado de la síntesis de proteínas a partir del ARNm.",
        CROMOSOMA: "Estructura organizada de ADN y proteínas que contiene la información hereditaria.",
        GENOMA: "Conjunto completo de instrucciones genéticas contenidas en un organismo.",
        ENZIMA: "Catalizador proteico que acelera millones de veces las reacciones químicas vitales.",
        NUCLEOTIDO: "Unidad monomérica fundamental del ADN y ARN formada por base, azúcar y fosfato.",
        MEIOSIS: "División celular que reduce a la mitad el número de cromosomas para formar gametos.",
        PROTEINA: "Macromolécula compuesta de aminoácidos con funciones estructurales y enzimáticas.",
        SINAPSIS: "Unión neuromuscular o neuronal por donde viaja el impulso eléctrico o químico.",
        CLOROPLASTO: "Orgánulo de células vegetales donde se realiza la fotosíntesis con clorofila.",
        CITOPLASMA: "Fluido celular que alberga los orgánulos y donde ocurren rutas metabólicas clave.",
        OSMOSIS: "Difusión pasiva del agua a través de una membrana semipermeable hacia mayor concentración.",
        MEMBRANA: "Bicapa lipídica selectiva que delimita la célula y regula el intercambio molecular.",
        LISOSOMA: "Vesícula celular rica en enzimas digestivas encargada de reciclar componentes.",
        MUTACION: "Cambio heredable en la secuencia de nucleótidos que impulsa la variabilidad genética.",
        MITOSIS: "División celular ecuacional que origina dos células hijas genéticamente idénticas.",
        GLUCOSA: "Monosacárido esencial que actúa como combustible primario del metabolismo celular.",
        NEURONA: "Célula excitable del sistema nervioso especializada en procesar y transmitir señales.",
        TEJIDO: "Conjunto organizado de células especializadas que cooperan en una misma función.",
        NUCLEO: "Compartimento eucariota que resguarda el ADN y coordina la expresión génica."
      }
    },
    biologia_ecosistemas: {
      nombre: "Vol. II: Biología — Botánica, Zoología y Evolución",
      libroTitulo: "100 Grandes Sopas de Letras de Biología (Vol. II)",
      libroUrl: "https://www.amazon.com/s?k=100+Grandes+Sopas+de+Letras+de+Biologia+Ruichis+Lab",
      libroId: "sopas-biologia",
      descripcion: "Procesos ecológicos, botánica y mecanismos evolutivos seleccionados del Volumen II de la Colección Letras y Retos.",
      palabras: [
        "FOTOSINTESIS", "BIODIVERSIDAD", "SIMBIOSIS", "TAXONOMIA",
        "ENDEMICO", "POLINIZACION", "FILOGENIA", "BIOMA",
        "ADAPTACION", "MICELIO", "ESTOMA", "ESPECIE",
        "HABITAT", "ECOSISTEMA", "PREDADOR", "FAUNA",
        "FLORA", "CLOROFILA", "SAVIA", "CORAL"
      ],
      glosario: {
        FOTOSINTESIS: "Conversión de energía lumínica en energía química sintetizando glucosa a partir de CO2.",
        BIODIVERSIDAD: "Variedad de seres vivos y ecosistemas que sostienen el equilibrio planetario.",
        SIMBIOSIS: "Asociación estrecha y continuada entre organismos de distintas especies biológicas.",
        TAXONOMIA: "Ciencia que clasifica y nombra a los seres vivos según parentesco y linaje.",
        ENDEMICO: "Especie que habita exclusivamente en una región geográfica concreta.",
        POLINIZACION: "Transferencia de polen desde los estambres hasta el estigma de las flores.",
        FILOGENIA: "Historia del desarrollo evolutivo y relaciones de parentesco entre linajes.",
        BIOMA: "Gran región bioclimática definida por su flora, fauna y clima dominante.",
        ADAPTACION: "Rasgo heredable que incrementa la probabilidad de supervivencia y reproducción.",
        MICELIO: "Red subterránea filamentosa de los hongos que nutre los suelos y conecta bosques.",
        ESTOMA: "Poro microscópico en hojas para el intercambio de gases y transpiración.",
        ESPECIE: "Grupo de poblaciones naturales cuyos individuos pueden cruzarse y dejar descendencia fértil.",
        HABITAT: "Entorno físico y biológico específico donde una especie encuentra refugio y recursos.",
        ECOSISTEMA: "Sistema dinámico formado por la comunidad biológica y su ambiente abiótico.",
        PREDADOR: "Organismo que regula poblaciones al cazar y consumir a otras especies.",
        FAUNA: "Conjunto de especies animales que habitan una región o período geológico.",
        FLORA: "Conjunto de especies vegetales características de un territorio determinado.",
        CLOROFILA: "Pigmento verde esencial que captura fotones solares en plantas y algas.",
        SAVIA: "Fluido vital que transporta agua, minerales y azúcares por los vasos vegetales.",
        CORAL: "Organismo marino colonial que construye arrecifes ricos en vida oceánica."
      }
    },
    productividad_sistemas: {
      nombre: "Especial: Productividad Asimétrica & Foco Profundo",
      libroTitulo: "Productividad Asimétrica (ASIN: B0HD2MY2HN)",
      libroUrl: "https://www.amazon.com/dp/B0HD2MY2HN",
      libroId: "productividad-asimetrica-es",
      descripcion: "Conceptos clave de ejecución profunda, aislamiento cognitivo, apalancamiento algorítmico y sistemas modulares.",
      palabras: [
        "ASIMETRIA", "ALGORITMO", "HEURISTICA", "SISTEMAS",
        "ATENCION", "PALANCA", "EJECUCION", "MODULAR",
        "AISLAMIENTO", "SINAPSIS", "IMPACTO", "CLARIDAD",
        "DISCIPLINA", "PRECISION", "SINTESIS", "CRITERIO",
        "FLUJO", "MAESTRIA", "RITMO", "METODO"
      ],
      glosario: {
        ASIMETRIA: "Principio de apalancamiento: el 20% de las acciones críticas genera el 80% del impacto.",
        ALGORITMO: "Conjunto sistemático de reglas finitas para resolver problemas complejos con precisión.",
        HEURISTICA: "Atajo mental práctico que acelera la toma de decisiones efectivas bajo incertidumbre.",
        SISTEMAS: "Arquitectura de procesos automatizados que elimina la fricción y el desgaste de voluntad.",
        ATENCION: "El recurso cognitivo más escaso: foco indiviso como motor de excelencia.",
        PALANCA: "Multiplicador de fuerza tecnológica para generar resultados exponenciales con menor esfuerzo.",
        EJECUCION: "La materialización disciplinada de ideas en bloques ininterrumpidos de trabajo puro.",
        MODULAR: "Diseño desacoplado donde cada componente puede evolucionar sin romper el conjunto.",
        AISLAMIENTO: "Erradicación radical de notificaciones y dispersión para proteger el estado de flujo.",
        SINAPSIS: "Conexión neuronal que se consolida mediante la práctica sostenida y el descanso estratégico.",
        IMPACTO: "Medida tangible del valor producido frente a la actividad superficial reactiva.",
        CLARIDAD: "Estado mental lúcido alcanzado al simplificar objetivos a lo estrictamente esencial.",
        DISCIPLINA: "Consistencia deliberada en la ejecución más allá de la fluctuación emocional.",
        PRECISION: "Exactitud quirúrgica al definir metas, métricas y bloques de concentración.",
        SINTESIS: "Capacidad de condensar información compleja en principios accionables claros.",
        CRITERIO: "Juicio estratégico para distinguir lo urgente y ruidoso de lo verdaderamente vital.",
        FLUJO: "Estado de inmersión total donde el tiempo se diluye y el rendimiento se multiplica.",
        MAESTRIA: "Dominio profundo adquirido tras ciclos continuos de práctica y retroalimentación.",
        RITMO: "Cadencia sostenible que equilibra picos de esfuerzo intenso con recuperación real.",
        METODO: "Procedimiento ordenado y replicable que convierte la intención en resultado."
      }
    }
  };

  TEMAS_SOPA.ia_cibernetica = TEMAS_SOPA.productividad_sistemas;

  const TEMAS_SOPA_EN = {
    cultura_historia: {
      nombre: "World History & Civilizations",
      libroTitulo: "100 Grandes Sopas de Letras de Cultura General (Vol. I - Spanish Edition)",
      libroUrl: "/books/sopas-cultura-general.html",
      libroId: "sopas-cultura-general",
      descripcion: "Track foundational terms from ancient civilizations, classical history, and turning points in human knowledge.",
      palabras: [
        "MESOPOTAMIA", "ALEXANDRIA", "RENAISSANCE", "PRINTING",
        "ACROPOLIS", "PHILOSOPHY", "CARTHAGE", "BYZANTIUM",
        "CHRONICLE", "MANUSCRIPT", "DYNASTY", "ORACLE",
        "BABYLON", "SPARTA", "PARTHENON", "PARCHMENT",
        "REPUBLIC", "SENATE", "EMPIRE", "ARCHIVE"
      ],
      glosario: {
        MESOPOTAMIA: "Cradle of cuneiform writing and the earliest codified laws in human history.",
        ALEXANDRIA: "Home of the famed ancient library and center of Hellenistic scholarship.",
        RENAISSANCE: "Cultural revival uniting humanism, perspective art, and empirical science.",
        PRINTING: "Gutenberg's movable-type revolution that democratized books worldwide.",
        ACROPOLIS: "Fortified citadel above Athens and enduring emblem of classical democracy.",
        PHILOSOPHY: "Systematic inquiry into truth, ethics, logic, and the nature of reality.",
        CARTHAGE: "Major Mediterranean maritime power and historic rival of the Roman Republic.",
        BYZANTIUM: "Eastern Roman Empire that preserved classical law and learning for a millennium.",
        CHRONICLE: "Ordered historical account preserving major events across time.",
        MANUSCRIPT: "Hand-copied and often illuminated text created before mechanized printing.",
        DYNASTY: "Succession of rulers from the same lineage shaping long historical eras.",
        ORACLE: "Sacred site where ancient societies sought counsel on fate and leadership.",
        BABYLON: "Ancient capital renowned for monumental architecture and Hammurabi's Code.",
        SPARTA: "Greek city-state known for civic discipline, austerity, and military rigor.",
        PARTHENON: "Doric temple to Athena crowning the Acropolis, peak of classical proportion.",
        PARCHMENT: "Treated animal-skin writing surface that gradually replaced fragile papyrus.",
        REPUBLIC: "Civic government grounded in law, magistracies, and public representation.",
        SENATE: "Supreme deliberative assembly guiding politics in ancient Rome.",
        EMPIRE: "Extensive political order uniting diverse territories under central authority.",
        ARCHIVE: "Dedicated repository safeguarding historical records and legal documents."
      }
    },
    cultura_arte: {
      nombre: "Art, Literature & Philosophy",
      libroTitulo: "100 Grandes Sopas de Letras de Cultura General (Vol. I - Spanish Edition)",
      libroUrl: "/books/sopas-cultura-general.html",
      libroId: "sopas-cultura-general",
      descripcion: "Aesthetic movements, literary forms, and master techniques spanning universal art and letters.",
      palabras: [
        "AVANTGARDE", "BAROQUE", "SYMBOLISM", "METAPHOR",
        "SONNET", "SCULPTURE", "PERSPECTIVE", "CANVAS",
        "ANTHOLOGY", "EPISTLE", "AESTHETIC", "ALTARPIECE",
        "CHIAROSCURO", "FRESCO", "ODYSSEY", "TRAGEDY",
        "ESSAY", "POETICS", "MUSEUM", "CANON"
      ],
      glosario: {
        AVANTGARDE: "Experimental movements that overturned artistic conventions in the 20th century.",
        BAROQUE: "Style famed for dramatic lighting, movement, and emotional tension.",
        SYMBOLISM: "Poetic pursuit of indirect meaning and sensory correspondence.",
        METAPHOR: "Bridge between two ideas that reveals a hidden resemblance.",
        SONNET: "Fourteen-line poetic form balanced by tight meter and rhyme.",
        SCULPTURE: "Three-dimensional shaping of stone, wood, bronze, or clay in space.",
        PERSPECTIVE: "Geometric method developed in the Renaissance to depict realistic depth.",
        CANVAS: "Stretched woven surface central to oil and acrylic painting.",
        ANTHOLOGY: "Curated gathering of defining poems, stories, or essays.",
        EPISTLE: "Literary work framed as a thoughtful letter or treatise.",
        AESTHETIC: "Philosophical study of beauty, craft, and sensory perception.",
        ALTARPIECE: "Monumental painted or carved artwork framed behind a historic altar.",
        CHIAROSCURO: "Bold contrast between light and shadow creating sculptural volume.",
        FRESCO: "Mural painting technique bonded directly into wet lime plaster.",
        ODYSSEY: "Classical epic celebrating ingenuity, endurance, and the voyage home.",
        TRAGEDY: "Dramatic form probing moral dilemmas, fate, and catharsis.",
        ESSAY: "Concise reflective prose examining an idea with clarity and style.",
        POETICS: "Principles and craft underlying literary and artistic composition.",
        MUSEUM: "Public institution preserving, studying, and exhibiting cultural heritage.",
        CANON: "Body of enduring works considered exemplary within a tradition."
      }
    },
    biologia_celula: {
      nombre: "Cell Biology, Genetics & Molecular Life",
      libroTitulo: "100 Grandes Sopas de Letras de Biología (Vol. II - Spanish Edition)",
      libroUrl: "/books/sopas-biologia.html",
      libroId: "sopas-biologia",
      descripcion: "Explore the microscopic engine of life across cell organelles, molecular genetics, and biochemistry.",
      palabras: [
        "MITOCHONDRIA", "RIBOSOME", "CHROMOSOME", "GENOME",
        "ENZYME", "NUCLEOTIDE", "MEIOSIS", "PROTEIN",
        "SYNAPSE", "CHLOROPLAST", "CYTOPLASM", "OSMOSIS",
        "MEMBRANE", "LYSOSOME", "MUTATION", "MITOSIS",
        "GLUCOSE", "NEURON", "TISSUE", "NUCLEUS"
      ],
      glosario: {
        MITOCHONDRIA: "Power-generating organelle responsible for cellular respiration and ATP.",
        RIBOSOME: "Molecular machine that translates mRNA instructions into proteins.",
        CHROMOSOME: "Structured bundle of DNA and proteins carrying hereditary information.",
        GENOME: "Complete set of genetic instructions encoded inside an organism.",
        ENZYME: "Protein catalyst that accelerates vital biochemical reactions.",
        NUCLEOTIDE: "Building block of DNA and RNA made of base, sugar, and phosphate.",
        MEIOSIS: "Cell division halving chromosome count to produce gametes.",
        PROTEIN: "Chain of amino acids performing structural and signaling roles.",
        SYNAPSE: "Junction where neurons exchange chemical or electrical signals.",
        CHLOROPLAST: "Plant organelle capturing sunlight for photosynthesis.",
        CYTOPLASM: "Cellular fluid housing organelles and metabolic pathways.",
        OSMOSIS: "Passive diffusion of water across a semipermeable membrane.",
        MEMBRANE: "Selective lipid bilayer bounding and protecting each cell.",
        LYSOSOME: "Enzyme-rich vesicle that breaks down and recycles cellular waste.",
        MUTATION: "Heritable change in DNA sequence driving genetic variation.",
        MITOSIS: "Cell division creating two genetically identical daughter cells.",
        GLUCOSE: "Core sugar molecule serving as primary cellular fuel.",
        NEURON: "Excitable nerve cell built to transmit information rapidly.",
        TISSUE: "Coordinated group of specialized cells sharing a common role.",
        NUCLEUS: "Eukaryotic command center safeguarding DNA and transcription."
      }
    },
    biologia_ecosistemas: {
      nombre: "Botany, Ecology & Evolution",
      libroTitulo: "100 Grandes Sopas de Letras de Biología (Vol. II - Spanish Edition)",
      libroUrl: "/books/sopas-biologia.html",
      libroId: "sopas-biologia",
      descripcion: "Ecological systems, plant physiology, and evolutionary mechanics from the life sciences.",
      palabras: [
        "PHOTOSYNTHESIS", "BIODIVERSITY", "SYMBIOSIS", "TAXONOMY",
        "ENDEMIC", "POLLINATION", "PHYLOGENY", "BIOME",
        "ADAPTATION", "MYCELIUM", "STOMATA", "SPECIES",
        "HABITAT", "ECOSYSTEM", "PREDATOR", "FAUNA",
        "FLORA", "CHLOROPHYLL", "SAP", "CORAL"
      ],
      glosario: {
        PHOTOSYNTHESIS: "Conversion of sunlight into chemical energy producing glucose.",
        BIODIVERSITY: "Variety of living species and ecosystems sustaining resilience.",
        SYMBIOSIS: "Close, ongoing biological relationship between distinct species.",
        TAXONOMY: "Science classifying organisms by shared traits and ancestry.",
        ENDEMIC: "Species naturally restricted to a single geographic region.",
        POLLINATION: "Transfer of pollen enabling reproduction in flowering plants.",
        PHYLOGENY: "Evolutionary family tree tracing divergence across lineages.",
        BIOME: "Large ecological zone defined by climate, flora, and fauna.",
        ADAPTATION: "Heritable trait enhancing survival in a specific environment.",
        MYCELIUM: "Underground fungal network recycling nutrients across forests.",
        STOMATA: "Microscopic leaf pores regulating gas exchange and transpiration.",
        SPECIES: "Population group capable of interbreeding and producing fertile offspring.",
        HABITAT: "Specific environment providing food, shelter, and conditions for life.",
        ECOSYSTEM: "Dynamic web of living organisms interacting with their physical habitat.",
        PREDATOR: "Organism that shapes food webs by hunting other species.",
        FAUNA: "Animal life characteristic of a region or geological era.",
        FLORA: "Plant communities naturally occurring within a territory.",
        CHLOROPHYLL: "Green pigment harvesting solar photons in leaves and algae.",
        SAP: "Fluid transporting water, minerals, and sugars through plant vessels.",
        CORAL: "Colonial marine organism building reefs rich in ocean life."
      }
    },
    productividad_sistemas: {
      nombre: "Asymmetric Productivity & Deep Focus",
      libroTitulo: "Asymmetric Productivity (ASIN: B0HJ42QFCV)",
      libroUrl: "/books/asymmetric-productivity-en.html",
      libroId: "asymmetric-productivity-en",
      descripcion: "Core concepts of deep execution, cognitive isolation, algorithmic leverage, and modular systems.",
      palabras: [
        "ASYMMETRY", "ALGORITHM", "HEURISTIC", "SYSTEMS",
        "ATTENTION", "LEVERAGE", "EXECUTION", "MODULAR",
        "ISOLATION", "SYNAPSE", "IMPACT", "CLARITY",
        "DISCIPLINE", "PRECISION", "SYNTHESIS", "JUDGMENT",
        "FLOW", "MASTERY", "RHYTHM", "METHOD"
      ],
      glosario: {
        ASYMMETRY: "Leverage principle where a small share of critical actions drives most results.",
        ALGORITHM: "Ordered finite sequence of steps solving a complex task reliably.",
        HEURISTIC: "Practical mental shortcut accelerating decisions under uncertainty.",
        SYSTEMS: "Repeatable process architecture minimizing friction and decision fatigue.",
        ATTENTION: "Scarcest cognitive resource: undivided focus powering deep craft.",
        LEVERAGE: "Tools or systems that multiply output without linearly adding hours.",
        EXECUTION: "Disciplined turning of intent into finished work inside focus blocks.",
        MODULAR: "Decoupled design letting each component improve independently.",
        ISOLATION: "Intentional removal of notifications and distractions during deep work.",
        SYNAPSE: "Neural pathway strengthened by deliberate practice and recovery.",
        IMPACT: "Tangible value delivered compared to reactive busywork.",
        CLARITY: "Mental sharpness gained by stripping goals down to essentials.",
        DISCIPLINE: "Consistent action anchored in systems rather than fleeting mood.",
        PRECISION: "Exact definition of scope, priorities, and execution windows.",
        SYNTHESIS: "Ability to distill sprawling complexity into clear principles.",
        JUDGMENT: "Strategic discernment separating noisy urgency from lasting value.",
        FLOW: "Total cognitive immersion where performance and ease peak together.",
        MASTERY: "Deep competence forged through deliberate cycles of practice and feedback.",
        RHYTHM: "Sustainable cadence balancing intense focus blocks with true rest.",
        METHOD: "Ordered, repeatable procedure turning ideas into reliable outcomes."
      }
    }
  };
  TEMAS_SOPA_EN.ia_cibernetica = TEMAS_SOPA_EN.productividad_sistemas;

  const ACTIVE_TEMAS_SOPA = IS_EN ? TEMAS_SOPA_EN : TEMAS_SOPA;

  const DIRECCIONES_8 = [
    { dr: 0, dc: 1, nombre: "Horizontal →" },
    { dr: 1, dc: 0, nombre: "Vertical ↓" },
    { dr: 1, dc: 1, nombre: "Diagonal ↘" },
    { dr: -1, dc: 1, nombre: "Diagonal ↗" },
    { dr: 0, dc: -1, nombre: "Invertida ←" },
    { dr: -1, dc: 0, nombre: "Vertical ↑" },
    { dr: -1, dc: -1, nombre: "Diagonal ↖" },
    { dr: 1, dc: -1, nombre: "Diagonal ↙" }
  ];

  const COLORES_PALABRAS = [
    { stroke: "rgba(212, 175, 55, 0.48)", cell: "rgba(212, 175, 55, 0.24)", dot: "#D4AF37" },
    { stroke: "rgba(16, 185, 129, 0.48)", cell: "rgba(16, 185, 129, 0.24)", dot: "#10B981" },
    { stroke: "rgba(56, 189, 248, 0.48)", cell: "rgba(56, 189, 248, 0.24)", dot: "#38BDF8" },
    { stroke: "rgba(168, 85, 247, 0.48)", cell: "rgba(168, 85, 247, 0.24)", dot: "#A855F7" },
    { stroke: "rgba(244, 63, 94, 0.46)", cell: "rgba(244, 63, 94, 0.22)", dot: "#F43F5E" },
    { stroke: "rgba(245, 158, 11, 0.48)", cell: "rgba(245, 158, 11, 0.24)", dot: "#F59E0B" },
    { stroke: "rgba(20, 184, 166, 0.48)", cell: "rgba(20, 184, 166, 0.24)", dot: "#14B8A6" },
    { stroke: "rgba(99, 102, 241, 0.48)", cell: "rgba(99, 102, 241, 0.24)", dot: "#6366F1" },
    { stroke: "rgba(236, 72, 153, 0.46)", cell: "rgba(236, 72, 153, 0.22)", dot: "#EC4899" },
    { stroke: "rgba(132, 204, 22, 0.46)", cell: "rgba(132, 204, 22, 0.22)", dot: "#84CC16" },
    { stroke: "rgba(14, 165, 233, 0.48)", cell: "rgba(14, 165, 233, 0.24)", dot: "#0EA5E9" },
    { stroke: "rgba(217, 119, 6, 0.48)", cell: "rgba(217, 119, 6, 0.24)", dot: "#D97706" }
  ];

  // =========================================================================
  // CLASE PRINCIPAL: GIMNASIO MENTAL
  // =========================================================================
  class GimnasioMental {
    constructor() {
      this.activeGame = "sopa"; // 'sopa' | 'sudoku'
      GymAudio.init();

      // Estado Sopa de Letras Pro
      this.sopaTemaActual = "cultura_historia";
      this.sopaMode = "14"; // '12' | '14' | '16' | 'diario'
      this.sopaSize = 14;
      this.sopaCurrentWords = [];
      this.sopaGrid = [];
      this.sopaPlacements = [];
      this.sopaFoundCount = 0;
      this.sopaSelecting = false;
      this.sopaStartCell = null;
      this.sopaCurrentPath = [];
      this.sopaClickStart = null;
      this.sopaSeconds = 0;
      this.sopaTimerId = null;
      this.sopaHintsUsed = 0;
      this.sopaCompleted = false;

      // Estado Sudoku
      this.sudokuDifficulty = "medio";
      this.sudokuSolution = [];
      this.sudokuInitial = [];
      this.sudokuBoard = [];
      this.sudokuNotes = [];
      this.sudokuSelected = { r: 0, c: 0 };
      this.sudokuNotesMode = false;
      this.sudokuHistory = [];
      this.sudokuSeconds = 0;
      this.sudokuTimerId = null;
      this.sudokuMistakes = 0;
      this.sudokuCompleted = false;
    }

    init() {
      const container = document.getElementById("gimnasio-mental-app");
      if (!container) return;

      const only = container.getAttribute("data-game-only");
      const hasSopa = Boolean(document.getElementById("panel-juego-sopa")) && only !== "sudoku";
      const hasSudoku = Boolean(document.getElementById("panel-juego-sudoku")) && only !== "sopa";

      this.updateStatsDisplay();
      this.bindInstallButton();
      this.bindAudioToggle();
      this.bindZenMode();
      if (hasSopa && hasSudoku) {
        this.bindHubSwitching();
      }
      if (hasSopa) this.initSopaGame();
      if (hasSudoku) this.initSudokuGame();
      if (hasSudoku && !hasSopa) this.activeGame = "sudoku";
      else if (hasSopa && !hasSudoku) this.activeGame = "sopa";
    }

    bindInstallButton() {
      const btn = document.getElementById("btn-install-pwa");
      if (!btn) return;
      const isStandalone = window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true;
      if (isStandalone) {
        btn.hidden = true;
        return;
      }

      btn.hidden = false;

      btn.addEventListener("click", async () => {
        GymAudio.click();
        if (window.__deferredPwaPrompt) {
          window.__deferredPwaPrompt.prompt();
          try {
            const choice = await window.__deferredPwaPrompt.userChoice;
            if (choice && choice.outcome === "accepted") {
              btn.hidden = true;
            }
          } catch (e) {}
          window.__deferredPwaPrompt = null;
        } else if (/iphone|ipad|ipod/i.test(navigator.userAgent)) {
          alert(I18N.installIos);
        } else {
          alert(I18N.installOther);
        }
      });
    }

    updateStatsDisplay() {
      const stats = GymStats.load();
      const elSolved = document.getElementById("gym-solved-count");
      const elStreak = document.getElementById("gym-streak-count");
      if (elSolved) elSolved.textContent = stats.solved;
      if (elStreak) elStreak.textContent = `${stats.streak} ${stats.streak === 1 ? I18N.dayOne : I18N.dayMany}`;
    }

    bindAudioToggle() {
      const btn = document.getElementById("btn-toggle-sound");
      if (!btn) return;
      const updateLabel = () => {
        const icon = document.getElementById("sound-icon");
        const text = document.getElementById("sound-text");
        if (icon) icon.innerHTML = iconSvg(GymAudio.enabled ? "volume-on" : "volume-off");
        if (text) text.textContent = GymAudio.enabled ? I18N.soundOn : I18N.soundOff;
      };
      updateLabel();
      btn.addEventListener("click", () => {
        GymAudio.toggle();
        updateLabel();
        if (GymAudio.enabled) GymAudio.click();
      });
    }

    bindZenMode() {
      const btn = document.getElementById("btn-toggle-zen-mode");
      const app = document.getElementById("gimnasio-mental-app");
      if (!btn || !app) return;

      btn.addEventListener("click", () => {
        const isZen = app.classList.toggle("zen-mode");
        btn.innerHTML = `${iconSvg(isZen ? "minimize" : "maximize")} ${isZen ? I18N.zenExit : I18N.zenEnter}`;
        btn.classList.toggle("active", isZen);
        if (isZen) {
          document.body.style.overflow = "hidden";
          app.scrollIntoView({ behavior: "smooth", block: "start" });
        } else {
          document.body.style.overflow = "";
        }
      });
    }

    bindHubSwitching() {
      const hubCards = document.querySelectorAll("[data-game-tab]");
      hubCards.forEach(btn => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-game-tab");
          this.switchGame(target);
          GymAudio.click();
        });
        btn.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            const target = btn.getAttribute("data-game-tab");
            this.switchGame(target);
            GymAudio.click();
          }
        });
      });
    }

    switchGame(gameType, options = {}) {
      this.activeGame = gameType === "sudoku" ? "sudoku" : "sopa";

      document.querySelectorAll("[data-game-tab]").forEach(btn => {
        const isActive = btn.getAttribute("data-game-tab") === this.activeGame;
        btn.classList.toggle("active", isActive);
        btn.setAttribute("aria-selected", isActive ? "true" : "false");
      });

      const sopaPanel = document.getElementById("panel-juego-sopa");
      const sudokuPanel = document.getElementById("panel-juego-sudoku");

      if (sopaPanel) sopaPanel.style.display = this.activeGame === "sopa" ? "block" : "none";
      if (sudokuPanel) sudokuPanel.style.display = this.activeGame === "sudoku" ? "block" : "none";

      if (this.activeGame === "sopa") {
        if (options.tema && ACTIVE_TEMAS_SOPA[options.tema]) {
          const select = document.getElementById("sopa-tema-select");
          if (select) select.value = options.tema;
          this.sopaTemaActual = options.tema;
          this.generarNuevaSopa();
        }
        setTimeout(() => this.renderSopaSvgOverlay(), 50);
      } else if (this.activeGame === "sudoku") {
        if (options.dificultad) {
          const diffBtns = document.querySelectorAll("[data-sudoku-diff]");
          diffBtns.forEach(b => b.classList.toggle("active", b.getAttribute("data-sudoku-diff") === options.dificultad));
          this.sudokuDifficulty = options.dificultad;
          this.generarNuevoSudoku();
        }
      }
    }

    // =========================================================================
    // MOTOR 1: SOPA DE LETRAS PRO EN 8 DIRECCIONES (COLECCIÓN LETRAS Y RETOS)
    // =========================================================================
    initSopaGame() {
      const selectTema = document.getElementById("sopa-tema-select");
      if (selectTema) {
        selectTema.addEventListener("change", (e) => {
          this.sopaTemaActual = e.target.value;
          this.generarNuevaSopa();
          GymAudio.click();
        });
      }

      const sizeBtns = document.querySelectorAll("[data-sopa-size]");
      sizeBtns.forEach(btn => {
        btn.addEventListener("click", () => {
          sizeBtns.forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          this.sopaMode = btn.getAttribute("data-sopa-size") || "14";
          this.generarNuevaSopa();
          GymAudio.click();
        });
      });

      const btnNueva = document.getElementById("btn-sopa-nueva");
      if (btnNueva) btnNueva.addEventListener("click", () => {
        this.generarNuevaSopa();
        GymAudio.click();
      });

      const btnPista = document.getElementById("btn-sopa-pista");
      if (btnPista) btnPista.addEventListener("click", () => this.darPistaSopa());

      const btnResolver = document.getElementById("btn-sopa-resolver");
      if (btnResolver) btnResolver.addEventListener("click", () => this.resolverSopaCompleta());

      const btnImprimir = document.getElementById("btn-sopa-imprimir");
      if (btnImprimir) btnImprimir.addEventListener("click", () => this.imprimirPasatiempoActual("sopa"));

      const btnVictoryShare = document.getElementById("btn-sopa-victory-share");
      if (btnVictoryShare) btnVictoryShare.addEventListener("click", () => this.compartirResultadoSopa(btnVictoryShare));

      const btnVictoryNew = document.getElementById("btn-sopa-victory-new");
      if (btnVictoryNew) {
        btnVictoryNew.addEventListener("click", () => {
          this.generarNuevaSopa();
          GymAudio.click();
        });
      }

      const btnVictoryView = document.getElementById("btn-sopa-victory-view");
      if (btnVictoryView) {
        btnVictoryView.addEventListener("click", () => {
          const ov = document.getElementById("sopa-victory-overlay");
          if (ov) ov.hidden = true;
          GymAudio.click();
        });
      }

      window.addEventListener("mouseup", () => {
        if (this.sopaSelecting) {
          this.finalizarSeleccionSopa();
        }
      });

      window.addEventListener("resize", () => {
        if (this.activeGame === "sopa") {
          this.renderSopaSvgOverlay();
        }
      });

      this.generarNuevaSopa();
    }

    actualizarMejorTiempoSopaUI() {
      const bestEl = document.getElementById("sopa-best-time");
      if (!bestEl) return;
      try {
        const raw = localStorage.getItem("ruichis_sopa_best_v1");
        const bests = raw ? JSON.parse(raw) : {};
        const sec = bests[this.sopaMode];
        bestEl.textContent = typeof sec === "number" ? this.formatearTiempoMMSS(sec) : "--:--";
      } catch (e) {
        bestEl.textContent = "--:--";
      }
    }

    generarNuevaSopa() {
      const config = ACTIVE_TEMAS_SOPA[this.sopaTemaActual] || ACTIVE_TEMAS_SOPA.cultura_historia;
      const isDiario = this.sopaMode === "diario";
      const N = isDiario ? 14 : (parseInt(this.sopaMode, 10) || 14);
      this.sopaSize = N;

      const wordCount = N === 12 ? 8 : N === 16 ? 12 : 10;
      const rng = isDiario
        ? this.crearRngSemilla(`ruichis-sopa-${this.sopaTemaActual}-${this.obtenerFechaHoyKey()}`)
        : Math.random;

      // Barajar banco de palabras que caben en N×N y seleccionar subconjunto fresco
      const elegibles = config.palabras.filter(w => w.length <= N);
      const pool = [...elegibles];
      for (let i = pool.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [pool[i], pool[j]] = [pool[j], pool[i]];
      }
      this.sopaCurrentWords = pool.slice(0, Math.min(wordCount, pool.length));

      this.sopaGrid = Array.from({ length: N }, () => Array(N).fill(""));
      this.sopaPlacements = [];
      this.sopaFoundCount = 0;
      this.sopaHintsUsed = 0;
      this.sopaClickStart = null;
      this.sopaCurrentPath = [];
      this.sopaCompleted = false;

      const victoryOverlay = document.getElementById("sopa-victory-overlay");
      if (victoryOverlay) victoryOverlay.hidden = true;

      const palabrasOrdenadas = [...this.sopaCurrentWords].sort((a, b) => b.length - a.length);

      palabrasOrdenadas.forEach((palabra, idx) => {
        const colocada = this.colocarPalabraBalanceada(palabra, idx, rng);
        if (!colocada) {
          this.colocarPalabraForzada(palabra, idx);
        }
      });

      const alfabeto = "AAABCCDEEEFGHIIIJKLMNNOOOPQRRSSSTTUUVWXYZ";
      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          if (!this.sopaGrid[r][c]) {
            this.sopaGrid[r][c] = alfabeto[Math.floor(rng() * alfabeto.length)];
          }
        }
      }

      this.iniciarTimerSopa();
      this.actualizarMejorTiempoSopaUI();
      this.renderSopaUI(config);
      this.actualizarPreviewPalabraSopa("");
      this.renderSopaSvgOverlay();
    }

    colocarPalabraBalanceada(palabra, idx, rng = Math.random) {
      const N = this.sopaSize;
      const len = palabra.length;
      const dirsShuffled = [...DIRECCIONES_8];
      for (let i = dirsShuffled.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [dirsShuffled[i], dirsShuffled[j]] = [dirsShuffled[j], dirsShuffled[i]];
      }

      let mejoresCandidatos = [];

      for (const dir of dirsShuffled) {
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            const endR = r + dir.dr * (len - 1);
            const endC = c + dir.dc * (len - 1);
            if (endR < 0 || endR >= N || endC < 0 || endC >= N) continue;

            let valido = true;
            let intersecciones = 0;

            for (let i = 0; i < len; i++) {
              const nr = r + dir.dr * i;
              const nc = c + dir.dc * i;
              const actual = this.sopaGrid[nr][nc];
              if (actual !== "" && actual !== palabra[i]) {
                valido = false;
                break;
              }
              if (actual === palabra[i]) {
                intersecciones++;
              }
            }

            if (valido) {
              mejoresCandidatos.push({ r, c, dir, intersecciones });
            }
          }
        }
      }

      if (mejoresCandidatos.length === 0) return false;

      mejoresCandidatos.sort((a, b) => b.intersecciones - a.intersecciones);
      const topPool = mejoresCandidatos.slice(0, 4);
      const elegida = topPool[Math.floor(rng() * topPool.length)];

      const cells = [];
      for (let i = 0; i < len; i++) {
        const nr = elegida.r + elegida.dir.dr * i;
        const nc = elegida.c + elegida.dir.dc * i;
        this.sopaGrid[nr][nc] = palabra[i];
        cells.push({ r: nr, c: nc });
      }

      this.sopaPlacements.push({
        word: palabra,
        cells,
        dir: elegida.dir,
        found: false,
        colorIndex: idx % COLORES_PALABRAS.length
      });

      return true;
    }

    colocarPalabraForzada(palabra, idx) {
      const N = this.sopaSize;
      const len = palabra.length;
      for (let r = 0; r < N; r++) {
        for (let c = 0; c <= N - len; c++) {
          let libre = true;
          for (let i = 0; i < len; i++) {
            if (this.sopaGrid[r][c + i] !== "" && this.sopaGrid[r][c + i] !== palabra[i]) {
              libre = false;
              break;
            }
          }
          if (libre) {
            const cells = [];
            for (let i = 0; i < len; i++) {
              this.sopaGrid[r][c + i] = palabra[i];
              cells.push({ r, c: c + i });
            }
            this.sopaPlacements.push({
              word: palabra,
              cells,
              dir: DIRECCIONES_8[0],
              found: false,
              colorIndex: idx % COLORES_PALABRAS.length
            });
            return true;
          }
        }
      }
      return false;
    }

    iniciarTimerSopa() {
      if (this.sopaTimerId) clearInterval(this.sopaTimerId);
      this.sopaSeconds = 0;
      const timerEl = document.getElementById("sopa-timer");
      if (timerEl) timerEl.textContent = "00:00";

      this.sopaTimerId = setInterval(() => {
        this.sopaSeconds++;
        const mins = String(Math.floor(this.sopaSeconds / 60)).padStart(2, "0");
        const secs = String(this.sopaSeconds % 60).padStart(2, "0");
        if (timerEl) timerEl.textContent = `${mins}:${secs}`;
      }, 1000);
    }

    renderSopaUI(config) {
      const gridBoard = document.getElementById("sopa-grid-board");
      const wordList = document.getElementById("sopa-word-list");
      const descEl = document.getElementById("sopa-tema-descripcion");
      const counterEl = document.getElementById("sopa-found-counter");
      const panelTitleEl = document.getElementById("sopa-words-panel-title");
      const fillEl = document.getElementById("sopa-progress-fill");
      const statusEl = document.getElementById("sopa-status-msg");
      const libroTitEl = document.getElementById("sopa-libro-vinculado-titulo");
      const libroLinkEl = document.getElementById("sopa-libro-vinculado-link");

      const words = this.sopaCurrentWords;

      if (descEl) descEl.textContent = config.descripcion;
      if (counterEl) counterEl.textContent = `0 / ${words.length}`;
      if (panelTitleEl) panelTitleEl.textContent = I18N.wordsToFind(words.length);
      if (fillEl) fillEl.style.width = "0%";
      if (statusEl) {
        statusEl.className = "puzzle-status-bar";
        statusEl.innerHTML = this.sopaMode === "diario"
          ? I18N.dailySopaBar
          : I18N.defaultSopaBar;
      }
      if (libroTitEl) libroTitEl.textContent = config.libroTitulo;
      if (libroLinkEl) libroLinkEl.href = config.libroUrl;

      if (wordList) {
        wordList.innerHTML = words
          .map((p) => {
            const def = config.glosario && config.glosario[p] ? config.glosario[p] : "";
            return `
            <li class="sopa-word-chip" data-word="${p}" title="${def ? def : I18N.findWordTitle}">
              <span class="chip-bullet" aria-hidden="true"></span>
              <span class="chip-text">${p}</span>
              ${def ? `<button type="button" class="btn-word-info" data-word-def="${def}" aria-label="${I18N.viewDefLabel}">${iconSvg("info", "rl-icon-xs")}</button>` : ""}
            </li>
          `;
          })
          .join("");

        wordList.querySelectorAll(".btn-word-info").forEach(btn => {
          btn.addEventListener("click", (e) => {
            e.stopPropagation();
            const def = btn.getAttribute("data-word-def");
            alert(`${I18N.noteHeading}:\n\n${def}`);
          });
        });
      }

      if (gridBoard) {
        gridBoard.setAttribute("data-size", String(this.sopaSize));
        gridBoard.style.gridTemplateColumns = `repeat(${this.sopaSize}, minmax(0, 1fr))`;
        gridBoard.style.gridTemplateRows = `repeat(${this.sopaSize}, minmax(0, 1fr))`;

        let cellsHtml = "";
        for (let r = 0; r < this.sopaSize; r++) {
          for (let c = 0; c < this.sopaSize; c++) {
            cellsHtml += `<div class="sopa-cell" data-r="${r}" data-c="${c}">${this.sopaGrid[r][c]}</div>`;
          }
        }
        gridBoard.innerHTML = cellsHtml;

        this.bindSopaGridInteractions(gridBoard);
      }
    }

    bindSopaGridInteractions(gridBoard) {
      const getCoords = (el) => ({
        r: parseInt(el.getAttribute("data-r"), 10),
        c: parseInt(el.getAttribute("data-c"), 10)
      });

      // Eventos Mouse
      gridBoard.querySelectorAll(".sopa-cell").forEach(cell => {
        cell.addEventListener("mousedown", (e) => {
          e.preventDefault();
          const coords = getCoords(cell);
          this.iniciarSeleccionSopa(coords);
          GymAudio.cellSelect();
        });

        cell.addEventListener("mouseenter", () => {
          if (this.sopaSelecting) {
            const coords = getCoords(cell);
            this.actualizarCaminoSopa(coords);
          }
        });

        cell.addEventListener("click", () => {
          const coords = getCoords(cell);
          this.manejarClickSopa(coords);
        });
      });

      // Soporte Touch
      gridBoard.addEventListener("touchstart", (e) => {
        const touch = e.touches[0];
        const target = document.elementFromPoint(touch.clientX, touch.clientY);
        if (target && target.classList.contains("sopa-cell")) {
          e.preventDefault();
          this.iniciarSeleccionSopa(getCoords(target));
          GymAudio.cellSelect();
        }
      }, { passive: false });

      gridBoard.addEventListener("touchmove", (e) => {
        if (!this.sopaSelecting) return;
        const touch = e.touches[0];
        const target = document.elementFromPoint(touch.clientX, touch.clientY);
        if (target && target.classList.contains("sopa-cell")) {
          this.actualizarCaminoSopa(getCoords(target));
        }
      }, { passive: false });

      gridBoard.addEventListener("touchend", () => {
        if (this.sopaSelecting) {
          this.finalizarSeleccionSopa();
        }
      });
    }

    iniciarSeleccionSopa(coords) {
      this.sopaSelecting = true;
      this.sopaStartCell = coords;
      this.sopaCurrentPath = [coords];
      this.resaltarCaminoTemporal();
    }

    actualizarCaminoSopa(endCoords) {
      if (!this.sopaStartCell) return;
      const dr = endCoords.r - this.sopaStartCell.r;
      const dc = endCoords.c - this.sopaStartCell.c;

      const stepR = dr === 0 ? 0 : dr > 0 ? 1 : -1;
      const stepC = dc === 0 ? 0 : dc > 0 ? 1 : -1;

      const lenR = Math.abs(dr);
      const lenC = Math.abs(dc);

      const esValido = dr === 0 || dc === 0 || lenR === lenC;

      if (!esValido) return;

      const steps = Math.max(lenR, lenC);
      const path = [];
      for (let i = 0; i <= steps; i++) {
        path.push({
          r: this.sopaStartCell.r + stepR * i,
          c: this.sopaStartCell.c + stepC * i
        });
      }

      this.sopaCurrentPath = path;
      this.resaltarCaminoTemporal();

      const palabraFormada = path.map(pt => this.sopaGrid[pt.r][pt.c]).join("");
      this.actualizarPreviewPalabraSopa(palabraFormada);
    }

    manejarClickSopa(coords) {
      if (!this.sopaClickStart) {
        this.sopaClickStart = coords;
        document.querySelectorAll(".sopa-cell").forEach(c => c.classList.remove("click-anchor"));
        const cell = document.querySelector(`.sopa-cell[data-r="${coords.r}"][data-c="${coords.c}"]`);
        if (cell) cell.classList.add("click-anchor");
        this.actualizarPreviewPalabraSopa(this.sopaGrid[coords.r][coords.c]);
      } else {
        const start = this.sopaClickStart;
        const end = coords;
        this.sopaClickStart = null;
        document.querySelectorAll(".sopa-cell").forEach(c => c.classList.remove("click-anchor"));

        const dr = end.r - start.r;
        const dc = end.c - start.c;
        const stepR = dr === 0 ? 0 : dr > 0 ? 1 : -1;
        const stepC = dc === 0 ? 0 : dc > 0 ? 1 : -1;
        const lenR = Math.abs(dr);
        const lenC = Math.abs(dc);

        if (dr === 0 || dc === 0 || lenR === lenC) {
          const steps = Math.max(lenR, lenC);
          const path = [];
          for (let i = 0; i <= steps; i++) {
            path.push({ r: start.r + stepR * i, c: start.c + stepC * i });
          }
          this.sopaCurrentPath = path;
          this.finalizarSeleccionSopa();
        } else {
          GymAudio.error();
        }
      }
    }

    resaltarCaminoTemporal() {
      document.querySelectorAll(".sopa-cell").forEach(c => c.classList.remove("selecting"));
      this.sopaCurrentPath.forEach(pt => {
        const cell = document.querySelector(`.sopa-cell[data-r="${pt.r}"][data-c="${pt.c}"]`);
        if (cell) cell.classList.add("selecting");
      });
      this.renderSopaSvgOverlay();
    }

    finalizarSeleccionSopa() {
      this.sopaSelecting = false;
      document.querySelectorAll(".sopa-cell").forEach(c => c.classList.remove("selecting"));

      if (this.sopaCurrentPath.length === 0) return;

      const palabraFormada = this.sopaCurrentPath.map(pt => this.sopaGrid[pt.r][pt.c]).join("");
      const palabraInvertida = palabraFormada.split("").reverse().join("");

      let acertada = null;
      for (const p of this.sopaPlacements) {
        if (!p.found && (p.word === palabraFormada || p.word === palabraInvertida)) {
          const cellsMatch =
            this.coincidenCeldas(p.cells, this.sopaCurrentPath) ||
            this.coincidenCeldas(p.cells, [...this.sopaCurrentPath].reverse());
          if (cellsMatch) {
            acertada = p;
            break;
          }
        }
      }

      if (acertada) {
        acertada.found = true;
        this.sopaFoundCount++;
        GymAudio.foundWord();
        GymStats.recordWordFound();

        this.marcarPalabraEncontradaUI(acertada);
        this.renderSopaSvgOverlay();
        this.mostrarMensajeFeedback(I18N.wordFoundMsg(acertada.word), "success");

        if (this.sopaFoundCount === this.sopaPlacements.length) {
          this.victoriaSopa();
        }
      } else {
        GymAudio.error();
      }

      this.sopaCurrentPath = [];
      this.sopaStartCell = null;
      this.actualizarPreviewPalabraSopa("");
      this.renderSopaSvgOverlay();
    }

    coincidenCeldas(a, b) {
      if (a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (a[i].r !== b[i].r || a[i].c !== b[i].c) return false;
      }
      return true;
    }

    marcarPalabraEncontradaUI(placement) {
      const chip = document.querySelector(`.sopa-word-chip[data-word="${placement.word}"]`);
      if (chip) {
        chip.classList.add("found");
        const color = COLORES_PALABRAS[placement.colorIndex];
        chip.style.borderColor = color.dot;
        chip.style.color = color.dot;
      }

      placement.cells.forEach((pt, idx) => {
        const cell = document.querySelector(`.sopa-cell[data-r="${pt.r}"][data-c="${pt.c}"]`);
        if (cell) {
          cell.classList.add("found", "just-found");
          cell.setAttribute("data-color-idx", placement.colorIndex);
          cell.style.animationDelay = `${idx * 25}ms`;
          setTimeout(() => cell.classList.remove("just-found"), 650);
        }
      });

      const total = this.sopaPlacements.length;
      const pct = Math.round((this.sopaFoundCount / total) * 100);
      const counterEl = document.getElementById("sopa-found-counter");
      const fillEl = document.getElementById("sopa-progress-fill");
      if (counterEl) counterEl.textContent = `${this.sopaFoundCount} / ${total}`;
      if (fillEl) fillEl.style.width = `${pct}%`;
    }

    renderSopaSvgOverlay() {
      const svg = document.getElementById("sopa-svg-overlay");
      const grid = document.getElementById("sopa-grid-board");
      if (!svg || !grid) return;

      const N = this.sopaSize;
      const step = 100 / N;
      const half = step / 2;

      let markup = "";

      // Dibujar palabras ya encontradas
      this.sopaPlacements.forEach(p => {
        if (p.found) {
          const first = p.cells[0];
          const last = p.cells[p.cells.length - 1];
          const x1 = first.c * step + half;
          const y1 = first.r * step + half;
          const x2 = last.c * step + half;
          const y2 = last.r * step + half;
          const color = COLORES_PALABRAS[p.colorIndex] || COLORES_PALABRAS[0];

          markup += `
            <line
              x1="${x1}%" y1="${y1}%" x2="${x2}%" y2="${y2}%"
              stroke="${color.stroke}"
              stroke-width="${step * 0.76}%"
              stroke-linecap="round"
            />
          `;
        }
      });

      // Dibujar selección activa
      if (this.sopaCurrentPath.length > 1) {
        const first = this.sopaCurrentPath[0];
        const last = this.sopaCurrentPath[this.sopaCurrentPath.length - 1];
        const x1 = first.c * step + half;
        const y1 = first.r * step + half;
        const x2 = last.c * step + half;
        const y2 = last.r * step + half;

        markup += `
          <line
            x1="${x1}%" y1="${y1}%" x2="${x2}%" y2="${y2}%"
            stroke="rgba(0, 168, 255, 0.55)"
            stroke-width="${step * 0.74}%"
            stroke-linecap="round"
            stroke-dasharray="2, 1"
          />
        `;
      }

      svg.innerHTML = markup;
    }

    actualizarPreviewPalabraSopa(texto) {
      const lettersEl = document.getElementById("sopa-live-letters");
      const pillEl = document.getElementById("sopa-live-preview");
      if (lettersEl) lettersEl.textContent = texto || "—";
      if (pillEl) pillEl.classList.toggle("active", Boolean(texto));
    }

    mostrarMensajeFeedback(html, tipo = "info") {
      const msg = document.getElementById("sopa-status-msg");
      if (!msg) return;
      msg.className = `puzzle-status-bar ${tipo}`;
      msg.innerHTML = html;
    }

    darPistaSopa() {
      const noEncontradas = this.sopaPlacements.filter(p => !p.found);
      if (noEncontradas.length === 0) return;

      const randomP = noEncontradas[Math.floor(Math.random() * noEncontradas.length)];
      const firstCell = randomP.cells[0];
      const cellEl = document.querySelector(`.sopa-cell[data-r="${firstCell.r}"][data-c="${firstCell.c}"]`);

      if (cellEl) {
        cellEl.classList.add("hint-pulse");
        GymAudio.playTone(720, "sine", 0.2, 0.05);
        this.mostrarMensajeFeedback(I18N.sopaHintMsg(randomP.word), "warning");
        setTimeout(() => cellEl.classList.remove("hint-pulse"), 3500);
      }
    }

    resolverSopaCompleta() {
      if (!confirm(I18N.sopaRevealConfirm)) return;
      this.sopaPlacements.forEach(p => {
        if (!p.found) {
          p.found = true;
          this.marcarPalabraEncontradaUI(p);
        }
      });
      this.renderSopaSvgOverlay();
      this.mostrarMensajeFeedback(I18N.sopaSolvedMsg, "info");
    }

    victoriaSopa() {
      if (this.sopaCompleted) return;
      this.sopaCompleted = true;
      if (this.sopaTimerId) clearInterval(this.sopaTimerId);
      GymAudio.victory();
      GymStats.recordSolve();
      this.updateStatsDisplay();

      const timeStr = this.formatearTiempoMMSS(this.sopaSeconds);
      const mins = Math.floor(this.sopaSeconds / 60);
      const secs = this.sopaSeconds % 60;
      const total = this.sopaPlacements.length;

      // Guardar mejor tiempo por modo/tamaño
      let isNewRecord = false;
      try {
        const raw = localStorage.getItem("ruichis_sopa_best_v1");
        const bests = raw ? JSON.parse(raw) : {};
        if (typeof bests[this.sopaMode] !== "number" || this.sopaSeconds < bests[this.sopaMode]) {
          bests[this.sopaMode] = this.sopaSeconds;
          localStorage.setItem("ruichis_sopa_best_v1", JSON.stringify(bests));
          isNewRecord = true;
        }
      } catch (e) {}
      this.actualizarMejorTiempoSopaUI();

      this.mostrarMensajeFeedback(
        I18N.sopaVictoryMsg(mins, secs),
        "success"
      );

      const modeLabels = {
        "12": I18N.sopaModeLabel("12"),
        "14": I18N.sopaModeLabel("14"),
        "16": I18N.sopaModeLabel("16"),
        "diario": I18N.sopaModeLabel("diario")
      };
      const overlay = document.getElementById("sopa-victory-overlay");
      const timeEl = document.getElementById("sopa-victory-time");
      const wordsEl = document.getElementById("sopa-victory-words");
      const modeEl = document.getElementById("sopa-victory-mode");
      const badgeEl = document.getElementById("sopa-victory-record-badge");

      if (timeEl) timeEl.textContent = timeStr;
      if (wordsEl) wordsEl.textContent = `${total} / ${total}`;
      if (modeEl) modeEl.textContent = modeLabels[this.sopaMode] || `${this.sopaSize}×${this.sopaSize}`;
      if (badgeEl) badgeEl.hidden = !isNewRecord;
      if (overlay) overlay.hidden = false;

      this.lanzarConfetiEn(".sopa-board-frame");
    }

    compartirResultadoSopa(btn) {
      const config = ACTIVE_TEMAS_SOPA[this.sopaTemaActual] || ACTIVE_TEMAS_SOPA.cultura_historia;
      const label = this.sopaMode === "diario"
        ? `${I18N.sopaModeLabel("diario")} (${this.obtenerFechaHoyKey()})`
        : I18N.sopaModeLabel(this.sopaMode);
      const timeStr = this.formatearTiempoMMSS(this.sopaSeconds);
      const total = this.sopaPlacements.length;
      const shareText = I18N.sopaShare(config.nombre, label, timeStr, total);

      const markCopied = () => {
        if (!btn) return;
        const orig = btn.innerHTML;
        btn.innerHTML = `${iconSvg("check")} ${I18N.sopaCopied}`;
        setTimeout(() => { btn.innerHTML = orig; }, 2200);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(shareText).then(markCopied).catch(() => {
          alert(shareText);
        });
      } else {
        alert(shareText);
      }
    }

    // =========================================================================
    // MOTOR 2: SUDOKU MAESTRO 9X9 CON PENCIL NOTES Y AUTO-CANDIDATOS
    // =========================================================================
    initSudokuGame() {
      const diffButtons = document.querySelectorAll("[data-sudoku-diff]");
      diffButtons.forEach(btn => {
        btn.addEventListener("click", () => {
          diffButtons.forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          this.sudokuDifficulty = btn.getAttribute("data-sudoku-diff");
          this.generarNuevoSudoku();
          GymAudio.click();
        });
      });

      const btnNuevo = document.getElementById("btn-sudoku-nuevo");
      if (btnNuevo) btnNuevo.addEventListener("click", () => {
        this.generarNuevoSudoku();
        GymAudio.click();
      });

      const btnNotas = document.getElementById("btn-sudoku-notas");
      if (btnNotas) {
        btnNotas.addEventListener("click", () => {
          this.sudokuNotesMode = !this.sudokuNotesMode;
          btnNotas.classList.toggle("active", this.sudokuNotesMode);
          btnNotas.setAttribute("aria-pressed", this.sudokuNotesMode ? "true" : "false");
          GymAudio.click();
        });
      }

      const btnAuto = document.getElementById("btn-sudoku-autocandidatos");
      if (btnAuto) btnAuto.addEventListener("click", () => this.calcularAutoCandidatos());

      const btnDeshacer = document.getElementById("btn-sudoku-deshacer");
      if (btnDeshacer) btnDeshacer.addEventListener("click", () => this.deshacerJugadaSudoku());

      const btnBorrar = document.getElementById("btn-sudoku-borrar");
      if (btnBorrar) btnBorrar.addEventListener("click", () => this.borrarCeldaActualSudoku());

      const btnPista = document.getElementById("btn-sudoku-pista");
      if (btnPista) btnPista.addEventListener("click", () => this.darPistaSudoku());

      const btnVerificar = document.getElementById("btn-sudoku-verificar");
      if (btnVerificar) btnVerificar.addEventListener("click", () => this.verificarSudoku());

      const btnImprimir = document.getElementById("btn-sudoku-imprimir");
      if (btnImprimir) btnImprimir.addEventListener("click", () => this.imprimirPasatiempoActual("sudoku"));

      const btnPausa = document.getElementById("btn-sudoku-pausa");
      if (btnPausa) btnPausa.addEventListener("click", () => this.togglePausaSudoku());

      const btnResume = document.getElementById("btn-sudoku-resume");
      if (btnResume) btnResume.addEventListener("click", () => this.togglePausaSudoku(false));

      const btnLivesMode = document.getElementById("btn-sudoku-lives-mode");
      if (btnLivesMode) {
        btnLivesMode.addEventListener("click", () => {
          this.sudokuLivesMode = !this.sudokuLivesMode;
          btnLivesMode.classList.toggle("active", this.sudokuLivesMode);
          btnLivesMode.setAttribute("aria-pressed", this.sudokuLivesMode ? "true" : "false");
          btnLivesMode.innerHTML = `${iconSvg("heart")} ${this.sudokuLivesMode ? I18N.livesOn : I18N.livesOff}`;
          this.actualizarContadorErroresSudoku();
          GymAudio.click();
        });
      }

      const btnStats = document.getElementById("btn-sudoku-stats");
      if (btnStats) btnStats.addEventListener("click", () => this.abrirModalEstadisticasSudoku());

      const btnStatsClose = document.getElementById("btn-sudoku-stats-close");
      if (btnStatsClose) {
        btnStatsClose.addEventListener("click", () => {
          const modal = document.getElementById("sudoku-stats-overlay");
          if (modal) modal.hidden = true;
          GymAudio.click();
        });
      }

      const btnRetrySame = document.getElementById("btn-sudoku-retry-same");
      if (btnRetrySame) btnRetrySame.addEventListener("click", () => this.reintentarMismoSudoku());

      const btnGameOverNew = document.getElementById("btn-sudoku-gameover-new");
      if (btnGameOverNew) btnGameOverNew.addEventListener("click", () => {
        this.generarNuevoSudoku();
        GymAudio.click();
      });

      const btnFastMode = document.getElementById("btn-sudoku-fast-mode");
      if (btnFastMode) {
        btnFastMode.addEventListener("click", () => {
          this.sudokuFastMode = !this.sudokuFastMode;
          btnFastMode.classList.toggle("active", this.sudokuFastMode);
          btnFastMode.setAttribute("aria-pressed", this.sudokuFastMode ? "true" : "false");
          if (!this.sudokuFastMode) {
            this.sudokuLockedNumber = null;
            document.querySelectorAll("[data-sudoku-num]").forEach(b => b.classList.remove("fast-active"));
            this.seleccionarCeldaSudoku(this.sudokuSelected.r, this.sudokuSelected.c);
          }
          GymAudio.click();
        });
      }

      const btnVictoryShare = document.getElementById("btn-sudoku-victory-share");
      if (btnVictoryShare) btnVictoryShare.addEventListener("click", () => this.compartirResultadoSudoku(btnVictoryShare));

      const btnVictoryNew = document.getElementById("btn-sudoku-victory-new");
      if (btnVictoryNew) btnVictoryNew.addEventListener("click", () => {
        this.generarNuevoSudoku();
        GymAudio.click();
      });

      const btnVictoryView = document.getElementById("btn-sudoku-victory-view");
      if (btnVictoryView) btnVictoryView.addEventListener("click", () => {
        const overlay = document.getElementById("sudoku-victory-overlay");
        if (overlay) overlay.hidden = true;
        GymAudio.click();
      });

      // Teclado numérico virtual
      document.querySelectorAll("[data-sudoku-num]").forEach(btn => {
        btn.addEventListener("click", () => {
          const num = parseInt(btn.getAttribute("data-sudoku-num"), 10);
          if (this.sudokuFastMode) {
            this.sudokuLockedNumber = this.sudokuLockedNumber === num ? null : num;
            document.querySelectorAll("[data-sudoku-num]").forEach(b => {
              b.classList.toggle("fast-active", parseInt(b.getAttribute("data-sudoku-num"), 10) === this.sudokuLockedNumber);
            });
            this.resaltarNumeroEnTablero(this.sudokuLockedNumber);
            GymAudio.click();
          } else {
            this.ingresarNumeroSudoku(num);
          }
        });
      });

      // Teclado físico
      window.addEventListener("keydown", (e) => {
        if (this.activeGame !== "sudoku" || this.sudokuPaused || this.sudokuGameOver) return;
        if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

        const key = e.key;
        if (key >= "1" && key <= "9") {
          this.ingresarNumeroSudoku(parseInt(key, 10));
        } else if (key === "Backspace" || key === "Delete") {
          this.borrarCeldaActualSudoku();
        } else if (key.toLowerCase() === "n") {
          if (btnNotas) btnNotas.click();
        } else if (key.toLowerCase() === "p") {
          this.togglePausaSudoku();
        } else if (key.toLowerCase() === "z" && (e.ctrlKey || e.metaKey)) {
          this.deshacerJugadaSudoku();
        } else if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(key)) {
          e.preventDefault();
          this.moverSeleccionSudoku(key);
        }
      });

      this.sudokuFastMode = false;
      this.sudokuLockedNumber = null;
      this.sudokuPaused = false;
      this.sudokuLivesMode = false;
      this.sudokuGameOver = false;

      if (!this.cargarPartidaSudoku()) {
        this.generarNuevoSudoku();
      }
      this.renderCalendarioDiarioSudoku();
    }

    obtenerFechaHoyKey(dateObj = new Date()) {
      const y = dateObj.getFullYear();
      const m = String(dateObj.getMonth() + 1).padStart(2, "0");
      const d = String(dateObj.getDate()).padStart(2, "0");
      return `${y}-${m}-${d}`;
    }

    obtenerHistorialDiarioSudoku() {
      try {
        const raw = localStorage.getItem("ruichis_sudoku_daily_history_v1");
        const arr = raw ? JSON.parse(raw) : [];
        return new Set(Array.isArray(arr) ? arr : []);
      } catch (e) {
        return new Set();
      }
    }

    registrarRetoDiarioCompletado() {
      const set = this.obtenerHistorialDiarioSudoku();
      set.add(this.obtenerFechaHoyKey());
      try {
        localStorage.setItem("ruichis_sudoku_daily_history_v1", JSON.stringify(Array.from(set)));
      } catch (e) {}
      this.renderCalendarioDiarioSudoku();
    }

    calcularRachaDiariaSudoku(datesSet) {
      let streak = 0;
      const cursor = new Date();
      const todayKey = this.obtenerFechaHoyKey(cursor);
      if (!datesSet.has(todayKey)) {
        cursor.setDate(cursor.getDate() - 1);
      }
      while (datesSet.has(this.obtenerFechaHoyKey(cursor))) {
        streak++;
        cursor.setDate(cursor.getDate() - 1);
      }
      return streak;
    }

    renderCalendarioDiarioSudoku() {
      const strip = document.getElementById("sudoku-daily-calendar-7d");
      const streakEl = document.getElementById("sudoku-daily-streak-val");
      const datesSet = this.obtenerHistorialDiarioSudoku();
      const streak = this.calcularRachaDiariaSudoku(datesSet);

      if (streakEl) {
        streakEl.textContent = `${streak} ${streak === 1 ? I18N.dayLowerOne : I18N.dayLowerMany}`;
      }
      if (!strip) return;

      const dayLetters = I18N.dayLetters;
      const items = [];
      for (let offset = 6; offset >= 0; offset--) {
        const dt = new Date();
        dt.setDate(dt.getDate() - offset);
        const key = this.obtenerFechaHoyKey(dt);
        const done = datesSet.has(key);
        const isToday = offset === 0;
        const letter = dayLetters[dt.getDay()];
        items.push(
          `<span class="daily-day-dot ${done ? "completed" : ""} ${isToday ? "today" : ""}" title="${key}${done ? " - " + I18N.completedLabel : isToday ? " - " + I18N.todayLabel : ""}">${done ? iconSvg("check", "rl-icon-xs") : letter}</span>`
        );
      }
      strip.innerHTML = items.join("");
    }

    crearRngSemilla(seedStr) {
      let h = 2166136261 >>> 0;
      for (let i = 0; i < seedStr.length; i++) {
        h ^= seedStr.charCodeAt(i);
        h = Math.imul(h, 16777619);
      }
      return () => {
        h += 0x6D2B79F5;
        let t = Math.imul(h ^ (h >>> 15), 1 | h);
        t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    formatearTiempoMMSS(totalSecs) {
      const mins = String(Math.floor(totalSecs / 60)).padStart(2, "0");
      const secs = String(totalSecs % 60).padStart(2, "0");
      return `${mins}:${secs}`;
    }

    actualizarMejorTiempoUI() {
      const bestEl = document.getElementById("sudoku-best-time");
      if (!bestEl) return;
      try {
        const raw = localStorage.getItem("ruichis_sudoku_best_v1");
        const bests = raw ? JSON.parse(raw) : {};
        const sec = bests[this.sudokuDifficulty];
        bestEl.textContent = typeof sec === "number" ? this.formatearTiempoMMSS(sec) : "--:--";
      } catch (e) {
        bestEl.textContent = "--:--";
      }
    }

    togglePausaSudoku(forceState) {
      if (this.sudokuCompleted) return;
      this.sudokuPaused = typeof forceState === "boolean" ? forceState : !this.sudokuPaused;
      const pauseOverlay = document.getElementById("sudoku-pause-overlay");
      const btnPausa = document.getElementById("btn-sudoku-pausa");
      if (pauseOverlay) pauseOverlay.hidden = !this.sudokuPaused;
      if (btnPausa) btnPausa.innerHTML = `${iconSvg(this.sudokuPaused ? "play" : "pause")} ${this.sudokuPaused ? I18N.resumeLabel : I18N.pauseLabel}`;
      GymAudio.click();
    }

    guardarPartidaSudoku() {
      if (this.sudokuCompleted) {
        try { localStorage.removeItem("ruichis_sudoku_saved_v1"); } catch (e) {}
        return;
      }
      try {
        const payload = {
          difficulty: this.sudokuDifficulty,
          dailyDate: this.sudokuDifficulty === "diario" ? this.obtenerFechaHoyKey() : null,
          solution: this.sudokuSolution,
          initial: this.sudokuInitial,
          board: this.sudokuBoard,
          notes: this.sudokuNotes.map(row => row.map(s => Array.from(s))),
          seconds: this.sudokuSeconds,
          mistakes: this.sudokuMistakes
        };
        localStorage.setItem("ruichis_sudoku_saved_v1", JSON.stringify(payload));
      } catch (e) {}
    }

    cargarPartidaSudoku() {
      try {
        const raw = localStorage.getItem("ruichis_sudoku_saved_v1");
        if (!raw) return false;
        const data = JSON.parse(raw);
        if (!data || !Array.isArray(data.board) || !Array.isArray(data.solution) || !Array.isArray(data.initial)) {
          return false;
        }
        if (data.difficulty === "diario" && data.dailyDate !== this.obtenerFechaHoyKey()) {
          return false;
        }
        this.sudokuDifficulty = data.difficulty || "medio";
        this.sudokuSolution = data.solution;
        this.sudokuInitial = data.initial;
        this.sudokuBoard = data.board;
        this.sudokuNotes = (data.notes || []).map(row => row.map(arr => new Set(arr))) ||
          Array.from({ length: 9 }, () => Array.from({ length: 9 }, () => new Set()));
        this.sudokuHistory = [];
        this.sudokuSelected = { r: 0, c: 0 };
        this.sudokuMistakes = data.mistakes || 0;
        this.sudokuCompleted = false;
        this.sudokuPaused = false;

        document.querySelectorAll("[data-sudoku-diff]").forEach(b => {
          b.classList.toggle("active", b.getAttribute("data-sudoku-diff") === this.sudokuDifficulty);
        });

        this.actualizarContadorErroresSudoku();
        this.actualizarMejorTiempoUI();
        this.iniciarTimerSudoku(data.seconds || 0);
        this.renderSudokuGrid();
        this.actualizarProgresoYTecladoSudoku();
        return true;
      } catch (e) {
        return false;
      }
    }

    generarNuevoSudoku() {
      const rng = this.sudokuDifficulty === "diario"
        ? this.crearRngSemilla(`ruichis-sudoku-${this.obtenerFechaHoyKey()}`)
        : Math.random;

      this.sudokuSolution = this.generarTableroCompletoValido(rng);
      this.sudokuInitial = this.vaciarCeldasSegunDificultad(this.sudokuSolution, this.sudokuDifficulty, rng);
      this.sudokuBoard = this.sudokuInitial.map(row => [...row]);
      this.sudokuNotes = Array.from({ length: 9 }, () => Array.from({ length: 9 }, () => new Set()));
      this.sudokuHistory = [];
      this.sudokuSelected = { r: 0, c: 0 };
      this.sudokuMistakes = 0;
      this.sudokuCompleted = false;
      this.sudokuPaused = false;
      this.sudokuGameOver = false;

      const overlay = document.getElementById("sudoku-victory-overlay");
      if (overlay) overlay.hidden = true;
      const pauseOverlay = document.getElementById("sudoku-pause-overlay");
      if (pauseOverlay) pauseOverlay.hidden = true;
      const gameOverOverlay = document.getElementById("sudoku-gameover-overlay");
      if (gameOverOverlay) gameOverOverlay.hidden = true;
      const statsOverlay = document.getElementById("sudoku-stats-overlay");
      if (statsOverlay) statsOverlay.hidden = true;
      const btnPausa = document.getElementById("btn-sudoku-pausa");
      if (btnPausa) btnPausa.innerHTML = `${iconSvg("pause")} ${I18N.pauseLabel}`;

      this.actualizarContadorErroresSudoku();
      this.actualizarMejorTiempoUI();
      const msg = document.getElementById("sudoku-status-msg");
      if (msg) {
        msg.className = "puzzle-status-bar";
        msg.innerHTML = this.sudokuDifficulty === "diario"
          ? I18N.dailySudokuBar(this.obtenerFechaHoyKey())
          : I18N.defaultSudokuBar;
      }

      this.iniciarTimerSudoku(0);
      this.renderSudokuGrid();
      this.actualizarProgresoYTecladoSudoku();
      this.guardarPartidaSudoku();
    }

    reintentarMismoSudoku() {
      this.sudokuBoard = this.sudokuInitial.map(row => [...row]);
      this.sudokuNotes = Array.from({ length: 9 }, () => Array.from({ length: 9 }, () => new Set()));
      this.sudokuHistory = [];
      this.sudokuMistakes = 0;
      this.sudokuCompleted = false;
      this.sudokuPaused = false;
      this.sudokuGameOver = false;

      const gameOverOverlay = document.getElementById("sudoku-gameover-overlay");
      if (gameOverOverlay) gameOverOverlay.hidden = true;

      this.actualizarContadorErroresSudoku();
      this.iniciarTimerSudoku(0);
      this.renderSudokuGrid();
      this.actualizarProgresoYTecladoSudoku();
      this.guardarPartidaSudoku();
      GymAudio.click();
    }

    generarTableroCompletoValido(rng = Math.random) {
      const board = Array.from({ length: 9 }, () => Array(9).fill(0));

      const esValido = (b, r, c, val) => {
        for (let i = 0; i < 9; i++) {
          if (b[r][i] === val || b[i][c] === val) return false;
        }
        const br = Math.floor(r / 3) * 3;
        const bc = Math.floor(c / 3) * 3;
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            if (b[br + i][bc + j] === val) return false;
          }
        }
        return true;
      };

      const resolver = (r = 0, c = 0) => {
        if (r === 9) return true;
        const nextR = c === 8 ? r + 1 : r;
        const nextC = c === 8 ? 0 : c + 1;

        const nums = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        for (let i = nums.length - 1; i > 0; i--) {
          const j = Math.floor(rng() * (i + 1));
          [nums[i], nums[j]] = [nums[j], nums[i]];
        }
        for (const val of nums) {
          if (esValido(board, r, c, val)) {
            board[r][c] = val;
            if (resolver(nextR, nextC)) return true;
            board[r][c] = 0;
          }
        }
        return false;
      };

      resolver();
      return board;
    }

    vaciarCeldasSegunDificultad(solucion, diff, rng = Math.random) {
      const board = solucion.map(row => [...row]);
      const pistasPorDiff = {
        facil: 44,
        medio: 34,
        dificil: 28,
        experto: 24,
        diario: 31
      };
      const pistasDeseadas = pistasPorDiff[diff] || 34;
      const celdasABorrar = 81 - pistasDeseadas;

      const indices = [];
      for (let i = 0; i < 81; i++) indices.push(i);
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
      }

      for (let i = 0; i < celdasABorrar; i++) {
        const idx = indices[i];
        const r = Math.floor(idx / 9);
        const c = idx % 9;
        board[r][c] = 0;
      }
      return board;
    }

    iniciarTimerSudoku(initialSeconds = 0) {
      if (this.sudokuTimerId) clearInterval(this.sudokuTimerId);
      this.sudokuSeconds = initialSeconds;
      const timerEl = document.getElementById("sudoku-timer");
      if (timerEl) timerEl.textContent = this.formatearTiempoMMSS(this.sudokuSeconds);

      this.sudokuTimerId = setInterval(() => {
        if (this.sudokuPaused || this.sudokuCompleted || this.sudokuGameOver) return;
        this.sudokuSeconds++;
        if (timerEl) timerEl.textContent = this.formatearTiempoMMSS(this.sudokuSeconds);
        if (this.sudokuSeconds % 5 === 0) {
          this.guardarPartidaSudoku();
        }
      }, 1000);
    }

    renderSudokuGrid() {
      const grid = document.getElementById("sudoku-grid-board");
      if (!grid) return;

      grid.innerHTML = "";
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          const val = this.sudokuBoard[r][c];
          const isGiven = this.sudokuInitial[r][c] !== 0;

          const cell = document.createElement("div");
          cell.className = `sudoku-cell ${isGiven ? "given" : ""}`;
          cell.setAttribute("data-r", r);
          cell.setAttribute("data-c", c);

          if (val !== 0) {
            cell.textContent = val;
          } else {
            this.renderPencilNotesEnCelda(cell, r, c);
          }

          cell.addEventListener("click", () => {
            if (this.sudokuPaused) return;
            this.seleccionarCeldaSudoku(r, c);
            if (this.sudokuFastMode && this.sudokuLockedNumber && this.sudokuInitial[r][c] === 0 && !this.sudokuCompleted) {
              this.ingresarNumeroSudoku(this.sudokuLockedNumber);
            } else {
              GymAudio.cellSelect();
            }
          });

          grid.appendChild(cell);
        }
      }

      this.seleccionarCeldaSudoku(this.sudokuSelected.r, this.sudokuSelected.c);
      this.actualizarConflictosSudoku();
    }

    verificarUnidadesCompletasSudoku(r, c) {
      const cellsToFlash = new Set();

      // Fila completa y correcta
      let rowComplete = true;
      for (let i = 0; i < 9; i++) {
        if (this.sudokuBoard[r][i] !== this.sudokuSolution[r][i]) {
          rowComplete = false;
          break;
        }
      }
      if (rowComplete) {
        for (let i = 0; i < 9; i++) cellsToFlash.add(`${r}-${i}`);
      }

      // Columna completa y correcta
      let colComplete = true;
      for (let i = 0; i < 9; i++) {
        if (this.sudokuBoard[i][c] !== this.sudokuSolution[i][c]) {
          colComplete = false;
          break;
        }
      }
      if (colComplete) {
        for (let i = 0; i < 9; i++) cellsToFlash.add(`${i}-${c}`);
      }

      // Bloque 3x3 completo y correcto
      const br = Math.floor(r / 3) * 3;
      const bc = Math.floor(c / 3) * 3;
      let boxComplete = true;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          if (this.sudokuBoard[br + i][bc + j] !== this.sudokuSolution[br + i][bc + j]) {
            boxComplete = false;
            break;
          }
        }
      }
      if (boxComplete) {
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            cellsToFlash.add(`${br + i}-${bc + j}`);
          }
        }
      }

      if (cellsToFlash.size > 0) {
        GymAudio.playTone(784, "triangle", 0.14, 0.05);
        cellsToFlash.forEach(key => {
          const [fr, fc] = key.split("-");
          const el = document.querySelector(`.sudoku-cell[data-r="${fr}"][data-c="${fc}"]`);
          if (el) {
            el.classList.remove("unit-flash");
            void el.offsetWidth;
            el.classList.add("unit-flash");
          }
        });
      }
    }

    actualizarContadorErroresSudoku() {
      const countEl = document.getElementById("sudoku-mistakes-count");
      const pillEl = document.getElementById("sudoku-mistakes-pill");
      const mistakes = this.sudokuMistakes || 0;
      if (countEl) {
        countEl.textContent = this.sudokuLivesMode ? `${mistakes} / 3` : String(mistakes);
      }
      if (pillEl) pillEl.classList.toggle("has-error", mistakes > 0);
    }

    resaltarNumeroEnTablero(targetNum) {
      document.querySelectorAll(".sudoku-cell").forEach(cell => {
        const cr = parseInt(cell.getAttribute("data-r"), 10);
        const cc = parseInt(cell.getAttribute("data-c"), 10);
        const val = this.sudokuBoard[cr][cc];
        cell.classList.toggle("match-number", Boolean(targetNum) && val === targetNum);
      });
    }

    tieneConflictoReglaSudoku(r, c, val) {
      if (val === 0) return false;
      for (let i = 0; i < 9; i++) {
        if (i !== c && this.sudokuBoard[r][i] === val) return true;
        if (i !== r && this.sudokuBoard[i][c] === val) return true;
      }
      const br = Math.floor(r / 3) * 3;
      const bc = Math.floor(c / 3) * 3;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          const rr = br + i;
          const cc = bc + j;
          if ((rr !== r || cc !== c) && this.sudokuBoard[rr][cc] === val) return true;
        }
      }
      return false;
    }

    actualizarConflictosSudoku() {
      document.querySelectorAll(".sudoku-cell").forEach(cell => {
        const r = parseInt(cell.getAttribute("data-r"), 10);
        const c = parseInt(cell.getAttribute("data-c"), 10);
        const val = this.sudokuBoard[r][c];
        const isGiven = this.sudokuInitial[r][c] !== 0;

        const isWrong = val !== 0 && !isGiven && (val !== this.sudokuSolution[r][c] || this.tieneConflictoReglaSudoku(r, c, val));
        cell.classList.toggle("conflict", isWrong);
      });
    }

    renderPencilNotesEnCelda(cellEl, r, c) {
      const notes = this.sudokuNotes[r][c];
      if (!notes || notes.size === 0) {
        cellEl.innerHTML = "";
        return;
      }

      let pencilHtml = '<div class="sudoku-pencil-grid">';
      for (let n = 1; n <= 9; n++) {
        pencilHtml += `<span class="sudoku-pencil-digit">${notes.has(n) ? n : ""}</span>`;
      }
      pencilHtml += "</div>";
      cellEl.innerHTML = pencilHtml;
    }

    seleccionarCeldaSudoku(r, c) {
      this.sudokuSelected = { r, c };
      const currentVal = (this.sudokuFastMode && this.sudokuLockedNumber) ? this.sudokuLockedNumber : this.sudokuBoard[r][c];
      const boxR = Math.floor(r / 3) * 3;
      const boxC = Math.floor(c / 3) * 3;

      document.querySelectorAll(".sudoku-cell").forEach(cell => {
        const cr = parseInt(cell.getAttribute("data-r"), 10);
        const cc = parseInt(cell.getAttribute("data-c"), 10);
        const val = this.sudokuBoard[cr][cc];

        cell.classList.remove("selected", "highlighted", "match-number");

        if (cr === r && cc === c) {
          cell.classList.add("selected");
        } else if (cr === r || cc === c || (Math.floor(cr / 3) * 3 === boxR && Math.floor(cc / 3) * 3 === boxC)) {
          cell.classList.add("highlighted");
        }

        if (currentVal !== 0 && val === currentVal) {
          cell.classList.add("match-number");
        }
      });
    }

    moverSeleccionSudoku(dir) {
      let { r, c } = this.sudokuSelected;
      if (dir === "ArrowUp") r = (r - 1 + 9) % 9;
      if (dir === "ArrowDown") r = (r + 1) % 9;
      if (dir === "ArrowLeft") c = (c - 1 + 9) % 9;
      if (dir === "ArrowRight") c = (c + 1) % 9;
      this.seleccionarCeldaSudoku(r, c);
    }

    ingresarNumeroSudoku(num) {
      if (this.sudokuCompleted || this.sudokuPaused || this.sudokuGameOver) return;
      const { r, c } = this.sudokuSelected;
      if (this.sudokuInitial[r][c] !== 0) {
        GymAudio.error();
        return;
      }

      this.guardarEstadoHistorialSudoku();

      const cellEl = document.querySelector(`.sudoku-cell[data-r="${r}"][data-c="${c}"]`);
      const msg = document.getElementById("sudoku-status-msg");

      if (this.sudokuNotesMode) {
        const notes = this.sudokuNotes[r][c];
        if (notes.has(num)) notes.delete(num);
        else notes.add(num);
        this.sudokuBoard[r][c] = 0;
        GymAudio.click();
        this.renderPencilNotesEnCelda(cellEl, r, c);
      } else {
        this.sudokuBoard[r][c] = num;
        this.sudokuNotes[r][c].clear();
        if (cellEl) cellEl.textContent = num;

        const esIncorrecto = num !== this.sudokuSolution[r][c];
        if (esIncorrecto) {
          this.sudokuMistakes++;
          this.actualizarContadorErroresSudoku();
          GymAudio.error();

          if (cellEl) {
            cellEl.classList.remove("error-shake", "correct-pop");
            void cellEl.offsetWidth;
            cellEl.classList.add("error-shake");
          }

          if (msg) {
            const hayConflicto = this.tieneConflictoReglaSudoku(r, c, num);
            msg.className = "puzzle-status-bar warning";
            msg.innerHTML = hayConflicto
              ? I18N.conflictRuleMsg(num, r + 1, c + 1)
              : I18N.conflictWrongMsg(num, r + 1, c + 1);
          }

          if (this.sudokuLivesMode && this.sudokuMistakes >= 3) {
            this.sudokuGameOver = true;
            const overOverlay = document.getElementById("sudoku-gameover-overlay");
            if (overOverlay) overOverlay.hidden = false;
          }
        } else {
          GymAudio.playTone(400 + num * 40, "sine", 0.05, 0.04);
          if (cellEl) {
            cellEl.classList.remove("error-shake", "correct-pop");
            void cellEl.offsetWidth;
            cellEl.classList.add("correct-pop");
          }
          this.limpiarNotasEnParesSudoku(r, c, num);
          this.verificarUnidadesCompletasSudoku(r, c);

          if (msg && msg.classList.contains("warning")) {
            msg.className = "puzzle-status-bar";
            msg.innerHTML = I18N.cellFixedMsg;
          }
        }
      }

      this.actualizarConflictosSudoku();
      this.actualizarProgresoYTecladoSudoku();
      this.seleccionarCeldaSudoku(r, c);
      this.guardarPartidaSudoku();

      if (this.esTableroCompletoSudoku()) {
        this.victoriaSudoku();
      }
    }

    limpiarNotasEnParesSudoku(r, c, num) {
      const boxR = Math.floor(r / 3) * 3;
      const boxC = Math.floor(c / 3) * 3;

      for (let i = 0; i < 9; i++) {
        this.sudokuNotes[r][i].delete(num);
        this.sudokuNotes[i][c].delete(num);
      }
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          this.sudokuNotes[boxR + i][boxC + j].delete(num);
        }
      }

      document.querySelectorAll(".sudoku-cell").forEach(cell => {
        const cr = parseInt(cell.getAttribute("data-r"), 10);
        const cc = parseInt(cell.getAttribute("data-c"), 10);
        if (this.sudokuBoard[cr][cc] === 0) {
          this.renderPencilNotesEnCelda(cell, cr, cc);
        }
      });
    }

    borrarCeldaActualSudoku() {
      if (this.sudokuCompleted || this.sudokuPaused) return;
      const { r, c } = this.sudokuSelected;
      if (this.sudokuInitial[r][c] !== 0) return;

      this.guardarEstadoHistorialSudoku();
      this.sudokuBoard[r][c] = 0;
      this.sudokuNotes[r][c].clear();

      const cellEl = document.querySelector(`.sudoku-cell[data-r="${r}"][data-c="${c}"]`);
      if (cellEl) {
        cellEl.textContent = "";
        cellEl.classList.remove("conflict", "error-shake", "correct-pop");
      }

      GymAudio.click();
      this.actualizarConflictosSudoku();
      this.actualizarProgresoYTecladoSudoku();
      this.seleccionarCeldaSudoku(r, c);
      this.guardarPartidaSudoku();
    }

    guardarEstadoHistorialSudoku() {
      const snapshot = {
        board: this.sudokuBoard.map(row => [...row]),
        notes: this.sudokuNotes.map(row => row.map(set => new Set(set)))
      };
      this.sudokuHistory.push(snapshot);
      if (this.sudokuHistory.length > 30) this.sudokuHistory.shift();
    }

    deshacerJugadaSudoku() {
      if (this.sudokuCompleted || this.sudokuPaused || this.sudokuHistory.length === 0) return;
      const prev = this.sudokuHistory.pop();
      this.sudokuBoard = prev.board;
      this.sudokuNotes = prev.notes;
      this.renderSudokuGrid();
      this.actualizarConflictosSudoku();
      this.actualizarProgresoYTecladoSudoku();
      this.guardarPartidaSudoku();
      GymAudio.click();
    }

    calcularAutoCandidatos() {
      this.guardarEstadoHistorialSudoku();
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          if (this.sudokuBoard[r][c] === 0) {
            this.sudokuNotes[r][c] = this.obtenerCandidatosValidos(r, c);
            const cellEl = document.querySelector(`.sudoku-cell[data-r="${r}"][data-c="${c}"]`);
            if (cellEl) this.renderPencilNotesEnCelda(cellEl, r, c);
          }
        }
      }
      GymAudio.playTone(700, "sine", 0.12, 0.05);
      const msg = document.getElementById("sudoku-status-msg");
      if (msg) msg.innerHTML = I18N.autoCandidatesMsg;
    }

    obtenerCandidatosValidos(r, c) {
      const usados = new Set();
      for (let i = 0; i < 9; i++) {
        if (this.sudokuBoard[r][i] !== 0) usados.add(this.sudokuBoard[r][i]);
        if (this.sudokuBoard[i][c] !== 0) usados.add(this.sudokuBoard[i][c]);
      }
      const br = Math.floor(r / 3) * 3;
      const bc = Math.floor(c / 3) * 3;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          if (this.sudokuBoard[br + i][bc + j] !== 0) usados.add(this.sudokuBoard[br + i][bc + j]);
        }
      }

      const validos = new Set();
      for (let n = 1; n <= 9; n++) {
        if (!usados.has(n)) validos.add(n);
      }
      return validos;
    }

    darPistaSudoku() {
      if (this.sudokuCompleted || this.sudokuPaused || this.sudokuGameOver) return;
      const vacias = [];
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          if (this.sudokuBoard[r][c] === 0) {
            const candidatos = this.obtenerCandidatosValidos(r, c);
            vacias.push({ r, c, candidatos });
          }
        }
      }
      if (vacias.length === 0) return;

      vacias.sort((a, b) => a.candidatos.size - b.candidatos.size);
      const mejor = vacias[0];
      const numCorrecto = this.sudokuSolution[mejor.r][mejor.c];
      const esCandidatoUnico = mejor.candidatos.size === 1 && mejor.candidatos.has(numCorrecto);

      this.seleccionarCeldaSudoku(mejor.r, mejor.c);
      this.ingresarNumeroSudoku(numCorrecto);

      GymAudio.playTone(620, "sine", 0.15, 0.05);
      const msg = document.getElementById("sudoku-status-msg");
      if (msg) {
        msg.className = "puzzle-status-bar";
        msg.innerHTML = esCandidatoUnico
          ? I18N.hintSingleMsg(mejor.r + 1, mejor.c + 1, numCorrecto)
          : I18N.hintStratMsg(mejor.r + 1, mejor.c + 1, numCorrecto, mejor.candidatos.size);
      }
    }

    verificarSudoku() {
      let errores = 0;
      document.querySelectorAll(".sudoku-cell").forEach(cell => {
        const r = parseInt(cell.getAttribute("data-r"), 10);
        const c = parseInt(cell.getAttribute("data-c"), 10);
        const val = this.sudokuBoard[r][c];

        cell.classList.remove("conflict");
        if (val !== 0 && val !== this.sudokuSolution[r][c]) {
          cell.classList.add("conflict");
          errores++;
        }
      });

      const msg = document.getElementById("sudoku-status-msg");
      if (msg) {
        if (errores === 0) {
          GymAudio.foundWord();
          msg.className = "puzzle-status-bar success";
          msg.innerHTML = I18N.verifyOkMsg;
        } else {
          GymAudio.error();
          msg.className = "puzzle-status-bar warning";
          msg.innerHTML = I18N.verifyErrMsg(errores);
        }
      }
    }

    actualizarProgresoYTecladoSudoku() {
      const conteo = Array(10).fill(0);
      let llenas = 0;

      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          const val = this.sudokuBoard[r][c];
          if (val !== 0) {
            conteo[val]++;
            llenas++;
          }
        }
      }

      for (let n = 1; n <= 9; n++) {
        const rem = 9 - conteo[n];
        const btn = document.querySelector(`[data-sudoku-num="${n}"]`);
        if (btn) {
          const remEl = btn.querySelector(".numpad-rem");
          if (remEl) remEl.textContent = rem > 0 ? rem : "OK";
          btn.classList.toggle("digit-complete", rem <= 0);
        }
      }

      const counterEl = document.getElementById("sudoku-progress-counter");
      if (counterEl) counterEl.textContent = `${llenas} / 81`;
    }

    esTableroCompletoSudoku() {
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          if (this.sudokuBoard[r][c] !== this.sudokuSolution[r][c]) {
            return false;
          }
        }
      }
      return true;
    }

    victoriaSudoku() {
      if (this.sudokuTimerId) clearInterval(this.sudokuTimerId);
      this.sudokuCompleted = true;
      this.guardarPartidaSudoku();
      GymAudio.victory();
      GymStats.recordSolve();
      this.updateStatsDisplay();

      const mins = Math.floor(this.sudokuSeconds / 60);
      const secs = this.sudokuSeconds % 60;
      const formattedTime = this.formatearTiempoMMSS(this.sudokuSeconds);
      const diffLabels = I18N.diffLabels;

      let isNewRecord = false;
      try {
        const raw = localStorage.getItem("ruichis_sudoku_best_v1");
        const bests = raw ? JSON.parse(raw) : {};
        const prevBest = bests[this.sudokuDifficulty];
        if (typeof prevBest !== "number" || this.sudokuSeconds < prevBest) {
          bests[this.sudokuDifficulty] = this.sudokuSeconds;
          localStorage.setItem("ruichis_sudoku_best_v1", JSON.stringify(bests));
          isNewRecord = true;
        }
      } catch (e) {}
      this.actualizarMejorTiempoUI();

      try {
        const rawStats = localStorage.getItem("ruichis_sudoku_stats_v1");
        const st = rawStats ? JSON.parse(rawStats) : { won: 0, perfect: 0, dailyCompleted: 0 };
        st.won = (st.won || 0) + 1;
        if (this.sudokuMistakes === 0) st.perfect = (st.perfect || 0) + 1;
        if (this.sudokuDifficulty === "diario") {
          st.dailyCompleted = (st.dailyCompleted || 0) + 1;
          this.registrarRetoDiarioCompletado();
        }
        localStorage.setItem("ruichis_sudoku_stats_v1", JSON.stringify(st));
      } catch (e) {}

      const msg = document.getElementById("sudoku-status-msg");
      if (msg) {
        msg.className = "puzzle-status-bar success";
        msg.innerHTML = I18N.sudokuVictoryMsg(mins, secs, this.sudokuMistakes);
      }

      const overlay = document.getElementById("sudoku-victory-overlay");
      const timeEl = document.getElementById("sudoku-victory-time");
      const mistakesEl = document.getElementById("sudoku-victory-mistakes");
      const diffEl = document.getElementById("sudoku-victory-diff");
      const subtitleEl = document.getElementById("sudoku-victory-subtitle");
      const recordBadge = document.getElementById("sudoku-victory-record-badge");

      if (timeEl) timeEl.textContent = formattedTime;
      if (mistakesEl) mistakesEl.textContent = String(this.sudokuMistakes);
      if (diffEl) diffEl.textContent = diffLabels[this.sudokuDifficulty] || "Medio";
      if (recordBadge) recordBadge.hidden = !isNewRecord;
      if (subtitleEl) {
        subtitleEl.textContent = this.sudokuMistakes === 0
          ? I18N.sudokuPerfectSub
          : I18N.sudokuDoneSub;
      }
      if (overlay) overlay.hidden = false;
      this.lanzarConfetiEn(".sudoku-board-frame");
    }

    lanzarConfetiEn(selector = ".sudoku-board-frame") {
      const frame = document.querySelector(selector);
      if (!frame) return;
      const colors = ["#D4AF37", "#38BDF8", "#10B981", "#F59E0B", "#F43F5E"];
      for (let i = 0; i < 28; i++) {
        const piece = document.createElement("span");
        piece.className = "sudoku-confetti-piece";
        piece.style.left = `${Math.random() * 94 + 3}%`;
        piece.style.backgroundColor = colors[i % colors.length];
        piece.style.animationDelay = `${Math.random() * 0.45}s`;
        frame.appendChild(piece);
        setTimeout(() => piece.remove(), 2400);
      }
    }

    abrirModalEstadisticasSudoku() {
      const modal = document.getElementById("sudoku-stats-overlay");
      if (!modal) return;

      let st = { won: 0, perfect: 0, dailyCompleted: 0 };
      let bests = {};
      try {
        const rawStats = localStorage.getItem("ruichis_sudoku_stats_v1");
        if (rawStats) st = JSON.parse(rawStats);
        const rawBests = localStorage.getItem("ruichis_sudoku_best_v1");
        if (rawBests) bests = JSON.parse(rawBests);
      } catch (e) {}

      const wonEl = document.getElementById("stats-sudoku-won");
      const perfEl = document.getElementById("stats-sudoku-perfect");
      const dailyEl = document.getElementById("stats-sudoku-daily");
      const listEl = document.getElementById("stats-sudoku-best-list");

      if (wonEl) wonEl.textContent = String(st.won || 0);
      if (perfEl) perfEl.textContent = String(st.perfect || 0);
      if (dailyEl) dailyEl.textContent = String(st.dailyCompleted || 0);

      if (listEl) {
        const niveles = [
          { key: "facil", label: I18N.diffLabels.facil },
          { key: "medio", label: I18N.diffLabels.medio },
          { key: "dificil", label: I18N.diffLabels.dificil },
          { key: "experto", label: I18N.diffLabels.experto },
          { key: "diario", label: I18N.diffLabels.diario }
        ];
        listEl.innerHTML = niveles
          .map(n => {
            const val = typeof bests[n.key] === "number" ? this.formatearTiempoMMSS(bests[n.key]) : "—";
            return `<div class="stats-best-row"><span>${n.label}</span><strong>${val}</strong></div>`;
          })
          .join("");
      }

      modal.hidden = false;
      GymAudio.click();
    }

    compartirResultadoSudoku(btn) {
      const label = this.sudokuDifficulty === "diario"
        ? `${I18N.diffLabels.diario} (${this.obtenerFechaHoyKey()})`
        : (I18N.diffLabels[this.sudokuDifficulty] || I18N.diffLabels.medio);
      const timeStr = this.formatearTiempoMMSS(this.sudokuSeconds);
      const shareText = I18N.sudokuShare(label, timeStr, this.sudokuMistakes, this.sudokuMistakes === 0);

      const markCopied = () => {
        if (!btn) return;
        const orig = btn.innerHTML;
        btn.innerHTML = `${iconSvg("check")} ${I18N.sopaCopied}`;
        setTimeout(() => { btn.innerHTML = orig; }, 2200);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(shareText).then(markCopied).catch(() => {
          alert(shareText);
        });
      } else {
        alert(shareText);
      }
    }

    // =========================================================================
    // IMPRESIÓN LIMPIA EN FORMATO LIBRO PARA LLEVAR AL PAPEL FÍSICO
    // =========================================================================
    imprimirPasatiempoActual(tipo) {
      const win = window.open("", "_blank");
      if (!win) return;

      if (tipo === "sopa") {
        const config = ACTIVE_TEMAS_SOPA[this.sopaTemaActual] || ACTIVE_TEMAS_SOPA.cultura_historia;
        const rowsHtml = this.sopaGrid
          .map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`)
          .join("");

        const words = this.sopaCurrentWords && this.sopaCurrentWords.length
          ? this.sopaCurrentWords
          : config.palabras;
        const wordsHtml = words
          .map(w => `<span class="word-tag">□ ${w}</span>`)
          .join(" ");

        win.document.write(`
          <!DOCTYPE html>
          <html lang="${PAGE_LANG}">
          <head>
            <meta charset="UTF-8">
            <title>${config.nombre} — Ruichis Lab</title>
            <style>
              body { font-family: Georgia, serif; color: #111; max-width: 680px; margin: 24px auto; padding: 0 20px; text-align: center; }
              .header { border-bottom: 2px solid #111; padding-bottom: 12px; margin-bottom: 24px; }
              .imprint { font-size: 11px; letter-spacing: 3px; text-transform: uppercase; color: #444; }
              h1 { font-size: 20px; margin: 8px 0; font-family: Georgia, serif; }
              p.desc { font-size: 13px; color: #555; margin: 0; }
              table.grid { margin: 24px auto; border-collapse: collapse; }
              table.grid td { width: 32px; height: 32px; text-align: center; vertical-align: middle; font-family: 'Courier New', monospace; font-size: 16px; font-weight: bold; border: 1px solid #ddd; }
              .words-box { margin-top: 24px; padding: 16px; border: 1px solid #111; border-radius: 4px; text-align: left; }
              .word-tag { display: inline-block; width: 32%; margin-bottom: 8px; font-family: 'Courier New', monospace; font-size: 13px; }
              .footer { margin-top: 32px; text-align: center; font-size: 12px; color: #444; border-top: 1px solid #ccc; padding-top: 10px; }
            </style>
          </head>
          <body>
            <div class="header">
              <div class="imprint">${I18N.printSopaImprint}</div>
              <h1>${config.nombre} (${this.sopaSize}×${this.sopaSize})</h1>
              <p class="desc">${config.descripcion}</p>
            </div>
            <table class="grid">${rowsHtml}</table>
            <div class="words-box">${wordsHtml}</div>
            <div class="footer">
              ${I18N.printSopaFooter(config.libroTitulo)}
            </div>
            <script>window.onload = () => { window.print(); };</script>
          </body>
          </html>
        `);
        win.document.close();
      } else if (tipo === "sudoku") {
        const rowsHtml = this.sudokuBoard
          .map(
            (row, r) =>
              `<tr>${row
                .map((v, c) => {
                  const br = r === 2 || r === 5 ? "border-bottom: 2.5px solid #111;" : "";
                  const bc = c === 2 || c === 5 ? "border-right: 2.5px solid #111;" : "";
                  return `<td style="${br}${bc}">${v !== 0 ? v : ""}</td>`;
                })
                .join("")}</tr>`
          )
          .join("");

        win.document.write(`
          <!DOCTYPE html>
          <html lang="${PAGE_LANG}">
          <head>
            <meta charset="UTF-8">
            <title>Sudoku Maestro (${this.sudokuDifficulty.toUpperCase()}) — Ruichis Lab</title>
            <style>
              body { font-family: Georgia, serif; color: #111; max-width: 680px; margin: 24px auto; padding: 0 20px; text-align: center; }
              .header { border-bottom: 2px solid #111; padding-bottom: 12px; margin-bottom: 24px; }
              .imprint { font-size: 11px; letter-spacing: 3px; text-transform: uppercase; color: #444; }
              table.sudoku { margin: 24px auto; border-collapse: collapse; border: 3px solid #111; }
              table.sudoku td { width: 48px; height: 48px; text-align: center; vertical-align: middle; font-family: 'Courier New', monospace; font-size: 22px; font-weight: bold; border: 1px solid #999; }
              .footer { margin-top: 32px; font-size: 12px; color: #444; border-top: 1px solid #ccc; padding-top: 10px; }
            </style>
          </head>
          <body>
            <div class="header">
              <div class="imprint">${I18N.printSudokuImprint}</div>
              <h1>${I18N.printSudokuTitle((I18N.diffLabels[this.sudokuDifficulty] || this.sudokuDifficulty).toUpperCase())}</h1>
            </div>
            <table class="sudoku">${rowsHtml}</table>
            <div class="footer">
              ${I18N.printSudokuFooter}
            </div>
            <script>window.onload = () => { window.print(); };</script>
          </body>
          </html>
        `);
        win.document.close();
      }
    }
  }

  window.GimnasioMental = GimnasioMental;
})();
