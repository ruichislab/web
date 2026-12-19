// src/js/enciclopedia-datos.js
// Bilingual structured curriculum for Ruichis Lab Free AI Courses: From Zero to Research (5 Paths, 30 Lessons)
// UMD: works in both Browser and Node.js build scripts. Zero emojis.

(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
  if (typeof root !== 'undefined') {
    root.ENCICLOPEDIA_IA_CATEGORIAS = api.categorias;
    root.ENCICLOPEDIA_IA_ARTICULOS = api.articulos;
    root.ENCICLOPEDIA_IA_RUTAS = api.rutas;
  }
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';

  const categorias = [
    {
      "id": "todos",
      "nombre": "Todas las Áreas",
      "nombreEn": "All Areas",
      "icon": "globe"
    },
    {
      "id": "fundamentos",
      "nombre": "Fundamentos & ML",
      "nombreEn": "Foundations & ML",
      "icon": "cpu"
    },
    {
      "id": "deep-learning",
      "nombre": "Deep Learning & Transformers",
      "nombreEn": "Deep Learning & Transformers",
      "icon": "brain"
    },
    {
      "id": "genai-llms",
      "nombre": "LLMs & Modelos Abiertos",
      "nombreEn": "LLMs & Open Models",
      "icon": "layers"
    },
    {
      "id": "agentes-rag",
      "nombre": "Agentes, RAG & Prompts",
      "nombreEn": "Agents, RAG & Prompts",
      "icon": "sliders"
    },
    {
      "id": "multimodal",
      "nombre": "Visión, Voz & Video",
      "nombreEn": "Vision, Voice & Video",
      "icon": "eye"
    },
    {
      "id": "aplicada",
      "nombre": "IA en la Vida Real",
      "nombreEn": "Applied AI",
      "icon": "briefcase"
    },
    {
      "id": "sistemas",
      "nombre": "Datos, Hardware & Eval",
      "nombreEn": "Data, Hardware & Eval",
      "icon": "server"
    },
    {
      "id": "etica-futuro",
      "nombre": "Seguridad, Ética & AGI",
      "nombreEn": "Safety, Ethics & AGI",
      "icon": "shield-lock"
    }
  ];

  const rutas = [
    {
      "id": "1",
      "num": "01",
      "tituloEn": "Path 01: Zero to Fluency (No Math)",
      "titulo": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "shortTitleEn": "Zero to Fluency",
      "shortTitle": "De Cero a Fluidez",
      "badgeEn": "LEVEL 1 · NO MATH",
      "badge": "NIVEL 1 · SIN MATEMÁTICAS",
      "icon": "sparkles",
      "outcomeEn": "Understand how AI works in plain language, craft sharp prompts, apply it to work and study, and spot deepfakes.",
      "outcome": "Entiende cómo funciona la IA en lenguaje claro, diseña mejores prompts, aplícala al trabajo y estudio y detecta deepfakes.",
      "lessons": [
        "que-es-ia",
        "prompt-engineering",
        "ia-en-negocios-productividad",
        "ia-en-educacion-aprendizaje",
        "etica-privacidad-regulacion",
        "ciberseguridad-deepfakes-ia"
      ]
    },
    {
      "id": "2",
      "num": "02",
      "tituloEn": "Path 02: Core ML & Deep Learning",
      "titulo": "Ruta 02: Machine Learning y Deep Learning",
      "shortTitleEn": "Core ML & Deep Learning",
      "shortTitle": "ML y Deep Learning",
      "badgeEn": "LEVEL 2 · FOUNDATIONS",
      "badge": "NIVEL 2 · FUNDAMENTOS",
      "icon": "brain",
      "outcomeEn": "Master supervised learning, neural networks, scaling laws, reinforcement learning, computer vision, and AGI frontiers.",
      "outcome": "Domina el aprendizaje automático, redes neuronales, leyes de escalamiento, refuerzo, visión por computador y fronteras AGI.",
      "lessons": [
        "machine-learning",
        "redes-neuronales",
        "deep-learning",
        "aprendizaje-por-refuerzo",
        "vision-computacional",
        "historia-fronteras-agi"
      ]
    },
    {
      "id": "3",
      "num": "03",
      "tituloEn": "Path 03: Transformers, LLMs & Agents",
      "titulo": "Ruta 03: Transformers, LLMs y Agentes",
      "shortTitleEn": "Transformers, LLMs & Agents",
      "shortTitle": "Transformers, LLMs y Agentes",
      "badgeEn": "LEVEL 3 · LLM ARCHITECTURE",
      "badge": "NIVEL 3 · ARQUITECTURA LLM",
      "icon": "bolt",
      "outcomeEn": "Build intuition and mathematical fluency in self-attention, LLMs, LoRA fine-tuning, vector search, RAG, and MCP agents.",
      "outcome": "Desarrolla intuición y rigor en auto-atención, LLMs, fine-tuning con LoRA, búsqueda vectorial, RAG y agentes MCP.",
      "lessons": [
        "transformers-atencion",
        "llms-modelos-lenguaje",
        "fine-tuning-lora",
        "embeddings-espacios-vectoriales",
        "rag-generacion-aumentada",
        "agentes-autonomos"
      ]
    },
    {
      "id": "4",
      "num": "04",
      "tituloEn": "Path 04: Multimodal, Robotics & Medicine",
      "titulo": "Ruta 04: Multimodal, Robótica y Medicina",
      "shortTitleEn": "Multimodal, Robotics & Medicine",
      "shortTitle": "Multimodal, Robótica y Salud",
      "badgeEn": "LEVEL 4 · MULTIMODAL & PHYSICAL",
      "badge": "NIVEL 4 · MULTIMODAL Y FÍSICA",
      "icon": "eye",
      "outcomeEn": "Explore diffusion models, multimodal architectures, voice synthesis, generative video, physical robotics, and medical AI.",
      "outcome": "Explora modelos de difusión, IA multimodal, síntesis de voz, video generativo, robótica física e IA en medicina.",
      "lessons": [
        "modelos-difusion",
        "ia-multimodal",
        "voz-audio-sintesis",
        "video-generativo-simulacion",
        "robotica-ia-fisica",
        "ia-en-medicina-salud"
      ]
    },
    {
      "id": "5",
      "num": "05",
      "tituloEn": "Path 05: Frontier Systems, Scale & Safety",
      "titulo": "Ruta 05: Sistemas, Escala y Seguridad",
      "shortTitleEn": "Systems, Scale & Safety",
      "shortTitle": "Sistemas, Escala y Seguridad",
      "badgeEn": "LEVEL 5 · RESEARCH & SYSTEMS",
      "badge": "NIVEL 5 · SISTEMAS E INVESTIGACIÓN",
      "icon": "shield-lock",
      "outcomeEn": "Engineer coding agents, GPU inference and quantization, high-signal training data, local open models, benchmarks, and alignment.",
      "outcome": "Domina agentes de código, inferencia GPU y cuantización, calidad de datos, modelos locales, evaluación y alineamiento.",
      "lessons": [
        "ia-en-codigo-desarrollo",
        "hardware-gpu-inferencia",
        "datos-entrenamiento-calidad",
        "ia-open-source-local",
        "evaluacion-benchmarks",
        "alineamiento-seguridad"
      ]
    }
  ];

  const articulos = [
    {
      "id": "que-es-ia",
      "enId": "what-is-ai",
      "lessonNum": 1,
      "pathId": "1",
      "courseCode": "RL-101",
      "track": "Path 01: Zero to Fluency (No Math)",
      "trackEn": "Path 01: Zero to Fluency (No Math)",
      "trackEs": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Foundational",
      "mathDepthEn": "Foundational",
      "mathDepthEs": "Base",
      "prerrequisitos": [],
      "titulo": "Fundamentos de la Inteligencia Artificial",
      "tituloEn": "Foundations of Artificial Intelligence",
      "categoria": "fundamentos",
      "categoriaLabel": "Fundamentos & ML",
      "categoriaLabelEn": "Foundations & ML",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "12–15 min",
      "tiempoLecturaEn": "12–15 min",
      "icon": "cpu",
      "resumen": "Qué es realmente la IA, cómo pasó de reglas escritas a mano a sistemas que aprenden de ejemplos y la diferencia entre IA actual y ciencia ficción.",
      "resumenEn": "What AI actually is, how it moved from hand-coded rules to learning from examples, and how real systems differ from science fiction.",
      "tags": [
        "Conceptos Básicos",
        "Test de Turing",
        "ANI",
        "AGI",
        "Historia"
      ],
      "tagsEn": [
        "Basics",
        "Turing Test",
        "ANI",
        "AGI",
        "History"
      ],
      "relacionados": [
        "machine-learning",
        "historia-fronteras-agi",
        "redes-neuronales"
      ]
    },
    {
      "id": "prompt-engineering",
      "enId": "prompt-engineering",
      "lessonNum": 2,
      "pathId": "1",
      "courseCode": "RL-102",
      "track": "Path 01: Zero to Fluency (No Math)",
      "trackEn": "Path 01: Zero to Fluency (No Math)",
      "trackEs": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Foundational",
      "mathDepthEn": "Foundational",
      "mathDepthEs": "Base",
      "prerrequisitos": [
        "llms-modelos-lenguaje"
      ],
      "titulo": "Cómo Dar Buenas Instrucciones (Prompting)",
      "tituloEn": "Prompt Engineering & Structured Instructions",
      "categoria": "agentes-rag",
      "categoriaLabel": "Agentes, RAG & Prompts",
      "categoriaLabelEn": "Agents, RAG & Prompts",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "12–15 min",
      "tiempoLecturaEn": "12–15 min",
      "icon": "feather",
      "resumen": "Técnicas prácticas para obtener respuestas precisas: ejemplos guiados, razonamiento paso a paso (Chain-of-Thought) y formatos estructurados.",
      "resumenEn": "Practical methods for sharper outputs: few-shot examples, step-by-step Chain-of-Thought reasoning, and structured schemas.",
      "tags": [
        "Prompts",
        "Chain-of-Thought",
        "Few-Shot",
        "JSON",
        "Razonamiento"
      ],
      "tagsEn": [
        "Prompts",
        "Chain-of-Thought",
        "Few-Shot",
        "JSON",
        "Reasoning"
      ],
      "relacionados": [
        "llms-modelos-lenguaje",
        "agentes-autonomos",
        "ia-en-negocios-productividad"
      ]
    },
    {
      "id": "ia-en-negocios-productividad",
      "enId": "ai-in-business-productivity",
      "lessonNum": 3,
      "pathId": "1",
      "courseCode": "RL-103",
      "track": "Path 01: Zero to Fluency (No Math)",
      "trackEn": "Path 01: Zero to Fluency (No Math)",
      "trackEs": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Foundational",
      "mathDepthEn": "Foundational",
      "mathDepthEs": "Base",
      "prerrequisitos": [
        "rag-generacion-aumentada",
        "evaluacion-benchmarks"
      ],
      "titulo": "IA en Empresas, Flujos y Retorno Real",
      "tituloEn": "AI in Business, Workflows & Real ROI",
      "categoria": "aplicada",
      "categoriaLabel": "IA en la Vida Real",
      "categoriaLabelEn": "Applied AI",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "13–16 min",
      "tiempoLecturaEn": "13–16 min",
      "icon": "briefcase",
      "resumen": "Dónde genera valor medible la IA hoy en empresas reales, qué tareas conviene automatizar y cómo mantener control humano sin caer en modas vacías.",
      "resumenEn": "Where AI delivers measurable value inside real organizations, which workflows warrant automation, and how to preserve human oversight.",
      "tags": [
        "Empresas",
        "Productividad",
        "ROI",
        "Automatización",
        "Flujos"
      ],
      "tagsEn": [
        "Business",
        "Productivity",
        "ROI",
        "Automation",
        "Workflows"
      ],
      "relacionados": [
        "rag-generacion-aumentada",
        "agentes-autonomos",
        "prompt-engineering"
      ]
    },
    {
      "id": "ia-en-educacion-aprendizaje",
      "enId": "ai-in-education-learning",
      "lessonNum": 4,
      "pathId": "1",
      "courseCode": "RL-104",
      "track": "Path 01: Zero to Fluency (No Math)",
      "trackEn": "Path 01: Zero to Fluency (No Math)",
      "trackEs": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Foundational",
      "mathDepthEn": "Foundational",
      "mathDepthEs": "Base",
      "prerrequisitos": [
        "llms-modelos-lenguaje",
        "prompt-engineering"
      ],
      "titulo": "IA en Educación y Pensamiento Crítico",
      "tituloEn": "AI in Education & Critical Thinking",
      "categoria": "aplicada",
      "categoriaLabel": "IA en la Vida Real",
      "categoriaLabelEn": "Applied AI",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "12–15 min",
      "tiempoLecturaEn": "12–15 min",
      "icon": "graduation-cap",
      "resumen": "Tutores socráticos que explican a tu ritmo, adaptación a cada estudiante y cómo usar la IA para aprender más sin atrofiar el criterio propio.",
      "resumenEn": "Socratic tutors that pace explanations to each learner and practical habits to study faster without weakening independent judgment.",
      "tags": [
        "Educación",
        "Tutores IA",
        "Aprendizaje",
        "Pensamiento Crítico",
        "Estudio"
      ],
      "tagsEn": [
        "Education",
        "AI Tutors",
        "Learning",
        "Critical Thinking",
        "Study"
      ],
      "relacionados": [
        "prompt-engineering",
        "que-es-ia",
        "ia-en-negocios-productividad"
      ]
    },
    {
      "id": "etica-privacidad-regulacion",
      "enId": "ai-ethics-privacy-regulation",
      "lessonNum": 5,
      "pathId": "1",
      "courseCode": "RL-105",
      "track": "Path 01: Zero to Fluency (No Math)",
      "trackEn": "Path 01: Zero to Fluency (No Math)",
      "trackEs": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "que-es-ia",
        "machine-learning"
      ],
      "titulo": "Ética, Privacidad y Leyes de IA (EU AI Act)",
      "tituloEn": "AI Ethics, Privacy & Regulation (EU AI Act)",
      "categoria": "etica-futuro",
      "categoriaLabel": "Seguridad, Ética & AGI",
      "categoriaLabelEn": "Safety, Ethics & AGI",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "13–16 min",
      "tiempoLecturaEn": "13–16 min",
      "icon": "scale",
      "resumen": "Sesgos en algoritmos reales, cómo entrenar sin exponer datos personales (privacidad diferencial y aprendizaje federado) y qué exige el EU AI Act.",
      "resumenEn": "Real-world algorithmic bias, differential privacy and federated learning, and the risk tiers required by the EU AI Act.",
      "tags": [
        "Ética",
        "Sesgos",
        "EU AI Act",
        "Privacidad",
        "Regulación"
      ],
      "tagsEn": [
        "Ethics",
        "Bias",
        "EU AI Act",
        "Privacy",
        "Regulation"
      ],
      "relacionados": [
        "alineamiento-seguridad",
        "datos-entrenamiento-calidad",
        "ciberseguridad-deepfakes-ia"
      ]
    },
    {
      "id": "ciberseguridad-deepfakes-ia",
      "enId": "cybersecurity-deepfakes-ai",
      "lessonNum": 6,
      "pathId": "1",
      "courseCode": "RL-106",
      "track": "Path 01: Zero to Fluency (No Math)",
      "trackEn": "Path 01: Zero to Fluency (No Math)",
      "trackEs": "Ruta 01: De Cero a Fluidez (Sin Matemáticas)",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "alineamiento-seguridad",
        "voz-audio-sintesis"
      ],
      "titulo": "Ciberseguridad, Deepfakes y Defensa Digital",
      "tituloEn": "Cybersecurity, Deepfakes & Digital Defense",
      "categoria": "etica-futuro",
      "categoriaLabel": "Seguridad, Ética & AGI",
      "categoriaLabelEn": "Safety, Ethics & AGI",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "shield-lock",
      "resumen": "Cómo protegerte de estafas de voz, videos falsos (deepfakes) y phishing automatizado; marcas de autenticidad C2PA y defensa de redes con IA.",
      "resumenEn": "Defending against voice scams, deepfakes, and automated phishing using C2PA provenance standards and AI-assisted security.",
      "tags": [
        "Ciberseguridad",
        "Deepfakes",
        "C2PA",
        "Phishing",
        "Defensa"
      ],
      "tagsEn": [
        "Cybersecurity",
        "Deepfakes",
        "C2PA",
        "Phishing",
        "Defense"
      ],
      "relacionados": [
        "alineamiento-seguridad",
        "voz-audio-sintesis",
        "etica-privacidad-regulacion"
      ]
    },
    {
      "id": "machine-learning",
      "enId": "machine-learning",
      "lessonNum": 7,
      "pathId": "2",
      "courseCode": "RL-201",
      "track": "Path 02: Core ML & Deep Learning",
      "trackEn": "Path 02: Core ML & Deep Learning",
      "trackEs": "Ruta 02: Machine Learning y Deep Learning",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "que-es-ia"
      ],
      "titulo": "Machine Learning: Cómo Aprenden las Máquinas",
      "tituloEn": "Machine Learning: How Machines Learn",
      "categoria": "fundamentos",
      "categoriaLabel": "Fundamentos & ML",
      "categoriaLabelEn": "Foundations & ML",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "bar-chart",
      "resumen": "Aprendizaje con ejemplos (supervisado), sin etiquetas (no supervisado) y auto-supervisado; cómo evitar que un modelo memorice en lugar de aprender.",
      "resumenEn": "Supervised, unsupervised, and self-supervised learning, plus how to keep a model from memorizing instead of generalizing.",
      "tags": [
        "Supervisado",
        "No Supervisado",
        "Sobreajuste",
        "XGBoost",
        "Validación"
      ],
      "tagsEn": [
        "Supervised",
        "Unsupervised",
        "Overfitting",
        "XGBoost",
        "Validation"
      ],
      "relacionados": [
        "que-es-ia",
        "redes-neuronales",
        "datos-entrenamiento-calidad"
      ]
    },
    {
      "id": "redes-neuronales",
      "enId": "neural-networks",
      "lessonNum": 8,
      "pathId": "2",
      "courseCode": "RL-202",
      "track": "Path 02: Core ML & Deep Learning",
      "trackEn": "Path 02: Core ML & Deep Learning",
      "trackEs": "Ruta 02: Machine Learning y Deep Learning",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "machine-learning"
      ],
      "titulo": "Redes Neuronales y Backpropagation",
      "tituloEn": "Neural Networks & Backpropagation",
      "categoria": "deep-learning",
      "categoriaLabel": "Deep Learning & Transformers",
      "categoriaLabelEn": "Deep Learning & Transformers",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "brain",
      "resumen": "Cómo funcionan las neuronas artificiales, por qué se apilan en capas y cómo el algoritmo de retropropagación corrige sus errores paso a paso.",
      "resumenEn": "How artificial neurons work, why stacking them in layers unlocks complex reasoning, and how backpropagation adjusts errors step by step.",
      "tags": [
        "Perceptrón",
        "Backpropagation",
        "ReLU",
        "Gradiente",
        "Capas"
      ],
      "tagsEn": [
        "Perceptron",
        "Backpropagation",
        "ReLU",
        "Gradient",
        "Layers"
      ],
      "relacionados": [
        "deep-learning",
        "machine-learning",
        "transformers-atencion"
      ]
    },
    {
      "id": "deep-learning",
      "enId": "deep-learning",
      "lessonNum": 9,
      "pathId": "2",
      "courseCode": "RL-203",
      "track": "Path 02: Core ML & Deep Learning",
      "trackEn": "Path 02: Core ML & Deep Learning",
      "trackEs": "Ruta 02: Machine Learning y Deep Learning",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "redes-neuronales"
      ],
      "titulo": "Deep Learning y Leyes de Escalamiento",
      "tituloEn": "Deep Learning & Scaling Laws",
      "categoria": "deep-learning",
      "categoriaLabel": "Deep Learning & Transformers",
      "categoriaLabelEn": "Deep Learning & Transformers",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "15–18 min",
      "tiempoLecturaEn": "15–18 min",
      "icon": "layers",
      "resumen": "Por qué las redes profundas superaron a los métodos clásicos, qué hacen AdamW y las conexiones residuales, y cómo crece la calidad con más datos.",
      "resumenEn": "Why deep networks surpassed classical methods, what AdamW and residual connections do, and how performance scales with more data and compute.",
      "tags": [
        "AdamW",
        "ResNet",
        "Normalización",
        "Chinchilla",
        "Escalamiento"
      ],
      "tagsEn": [
        "AdamW",
        "ResNet",
        "Normalization",
        "Chinchilla",
        "Scaling"
      ],
      "relacionados": [
        "redes-neuronales",
        "transformers-atencion",
        "hardware-gpu-inferencia"
      ]
    },
    {
      "id": "aprendizaje-por-refuerzo",
      "enId": "reinforcement-learning",
      "lessonNum": 10,
      "pathId": "2",
      "courseCode": "RL-204",
      "track": "Path 02: Core ML & Deep Learning",
      "trackEn": "Path 02: Core ML & Deep Learning",
      "trackEs": "Ruta 02: Machine Learning y Deep Learning",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "machine-learning",
        "llms-modelos-lenguaje"
      ],
      "titulo": "Aprendizaje por Refuerzo, RLHF y DPO",
      "tituloEn": "Reinforcement Learning, RLHF & DPO",
      "categoria": "fundamentos",
      "categoriaLabel": "Fundamentos & ML",
      "categoriaLabelEn": "Foundations & ML",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "15–19 min",
      "tiempoLecturaEn": "15–19 min",
      "icon": "target",
      "resumen": "Aprender por prueba, error y recompensa: desde videojuegos hasta cómo el feedback humano (RLHF y DPO) vuelve útiles y seguros a los asistentes.",
      "resumenEn": "Learning through trial, error, and reward: from games to how human feedback (RLHF and DPO) shapes helpful, safer assistants.",
      "tags": [
        "Refuerzo",
        "Q-Learning",
        "PPO",
        "RLHF",
        "DPO"
      ],
      "tagsEn": [
        "RL",
        "Q-Learning",
        "PPO",
        "RLHF",
        "DPO"
      ],
      "relacionados": [
        "llms-modelos-lenguaje",
        "alineamiento-seguridad",
        "robotica-ia-fisica"
      ]
    },
    {
      "id": "vision-computacional",
      "enId": "computer-vision",
      "lessonNum": 11,
      "pathId": "2",
      "courseCode": "RL-205",
      "track": "Path 02: Core ML & Deep Learning",
      "trackEn": "Path 02: Core ML & Deep Learning",
      "trackEs": "Ruta 02: Machine Learning y Deep Learning",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "redes-neuronales",
        "transformers-atencion"
      ],
      "titulo": "Visión Computacional: De CNNs a ViT y YOLO",
      "tituloEn": "Computer Vision: From CNNs to ViT & YOLO",
      "categoria": "multimodal",
      "categoriaLabel": "Visión, Voz & Video",
      "categoriaLabelEn": "Vision, Voice & Video",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "eye",
      "resumen": "Cómo las máquinas reconocen objetos, rostros y escenas médicas usando convoluciones, Vision Transformers, detección en vivo (YOLO) y segmentación.",
      "resumenEn": "How machines recognize objects, scenes, and medical scans using convolutions, Vision Transformers, real-time YOLO detection, and segmentation.",
      "tags": [
        "CNN",
        "ViT",
        "YOLO",
        "Segmentación",
        "Imágenes"
      ],
      "tagsEn": [
        "CNN",
        "ViT",
        "YOLO",
        "Segmentation",
        "Images"
      ],
      "relacionados": [
        "modelos-difusion",
        "ia-multimodal",
        "ia-en-medicina-salud"
      ]
    },
    {
      "id": "historia-fronteras-agi",
      "enId": "ai-history-agi-frontiers",
      "lessonNum": 12,
      "pathId": "2",
      "courseCode": "RL-206",
      "track": "Path 02: Core ML & Deep Learning",
      "trackEn": "Path 02: Core ML & Deep Learning",
      "trackEs": "Ruta 02: Machine Learning y Deep Learning",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "que-es-ia",
        "deep-learning"
      ],
      "titulo": "Historia de la IA y Fronteras hacia la AGI",
      "tituloEn": "History of AI & Frontiers Toward AGI",
      "categoria": "etica-futuro",
      "categoriaLabel": "Seguridad, Ética & AGI",
      "categoriaLabelEn": "Safety, Ethics & AGI",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "compass",
      "resumen": "De Dartmouth 1956 y los inviernos de la IA a AlexNet, Transformers, World Models y los retos reales que aún separan la IA actual de una AGI.",
      "resumenEn": "From Dartmouth 1956 and AI winters to AlexNet, Transformers, World Models, and the real gaps remaining between current AI and AGI.",
      "tags": [
        "Historia IA",
        "World Models",
        "Neuro-Simbólica",
        "AGI",
        "Futuro"
      ],
      "tagsEn": [
        "AI History",
        "World Models",
        "Neuro-Symbolic",
        "AGI",
        "Future"
      ],
      "relacionados": [
        "que-es-ia",
        "robotica-ia-fisica",
        "alineamiento-seguridad"
      ]
    },
    {
      "id": "transformers-atencion",
      "enId": "transformers-attention",
      "lessonNum": 13,
      "pathId": "3",
      "courseCode": "RL-301",
      "track": "Path 03: Transformers, LLMs & Agents",
      "trackEn": "Path 03: Transformers, LLMs & Agents",
      "trackEs": "Ruta 03: Transformers, LLMs y Agentes",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "redes-neuronales",
        "deep-learning"
      ],
      "titulo": "Arquitectura Transformer y Auto-Atención",
      "tituloEn": "Transformer Architecture & Self-Attention",
      "categoria": "deep-learning",
      "categoriaLabel": "Deep Learning & Transformers",
      "categoriaLabelEn": "Deep Learning & Transformers",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "15–19 min",
      "tiempoLecturaEn": "15–19 min",
      "icon": "bolt",
      "resumen": "El invento de 2017 que revolucionó la IA: cómo la auto-atención conecta palabras lejanas al instante y por qué reemplazó a las redes lentas anteriores.",
      "resumenEn": "The 2017 breakthrough that reshaped AI: how self-attention links distant words in parallel and replaced slower sequential networks.",
      "tags": [
        "Self-Attention",
        "Multi-Head",
        "RoPE",
        "FlashAttention",
        "2017"
      ],
      "tagsEn": [
        "Self-Attention",
        "Multi-Head",
        "RoPE",
        "FlashAttention",
        "2017"
      ],
      "relacionados": [
        "llms-modelos-lenguaje",
        "deep-learning",
        "vision-computacional"
      ]
    },
    {
      "id": "llms-modelos-lenguaje",
      "enId": "llms-language-models",
      "lessonNum": 14,
      "pathId": "3",
      "courseCode": "RL-302",
      "track": "Path 03: Transformers, LLMs & Agents",
      "trackEn": "Path 03: Transformers, LLMs & Agents",
      "trackEs": "Ruta 03: Transformers, LLMs y Agentes",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "transformers-atencion"
      ],
      "titulo": "Grandes Modelos de Lenguaje (LLMs)",
      "tituloEn": "Large Language Models (LLMs)",
      "categoria": "genai-llms",
      "categoriaLabel": "LLMs & Modelos Abiertos",
      "categoriaLabelEn": "LLMs & Open Models",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–18 min",
      "tiempoLecturaEn": "14–18 min",
      "icon": "file-text",
      "resumen": "Cómo leen y escriben los modelos de lenguaje dividiendo texto en tokens, prediciendo la siguiente palabra y ajustando creatividad con temperatura.",
      "resumenEn": "How language models read and write by breaking text into tokens, predicting the next token, and tuning output variety with temperature.",
      "tags": [
        "LLM",
        "Tokens BPE",
        "Temperatura",
        "Top-p",
        "Lenguaje"
      ],
      "tagsEn": [
        "LLM",
        "BPE Tokens",
        "Temperature",
        "Top-p",
        "Language"
      ],
      "relacionados": [
        "transformers-atencion",
        "prompt-engineering",
        "ia-open-source-local"
      ]
    },
    {
      "id": "fine-tuning-lora",
      "enId": "fine-tuning-lora",
      "lessonNum": 15,
      "pathId": "3",
      "courseCode": "RL-303",
      "track": "Path 03: Transformers, LLMs & Agents",
      "trackEn": "Path 03: Transformers, LLMs & Agents",
      "trackEs": "Ruta 03: Transformers, LLMs y Agentes",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "transformers-atencion",
        "llms-modelos-lenguaje"
      ],
      "titulo": "Fine-Tuning, LoRA y QLoRA",
      "tituloEn": "Fine-Tuning, LoRA & QLoRA",
      "categoria": "genai-llms",
      "categoriaLabel": "LLMs & Modelos Abiertos",
      "categoriaLabelEn": "LLMs & Open Models",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "14–18 min",
      "tiempoLecturaEn": "14–18 min",
      "icon": "key",
      "resumen": "Cómo especializar un modelo existente en una tarea concreta sin gastar millones: ajuste completo frente a adaptadores ligeros LoRA y QLoRA.",
      "resumenEn": "How to adapt an existing model to a focused domain without massive compute budgets: full fine-tuning versus LoRA and QLoRA adapters.",
      "tags": [
        "Fine-Tuning",
        "LoRA",
        "QLoRA",
        "PEFT",
        "Especialización"
      ],
      "tagsEn": [
        "Fine-Tuning",
        "LoRA",
        "QLoRA",
        "PEFT",
        "Adaptation"
      ],
      "relacionados": [
        "llms-modelos-lenguaje",
        "ia-open-source-local",
        "hardware-gpu-inferencia"
      ]
    },
    {
      "id": "embeddings-espacios-vectoriales",
      "enId": "embeddings-vector-spaces",
      "lessonNum": 16,
      "pathId": "3",
      "courseCode": "RL-304",
      "track": "Path 03: Transformers, LLMs & Agents",
      "trackEn": "Path 03: Transformers, LLMs & Agents",
      "trackEs": "Ruta 03: Transformers, LLMs y Agentes",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "machine-learning",
        "transformers-atencion"
      ],
      "titulo": "Embeddings y Búsqueda por Significado",
      "tituloEn": "Embeddings & Vector Search",
      "categoria": "agentes-rag",
      "categoriaLabel": "Agentes, RAG & Prompts",
      "categoriaLabelEn": "Agents, RAG & Prompts",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "13–16 min",
      "tiempoLecturaEn": "13–16 min",
      "icon": "compass",
      "resumen": "Cómo la IA convierte palabras, frases o fotos en coordenadas numéricas para encontrar ideas parecidas aunque no usen las mismas palabras.",
      "resumenEn": "How AI maps words, sentences, and images into numerical coordinates to retrieve related meaning even without exact keyword matches.",
      "tags": [
        "Embeddings",
        "Vectores",
        "Similitud Coseno",
        "HNSW",
        "Búsqueda"
      ],
      "tagsEn": [
        "Embeddings",
        "Vectors",
        "Cosine Similarity",
        "HNSW",
        "Search"
      ],
      "relacionados": [
        "rag-generacion-aumentada",
        "llms-modelos-lenguaje",
        "ia-multimodal"
      ]
    },
    {
      "id": "rag-generacion-aumentada",
      "enId": "rag-retrieval-augmented-generation",
      "lessonNum": 17,
      "pathId": "3",
      "courseCode": "RL-305",
      "track": "Path 03: Transformers, LLMs & Agents",
      "trackEn": "Path 03: Transformers, LLMs & Agents",
      "trackEs": "Ruta 03: Transformers, LLMs y Agentes",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "embeddings-espacios-vectoriales",
        "llms-modelos-lenguaje"
      ],
      "titulo": "RAG: Conectar la IA a Tus Documentos",
      "tituloEn": "RAG: Connecting AI to Your Documents",
      "categoria": "agentes-rag",
      "categoriaLabel": "Agentes, RAG & Prompts",
      "categoriaLabelEn": "Agents, RAG & Prompts",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "books",
      "resumen": "Cómo hacer que un modelo responda usando tus propios PDFs o bases de datos actualizadas en lugar de adivinar o alucinar información.",
      "resumenEn": "How to ground model answers in your own PDFs and live databases using hybrid search, reranking, and GraphRAG instead of guessing.",
      "tags": [
        "RAG",
        "BM25",
        "Reranking",
        "GraphRAG",
        "Alucinaciones"
      ],
      "tagsEn": [
        "RAG",
        "BM25",
        "Reranking",
        "GraphRAG",
        "Hallucinations"
      ],
      "relacionados": [
        "embeddings-espacios-vectoriales",
        "agentes-autonomos",
        "evaluacion-benchmarks"
      ]
    },
    {
      "id": "agentes-autonomos",
      "enId": "autonomous-agents-mcp",
      "lessonNum": 18,
      "pathId": "3",
      "courseCode": "RL-306",
      "track": "Path 03: Transformers, LLMs & Agents",
      "trackEn": "Path 03: Transformers, LLMs & Agents",
      "trackEs": "Ruta 03: Transformers, LLMs y Agentes",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "llms-modelos-lenguaje",
        "rag-generacion-aumentada"
      ],
      "titulo": "Agentes Autónomos, Herramientas y MCP",
      "tituloEn": "Autonomous Agents, Tools & MCP",
      "categoria": "agentes-rag",
      "categoriaLabel": "Agentes, RAG & Prompts",
      "categoriaLabelEn": "Agents, RAG & Prompts",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "14–18 min",
      "tiempoLecturaEn": "14–18 min",
      "icon": "sliders",
      "resumen": "Cuando la IA deja de solo responder y empieza a actuar: planificar pasos, usar calculadoras o APIs, conectarse por MCP y colaborar entre agentes.",
      "resumenEn": "When AI moves from answering to acting: planning steps, calling APIs and tools, connecting through MCP, and multi-agent coordination.",
      "tags": [
        "Agentes",
        "ReAct",
        "Tool Use",
        "MCP",
        "Multi-Agente"
      ],
      "tagsEn": [
        "Agents",
        "ReAct",
        "Tool Use",
        "MCP",
        "Multi-Agent"
      ],
      "relacionados": [
        "rag-generacion-aumentada",
        "prompt-engineering",
        "ia-en-codigo-desarrollo"
      ]
    },
    {
      "id": "modelos-difusion",
      "enId": "diffusion-models",
      "lessonNum": 19,
      "pathId": "4",
      "courseCode": "RL-401",
      "track": "Path 04: Multimodal, Robotics & Medicine",
      "trackEn": "Path 04: Multimodal, Robotics & Medicine",
      "trackEs": "Ruta 04: Multimodal, Robótica y Medicina",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "deep-learning",
        "vision-computacional"
      ],
      "titulo": "Modelos de Difusión y Creación de Imágenes",
      "tituloEn": "Diffusion Models & Image Generation",
      "categoria": "multimodal",
      "categoriaLabel": "Visión, Voz & Video",
      "categoriaLabelEn": "Vision, Voice & Video",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "15–19 min",
      "tiempoLecturaEn": "15–19 min",
      "icon": "sparkles",
      "resumen": "Cómo se crean imágenes realistas quitando ruido paso a paso: difusión latente, VAEs, ControlNet y Flow Matching explicados sin rodeos.",
      "resumenEn": "How realistic images emerge by removing noise step by step: latent diffusion, VAEs, ControlNet, and Flow Matching explained clearly.",
      "tags": [
        "Difusión",
        "VAE",
        "Stable Diffusion",
        "ControlNet",
        "Flow Matching"
      ],
      "tagsEn": [
        "Diffusion",
        "VAE",
        "Stable Diffusion",
        "ControlNet",
        "Flow Matching"
      ],
      "relacionados": [
        "vision-computacional",
        "video-generativo-simulacion",
        "ia-multimodal"
      ]
    },
    {
      "id": "ia-multimodal",
      "enId": "multimodal-ai",
      "lessonNum": 20,
      "pathId": "4",
      "courseCode": "RL-402",
      "track": "Path 04: Multimodal, Robotics & Medicine",
      "trackEn": "Path 04: Multimodal, Robotics & Medicine",
      "trackEs": "Ruta 04: Multimodal, Robótica y Medicina",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "transformers-atencion",
        "vision-computacional"
      ],
      "titulo": "IA Multimodal: Texto, Imagen, Audio y Acción",
      "tituloEn": "Multimodal AI: Text, Image, Audio & Action",
      "categoria": "multimodal",
      "categoriaLabel": "Visión, Voz & Video",
      "categoriaLabelEn": "Vision, Voice & Video",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "globe",
      "resumen": "Modelos que entienden y generan varios formatos a la vez: alineación CLIP, asistentes de voz-visión en vivo y modelos para robots (VLA).",
      "resumenEn": "Models that process and generate across modalities: CLIP alignment, live voice-vision assistants, and vision-language-action robotics.",
      "tags": [
        "Multimodal",
        "CLIP",
        "Any-to-Any",
        "VLA",
        "Visión-Lenguaje"
      ],
      "tagsEn": [
        "Multimodal",
        "CLIP",
        "Any-to-Any",
        "VLA",
        "Vision-Language"
      ],
      "relacionados": [
        "vision-computacional",
        "voz-audio-sintesis",
        "video-generativo-simulacion"
      ]
    },
    {
      "id": "voz-audio-sintesis",
      "enId": "voice-audio-synthesis",
      "lessonNum": 21,
      "pathId": "4",
      "courseCode": "RL-403",
      "track": "Path 04: Multimodal, Robotics & Medicine",
      "trackEn": "Path 04: Multimodal, Robotics & Medicine",
      "trackEs": "Ruta 04: Multimodal, Robótica y Medicina",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "transformers-atencion",
        "ia-multimodal"
      ],
      "titulo": "IA de Voz, Transcripción y Síntesis",
      "tituloEn": "Voice AI, Transcription & Speech Synthesis",
      "categoria": "multimodal",
      "categoriaLabel": "Visión, Voz & Video",
      "categoriaLabelEn": "Vision, Voice & Video",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "mic",
      "resumen": "Cómo entiende la IA lo que dices (Whisper), cómo habla con entonación natural en milisegundos y qué riesgos trae la clonación de voz.",
      "resumenEn": "How AI transcribes speech (Whisper), synthesizes natural voice in milliseconds, and manages the risks of voice cloning.",
      "tags": [
        "Whisper",
        "TTS",
        "Voz",
        "Audio",
        "Clonación"
      ],
      "tagsEn": [
        "Whisper",
        "TTS",
        "Voice",
        "Audio",
        "Cloning"
      ],
      "relacionados": [
        "ia-multimodal",
        "ciberseguridad-deepfakes-ia",
        "transformers-atencion"
      ]
    },
    {
      "id": "video-generativo-simulacion",
      "enId": "generative-video-simulation",
      "lessonNum": 22,
      "pathId": "4",
      "courseCode": "RL-404",
      "track": "Path 04: Multimodal, Robotics & Medicine",
      "trackEn": "Path 04: Multimodal, Robotics & Medicine",
      "trackEs": "Ruta 04: Multimodal, Robótica y Medicina",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "modelos-difusion",
        "transformers-atencion"
      ],
      "titulo": "Video Generativo y Simulación Temporal",
      "tituloEn": "Generative Video & Temporal Simulation",
      "categoria": "multimodal",
      "categoriaLabel": "Visión, Voz & Video",
      "categoriaLabelEn": "Vision, Voice & Video",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "15–18 min",
      "tiempoLecturaEn": "15–18 min",
      "icon": "film",
      "resumen": "Por qué generar video es mucho más difícil que crear fotos: coherencia entre cuadros, física visual y el costo energético de renderizar tiempo.",
      "resumenEn": "Why generating coherent video is far harder than still images: temporal consistency, visual physics, and compute cost.",
      "tags": [
        "Video IA",
        "Difusión Temporal",
        "Cine",
        "Simulación",
        "Render"
      ],
      "tagsEn": [
        "Video AI",
        "Temporal Diffusion",
        "Cinema",
        "Simulation",
        "Rendering"
      ],
      "relacionados": [
        "modelos-difusion",
        "ia-multimodal",
        "hardware-gpu-inferencia"
      ]
    },
    {
      "id": "robotica-ia-fisica",
      "enId": "robotics-physical-ai",
      "lessonNum": 23,
      "pathId": "4",
      "courseCode": "RL-405",
      "track": "Path 04: Multimodal, Robotics & Medicine",
      "trackEn": "Path 04: Multimodal, Robotics & Medicine",
      "trackEs": "Ruta 04: Multimodal, Robótica y Medicina",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "aprendizaje-por-refuerzo",
        "ia-multimodal"
      ],
      "titulo": "Robótica Inteligente e IA Física",
      "tituloEn": "Intelligent Robotics & Physical AI",
      "categoria": "aplicada",
      "categoriaLabel": "IA en la Vida Real",
      "categoriaLabelEn": "Applied AI",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "15–18 min",
      "tiempoLecturaEn": "15–18 min",
      "icon": "cpu",
      "resumen": "Cuando el algoritmo tiene cuerpo: sensores, entrenamiento en simuladores virtuales (sim-to-real), almacenes autónomos y robots humanoides.",
      "resumenEn": "When algorithms gain bodies: sensor fusion, sim-to-real training, autonomous warehouses, and general-purpose humanoid robots.",
      "tags": [
        "Robótica",
        "Sim-to-Real",
        "Humanoides",
        "Sensores",
        "Control"
      ],
      "tagsEn": [
        "Robotics",
        "Sim-to-Real",
        "Humanoids",
        "Sensors",
        "Control"
      ],
      "relacionados": [
        "aprendizaje-por-refuerzo",
        "ia-multimodal",
        "historia-fronteras-agi"
      ]
    },
    {
      "id": "ia-en-medicina-salud",
      "enId": "ai-in-medicine-healthcare",
      "lessonNum": 24,
      "pathId": "4",
      "courseCode": "RL-406",
      "track": "Path 04: Multimodal, Robotics & Medicine",
      "trackEn": "Path 04: Multimodal, Robotics & Medicine",
      "trackEs": "Ruta 04: Multimodal, Robótica y Medicina",
      "stage": "zero",
      "stageLabelEn": "From Zero",
      "stageLabelEs": "Desde Cero",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "vision-computacional",
        "evaluacion-benchmarks"
      ],
      "titulo": "IA en Medicina, Diagnóstico y Fármacos",
      "tituloEn": "AI in Medicine, Diagnostics & Drug Discovery",
      "categoria": "aplicada",
      "categoriaLabel": "IA en la Vida Real",
      "categoriaLabelEn": "Applied AI",
      "nivel": "Esencial",
      "nivelEn": "Essential",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "activity",
      "resumen": "Cómo ayuda la IA a médicos e investigadores: lectura de radiografías, predicción de proteínas con AlphaFold y ensayos clínicos más rápidos.",
      "resumenEn": "How clinicians and researchers use AI to analyze scans, fold proteins with AlphaFold, and accelerate clinical drug discovery.",
      "tags": [
        "Salud",
        "AlphaFold",
        "Radiología",
        "Fármacos",
        "Medicina"
      ],
      "tagsEn": [
        "Health",
        "AlphaFold",
        "Radiology",
        "Drugs",
        "Medicine"
      ],
      "relacionados": [
        "vision-computacional",
        "etica-privacidad-regulacion",
        "evaluacion-benchmarks"
      ]
    },
    {
      "id": "ia-en-codigo-desarrollo",
      "enId": "ai-in-coding-software",
      "lessonNum": 25,
      "pathId": "5",
      "courseCode": "RL-501",
      "track": "Path 05: Frontier Systems, Scale & Safety",
      "trackEn": "Path 05: Frontier Systems, Scale & Safety",
      "trackEs": "Ruta 05: Sistemas, Escala y Seguridad",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "llms-modelos-lenguaje",
        "agentes-autonomos"
      ],
      "titulo": "IA para Programación y Software",
      "tituloEn": "AI for Coding & Software Engineering",
      "categoria": "aplicada",
      "categoriaLabel": "IA en la Vida Real",
      "categoriaLabelEn": "Applied AI",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "code",
      "resumen": "De autocompletar líneas a agentes que editan repositorios, escriben pruebas y buscan fallos: qué aceleran y por qué la revisión humana sigue siendo vital.",
      "resumenEn": "From autocomplete to repository-editing agents that write tests and spot bugs, plus why rigorous human review remains essential.",
      "tags": [
        "Programación",
        "Copilotos",
        "Testing",
        "Seguridad",
        "Software"
      ],
      "tagsEn": [
        "Coding",
        "Copilots",
        "Testing",
        "Security",
        "Software"
      ],
      "relacionados": [
        "agentes-autonomos",
        "evaluacion-benchmarks",
        "llms-modelos-lenguaje"
      ]
    },
    {
      "id": "hardware-gpu-inferencia",
      "enId": "ai-hardware-gpu-inference",
      "lessonNum": 26,
      "pathId": "5",
      "courseCode": "RL-502",
      "track": "Path 05: Frontier Systems, Scale & Safety",
      "trackEn": "Path 05: Frontier Systems, Scale & Safety",
      "trackEs": "Ruta 05: Sistemas, Escala y Seguridad",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "deep-learning",
        "transformers-atencion"
      ],
      "titulo": "Hardware de IA, GPUs y Cuantización",
      "tituloEn": "AI Hardware, GPUs & Quantization",
      "categoria": "sistemas",
      "categoriaLabel": "Datos, Hardware & Eval",
      "categoriaLabelEn": "Data, Hardware & Eval",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "15–19 min",
      "tiempoLecturaEn": "15–19 min",
      "icon": "server",
      "resumen": "Por qué la IA necesita GPUs y TPUs, qué es la cuantización (FP8, INT4, GGUF) y cómo KV-Cache y PagedAttention aceleran las respuestas.",
      "resumenEn": "Why modern AI depends on GPUs and TPUs, how quantization (FP8, INT4, GGUF) trims memory, and how KV-Cache and PagedAttention speed up inference.",
      "tags": [
        "GPU",
        "Cuantización",
        "KV-Cache",
        "GGUF",
        "Inferencia"
      ],
      "tagsEn": [
        "GPU",
        "Quantization",
        "KV-Cache",
        "GGUF",
        "Inference"
      ],
      "relacionados": [
        "ia-open-source-local",
        "deep-learning",
        "transformers-atencion"
      ]
    },
    {
      "id": "datos-entrenamiento-calidad",
      "enId": "training-data-quality",
      "lessonNum": 27,
      "pathId": "5",
      "courseCode": "RL-503",
      "track": "Path 05: Frontier Systems, Scale & Safety",
      "trackEn": "Path 05: Frontier Systems, Scale & Safety",
      "trackEs": "Ruta 05: Sistemas, Escala y Seguridad",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "machine-learning",
        "llms-modelos-lenguaje"
      ],
      "titulo": "Datos de Entrenamiento y Datos Sintéticos",
      "tituloEn": "Training Data Quality & Synthetic Data",
      "categoria": "sistemas",
      "categoriaLabel": "Datos, Hardware & Eval",
      "categoriaLabelEn": "Data, Hardware & Eval",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "database",
      "resumen": "Por qué la calidad de los datos importa más que la cantidad: limpieza, eliminación de duplicados, datos sintéticos y el riesgo de colapso de modelo.",
      "resumenEn": "Why data quality outweighs raw volume: filtering, deduplication, synthetic datasets, and preventing model collapse.",
      "tags": [
        "Datasets",
        "Limpieza",
        "Datos Sintéticos",
        "Deduplicación",
        "Calidad"
      ],
      "tagsEn": [
        "Datasets",
        "Filtering",
        "Synthetic Data",
        "Deduplication",
        "Quality"
      ],
      "relacionados": [
        "machine-learning",
        "evaluacion-benchmarks",
        "etica-privacidad-regulacion"
      ]
    },
    {
      "id": "ia-open-source-local",
      "enId": "open-source-local-ai",
      "lessonNum": 28,
      "pathId": "5",
      "courseCode": "RL-504",
      "track": "Path 05: Frontier Systems, Scale & Safety",
      "trackEn": "Path 05: Frontier Systems, Scale & Safety",
      "trackEs": "Ruta 05: Sistemas, Escala y Seguridad",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "hardware-gpu-inferencia",
        "fine-tuning-lora"
      ],
      "titulo": "IA Open-Source y Modelos Locales en Tu PC",
      "tituloEn": "Open-Source AI & Local Models on Your PC",
      "categoria": "genai-llms",
      "categoriaLabel": "LLMs & Modelos Abiertos",
      "categoriaLabelEn": "LLMs & Open Models",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "13–16 min",
      "tiempoLecturaEn": "13–16 min",
      "icon": "lock",
      "resumen": "Diferencia entre pesos abiertos y código abierto, modelos como Llama, Mistral o Qwen, y cómo correr IA gratis y privada sin internet en tu equipo.",
      "resumenEn": "Open weights versus open source, model families like Llama, Mistral, and Qwen, and running private offline AI on local hardware.",
      "tags": [
        "Open-Source",
        "Llama",
        "Mistral",
        "Ollama",
        "Privacidad Local"
      ],
      "tagsEn": [
        "Open-Source",
        "Llama",
        "Mistral",
        "Ollama",
        "Local Privacy"
      ],
      "relacionados": [
        "hardware-gpu-inferencia",
        "fine-tuning-lora",
        "llms-modelos-lenguaje"
      ]
    },
    {
      "id": "evaluacion-benchmarks",
      "enId": "ai-evaluation-benchmarks",
      "lessonNum": 29,
      "pathId": "5",
      "courseCode": "RL-505",
      "track": "Path 05: Frontier Systems, Scale & Safety",
      "trackEn": "Path 05: Frontier Systems, Scale & Safety",
      "trackEs": "Ruta 05: Sistemas, Escala y Seguridad",
      "stage": "builder",
      "stageLabelEn": "Builder",
      "stageLabelEs": "Práctico",
      "mathDepth": "Graduate",
      "mathDepthEn": "Graduate",
      "mathDepthEs": "Posgrado",
      "prerrequisitos": [
        "machine-learning",
        "llms-modelos-lenguaje"
      ],
      "titulo": "Cómo Se Evalúa la IA y Qué Miden los Tests",
      "tituloEn": "AI Evaluation & Benchmarks",
      "categoria": "sistemas",
      "categoriaLabel": "Datos, Hardware & Eval",
      "categoriaLabelEn": "Data, Hardware & Eval",
      "nivel": "Intermedio",
      "nivelEn": "Intermediate",
      "tiempoLectura": "14–17 min",
      "tiempoLecturaEn": "14–17 min",
      "icon": "check-circle",
      "resumen": "Qué significan MMLU, HumanEval o SWE-bench, cómo se detecta si un modelo hizo trampa memorizando el examen y el uso de jueces automáticos.",
      "resumenEn": "What MMLU, HumanEval, and SWE-bench really measure, how benchmark contamination is detected, and when LLM judges help or mislead.",
      "tags": [
        "Benchmarks",
        "SWE-bench",
        "MMLU",
        "Alucinaciones",
        "Evaluación"
      ],
      "tagsEn": [
        "Benchmarks",
        "SWE-bench",
        "MMLU",
        "Hallucinations",
        "Evaluation"
      ],
      "relacionados": [
        "rag-generacion-aumentada",
        "alineamiento-seguridad",
        "datos-entrenamiento-calidad"
      ]
    },
    {
      "id": "alineamiento-seguridad",
      "enId": "ai-alignment-safety",
      "lessonNum": 30,
      "pathId": "5",
      "courseCode": "RL-506",
      "track": "Path 05: Frontier Systems, Scale & Safety",
      "trackEn": "Path 05: Frontier Systems, Scale & Safety",
      "trackEs": "Ruta 05: Sistemas, Escala y Seguridad",
      "stage": "research",
      "stageLabelEn": "Research Pro",
      "stageLabelEs": "Investigación",
      "mathDepth": "Research",
      "mathDepthEn": "Research",
      "mathDepthEs": "Investigación",
      "prerrequisitos": [
        "aprendizaje-por-refuerzo",
        "llms-modelos-lenguaje"
      ],
      "titulo": "Seguridad, Alineamiento e Interpretabilidad",
      "tituloEn": "AI Safety, Alignment & Interpretability",
      "categoria": "etica-futuro",
      "categoriaLabel": "Seguridad, Ética & AGI",
      "categoriaLabelEn": "Safety, Ethics & AGI",
      "nivel": "Avanzado",
      "nivelEn": "Advanced",
      "tiempoLectura": "15–19 min",
      "tiempoLecturaEn": "15–19 min",
      "icon": "shield-lock",
      "resumen": "Cómo abrir la caja negra de los modelos con Sparse Autoencoders, hacer pruebas de ataque (Red Teaming) y frenar inyecciones de prompt.",
      "resumenEn": "Opening the black box with Sparse Autoencoders, stress-testing systems via Red Teaming, and defending against prompt injection.",
      "tags": [
        "Alineamiento",
        "Interpretabilidad",
        "Prompt Injection",
        "Red Teaming",
        "SAEs"
      ],
      "tagsEn": [
        "Alignment",
        "Interpretability",
        "Prompt Injection",
        "Red Teaming",
        "SAEs"
      ],
      "relacionados": [
        "aprendizaje-por-refuerzo",
        "ciberseguridad-deepfakes-ia",
        "etica-privacidad-regulacion"
      ]
    }
  ];

  return {
    categorias: categorias,
    rutas: rutas,
    articulos: articulos
  };
});
