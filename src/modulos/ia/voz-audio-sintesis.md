# IA de Voz y Audio: Reconocimiento del Habla, Códecs Neuronales y Síntesis Generativa

Cada vez que dices una sola frase, tu voz transporta mucho más que palabras de diccionario: guarda emoción, acento, respiración, edad e incluso el eco de la habitación dentro de ondas invisibles que viajan por el aire. La IA moderna de voz y audio enseña a las computadoras a escuchar esas ondas con precisión, comprimirlas con eficiencia y responder con una calidez humana asombrosamente natural. Comenzamos esta lección con una explicación clara y sin matemáticas sobre cómo las máquinas escuchan y hablan, antes de avanzar hacia el formalismo de nivel posgrado del reconocimiento del habla (ASR), los códecs neuronales de audio (RVQ) y la síntesis generativa de voz *zero-shot*.

> **Idea clave:** El cambio decisivo en la IA de voz moderna es la unificación entre compresión acústica y modelado generativo de secuencias: al proyectar ondas crudas de 24 kHz en fichas discretas RVQ de baja frecuencia temporal o trayectorias latentes continuas, los sistemas de habla aprovechan las leyes de escala de los Transformers y el *flow matching* preservando la prosodia fina y la identidad del hablante.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina intentar enseñarle a una computadora a disfrutar de un concierto de violín entregándole una hoja de cálculo gigante con cincuenta mil números de presión del aire por cada segundo. Mirar directamente esos números crudos que suben y bajan es como ver con un microscopio un solo punto de tinta: resulta casi imposible distinguir la melodía. Ahora imagina convertir esa onda de sonido invisible en una **partitura musical** llena de color donde el tiempo avanza de izquierda a derecha, las notas graves quedan abajo, las agudas arriba y los colores brillantes muestran qué sonidos son más fuertes. De pronto, cada sílaba, susurro y cambio de entonación se vuelve un patrón visual inconfundible.

Ese cambio sencillo —transformar vibraciones crudas en patrones ordenados y códigos musicales compactos— es lo que hace posible la **IA moderna de voz y audio**. Cuando tu teléfono transcribe una nota de voz en la calle, traduce una charla en vivo o lee un audiolibro con una voz realista, la IA combina tres habilidades conectadas: escuchar (pasar sonido a palabras), comprimir (empaquetar audio rico en códigos pequeños) y hablar (convertir texto y emoción de vuelta en ondas sonoras nítidas).

### Cómo Funciona en 3 Pasos Simples

1. **Convertir ondas invisibles en un dibujo del sonido:** Para entender el habla, la IA recorta el audio entrante en instantes breves —centésimas de segundo— y pinta un mapa de calor con tonos graves, medios y agudos. Como el oído humano presta más atención a los detalles en los tonos cotidianos de la voz que a silbidos ultraagudos, ese dibujo del sonido imita la manera natural en que escucha nuestro propio oído.
2. **Comprimir la voz en notas de audio compactas:** Los archivos de audio sin comprimir son enormes, así que los sistemas modernos aprenden una taquigrafía inteligente. Igual que un músico puede anotar una canción compleja con símbolos compactos en una partitura sin grabar cada vibración del aire, un **códec neuronal de audio** comprime una voz humana en una cadena ordenada de códigos compactos que conservan tono, ritmo y personalidad.
3. **Leer palabras e interpretarlas de nuevo como sonido real:** Cuando la IA escucha, lee el dibujo del sonido como si fueran subtítulos y escribe el texto limpio, incluso cuando alguien habla rápido, hace pausas o tiene distinto acento. Cuando habla, trabaja al revés: planea el ritmo, las pausas de respiración y la melodía para la frase que escribiste, y luego un sintetizador digital rápido esculpe ese plan de vuelta en vibraciones suaves que tus audífonos pueden reproducir.

### Ejemplo de la Vida Real

Piensa en enviar una nota de voz rápida a un amigo mientras caminas por una calle con viento, y más tarde escuchar a un tutor de IA explicarte en voz alta un capítulo difícil mientras cocinas la cena. Al escuchar, la IA ignora el viento y el tráfico, identifica los patrones del habla en el dibujo del sonido y entrega una transcripción exacta incluso si pronunciaste alguna palabra rápido. Al hablar, en lugar de sonar como un GPS robótico antiguo que pegaba sílabas pregrabadas sin alma, la IA moderna nota los signos de interrogación, respira con naturalidad y mantiene el tono sereno y cercano de un buen profesor.

### Lo Que Acabas de Aprender

- **El sonido se vuelve un patrón legible:** La IA de voz casi nunca adivina directo desde vibraciones crudas; primero traduce el audio a un dibujo sonoro visual o a códigos compactos.
- **Escuchar y hablar son las dos caras del mismo puente:** El reconocimiento de voz pasa patrones sonoros a texto, mientras que la síntesis de voz convierte texto y pistas de estilo de vuelta en ondas realistas.
- **La emoción vive en el ritmo y el tono:** Los modelos neuronales modernos conservan pausas, entonación y calidez —no solo las palabras del diccionario—, por eso las voces de IA dejaron de sonar planas y robóticas.

:::quickcheck ¿Por qué los asistentes de voz convierten primero el sonido crudo en una "partitura musical"?
Supón que te grabas diciendo la palabra "hola" dos veces seguidas. Para el oído humano ambas grabaciones suenan casi iguales, pero los números crudos de presión del aire dentro del archivo se ven completamente distintos porque la segunda grabación comenzó una fracción diminuta de segundo después. ¿Por qué transformar el audio en un dibujo de tiempo y tonos facilita muchísimo el trabajo de la IA?
:::answer
Las ondas de sonido crudas cambian drásticamente ante un retraso imperceptible de una fracción de segundo, lo que confunde fácilmente a una computadora que compara números uno a uno. Un dibujo de tiempo y tonos captura la energía estable de notas graves y agudas en breves instantes —como las notas escritas en una partitura—, así que ambas grabaciones de "hola" lucen prácticamente idénticas y la IA reconoce la palabra con total fiabilidad.
:::

---

## 1. Contexto Histórico y Formulación del Problema

El modelado acústico del habla atravesó cuatro paradigmas matemáticos diferenciados durante siete décadas, relajando progresivamente supuestos de independencia estructural:

- **Emparejamiento de plantillas y sistemas generativos HMM-GMM (1952–2010):** Los primeros reconocedores de palabras aisladas como Audrey de Bell Labs (1952) dependían de energía de formantes y deformación temporal dinámica (DTW). Desde la década de 1980, el reconocimiento formalizó la transcripción mediante la regla de Bayes, $\arg\max_{\mathbf{y}} P(\mathbf{y}) P(\mathbf{X} \mid \mathbf{y})$, factorizando la verosimilitud acústica $P(\mathbf{X} \mid \mathbf{y})$ con Modelos Ocultos de Markov (HMM), densidades de emisión por Mezclas de Gaussianas (GMM) y modelos de lenguaje de $n$-gramas $P(\mathbf{y})$. En paralelo, la síntesis concatenativa ensamblaba inventarios de difonemas grabados mediante selección de unidades por Viterbi, produciendo habla inteligible pero prosódicamente rígida.
- **Sistemas híbridos DNN-HMM y alineamiento conexionista (2011–2017):** Las redes neuronales profundas reemplazaron a los GMM en la estimación de probabilidades posteriores de senones antes de que la Clasificación Temporal Conexionista (CTC) y los Transductores Recurrentes (RNN-T) eliminaran la necesidad de alineamientos fonéticos forzados cuadro a cuadro. En síntesis, WaveNet (2016) demostró que convoluciones causales dilatadas podían modelar la distribución de la onda cruda muestra a muestra, superando ampliamente a la síntesis concatenativa en calificación perceptual MOS.
- **Transformers de espectrogramas de extremo a extremo y vocoders neuronales (2018–2021):** Los codificadores Conformer y los Transformers codificador-decodificador unificaron el modelado acústico, léxico y lingüístico en una sola red diferenciable. El TTS neuronal en dos etapas acopló modelos acústicos (Tacotron 2, FastSpeech 2) predictores de espectrogramas log-Mel con vocoders adversarios (HiFi-GAN) capaces de reconstruir la fase y la onda física órdenes de magnitud más rápido que la generación autorregresiva muestra a muestra.
- **ASR fundacional débilmente supervisado, códecs neuronales y Flow Matching (2022–presente):** Modelos codificador-decodificador multitarea como Whisper demostraron una generalización robusta *zero-shot* entre dominios e idiomas usando 680.000 horas de audio web débilmente etiquetado. Simultáneamente, los códecs neuronales (SoundStream, EnCodec) discretizaron ondas en fichas jerárquicas RVQ, habilitando la síntesis mediante modelos de lenguaje acústicos (VALL-E, AudioLM), agentes conversacionales *full-duplex* y *Conditional Flow Matching* no autorregresivo (Voicebox) capaz de clonar voces a partir de tres segundos de referencia.

Formalmente, sea $x \in \mathbb{R}^{L}$ una onda monoaural en tiempo discreto muestreada a frecuencia $f_s$ (típicamente $16\,\text{kHz}$ en ASR y $24\,\text{kHz}$ o $48\,\text{kHz}$ en síntesis). Las tres tareas canónicas se formulan como:

- **Reconocimiento Automático del Habla (ASR):** Dada una secuencia acústica $\mathbf{X} = \Phi(x) \in \mathbb{R}^{T \times F}$, inferir la secuencia máxima a posteriori de tokens $\hat{\mathbf{y}} = \arg\max_{\mathbf{y} \in \mathcal{V}^*} P_\theta(\mathbf{y} \mid \mathbf{X})$.
- **Codificación Neuronal de Audio:** Aprender un codificador $E_\phi: \mathbb{R}^L \to \mathcal{C}^{Q \times T_z}$ y un decodificador $D_\psi: \mathcal{C}^{Q \times T_z} \to \mathbb{R}^L$ minimizando la distorsión perceptual $\mathbb{E}[d_{\text{perc}}(x, D_\psi(E_\phi(x)))]$ sujeto a un presupuesto estricto de tasa de bits $R$ en bits por segundo.
- **TTS Condicional Zero-Shot:** Dado un texto objetivo $\mathbf{y}$ y un fragmento acústico de referencia $x_{\text{ref}}$, muestrear una onda $\hat{x} \sim p_\theta(x \mid \mathbf{y}, x_{\text{ref}})$ que preserve tanto la inteligibilidad léxica como la identidad vocal y prosódica de $x_{\text{ref}}$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $x[n]$ | $\mathbb{R}^{L}$ | Onda de audio en tiempo discreto muestreada a frecuencia $f_s$ |
| $X[m, k]$ | $\mathbb{C}^{T \times (N_{\text{fft}}/2 + 1)}$ | Transformada de Fourier de Tiempo Corto (STFT) en trama $m$, banda $k$ |
| $\mathbf{M}$ | $\mathbb{R}^{T \times F}$ | Espectrograma log-Mel con $T$ tramas y $F$ bancos de filtros Mel |
| $\mathbf{y} = (y_1, \dots, y_U)$ | $\mathcal{V}^U$ | Secuencia objetivo de tokens léxicos o subpalabras de longitud $U$ |
| $\pi = (\pi_1, \dots, \pi_T)$ | $(\mathcal{V} \cup \{\epsilon\})^T$ | Ruta de alineamiento CTC por trama incluyendo el símbolo blanco $\epsilon$ |
| $\mathcal{B}(\cdot)$ | $(\mathcal{V} \cup \{\epsilon\})^T \to \mathcal{V}^{\le T}$ | Operador de colapso CTC que fusiona repeticiones y elimina blancos |
| $\mathbf{z}_t, \mathbf{r}_q$ | $\mathbb{R}^{d_z}$ | Vector latente continuo del códec y residuo en la etapa RVQ $q$ |
| $\mathcal{E}_q = \{\mathbf{e}_1^{(q)}, \dots, \mathbf{e}_K^{(q)}\}$ | $\mathbb{R}^{K \times d_z}$ | Diccionario (*codebook*) de tamaño $K$ en el nivel $q \in \{1, \dots, Q\}$ |
| $v_\theta(\mathbf{x}_t, t \mid \mathbf{c})$ | $\mathbb{R}^{T_z \times F}$ | Campo vectorial de *Conditional Flow Matching* en tiempo $t \in [0, 1]$ |

### Análisis Tiempo-Frecuencia: STFT y Proyecciones Log-Mel

Las ondas crudas presentan elevada redundancia temporal y extrema sensibilidad de fase: un desplazamiento submilisegundo altera drásticamente los valores muestrales sin cambiar la percepción humana. Por ello, los *front-ends* de voz proyectan $x[n]$ a una representación tiempo-frecuencia localmente estacionaria mediante la STFT con una ventana de análisis $w[n]$ (típicamente Hann de longitud $N_w$, p. ej. $25\,\text{ms}$) y paso (*hop*) $H$ (p. ej. $10\,\text{ms}$):

$$
X[m, k] = \sum_{n=0}^{N_{\text{fft}}-1} x[mH + n]\, w[n]\, \exp\!\left(-j \frac{2\pi k n}{N_{\text{fft}}}\right)
$$

Dado que la selectividad frecuencial de la cóclea humana es aproximadamente lineal por debajo de $1\,\text{kHz}$ y logarítmica por encima, el espectro de potencia $\lvert X[m, k] \rvert^2$ se integra mediante $F$ filtros triangulares equiespaciados en la escala Mel, seguido de compresión logarítmica de rango dinámico:

$$
\operatorname{Mel}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad M[m, b] = \log\!\left(\varepsilon_{\text{floor}} + \sum_{k=0}^{N_{\text{fft}}/2} W_{\text{mel}}[b, k]\, \lvert X[m, k] \rvert^2\right)
$$

Aquí $W_{\text{mel}} \in \mathbb{R}_{\ge 0}^{F \times (N_{\text{fft}}/2 + 1)}$ es la matriz del banco de filtros Mel y $\varepsilon_{\text{floor}} > 0$ evita divergencias numéricas en silencio. Con $f_s = 16\,\text{kHz}$ y $H = 160$ muestras, el tensor log-Mel $\mathbf{M} \in \mathbb{R}^{T \times F}$ reduce la longitud temporal en $160\times$ hasta $100\,\text{Hz}$ descartando la fase cruda.

### Clasificación Temporal Conexionista (CTC) y Decodificación ASR

> **Definición:** Dado un codificador que emite probabilidades categóricas por trama $p_t(k \mid \mathbf{X})$ sobre $\mathcal{V}' = \mathcal{V} \cup \{\epsilon\}$ para $t = 1, \dots, T$, el **operador de colapso CTC** $\mathcal{B}: (\mathcal{V}')^T \to \mathcal{V}^{\le T}$ fusiona primero símbolos consecutivos idénticos y luego elimina todos los símbolos blanco $\epsilon$.

Bajo independencia condicional entre tramas dadas las representaciones del codificador, la probabilidad de una ruta $\pi$ es $P(\pi \mid \mathbf{X}) = \prod_{t=1}^T p_t(\pi_t \mid \mathbf{X})$. La verosimilitud condicional de la transcripción $\mathbf{y}$ marginaliza sobre todas las rutas válidas exponencialmente numerosas en la preimagen $\mathcal{B}^{-1}(\mathbf{y})$:

$$
\mathcal{L}_{\text{CTC}}(\theta; \mathbf{X}, \mathbf{y}) = -\log \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_t(\pi_t \mid \mathbf{X}; \theta)
$$

> **Teorema:** Construyendo la secuencia aumentada $\mathbf{y}' = (\epsilon, y_1, \epsilon, y_2, \dots, \epsilon, y_U, \epsilon)$ de longitud $S = 2U + 1$, la verosimilitud marginal CTC exacta y su gradiente respecto a cada logit $z_t(k)$ se calculan en tiempo $\mathcal{O}(T \cdot U)$ mediante programación dinámica hacia adelante y hacia atrás (*forward-backward*).

Definiendo la variable hacia adelante $\alpha_t(s)$ como la probabilidad total del prefijo $\mathbf{y}'_{1:s}$ hasta la trama $t$, las transiciones válidas permiten permanecer en $s$, avanzar desde $s-1$, o saltar un blanco intermedio desde $s-2$ cuando $y'_s \neq \epsilon$ y $y'_s \neq y'_{s-2}$:

$$
\alpha_t(s) = p_t(y'_s \mid \mathbf{X}) \left[\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \mathbb{I}(y'_s \neq \epsilon \land y'_s \neq y'_{s-2})\,\alpha_{t-1}(s-2)\right]
$$

En contraste, los modelos ASR codificador-decodificador basados en atención (como Whisper) abandonan el supuesto de independencia condicional de CTC y factorizan la secuencia autorregresivamente mediante atención cruzada:

$$
\mathcal{L}_{\text{AED}}(\theta) = -\sum_{u=1}^{U} \log P_\theta(y_u \mid y_{<u}, \operatorname{Enc}_\theta(\mathbf{M}))
$$

La precisión del ASR se evalúa mediante la Tasa de Error de Palabras (WER), definida como la distancia mínima de edición de Levenshtein (Sustituciones $S$, Eliminaciones $D$, Inserciones $I$) normalizada por el total de palabras de referencia $N_{\text{ref}}$: $\operatorname{WER} = (S + D + I) / N_{\text{ref}}$.

### Cuantización Vectorial Residual (RVQ) en Códecs Neuronales de Audio

Un único cuantizador vectorial de diccionario tamaño $K$ codifica a lo sumo $\log_2 K$ bits por trama latente; reconstruir audio de alta fidelidad a $24\,\text{kHz}$ exigiría un diccionario intratable $K \gg 10^6$. La Cuantización Vectorial Residual (RVQ) resuelve esto combinatoriamente encadenando $Q$ cuantizadores secuenciales, donde cada etapa aproxima el error residual de las anteriores.

> **Definición:** Dado un vector latente continuo del codificador $\mathbf{z} \in \mathbb{R}^{d_z}$ a frecuencia de tramas $f_z = f_s / S_{\text{stride}}$, la **Cuantización Vectorial Residual** inicializa $\mathbf{r}_0 = \mathbf{z}$ y selecciona iterativamente las entradas más cercanas para $q = 1, \dots, Q$:

$$
k_q = \arg\min_{k \in \{1, \dots, K\}} \lVert \mathbf{r}_{q-1} - \mathbf{e}_k^{(q)} \rVert_2^2, \qquad \mathbf{r}_q = \mathbf{r}_{q-1} - \mathbf{e}_{k_q}^{(q)}, \qquad \hat{\mathbf{z}} = \sum_{q=1}^{Q} \mathbf{e}_{k_q}^{(q)}
$$

Dado que el operador $\arg\min$ posee gradiente nulo casi en todas partes, los gradientes retropropagan hacia el codificador mediante el Estimador Directo (*Straight-Through Estimator*, STE), $\hat{\mathbf{z}}_{\text{ste}} = \mathbf{z} + \operatorname{sg}(\hat{\mathbf{z}} - \mathbf{z})$, donde $\operatorname{sg}(\cdot)$ detiene el gradiente. El objetivo total del códec combina reconstrucción espectral STFT multiescala, pérdidas adversarias y penalizaciones de compromiso RVQ:

$$
\mathcal{L}_{\text{RVQ}} = \sum_{q=1}^{Q} \left(\lVert \operatorname{sg}(\mathbf{r}_{q-1}) - \mathbf{e}_{k_q}^{(q)} \rVert_2^2 + \beta \lVert \mathbf{r}_{q-1} - \operatorname{sg}(\mathbf{e}_{k_q}^{(q)}) \rVert_2^2\right)
$$

La tasa de bits discreta resultante es exacta y adaptable en inferencia truncando los cuantizadores activos $Q_{\text{active}} \le Q$ (mediante *quantizer dropout* estructurado):

$$
R = f_z \cdot Q_{\text{active}} \cdot \log_2(K) \quad \text{[bits/s]}
$$

De manera crucial, RVQ induce una jerarquía acústica: la etapa $q = 1$ captura contenido fonético grueso y contorno tonal, mientras las etapas profundas $q \in \{2, \dots, Q\}$ codifican timbre fino, respiración y armónicos agudos. Los modelos de lenguaje de audio aprovechan esta jerarquía modelando $q = 1$ autorregresivamente y prediciendo $q > 1$ en paralelo o mediante patrones multiflujo retardados.

### Conditional Flow Matching (CFM) para TTS Neuronal

Los modelos modernos de TTS no autorregresivos (Voicebox, Matcha-TTS, F5-TTS) reemplazan la difusión iterativa lenta o la regresión MSE por *Optimal-Transport Conditional Flow Matching* (OT-CFM). En lugar de aprender funciones *score* sobre trayectorias curvas de difusión, CFM define un camino probabilístico recto desde ruido gaussiano isotrópico $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ hacia las características acústicas objetivo $\mathbf{x}_1$ (espectrograma Mel o latente de códec):

$$
\psi_t(\mathbf{x}_0 \mid \mathbf{x}_1) = (1 - (1 - \sigma_{\min}) t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad u_t(\mathbf{x} \mid \mathbf{x}_1) = \mathbf{x}_1 - (1 - \sigma_{\min})\,\mathbf{x}_0
$$

> **Proposición:** Regresar un campo vectorial neuronal $v_\theta(\mathbf{x}_t, t \mid \mathbf{c})$ contra la velocidad condicional tratable $u_t(\mathbf{x} \mid \mathbf{x}_1)$ produce gradientes idénticos respecto a $\theta$ que regresar contra el campo marginal intratable $u_t(\mathbf{x})$ que transporta $\mathcal{N}(\mathbf{0}, \mathbf{I})$ hacia la distribución real condicionada del habla $p_1(\mathbf{x}_1 \mid \mathbf{c})$.

Durante el entrenamiento con clonación en contexto, una máscara temporal binaria $\mathbf{m} \in \{0, 1\}^{T_z}$ oculta las tramas objetivo mientras expone tramas limpias de referencia $(1 - \mathbf{m}) \odot \mathbf{x}_1$ como contexto acústico:

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, \mathbf{x}_1,\, \mathbf{m}} \left[\frac{1}{\lVert \mathbf{m} \rVert_1} \left\lVert \mathbf{m} \odot \left(v_\theta(\mathbf{x}_t, t, (1 - \mathbf{m}) \odot \mathbf{x}_1, \mathbf{y}) - (\mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0)\right) \right\rVert_2^2 \right]
$$

En inferencia, integrar la EDO aprendida $\frac{d\mathbf{x}}{dt} = v_\theta(\mathbf{x}, t \mid \mathbf{c})$ de $t = 0$ a $t = 1$ en $S \in [8, 32]$ pasos de Euler o punto medio con *Classifier-Free Guidance* sintetiza prosodia natural que replica la acústica del hablante de referencia en tiempo real.

### Análisis de Complejidad Asintótica

- **Front-end STFT:** $\mathcal{O}(T \cdot N_{\text{fft}} \log N_{\text{fft}})$ vía FFT Radix-2; despreciable frente a la red neuronal principal.
- **Codificador ASR Conformer / Transformer:** $\mathcal{O}(L_{\text{enc}} (T^2 d + T d^2))$, reducido a $\mathcal{O}(L_{\text{enc}} (T W d + T d^2))$ en arquitecturas *streaming* por bloques con ventana de atención $W$.
- **Asignación de Diccionario RVQ:** $\mathcal{O}(T_z \cdot Q \cdot K \cdot d_z)$ por locución mediante multiplicación matricial por lotes para distancias euclídeas cuadráticas.
- **Síntesis por EDO CFM:** $\mathcal{O}(S \cdot L_{\text{dit}} (T_z^2 d + T_z d^2))$, donde las trayectorias rectas de transporte óptimo mantienen $S$ un orden de magnitud por debajo del muestreo ancestral DDPM.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los sistemas de voz en producción enfrentan restricciones estrictas de tiempo real: los agentes conversacionales *full-duplex* deben lograr latencias boca-a-oído inferiores a $300\,\text{ms}$. Tres primitivas arquitectónicas conectan la teoría con el despliegue:

1. **Convoluciones Causales y Atención por Bloques (*Chunked*):** Los codificadores fuera de línea usan contexto bidireccional completo. Los sistemas ASR y códecs en *streaming* sustituyen convoluciones simétricas por relleno estrictamente causal y acotan la autoatención a una ventana de adelanto finita $W_{\text{look}}$, limitando la latencia algorítmica a $\Delta t_{\text{alg}} = (H \cdot W_{\text{look}}) / f_s$.
2. **Detección de Actividad Vocal (VAD) y *Endpointing*:** Módulos ligeros recurrentes o convolucionales de VAD (como Silero VAD sobre tramas de $30\,\text{ms}$) filtran silencios antes del codificador ASR para evitar alucinaciones en bucle y ahorrar cómputo en GPU.
3. **Modelos Nativos Habla-a-Habla frente a Tuberías en Cascada:** Las tuberías en cascada (`VAD -> ASR -> LLM -> TTS -> Vocoder`) acumulan latencias de serialización en cada etapa y pierden señales paralingüísticas (sarcasmo, titubeo, risa) en el cuello de botella textual. Los modelos nativos multimodales inyectan adaptadores continuos de audio o fichas RVQ intercaladas directamente en el Transformer troncal, emitiendo flujos paralelos de texto y audio con latencias al primer paquete inferiores a $250\,\text{ms}$.

La implementación de referencia en PyTorch integra tres piezas centrales: un *front-end* Log-Mel diferenciable, un Cuantizador Vectorial Residual multietapa con gradiente *straight-through* y pérdida de compromiso, y un bloque de entrenamiento y muestreo de Euler por *Optimal-Transport Conditional Flow Matching*.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogMelFrontend(nn.Module):
    """Front-end acustico diferenciable STFT + banco de filtros Mel."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float = 8000.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))  # [N_fft]
        self.register_buffer(
            "mel_fb", self._build_mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)
        )  # [F, N_fft // 2 + 1]

    @staticmethod
    def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    @staticmethod
    def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _build_mel_filterbank(
        self, sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float
    ) -> torch.Tensor:
        n_bins = n_fft // 2 + 1
        freqs = torch.linspace(0.0, sr / 2.0, n_bins)  # [n_bins]
        mel_pts = torch.linspace(
            self._hz_to_mel(torch.tensor(f_min)).item(),
            self._hz_to_mel(torch.tensor(f_max)).item(),
            n_mels + 2,
        )
        hz_pts = self._mel_to_hz(mel_pts)  # [n_mels + 2]
        fb = torch.zeros(n_mels, n_bins)
        for m in range(n_mels):
            left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
            up = (freqs - left) / torch.clamp(center - left, min=1e-6)
            down = (right - freqs) / torch.clamp(right - center, min=1e-6)
            fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
        return fb

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, L]
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )  # [B, N_fft // 2 + 1, T]
        power = stft.abs().pow(2.0)  # [B, N_fft // 2 + 1, T]
        mel = torch.einsum("fk,bkt->bft", self.mel_fb, power)  # [B, F, T]
        return torch.log(torch.clamp(mel, min=1e-5))  # [B, F, T]


class ResidualVectorQuantizer(nn.Module):
    """Cuello de botella RVQ multietapa para codecs neuronales (SoundStream/EnCodec)."""

    def __init__(
        self,
        num_quantizers: int = 8,
        codebook_size: int = 1024,
        dim: int = 128,
        beta: float = 0.25,
    ):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.beta = beta
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, dim) for _ in range(num_quantizers)]
        )
        for cb in self.codebooks:
            nn.init.uniform_(cb.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, z: torch.Tensor):
        # z: [B, T_z, D] latentes continuos del codificador
        residual = z
        z_q = torch.zeros_like(z)  # [B, T_z, D]
        indices_list = []
        vq_loss = z.new_tensor(0.0)

        for cb in self.codebooks:
            # Distancia L2 cuadrada por pares: ||r||^2 + ||e||^2 - 2 r e^T
            r_flat = residual.reshape(-1, residual.shape[-1])  # [B*T_z, D]
            e = cb.weight  # [K, D]
            dists = (
                r_flat.pow(2).sum(dim=1, keepdim=True)
                + e.pow(2).sum(dim=1).unsqueeze(0)
                - 2.0 * r_flat @ e.t()
            )  # [B*T_z, K]
            idx = dists.argmin(dim=-1).view(z.shape[0], z.shape[1])  # [B, T_z]
            quantized = cb(idx)  # [B, T_z, D]

            # Perdida de alineamiento de diccionario + perdida de compromiso
            vq_loss = vq_loss + (
                F.mse_loss(quantized, residual.detach())
                + self.beta * F.mse_loss(residual, quantized.detach())
            )
            z_q = z_q + quantized
            residual = residual - quantized.detach()
            indices_list.append(idx)

        # Estimador straight-through preserva gradientes hacia el codificador
        z_ste = z + (z_q - z).detach()  # [B, T_z, D]
        codes = torch.stack(indices_list, dim=1)  # [B, Q, T_z]
        return z_ste, codes, vq_loss


class FlowMatchingTTSHead(nn.Module):
    """Predictor minimo de velocidad OT-CFM con clonacion zero-shot por mascara."""

    def __init__(self, feat_dim: int = 80, hidden_dim: int = 256, sigma_min: float = 1e-4):
        super().__init__()
        self.sigma_min = sigma_min
        # Entradas: x_t ruidoso + referencia (1-m)*x_1 + condicion textual + tiempo t
        self.in_proj = nn.Linear(feat_dim * 3 + 1, hidden_dim)
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )

    def predict_velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, prompt: torch.Tensor, text_cond: torch.Tensor
    ) -> torch.Tensor:
        # x_t, prompt, text_cond: [B, T, F]; t: [B, 1, 1]
        t_feat = t.expand(x_t.shape[0], x_t.shape[1], 1)  # [B, T, 1]
        h = torch.cat([x_t, prompt, text_cond, t_feat], dim=-1)  # [B, T, 3F+1]
        return self.net(self.in_proj(h))  # [B, T, F]

    def training_loss(
        self, x_1: torch.Tensor, text_cond: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # x_1: [B, T, F], mask: [B, T, 1] con 1 en tramas objetivo y 0 en referencia
        b = x_1.shape[0]
        t = torch.rand(b, 1, 1, device=x_1.device)
        x_0 = torch.randn_like(x_1)
        x_t = (1.0 - (1.0 - self.sigma_min) * t) * x_0 + t * x_1
        target_v = x_1 - (1.0 - self.sigma_min) * x_0
        prompt = (1.0 - mask) * x_1
        pred_v = self.predict_velocity(x_t, t, prompt, text_cond)
        sq_err = (pred_v - target_v).pow(2) * mask
        return sq_err.sum() / torch.clamp(mask.sum() * x_1.shape[-1], min=1.0)

    @torch.no_grad()
    def sample_euler(
        self, prompt: torch.Tensor, text_cond: torch.Tensor, steps: int = 16
    ) -> torch.Tensor:
        # Integra dx/dt = v_theta(x, t) de t=0 a t=1 en `steps` pasos de Euler
        x = torch.randn_like(prompt)  # [B, T, F]
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((x.shape[0], 1, 1), i * dt, device=x.device)
            x = x + dt * self.predict_velocity(x, t, prompt, text_cond)
        return x  # [B, T, F]
```

Notas de ingeniería para despliegue en producción:
- **Prevención del Colapso de Diccionario:** El descenso de gradiente estándar sobre diccionarios RVQ suele dejar códigos sin uso ("muertos"). Los códecs en producción actualizan los centroides mediante Promedios Móviles Exponenciales (EMA) y reinician periódicamente códigos subutilizados con vectores latentes aleatorios del lote activo.
- **Estabilidad FP16 en STFT y CTC:** Calcular `torch.stft` y sumas logarítmicas *forward-backward* en FP16 provoca subdesbordamiento en silencios; los servidores de producción ejecutan *front-ends* y reducciones de pérdida en FP32 manteniendo los productos matriciales del Transformer en BF16 o INT8.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Las arquitecturas de voz ocupan puntos operativos distintos en precisión de reconocimiento (WER en LibriSpeech test-clean/other), fidelidad de síntesis (MOS, similitud coseno del hablante SIM-o), latencia de *streaming* y coste computacional.

| Paradigma | Sistemas Representativos | Unidad Acústica / Latente | Latencia de Streaming | Robustez a Ruido y Acentos | Clonación Zero-Shot | Cuello de Botella Principal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Estadístico Clásico / Selección** | Kaldi HMM-GMM, Festival | MFCC + HMM trifonemas / Difonemas | Muy baja ($< 50\,\text{ms}$) | Pobre; alta degradación fuera de dominio | Imposible (horas de estudio) | Búsqueda en grafo CPU (WFST) |
| **Transductor E2E Streaming** | Conformer RNN-T / FastConformer | Log-Mel (paso $40\text{–}80\,\text{ms}$) | Baja ($80\text{–}160\,\text{ms}$) | Alta en dominio entrenado | N/A (solo ASR) | Autoatención y red conjunta |
| **AED Débilmente Supervisado + Vocoder** | Whisper-large-v3 + HiFi-GAN | Bloques Log-Mel de $30\,\text{s}$ | Alta (bloques $1\text{–}5\,\text{s}$) | Muy alta multilingüe zero-shot | Limitada (requiere ajuste fino) | KV-cache del decodificador AR |
| **Códec Neuronal + Audio LM AR** | EnCodec + VALL-E / Bark | Fichas RVQ multiflujo ($50\text{–}75\,\text{Hz}$) | Moderada ($200\text{–}500\,\text{ms}$) | Alta; conserva acústica de sala | Alta desde muestra de $3\,\text{s}$ | Profundidad AR $\times$ longitud |
| **OT-CFM / Habla-a-Habla Nativo** | Voicebox, Matcha-TTS, Moshi | Mel continuo / RVQ doble flujo | Muy baja ($150\text{–}250\,\text{ms}$) | Muy alta; prosodia expresiva | Muy alta con elevado SIM-o | EDO de $S$ pasos o Transformer paralelo |

> **Modo de fallo:** **Alucinaciones en Bucle durante Silencios Autorregresivos.** Los modelos ASR codificador-decodificador entrenados con entropía cruzada sobre transcripciones web débilmente alineadas (en especial Whisper) sufren bucles catastróficos de repetición al recibir silencios prolongados, música instrumental o estática de baja SNR. Al carecer de un mecanismo explícito de símbolo blanco síncrono como CTC, el prior del modelo de lenguaje domina mapas vacíos de atención cruzada y genera frases repetitivas fantasma. En producción se mitiga mediante compuerta VAD estricta, umbrales de probabilidad logarítmica y razón de compresión, y decodificación conjunta CTC-AED.

> **Modo de fallo:** **Efecto Cóctel y Colapso de Diarización.** El ASR monocanal se degrada abruptamente cuando dos o más hablantes se solapan (relación señal-interferencia cercana a $0\,\text{dB}$), fusionando cláusulas de distintos interlocutores. El entrenamiento invariante a permutaciones (PIT) para separación de fuentes escala mal con número desconocido de hablantes, y los códecs entrenados en habla monohablante introducen artefactos metálicos de cancelación de fase al reconstruir voces superpuestas.

> **Modo de fallo:** **Suplantación Biométrica de Voz y Fuga Prosódica.** Los sistemas de clonación *zero-shot* que superan similitudes coseno de hablante de $0.70$ eluden sistemáticamente sistemas heredados de Verificación Automática de Hablante (ASV) usados en banca telefónica. Inversamente, en clonación interlingüe, el fragmento acústico suele filtrar acentos fonéticos del idioma origen o reverberación ambiental hacia el habla sintetizada.

### Fronteras Abiertas de Investigación

1. **Desacoplamiento Semántico-Acústico a Ultrabaja Tasa de Bits:** Comprimir el habla por debajo de $1\,\text{kbps}$ destilando codificadores fonéticos autosupervisados (HuBERT / WavLM) en el primer diccionario RVQ (como en SpeechTokenizer y Mimi) acorta drásticamente las secuencias para LLMs multimodales.
2. **Toma de Turnos Full-Duplex con Solapamiento:** Modelar confirmaciones simultáneas (*backchanneling*), interrupciones naturales (*barge-in*) y adaptación emocional exige arquitecturas multiflujo de escucha y habla simultáneas en lugar de fronteras rígidas por VAD semidúplex.
3. **Marcas de Agua Imperceptibles Localizadas por Trama:** Incrustar marcas de agua neuronales criptográficamente detectables (como AudioSeal) con resolución de $10\text{–}20\,\text{ms}$ capaces de resistir compresión MP3, filtrado telefónico de banda estrecha y regrabación ambiental sigue siendo un desafío adversarial activo.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Tasa de Bits RVQ y Escalabilidad de Diccionarios
Un códec neuronal de audio procesa audio a $24\,\text{kHz}$ con un codificador convolucional de submuestreo temporal total $S_{\text{stride}} = 320$. El cuello de botella emplea Cuantización Vectorial Residual con $Q = 8$ diccionarios secuenciales de $K = 1024$ entradas cada uno.
1. Calcule la frecuencia de tramas latentes $f_z$ en Hz y la tasa de bits resultante $R$ en kbps.
2. Suponga que intentamos lograr exactamente la misma capacidad de información por trama usando un único Cuantizador Vectorial plano ($Q = 1$). ¿Qué tamaño de diccionario $K_{\text{flat}}$ se requeriría y por qué resulta inviable?
3. Si una aplicación limita el ancho de banda en inferencia a $3.0\,\text{kbps}$ mediante *quantizer dropout*, ¿cuántas etapas RVQ $Q_{\text{active}}$ pueden transmitirse?
:::solution
1. La frecuencia de tramas latentes es el cociente entre la frecuencia de muestreo y el paso del codificador:

$$
f_z = \frac{f_s}{S_{\text{stride}}} = \frac{24{,}000}{320} = 75\,\text{Hz}
$$

Cada entrada de diccionario consume $\log_2(K) = \log_2(1024) = 10\,\text{bits}$. Con $Q = 8$ etapas por trama se utilizan $8 \times 10 = 80\,\text{bits}$ por trama, resultando en una tasa de bits total de:

$$
R = f_z \cdot Q \cdot \log_2(K) = 75 \times 8 \times 10 = 6{,}000\,\text{bits/s} = 6.0\,\text{kbps}
$$

2. Igualar $80\,\text{bits}$ por trama con $Q = 1$ requeriría $K_{\text{flat}} = 2^{80} \approx 1.21 \times 10^{24}$ prototipos. Almacenar o calcular distancias al vecino más cercano sobre $2^{80}$ vectores es físicamente imposible (excede todo el almacenamiento digital mundial), mientras que RVQ representa $2^{80}$ puntos compuestos distintos usando apenas $8 \times 1024 = 8{,}192$ vectores almacenados.

3. Para satisfacer $R_{\text{active}} = 75 \cdot Q_{\text{active}} \cdot 10 \le 3{,}000\,\text{bits/s}$:

$$
Q_{\text{active}} \le \frac{3{,}000}{750} = 4
$$

En consecuencia, el emisor transmite solo las primeras $Q_{\text{active}} = 4$ etapas RVQ, preservando habla inteligible y timbre base mientras sacrifica gradualmente el detalle de alta frecuencia.
:::

:::exercise Enumeración de Alineamientos CTC y Caracteres Repetidos
Considere un vocabulario CTC reducido $\mathcal{V} = \{\text{a}, \text{b}\}$ más el símbolo blanco $\epsilon$, y una salida de codificador de longitud $T = 4$.
1. Explique formalmente por qué el símbolo blanco $\epsilon$ es matemáticamente indispensable para que CTC represente la secuencia objetivo $\mathbf{y} = (\text{a}, \text{a})$.
2. Enumere todas las rutas válidas $\pi \in \mathcal{B}^{-1}((\text{a}, \text{a}))$ de longitud $T = 4$.
3. Suponga $p_t(\text{a} \mid \mathbf{X}) = 0.6$ y $p_t(\epsilon \mid \mathbf{X}) = 0.4$ para todo $t \in \{1, 2, 3, 4\}$. Calcule la probabilidad condicional exacta $P(\mathbf{y} = (\text{a}, \text{a}) \mid \mathbf{X})$ y compárela con la decodificación voraz (*greedy argmax*).
:::solution
1. Sin un símbolo blanco $\epsilon$, el operador de colapso CTC $\mathcal{B}$ fusiona todos los tokens duplicados consecutivos en uno solo, por lo que $(\text{a}, \text{a}, \text{a}, \text{a})$ colapsa a $(\text{a})$. Ningún alineamiento podría distinguir un fonema prolongado `"a"` de dos fonemas consecutivos idénticos `"aa"`. Insertar al menos un $\epsilon$ entre caracteres repetidos rompe la regla de fusión: $\mathcal{B}((\text{a}, \epsilon, \text{a})) = (\text{a}, \text{a})$.

2. Toda ruta válida de longitud $T = 4$ para $(\text{a}, \text{a})$ debe contener dos rachas no vacías de $\text{a}$ separadas por al menos un $\epsilon$, con posibles $\epsilon$ al inicio o final:
- Dos $\text{a}$ y dos $\epsilon$: $(\text{a}, \epsilon, \text{a}, \epsilon)$, $(\epsilon, \text{a}, \epsilon, \text{a})$, $(\text{a}, \epsilon, \epsilon, \text{a})$ — $3$ rutas.
- Tres $\text{a}$ y un $\epsilon$: $(\text{a}, \text{a}, \epsilon, \text{a})$, $(\text{a}, \epsilon, \text{a}, \text{a})$ — $2$ rutas.
Total: $\lvert \mathcal{B}^{-1}((\text{a}, \text{a})) \rvert = 5$ rutas válidas.

3. Sumando las probabilidades de todas las rutas válidas:
- Cada una de las 3 rutas con dos $\text{a}$ y dos $\epsilon$ tiene probabilidad $0.6^2 \cdot 0.4^2 = 0.36 \times 0.16 = 0.0576$.
- Cada una de las 2 rutas con tres $\text{a}$ y un $\epsilon$ tiene probabilidad $0.6^3 \cdot 0.4 = 0.216 \times 0.4 = 0.0864$.

$$
P(\mathbf{y} = (\text{a}, \text{a}) \mid \mathbf{X}) = 3(0.0576) + 2(0.0864) = 0.1728 + 0.1728 = 0.3456
$$

La decodificación voraz elige $\pi^* = (\text{a}, \text{a}, \text{a}, \text{a})$ con probabilidad de ruta individual $0.6^4 = 0.1296$, colapsando a $(\text{a})$ — aun cuando la probabilidad marginal de $(\text{a}, \text{a})$ ($0.3456$) supera ampliamente la ruta voraz. Esto demuestra por qué la búsqueda en haz (*beam search*) para CTC supera estrictamente al decodificado voraz.
:::

:::exercise Presupuesto de Latencia Algorítmica en Streaming
Un modelo ASR Conformer en *streaming* opera sobre audio a $16\,\text{kHz}$ con ventana STFT de $25\,\text{ms}$ y paso $H = 10\,\text{ms}$. La etapa inicial convolucional submuestrea el eje temporal por $4\times$ antes de alimentar un codificador Conformer por bloques de $C = 4$ tramas submuestreadas sin adelanto derecho fuera del bloque actual. El paso hacia adelante en GPU más la decodificación tarda $22\,\text{ms}$ por bloque. Calcule la latencia algorítmica del peor caso y la latencia total de emisión para el primer fonema que entra al bloque.
:::solution
1. Tras el submuestreo temporal $4\times$ sobre tramas STFT de $10\,\text{ms}$, cada trama submuestreada del Conformer abarca:

$$
\Delta t_{\text{sub}} = 4 \times 10\,\text{ms} = 40\,\text{ms}
$$

2. Un bloque de $C = 4$ tramas submuestreadas cubre $4 \times 40\,\text{ms} = 160\,\text{ms}$. En el peor caso, un fonema llega al inicio exacto del bloque y debe esperar hasta que complete la última ventana STFT del bloque (cola adicional de ventana de $25\,\text{ms} - 10\,\text{ms} = 15\,\text{ms}$):

$$
\Delta t_{\text{alg, max}} = 160\,\text{ms} + 15\,\text{ms} = 175\,\text{ms}
$$

3. Sumando los $22\,\text{ms}$ de cómputo e inferencia se obtiene una latencia máxima extremo a extremo de:

$$
\Delta t_{\text{total, max}} = 175\,\text{ms} + 22\,\text{ms} = 197\,\text{ms}
$$

Este margen cumple holgadamente el umbral conversacional interactivo de $< 300\,\text{ms}$, mientras que bloques fuera de línea de $30\,\text{s}$ violan la conversación natural por dos órdenes de magnitud.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006).** *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* Proceedings of the 23rd International Conference on Machine Learning (ICML), 369–376. Introduce la pérdida de alineación por programación dinámica con símbolo en blanco (CTC), permitiendo entrenar reconocedores de voz de extremo a extremo sin alineamientos fonéticos cuadro por cuadro. Herramienta matemática fundacional para ASR en tiempo real y modelado acústico secuencial.
2. **van den Oord, A., Dieleman, S., Zen, H., Simonyan, K., Vinyals, O., Graves, A., Kalchbrenner, N., Senior, A., & Kavukcuoglu, K. (2016).** *WaveNet: A Generative Model for Raw Audio.* 9th ISCA Speech Synthesis Workshop (SSW), [arXiv:1609.03499](https://arxiv.org/abs/1609.03499). Modela formas de onda crudas de manera autorregresiva mediante convoluciones causales dilatadas y activaciones con compuertas, reduciendo drásticamente la brecha perceptual frente al habla humana natural. Trabajo histórico que demostró la viabilidad de sintetizar audio de alta fidelidad directamente en el dominio temporal.
3. **Shen, J., Pang, R., Weiss, R. J., Schuster, M., Jaitly, N., Yang, Z., Chen, Z., Zhang, Y., Wang, Y., Skerry-Ryan, R., Saurous, R. A., Agiomyrgiannakis, Y., & Wu, Y. (2018).** *Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions (Tacotron 2).* IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 4779–4783. Establece el *pipeline* neuronal de síntesis de voz en dos etapas, separando la predicción secuencia-a-secuencia de espectrogramas Mel de la reconstrucción de forma de onda mediante vocoder neuronal. Alcanzó puntajes MOS cercanos al habla humana y definió toda una generación de sistemas de producción.
4. **Kong, J., Kim, J., & Bae, J. (2020).** *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis.* Advances in Neural Information Processing Systems (NeurIPS), 33, 17022–17033. Combina discriminadores multiperíodo y multiescala con convoluciones transpuestas para sintetizar habla a 22.05 kHz más rápido que el tiempo real en CPU y órdenes de magnitud más rápido en GPU. Sigue siendo una arquitectura de vocoder neuronal clave para TTS de baja latencia.
5. **Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020).** *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* Advances in Neural Information Processing Systems (NeurIPS), 33, 12449–12460, [arXiv:2006.11477](https://arxiv.org/abs/2006.11477). Enmascara representaciones latentes de audio y resuelve una tarea contrastiva sobre unidades acústicas cuantizadas con Gumbel-Softmax, logrando ASR preciso con apenas diez minutos de habla etiquetada. Marco pionero de aprendizaje autosupervisado sobre señales crudas de voz.

### Arquitecturas Modernas, Sistemas Clínicos y Físicos

6. **Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., & Tagliasacchi, M. (2021).** *SoundStream: An End-to-End Neural Audio Codec.* IEEE/ACM Transactions on Audio, Speech, and Language Processing, 30, 495–507. Introduce la cuantización vectorial residual (RVQ) con descarte de cuantizadores dentro de un codificador-decodificador convolucional entrenado con pérdidas espectrales y adversariales. Habilita compresión de tasa variable de 3 a 18 kbps y tokenización discreta de audio para modelos de lenguaje.
7. **Défossez, A., Copet, J., Synnaeve, G., & Adi, Y. (2023).** *High Fidelity Neural Audio Compression (EnCodec).* Transactions on Machine Learning Research (TMLR), [arXiv:2210.13438](https://arxiv.org/abs/2210.13438). Perfecciona los códecs neuronales RVQ en *streaming* con un discriminador STFT multiescala, balanceador de pérdidas y codificación entrópica ligera para audio de alta fidelidad a 24 y 48 kHz. Tokenizador abierto de referencia para modelos de lenguaje de habla y música.
8. **Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023).** *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper).* Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202, 28492–28518, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356). Entrena un *transformer* codificador-decodificador sobre 680,000 horas de audio web multilingüe y multitarea con supervisión débil, logrando robusta generalización *zero-shot* ante acentos y ruido sin ajuste fino específico por conjunto de datos. Referencia esencial sobre leyes de escalamiento y alucinaciones en ASR.
9. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023).** *Flow Matching for Generative Modeling.* International Conference on Learning Representations (ICLR), [arXiv:2210.02747](https://arxiv.org/abs/2210.02747). Desarrolla *Conditional Flow Matching* para flujos normalizadores continuos sin simulación, generando trayectorias ODE rectas que aceleran la síntesis generativa iterativa. Constituye el fundamento matemático de los sintetizadores neuronales de voz no autorregresivos modernos.
10. **Le, M., Vyas, A., Shi, B., Karrer, B., Sari, L., Moritz, R., Williamson, M., Manohar, V., Adi, Y., Mahadeokar, J., & Hsu, W.-N. (2023).** *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale.* Advances in Neural Information Processing Systems (NeurIPS), 36, 14005–14034. Aplica *Flow Matching* no autorregresivo con preentrenamiento de relleno de audio sobre más de 50,000 horas de habla multilingüe para transferencia de estilo *zero-shot*, eliminación de ruido y edición de voz. Demuestra cómo los modelos de flujo continuo superan a los modelos de audio autorregresivos en latencia y controlabilidad.

### Libros de Texto, Revisiones y Estándares

11. **Oppenheim, A. V., & Schafer, R. W. (2009).** *Discrete-Time Signal Processing* (3rd ed.). Pearson, Upper Saddle River, NJ. Libro de texto definitivo sobre el teorema de muestreo de Nyquist-Shannon, transformadas de Fourier discretas y de tiempo corto (STFT), bancos de filtros y sistemas lineales invariantes en el tiempo. Base matemática indispensable para toda característica espectral, reconstrucción de fase y códec neuronal.
12. **Tan, X. (2023).** *Neural Text-to-Speech Synthesis.* Springer, Singapore. Monografía técnica moderna que sistematiza la evolución del TTS neuronal desde arquitecturas autorregresivas hasta modelos rápidos no autorregresivos, vocoders, clonación de voz y eficiencia en producción. Guía integral para ingenieros e investigadores en síntesis de voz.
13. **ITU-T Recommendations P.800 & P.863 (1996–2018).** *Methods for Subjective Determination of Transmission Quality (MOS) and Perceptual Objective Listening Quality Prediction (POLQA).* International Telecommunication Union, Geneva. Estándares internacionales de telecomunicaciones que definen protocolos rigurosos de pruebas subjetivas de escucha (MOS) y métricas psicoacústicas objetivas. Referencia normativa crucial para evaluar códecs de voz, vocoders y agentes conversacionales en tiempo real.
