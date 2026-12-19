# IA en Medicina, Diagnóstico Clínico y Descubrimiento de Fármacos

En medicina, un error de inteligencia artificial nunca es simplemente una mala recomendación de película: puede significar pasar por alto un tumor oculto o someter a un paciente sano a una cirugía innecesaria. Hoy la IA biomédica actúa en dos mundos extraordinarios: ayudar a los médicos a leer estudios e historias clínicas con mayor rapidez, y ayudar a los científicos a descifrar cómo se pliegan moléculas microscópicas para descubrir medicamentos que salvan vidas. Comenzamos esta lección con intuición clara y cotidiana —sin título médico ni matemáticas— antes de avanzar al rigor de posgrado de la teoría bayesiana de decisión clínica, la calibración probabilística, la validación hospitalaria y el aprendizaje profundo geométrico 3D.

> **Idea clave:** Un AUROC elevado en cohortes hospitalarias retrospectivas no garantiza utilidad clínica. Bajo baja prevalencia de enfermedad, el teorema de Bayes colapsa el Valor Predictivo Positivo salvo que la especificidad sea extraordinariamente alta y las probabilidades estén calibradas; de forma paralela, en biología estructural, alcanzar precisión atómica sub-ángstrom exige incorporar exactamente las simetrías rígidas euclidianas ($\mathrm{SE}(3)$) en la función de pérdida y la arquitectura neuronal.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina a un **especialista incansable de segunda opinión** sentado junto a un médico de urgencias a las tres de la madrugada. Cada vez que llega una radiografía de tórax, una fotografía del ojo o un registro del corazón, este asistente examina sombras diminutas y patrones sutiles en segundos y resalta con calma cualquier detalle sospechoso para que el médico jamás pase por alto un caso urgente por cansancio. Ahora haz un acercamiento mil millones de veces más pequeño, dentro de una sola célula humana: imagina a un **maestro del origami en 3D** mirando una larga cinta de ingredientes biológicos y prediciendo al instante la forma tridimensional exacta en que se plegará, para que los científicos diseñen medicinas que encajen en ella como una llave a medida en una cerradura.

Esas son las dos grandes fronteras de la **IA en medicina y salud**: el diagnóstico clínico a escala hospitalaria y el descubrimiento de fármacos a escala molecular. Sin embargo, la salud es completamente distinta de las aplicaciones de consumo. Un modelo con "95 por ciento de precisión" en una prueba de laboratorio puede inundar a los médicos de falsas alarmas en una clínica real, y un sistema entrenado en un hospital puede fallar al trasladarse a otro con una marca distinta de escáner. Construir IA médica confiable depende tanto de la honestidad, la prudencia y la seguridad real como de la potencia computacional.

### Cómo Funciona en 3 Pasos Simples

1. **Detectar patrones sutiles sabiendo qué tan segura está:** Los modelos clínicos de IA estudian cientos de miles de estudios anónimos e historias médicas para reconocer señales tempranas, como diminutos vasos sanguíneos dañados en el ojo o nódulos pulmonares casi invisibles. Igual de importante que detectar el patrón es dar un **puntaje de riesgo honesto**: cuando la IA indica un 30 por ciento de riesgo, alrededor de 30 de cada 100 pacientes similares deberían tener realmente la condición.
2. **Sopesar consecuencias reales, no solo notas de laboratorio:** Omitir una enfermedad grave suele ser mucho peor que pedir un examen extra, pero disparar demasiadas falsas alarmas agota a los médicos hasta que dejan de confiar en las alertas. Por eso los equipos médicos ajustan con cuidado cuándo suena la alerta según qué tan rara sea la enfermedad y cuánto cueste cada tipo de error para el paciente.
3. **Predecir formas 3D para diseñar mejores medicamentos:** En el descubrimiento de fármacos, muchas enfermedades dependen de diminutas máquinas biológicas llamadas **proteínas**, cuya función está determinada por su forma tridimensional plegada. Modelos como AlphaFold predicen esas formas complejas directamente a partir de secuencias genéticas y respetan la geometría real en 3D: reconocen que una molécula girada sigue siendo la misma, pero nunca confunden una molécula con su reflejo en un espejo (igual que un zapato izquierdo no encaja en el pie derecho).

### Ejemplo de la Vida Real

Piensa en una clínica rural de tamizaje visual para personas con diabetes donde casi no hay oftalmólogos. Una enfermera toma una foto digital rápida de la retina de cada paciente. Una IA médica rigurosamente validada revisa la foto en el momento, marca a quienes muestran signos tempranos de daño visual y los agenda de inmediato con un especialista, previniendo la ceguera años antes de que aparezcan síntomas mientras los pacientes sanos regresan tranquilos a casa. Mientras tanto, en los laboratorios, los biólogos usan IA de plegamiento proteico para analizar una proteína viral nueva en días en lugar de años, acelerando enormemente la búsqueda de vacunas y tratamientos dirigidos.

### Lo Que Acabas de Aprender

- **La medicina abarca dos escalas:** La IA biomédica apoya a los médicos en el cuidado clínico macroscópico (imágenes e historias) y ayuda a los científicos a resolver rompecabezas moleculares microscópicos (plegamiento de proteínas y fármacos).
- **Una alta precisión en laboratorio no basta ante enfermedades raras:** Cuando una afección es poco frecuente, incluso una pequeña tasa de falsas alarmas abruma a los médicos salvo que la IA sea sumamente precisa y esté bien calibrada.
- **La seguridad y las pruebas reales van primero:** La IA médica debe demostrar que funciona de manera confiable en distintos hospitales, escáneres y poblaciones, apoyando siempre —y nunca reemplazando a ciegas— el criterio clínico humano.

:::quickcheck ¿Por qué una alerta médica con "95 por ciento de precisión" puede generar sobre todo falsas alarmas?
Imagina examinar a 1.000 visitantes sanos en una feria comunitaria de salud para detectar una condición rara que solo afecta a 1 persona de cada 1.000. Supón que una herramienta de IA detecta a la única persona enferma y descarta bien al 95 por ciento de las personas sanas —es decir, marca por error al 5 por ciento de los sanos (unas 50 personas). Si la IA activa una alerta para ti, ¿qué tan alarmado deberías estar antes de hacerte una prueba confirmatoria?
:::answer
De aproximadamente 51 personas en las que sonó la alerta, solo 1 tiene realmente la condición rara mientras que unas 50 están completamente sanas. Aunque la IA sonaba impresionante en el papel, en enfermedades poco frecuentes hay muchísimas más personas sanas que enfermas, así que las falsas alarmas superan con facilidad a los casos reales. Por eso la IA médica real exige tasas mínimas de falsos positivos, probabilidades honestas y confirmación médica cuidadosa.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La IA clínica nació en la década de 1970 con sistemas expertos simbólicos —destacando **MYCIN** (Shortliffe, 1976), que codificaba unas 600 reglas de producción y "factores de certeza" heurísticos para recomendar terapia antimicrobiana en bacteriemias. Aunque MYCIN igualó a especialistas en enfermedades infecciosas en evaluaciones ciegas, nunca se desplegó clínicamente por fricción de integración, responsabilidad legal y fragilidad de ontologías médicas manuales.

El giro estadístico llegó mediante la detección asistida por computadora (CAD) en mamografía durante los años noventa y se aceleró drásticamente con redes convolucionales profundas a mediados de la década de 2010. Estudios retrospectivos emblemáticos demostraron clasificación de lesiones cutáneas al nivel de dermatólogos (Esteva et al., 2017) y gradación de retinopatía diabética en fotografías de fondo de ojo al nivel de oftalmólogos (Gulshan et al., 2016). Sin embargo, las validaciones externas posteriores revelaron una profunda **brecha de traslación**: modelos entrenados en un solo centro sufrían caídas abruptas ante distintos fabricantes de escáneres, demografías y flujos clínicos. Esto impulsó estándares formales de reporte y ensayo clínico como **TRIPOD+AI**, **CONSORT-AI** y los **Planes Predeterminados de Control de Cambios (PCCP)** de la FDA para actualizaciones poscomercialización.

En paralelo, la biología estructural computacional experimentó una transición de fase histórica. Durante cincuenta años, predecir las coordenadas atómicas 3D de una proteína a partir de su secuencia 1D de aminoácidos —el problema del plegamiento proteico— resistió la minimización energética clásica. En CASP14, **AlphaFold2** de DeepMind (Jumper et al., 2021) alcanzó una precisión mediana de esqueleto inferior a $1.0\text{ \AA}$ de RMSD al unificar atención coevolutiva sobre alineamientos múltiples de secuencias (*Evoformer*) con generación 3D equivariante bajo $\mathrm{SE}(3)$ (*Invariant Point Attention*). Posteriormente, **AlphaFold3** (Abramson et al., 2024) generalizó este paradigma mediante un tronco *Pairformer* acoplado a un módulo de difusión atómica capaz de modelar conjuntamente proteínas, ácidos nucleicos (ADN/ARN), ligandos pequeños, iones y modificaciones postraduccionales.

Formalmente, el problema diagnóstico clínico busca un estimador de riesgo calibrado $\hat{p}(x) = \mathbb{P}_\theta(Y = 1 \mid X = x)$ y un umbral de intervención $p_t \in (0, 1)$ que minimicen la pérdida clínica asimétrica esperada bajo distribuciones hospitalarias cambiantes $\mathcal{P}_{\text{hosp}}$, mientras que el problema estructural busca un mapeo $\mathrm{SE}(3)$-equivariante $f_\theta: \mathcal{S} \to \mathbb{R}^{N_{\text{atom}} \times 3}$ que minimice el error geométrico módulo movimientos rígidos globales.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $X, Y$ | $\mathcal{X} \times \{0, 1\}$ | Variables clínicas del paciente (imagen/HCE) y estado binario de enfermedad |
| $\hat{p}(x)$ | $[0, 1]$ | Probabilidad posterior predicha de enfermedad |
| $\pi$ | $(0, 1)$ | Prevalencia poblacional real de la enfermedad, $\pi = \mathbb{P}(Y = 1)$ |
| $\mathrm{Se}, \mathrm{Sp}$ | $[0, 1]$ | Sensibilidad ($\mathrm{TPR}$) y Especificidad ($\mathrm{TNR} = 1 - \mathrm{FPR}$) |
| $\mathrm{PPV}, \mathrm{NPV}$ | $[0, 1]$ | Valor Predictivo Positivo y Valor Predictivo Negativo |
| $\mathrm{LR}^+$ | $\mathbb{R}_{\ge 0}$ | Razón de verosimilitud positiva, $\mathrm{LR}^+ = \mathrm{Se} / (1 - \mathrm{Sp})$ |
| $C_{\text{FN}}, C_{\text{FP}}$ | $\mathbb{R}_{>0}$ | Costo clínico de diagnóstico omitido frente a falsa alarma / biopsia innecesaria |
| $\mathrm{NB}(p_t)$ | $\mathbb{R}$ | Beneficio Neto en Análisis de Curva de Decisión al umbral de riesgo $p_t$ |
| $T_i = (R_i, t_i)$ | $\mathrm{SO}(3) \times \mathbb{R}^3$ | Marco rígido local del esqueleto del residuo aminoácido $i$ |
| $x_j$ | $\mathbb{R}^3$ | Coordenadas cartesianas 3D predichas del átomo $j$ |
| $d_{\text{clamp}}, Z$ | $\mathbb{R}_{>0}$ | Constante de recorte de distancia FAPE ($10\text{ \AA}$) y escala de normalización |
| $L, N_{\text{MSA}}$ | $\mathbb{N}$ | Longitud de secuencia proteica (residuos) y profundidad del alineamiento MSA |

### Discriminación Clínica, Colapso Bayesiano en Baja Prevalencia y Beneficio Neto

> **Definición:** (AUROC frente a AUPRC y Umbral Bayesiano Asimétrico) Sea $S = \hat{p}(X)$ una puntuación diagnóstica continua, con $S^+ \sim S \mid (Y=1)$ y $S^- \sim S \mid (Y=0)$.
> - **AUROC** equivale a la probabilidad de concordancia $\mathrm{AUROC} = \mathbb{P}(S^+ > S^-)$, que es matemáticamente **invariante a la prevalencia $\pi$**.
> - **AUPRC** integra la precisión sobre el *recall*, $\mathrm{AUPRC} = \int_0^1 \mathrm{PPV}(r)\,dr$, y depende directamente de $\pi$ (un clasificador aleatorio obtiene $\mathrm{AUROC} = 0.5$ pero $\mathrm{AUPRC} = \pi$).
> - Bajo costos clínicos asimétricos $C_{\text{FN}}$ (patología omitida) y $C_{\text{FP}}$ (intervención innecesaria), la regla Bayes-óptima $\hat{Y} = \mathbf{1}\{\hat{p}(x) \ge p^*\}$ minimiza el costo esperado $\mathbb{E}[\mathrm{Cost}] = \hat{p}\,C_{\text{FN}}(1 - \hat{Y}) + (1 - \hat{p})\,C_{\text{FP}}\hat{Y}$ en el umbral:
> $$
> p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}.
> $$

> **Teorema:** (Colapso Bayesiano del Valor Predictivo Positivo bajo Baja Prevalencia) Para toda prueba diagnóstica binaria con sensibilidad $\mathrm{Se} \in (0, 1]$ y especificidad $\mathrm{Sp} \in (0, 1)$ aplicada en una población con prevalencia $\pi \in (0, 1)$, el Valor Predictivo Positivo satisface:
> $$
> \mathrm{PPV}(\pi) = \frac{\mathrm{Se} \cdot \pi}{\mathrm{Se} \cdot \pi + (1 - \mathrm{Sp})(1 - \pi)} = \frac{1}{1 + \dfrac{1 - \pi}{\pi} \cdot \dfrac{1 - \mathrm{Sp}}{\mathrm{Se}}},
> $$
> o equivalentemente en forma de *odds* posteriores:
> $$
> \frac{\mathrm{PPV}(\pi)}{1 - \mathrm{PPV}(\pi)} = \mathrm{LR}^+ \cdot \frac{\pi}{1 - \pi}, \qquad \mathrm{LR}^+ = \frac{\mathrm{Se}}{1 - \mathrm{Sp}}.
> $$

*Derivación e implicación clínica:* Aplicando la regla de Bayes a $\mathbb{P}(Y = 1 \mid \hat{Y} = 1)$ se obtiene numerador $\mathbb{P}(\hat{Y}=1 \mid Y=1)\mathbb{P}(Y=1) = \mathrm{Se}\,\pi$ y denominador $\mathrm{Se}\,\pi + \mathbb{P}(\hat{Y}=1 \mid Y=0)\mathbb{P}(Y=0) = \mathrm{Se}\,\pi + (1 - \mathrm{Sp})(1 - \pi)$. Dividiendo ambos términos por $\mathrm{Se}\,\pi$ emerge el factor de *odds* previas $(1 - \pi)/\pi$. En tamizaje de enfermedades poco frecuentes (p. ej., $\pi = 10^{-3}$), $(1 - \pi)/\pi \approx 999$: incluso una prueba con $\mathrm{Se} = 0.95$ y $\mathrm{Sp} = 0.95$ ($\mathrm{LR}^+ = 19$) produce $\mathrm{PPV} = \frac{19}{19 + 999} \approx 1.87\%$. Más del $98\%$ de las alertas resultan falsos positivos, desencadenando fatiga de alertas pese a un AUROC superior a $0.98$.

Para evaluar si un modelo aporta valor clínico real frente a las estrategias "tratar a todos" o "no tratar a nadie", Vickers y Elkin (2006) introdujeron el **Análisis de Curvas de Decisión (DCA)** mediante el **Beneficio Neto** en cualquier umbral probabilístico $p_t$:

$$
\mathrm{NB}(p_t) = \frac{\mathrm{TP}(p_t)}{N} - \frac{\mathrm{FP}(p_t)}{N} \cdot \left( \frac{p_t}{1 - p_t} \right).
$$

El factor de ponderación $\frac{p_t}{1 - p_t} = \frac{C_{\text{FP}}}{C_{\text{FN}}}$ codifica la tasa clínica de intercambio implícita al elegir $p_t$: exigir un riesgo de $p_t = 0.05$ para ordenar un estudio invasivo equivale a valorar evitar $1$ cáncer omitido como equivalente hasta a $19$ estudios falsos positivos. El DCA exige estrictamente **probabilidades calibradas**, medidas mediante el **Error de Calibración Esperado (ECE)** sobre $M$ intervalos $B_m$:

$$
\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \Big| \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \Big|.
$$

### Aprendizaje Profundo Geométrico Invariante en $\mathrm{SE}(3)$: FAPE y pLDDT de AlphaFold

Una estructura proteica en el espacio 3D carece de origen u orientación globales canónicos: rotar cada átomo por $Q \in \mathrm{SO}(3)$ y trasladarlo por $b \in \mathbb{R}^3$ representa exactamente la misma molécula física. Sin embargo, los aminoácidos son **quirales** (L-aminoácidos frente a D-aminoácidos): reflejar las coordenadas en un espejo ($Q \in \mathrm{O}(3)$ con $\det(Q) = -1$) produce un estereoisómero biológicamente inválido. Las matrices puras de distancias euclidianas $\|x_i - x_j\|_2$ no distinguen una proteína de su imagen especular.

AlphaFold2 resolvió este obstáculo representando cada residuo $i \in \{1, \dots, L\}$ mediante un marco rígido local dextrógiro $T_i = (R_i, t_i) \in \mathrm{SE}(3)$ construido a partir del triángulo del esqueleto $\mathrm{N}$–$\mathrm{C}_\alpha$–$\mathrm{C}$ vía ortogonalización de Gram-Schmidt, donde $T_i \circ v = R_i v + t_i$ y su inversa exacta es $T_i^{-1} \circ x = R_i^\top (x - t_i)$.

> **Definición:** (Error de Puntos Alineados por Marco — FAPE; Jumper et al., 2021) Dados marcos predichos $\{T_i\}_{i=1}^{N_{\text{frames}}}$, posiciones atómicas predichas $\{x_j\}_{j=1}^{N_{\text{atoms}}}$ y sus contrapartes experimentales $\{T_i^{\text{true}}, x_j^{\text{true}}\}$, la pérdida FAPE proyecta cada átomo $j$ en el marco local de cada residuo $i$ antes de computar la distancia euclidiana recortada:
> $$
> d_{ij} = \sqrt{ \big\| T_i^{-1} \circ x_j - (T_i^{\text{true}})^{-1} \circ x_j^{\text{true}} \big\|_2^2 + \epsilon },
> $$
> $$
> \mathcal{L}_{\mathrm{FAPE}} = \frac{1}{Z \cdot N_{\text{frames}} N_{\text{atoms}}} \sum_{i=1}^{N_{\text{frames}}} \sum_{j=1}^{N_{\text{atoms}}} \min\big( d_{\text{clamp}},\, d_{ij} \big).
> $$

Bajo cualquier movimiento rígido global propio $g = (Q, b) \in \mathrm{SE}(3)$, los marcos y átomos transforman de manera covariante: $T_i' = (Q R_i,\, Q t_i + b)$ y $x_j' = Q x_j + b$. Al evaluar la coordenada local transformada ocurre cancelación exacta:

$$
(T_i')^{-1} \circ x_j' = (Q R_i)^\top \big( (Q x_j + b) - (Q t_i + b) \big) = R_i^\top Q^\top Q (x_j - t_i) = R_i^\top (x_j - t_i) = T_i^{-1} \circ x_j,
$$

pues $Q^\top Q = I_3$. Por el contrario, bajo una reflexión especular $M$ con $\det(M) = -1$, la reconstrucción dextrógira de Gram-Schmidt invierte el vector del producto vectorial respecto a los átomos reflejados, produciendo $d_{ij} > 0$ y penalizando explícitamente violaciones de quiralidad. Junto con las coordenadas, AlphaFold predice una puntuación de confianza estructural calibrada por residuo **pLDDT** $\in [0, 100]$ que estima el *Local Distance Difference Test* (lDDT-$\mathrm{C}_\alpha$): valores $>90$ indican alta precisión atómica, $70$–$90$ topología confiable de esqueleto y $<50$ suelen correlacionarse con regiones intrínsecamente desordenadas.

### Complejidad Cuantitativa y Escalamiento Computacional

- **Cuello de Botella del Evoformer / Pairformer:** Mantener la representación de pares $z \in \mathbb{R}^{L \times L \times c_z}$ consume memoria $O(L^2 c_z)$, mientras que las **Actualizaciones Multiplicativas Triangulares** y la **Autoatención Triangular** imponen consistencia geométrica sobre ternas $(i, j, k)$ con complejidad temporal cúbica $O(L^3 c_z)$. La atención por filas sobre el alineamiento MSA escala como $O(N_{\text{MSA}} L^2 c_m)$. Dado el crecimiento cúbico en complejos multimeros grandes ($L > 2{,}000$), el entrenamiento emplea recortes espaciales ($L_{\text{crop}} \approx 256$–$512$) y *gradient checkpointing*.
- **Patología Digital de Lámina Completa:** Una única lámina H&E gigapíxel ($100{,}000 \times 100{,}000$ píxeles) excede en tres órdenes de magnitud la VRAM de una GPU, exigiendo arquitecturas de Aprendizaje de Múltiples Instancias (MIL) que fragmentan la lámina en $K \approx 10^4$ parches tisulares, extraen *embeddings* con modelos fundacionales de visión en $O(K)$ y agregan pesos de atención en $O(K d)$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los sistemas biomédicos de producción combinan dos módulos rigurosos de verificación: (1) un **Auditor Clínico de Tamizaje, Calibración por Temperatura y Curvas de Decisión** que verifica calibración y Beneficio Neto positivo bajo la prevalencia real, y (2) un módulo exacto de **pérdida FAPE invariante en $\mathrm{SE}(3)$** para modelado molecular estructural.

```python
from typing import Dict, Tuple
import numpy as np


def compute_auroc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """Calculo exacto de AUROC y AUPRC mediante barrido de umbrales (sin dependencias externas)."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = float(np.sum(y_sorted == 1))
    n_neg = float(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    precision = tp / np.maximum(tp + fp, 1.0)

    # Anteponer el origen para integracion exacta trapezoidal ROC y escalonada PR
    auroc = float(np.trapz(np.concatenate([[0.0], tpr]), np.concatenate([[0.0], fpr])))
    recall_diff = np.diff(np.concatenate([[0.0], tpr]))
    auprc = float(np.sum(recall_diff * precision))
    return auroc, auprc


def clinical_screening_audit(
    y_true: np.ndarray,
    logits: np.ndarray,
    threshold: float = 0.05,
    temperature: float = 1.0,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Evalua AUROC, AUPRC, PPV/NPV, ECE y Beneficio Neto de Curva de Decision."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -30.0, 30.0)))
    preds = (probs >= threshold).astype(int)
    N = float(len(y_true))

    tp = float(np.sum((y_true == 1) & (preds == 1)))
    fp = float(np.sum((y_true == 0) & (preds == 1)))
    tn = float(np.sum((y_true == 0) & (preds == 0)))
    fn = float(np.sum((y_true == 1) & (preds == 0)))

    prevalence = float(np.mean(y_true))
    sensitivity = tp / max(tp + fn, 1.0)
    specificity = tn / max(tn + fp, 1.0)
    ppv = tp / max(tp + fp, 1.0)
    npv = tn / max(tn + fn, 1.0)

    # Beneficio Neto (DCA) frente a estrategia base "Tratar a Todos"
    odds_weight = threshold / (1.0 - threshold)
    net_benefit_model = (tp / N) - (fp / N) * odds_weight
    net_benefit_treat_all = prevalence - (1.0 - prevalence) * odds_weight

    # Error de Calibracion Esperado (ECE)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))

    auroc, auprc = compute_auroc_auprc(y_true, probs)
    return {
        "prevalence": prevalence,
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "ece": ece,
        "net_benefit_model": net_benefit_model,
        "net_benefit_treat_all": net_benefit_treat_all,
    }


def build_backbone_frames(
    n_coords: np.ndarray,   # forma: (L, 3) atomos de nitrogeno del esqueleto
    ca_coords: np.ndarray,  # forma: (L, 3) atomos de carbono alfa (origen t_i)
    c_coords: np.ndarray,   # forma: (L, 3) atomos de carbono carbonilo
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construye marcos locales dextrogiros SE(3) por Gram-Schmidt (AlphaFold2 Alg. 21)."""
    v1 = c_coords - ca_coords                                   # forma: (L, 3)
    v2 = n_coords - ca_coords                                   # forma: (L, 3)
    e1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), eps)
    u2 = v2 - np.sum(e1 * v2, axis=-1, keepdims=True) * e1
    e2 = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), eps)
    e3 = np.cross(e1, e2)                                       # producto vectorial dextrogiro
    # Matrices de rotacion R_i con columnas [e1, e2, e3]: forma (L, 3, 3)
    rotations = np.stack([e1, e2, e3], axis=-1)
    return rotations, ca_coords


def compute_fape_loss(
    pred_R: np.ndarray,     # forma: (F, 3, 3) rotaciones predichas
    pred_t: np.ndarray,     # forma: (F, 3)    traslaciones predichas
    pred_x: np.ndarray,     # forma: (A, 3)    coordenadas atomicas predichas
    true_R: np.ndarray,     # forma: (F, 3, 3) rotaciones experimentales
    true_t: np.ndarray,     # forma: (F, 3)    traslaciones experimentales
    true_x: np.ndarray,     # forma: (A, 3)    coordenadas atomicas experimentales
    d_clamp: float = 10.0,
    z_scale: float = 10.0,
    eps: float = 1e-4,
) -> float:
    """
    Error de Puntos Alineados por Marco (FAPE) exacto: invariante en SE(3) y sensible a quiralidad.
    Proyecta cada atomo j en cada marco local i: x_ij = R_i^T (x_j - t_i).
    """
    pred_diff = pred_x[None, :, :] - pred_t[:, None, :]         # forma: (F, A, 3)
    true_diff = true_x[None, :, :] - true_t[:, None, :]         # forma: (F, A, 3)

    # Coordenadas locales mediante R_i^T @ (x_j - t_i): forma (F, A, 3)
    pred_local = np.einsum("fki,fak->fai", pred_R, pred_diff)
    true_local = np.einsum("fki,fak->fai", true_R, true_diff)

    sq_dist = np.sum((pred_local - true_local) ** 2, axis=-1)   # forma: (F, A)
    dist = np.sqrt(sq_dist + eps)
    clamped = np.minimum(dist, d_clamp)
    return float(np.mean(clamped) / z_scale)
```

En infraestructuras hospitalarias de producción, los modelos de decisión clínica operan detrás de capas de interoperabilidad **FHIR/HL7** con despliegue silencioso (*shadow mode*): cada predicción se registra en paralelo con los desenlaces clínicos reales durante $3$–$6$ meses para monitorear desplazamiento de covariables, recalibrar la temperatura $T$ y comprobar Beneficio Neto positivo antes de habilitar alertas activas en la historia clínica.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Los sistemas de IA biomédica abarcan un espectro amplio de madurez clínica, anclaje físico y perfiles de fallo.

| Dominio / Sistema de IA Biomédica | Modalidad de Entrada | Métrica Canónica | Madurez de Validación | Perfil de Cómputo / Latencia | Régimen Dominante de Fallo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| CNN/ViT de Tamizaje Radiológico (Mamografía, Retinopatía) | Imágenes DICOM 2D/3D | AUROC, Sensibilidad a Especificidad fija, tasa de rellamado | Múltiples autorizaciones FDA 510(k)/De Novo y ECA prospectivos | Milisegundos–segundos por estudio en una GPU | Cambio de escáner y aprendizaje por atajos |
| Alerta Temprana en HCE (Sepsis / Deterioro Clínico) | Series irregulares de signos vitales, laboratorios, notas | AUPRC, sensibilidad anticipada, razón alerta-evento | Resultados prospectivos mixtos; deriva frecuente | *Streaming* en tiempo real ($<1\text{ s}$ por paciente) | Fatiga de alertas en baja prevalencia y fuga temporal |
| LLMs Multimodales Clínicos (p. ej., Med-PaLM 2) | Notas clínicas, exámenes médicos, imagenología | Precisión MedQA, rúbrica de consenso médico, alucinación | Investigación / documentación ambiental; no diagnóstico autónomo | Alto ($1$–$10\text{ s}$ por consulta, multi-GPU) | Adulación (*sycophancy*), citas inventadas, mala calibración |
| AlphaFold2 (Evoformer + IPA) | Secuencia 1D de aminoácidos + MSA | TM-score, GDT_TS, RMSD de esqueleto, pLDDT | Validado experimentalmente en $>200\text{M}$ estructuras | Minutos por proteína ($O(L^3)$); horas en complejos | Confórmero estático único; dinámica *apo-holo* limitada |
| AlphaFold3 (Pairformer + Difusión) | Proteína, ADN/ARN y ligandos moleculares conjuntos | Interface LDDT, RMSD ligando $<2\text{ \AA}$, DockQ | Benchmarks experimentales (PoseBusters / CASP) | Alto (tronco $O(L^3)$ + muestreo iterativo de difusión) | Estereoquímica alucinada / choques estéricos en colas |
| Diseño Generativo de Proteínas / Fármacos (RFdiffusion) | Restricciones de motivo estructural / bolsillos diana | Autoconsistencia *in silico* (scTM), afinidad $K_d$ experimental | Aciertos preclínicos en laboratorio; fases I/II iniciales | Muestreo costoso + cuello de botella de síntesis húmeda | Fracaso clínico por toxicidad ADMET e inmunogenicidad |

> **Modo de fallo:** **Confusión Hospitalaria y Aprendizaje por Atajos (Zech et al., 2018).** Clasificadores profundos de radiografías de tórax entrenados en cohortes multi-institucionales alcanzan frecuentemente $>0.93$ de AUROC interno explotando marcas de agua de equipos portátiles, postura del paciente y cables de UCI en lugar de infiltrados pulmonares. Dado que los equipos portátiles se emplean preferentemente en pacientes críticos de UCI, los metadatos del escáner correlacionan fuertemente con la prevalencia de neumonía, causando caídas catastróficas al evaluar en hospitales ambulatorios externos.

> **Modo de fallo:** **Fuga de Etiquetas y Distorsión Temporal en Modelos de HCE.** En la predicción de sepsis, los registros retrospectivos suelen incluir órdenes de hemocultivo o antibióticos de amplio espectro *antes* del sello temporal del diagnóstico codificado. Los modelos aprenden inadvertidamente a detectar que el médico ya sospechó sepsis en lugar de anticipar el deterioro fisiológico horas antes, inflando artificialmente el AUROC retrospectivo sin aportar valor proactivo real.

> **Modo de fallo:** **El Abismo de Desgaste ADMET en Descubrimiento de Fármacos.** Incluso cuando el aprendizaje geométrico diseña un ligando con afinidad nanomolar ($K_d < 10\text{ nM}$) para una diana proteica, más del $90\%$ de los candidatos fracasan en ensayos clínicos humanos debido a Absorción, Distribución, Metabolismo, Excreción y Toxicidad (ADMET), promiscuidad fuera de diana o hipótesis biológicas erróneas. La predicción estructural acelera la identificación inicial ($6$–$18$ meses), pero la complejidad fisiológica humana sigue siendo el cuello de botella dominante.

### Fronteras Abiertas de Investigación

1. **Ensambles Conformacionales y Emulación de Dinámica Molecular:** Superar las estructuras cristalográficas estáticas mediante generadores de Boltzmann y modelos de *flow matching* capaces de muestrear la distribución termodinámica de equilibrio de proteínas flexibles y bolsillos alostéricos crípticos.
2. **Ensayos Clínicos Aleatorizados (ECA) Prospectivos de Colaboración Humano-IA:** Transitar desde comparaciones aisladas de "modelo frente a médico" hacia ECA pragmáticos que midan si la asistencia de IA reduce mortalidad, morbilidad, retraso diagnóstico y agotamiento clínico sin inducir sesgo de automatización.
3. **Modelos Fundacionales de Célula Virtual:** Integrar secuenciación de ARN unicelular, transcriptómica espacial, proteómica y ensayos de perturbación CRISPR para predecir transiciones de estado celular frente a intervenciones químicas o genéticas novedosas antes del experimento húmedo.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Colapso Bayesiano del PPV y Umbralización Sensible a Costos en Tamizaje Oncológico
Un clasificador de IA para tamizaje de una neoplasia rara con prevalencia poblacional real $\pi = 0.002$ ($2$ casos por cada $1{,}000$ pacientes tamizados) alcanza Sensibilidad $\mathrm{Se} = 0.96$ y Especificidad $\mathrm{Sp} = 0.95$.
1. Calcule la Razón de Verosimilitud Positiva $\mathrm{LR}^+$ y el Valor Predictivo Positivo exacto $\mathrm{PPV}(\pi)$.
2. Manteniendo fija $\mathrm{Se} = 0.96$, ¿qué Especificidad mínima $\mathrm{Sp}_{\min}$ se requiere para garantizar que al menos el $20\%$ de las alertas positivas correspondan a malignidades reales ($\mathrm{PPV} \ge 0.20$)?
3. Suponga que omitir un cáncer real conlleva un costo de $C_{\text{FN}} = 50$ unidades de utilidad mientras que una biopsia diagnóstica innecesaria cuesta $C_{\text{FP}} = 1$ unidad. Calcule el umbral probabilístico Bayes-óptimo $p^*$ y el peso correspondiente en Beneficio Neto $\frac{p^*}{1 - p^*}$.
:::solution
1. Calculamos primero la Razón de Verosimilitud Positiva:
$$
\mathrm{LR}^+ = \frac{\mathrm{Se}}{1 - \mathrm{Sp}} = \frac{0.96}{1 - 0.95} = \frac{0.96}{0.05} = 19.2.
$$
Aplicando el teorema de Bayes para PPV con $\pi = 0.002$ ($1 - \pi = 0.998$):
$$
\mathrm{PPV} = \frac{0.96 \times 0.002}{0.96 \times 0.002 + 0.05 \times 0.998} = \frac{0.00192}{0.00192 + 0.04990} = \frac{0.00192}{0.05182} \approx 0.03705 \quad (3.71\%).
$$
Por consiguiente, más del $96.3\%$ de los pacientes señalados resultan falsos positivos pese a una sensibilidad del $96\%$ y especificidad del $95\%$.
2. Para lograr $\mathrm{PPV} \ge 0.20$, las *odds* posteriores deben cumplir $\frac{\mathrm{PPV}}{1 - \mathrm{PPV}} \ge \frac{0.20}{0.80} = 0.25$. Usando $\mathrm{Odds}_{\text{post}} = \mathrm{LR}^+ \cdot \frac{\pi}{1 - \pi}$:
$$
\frac{0.96}{1 - \mathrm{Sp}_{\min}} \cdot \frac{0.002}{0.998} \ge 0.25 \implies 1 - \mathrm{Sp}_{\min} \le \frac{0.96 \times 0.002}{0.25 \times 0.998} = \frac{0.00192}{0.2495} \approx 0.007695.
$$
Por tanto:
$$
\mathrm{Sp}_{\min} \ge 1 - 0.007695 \approx 0.9923 \quad (99.23\%).
$$
Reducir las falsas alarmas a una proporción operativa $4:1$ exige elevar la especificidad de $95\%$ a más de $99.23\%$ (una reducción de $6.5\times$ en la tasa de falsos positivos).
3. Para $C_{\text{FN}} = 50$ y $C_{\text{FP}} = 1$, el umbral Bayes-óptimo es:
$$
p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 50} = \frac{1}{51} \approx 0.0196 \quad (1.96\%).
$$
El factor de ponderación en Curva de Decisión es $\frac{p^*}{1 - p^*} = \frac{1}{50} = 0.02$, confirmando que incluso una prueba con $\mathrm{PPV} = 3.71\% > p^*$ aporta Beneficio Neto estrictamente positivo frente a no tratar a nadie, siempre que las probabilidades estén bien calibradas en torno al $2\%$.
:::

:::exercise Demostración de Invarianza en $\mathrm{SE}(3)$ y Sensibilidad a Reflexiones de FAPE
Sea un marco local de residuo construido a partir de los átomos del esqueleto $(x_{\mathrm{N}}, x_{\mathrm{C}_\alpha}, x_{\mathrm{C}})$ por ortogonalización de Gram-Schmidt: $e_1 = \widehat{x_{\mathrm{C}} - x_{\mathrm{C}_\alpha}}$, $e_2 = \widehat{(x_{\mathrm{N}} - x_{\mathrm{C}_\alpha})_\perp}$ y $e_3 = e_1 \times e_2$, formando $R = [e_1,\, e_2,\, e_3]$ y traslación $t = x_{\mathrm{C}_\alpha}$.
1. Demuestre algebraicamente que aplicar cualquier movimiento rígido propio $(Q, b) \in \mathrm{SE}(3)$ (donde $Q^\top Q = I_3$ y $\det(Q) = +1$) a todas las coordenadas atómicas deja estrictamente invariante la coordenada local $T^{-1} \circ x_j = R^\top (x_j - t)$.
2. Muestre qué ocurre con $T^{-1} \circ x_j$ bajo una reflexión impropia $M \in \mathrm{O}(3)$ con $\det(M) = -1$ (por ejemplo, $M = \mathrm{diag}(1, 1, -1)$), probando por qué FAPE detecta errores especulares de quiralidad mientras que las matrices de distancias por pares no lo hacen.
:::solution
1. Bajo una transformación rígida global propia $x \mapsto Q x + b$ con $Q \in \mathrm{SO}(3)$:
- Los vectores relativos transforman linealmente: $v'_1 = (Q x_{\mathrm{C}} + b) - (Q x_{\mathrm{C}_\alpha} + b) = Q v_1$ y $v'_2 = Q v_2$.
- Como $Q$ es ortogonal, preserva normas y productos internos, de modo que $e'_1 = Q e_1$ y $e'_2 = Q e_2$.
- Para todo $Q \in \mathrm{SO}(3)$ ($\det(Q) = +1$), el producto vectorial es equivariante: $e'_3 = (Q e_1) \times (Q e_2) = (\det Q)\, Q (e_1 \times e_2) = + Q e_3$.
- Por ende $R' = [Q e_1,\, Q e_2,\, Q e_3] = Q R$ y $t' = Q t + b$.
- Evaluando la coordenada local transformada de cualquier átomo $x_j$:
$$
(T')^{-1} \circ x'_j = (R')^\top (x'_j - t') = (Q R)^\top \big( Q(x_j - t) \big) = R^\top Q^\top Q (x_j - t) = R^\top (x_j - t) = T^{-1} \circ x_j.
$$
Así, cada error alineado $d_{ij}$ y la pérdida FAPE completa son idénticamente invariantes bajo $\mathrm{SE}(3)$.
2. Aplicando ahora una reflexión impropia $M \in \mathrm{O}(3)$ con $\det(M) = -1$, siguen cumpliéndose $e'_1 = M e_1$ y $e'_2 = M e_2$, pero el producto vectorial dextrógiro obedece la identidad de pseudovector:
$$
e'_3 = (M e_1) \times (M e_2) = (\det M)\, M (e_1 \times e_2) = - M e_3.
$$
En consecuencia, $R' = M R \, \mathrm{diag}(1, 1, -1)$, y la coordenada local transforma como:
$$
(T')^{-1} \circ x'_j = \mathrm{diag}(1, 1, -1)\, R^\top M^\top M (x_j - t) = \mathrm{diag}(1, 1, -1)\, (T^{-1} \circ x_j).
$$
La tercera coordenada local invierte su signo ($z_{ij} \mapsto -z_{ij}$). Para todo átomo fuera del plano $\mathrm{N}$–$\mathrm{C}_\alpha$–$\mathrm{C}$ ($z_{ij} \neq 0$, como todo carbono $\mathrm{C}_\beta$ de cadena lateral y contactos terciarios), $\| (T')^{-1} \circ x'_j - (T^{\text{true}})^{-1} \circ x^{\text{true}}_j \|_2 = 2 |z_{ij}| > 0$, penalizando el estereoisómero incorrecto. En contraste, las distancias por pares satisfacen $\|M x_i - M x_j\|_2 = \|x_i - x_j\|_2$ y son ciegas a la quiralidad.
:::

:::exercise Escalamiento Cúbico de la Atención Triangular del Evoformer en Complejos Proteicos
En el tronco Evoformer de AlphaFold2, la representación de pares $z \in \mathbb{R}^{L \times L \times c_z}$ tiene ancho de canal $c_z = 128$ (almacenado en `bfloat16`, $2\text{ bytes}$ por escalar), y cada uno de los $48$ bloques ejecuta Actualizaciones Multiplicativas Triangulares y Autoatención Triangular con complejidad temporal $O(L^3 c_z)$ y memoria de activaciones de pares $O(L^2 c_z)$.
1. Calcule la huella de memoria (en megabytes) de un único tensor de pares $z$ en la longitud de recorte de entrenamiento $L_1 = 384$ frente a un complejo anticuerpo-antígeno de longitud $L_2 = 1{,}536$.
2. ¿En qué factor crecen la memoria del tensor de pares y los FLOPs de Atención Triangular al pasar de $L_1 = 384$ a $L_2 = 1{,}536$, y qué estrategias arquitectónicas hacen viable la inferencia en $L_2 = 1{,}536$ sobre una sola GPU de $80\text{ GB}$?
:::solution
1. La memoria en bytes de un único tensor de pares $z$ es $L^2 \cdot c_z \cdot 2$:
- Para $L_1 = 384$:
$$
M(L_1) = 384^2 \times 128 \times 2 = 147{,}456 \times 256 = 37{,}748{,}736 \text{ bytes} = 36.0 \text{ MiB}.
$$
- Para $L_2 = 1{,}536$:
$$
M(L_2) = 1{,}536^2 \times 128 \times 2 = 2{,}359{,}296 \times 256 = 603{,}979{,}776 \text{ bytes} = 576.0 \text{ MiB}.
$$
(Durante el entrenamiento sin *checkpointing* a través de $48$ bloques con matrices intermedias de atención de forma $(H, L, L, L)$, la memoria pico de activaciones crece mucho más allá de un solo tensor).
2. Dado que $L_2 / L_1 = 1{,}536 / 384 = 4$:
- La memoria de la representación de pares escala cuadráticamente: $4^2 = 16\times$.
- Los FLOPs de Atención Triangular y Actualizaciones Multiplicativas escalan cúbicamente: $4^3 = 64\times$.
En inferencia (sin grafo de retropropagación), la ejecución en una GPU de $80\text{ GB}$ se logra mediante **sub-loteo (*chunking*)** a lo largo del eje exterior de residuos de la Atención Triangular (procesando bloques de tamaño $B_{\text{chunk}} \ll L$ secuencialmente para reducir los *logits* temporales de $O(L^3)$ a $O(B_{\text{chunk}} L^2)$), *kernels* fusionados tipo FlashAttention y multiplicaciones en baja precisión (`bf16`/`fp8`).
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Shortliffe, E. H. (1976).** *Computer-Based Medical Consultations: MYCIN.* Elsevier, New York. Documenta el sistema pionero basado en reglas para diagnosticar infecciones bacterianas en sangre y recomendar terapia antimicrobiana mediante factores de certeza heurísticos. Referencia histórica esencial que ilustra por qué la utilidad clínica exige calibración e integración de flujos de trabajo, no solo exactitud aislada.
2. **Vickers, A. J., & Elkin, E. B. (2006).** *Decision Curve Analysis: A Novel Method for Evaluating Prediction Models.* Medical Decision Making, 26(6), 565–574. Introduce el Beneficio Neto a lo largo de probabilidades umbral clínicamente significativas para evaluar modelos diagnósticos ponderando verdaderos positivos frente a falsos positivos. Herramienta estadística indispensable que conecta métricas abstractas como AUC con decisiones reales junto al paciente.
3. **Gulshan, V., Peng, L., Coram, M., Stumpe, M. C., Wu, D., Narayanaswamy, A., et al. (2016).** *Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs.* JAMA, 316(22), 2402–2410. Demuestra alta sensibilidad y especificidad para retinopatía diabética referible mediante ensambles convolucionales profundos validados contra paneles de oftalmólogos certificados. Estudio emblemático de imagen médica que impulsó las primeras autorizaciones de IA diagnóstica autónoma.
4. **Esteva, A., Kuprel, B., Novoa, R. A., Ko, J., Swetter, S. M., Blau, H. M., & Thrun, S. (2017).** *Dermatologist-Level Classification of Skin Cancer with Deep Neural Networks.* Nature, 542(7639), 115–118. Entrena una CNN profunda de extremo a extremo sobre 129,450 imágenes clínicas de lesiones cutáneas abarcando 2,032 enfermedades, igualando a 21 dermatólogos certificados en carcinoma queratinocítico y melanoma confirmados por biopsia. Prueba de concepto seminal para la visión médica profunda de extremo a extremo.
5. **Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018).** *Variable Generalization Performance of a Deep Learning Model to Detect Pneumonia in Chest Radiographs: A Cross-Sectional Study.* PLOS Medicine, 15(11), e1002683. Expone degradaciones severas en validación externa entre sistemas hospitalarios causadas por aprendizaje de atajos sobre marcadores de escáneres portátiles y prevalencias locales. Lectura preventiva obligada sobre confusores, desplazamiento de dominio y validación multicéntrica.

### Arquitecturas Modernas, Sistemas Clínicos y Físicos

6. **Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019).** *Dissecting Racial Bias in an Algorithm Used to Manage the Health of Populations.* Science, 366(6464), 447–453. Demuestra que un algoritmo de gestión de riesgo sanitario ampliamente desplegado exhibía sesgo racial severo al usar el gasto sanitario como variable sustituta de la necesidad clínica real. Evidencia empírica definitiva sobre el sesgo por selección de etiquetas en aprendizaje automático clínico.
7. **Jumper, J., Evans, R., Pritzel, A., Green, T., Figurnov, M., Ronneberger, O., et al. (2021).** *Highly Accurate Protein Structure Prediction with AlphaFold.* Nature, 596(7873), 583–589. Resuelve el problema del plegamiento proteico con precisión atómica combinando la arquitectura de atención *Evoformer* con *Invariant Point Attention* equivariante bajo $\mathrm{SE}(3)$. Hito histórico que transformó la biología estructural y el diseño de fármacos guiado por estructura.
8. **Rajpurkar, P., Chen, E., Banerjee, O., & Topol, E. J. (2022).** *AI in Health and Medicine.* Nature Medicine, 28(1), 31–38. Sintetiza avances y cuellos de botella de despliegue en imagenología médica, historias clínicas electrónicas, genómica y colaboración clínico-IA. Hoja de ruta concisa y rigurosa que conecta innovaciones algorítmicas con validación clínica prospectiva.
9. **Singhal, K., Azizi, S., Tu, T., Mahdavi, S. S., Wei, J., Chung, H. W., et al. (2023).** *Large Language Models Encode Clinical Knowledge.* Nature, 620(7972), 172–180. Introduce MultiMedQA y Med-PaLM, evaluando sistemáticamente LLMs médicos junto con clínicos en consenso científico, razonamiento, comprensión y daño potencial. Establece rúbricas rigurosas de evaluación clínica más allá de los exámenes de opción múltiple.
10. **Abramson, J., Adler, J., Dunger, J., Evans, R., Green, T., Pritzel, A., et al. (2024).** *Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3.* Nature, 630(8016), 493–500. Sustituye los marcos estructurales equivariantes por un tronco *Pairformer* y un módulo de difusión atómica completa para predecir conjuntamente complejos de proteínas, ADN, ARN, ligandos pequeños e iones. Abre el modelado generativo unificado en química terapéutica y biología molecular.

### Libros de Texto, Revisiones y Estándares

11. **Topol, E. J. (2019).** *Deep Medicine: How Artificial Intelligence Can Make Healthcare Human Again.* Basic Books, New York. Sintetiza evidencia clínica en radiología, patología, cardiología y medicina digital analizando cómo la automatización bien validada puede devolver tiempo a la relación médico-paciente. Perspectiva ampliamente documentada sobre traslación clínica y gobernanza.
12. **Liu, X., Rivera, S. C., Moher, D., Calvert, M. J., Denniston, A. K., & SPIRIT-AI and CONSORT-AI Working Group (2020).** *Reporting Guidelines for Clinical Trial Reports for Interventions Involving Artificial Intelligence: The CONSORT-AI Extension.* Nature Medicine, 26(9), 1364–1374. Establece estándares obligatorios de reporte para ensayos clínicos aleatorizados con intervenciones de IA, cubriendo manejo de datos de entrada, interacción humano-IA y análisis de errores. Lista de verificación esencial para diseñar y auditar ensayos clínicos con IA.
13. **Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., et al. (2024).** *TRIPOD+AI Statement: Updated Guidance for Reporting Clinical Prediction Models That Use Regression or Machine Learning Methods.* BMJ, 385, e078378. Define la guía de reporte de 27 ítems para modelos clínicos diagnósticos y pronósticos de regresión o aprendizaje automático, enfatizando calibración, validación externa, equidad y reproducibilidad. Estándar de referencia para publicaciones clínicas revisadas por pares.
14. **U.S. Food and Drug Administration (FDA) (2024).** *Marketing Submission Recommendations for a Predetermined Change Control Plan for Artificial Intelligence-Enabled Device Software Functions.* Center for Devices and Radiological Health (CDRH), Final Guidance. Define la vía regulatoria que permite a fabricantes de *Software as a Medical Device* (SaMD) especificar de antemano protocolos seguros de reentrenamiento poscomercialización, límites de validación y análisis de impacto. Estándar regulatorio central para el ciclo de vida de IA clínica adaptativa.
