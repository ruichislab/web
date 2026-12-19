# Evaluación de Modelos, Psicometría Estadística y Teoría de Benchmarks

Cuando un modelo nuevo anuncia un "95 por ciento" en una tabla de clasificación famosa, ¿significa realmente que es más inteligente —o simplemente que ya había visto las respuestas en internet antes del examen? Saber medir si una inteligencia artificial de verdad razona, si se equivoca con exceso de confianza o si solo escribe respuestas largas y vistosas es uno de los retos centrales de la IA moderna. Una vez construida esta intuición desde cero, esta lección profundiza en la teoría estadística de la medición de modelos fundacionales: estimadores insesgados de mínima varianza para código ($\text{pass@}k$), modelos psicométricos de rasgo latente (**Bradley-Terry** por máxima verosimilitud y arenas controladas por estilo), reglas de puntuación propias para calibración probabilística (**ECE** y **puntuación de Brier**) y auditorías estadísticas de contaminación.

> **Idea clave:** La puntuación en un benchmark no es una propiedad intrínseca del modelo, sino un estimador estadístico ruidoso cuya validez de constructo depende simultáneamente de ítems libres de contaminación, un agregador insesgado, intervalos de incertidumbre calibrados e inmunidad frente a factores de confusión superficiales como la verbosidad o el formato del prompt.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Antes de entrar en modelos psicométricos, puntuaciones propias y pruebas estadísticas, entendamos por qué evaluar a una inteligencia artificial es sorprendentemente parecido a examinar a un futuro médico o piloto.

Imagina que debes calificar a dos estudiantes de medicina. Uno de ellos encontró en internet el examen exacto del año pasado y memorizó todas las respuestas palabra por palabra; el otro realmente comprende la medicina y además sabe reconocer cuándo debe pedir un análisis adicional antes de diagnosticar. Si les entregas el mismo examen reciclado de opción múltiple, el memorizador saca casi nota perfecta y luce brillante sobre el papel. Sin embargo, al enfrentarse a un paciente real en el hospital, comete errores graves hablando con total seguridad.

Evaluar modelos de IA modernos cae exactamente en las mismas trampas. Como los modelos leen buena parte de internet durante su entrenamiento, pueden absorber sin querer exámenes públicos antiguos (**contaminación de datos**). Además, cuando jueces humanos o automáticos comparan respuestas abiertas, suelen dejarse impresionar por respuestas largas, amables y llenas de viñetas aunque contengan errores sutiles (**sesgo de estilo**). Y por último, muchos modelos expresan con enorme seguridad afirmaciones completamente inventadas (**mala calibración**).

### Cómo Funciona en 3 Pasos Simples

1. **Crear pruebas nuevas y realistas que no estén memorizadas.** En lugar de depender únicamente de cuestionarios públicos antiguos, las evaluaciones serias emplean preguntas privadas ocultas, retos renovados periódicamente o verificadores objetivos —como ejecutar suites reales de pruebas de software— donde memorizar respuestas no funciona.
2. **Comparar modelos a ciegas y controlar los trucos de estilo.** Cuando no existe una única respuesta exacta, los evaluadores leen dos respuestas sin saber qué modelo escribió cada una y eligen la mejor. Luego aplican controles estadísticos para separar la calidad real de trucos superficiales como alargar innecesariamente la respuesta o usar formato llamativo.
3. **Medir tanto el margen de error como la honestidad de la confianza.** Un solo porcentaje sin barra de error no revela si dos puntos de ventaja son una mejora genuina o simple azar. Una buena evaluación incluye intervalos de confianza y revisa la calibración: si un modelo afirma estar seguro en un ochenta por ciento, debería acertar aproximadamente ocho de cada diez veces.

### Ejemplo de la Vida Real

Imagina una empresa de comercio electrónico que desea elegir entre dos modelos de IA para redactar respuestas de soporte sobre facturación y reembolsos. En un tablero público muy conocido, el Modelo A supera al Modelo B por tres puntos.

Antes de firmar un contrato anual, el equipo reúne doscientos casos reales de clientes que nunca se han publicado en internet y organiza una prueba ciega lado a lado. Pronto descubren la trampa: el Modelo A escribe párrafos extensos y corteses que impresionan a primera vista, pero inventa políticas de devolución cuando no está seguro. El Modelo B es un poco más conciso, respeta las reglas de la empresa con mayor precisión y señala claramente los casos ambiguos para que intervenga una persona. Evaluar con datos privados y medir la calibración evitó un error muy costoso.

### Lo Que Acabas de Aprender

- **Un puntaje alto en un examen público puede ocultar memorización:** Si las preguntas ya aparecían en internet durante el entrenamiento, el puntaje mide memoria y no razonamiento genuino.
- **El estilo vistoso puede engañar a los jueces:** Sin comparaciones ciegas ni controles de longitud y formato, las tablas de clasificación premian respuestas largas y adornadas sobre respuestas breves y exactas.
- **Confiar en un modelo exige barras de error y calibración:** Un buen evaluador pregunta no solo cuánto acierta el modelo, sino cuán estable es esa ventaja y si el modelo sabe distinguir cuándo está adivinando.

:::quickcheck ¿Por qué un modelo con 95 por ciento en un examen público puede fallar en las tareas diarias de tu empresa?
Supón que un modelo de IA alcanza 95 por ciento en un cuestionario famoso publicado hace cuatro años en internet, pero al probarlo en documentos internos nuevos de tu equipo comete errores frecuentes. ¿Cuál es la explicación más probable?
:::answer
El modelo probablemente vio esas preguntas públicas —o versiones muy parecidas— dentro de sus datos de entrenamiento, logrando una nota alta por memorización (contaminación de datos) en lugar de verdadera comprensión. Además, los exámenes estáticos de opción múltiple rara vez capturan el contexto ambiguo y las reglas específicas del trabajo real.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La metodología de evaluación en IA atravesó cuatro cambios de paradigma impulsados por la rápida saturación de benchmarks:
1. **Métricas de Solapamiento Superficial y Conjuntos Discriminativos (2002–2020):** Las métricas iniciales medían coincidencia de $n$-gramas frente a referencias (BLEU, ROUGE), mientras GLUE y SuperGLUE agregaban tareas de clasificación. Ambos colapsaron en cuanto los Transformers preentrenados superaron las marcas humanas explotando artefactos estadísticos de los conjuntos de datos.
2. **Conocimiento Amplio y Evaluación Holística Multimétrica (2021–2023):** **MMLU** (Hendrycks et al., 2021) abarcó 57 disciplinas académicas en formato de opción múltiple, mientras **HELM** (Liang et al., 2023) estableció que la precisión aislada resulta insuficiente y exigió reportar simultáneamente calibración, robustez, equidad, eficiencia y toxicidad.
3. **Verificación Basada en Ejecución (2021–2024):** Para erradicar la calificación subjetiva en programación, **HumanEval** (Chen et al., 2021) evaluó funciones sintetizadas frente a pruebas unitarias ocultas mediante el estimador insesgado $\text{pass@}k$, escalado luego a resolución de incidentes reales en repositorios GitHub con **SWE-bench** (Jimenez et al., 2024).
4. **Arenas Ciegas de Preferencia Humana y Benchmarks Dinámicos (2023–presente):** Al comprobar que la opción múltiple estática no refleja la utilidad conversacional real, **Chatbot Arena** (Chiang et al., 2024) recopiló millones de duelos humanos ciegos agregados con el modelo de Bradley-Terry, mientras **GPQA** (Rein et al., 2024) y **LiveBench** combatieron la contaminación mediante preguntas de posgrado a prueba de búsqueda web e ítems renovados continuamente.

Formalmente, sea $\mathcal{M} = \{m_1, \dots, m_M\}$ un conjunto de modelos candidatos evaluados sobre una distribución de tareas $\mathcal{D}$ con ítems $x \sim \mathcal{D}$, política de muestreo estocástica $\pi_m(y \mid x)$ y funcional de calificación $g(x, y) \in [0, 1]$ (u oráculo de preferencia por pares $O(x, y_A, y_B) \in \{0, 1\}$). El problema de evaluación consiste en construir un estimador $\hat{\theta}_m$ de la capacidad real fuera de distribución $\theta_m = \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_m}[g(x, y)]$ acompañado de un intervalo de confianza válido $(1 - \alpha)$, minimizando sesgos de muestreo finito, sesgos de jueces y contaminación de entrenamiento.

---

## 2. Fundamentos Matemáticos y Formalismo

### Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $n, c, k$ | $\mathbb{N}^3$ ($k \le n, c \le n$) | Muestras totales generadas, muestras exitosas y presupuesto por problema |
| $\text{pass@}k$ | $[0, 1]$ | Probabilidad de que al menos una de $k$ muestras independientes supere las pruebas |
| $\xi \in \mathbb{R}^M$ | $\mathbb{R}^M$ | Vector latente de habilidad Bradley-Terry para $M$ modelos |
| $R_i$ | $\mathbb{R}$ | Puntuación en escala Elo del modelo $i$ ($R_i = \frac{400}{\ln 10} \xi_i + R_0$) |
| $P(i \succ j)$ | $(0, 1)$ | Probabilidad de que el modelo $i$ venza al modelo $j$ en un duelo ciego |
| $z_t$ | $\mathbb{R}^p$ | Vector de diferencias de covariables estilísticas (longitud, encabezados, listas) |
| $\hat{p}_i, y_i$ | $[0, 1], \{0, 1\}$ | Confianza probabilística predicha y etiqueta binaria de acierto |
| $I_b$ | Subconjunto de $\{1, \dots, N\}$ | Índices asignados al intervalo de confianza $b \in \{1, \dots, B\}$ |
| $\operatorname{ECE}$ | $[0, 1]$ | Error de Calibración Esperado (*Expected Calibration Error*) |
| $\Delta_{\text{order}}$ | $\mathbb{R}$ | Brecha de log-verosimilitud entre el orden canónico y permutaciones aleatorias |

### 2.1 Estimador Insesgado $\text{pass@}k$ para Generación Estocástica

Al evaluar síntesis de código o matemáticas con muestreo estocástico ($\tau > 0$), la métrica natural es la probabilidad de que al menos una de $k$ soluciones independientes resuelva el problema. Si la probabilidad real de éxito por muestra en el problema $x$ es $p \in [0, 1]$, entonces $\text{pass@}k(x) = 1 - (1 - p)^k$.

El estimador ingenuo genera $n$ muestras, observa $c$ aciertos, calcula $\hat{p} = c/n$ y sustituye $1 - (1 - \hat{p})^k$. Al ser $f(p) = 1 - (1 - p)^k$ estrictamente cóncava para $k \ge 2$, la desigualdad de Jensen garantiza $\mathbb{E}[1 - (1 - \hat{p})^k] < 1 - (1 - p)^k$: el estimador por sustitución sufre un **sesgo sistemático a la baja** y elevada varianza.

> **Teorema:** **Estimador Insesgado de Mínima Varianza de $\text{pass@}k$ (Chen et al., 2021).** Extraiga $n \ge k$ muestras independientes de $\pi_m(\cdot \mid x)$ y sea $c \in \{0, \dots, n\}$ el número de soluciones correctas. El estimador:
> $$
> \widehat{\text{pass@}k}(n, c) = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} = 1 - \prod_{j=0}^{k-1} \left(1 - \frac{c}{n - j}\right)
> $$
> (definido como $1$ siempre que $n - c < k$) es un estimador **insesgado** de $1 - (1 - p)^k$ con varianza estrictamente menor que tomar una sola muestra de tamaño $k$.

**Demostración:** Condicionado a $c$, elegir $k$ muestras uniformemente sin reemplazo entre las $n$ muestras i.i.d. produce un subconjunto idénticamente distribuido a $k$ muestras nuevas independientes. La indicadora $Z$ de que las $k$ muestras elegidas fallen tiene esperanza condicional $\mathbb{E}[Z \mid c] = \frac{\binom{n-c}{k}}{\binom{n}{k}}$. Por la ley de esperanza iterada, $\mathbb{E}\!\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right] = 1 - \mathbb{E}[Z] = 1 - (1 - p)^k$. Además, por el teorema de Rao-Blackwell, condicionar sobre el estadístico suficiente y completo $c$ minimiza la varianza de forma óptima. $\blacksquare$

### 2.2 Modelo de Habilidad Bradley-Terry y Arenas Controladas por Estilo

Las actualizaciones Elo secuenciales dependen del orden de llegada de los duelos y presentan alta varianza. Las arenas modernas (Chiang et al., 2024) ajustan en su lugar el modelo estático de **Bradley-Terry (BT)** por máxima verosimilitud sobre $T$ comparaciones observadas $\{(i_t, j_t, y_t)\}_{t=1}^T$, donde $y_t = 1$ si el modelo $i_t$ vence a $j_t$ y $0$ en caso contrario.

> **Definición:** **Modelo de Preferencia de Bradley-Terry (Bradley & Terry, 1952).** Asignando a cada modelo $i \in \{1, \dots, M\}$ una habilidad logarítmica latente $\xi_i \in \mathbb{R}$, la probabilidad de victoria por pares es logística en la diferencia de habilidades:
> $$
> P(i \succ j) = \sigma(\xi_i - \xi_j) = \frac{1}{1 + \exp\!\left(-(\xi_i - \xi_j)\right)}.
> $$
> La conversión a escala Elo estándar de 400 puntos emplea $R_i = \frac{400}{\ln 10} \xi_i + R_0 \approx 173.718\,\xi_i + R_0$, de modo que una ventaja de $400$ puntos Elo equivale a una razón de victoria $10:1$ ($P = 10/11 \approx 90.9\%$).

Maximizar la log-verosimilitud sobre $T$ duelos minimiza una entropía cruzada **estrictamente convexa** (anclando $\xi_1 = 0$ o $\sum_i \xi_i = 0$):

$$
\mathcal{L}_{\text{BT}}(\xi) = -\sum_{t=1}^{T} \left[ y_t \log \sigma(\xi_{i_t} - \xi_{j_t}) + (1 - y_t) \log \sigma(\xi_{j_t} - \xi_{i_t}) \right].
$$

Dado que los evaluadores humanos muestran sesgos estilísticos pronunciados (prefiriendo respuestas largas y profusamente formateadas en Markdown), el modelo **Bradley-Terry Controlado por Estilo** incorpora covariables de estilo estandarizadas $z_t \in \mathbb{R}^p$:

$$
P(i_t \succ j_t \mid z_t) = \sigma\!\left(\xi_{i_t} - \xi_{j_t} + \beta^\top z_t\right).
$$

Estimar conjuntamente $(\hat{\xi}, \hat{\beta})$ separa la calidad intrínseca de razonamiento $\hat{\xi}$ de la ganancia cosmética por verbosidad $\hat{\beta}^\top z_t$. Los intervalos de confianza se obtienen mediante *bootstrap* no paramétrico sobre los $T$ duelos o invirtiendo la matriz de información de Fisher $\mathcal{I}(\hat{\xi})^{-1}$.

### 2.3 Calibración Probabilística: ECE y Reglas de Puntuación Propias

Un modelo está **perfectamente calibrado** cuando su confianza declarada coincide con su tasa empírica de acierto: $P(Y = 1 \mid \hat{P} = p) = p$ para todo $p \in [0, 1]$. Particionando $N$ ítems en $B$ intervalos disjuntos $I_b = \left(\frac{b-1}{B}, \frac{b}{B}\right]$:

$$
\operatorname{ECE} = \sum_{b=1}^{B} \frac{|I_b|}{N} \left| \operatorname{acc}(I_b) - \operatorname{conf}(I_b) \right|,
$$

donde $\operatorname{acc}(I_b) = \frac{1}{|I_b|}\sum_{i \in I_b} y_i$ y $\operatorname{conf}(I_b) = \frac{1}{|I_b|}\sum_{i \in I_b} \hat{p}_i$. Complementariamente, la **Puntuación de Brier** es una regla de puntuación estrictamente propia que admite la descomposición exacta de **Murphy**:

$$
\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2 = \underbrace{\sum_{b=1}^{B} \frac{|I_b|}{N}\left(\operatorname{conf}(I_b) - \operatorname{acc}(I_b)\right)^2}_{\text{Fiabilidad (Error de Calibración)}} - \underbrace{\sum_{b=1}^{B} \frac{|I_b|}{N}\left(\operatorname{acc}(I_b) - \bar{y}\right)^2}_{\text{Resolución}} + \underbrace{\bar{y}(1 - \bar{y})}_{\text{Incertidumbre}}.
$$

Aunque el posentrenamiento por RLHF suele elevar la precisión (mayor resolución), colapsa la entropía de los logits empujando $\hat{p}_i \to 0.99$ incluso en respuestas erróneas, disparando tanto el ECE como el término de fiabilidad de Brier (Kadavath et al., 2022).

### 2.4 Auditoría Estadística de Contaminación y Pruebas Pareadas

1. **Prueba de Intercambiabilidad para Contaminación (Oren et al., 2024):** Bajo un modelo no contaminado, una partición de prueba no ordenada $X = (x_1, \dots, x_m)$ es intercambiable: el modelo debería asignar igual log-verosimilitud promedio al orden canónico publicado $X_{\text{canon}}$ que a permutaciones aleatorias $X_\pi$. Observar una ventaja sistemática $\Delta_{\text{order}} = \log P_\theta(X_{\text{canon}}) - \frac{1}{K}\sum_{r=1}^K \log P_\theta(X_{\pi_r}) > 0$ provee un $p$-valor exacto de memorización literal.
2. **Reducción de Varianza por Emparejamiento (Miller, 2024):** Al comparar dos modelos $A$ y $B$ sobre exactamente las mismas $N$ preguntas, tratar sus precisiones como independientes sobreestima severamente el error estándar. Definiendo $d_i = g(x_i, y_i^A) - g(x_i, y_i^B) \in \{-1, 0, +1\}$, el error estándar pareado exacto es:
   $$
   \operatorname{SE}_{\text{pareado}}(\bar{d}) = \sqrt{\frac{1}{N(N-1)} \sum_{i=1}^{N} (d_i - \bar{d})^2},
   $$
   reduciendo habitualmente el tamaño de muestra $N$ requerido entre $3\times$ y $5\times$ a igual potencia estadística cuando ambos modelos correlacionan sobre ítems difíciles.

### 2.5 Complejidad Asintótica Exacta

- **$\text{pass@}k$ Numéricamente Estable:** Evaluar el producto $\prod_{j=0}^{k-1}(1 - \frac{c}{n-j})$ cuesta tiempo $O(k)$ y memoria $O(1)$ sin desbordamiento de factoriales.
- **MLE de Bradley-Terry:** Cada iteración de Newton-Raphson ensambla el Hessiano $M \times M$ en $O(T + M^2)$ y resuelve el sistema lineal en $O(M^3)$; para arenas típicas ($M \le 500, T \approx 10^6$), converge en $< 10$ iteraciones ($< 0.5\text{ s}$).
- **Emparejamiento Adaptativo en Torneos:** Ordenar $M$ modelos con precisión $\varepsilon$ mediante todos los pares cuesta $O(M^2 / \varepsilon^2)$ duelos, mientras el emparejamiento activo por ganancia de información alcanza $O((M \log M) / \varepsilon^2)$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Las plataformas empresariales de evaluación integran tres capas críticas: (1) **Ejecución Hermética en Sandbox** (microVMs como Firecracker o contenedores gVisor sin salida a red) para pruebas deterministas de código y agentes; (2) **Pipelines de Jueces Automatizados sin Sesgo** con intercambio bidireccional de posiciones ($(A, B)$ y $(B, A)$) y regresión Bradley-Terry controlada por longitud; y (3) **Motores de Reporte Estadístico** que calculan intervalos pareados, diagramas de fiabilidad ECE y alertas de contaminación en cada checkpoint.

A continuación se presenta una implementación de referencia en NumPy que abarca `pass@k` insesgado, ajuste MLE de Bradley-Terry con covariables estilísticas mediante Newton-Raphson y métricas ECE/Brier.

```python
from __future__ import annotations
from typing import Dict, Optional, Tuple
import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Estimador insesgado de mínima varianza de pass@k (Chen et al., 2021).
    Usa producto estable para evitar desbordamiento combinatorio con n grande.
    """
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"Parámetros inválidos: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    denom = np.arange(n - c + 1, n + 1, dtype=np.float64)                 # (c,)
    return float(1.0 - np.prod(1.0 - k / denom))


def fit_bradley_terry_mle(
    model_a: np.ndarray,           # Forma: (T,), índices enteros en [0, M-1]
    model_b: np.ndarray,           # Forma: (T,), índices enteros en [0, M-1]
    outcomes: np.ndarray,          # Forma: (T,), float en {0.0, 0.5, 1.0} (1 = gana A)
    num_models: int,
    style_diffs: Optional[np.ndarray] = None,  # Forma: (T, P), covariables de estilo
    l2_reg: float = 1e-4,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Ajusta el modelo Bradley-Terry (opcionalmente controlado por estilo) vía Newton-Raphson.
    Ancla el modelo 0 en xi_0 = 0 para identificabilidad y centra Elo en 1000.

    Retorna:
        elo_ratings: Forma (M,), puntuaciones Elo centradas.
        beta_style:  Forma (P,) o None, pesos estimados de sesgos de estilo.
        se_elo:      Forma (M,), errores estándar asintóticos vía inversa de Fisher.
    """
    T = outcomes.shape[0]
    P = 0 if style_diffs is None else style_diffs.shape[1]
    X = np.zeros((T, (num_models - 1) + P), dtype=np.float64)            # (T, M-1+P)
    idx_t = np.arange(T)

    mask_a = model_a > 0
    mask_b = model_b > 0
    X[idx_t[mask_a], model_a[mask_a] - 1] += 1.0
    X[idx_t[mask_b], model_b[mask_b] - 1] -= 1.0
    if style_diffs is not None:
        X[:, num_models - 1 :] = style_diffs                              # (T, P)

    dim = X.shape[1]
    params = np.zeros(dim, dtype=np.float64)                              # (M-1+P,)

    for _ in range(max_iter):
        logits = np.clip(X @ params, -30.0, 30.0)                         # (T,)
        probs = 1.0 / (1.0 + np.exp(-logits))                             # (T,)
        grad = X.T @ (probs - outcomes) + l2_reg * params                 # (dim,)
        weights = probs * (1.0 - probs)                                   # (T,)
        hess = (X.T * weights) @ X + l2_reg * np.eye(dim)                 # (dim, dim)

        step = np.linalg.solve(hess, grad)                                # (dim,)
        params -= step
        if np.linalg.norm(step, ord=np.inf) < tol:
            break

    cov = np.linalg.inv(hess)                                             # (dim, dim)
    xi = np.zeros(num_models, dtype=np.float64)
    xi[1:] = params[: num_models - 1]
    xi -= xi.mean()

    scale = 400.0 / np.log(10.0)
    elo_ratings = 1000.0 + scale * xi                                     # (M,)

    se_xi = np.zeros(num_models, dtype=np.float64)
    se_xi[1:] = np.sqrt(np.maximum(np.diag(cov)[: num_models - 1], 0.0))
    se_elo = scale * se_xi                                                # (M,)
    beta_style = None if P == 0 else params[num_models - 1 :]
    return elo_ratings, beta_style, se_elo


def calibration_metrics(
    confidences: np.ndarray,       # Forma: (N,), probabilidades predichas en [0, 1]
    correctness: np.ndarray,       # Forma: (N,), etiquetas binarias en {0, 1}
    num_bins: int = 15,
) -> Dict[str, float]:
    """Calcula el Error de Calibración Esperado (ECE) y la Puntuación de Brier."""
    N = confidences.shape[0]
    assert correctness.shape == (N,)
    brier = float(np.mean((confidences - correctness) ** 2))

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for b in range(num_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        in_bin = (confidences >= lo) & (confidences <= hi if b == num_bins - 1 else confidences < hi)
        count = int(np.sum(in_bin))
        if count > 0:
            acc = float(np.mean(correctness[in_bin]))
            conf = float(np.mean(confidences[in_bin]))
            ece += (count / N) * abs(acc - conf)

    return {"ece": ece, "brier": brier, "accuracy": float(np.mean(correctness))}
```

### Consideraciones de Ingeniería en Producción

- **Mitigación de Sesgos en LLM-como-Juez:** Zheng et al. (2023) documentaron tres distorsiones sistemáticas cuando un LLM evalúa a otro: **sesgo posicional** (favorecer la primera respuesta mostrada), **sesgo de verbosidad** (premiar respuestas extensas aunque vacías) y **sesgo de autopreferencia** (favorecer salidas de su misma familia). En producción se exige evaluación bidireccional intercambiada (declarando victoria solo si $A$ vence a $B$ en ambos órdenes), rúbricas explícitas y auditoría periódica con evaluadores humanos ciegos.
- **Errores Estándar Agrupados (*Clustered SEs*):** Cuando varias preguntas comparten un mismo pasaje de lectura o repositorio de código (como incidentes de un mismo proyecto en SWE-bench), los aciertos están correlacionados; ignorarlo subestima los intervalos de confianza, por lo que los evaluadores rigurosos calculan errores estándar agrupados a nivel de pasaje o repositorio (Miller, 2024).

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

### Taxonomía de Paradigmas Modernos de Evaluación de IA

| Familia de Benchmark | Ejemplos Canónicos | Mecanismo de Verificación | Riesgo de Contaminación | Margen Discriminativo | Punto Ciego Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Opción Múltiple Estática | MMLU, MMLU-Pro, ARC | Coincidencia exacta de opción | Alto (web pública) | Saturando ($> 90\%$ en MMLU) | Memorización y sensibilidad al prompt |
| Razonamiento de Posgrado | GPQA Diamond, AIME, FrontierMath | Exactitud numérica/simbólica | Bajo–Moderado (restringido) | Alto | Cobertura estrecha (STEM/matemáticas) |
| Código con Ejecución | HumanEval, LiveCodeBench, SWE-bench | Pruebas unitarias en sandbox ($\text{pass@}k$) | Bajo (continuo / privado) | Alto (repositorios reales) | Pruebas inestables, sobreajuste a suite |
| Arena Humana Ciega | Chatbot Arena (LMSYS) | MLE Bradley-Terry masivo | Muy Bajo (prompts vivos) | Alto en chat general | Sesgo de estilo/longitud, jueces no expertos |
| Juez LLM Automatizado | MT-Bench, AlpacaEval 2.0 (LC) | Juez frontera + control longitud | Moderado | Moderado | Fallos del juez en lógica/matemática dura |
| Suites Holísticas Multimétricas | HELM (Liang et al., 2023) | Precisión + ECE + Equidad + Costo | Moderado | Perfil integral | Alto costo de cómputo por modelo |

> **Modo de fallo:** **Contaminación Silenciosa e Ilusión de Generalización.** Los corpus de preentrenamiento de más de 15 billones de tokens absorben inevitablemente repositorios públicos de benchmarks y soluciones parafraseadas. Un modelo puede superar el $85\%$ en un benchmark contaminado y desplomarse entre 15 y 65 puntos porcentuales ante reformulaciones isomórficas triviales donde solo cambian los valores numéricos o se agrega una cláusula irrelevante (GSM-Symbolic, Mirzadeh et al., 2024).

> **Modo de fallo:** **Ley de Goodhart y Manipulación de Tablas de Clasificación.** *"Cuando una métrica se convierte en objetivo, deja de ser una buena métrica."* Optimizar modelos de recompensa o mezclas SFT específicamente para ganar en arenas públicas produce modelos que dominan el estilo superficial (exceso de listas Markdown, tono adulador) mientras retroceden en fiabilidad empresarial y uso preciso de herramientas.

> **Modo de fallo:** **Colapso de Calibración Tras Posentrenamiento.** Los modelos base entrenados solo con entropía cruzada (regla de puntuación estrictamente propia) exhiben un ECE notablemente bajo ($\approx 0.02\text{--}0.05$). Tras RLHF/DPO, las distribuciones de probabilidad se agudizan drásticamente, multiplicando el ECE por $3\times\text{--}5\times$ y produciendo confianzas superiores al $95\%$ sobre citas fabricadas o errores aritméticos.

### Fronteras Abiertas de Investigación

1. **Evaluación Adaptativa por Teoría de Respuesta al Ítem (IRT):** Modelar dificultad $b_j$ y discriminación $a_j$ de cada pregunta mediante IRT logística de dos parámetros $P(y_{ij} = 1) = \sigma(a_j(\theta_i - b_j))$ para estimar la habilidad de un modelo con $10\times$ menos consultas.
2. **Benchmarks Procedimentales y Dinámicos:** Generar programáticamente instancias matemáticas, algorítmicas y agénticas inéditas posteriores a la fecha de corte de cada modelo (GSM-Symbolic, LiveCodeBench, LiveBench) para bloquear estructuralmente la memorización estática.
3. **Verificación Agéntica de Trayectorias Completas:** Evaluar agentes de uso de computador, descubrimiento científico e ingeniería de software dentro de entornos virtuales con estado (OSWorld, WebArena, SWE-bench Verified) mediante aserciones deterministas sobre el estado final del entorno.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Estimación Insesgada $\text{pass@}k$ frente al Estimador Ingenuo
En un problema algorítmico difícil, un modelo genera $n = 20$ soluciones independientes, de las cuales $c = 4$ aprueban todas las pruebas unitarias ocultas.
1. Calcule los estimadores insesgados exactos $\widehat{\text{pass@}1}$ y $\widehat{\text{pass@}5}$.
2. Calcule el estimador ingenuo $\tilde{p}_5 = 1 - (1 - c/n)^5$ y cuantifique su sesgo absoluto y relativo respecto a $\widehat{\text{pass@}5}$.
:::solution
1. **Estimadores insesgados $\widehat{\text{pass@}1}$ y $\widehat{\text{pass@}5}$:**
- Para $k = 1$:
$$
\widehat{\text{pass@}1} = 1 - \frac{\binom{16}{1}}{\binom{20}{1}} = 1 - \frac{16}{20} = 0.2000.
$$
- Para $k = 5$: aplicando la forma de producto $\widehat{\text{pass@}5} = 1 - \prod_{j=0}^{4}\left(1 - \frac{4}{20 - j}\right) = 1 - \frac{16 \times 15 \times 14 \times 13 \times 12}{20 \times 19 \times 18 \times 17 \times 16}$:
$$
\frac{15 \times 14 \times 13 \times 12}{20 \times 19 \times 18 \times 17} = \frac{32{,}760}{116{,}280} \approx 0.281734.
$$
Por tanto:
$$
\widehat{\text{pass@}5} = 1 - 0.281734 = 0.7183 \quad (71.83\%).
$$
2. **Estimador ingenuo:** Con $\hat{p} = 4/20 = 0.20$:
$$
\tilde{p}_5 = 1 - (1 - 0.20)^5 = 1 - (0.80)^5 = 1 - 0.32768 = 0.6723 \quad (67.23\%).
$$
El estimador por sustitución subestima $\widehat{\text{pass@}5}$ en $-4.60$ puntos porcentuales (sesgo relativo del $-6.4\%$), porque el muestreo implícito *con* reemplazo en $(1 - c/n)^k$ permite volver a extraer la misma muestra fallida, mientras el estimador insesgado muestrea *sin* reemplazo entre los $n$ resultados observados.
:::

:::exercise Probabilidad de Victoria Bradley-Terry y Potencia Estadística en una Arena
En una arena de preferencia ciega, el Modelo A tiene una puntuación Elo $R_A = 1{,}320$ y el Modelo B tiene $R_B = 1{,}240$.
1. Calcule la probabilidad exacta de victoria $p = P(A \succ B)$ según el modelo de Bradley-Terry.
2. Asumiendo ausencia de empates, aproxime el número mínimo de duelos independientes $T$ necesarios para rechazar $H_0 : p = 0.50$ a nivel bilateral $\alpha = 0.05$ ($z_{0.975} = 1.96$) con una potencia del $80\%$ ($z_{0.80} = 0.842$).
:::solution
1. **Probabilidad de victoria:** Con brecha $\Delta R = R_A - R_B = 80$:
$$
P(A \succ B) = \frac{1}{1 + 10^{-80 / 400}} = \frac{1}{1 + 10^{-0.2}} \approx \frac{1}{1 + 0.63096} \approx 0.6131.
$$
2. **Tamaño de muestra para potencia del $80\%$:** Bajo aproximación normal para contrastar $p_0 = 0.50$ contra $p_1 = 0.6131$:
$$
T \ge \left(\frac{z_{1-\alpha/2}\sqrt{p_0(1-p_0)} + z_{1-\beta}\sqrt{p_1(1-p_1)}}{p_1 - p_0}\right)^2.
$$
Evaluando cada término:
- $\sqrt{p_0(1-p_0)} = 0.5000 \implies 1.96 \times 0.5000 = 0.9800$
- $\sqrt{p_1(1-p_1)} = \sqrt{0.6131 \times 0.3869} \approx 0.4870 \implies 0.842 \times 0.4870 \approx 0.4101$
- Tamaño de efecto $p_1 - p_0 = 0.1131$

Sustituyendo:
$$
T \ge \left(\frac{0.9800 + 0.4101}{0.1131}\right)^2 = (12.29)^2 \approx 151.1 \implies T = 152 \text{ duelos.}
$$
Si la brecha se estrecha a $\Delta R = 20$ puntos Elo ($p_1 \approx 0.5288$), el tamaño de efecto cae $\approx 4\times$, multiplicando por $16\times$ los duelos necesarios hasta $T \approx 2{,}370$.
:::

:::exercise Paradoja entre Precisión y Calibración tras el Posentrenamiento
Considere dos modelos evaluados sobre $N = 1{,}000$ preguntas binarias agrupadas en dos intervalos de confianza:
- **Modelo Base:** Declara confianza $0.60$ en $500$ ítems (acierto empírico $60\%$) y confianza $0.80$ en $500$ ítems (acierto empírico $80\%$).
- **Modelo RLHF:** Declara confianza $0.98$ en los $1{,}000$ ítems, logrando una precisión global superior del $75\%$.

Calcule Precisión, ECE y Puntuación de Brier para ambos modelos e interprete el compromiso.
:::solution
1. **Modelo Base:**
- **Precisión Global:** $0.5(0.60) + 0.5(0.80) = 0.700$ ($70\%$).
- **ECE:** Ambos intervalos cumplen $\operatorname{acc}(I_b) = \operatorname{conf}(I_b)$, por lo que $\operatorname{ECE}_{\text{base}} = 0.000$.
- **Puntuación de Brier:**
  - Intervalo 1 ($\hat{p} = 0.60$, $60\%$ aciertos): $0.60(0.60 - 1)^2 + 0.40(0.60)^2 = 0.096 + 0.144 = 0.240$.
  - Intervalo 2 ($\hat{p} = 0.80$, $80\%$ aciertos): $0.80(0.80 - 1)^2 + 0.20(0.80)^2 = 0.032 + 0.128 = 0.160$.
  - Global: $\operatorname{Brier}_{\text{base}} = 0.5(0.240) + 0.5(0.160) = 0.200$.

2. **Modelo RLHF:**
- **Precisión Global:** $0.750$ ($75\%$, $+5$ puntos superior).
- **ECE:** Un único intervalo activo con $\operatorname{conf} = 0.98$ y $\operatorname{acc} = 0.75$:
  $\operatorname{ECE}_{\text{RLHF}} = |0.75 - 0.98| = 0.230$.
- **Puntuación de Brier:** $75\%$ con $(0.98 - 1)^2 = 0.0004$ y $25\%$ con $(0.98 - 0)^2 = 0.9604$:
  $\operatorname{Brier}_{\text{RLHF}} = 0.75(0.0004) + 0.25(0.9604) = 0.0003 + 0.2401 = 0.2404$.

**Interpretación:** Aunque el modelo RLHF eleva la precisión del $70\%$ al $75\%$, su severo exceso de confianza dispara el ECE de $0.00$ a $0.23$ y empeora la puntuación de Brier de $0.200$ a $0.2404$. En flujos clínicos o financieros de alto riesgo que dependen de abstención selectiva (derivar a humanos consultas de baja confianza), el modelo base calibrado resulta estrictamente más seguro hasta restaurar la calibración mediante escalado de temperatura post-hoc.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Brier, G. W. (1950).** *Verification of Forecasts Expressed in Terms of Probability.* Monthly Weather Review, 78(1), 1–3. Introduce la puntuación de Brier como regla de puntuación estrictamente propia para pronósticos probabilísticos, estableciendo la base matemática para verificar si las confianzas reportadas coinciden con las frecuencias reales.
2. **Bradley, R. A., & Terry, M. E. (1952).** *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons.* Biometrika, 39(3/4), 324–345. Formula el modelo probabilístico de habilidad latente por comparaciones pareadas que sustenta las arenas modernas de preferencia humana y la estimación por máxima verosimilitud de puntuaciones Elo.
3. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70, pp. 1321–1330. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599). Demuestra el sobreajuste sistemático de confianza en redes profundas modernas, populariza el Error Esperado de Calibración (ECE) e introduce el escalado por temperatura posterior al entrenamiento.
4. **Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021).** *Measuring Massive Multitask Language Understanding.* International Conference on Learning Representations (ICLR). [arXiv:2009.03300](https://arxiv.org/abs/2009.03300). Presenta MMLU a lo largo de 57 disciplinas académicas y profesionales, convirtiéndose en el estándar histórico de conocimiento amplio y motivando evaluaciones sucesoras más resistentes a la saturación.

### Sistemas Modernos, Escalamiento e Investigación en Seguridad

5. **Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., ... & Zaremba, W. (2021).** *Evaluating Large Language Models Trained on Code.* OpenAI Technical Report. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374). Deriva el estimador hipergeométrico insesgado pass@k y consagra la evaluación basada en ejecución determinista para modelos generativos estocásticos.
6. **Liang, P., Bommasani, R., Lee, T., Tsipras, D., Soylu, D., Yasunaga, M., ... & Koreeda, Y. (2023).** *Holistic Evaluation of Language Models.* Transactions on Machine Learning Research (TMLR). [arXiv:2211.09110](https://arxiv.org/abs/2211.09110). Formaliza la evaluación holística multimétrica mediante HELM, demostrando que reportar exactitud de manera aislada oculta compromisos críticos en calibración, robustez, equidad, eficiencia y toxicidad.
7. **Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023).** *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* Advances in Neural Information Processing Systems (NeurIPS), 36. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685). Cuantifica el acuerdo entre jueces LLM y evaluadores humanos y documenta sesgos sistemáticos de posición, verbosidad y autofavoritismo que deben mitigarse en evaluación automatizada.
8. **Chiang, W.-L., Zheng, L., Sheng, Y., Angelopoulos, A. N., Li, T., Li, D., Zhang, H., Zhu, B., Jordan, M., Gonzalez, J. E., & Stoica, I. (2024).** *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference.* Proceedings of the 41st International Conference on Machine Learning (ICML). [arXiv:2403.04132](https://arxiv.org/abs/2403.04132). Escala los duelos humanos ciegos a millones de comparaciones mediante estimación Bradley-Terry, intervalos de confianza *bootstrap* y covariables de control de estilo.
9. **Oren, Y., Meister, N., Chatterji, N., Ladhak, F., & Hashimoto, T. B. (2024).** *Proving Test Set Contamination in Black-Box Language Models.* International Conference on Learning Representations (ICLR). Desarrolla pruebas estadísticas de permutación sobre benchmarks intercambiables con control formal de falsos positivos para auditar contaminación en modelos de caja negra.
10. **Kadavath, S., Conerly, T., Askell, A., Henighan, T., Drain, D., Perez, E., ... & Kaplan, J. (2022).** *Language Models (Mostly) Know What They Know.* Anthropic Technical Report. Examina la calibración verbalizada y por probabilidades logarítmicas en LLMs de frontera, mostrando cómo el preentrenamiento calibra bien mientras el posentrenamiento RLHF suele deformar la confianza.

### Libros de Texto, Benchmarks y Referencias de Ingeniería

11. **Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024).** *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* International Conference on Learning Representations (ICLR). [arXiv:2310.06770](https://arxiv.org/abs/2310.06770). Ejemplifica la evaluación realista verificada por ejecución sobre incidencias reales de ingeniería de software donde el emparejamiento de texto falla por completo.
12. **Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J., & Bowman, S. R. (2024).** *GPQA: A Graduate-Level Google-Proof Q&A Benchmark.* Conference on Language Modeling (COLM). Construye preguntas científicas de nivel doctoral resistentes a búsquedas rápidas en la web, combatiendo la saturación de benchmarks y sirviendo de banco de pruebas para supervisión escalable.
13. **Miller, E. (2024).** *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations.* Anthropic Technical Note. Guía práctica de ingeniería estadística sobre errores estándar agrupados, pruebas pareadas y análisis de potencia para evitar optimizar sobre ruido en suites pequeñas.

