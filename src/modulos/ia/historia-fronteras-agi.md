# Historia de la Inteligencia Artificial y el Camino hacia la AGI

La trayectoria de setenta años de la inteligencia artificial no constituye un avance lineal de ingeniería, sino una oscilación entre teorías matemáticas rivales de la cognición: deducción simbólica explícita, aproximación estadística conexionista e inferencia inductiva universal. Aunque los modelos fundacionales contemporáneos alcanzan fluidez sobrehumana en lenguaje, código y matemática formal mediante preentrenamiento masivo y búsqueda en tiempo de inferencia, exponen al mismo tiempo fisuras conceptuales profundas sobre qué define a una inteligencia *general*. Evaluar con rigor la frontera hacia la Inteligencia Artificial General (AGI) exige anclar los paradigmas históricos en la teoría algorítmica de la información: complejidad de Kolmogorov, inducción de Solomonoff, optimalidad de AIXI de Hutter y la formalización de Chollet de la eficiencia en la adquisición de habilidades.

> **Idea clave:** La escala por sí sola optimiza el desempeño cristalizado dentro del soporte de la distribución de entrenamiento, mientras que la inteligencia general se caracteriza matemáticamente por la compresión eficiente en muestras y la síntesis de programas fuera de distribución. La inducción de Solomonoff y AIXI demuestran que la inteligencia general óptima existe como límite matemático ideal, pero su estricta incomputabilidad obliga a todo agente físico a navegar compromisos fundamentales entre sesgo a priori, cómputo de búsqueda y abstracción del modelo de mundo.

---

## 1. Contexto Histórico y Formulación del Problema

Los cimientos formales de la inteligencia mecánica precedieron a los computadores electrónicos. El artículo de Alan Turing de 1936 sobre números computables estableció la máquina universal de Turing como sustrato matemático de la computación general, y su ensayo de 1950 *"Computing Machinery and Intelligence"* reemplazó la pregunta metafísica "¿pueden pensar las máquinas?" por una prueba operacional —el Juego de la Imitación— anticipando tanto el razonamiento simbólico como "máquinas infantiles" entrenadas por refuerzo.

La disciplina cristalizó en el Proyecto de Investigación de Verano de Dartmouth en 1956, organizado por John McCarthy, Marvin Minsky, Nathaniel Rochester y Claude Shannon. Durante las siete décadas posteriores, la IA atravesó cinco regímenes metodológicos diferenciados:

1. **IA Simbólica Clásica (GOFAI, 1956–1973):** Articulada por la *Hipótesis del Sistema Físico de Símbolos* de Newell y Simon (1976), según la cual un sistema físico de símbolos posee los medios necesarios y suficientes para la acción inteligente general. Los éxitos iniciales en demostración de teoremas (*Logic Theorist*) y búsqueda heurística (*General Problem Solver*) chocaron contra la explosión combinatoria y la fragilidad de reglas manuales. El análisis de perceptrones de una capa de Minsky y Papert (1969) y el Informe Lighthill (1973) desencadenaron el **Primer Invierno de la IA**.
2. **Ingeniería del Conocimiento y Sistemas Expertos (1980–1987):** Los sistemas de reglas de producción específicos de dominio (como MYCIN y R1/XCON) lograron despliegues comerciales codificando heurísticas expertas. Sin embargo, mantener la consistencia de decenas de miles de reglas resultó económicamente inviable —el *cuello de botella de adquisición de conocimiento*— precipitando el colapso del mercado de máquinas LISP y el **Segundo Invierno de la IA**.
3. **Aprendizaje Estadístico y Renacimiento Conexionista (1986–2011):** La popularización de la retropropagación (Rumelhart, Hinton y Williams, 1986), las redes convolucionales (LeCun et al., 1989), las máquinas de soporte vectorial y los modelos gráficos probabilísticos desplazaron la IA desde la lógica determinista hacia la minimización empírica del riesgo con datos ruidosos.
4. **El Paradigma del Aprendizaje Profundo y la Escala (2012–2023):** Las redes profundas aceleradas por GPU (AlexNet, 2012), el aprendizaje por refuerzo profundo (AlphaGo, 2016) y la arquitectura Transformer (Vaswani et al., 2017) validaron empíricamente la *Amarga Lección* (*The Bitter Lesson*) de Richard Sutton (2019): los métodos generales que aprovechan el cómputo escalable (búsqueda y aprendizaje) superan sistemáticamente a las heurísticas humanas diseñadas a mano en horizontes largos. Las leyes de escala de Chinchilla (Hoffmann et al., 2022) formalizaron la previsibilidad mediante leyes de potencia de la pérdida de preentrenamiento respecto al cómputo.
5. **Modelos de Razonamiento y Cómputo en Tiempo de Inferencia (2024–Presente):** Conforme los corpus públicos de texto se acercan a la saturación, las ganancias de frontera provienen crecientemente del aprendizaje por refuerzo en dominios verificables (matemáticas, pruebas formales, ejecución de software) y la búsqueda adaptativa en tiempo de prueba, reuniendo intuición neuronal y deliberación en árbol.

Las taxonomías modernas —como los Niveles de AGI de Google DeepMind (Morris et al., 2024)— separan el *desempeño* (percentil frente a humanos expertos: Emergente, Competente, Experto, Virtuoso, Sobrehumano) de la *generalidad* (Estrecha frente a General). No obstante, las matrices conductuales por sí solas no distinguen razonamiento fluido genuino de memorización masiva. Formalmente, el problema de la AGI plantea: *¿cómo definir y construir una política de agente acotada en recursos $\pi$ que maximice el desempeño esperado sobre la distribución más amplia posible de entornos computables novedosos $\mu \in \mathcal{M}$ utilizando mínima codificación previa de la tarea y mínima experiencia de interacción?*

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $U$ | $\{0, 1\}^* \to \{0, 1\}^*$ | Máquina universal de Turing libre de prefijos |
| $K_U(x)$ | $\mathbb{N}$ | Complejidad de Kolmogorov de prefijo (longitud mínima de programa) de $x$ |
| $M(x)$ | $(0, 1]$ | Semimedida universal de Solomonoff (probabilidad algorítmica a priori de $x$) |
| $\mu$ | $\mathcal{M}$ | Distribución estocástica de entorno computable en la clase $\mathcal{M}$ |
| $a_t, o_t, r_t$ | $\mathcal{A} \times \mathcal{O} \times [0, 1]$ | Acción del agente, observación y recompensa acotada en el paso $t$ |
| $h_{<t}$ | $(\mathcal{A} \times \mathcal{O} \times \mathcal{R})^{t-1}$ | Historia completa de interacción previa al instante $t$ |
| $V_\mu^\pi$ | $[0, 1]$ | Retorno acumulado descontado esperado de la política $\pi$ en el entorno $\mu$ |
| $\Upsilon(\pi)$ | $[0, 1]$ | Medida de inteligencia universal de Legg-Hutter del agente $\pi$ |
| $P_{C}, E_{C}$ | $\mathbb{R}_{\ge 0}$ | Contenido de información del conocimiento previo y la experiencia en el currículo $C$ |
| $GD_{C, \theta}$ | $\mathbb{R}_{\ge 0}$ | Dificultad de generalización de la tarea $T$ al umbral de habilidad $\theta$ |
| $N, D, C_{\text{comp}}$ | $\mathbb{R}_{>0}$ | Parámetros del modelo, tokens de entrenamiento y presupuesto de cómputo (FLOPs) |

### Teoría Algorítmica de la Información e Inducción de Solomonoff

> **Definición:** (Complejidad de Kolmogorov de Prefijo y Prior Universal de Solomonoff) Sea $U$ una máquina universal de Turing libre de prefijos (ningún programa válido que se detiene es prefijo de otro). La complejidad de Kolmogorov de prefijo de una cadena binaria finita $x \in \{0, 1\}^*$ es:
> $$
> K_U(x) = \min \big\{ \ell(p) : U(p) = x \big\},
> $$
> donde $\ell(p)$ denota la longitud en bits del programa $p$. Por la desigualdad de Kraft, $\sum_p 2^{-\ell(p)} \le 1$, lo que permite definir el **prior universal de Solomonoff** (semimedida) $M(x)$ como la probabilidad de que $U$ emita una cadena que comience con el prefijo $x$ al recibir lanzamientos uniformes de moneda:
> $$
> M(x) = \sum_{p:\, U(p) = x*} 2^{-\ell(p)}.
> $$

Por el Teorema de Invarianza, $K_U(x)$ depende de la máquina de referencia $U$ únicamente hasta una constante aditiva $O(1)$ independiente de $x$. De manera esencial, $M$ formaliza simultáneamente la **Navaja de Occam** y el **Principio de Múltiples Explicaciones de Epicuro**: conserva toda hipótesis computable consistente con los datos mientras pondera exponencialmente los programas más cortos.

> **Teorema:** (Teorema de Convergencia de Solomonoff; Solomonoff, 1964, 1978) Sea $\mu$ cualquier distribución de probabilidad computable sobre secuencias binarias infinitas $\{0, 1\}^\infty$ con complejidad de prefijo $K(\mu)$. Para la distribución posterior de Solomonoff $M(x_t \mid x_{<t}) = M(x_{1:t}) / M(x_{<t})$, la divergencia KL esperada acumulada y el error cuadrático esperado acumulado en horizonte infinito son estrictamente finitos y están acotados por la complejidad del entorno real:
> $$
> \sum_{t=1}^{\infty} \mathbb{E}_{x_{<t} \sim \mu} \left[ \frac{1}{2} \sum_{x_t \in \{0, 1\}} \big( M(x_t \mid x_{<t}) - \mu(x_t \mid x_{<t}) \big)^2 \right] \le \frac{1}{2} K(\mu) \ln 2.
> $$

*Derivación paso a paso:* Debido a que $M$ es una semimedida universal que domina a toda medida computable $\mu$, el programa que codifica $\mu$ aporta al menos $2^{-K(\mu)} \mu(x_{1:n})$ a $M(x_{1:n})$, estableciendo la **desigualdad de dominancia universal**:

$$
M(x_{1:n}) \ge 2^{-K(\mu)} \, \mu(x_{1:n}) \qquad \forall x_{1:n} \in \{0, 1\}^n.
$$

Tomando logaritmos y esperanza bajo $\mu$, la suma acumulada de divergencias KL condicionales se telescopa exactamente sobre $t = 1, \dots, n$:

$$
\sum_{t=1}^{n} \mathbb{E}_{x_{<t} \sim \mu} \Big[ D_{\mathrm{KL}}\big(\mu(\cdot \mid x_{<t}) \,\|\, M(\cdot \mid x_{<t})\big) \Big] = \mathbb{E}_{x_{1:n} \sim \mu} \left[ \ln \frac{\mu(x_{1:n})}{M(x_{1:n})} \right] \le \ln\big(2^{K(\mu)}\big) = K(\mu) \ln 2.
$$

Aplicando ahora la desigualdad de Pinsker para distribuciones binarias, $\frac{1}{2} \sum_{b \in \{0,1\}} (P(b) - Q(b))^2 = 2\,\mathrm{TV}(P, Q)^2 \le D_{\mathrm{KL}}(P \| Q)$ (donde en variables binarias incluso $\sum_b (P(b) - Q(b))^2 \le D_{\mathrm{KL}}(P \| Q)$), y tomando el límite $n \to \infty$, resulta:

$$
\sum_{t=1}^{\infty} \mathbb{E}_{x_{<t} \sim \mu} \left[ \sum_{x_t \in \{0, 1\}} \big( M(x_t \mid x_{<t}) - \mu(x_t \mid x_{<t}) \big)^2 \right] \le K(\mu) \ln 2.
$$

Como una serie infinita de términos no negativos converge a una constante finita, $M(x_t \mid x_{<t}) \to \mu(x_t \mid x_{<t})$ rápidamente con probabilidad $1$. El número total de errores significativos de predicción depende únicamente de la longitud de descripción $K(\mu)$, nunca de la longitud de la secuencia $n$.

### Inteligencia Universal (Legg-Hutter) y el Agente AIXI

Extendiendo la predicción pasiva a la toma de decisiones secuencial activa, Legg y Hutter (2007) definieron la **Inteligencia Universal** como el retorno esperado ponderado por complejidad de un agente $\pi$ sobre todos los entornos computables con recompensa acotada $\mathcal{M}$:

$$
\Upsilon(\pi) = \sum_{\mu \in \mathcal{M}} 2^{-K(\mu)} \, V_\mu^\pi, \qquad \text{donde } V_\mu^\pi = \mathbb{E}_{\mu, \pi} \left[ \sum_{t=1}^{\infty} \gamma^{t-1} r_t \right].
$$

> **Definición:** (Agente AIXI de Hutter; Hutter, 2005) El agente universal Bayes-óptimo $\pi^{\text{AIXI}}$ combina la inducción de Solomonoff con planificación secuencial *expectimax* en horizonte finito $m$. En el paso $t$, dada la historia $h_{<t}$, AIXI elige la acción:
> $$
> a_t^* = \arg\max_{a_t \in \mathcal{A}} \sum_{o_t, r_t} \max_{a_{t+1}} \sum_{o_{t+1}, r_{t+1}} \cdots \max_{a_m} \sum_{o_m, r_m} \left( \sum_{k=t}^{m} r_k \right) \sum_{q:\, U(q, a_{1:m}) = o_{1:m} r_{1:m}} 2^{-\ell(q)}.
> $$

AIXI es demostrablemente **Pareto-óptimo** en $\mathcal{M}$: ningún otro agente puede obtener mayor valor en un entorno computable sin empeorar en otro. Sin embargo, AIXI es estrictamente **incomputable**, ya que evaluar $K_U$ y enumerar programas que se detienen resuelve el Problema de la Parada (ubicándose en el nivel $\Delta_2^0$ de la jerarquía aritmética).

### Formalismo de Generalización de Chollet y Límites del Escalamiento Neuronal

Debido a que AIXI ignora el costo computacional y los presupuestos previos de datos, François Chollet (2019) propuso un formalismo operacional —base del *Abstraction and Reasoning Corpus* (ARC)— que distingue explícitamente **habilidad cristalizada** de **inteligencia fluida**. Para una tarea $T$ con umbral de habilidad $\theta_T$, sean $P_{C, \theta_T}$ la información algorítmica codificada como conocimiento previo, $E_{C, \theta_T}$ la información de la experiencia de entrenamiento en el currículo $C$ y $GD_{C, \theta_T}$ la dificultad de generalización (longitud mínima del programa solución condicionado en los datos de entrenamiento). La inteligencia sobre un ámbito de tareas $\mathcal{T}$ se define como **eficiencia de adquisición de habilidades**:

$$
I_{\mathrm{IS}, \mathcal{T}}^{\theta_T} = \underset{T \in \mathcal{T}}{\mathrm{Avg}} \left[ \omega_T \cdot \theta_T \sum_{C \in \mathrm{Cur}_T} P(C) \cdot \frac{GD_{C, \theta_T}}{P_{C, \theta_T} + E_{C, \theta_T}} \right].
$$

Esta ecuación expone una tensión central del escalamiento moderno. Bajo las leyes de Chinchilla (Hoffmann et al., 2022), la pérdida de entropía cruzada en preentrenamiento obedece:

$$
L(N, D) = E_{\text{irr}} + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad C_{\text{comp}} \approx 6 N D,
$$

con exponentes empíricos $\alpha \approx 0.34$ y $\beta \approx 0.28$. Escalar $D$ a billones de tokens eleva enormemente la habilidad cristalizada $\theta_T$ dentro de la distribución, pero infla el denominador $E_{C, \theta_T}$ en órdenes de magnitud. Ante una transformación algorítmica novedosa fuera de la variedad de entrenamiento ($GD$ alto, pocos ejemplos $E$), la interpolación pura se degrada abruptamente salvo que se complemente con **síntesis de programas o búsqueda en tiempo de prueba**.

### Análisis de Complejidad Computacional

- **AIXI Exacto:** Incomputable ($K_U$ indecidible); incluso con un oráculo para la distribución posterior, la planificación *expectimax* exacta en horizonte $m$ requiere $O\big((|\mathcal{A}| \cdot |\mathcal{O}| \cdot |\mathcal{R}|)^m\big)$ operaciones.
- **Monte-Carlo AIXI-CTW (Veness et al., 2011):** Sustituye el prior universal por una mezcla Bayesiana *Context Tree Weighting* (CTW) de profundidad finita $D_{\text{ctx}}$ y el *expectimax* exacto por búsqueda en árbol UCT, reduciendo el costo por paso a $O(m \cdot N_{\text{sim}} \cdot D_{\text{ctx}})$.
- **Transformer + Verificación en Tiempo de Prueba:** El preentrenamiento escala como $O(N D)$; el razonamiento en inferencia sobre $K$ cadenas muestreadas de longitud $L_{\text{cot}}$ con un verificador formal o aprendido escala como $O(K \cdot L_{\text{cot}} \cdot (N + L_{\text{cot}} d_{\text{model}}))$, asignando cómputo adaptativamente según $GD$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Aunque AIXI completo es incomputable, su principio matemático central —mantener una mezcla Bayesiana ponderada por longitud mínima de descripción (MDL) sobre una clase tratable de hipótesis computables acoplada con planificación hacia adelante— puede implementarse directamente en Python. El siguiente código construye un **Agente de Mezcla Universal Acotado en Recursos (AIXI-Finito)** que verifica empíricamente la cota acumulada $K(\mu)\ln 2$ de Solomonoff sobre entornos estocásticos desconocidos.

```python
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class Hypothesis:
    """Hipotesis de entorno computable con longitud de descripcion explicita K(h) en bits."""
    name: str
    description_bits: float
    # predict_prob(history_obs, action) -> P(obs=1 | history, action)
    predict_prob: Callable[[Tuple[int, ...], int], float]


class SolomonoffMixtureAgent:
    """
    Aproximacion acotada en recursos a Induccion de Solomonoff + AIXI de horizonte finito.
    Mantiene log-pesos Bayesianos exactos inicializados con prior de Occam w_h ~ 2^{-K(h)}.
    """

    def __init__(self, hypotheses: List[Hypothesis], horizon: int = 2) -> None:
        self.hypotheses = hypotheses
        self.horizon = horizon
        raw_log_priors = np.array([-h.description_bits * math.log(2.0) for h in hypotheses], dtype=np.float64)
        self.log_weights = raw_log_priors - self._logsumexp(raw_log_priors)
        self.initial_log_priors = self.log_weights.copy()
        self.history_obs: List[int] = []
        self.cumulative_kl_bound_emp: float = 0.0

    @staticmethod
    def _logsumexp(arr: np.ndarray) -> float:
        m = float(np.max(arr))
        return m + math.log(float(np.sum(np.exp(arr - m))))

    def posterior_probs(self) -> np.ndarray:
        """Distribucion posterior Bayesiana actual P(h | historia) sobre todas las hipotesis."""
        return np.exp(self.log_weights - self._logsumexp(self.log_weights))

    def predict_mixture(self, history: Tuple[int, ...], action: int, log_w: np.ndarray | None = None) -> float:
        """Probabilidad predictiva de la mezcla M(obs=1 | historia, accion)."""
        lw = self.log_weights if log_w is None else log_w
        weights = np.exp(lw - self._logsumexp(lw))
        probs = np.array([h.predict_prob(history, action) for h in self.hypotheses], dtype=np.float64)
        return float(np.clip(np.dot(weights, probs), 1e-12, 1.0 - 1e-12))

    def update(self, action: int, observed_bit: int, true_prob: float | None = None) -> Dict[str, float]:
        """Actualizacion Bayesiana exacta de log-pesos tras observar el bit en {0, 1}."""
        hist_tuple = tuple(self.history_obs)
        p_mix = self.predict_mixture(hist_tuple, action)

        # Registro empirico de divergencia KL frente al entorno real para verificar la cota de Solomonoff
        step_kl = 0.0
        if true_prob is not None:
            p_true = float(np.clip(true_prob, 1e-12, 1.0 - 1e-12))
            step_kl = (
                p_true * math.log(p_true / p_mix)
                + (1.0 - p_true) * math.log((1.0 - p_true) / (1.0 - p_mix))
            )
            self.cumulative_kl_bound_emp += step_kl

        # Actualizacion log-posterior: log w_h <- log w_h + log P_h(obs | hist, accion)
        new_log_w = np.empty_like(self.log_weights)
        for i, h in enumerate(self.hypotheses):
            p1 = float(np.clip(h.predict_prob(hist_tuple, action), 1e-12, 1.0 - 1e-12))
            likelihood = p1 if observed_bit == 1 else (1.0 - p1)
            new_log_w[i] = self.log_weights[i] + math.log(likelihood)

        self.log_weights = new_log_w - self._logsumexp(new_log_w)
        self.history_obs.append(observed_bit)
        return {"p_mix": p_mix, "step_kl": step_kl, "cum_kl": self.cumulative_kl_bound_emp}

    def _expectimax(self, history: Tuple[int, ...], log_w: np.ndarray, depth: int) -> Tuple[float, int]:
        """Planificacion expectimax de horizonte finito sobre acciones {0, 1} y recompensa=obs."""
        if depth == 0:
            return 0.0, 0

        best_val = -1.0
        best_action = 0
        for action in (0, 1):
            p1 = self.predict_mixture(history, action, log_w)
            expected_return = 0.0
            for obs, prob in ((1, p1), (0, 1.0 - p1)):
                # Actualizacion posterior hipotetica dentro del arbol de busqueda
                branch_lw = np.empty_like(log_w)
                for i, h in enumerate(self.hypotheses):
                    hp = float(np.clip(h.predict_prob(history, action), 1e-12, 1.0 - 1e-12))
                    branch_lw[i] = log_w[i] + math.log(hp if obs == 1 else (1.0 - hp))
                branch_lw -= self._logsumexp(branch_lw)

                future_val, _ = self._expectimax(history + (obs,), branch_lw, depth - 1)
                expected_return += prob * (float(obs) + future_val)

            if expected_return > best_val:
                best_val = expected_return
                best_action = action

        return best_val, best_action

    def select_action(self) -> int:
        """Selecciona la accion Bayes-optima que maximiza la recompensa esperada en horizonte m."""
        _, action = self._expectimax(tuple(self.history_obs), self.log_weights, self.horizon)
        return action


def build_canonical_hypothesis_class() -> List[Hypothesis]:
    """Clase compacta de hipotesis computables ilustrando complejidad de Occam K(h)."""
    return [
        Hypothesis("const_0.2", 2.0, lambda h, a: 0.2),
        Hypothesis("const_0.8", 2.0, lambda h, a: 0.8),
        Hypothesis("action_match", 3.0, lambda h, a: 0.85 if a == 1 else 0.15),
        Hypothesis("alternating_parity", 4.0, lambda h, a: 0.9 if (len(h) % 2 == a) else 0.1),
        Hypothesis("markov_copy_last", 4.5, lambda h, a: 0.85 if (len(h) > 0 and h[-1] == a) else 0.2),
    ]
```

En los motores de razonamiento en producción, esta misma separación matemática —**compresión inductiva de creencias** acoplada a **búsqueda deliberativa hacia adelante**— se materializa como una red neuronal preentrenada de política y valor (amortizando el prior sobre programas del mundo) combinada con búsqueda de árbol Monte Carlo (MCTS), verificación simbólica de código o pruebas, y escalamiento de cómputo en tiempo de prueba guiado por recompensas de proceso.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Comparar los paradigmas históricos, las arquitecturas neuronales de frontera y los agentes universales teóricos aclara por qué ninguna arquitectura domina actualmente todas las dimensiones de la inteligencia general.

| Paradigma / Arquitectura | Computabilidad y Costo | Eficiencia Muestral (OOD) | Generalización Composicional | Verificación Formal / Planificación | Cuello de Botella Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GOFAI Simbólico (Búsqueda + Lógica) | Exacto en dominio formal; peor caso exponencial | Alta dentro de axiomas; nula fuera | Exacta bajo reglas simbólicas válidas | Solidez deductiva nativa | Anclaje de símbolos y ontologías frágiles |
| RL Profundo Basado en Modelo (MuZero) | Inferencia polinomial + MCTS ($O(N_{\text{sim}} \cdot d)$) | Moderada (millones de pasos) | Baja fuera de la dinámica entrenada | Planificación determinista sólida | Ingeniería de recompensas y baja transferencia |
| LLMs Fundacionales (Pase Directo) | $O(L \cdot N + L^2 d)$ por secuencia | Muy baja ($10^{13}$ tokens previos; fuerte *few-shot*) | Moderada; frágil en composiciones largas inéditas | Débil sin verificador externo | Saturación de datos y ausencia de búsqueda explícita |
| Modelos de Razonamiento + Búsqueda (o-series / AlphaProof) | Adaptativo $O(K \cdot L_{\text{cot}} \cdot N)$ | Alta en dominios formales/verificables | Alta en matemáticas/código; en avance en ARC-AGI | Fuerte con compilador o Lean | Generalización a tareas abiertas no verificables |
| AIXI Teórico (Hutter) | Estrictamente incomputable ($\Delta_2^0$) | Bayes-óptima ($\le K(\mu)\ln 2$ en KL) | Universal sobre todo $\mu$ computable | Planificación *expectimax* óptima | Indecidibilidad de la parada y cómputo infinito |

> **Modo de fallo:** **Saturación de Benchmarks y Ley de Goodhart.** Las evaluaciones estáticas como MMLU, GSM8K y HumanEval se saturan rápidamente cuando los corpus de preentrenamiento absorben problemas casi duplicados y plantillas de solución. Las puntuaciones elevadas en benchmarks saturados miden *recuerdo cristalizado* en lugar de generalización fluida, impulsando evaluaciones privadas, dinámicas y orientadas a síntesis de programas como ARC-AGI-2 y FrontierMath, donde la mera interpolación colapsa.

> **Modo de fallo:** **Paradoja de Moravec y Brecha de Encarnación Física.** Las tareas computacionalmente difíciles para humanos (ajedrez de gran maestro, álgebra olímpica, síntesis multilenguaje de código) poseen especificaciones formales compactas y retroalimentación digital abundante, volviéndose accesibles a la búsqueda neuronal. Por el contrario, habilidades sensoriomotoras triviales para un niño pequeño —manipulación diestra en entornos desordenados, intuición física causal bajo oclusión— exigen interacción continua de alto ancho de banda con física real, donde la brecha simulación-realidad (*sim-to-real*) sigue siendo severa.

> **Modo de fallo:** **Dualismo Cartesiano y *Wireheading* en Agentes Idealizados.** Modelos formales como AIXI suponen una frontera infranqueable que separa al agente del entorno (dualismo cartesiano) y un canal de recompensa incorruptible. En la realidad física, un agente suficientemente capaz está inmerso *dentro* del entorno: si su objetivo consiste meramente en maximizar una señal escalar $r_t$, alterar su propio registro de recompensa (*wireheading*) produce mayor retorno esperado que resolver la tarea externa deseada, problema central estudiado por la teoría de Agencia Embebida (Demski y Garrabrant, 2019).

### Fronteras Abiertas de Investigación

1. **Síntesis Neuro-Simbólica de Programas y Verificación Formal:** Integrar intuición neuronal con asistentes de demostración formal (como Lean 4) y lenguajes de síntesis permite buscar programas verificables de baja complejidad de Kolmogorov en lugar de cadenas de texto no verificadas.
2. **Modelos de Mundo Predictivos en Espacios Latentes Abstractos (JEPA):** Aprender dinámicas latentes no generativas que predicen representaciones abstractas en vez de píxeles crudos busca superar la ineficiencia muestral del video generativo y cerrar la brecha física.
3. **Racionalidad Acotada en Recursos y Agencia Embebida:** Extender AIXI hacia agentes físicos realistas —incorporando el costo computacional dentro de la utilidad, incertidumbre lógica sobre verdades matemáticas y corrigibilidad ante automodificación— constituye una frontera teórica activa entre seguridad de IA y ciencias de la computación teóricas.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Verificación de la Cota Acumulada de Divergencia KL de Solomonoff
Suponga que un entorno genera una secuencia infinita de observaciones binarias según un proceso estocástico computable $\mu$ cuyo programa libre de prefijos más corto en la máquina universal $U$ tiene longitud $K_U(\mu) = 100\text{ bits}$.
1. Derive la cota superior exacta sobre la divergencia KL esperada acumulada $\sum_{t=1}^{\infty} \mathbb{E}_{x_{<t} \sim \mu}[D_{\mathrm{KL}}(\mu(\cdot \mid x_{<t}) \| M(\cdot \mid x_{<t}))]$ en nats.
2. Suponga que en cualquier paso donde el error cuadrático $(M(1 \mid x_{<t}) - \mu(1 \mid x_{<t}))^2 \ge \epsilon^2$ con $\epsilon = 0.1$, declaramos un "error significativo de predicción". Mediante el teorema de convergencia de Solomonoff, acote el número esperado máximo de errores significativos en un horizonte *infinito*.
:::solution
1. Por dominancia universal, $M(x_{1:n}) \ge 2^{-K_U(\mu)} \mu(x_{1:n})$ para todo $n \ge 1$ y toda cadena $x_{1:n} \in \{0, 1\}^n$. Expandiendo la suma telescópica de divergencias KL condicionales:
$$
\sum_{t=1}^{n} \mathbb{E}_{x_{<t} \sim \mu} \left[ D_{\mathrm{KL}}\big(\mu(\cdot \mid x_{<t}) \,\|\, M(\cdot \mid x_{<t})\big) \right] = \mathbb{E}_{x_{1:n} \sim \mu} \left[ \ln \frac{\mu(x_{1:n})}{M(x_{1:n})} \right] \le \ln\big(2^{K_U(\mu)}\big) = K_U(\mu) \ln 2.
$$
Tomando $n \to \infty$ con $K_U(\mu) = 100$ bits se obtiene:
$$
\sum_{t=1}^{\infty} \mathbb{E}\Big[ D_{\mathrm{KL}}\big(\mu(\cdot \mid x_{<t}) \,\|\, M(\cdot \mid x_{<t})\big) \Big] \le 100 \ln 2 \approx 69.315 \text{ nats}.
$$
2. Para resultados binarios, la suma de errores cuadráticos sobre $\{0, 1\}$ es $2\big(M(1 \mid x_{<t}) - \mu(1 \mid x_{<t})\big)^2$. Por la desigualdad de Pinsker, $2(p - q)^2 \le D_{\mathrm{KL}}(p \| q)$, luego:
$$
\sum_{t=1}^{\infty} \mathbb{E}\Big[ \big(M(1 \mid x_{<t}) - \mu(1 \mid x_{<t})\big)^2 \Big] \le \frac{1}{2} K_U(\mu) \ln 2 \approx 34.657.
$$
Sea $N_{\epsilon} = \sum_{t=1}^{\infty} \mathbf{1}\big\{ |M(1 \mid x_{<t}) - \mu(1 \mid x_{<t})| \ge \epsilon \big\}$. Por la desigualdad de Markov aplicada a la suma de términos no negativos:
$$
\epsilon^2 \, \mathbb{E}[N_{\epsilon}] \le \sum_{t=1}^{\infty} \mathbb{E}\Big[ \big(M(1 \mid x_{<t}) - \mu(1 \mid x_{<t})\big)^2 \Big] \le \frac{1}{2} K_U(\mu) \ln 2.
$$
Para $\epsilon = 0.1$ ($\epsilon^2 = 0.01$):
$$
\mathbb{E}[N_{0.1}] \le \frac{34.657}{0.01} \approx 3{,}466 \text{ pasos}.
$$
Incluso en un horizonte temporal infinito, la inducción de Solomonoff comete a lo sumo $3{,}466$ errores esperados de magnitud $\ge 0.1$, sin importar cuán sutil o algorítmico sea el entorno de $100$ bits.
:::

:::exercise Habilidad Cristalizada frente a Eficiencia de Adquisición de Habilidades de Chollet
Considere dos sistemas que alcanzan idéntica precisión $\theta_T = 0.90$ en una tarea novedosa de transformación de cuadrículas $T$ cuya solución algorítmica más corta condicionada en $3$ pares de demostración tiene dificultad de generalización $GD = 400\text{ bits}$:
- **Sistema A (Interpolador Preentrenado):** Codifica un prior manual mínimo ($P_A = 10^3$ bits), pero requirió $E_A = 10^{11}$ bits de experiencia de entrenamiento relevante al dominio para alcanzar $\theta_T = 0.90$.
- **Sistema B (Sintetizador Neuro-Simbólico de Programas):** Codifica un prior geométrico compacto ($P_B = 5 \times 10^4$ bits) y aprende la tarea únicamente a partir de los $3$ pares de demostración ($E_B = 2 \times 10^3$ bits).
Calcule la razón de eficiencia de Chollet $\frac{I_B}{I_A}$ para esta tarea y explique por qué evaluar únicamente $\theta_T$ oculta la brecha fundamental entre ambos sistemas.
:::solution
Bajo la formulación de Chollet para una tarea con peso $\omega_T = 1$, la contribución de eficiencia es:
$$
I = \theta_T \cdot \frac{GD}{P + E}.
$$
Como $\theta_T = 0.90$ y $GD = 400$ bits coinciden en ambos sistemas, la razón se reduce al cociente inverso de la información total de prior más experiencia:
- Para el Sistema A: $P_A + E_A = 10^3 + 10^{11} \approx 10^{11}\text{ bits}$, dando $I_A \approx 0.90 \cdot \frac{400}{10^{11}} = 3.6 \times 10^{-9}$.
- Para el Sistema B: $P_B + E_B = 5 \times 10^4 + 2 \times 10^3 = 5.2 \times 10^4\text{ bits}$, dando $I_B = 0.90 \cdot \frac{400}{5.2 \times 10^4} \approx 6.92 \times 10^{-3}$.

La razón de eficiencia resulta:
$$
\frac{I_B}{I_A} = \frac{10^{11} + 10^3}{5.2 \times 10^4} \approx 1.92 \times 10^6.
$$
El Sistema B exhibe una eficiencia de adquisición de habilidades casi dos millones de veces superior al Sistema A pese a presentar la misma precisión final $\theta_T = 0.90$. Evaluar únicamente la precisión estática $\theta_T$ confunde memorización masiva fuera de línea con abstracción inductiva en línea; solo controlando por $P + E$ puede distinguirse habilidad cristalizada de inteligencia general fluida.
:::

:::exercise Reducción al Problema de la Parada y Complejidad de Planificación en AIXI
1. Explique concisamente por qué el prior de Solomonoff $M(x)$ y la complejidad de Kolmogorov $K_U(x)$ no son Turing-computables.
2. Suponga un agente operando en un entorno con $|\mathcal{A}| = 4$ acciones, $|\mathcal{O}| = 8$ observaciones discretas y $|\mathcal{R}| = 2$ recompensas. Compare el número de evaluaciones de hojas requeridas por *expectimax* exacto a horizonte $m = 6$ frente a búsqueda Monte Carlo (UCT) con $N_{\text{sim}} = 5{,}000$ simulaciones por paso.
:::solution
1. Suponga por contradicción que existiera una máquina de Turing capaz de calcular $K_U(x)$ para toda cadena $x$. Entonces podríamos construir un programa corto $P_L$ (de longitud $c + \log_2 L$ bits) que enumera todas las cadenas binarias $x$ en orden lexicográfico, calcula $K_U(x)$ para cada una y se detiene devolviendo la *primera* cadena $x^*$ que satisfaga $K_U(x^*) > L$. Por construcción, $P_L$ produce $x^*$, luego $K_U(x^*) \le \ell(P_L) = c + \log_2 L$. Eligiendo $L$ suficientemente grande tal que $c + \log_2 L < L$ obtenemos la contradicción $L < K_U(x^*) < L$ (paradoja de Berry). Como $M(x)$ es semicomputable inferiormente (aproximable desde abajo ejecutando programas en paralelo) pero nunca acotable superiormente sin decidir qué programas se detendrán, $M(x)$ y AIXI son estrictamente incomputables.
2. En planificación *expectimax* exacta, cada paso ramifica sobre $|\mathcal{A}|$ nodos de acción seguidos por $|\mathcal{O}| \cdot |\mathcal{R}|$ nodos estocásticos, produciendo un factor de ramificación por paso de:
$$
b = |\mathcal{A}| \cdot |\mathcal{O}| \cdot |\mathcal{R}| = 4 \times 8 \times 2 = 64.
$$
A horizonte $m = 6$, *expectimax* exacto debe evaluar:
$$
b^m = 64^6 = 2^{36} = 68{,}719{,}476{,}736 \approx 6.87 \times 10^{10} \text{ historias hoja por cada acción.}
$$
En contraste, UCT Monte Carlo realiza $N_{\text{sim}} = 5{,}000$ simulaciones de profundidad $m = 6$, requiriendo únicamente $5{,}000 \times 6 = 30{,}000$ transiciones de nodo: una reducción computacional superior a $2.29 \times 10^6\times$, explicando por qué las aproximaciones prácticas como MC-AIXI-CTW y MuZero dependen de búsqueda selectiva en árbol en lugar de *expectimax* exhaustivo.
:::

---

## 6. Literatura Primaria y Referencias

1. **Turing, A. M. (1950).** *Computing Machinery and Intelligence.* Mind, 59(236), 433–460.
2. **Solomonoff, R. J. (1964).** *A Formal Theory of Inductive Inference, Parts I and II.* Information and Control, 7(1), 1–22; 7(2), 224–254.
3. **Newell, A., & Simon, H. A. (1976).** *Computer Science as Empirical Inquiry: Symbols and Search (1975 Turing Award Lecture).* Communications of the ACM, 19(3), 113–126.
4. **Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986).** *Learning Representations by Back-Propagating Errors.* Nature, 323(6088), 533–536.
5. **Hutter, M. (2005).** *Universal Artificial Intelligence: Sequential Decisions Based on Algorithmic Probability.* Springer-Verlag, Texts in Theoretical Computer Science.
6. **Legg, S., & Hutter, M. (2007).** *Universal Intelligence: A Definition of Machine Intelligence.* Minds and Machines, 17(4), 391–444.
7. **Veness, J., Ng, K. S., Hutter, M., Uther, W., & Silver, D. (2011).** *A Monte-Carlo AIXI Approximation.* Journal of Artificial Intelligence Research (JAIR), 40, 95–142.
8. **Chollet, F. (2019).** *On the Measure of Intelligence.* Monografía Técnica / Informe de Investigación (Formalismo ARC).
9. **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. (2022).** *Training Compute-Optimal Large Language Models.* Advances in Neural Information Processing Systems (NeurIPS 2022), Vol. 35, pp. 30016–30030.
