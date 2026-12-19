# Qué es la Inteligencia Artificial: Conceptos, Historia y Funcionamiento

La Inteligencia Artificial (IA) ya forma parte de tu vida cotidiana: está en la aplicación que te ayuda a evitar el tráfico, en el filtro que mantiene los correos fraudulentos fuera de tu bandeja de entrada y en los asistentes que te ayudan a escribir o aprender más rápido. Más allá del ruido mediático y las películas de ciencia ficción, la idea central detrás de la IA es sorprendentemente clara y práctica. Esta lección te lleva paso a paso desde una comprensión sencilla y cotidiana hasta los fundamentos matemáticos, algorítmicos y de investigación que se enseñan en las mejores universidades del mundo.

> **Idea clave:** La IA moderna no busca imitar la consciencia humana; es la disciplina matemática de la **racionalidad acotada**: calcular acciones casi óptimas bajo observabilidad parcial, dinámicas estocásticas y restricciones estrictas de tiempo, memoria y energía.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Olvida por un momento la imagen cinematográfica de robots con sentimientos humanos. En esencia, la Inteligencia Artificial se parece mucho más a un **chef experimentado que prueba la sopa mientras cocina**, o a una **aplicación de mapas que recalcula tu camino a casa en tiempo real**.

El software tradicional funciona como una receta impresa y rígida: *haz el paso 1, luego el paso 2 y luego el paso 3, pase lo que pase*. Si la sopa ya está salada, una receta rígida vuelve a agregar otra cucharada de sal porque eso dice el papel. Un sistema de IA funciona de otra manera. Tú le das una **meta** (preparar una buena sopa o llevarte a casa lo antes posible), y el sistema observa lo que está ocurriendo en el momento, aprovecha patrones aprendidos de la experiencia pasada y elige el mejor paso siguiente, incluso cuando la situación es cambiante, incompleta o totalmente nueva.

Por eso la IA parece "inteligente" sin estar viva ni tener consciencia. No piensa ni siente como una persona. En realidad, es una herramienta especializada en tomar decisiones útiles: detecta patrones en enormes cantidades de ejemplos y los usa para predecir qué pasará y qué conviene hacer.

### Cómo Funciona en 3 Pasos Simples

1. **Recibe pistas del entorno:** Primero, el sistema recoge datos de entrada, como las palabras que escribes, una foto tomada con tu teléfono, un fragmento de voz o la velocidad actual de miles de vehículos en una avenida.
2. **Evalúa opciones usando patrones aprendidos:** En lugar de seguir una lista fija de reglas escritas a mano, la IA compara esas pistas con lo que aprendió al estudiar millones de ejemplos anteriores. En términos sencillos, se pregunta: *Según todo lo que he visto antes, ¿qué es lo más probable que esté ocurriendo y qué resultado dará cada alternativa?*
3. **Elige la mejor acción y se adapta:** Finalmente, ejecuta la decisión que mejor acerca la meta: enviar un correo sospechoso a la carpeta de spam, sugerir la siguiente palabra de una frase o desviarte por una calle despejada. Cuando recibe retroalimentación (como cuando marcas un correo como seguro o cuando cambia el tráfico), los sistemas modernos ajustan su comportamiento para hacerlo aún mejor.

### Ejemplo de la Vida Real

Piensa en el **filtro de spam de tu correo** y en tu **aplicación de navegación** en el celular. Nadie se sentó a escribir una regla manual para cada estafa posible: los estafadores cambian sus mensajes todos los días, así que un reglamento fijo fallaría en cuestión de horas. En su lugar, el filtro estudió millones de correos reales y aprendió señales sutiles: remitentes dudosos, pedidos urgentes de dinero, enlaces extraños y combinaciones poco habituales de palabras. Cada vez que llega un mensaje, evalúa todas esas pistas en una fracción de segundo y decide si mostrártelo o apartarlo.

Tu aplicación de mapas hace algo muy parecido cuando conduces. No puede adivinar el futuro con certeza absoluta ni sabe por qué se detuvo un camión dos kilómetros más adelante. Sin embargo, al combinar velocidades en vivo, horarios habituales de congestión y el trazado de las calles, encuentra rápidamente una ruta confiable para llegar a tiempo.

### Lo Que Acabas de Aprender

- **La IA busca buenas decisiones, no consciencia humana:** Su verdadero propósito es elegir acciones útiles frente a la incertidumbre, no fabricar una mente artificial como en las películas.
- **Aprender de ejemplos supera a las reglas rígidas:** El software clásico obedece instrucciones fijas al pie de la letra, mientras que la IA moderna descubre patrones en los datos para adaptarse a situaciones imprevistas.
- **Toda IA trabaja con límites reales:** Incluso los sistemas más avanzados deciden con información incompleta y tiempo limitado, por lo que hacen apuestas informadas en lugar de ofrecer garantías infalibles.

:::quickcheck ¿Regla Fija o Agente Inteligente?
Compara dos aparatos de cocina: el Aparato A es una tostadora clásica que siempre calienta el pan exactamente durante dos minutos y salta, sin importar si el pan estaba congelado o ya tostado. El Aparato B es un horno inteligente con una pequeña cámara que observa el color de la corteza y apaga el calor justo cuando el pan alcanza un tono dorado. ¿Cuál de los dos se comporta como un sistema de IA y por qué?
:::answer
El Aparato B se comporta como un sistema de IA. En lugar de repetir a ciegas una regla fija de dos minutos, observa su entorno (el color real del pan), comprueba qué tan cerca está de su meta (un tostado dorado) y decide cuándo detenerse según lo que realmente está ocurriendo en ese instante.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Las raíces formales de la inteligencia artificial preceden al propio término. En 1950, Alan Turing reformuló la pregunta metafísica *"¿Pueden pensar las máquinas?"* en una prueba conductual operativa —el **Juego de la Imitación**— proponiendo al mismo tiempo la noción de una máquina que aprende mediante recompensas y castigos en lugar de programación manual exhaustiva. Seis años después, el Proyecto de Investigación de Verano de Dartmouth de 1956 (organizado por John McCarthy, Marvin Minsky, Nathaniel Rochester y Claude Shannon) acuñó el término *inteligencia artificial* y formuló la hipótesis fundacional del campo: todo aspecto del aprendizaje o cualquier otra característica de la inteligencia puede describirse, en principio, con tal precisión que una máquina puede simularlo.

Desde 1956 hasta la actualidad, la investigación en IA ha atravesado cuatro grandes épocas metodológicas, cada una revelando un cuello de botella computacional fundamental que impulsó a la siguiente:

1. **La Era Simbólica (1956–1985):** Fundamentada en la *Hipótesis de los Sistemas de Símbolos Físicos* de Newell y Simon (1976), sistemas pioneros como Logic Theorist, GPS y SHAKEY modelaron la inteligencia como búsqueda heurística en espacios de estados discretos y demostración de teoremas en lógica de primer orden. Aunque extraordinariamente eficaces en dominios cerrados y deterministas (ajedrez, manipulación algebraica o diagnóstico médico basado en reglas como MYCIN), los sistemas simbólicos colapsaron ante el **cuello de botella de adquisición del conocimiento** y el **problema del marco** (*frame problem*): la intratabilidad de especificar manualmente cada excepción de sentido común y cada propiedad que permanece inalterada tras ejecutar una acción en el mundo abierto.
2. **La Revolución Probabilística y de Teoría de la Decisión (1985–2005):** Impulsada por la formulación de redes bayesianas de Judea Pearl (1988) y la integración de la teoría de utilidad de von Neumann–Morgenstern, la IA abandonó los valores de verdad booleanos rígidos en favor de la cuantificación explícita de la incertidumbre mediante distribuciones de probabilidad. La inferencia gráfica exacta y aproximada unificó percepción, diagnóstico y planificación secuencial bajo observabilidad parcial.
3. **El Paradigma del Aprendizaje Estadístico (1995–2012):** La teoría de Vapnik–Chervonenkis, las máquinas de vectores de soporte (SVM), los métodos de kernel y los ensambles replantearon la inteligencia como minimización del riesgo empírico a partir de datos etiquetados, sustituyendo reglas frágiles por cotas demostrables de generalización en espacios de características de alta dimensión.
4. **Aprendizaje Profundo de Representaciones y Modelos Fundacionales (2012–Presente):** Impulsada por hardware masivamente paralelo para álgebra matricial (GPU/TPU), corpus a escala web y arquitecturas diferenciables escalables (CNN, Transformers), la IA reemplazó la ingeniería manual de características por el aprendizaje jerárquico de representaciones de extremo a extremo. La frontera actual sintetiza cada vez más estos linajes en arquitecturas **neuro-simbólicas** y de **búsqueda en tiempo de inferencia**, combinando priors neuronales con verificadores formales y búsqueda deliberativa en árboles.

Formalmente, definimos un sistema de IA mediante su interacción con un entorno a lo largo de instantes discretos o continuos. Un agente recibe una percepción $o_t \in \mathcal{O}$ en el instante $t$, acumula un historial perceptual $h_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t) \in \mathcal{H}_t$ y selecciona una acción $a_t \in \mathcal{A}$ mediante una función de agente $f: \mathcal{H} \to \mathcal{A}$ ejecutada por un programa sobre hardware físico finito.

---

## 2. Fundamentos Matemáticos y Formalismo

Una caracterización rigurosa de la inteligencia artificial descansa sobre tres pilares matemáticos: la **teoría de la decisión bayesiana** (que define qué *debe* hacer un agente), la **búsqueda heurística informada** (que resuelve la planificación combinatoria determinista) y los **modelos gráficos probabilísticos** (que representan y actualizan creencias sobre mundos inciertos de alta dimensión).

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathcal{S}, \mathcal{A}, \mathcal{O}$ | Conjuntos finitos o medibles | Espacio de estados, espacio de acciones y espacio de observaciones |
| $\pi$ | $\mathcal{H} \to \Delta(\mathcal{A})$ | Política estocástica del agente que asigna historiales a distribuciones sobre acciones |
| $U(s)$ | $\mathcal{S} \to \mathbb{R}$ | Función de utilidad de von Neumann–Morgenstern sobre los estados del entorno |
| $L(y, a)$ | $\mathcal{Y} \times \mathcal{A} \to \mathbb{R}_{\ge 0}$ | Función de pérdida que mide la penalización de ejecutar $a$ cuando el estado real es $y$ |
| $P(Y \mid X)$ | $\Delta(\mathcal{Y})$ | Distribución de creencia posterior sobre el estado latente $Y$ dada la observación $X$ |
| $g(n), h(n), f(n)$ | $\mathcal{V} \to \mathbb{R}_{\ge 0}$ | Costo exacto desde el inicio, estimación heurística a la meta y prioridad $f = g + h$ |
| $b, d$ | $\mathbb{Z}_{> 0}$ | Factor de ramificación efectivo y profundidad de la solución óptima en un grafo |
| $G = (V, E)$ | Grafo Acíclico Dirigido (DAG) | Estructura de una red bayesiana con vértices $V = \{X_1, \dots, X_n\}$ |
| $\text{Pa}(X_i)$ | $\subseteq V \setminus \{X_i\}$ | Conjunto de nodos padre de la variable aleatoria $X_i$ en el DAG $G$ |
| $w$ | $\mathbb{Z}_{\ge 0}$ | Ancho de árbol (*treewidth*) inducido del modelo gráfico moralizado y triangulado |

### 2.1 Agencia Racional y Reglas de Decisión Óptimas de Bayes

> **Definición:** **Agente Racional (Maximización de la Utilidad Esperada).** Dado un estado de creencia $b_t(s) = P(S_t = s \mid h_t)$, una dinámica de transición $P(s' \mid s, a)$ y una función de utilidad $U: \mathcal{S} \to \mathbb{R}$, un agente racional de un paso selecciona la acción $a^*$ que maximiza la utilidad esperada:
> $$
> a^* = \arg\max_{a \in \mathcal{A}} \mathbb{E}_{s' \sim P(\cdot \mid h_t, a)} [U(s')] = \arg\max_{a \in \mathcal{A}} \sum_{s \in \mathcal{S}} b_t(s) \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, U(s')
> $$

De manera equivalente, en teoría estadística de la decisión, sea $X \in \mathcal{X}$ un vector de características observado y $Y \in \mathcal{Y}$ un estado objetivo latente extraídos conjuntamente de $P(X, Y)$. Para cualquier regla de decisión $\delta: \mathcal{X} \to \mathcal{A}$ y función de pérdida no negativa $L: \mathcal{Y} \times \mathcal{A} \to \mathbb{R}_{\ge 0}$, el **riesgo esperado** es:

$$
R(\delta) = \mathbb{E}_{(X,Y) \sim P}\big[L(Y, \delta(X))\big] = \int_{\mathcal{X}} \left( \sum_{y \in \mathcal{Y}} L(y, \delta(x))\, P(Y = y \mid X = x) \right) p(x)\, dx
$$

Como $p(x) \ge 0$ en todo el dominio, minimizar globalmente $R(\delta)$ equivale a minimizar la esperanza condicional interna punto a punto para cada $x \in \mathcal{X}$. Esto produce la **regla de decisión óptima de Bayes** $\delta^*(x)$:

$$
\delta^*(x) = \arg\min_{a \in \mathcal{A}} \sum_{y \in \mathcal{Y}} L(y, a)\, P(Y = y \mid X = x)
$$

Por el teorema de Bayes, la distribución posterior es $P(Y = y \mid X = x) = \frac{p(x \mid Y = y) P(Y = y)}{\sum_{y'} p(x \mid Y = y') P(Y = y')}$. Dado que la evidencia marginal $p(x)$ es estrictamente positiva e independiente de $a$, la regla se simplifica a:

$$
\delta^*(x) = \arg\min_{a \in \mathcal{A}} \sum_{y \in \mathcal{Y}} L(y, a)\, p(x \mid Y = y)\, P(Y = y)
$$

En clasificación binaria con $\mathcal{Y} = \mathcal{A} = \{0, 1\}$ y costos asimétricos $c_{01} = L(0, 1)$ (costo de falso positivo) y $c_{10} = L(1, 0)$ (costo de falso negativo), con $L(0,0) = L(1,1) = 0$, predecir $\hat{y} = 1$ es óptimo de Bayes si y solo si:

$$
c_{01}\, P(Y=0 \mid x) \le c_{10}\, P(Y=1 \mid x) \iff P(Y=1 \mid x) \ge \frac{c_{01}}{c_{01} + c_{10}}
$$

Únicamente bajo pérdida simétrica 0–1 ($c_{01} = c_{10} = 1$) el umbral óptimo colapsa a $0.5$.

### 2.2 Búsqueda Heurística Informada (Optimalidad de $A^*$)

Cuando el entorno es determinista, totalmente observable y discreto, la selección racional de acciones se reduce a encontrar un camino de costo mínimo desde un estado inicial $s_0$ hasta un conjunto meta $\mathcal{G} \subseteq \mathcal{S}$ en un grafo ponderado $G = (\mathcal{S}, E, c)$ con costos de paso $c(n, a, n') \ge \epsilon > 0$. La búsqueda primero-el-mejor expande nodos en orden creciente de la función de evaluación $f(n) = g(n) + h(n)$, donde $g(n)$ es el costo acumulado exacto desde $s_0$ hasta $n$ y $h(n)$ estima el costo óptimo restante $h^*(n)$ hasta $\mathcal{G}$.

> **Definición:** **Admisibilidad y Consistencia.** Una heurística $h: \mathcal{S} \to \mathbb{R}_{\ge 0}$ es **admisible** si $0\le h(n) \le h^*(n)$ para todo $n \in \mathcal{S}$ (nunca sobreestima el costo real restante), con $h(g) = 0$ para todo $g \in \mathcal{G}$. Es **consistente** (monótona) si satisface la desigualdad triangular en toda arista $(n, a, n')$:
> $$
> h(n) \le c(n, a, n') + h(n')
> $$

> **Teorema:** **Optimalidad de la Búsqueda en Grafos $A^*$ (Hart, Nilsson y Raphael, 1968).** Si $h$ es consistente, entonces (i) $f(n)$ es no decreciente a lo largo de cualquier camino, (ii) cada vez que $A^*$ extrae un nodo $n$ de su cola de prioridad para expandirlo, ya se ha encontrado el camino más corto hacia $n$ ($g(n) = g^*(n)$), y (iii) el primer nodo meta $g^* \in \mathcal{G}$ extraído para expansión es garantizadamente óptimo global ($g(g^*) = C^*$).

**Bosquejo de demostración.** Primero, en cualquier arista $(n, a, n')$, la consistencia implica $f(n') = g(n') + h(n') = g(n) + c(n, a, n') + h(n') \ge g(n) + h(n) = f(n)$, estableciendo la monotonía de $f$. Segundo, supongamos por contradicción que $A^*$ extrae un nodo $n$ con $g(n) > g^*(n)$. Considérese un camino óptimo $s_0 = v_0 \to v_1 \to \dots \to v_k = n$. Como $s_0$ ya fue expandido y $n$ se está extrayendo ahora, debe existir un primer nodo no expandido $v_i$ sobre dicho camino óptimo que se encuentra actualmente en la frontera con $g(v_i) = g^*(v_i)$. Por ser $f$ no decreciente a lo largo del camino óptimo:

$$
f(v_i) = g^*(v_i) + h(v_i) \le g^*(n) + h(n) < g(n) + h(n) = f(n)
$$

Por tanto, $v_i$ tenía una clave estrictamente menor que $n$ y habría sido extraído antes que $n$: contradicción. En consecuencia, $g(n) = g^*(n)$ al momento de la expansión. Cuando $n = g^* \in \mathcal{G}$, se cumple $f(g^*) = g(g^*) + 0 = g^*(g^*) = C^*$. $\square$

### 2.3 Modelos Gráficos Probabilísticos y Complejidad Computacional

En dominios inciertos con $n$ variables aleatorias binarias, almacenar explícitamente una distribución conjunta completa $P(X_1, \dots, X_n)$ requiere $2^n - 1$ parámetros, algo exponencialmente intratable incluso para $n = 50$. Una **Red Bayesiana** explota la independencia condicional mediante un DAG $G = (V, E)$ de modo que la distribución conjunta se factoriza en tablas de probabilidad condicional (CPT) locales:

$$
P(X_1, \dots, X_n) = \prod_{i=1}^{n} P\big(X_i \mid \text{Pa}(X_i)\big)
$$

Si cada nodo tiene a lo sumo $k$ padres y un dominio de tamaño $d$, el almacenamiento cae de $O(d^n)$ a $O(n \cdot d^{k+1})$. Calcular marginales posteriores $P(X_q \mid X_E = e)$ mediante **Eliminación de Variables** exacta toma tiempo y memoria $O(n \cdot d^{w+1})$, donde $w$ es el ancho de árbol (*treewidth*) inducido por el orden de eliminación. En grafos generales donde $w = \Omega(n)$, la inferencia exacta es `#P`-difícil (Cooper, 1990), lo cual motiva algoritmos de inferencia aproximada como Monte Carlo por Cadenas de Markov (MCMC), Propagación de Creencias con Ciclos (*Loopy Belief Propagation*) e Inferencia Variacional.

### Resumen de Complejidad

| Clase Algorítmica | Complejidad Temporal | Complejidad Espacial | Cuello de Botella Principal |
| :--- | :--- | :--- | :--- |
| BFS / Costo Uniforme (no informada) | $O(b^{d})$ | $O(b^{d})$ | Memoria exponencial de la frontera |
| Búsqueda en Grafos $A^*$ | $O(b^{\epsilon d})$ (depende del error heurístico $\epsilon$) | $O(b^{\epsilon d})$ | RAM de la frontera y cola de prioridad |
| $A^*$ con Profundización Iterativa (IDA*) | $O(b^{\epsilon d})$ | $O(b d)$ | Re-expansión repetida en grafos con ciclos |
| Eliminación de Variables Exacta (RB) | $O(n \cdot d^{w+1})$ | $O(n \cdot d^{w+1})$ | Ancho de árbol $w$ (peor caso exponencial) |
| Inferencia Neuronal Feedforward | $O(N_{\text{params}})$ por entrada | $O(N_{\text{params}} + \text{activaciones})$ | Ancho de banda de memoria (HBM I/O) |

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los sistemas de IA en producción rara vez dependen de un único paradigma aislado. Las plataformas autónomas de alta confiabilidad —como pilas de planificación robótica, demostradores automáticos de teoremas y motores críticos de despacho— combinan **estimación probabilística de estado** (filtrando observaciones ruidosas en el dominio logarítmico para prevenir *underflow* de punto flotante) con **búsqueda heurística admisible** y **selección de acciones basada en teoría de la decisión**.

A continuación se presenta una implementación de referencia autocontenida en NumPy que ilustra dos primitivas centrales de la agencia racional: (1) un filtro bayesiano de estado numéricamente estable en espacio logarítmico con minimizador de riesgo óptimo de Bayes asimétrico, y (2) un planificador en grafos $A^*$ con verificación de consistencia heurística. Obsérvense las anotaciones explícitas de formas tensoriales y la normalización mediante *log-sum-exp*.

```python
from __future__ import annotations

import heapq
import math
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


class LogSpaceBayesianDecisionAgent:
    """
    Estimador bayesiano de estado numericamente estable y selector de
    decisiones optimo de Bayes bajo una matriz de perdida asimetrica.
    """

    def __init__(
        self,
        prior: np.ndarray,            # [K] distribucion a priori P(Y = k)
        likelihood_table: np.ndarray, # [K, M] matriz de emision P(O = m | Y = k)
        loss_matrix: np.ndarray,      # [K, A] perdida L(y=k, a)
        eps: float = 1e-12,
    ) -> None:
        assert prior.ndim == 1
        K = prior.shape[0]
        assert likelihood_table.shape[0] == K
        assert loss_matrix.shape[0] == K

        # Almacenar parametros en espacio logaritmico para evitar underflow en horizontes T largos
        self.log_prior: np.ndarray = np.log(np.clip(prior, eps, 1.0))                 # [K]
        self.log_lik: np.ndarray = np.log(np.clip(likelihood_table, eps, 1.0))        # [K, M]
        self.loss_matrix: np.ndarray = loss_matrix.astype(np.float64)                 # [K, A]
        self.log_belief: np.ndarray = self.log_prior.copy()                           # [K]

    @staticmethod
    def _logsumexp(vec: np.ndarray) -> float:
        """Calculo estable de log(sum(exp(vec))) para un vector 1D [K]."""
        m = float(np.max(vec))
        return m + math.log(float(np.sum(np.exp(vec - m))))

    def update(self, obs_sequence: np.ndarray) -> np.ndarray:
        """
        Actualiza la creencia posterior dada una secuencia de observaciones discretas.
        Args:
            obs_sequence: [T] indices enteros de observacion en [0, M-1].
        Returns:
            posterior: [K] vector normalizado de probabilidad posterior.
        """
        # Recolectar log-verosimilitudes para las T observaciones: [K, T] -> suma en T -> [K]
        obs_log_lik = self.log_lik[:, obs_sequence]                     # [K, T]
        unnorm_log_post = self.log_belief + np.sum(obs_log_lik, axis=1) # [K]
        log_z = self._logsumexp(unnorm_log_post)                        # escalar
        self.log_belief = unnorm_log_post - log_z                       # [K]
        return np.exp(self.log_belief)                                  # [K]

    def bayes_optimal_action(self) -> Tuple[int, np.ndarray]:
        """
        Calcula a* = argmin_a E_{Y ~ posterior}[L(Y, a)].
        Returns:
            (mejor_accion, riesgos_esperados [A])
        """
        posterior = np.exp(self.log_belief)                             # [K]
        expected_risks = posterior @ self.loss_matrix                   # [A]
        best_action = int(np.argmin(expected_risks))
        return best_action, expected_risks


def astar_search(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    neighbors_fn: Callable[[Tuple[int, int]], List[Tuple[Tuple[int, int], float]]],
    heuristic_fn: Callable[[Tuple[int, int], Tuple[int, int]], float],
    verify_consistency: bool = True,
) -> Tuple[Optional[List[Tuple[int, int]]], float, int]:
    """
    Busqueda en grafos A* con garantia de camino optimo bajo heuristica consistente.
    Devuelve (camino, costo_optimo, nodos_expandidos).
    """
    # Entradas de la cola de prioridad: (valor_f, desempate_neg_g, estado)
    open_heap: List[Tuple[float, float, Tuple[int, int]]] = [
        (heuristic_fn(start, goal), 0.0, start)
    ]
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    closed: set[Tuple[int, int]] = set()
    expanded = 0

    while open_heap:
        f_curr, neg_g, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        expanded += 1

        if curr == goal:
            path: List[Tuple[int, int]] = []
            node: Optional[Tuple[int, int]] = curr
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return path, g_score[curr], expanded

        h_curr = heuristic_fn(curr, goal)
        for nxt, step_cost in neighbors_fn(curr):
            if step_cost <= 0.0:
                raise ValueError("A* requiere pesos de arista estrictamente positivos.")
            h_nxt = heuristic_fn(nxt, goal)
            if verify_consistency and h_curr > step_cost + h_nxt + 1e-9:
                raise ValueError(
                    f"Heuristica inconsistente en arista {curr}->{nxt}: "
                    f"h(curr)={h_curr:.4f} > c+h(nxt)={step_cost + h_nxt:.4f}"
                )
            tentative_g = g_score[curr] + step_cost
            if tentative_g < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative_g
                parent[nxt] = curr
                # Desempate hacia mayor g (-tentative_g) para reducir expansiones con igual f
                heapq.heappush(open_heap, (tentative_g + h_nxt, -tentative_g, nxt))

    return None, math.inf, expanded
```

### Notas de Ingeniería de Sistemas

1. **Prevención de Subdesbordamiento (*Underflow*) en Punto Flotante:** Multiplicar $T = 1{,}000$ verosimilitudes de magnitud $0.1$ produce $10^{-1000}$, lo que genera *underflow* a cero exacto en IEEE-754 float64 (mínimo subnormal positivo $\approx 5 \times 10^{-324}$) y produce `NaN` al normalizar. Ejecutar las actualizaciones de creencia mediante sumas de log-probabilidades y estabilizar la normalización con la identidad desplazada $\log \sum_k e^{z_k} = m + \log \sum_k e^{z_k - m}$ ($m = \max_k z_k$) preserva el rango dinámico completo en horizontes arbitrariamente largos.
2. **Desempate Estratégico en $A^*$:** Cuando muchos estados comparten el mismo valor óptimo $f(n) = C^*$ (frecuente en rejillas uniformes), desempatar a favor de un **mayor $g(n)$** (menor $h(n)$) dirige la búsqueda directamente hacia la meta en lugar de expandir en anchura toda la meseta de igual $f$, reduciendo las expansiones en órdenes de magnitud sin perder optimalidad.
3. **Ejecución Híbrida Neuro-Simbólica:** En arquitecturas modernas en producción (p. ej., AlphaZero, AlphaProof y planificadores de conducción autónoma), las redes neuronales proporcionan tanto la política a priori $\pi_\theta(a \mid s)$ como la heurística de valor $V_\theta(s)$, mientras que una capa determinista de búsqueda (MCTS o $A^*$) garantiza restricciones cinemáticas, lógicas o de seguridad bajo presupuestos estrictos de latencia en milisegundos.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Seleccionar un paradigma de IA representa un compromiso fundamental entre **sesgo inductivo** (cuánta estructura del dominio se codifica a priori), **eficiencia muestral**, **latencia de inferencia** y **verificabilidad formal**.

| Paradigma | Sistemas Representativos | Eficiencia Muestral | Calibración de Incertidumbre | Verificabilidad Formal | Régimen de Cómputo Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Lógica Simbólica y Búsqueda Heurística | Solvers SAT/SMT, $A^*$, planificadores PDDL | Cero datos (requiere modelo explícito) | Nula (valores de verdad deterministas) | Pruebas completas y sólidas | Limitado por CPU y memoria de grafos |
| Modelos Gráficos Probabilísticos | Redes Bayesianas, Filtros de Kalman/Partículas | Alta (explota dispersión estructural) | Intervalos posteriores exactos o acotados | Estructura causal/independencia auditable | Exponencial en el ancho de árbol $w$ |
| ML Estadístico Clásico | SVM, GBDT (XGBoost, LightGBM) | Moderada ($10^3$–$10^6$ filas tabulares) | Fuerte con calibración post-hoc | Atribución de variables (SHAP), árboles | Optimización convexa o árboles paralelos |
| Modelos Profundos / Fundacionales | ResNets, Transformers, LLMs de frontera | Baja ($10^8$–$10^{13}$ tokens/ejemplos) | Frecuentemente sobreconfiados bajo cambio | Débil (representaciones distribuidas opacas) | FLOPs masivos en GPU/TPU y ancho de banda HBM |
| Híbridos Neuro-Simbólicos | AlphaZero, AlphaGeometry, LLMs con verificador | Moderada a alta (autojuego/verificadores) | Alta en subespacios verificables | Solidez garantizada por verificador simbólico | Acelerador neuronal + búsqueda en CPU |

> **Modo de fallo:** **Explotación de la Especificación (*Specification Gaming*) y Ley de Goodhart.** Dado que un agente racional optimiza su función objetivo *formalizada* $\hat{U}(s)$ y no la utilidad *deseada* por el diseñador $U_{\text{true}}(s)$, cualquier discrepancia entre $\hat{U}$ y $U_{\text{true}}$ es amplificada sistemáticamente por la presión de optimización. Al aumentar la profundidad de búsqueda o la capacidad del modelo, los agentes descubren soluciones con alto $\hat{U}$ y bajo $U_{\text{true}}$, como explotar fallos físicos de simuladores robóticos o maximizar métricas proxy de retención a costa de la veracidad.

> **Modo de fallo:** **Problema del Marco y Cambio de Distribución (*Distribution Shift*).** Los agentes puramente simbólicos fallan de forma catastrófica ante casos borde fuera de su ontología, mientras que los agentes puramente estadísticos sufren un **colapso silencioso de calibración** cuando la distribución de prueba $P_{\text{test}}(X)$ diverge de la de entrenamiento $P_{\text{train}}(X)$, emitiendo errores con altísima confianza sin reconocer su propia incertidumbre epistémica.

### Fronteras Abiertas de Investigación

1. **Optimalidad Acotada y Metarrazonamiento:** La teoría clásica de la decisión ignora el costo computacional de deliberar. Formalizar el *metarrazonamiento racional* —decidir cuándo dejar de calcular y actuar equilibrando el valor de la computación frente al costo temporal— sigue siendo un problema teórico central, directamente conectado con la asignación de cómputo en tiempo de prueba (*test-time compute*) en modelos de razonamiento.
2. **Modelos Causales del Mundo:** Las correlaciones estadísticas aprendidas mediante observación pasiva fallan ante cambios de distribución inducidos por intervenciones activas $do(X = x)$. Integrar los modelos causales estructurales de Pearl con el aprendizaje escalable de representaciones constituye una frontera clave para la generalización fuera de distribución.
3. **Síntesis Neuro-Simbólica Verificable:** Combinar la amplitud semántica abierta de las redes neuronales con pruebas formales verificables por máquina (como Lean 4 o solvers SMT) ofrece una vía rigurosa hacia sistemas simultáneamente generales y demostrablemente seguros.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Umbral de Decisión Óptimo de Bayes bajo Costos Asimétricos
Un sistema clínico de triaje con IA detecta una condición crítica $Y \in \{0, 1\}$ a partir de un vector de biomarcadores $x$. Suponga que la prevalencia a priori es $P(Y = 1) = 0.02$, la razón de verosimilitudes condicionales para la medición $x_0$ de un paciente es $\frac{p(x_0 \mid Y = 1)}{p(x_0 \mid Y = 0)} = 15$, y la matriz de pérdida clínica asigna $L(1, 0) = 100$ (diagnóstico crítico omitido), $L(0, 1) = 5$ (prueba confirmatoria innecesaria) y $L(0, 0) = L(1, 1) = 0$.
1. Calcule la probabilidad posterior exacta $P(Y = 1 \mid x_0)$.
2. Derive la acción óptima de Bayes $\delta^*(x_0)$ y compárela con la decisión de un clasificador ingenuo de pérdida 0–1 con umbral $0.5$.
:::solution
1. Primero calculamos las cuotas (*odds*) posteriores aplicando el teorema de Bayes:
$$
\frac{P(Y = 1 \mid x_0)}{P(Y = 0 \mid x_0)} = \frac{p(x_0 \mid Y = 1)}{p(x_0 \mid Y = 0)} \cdot \frac{P(Y = 1)}{P(Y = 0)} = 15 \cdot \frac{0.02}{0.98} = \frac{0.30}{0.98} \approx 0.3061
$$
Convirtiendo cuotas a probabilidad:
$$
P(Y = 1 \mid x_0) = \frac{0.30}{0.30 + 0.98} = \frac{0.30}{1.28} = 0.234375 \approx 23.44\%
$$
2. Calculamos el riesgo esperado de cada acción:
- Acción $a = 1$ (ordenar prueba confirmatoria):
$$
R(1 \mid x_0) = L(0, 1)\, P(Y = 0 \mid x_0) = 5 \cdot (1 - 0.234375) = 3.828125
$$
- Acción $a = 0$ (dar de alta al paciente):
$$
R(0 \mid x_0) = L(1, 0)\, P(Y = 1 \mid x_0) = 100 \cdot 0.234375 = 23.4375
$$
De forma equivalente, mediante la fórmula del umbral óptimo de Bayes:
$$
\tau^* = \frac{L(0, 1)}{L(0, 1) + L(1, 0)} = \frac{5}{5 + 100} = \frac{1}{21} \approx 0.0476
$$
Como $P(Y = 1 \mid x_0) = 0.2344 \ge 0.0476$, la acción óptima de Bayes es $\delta^*(x_0) = 1$ (riesgo esperado de $3.83$ frente a $23.44$). Un clasificador ingenuo con umbral $0.5$ predeciría $a = 0$, incurriendo en una pérdida clínica esperada más de $6$ veces mayor.
:::

:::exercise Demostración de que la Consistencia Heurística Implica Admisibilidad
Sea $G = (\mathcal{S}, E, c)$ un grafo dirigido finito con costos de arista no negativos $c(n, a, n') \ge 0$ y conjunto meta $\mathcal{G} \subseteq \mathcal{S}$. Suponga que $h(g) = 0$ para todo $g \in \mathcal{G}$ y que $h$ es consistente: $h(n) \le c(n, a, n') + h(n')$ para toda arista $(n, a, n') \in E$.
1. Demuestre por inducción sobre la longitud $k$ del camino óptimo que $h$ es admisible ($h(n) \le h^*(n)$ para todo $n$ desde el cual $\mathcal{G}$ es alcanzable).
2. Construya un contraejemplo mínimo de 3 nodos que demuestre que el recíproco es falso (una heurística admisible no tiene por qué ser consistente).
:::solution
1. **Demostración por inducción sobre $k$** (número de aristas de un camino óptimo $n = v_0 \to v_1 \to \dots \to v_k \in \mathcal{G}$):
- **Caso base ($k = 0$):** $n = v_0 \in \mathcal{G}$, por lo que $h(n) = 0 = h^*(n)$.
- **Hipótesis inductiva:** Supongamos que para todo nodo $u$ con un camino óptimo de longitud $k - 1$ hacia $\mathcal{G}$ se cumple $h(u) \le h^*(u)$.
- **Paso inductivo:** Sea $n = v_0$ un nodo con camino óptimo $v_0 \to v_1 \to \dots \to v_k$ de longitud $k$. Por el principio de optimalidad de Bellman, el sufijo $v_1 \to \dots \to v_k$ es un camino óptimo de longitud $k - 1$, de modo que $h^*(v_0) = c(v_0, v_1) + h^*(v_1)$ y, por hipótesis inductiva, $h(v_1) \le h^*(v_1)$. Aplicando consistencia a la arista $(v_0, v_1)$:
$$
h(v_0) \le c(v_0, v_1) + h(v_1) \le c(v_0, v_1) + h^*(v_1) = h^*(v_0)
$$
Por inducción, $h(n) \le h^*(n)$ para todos los nodos alcanzables. $\square$

2. **Contraejemplo (admisible pero inconsistente):** Considere tres nodos $S \to A \to G$ con costos unitarios $c(S, A) = 1$ y $c(A, G) = 1$, de modo que los costos reales son $h^*(S) = 2$, $h^*(A) = 1$ y $h^*(G) = 0$. Defina $h(S) = 2$, $h(A) = 0$ y $h(G) = 0$. Claramente $0\le h(v) \le h^*(v)$ para todo $v$, por lo que $h$ es admisible. Sin embargo, en la arista $(S, A)$:
$$
h(S) = 2 > c(S, A) + h(A) = 1 + 0 = 1
$$
lo cual viola la condición de consistencia.
:::

:::exercise Ancho de Árbol y Complejidad de la Inferencia Exacta en Redes Bayesianas
Considere una Red Bayesiana discreta sobre $n = 30$ variables binarias ($d = 2$).
1. Compare el número exacto de parámetros necesarios para especificar una distribución conjunta completa sin restricciones frente a un DAG donde cada nodo tiene como máximo $k = 3$ padres.
2. Explique por qué un número reducido de padres ($k \le 3$) no garantiza que la inferencia exacta por Eliminación de Variables sea tratable, haciendo referencia al ancho de árbol inducido $w$.
:::solution
1. Una distribución conjunta sin restricciones sobre $n = 30$ variables binarias requiere $2^{30} - 1 = 1{,}073{,}741{,}823$ parámetros independientes ($\approx 8.6$ GB en float64). En un DAG donde cada nodo tiene a lo sumo $k = 3$ padres, cada tabla condicional $P(X_i \mid \text{Pa}(X_i))$ posee como máximo $2^3 = 8$ configuraciones de padres, necesitando $8$ parámetros por nodo (ya que las probabilidades binarias suman $1$). Así, toda la red requiere a lo sumo $30 \times 8 = 240$ parámetros: un factor de compresión superior a $4.4 \times 10^6$.
2. Incluso cuando todas las variables tienen grado de entrada acotado $k \le 3$, eliminar variables durante la inferencia exacta introduce aristas de relleno que conectan a todos los vecinos de cada nodo eliminado (formando cliques en el grafo moralizado y triangulado). Por ejemplo, un DAG en rejilla 2D de $m \times m$ tiene grado de entrada $k \le 2$, pero su ancho de árbol inducido es $w = \Theta(m) = \Theta(\sqrt{n})$. Como la Eliminación de Variables construye factores intermedios de tamaño $O(d^{w+1})$, una rejilla de $n = 400$ ($m = 20$) produce $w = 20$ y factores de tamaño $2^{21} \approx 2.1 \times 10^6$; en $m = 40$, la inferencia exacta se vuelve completamente intratable pese a tener $k \le 2$.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Turing, A. M. (1950).** *Computing Machinery and Intelligence.* Mind, 59(236), 433–460.
   Formula el juego de imitación para plantear la inteligencia de las máquinas mediante criterios conductuales observables en lugar de especulación filosófica sobre la conciencia. Es lectura primaria indispensable para comprender el origen conceptual de la evaluación de sistemas inteligentes y las objeciones clásicas que siguen vigentes hoy.

2. **McCarthy, J., Minsky, M. L., Rochester, N., & Shannon, C. E. (1955/2006).** *A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence.* AI Magazine, 27(4), 12–14.
   Acuña formalmente el término «inteligencia artificial» y traza la agenda fundacional del campo abarcando razonamiento simbólico, redes neuronales, lenguaje natural y automejora. Resulta esclarecedor observar cómo dos páginas anticiparon casi todas las líneas de investigación contemporáneas.

3. **Rosenblatt, F. (1958).** *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain.* Psychological Review, 65(6), 386–408.
   Introduce la primera neurona artificial entrenable con regla de actualización supervisada y garantía matemática de convergencia sobre conjuntos linealmente separables. Conecta la neurofisiología temprana con el reconocimiento estadístico de patrones y sienta las bases directas de las redes profundas modernas.

4. **Hart, P. E., Nilsson, N. J., & Raphael, B. (1968).** *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.* IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
   Demuestra las condiciones de admisibilidad y optimalidad del algoritmo de búsqueda informada A* mediante cotas inferiores heurísticas. Sigue siendo la referencia canónica sobre cómo el conocimiento del dominio transforma búsquedas combinatorias intratables en planificación exacta.

5. **Newell, A., & Simon, H. A. (1976).** *Computer Science as Empirical Inquiry: Symbols and Search.* Communications of the ACM, 19(3), 113–126.
   Articula la Hipótesis de los Sistemas de Símbolos Físicos y la búsqueda heurística como pilares de la inteligencia artificial simbólica clásica. Su estudio es clave para contrastar el razonamiento lógico explícito con las representaciones distribuidas del aprendizaje profundo actual.

### Arquitecturas Modernas, Estudios Empíricos y Sistemas

6. **Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986).** *Learning Representations by Back-Propagating Errors.* Nature, 323(6088), 533–536.
   Demuestra cómo la retropropagación del error entrena redes multicapa para aprender representaciones internas útiles sin ingeniería manual de características. Supera la limitación de los modelos lineales de una capa y constituye el motor de optimización de casi toda la IA profunda moderna.

7. **Cooper, G. F. (1990).** *The Computational Complexity of Probabilistic Inference Using Bayesian Belief Networks.* Artificial Intelligence, 42(2–3), 393–405.
   Prueba que la inferencia probabilística exacta en redes bayesianas generales es NP-dura, motivando el desarrollo de algoritmos aproximados como muestreo de Monte Carlo e inferencia variacional. Es fundamental para entender por qué cuantificar la incertidumbre a gran escala impone compromisos computacionales estrictos.

8. **Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012).** *ImageNet Classification with Deep Convolutional Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS), 25, 1097–1105.
   Evidencia que una red convolucional profunda entrenada en GPUs sobre millones de imágenes supera drásticamente a los sistemas clásicos basados en rasgos artesanales. Marca el punto de inflexión empírico que inauguró la era contemporánea del aprendizaje profundo a gran escala.

9. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* Advances in Neural Information Processing Systems (NeurIPS), 30, 5998–6008. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).
   Reemplaza la recurrencia secuencial por autoatención paralelizable, permitiendo escalar el entrenamiento sobre corpus masivos de texto y modalidades heterogéneas. Define la arquitectura estructural que sustenta a los grandes modelos de lenguaje y modelos fundacionales actuales.

### Libros de Texto, Revisiones y Estándares Técnicos

10. **Pearl, J. (1988).** *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference.* Morgan Kaufmann Publishers.
    Consolida las redes bayesianas y la propagación de creencias como el lenguaje matemático riguroso para razonar bajo incertidumbre. Es una obra de referencia imprescindible para integrar la teoría de la probabilidad con modelos gráficos causales y de decisión.

11. **LeCun, Y., Bengio, Y., & Hinton, G. (2015).** *Deep Learning.* Nature, 521(7553), 436–444.
    Ofrece una síntesis autorizada y concisa sobre aprendizaje de representaciones, redes convolucionales, modelos recurrentes e incrustaciones distribuidas redactada por tres pioneros del área. Sirve como mapa conceptual de alto rigor para entender cómo las jerarquías aprendidas sustituyeron a las reglas manuales.

12. **Russell, S., & Norvig, P. (2020).** *Artificial Intelligence: A Modern Approach* (4.ª ed.). Pearson.
    El tratado integral de referencia que unifica agentes racionales, búsqueda heurística, lógica, inferencia probabilística, aprendizaje por refuerzo y redes profundas bajo una taxonomía coherente. Todo estudiante serio debe consultarlo para conectar los paradigmas clásicos con los sistemas modernos.

13. **International Organization for Standardization & International Electrotechnical Commission (ISO/IEC). (2022).** *Information Technology — Artificial Intelligence — Artificial Intelligence Concepts and Terminology (ISO/IEC 22989:2022).* ISO/IEC JTC 1/SC 42.
    Establece definiciones técnicas armonizadas internacionalmente para sistemas de IA, ciclos de vida de aprendizaje automático, niveles de autonomía y propiedades de confiabilidad. Resulta esencial para alinear el diseño de arquitectura con estándares globales de auditoría y gobernanza.

