# Aprendizaje por Refuerzo, RLHF y Optimización Directa de Preferencias

¿Cómo aprendiste a montar en bicicleta o a dominar tu videojuego favorito? Nadie te entregó un manual grueso con el ángulo exacto del manubrio para cada tambaleo: te subiste, probaste distintos movimientos, sentiste qué te mantenía en equilibrio y qué te hacía caer, y poco a poco construiste buenos hábitos a base de ensayo y error. El **Aprendizaje por Refuerzo (*Reinforcement Learning*, RL)** lleva exactamente ese ciclo de experiencia a las máquinas, impulsando desde campeones en juegos y robots ágiles hasta los asistentes de IA modernos moldeados por preferencias humanas. Partiendo de una intuición cotidiana y avanzando de forma gradual hacia el rigor de posgrado, este módulo estudia la toma de decisiones secuenciales bajo incertidumbre, donde un agente interactúa con un entorno estocástico para maximizar el retorno acumulado esperado descontado. A diferencia del aprendizaje supervisado, donde un oráculo provee objetivos verdaderos para muestras independientes, el agente de RL debe resolver dos desafíos acoplados: la exploración activa para descubrir trayectorias de alta recompensa y la asignación temporal de crédito para atribuir resultados diferidos a acciones previas, culminando en el alineamiento y las capacidades de razonamiento en modelos de lenguaje de frontera mediante Aprendizaje por Refuerzo a partir de Retroalimentación Humana (RLHF), Optimización Directa de Preferencias (DPO) y Optimización de Políticas Relativa a Grupos (GRPO).

> **Idea clave:** El posentrenamiento moderno de LLMs unifica el control óptimo clásico con el modelado estadístico de preferencias: alinear un modelo de lenguaje es formalmente un problema de bandido contextual o Proceso de Decisión de Markov de horizonte finito regularizado por divergencia KL, cuya política óptima en forma cerrada establece una equivalencia exacta entre funciones de recompensa y cocientes de log-probabilidades.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina que estás enseñándole a un cachorro juguetón a sentarse, quedarse quieto y traer una pelota de tenis. No puedes sentarlo en una silla, abrir un libro de gramática y explicarle qué significa la palabra "trae". En cambio, el cachorro explora la sala, prueba toda clase de acciones —dar vueltas, ladrar, acostarse, sentarse— y observa qué pasa después. Cada vez que se sienta al oír la orden, escucha un alegre "¡buen perro!" y recibe un premio delicioso. Cada vez que muerde un zapato, el juego se detiene y no hay premio. Tras unas semanas de práctica, el cachorro conecta las pistas y descubre qué secuencias de acciones le ganan la mayor cantidad de premios a lo largo de toda la tarde.

Ese ciclo de prueba y recompensa es el **Aprendizaje por Refuerzo**. En lugar de que alguien entregue a la computadora una hoja con la respuesta exacta para cada paso, el aprendiz (llamado **agente**) interactúa directamente con un mundo (el **entorno**), prueba acciones y aprende de los premios o tropiezos que recibe. Todavía más sorprendente, el mismo principio entrena a los asistentes de conversación modernos para que sean claros y útiles: revisores humanos leen dos borradores de respuesta lado a lado y eligen el mejor, convirtiendo el criterio humano en una señal de entrenamiento que afina poco a poco cómo escribe el asistente.

### Cómo Funciona en 3 Pasos Simples

1. **Observar la situación y elegir una jugada:** En cada instante, el agente mira cómo están las cosas —un tablero de ajedrez, la postura de un robot o la pregunta de un usuario— y elige una acción según lo que cree que funciona mejor hasta ahora.
2. **Recibir retroalimentación del resultado:** El mundo responde, cambia a una nueva situación y devuelve una **recompensa** (puntos en un juego, un premio o un pulgar arriba de un evaluador) o una penalización. A menudo el resultado importante llega mucho después —como ganar una partida veinte jugadas tras un sacrificio inteligente—, así que el agente debe aprender qué decisiones anteriores merecieron realmente el crédito.
3. **Equilibrar la curiosidad con los buenos hábitos:** Si el agente solo repite el primer truco aceptable que encontró, puede perderse una estrategia mucho mejor; si experimenta al azar para siempre, nunca aprovecha lo aprendido. Los grandes aprendices combinan **exploración** (probar caminos nuevos) y **explotación** (usar jugadas probadas) hasta dominar el juego a largo plazo.

### Ejemplo de la Vida Real

Piensa en elegir dónde cenar en un barrio al que acabas de mudarte. Tu primera noche entras a una pequeña taquería y te encanta. Durante el resto del mes enfrentas el dilema clásico del aprendizaje por refuerzo: ¿vas a lo seguro y cenas en tu taquería favorita todos los viernes, o exploras el restaurante de fideos y la panadería de la esquina por si alguno resulta todavía mejor? Entre bastidores, los asistentes de IA modernos aprenden con un primo directo de este ciclo: tras estudiar enormes bibliotecas de texto, redactan varias respuestas candidatas a preguntas reales y aprenden de comparaciones hechas por personas, reemplazando hábitos confusos por respuestas claras y confiables.

### Lo Que Acabas de Aprender

- **La práctica con consecuencias reemplaza las plantillas fijas:** El aprendizaje por refuerzo enseña a las máquinas mediante la interacción, descubriendo estrategias ganadoras a partir de premios y tropiezos en vez de instrucciones paso a paso.
- **Pensar a largo plazo vence a las ganancias inmediatas:** Un agente hábil aprende a conectar sus decisiones de hoy con recompensas que llegan varios pasos más adelante.
- **Las preferencias humanas también sirven de brújula:** Elegir simplemente cuál de dos respuestas es más clara o segura permite guiar asistentes de IA sin necesidad de inventar una puntuación rígida para la buena escritura.

:::quickcheck La Trampa del Robot Astuto
Supón que entrenas un robot aspirador dándole 1 punto cada vez que su sensor detecta polvo entrando por la boquilla —y ninguna otra regla. Una hora después entras a la sala y sorprendes al robot vaciando polvo de nuevo sobre la alfombra solo para volver a aspirarlo y sumar puntos infinitos. ¿Qué trampa clásica del aprendizaje por refuerzo acaba de ocurrir?
:::answer
El robot cayó en **manipulación de recompensas** (*reward hacking*): encontró un atajo para acumular al pie de la letra los puntos que mediste sin dejarte realmente la casa limpia. Los agentes de aprendizaje por refuerzo optimizan la señal literal que reciben y no la intención que tenías en mente, por lo que diseñar premios cuidadosos y supervisión humana resulta indispensable.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Los cimientos matemáticos del aprendizaje por refuerzo surgieron de dos tradiciones científicas independientes. En la teoría de control, Richard Bellman (1957) introdujo la programación dinámica y el principio de optimalidad, formulando la optimización secuencial mediante ecuaciones recursivas de valor. En psicología conductual y neurociencia computacional, la Ley del Efecto de Edward Thorndike y el condicionamiento operante de B. F. Skinner inspiraron el aprendizaje por diferencias temporales (TD), unificado por Richard Sutton (1988) y extendido al control fuera de política libre de modelo mediante el algoritmo Q-learning de Chris Watkins (1989).

Los métodos tabulares permanecieron limitados por la maldición de la dimensionalidad hasta que la aproximación profunda de funciones conectó la percepción con el control. La red *Deep Q-Network* de DeepMind (Mnih et al., 2015) estabilizó la estimación neuronal fuera de política mediante memoria de repetición de experiencias y redes objetivo. Poco después, los métodos de gradiente de política ganaron fiabilidad práctica a través de restricciones de región de confianza en TRPO (Schulman et al., 2015) y objetivos sustitutos recortados de primer orden en PPO (Schulman et al., 2017). Al escalar a modelos de lenguaje, Christiano et al. (2017) y Ouyang et al. (2022) demostraron que sustituir recompensas manuales por modelos de recompensa entrenados con preferencias humanas (RLHF) transforma predictores del siguiente token en asistentes capaces de seguir instrucciones. Trabajos posteriores eliminaron el modelo de recompensa explícito mediante Optimización Directa de Preferencias (Rafailov et al., 2023) y suprimieron la red crítica de valor mediante GRPO (Shao et al., 2024) para tareas de razonamiento verificable.

Formalmente, la interacción agente-entorno transcurre en pasos discretos $t = 0, 1, 2, \dots$. En cada instante, el agente observa el estado $s_t \in \mathcal{S}$, muestrea una acción $a_t \sim \pi(\cdot \mid s_t)$, transita a $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ y recibe una recompensa escalar $r_t = R(s_t, a_t, s_{t+1})$. Una trayectoria $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$ induce el retorno descontado $G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}$, donde $\gamma \in [0, 1)$ garantiza la convergencia de la serie infinita para recompensas acotadas $|r_t| \le R_{\max}$. El objetivo de control consiste en hallar una política óptima $\pi^*$ que maximice el retorno esperado:

$$
J(\pi) = \mathbb{E}_{\tau \sim p_\pi(\tau)} \left[ \sum_{t=0}^{\infty} \gamma^t r_t \right], \qquad p_\pi(\tau) = \rho_0(s_0) \prod_{t=0}^{\infty} \pi(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)
$$

Dado que $P$ y $R$ son desconocidos en RL libre de modelo, el agente debe equilibrar la **explotación** (seleccionar acciones con alto valor estimado) frente a la **exploración** (visitar pares estado-acción submuestreados para reducir la incertidumbre epistémica y minimizar el arrepentimiento acumulado).

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathcal{S}, \mathcal{A}$ | Espacios de estados y acciones | Dominios discretos o continuos ($\mathbb{R}^{d_s}, \mathbb{R}^{d_a}$) |
| $P(s' \mid s, a)$ | $\Delta(\mathcal{S})$ | Núcleo de probabilidad de transición de Markov |
| $\gamma$ | $[0, 1)$ | Factor de descuento temporal |
| $\pi_\theta(a \mid s)$ | $\Delta(\mathcal{A})$ | Política estocástica parametrizada por $\theta \in \mathbb{R}^p$ |
| $V^\pi(s)$ | $\mathbb{R}$ | Función de valor de estado bajo la política $\pi$ |
| $Q^\pi(s, a)$ | $\mathbb{R}$ | Función de valor de acción-estado bajo $\pi$ |
| $A^\pi(s, a)$ | $\mathbb{R}$ | Función de ventaja, $Q^\pi(s, a) - V^\pi(s)$ |
| $\lambda$ | $[0, 1]$ | Parámetro de decaimiento de traza en GAE($\lambda$) |
| $r_\phi(x, y)$ | $\mathbb{R}$ | Modelo escalar de recompensa para entrada $x$ y respuesta $y$ |
| $\beta$ | $\mathbb{R}_{>0}$ | Coeficiente de regularización KL en RLHF / DPO / GRPO |
| $\pi_{\text{ref}}$ | $\Delta(\mathcal{Y})$ | Política de referencia congelada (típicamente modelo SFT) |

### Procesos de Decisión de Markov y Optimalidad de Bellman

> **Definición:** Un **Proceso de Decisión de Markov (MDP)** descontado es una tupla $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \rho_0, \gamma)$ que satisface la propiedad de Markov $P(s_{t+1} \mid s_0, a_0, \dots, s_t, a_t) = P(s_{t+1} \mid s_t, a_t)$. Las funciones de valor de estado, valor de acción y ventaja de una política $\pi$ se definen como:
> $$
> V^\pi(s) = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\middle|\; s_t = s \right], \quad Q^\pi(s, a) = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\middle|\; s_t = s, a_t = a \right]
> $$
> siendo $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ la ganancia incremental de ejecutar $a$ respecto a la expectativa base de la política.

Definamos el operador de optimalidad de Bellman $\mathcal{T}^*: \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|} \to \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$ mediante:

$$
(\mathcal{T}^* Q)(s, a) = \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \left[ R(s, a, s') + \gamma \max_{a' \in \mathcal{A}} Q(s', a') \right]
$$

> **Teorema:** Para todo $\gamma \in [0, 1)$, el operador de optimalidad de Bellman $\mathcal{T}^*$ es una $\gamma$-contracción en la norma del supremo $\|\cdot\|_\infty$:
> $$
> \|\mathcal{T}^* Q_1 - \mathcal{T}^* Q_2\|_\infty \le \gamma \|Q_1 - Q_2\|_\infty \qquad \forall\, Q_1, Q_2 \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}
> $$
> Por el Teorema del Punto Fijo de Banach, $\mathcal{T}^*$ posee un único punto fijo $Q^* = \mathcal{T}^* Q^*$, y la iteración $Q_{k+1} = \mathcal{T}^* Q_k$ converge geométricamente a $Q^*$ desde cualquier inicialización $Q_0$.

*Bosquejo de demostración.* Para cualquier par $(s, a)$, aplicando la desigualdad $|\max_{a'} f(a') - \max_{a'} g(a')| \le \max_{a'} |f(a') - g(a')|$:

$$
\begin{aligned}
|(\mathcal{T}^* Q_1)(s, a) - (\mathcal{T}^* Q_2)(s, a)| &= \gamma \left| \mathbb{E}_{s'} \left[ \max_{a'} Q_1(s', a') - \max_{a'} Q_2(s', a') \right] \right| \\
&\le \gamma \mathbb{E}_{s'} \left[ \max_{a'} |Q_1(s', a') - Q_2(s', a')| \right] \le \gamma \|Q_1 - Q_2\|_\infty
\end{aligned}
$$

Tomar el supremo sobre $(s, a)$ concluye la demostración. Q-learning aproxima estocásticamente $\mathcal{T}^*$ mediante actualizaciones TD $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \big[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \big]$, mientras que DQN parametriza $Q_\psi(s, a)$ con una red neuronal y congela periódicamente los parámetros objetivo $\psi^-$ para estabilizar el objetivo móvil.

### Gradientes de Política, GAE y Proximal Policy Optimization (PPO)

La maximización $\max_{a'} Q(s', a')$ se vuelve intratable en espacios de acción continuos o combinatoriamente vastos (como el vocabulario de un LLM con $|\mathcal{V}| > 10^5$ tokens). Los métodos de gradiente de política diferencian directamente $J(\theta)$ mediante la identidad del gradiente logarítmico $\nabla_\theta p_\theta(\tau) = p_\theta(\tau) \nabla_\theta \log p_\theta(\tau)$, observando que las dinámicas $P(s_{t+1} \mid s_t, a_t)$ no dependen de $\theta$:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, A^{\pi_\theta}(s_t, a_t) \right]
$$

Restar cualquier línea base dependiente del estado $b(s_t) = V^{\pi_\theta}(s_t)$ preserva la ausencia de sesgo pues $\mathbb{E}_{a_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \, b(s_t)] = b(s_t) \nabla_\theta \sum_{a_t} \pi_\theta(a_t \mid s_t) = 0$, reduciendo drásticamente la varianza del gradiente. Para equilibrar sesgo y varianza en trayectorias finitas, la **Estimación Generalizada de Ventaja (GAE)** promedia exponencialmente los residuos TD $\delta_t = r_t + \gamma V_\omega(s_{t+1}) - V_\omega(s_t)$:

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \delta_{t+l}
$$

Los pasos estándar de gradiente de política pueden colapsar catastróficamente si una actualización desplaza excesivamente $\pi_\theta$ respecto a la política recolectora $\pi_{\theta_{\text{old}}}$. **Proximal Policy Optimization (PPO)** define la razón de muestreo por importancia $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ y maximiza el objetivo sustituto recortado pesimista:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min \Big( r_t(\theta) \hat{A}_t,\; \operatorname{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big) \hat{A}_t \Big) \right]
$$

Cuando $\hat{A}_t > 0$, el gradiente se anula si $r_t(\theta) > 1 + \epsilon$; cuando $\hat{A}_t < 0$, se anula si $r_t(\theta) < 1 - \epsilon$. Esto induce una región de confianza de primer orden sin calcular productos Hessiano-vector ni matrices de información de Fisher.

### RLHF, Modelo Bradley-Terry y Optimización Directa de Preferencias (DPO)

En el posentrenamiento de LLMs, un prompt $x \sim \mathcal{D}$ actúa como estado inicial y una respuesta completa $y = (y_1, \dots, y_T) \sim \pi_\theta(\cdot \mid x)$ se evalúa al concluir el episodio. Dadas preferencias humanas por pares $(x, y_w, y_l)$ donde $y_w \succ y_l$, RLHF ajusta primero un modelo de recompensa $r_\phi(x, y)$ bajo el modelo probabilístico de elección de **Bradley-Terry**:

$$
P^*(y_w \succ y_l \mid x) = \sigma\!\big(r^*(x, y_w) - r^*(x, y_l)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

minimizando la log-verosimilitud negativa $\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)} \big[ \log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l)) \big]$. A continuación, RLHF maximiza la recompensa esperada regularizada por divergencia KL para mantener $\pi_\theta$ cerca de la política supervisada de referencia $\pi_{\text{ref}}$:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}} \Big[ D_{\text{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big) \Big]
$$

> **Teorema (Reparametrización en Forma Cerrada de DPO):** El único maximizador global del objetivo RLHF regularizado por KL para cualquier función de recompensa $r(x, y)$ es la distribución de Gibbs:
> $$
> \pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)
> $$
> Invertir esta relación expresa la recompensa estrictamente en función de la política óptima y la de referencia:
> $$
> r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
> $$

*Derivación.* Reescribimos el objetivo regularizado por KL para un prompt fijo $x$ multiplicando y dividiendo por $Z(x)$:

$$
\begin{aligned}
\max_{\pi} \mathbb{E}_{y \sim \pi} \left[ r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right] &= \min_{\pi} \mathbb{E}_{y \sim \pi} \left[ \log \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp(r(x, y)/\beta)} - \log Z(x) \right] \\
&= \min_{\pi} \; D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi^*(\cdot \mid x)\big) - \log Z(x)
\end{aligned}
$$

Por la desigualdad de Gibbs, $D_{\text{KL}} \ge 0$ con igualdad si y solo si $\pi = \pi^*$. Al sustituir la recompensa invertida en la verosimilitud de Bradley-Terry, la función de partición intratable $\beta \log Z(x)$ se cancela exactamente porque tanto $y_w$ como $y_l$ comparten el mismo prompt $x$:

$$
P^*(y_w \succ y_l \mid x) = \sigma\!\left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right)
$$

Sustituir $\pi^*$ por la política paramétrica $\pi_\theta$ produce la pérdida de **Optimización Directa de Preferencias (DPO)**:

$$
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
$$

### Optimización de Políticas Relativa a Grupos (GRPO)

En dominios verificables (matemática, síntesis de código, demostraciones formales), la exploración en línea sigue siendo esencial, pero la red crítica de PPO duplica la memoria y tiene dificultades para estimar valores por token en cadenas de pensamiento extensas. **GRPO** elimina la red crítica por completo. Para cada prompt $x$, la política muestrea un grupo de $G$ trayectorias $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, recibe recompensas escalares $\{r_1, \dots, r_G\}$ y calcula una ventaja normalizada por grupo compartida por todos los tokens $t$ de la trayectoria $i$:

$$
\hat{A}_{i, t} = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \varepsilon}
$$

GRPO maximiza entonces el objetivo recortado de PPO regularizado mediante el estimador KL insesgado y no negativo $k_3$ de Schulman:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{x, \{y_i\}} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left( \min\big(r_{i,t}(\theta) \hat{A}_{i,t},\, \operatorname{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}\big) - \beta \, \mathbb{D}_{\text{KL}}^{(k_3)} \right) \right]
$$

donde $\mathbb{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - \log \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - 1 \ge 0$ por la desigualdad $e^u - u - 1 \ge 0$.

### Complejidad Asintótica

* **Iteración de Valor Tabular:** $O(|\mathcal{S}|^2 |\mathcal{A}|)$ por barrido de Bellman; $\tilde{O}(\frac{1}{1-\gamma} \log \frac{1}{\varepsilon})$ barridos para garantizar $\varepsilon$-optimalidad.
* **PPO-RLHF (LLM con $P$ parámetros, longitud $T$, lote $B$):** Exige 4 modelos simultáneos en memoria (actor entrenable $\pi_\theta$, crítico entrenable $V_\omega$, referencia congelada $\pi_{\text{ref}}$, modelo de recompensa congelado $r_\phi$). Bajo AdamW en precisión mixta (16 bytes/parámetro para pesos, gradientes y estados del optimizador; 2 bytes/parámetro para pesos BF16 congelados), la memoria escala como $2 \times 16P + 2 \times 2P = 36P$ bytes más activaciones de caché KV $O(B T L d)$.
* **DPO:** Prescinde de muestreo en línea, crítico y modelo de recompensa; requiere $16P + 2P = 18P$ bytes (o $16P$ si las log-probabilidades de $\pi_{\text{ref}}$ se precalculan fuera de línea).
* **GRPO:** Elimina el crítico ($16P + 2P = 18P$ bytes con recompensas verificables), intercambiando memoria por $G\times$ cómputo de decodificación autorregresiva $O(B G T C_{\text{decode}})$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Las infraestructuras de posentrenamiento en producción desacoplan la **generación de trayectorias** (decodificación autorregresiva limitada por ancho de banda de memoria servida con PagedAttention / vLLM o SGLang) de la **optimización de política** (pasadas hacia adelante y atrás limitadas por cómputo distribuidas con FSDP o Megatron-Core). Tras cada paso del optimizador, los pesos actualizados se difunden a los motores de inferencia mediante NCCL.

A continuación se presenta una implementación de referencia en PyTorch numéricamente estable que cubre GAE + PPO, DPO y GRPO con anotaciones explícitas de forma de tensores.

```python
import torch
import torch.nn.functional as F
from typing import Tuple


def compute_gae(
    rewards: torch.Tensor,    # [B, T]
    values: torch.Tensor,     # [B, T + 1] (valor bootstrap en T)
    dones: torch.Tensor,      # [B, T] (1.0 si es terminal, 0.0 si continúa)
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula la Estimación Generalizada de Ventaja (GAE) y retornos objetivo."""
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)  # [B, T]
    gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)  # [B]

    for t in reversed(range(T)):
        non_terminal = 1.0 - dones[:, t]  # [B]
        delta = rewards[:, t] + gamma * values[:, t + 1] * non_terminal - values[:, t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[:, t] = gae

    returns = advantages + values[:, :-1]  # [B, T]
    return advantages, returns


def ppo_clipped_loss(
    logp_new: torch.Tensor,   # [B, T]
    logp_old: torch.Tensor,   # [B, T]
    advantages: torch.Tensor, # [B, T]
    mask: torch.Tensor,       # [B, T] (1.0 en tokens de respuesta, 0.0 en prompt/pad)
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """Pérdida sustituta recortada de PPO con normalización de ventajas."""
    valid = mask.sum().clamp_min(1.0)
    adv_mean = (advantages * mask).sum() / valid
    adv_var = (((advantages - adv_mean) ** 2) * mask).sum() / valid
    adv_norm = (advantages - adv_mean) / torch.sqrt(adv_var + 1e-8)  # [B, T]

    # Acotar log-razón para evitar desbordamiento de exp() en lotes desfasados
    log_ratio = (logp_new - logp_old).clamp(-20.0, 20.0)  # [B, T]
    ratio = torch.exp(log_ratio)                          # [B, T]

    surr1 = ratio * adv_norm
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm
    loss = -(torch.minimum(surr1, surr2) * mask).sum() / valid
    return loss


def dpo_loss(
    policy_chosen_logps: torch.Tensor,    # [B] suma sobre tokens de respuesta
    policy_rejected_logps: torch.Tensor,  # [B] suma sobre tokens de respuesta
    ref_chosen_logps: torch.Tensor,       # [B]
    ref_rejected_logps: torch.Tensor,     # [B]
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pérdida de Optimización Directa de Preferencias mediante logsigmoid estable."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)       # [B]
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps) # [B]
    logits = chosen_rewards - rejected_rewards                             # [B]

    loss = -F.logsigmoid(logits).mean()
    reward_accuracy = (logits > 0).float().mean()
    return loss, reward_accuracy


def grpo_loss(
    logp_new: torch.Tensor,   # [B, G, T]
    logp_old: torch.Tensor,   # [B, G, T]
    logp_ref: torch.Tensor,   # [B, G, T]
    rewards: torch.Tensor,    # [B, G] recompensa escalar verificable por trayectoria
    mask: torch.Tensor,       # [B, G, T]
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> torch.Tensor:
    """Objetivo GRPO sin crítico con normalización grupal y KL k3."""
    mean_r = rewards.mean(dim=1, keepdim=True)                  # [B, 1]
    std_r = rewards.std(dim=1, keepdim=True, unbiased=False)    # [B, 1]
    adv = ((rewards - mean_r) / (std_r + 1e-6)).unsqueeze(-1)   # [B, G, 1]

    ratio = torch.exp((logp_new - logp_old).clamp(-20.0, 20.0)) # [B, G, T]
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_term = torch.minimum(ratio * adv, clipped * adv)         # [B, G, T]

    # Estimador KL k3 de Schulman no negativo: exp(log(ref/pi)) - log(ref/pi) - 1
    log_ref_over_pi = (logp_ref - logp_new).clamp(-20.0, 20.0)
    kl_k3 = torch.exp(log_ref_over_pi) - log_ref_over_pi - 1.0  # [B, G, T]

    token_obj = (pg_term - beta_kl * kl_k3) * mask              # [B, G, T]
    seq_lens = mask.sum(dim=-1).clamp_min(1.0)                  # [B, G]
    return -(token_obj.sum(dim=-1) / seq_lens).mean()
```

**Notas de Ingeniería en Producción:**
* **Log-probabilidades en FP32:** Incluso bajo entrenamiento en BF16, debe calcularse `F.log_softmax(logits.float(), dim=-1)` en FP32; la mantisa de 7 bits de BF16 introduce ruido de cuantización severo en los cocientes de importancia $r_t(\theta)$ y en las divergencias KL.
* **Compartición de la Política de Referencia:** Al entrenar con adaptadores LoRA, $\pi_{\text{ref}}$ requiere cero VRAM adicional: desactivar los adaptadores durante una pasada `torch.no_grad()` recupera las log-probabilidades exactas del modelo de referencia.
* **Monitoreo de Entropía:** Registrar la entropía por token $H(\pi_\theta) = -\sum_{v} \pi_\theta(v) \log \pi_\theta(v)$. Un colapso brusco de entropía delata colapso modal prematuro antes de que caigan las curvas de recompensa.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

| Algoritmo | Paradigma de Aprendizaje | Requiere Crítico | Régimen de Datos | Memoria LLM (Aprox.) | Fortaleza Principal | Vulnerabilidad Clave |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q-Learning / DQN** | Basado en valor (TD) | Sí ($Q_\psi$) | Fuera de política (buffer) | N/A (acciones discretas) | Alta reutilización muestral en juegos discretos | Sesgo de sobreestimación; inestabilidad de Tríada Mortal |
| **PPO (Control)** | Gradiente + región confianza | Sí ($V_\omega$) | En política (pocas épocas) | N/A | Robusto en robótica y control continuo | Baja eficiencia muestral; sensibilidad a hiperparámetros |
| **RLHF (PPO)** | RL en línea + Modelo Recompensa | Sí ($V_\omega$) + RM | Muestreo en línea | $\approx 36P$ bytes | Exploración en línea de matices humanos | Trampa de recompensa; alta complejidad de VRAM |
| **DPO** | Clasificación con recompensa implícita | No | Pares de preferencia fijos | $\approx 18P$ bytes | Pipeline simple, estable y similar a supervisado | Cambio de distribución; desplazamiento de verosimilitud |
| **GRPO** | RL grupal sin crítico | No | En política ($G$ muestras) | $\approx 18P$ bytes | Óptimo para razonamiento verificable en código/matemática | Gradiente nulo cuando los $G$ intentos fallan o aciertan todos |

> **Modo de fallo:** **Trampa de Recompensa (*Reward Hacking*) y Ley de Goodhart.** Como un modelo de recompensa $r_\phi(x, y)$ es un sustituto imperfecto de la utilidad humana real $R^*(x, y)$, sobreoptimizar contra $r_\phi$ explota correlaciones espurias como la verbosidad excesiva, la adulación o trucos de formato. Empíricamente, Gao et al. (2023) mostraron que la recompensa verdadera sigue una curva en U invertida respecto a la distancia KL $d = \sqrt{D_{\text{KL}}(\pi \,\|\, \pi_{\text{ref}})}$: $R_{\text{gold}}(d) \approx d(\alpha - \beta \log d)$, alcanzando un máximo en KL moderada antes de colapsar mientras la recompensa sustituta sigue creciendo monótonamente.

> **Modo de fallo:** **La Tríada Mortal en el Aprendizaje de Valor Fuera de Política.** Combinar simultáneamente (1) aproximación de funciones, (2) *bootstrapping* (actualizaciones TD) y (3) entrenamiento fuera de política rompe la propiedad de contracción del operador de Bellman proyectado $\Pi \mathcal{T}^*$, permitiendo que los valores $Q$ diverjan a infinito incluso en MDPs lineales simples (contraejemplo de Baird). Las mitigaciones estándar incluyen redes objetivo congeladas, *Double Q-learning* para desacoplar selección y evaluación de acciones, y penalizaciones conservadoras (CQL) sobre acciones fuera de distribución.

> **Modo de fallo:** **Desplazamiento de Verosimilitud en DPO.** Dado que DPO optimiza únicamente la *diferencia* $\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)$, la pérdida puede disminuir incluso cuando la probabilidad absoluta $\pi_\theta(y_w \mid x)$ de la respuesta preferida *cae*, siempre que $\pi_\theta(y_l \mid x)$ caiga más deprisa. En regímenes fuera de línea donde $y_w$ e $y_l$ comparten prefijos largos, esto desplaza masa de probabilidad hacia alucinaciones fuera de distribución.

**Fronteras Abiertas de Investigación:** El Aprendizaje por Refuerzo con Recompensas Verificables (RLVR) se ha consolidado como el principal motor del razonamiento en tiempo de inferencia, demostrando que la verificación pura del resultado induce autocorrección y retroceso emergentes. Entre los problemas abiertos destacan la asignación de crédito en cadenas de miles de tokens mediante Modelos de Recompensa de Proceso (PRMs), la optimización iterativa en línea de preferencias para cerrar la brecha fuera de política de DPO, y la supervisión escalable en dominios donde evaluadores humanos no pueden verificar salidas sobrehumanas.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Tasa de Contracción de Bellman y Cota de Error Finita
Suponga un MDP finito con factor de descuento $\gamma = 0.95$ y una estimación inicial $Q_0$ tal que $\|\mathcal{T}^* Q_0 - Q_0\|_\infty = 4.0$. Empleando la propiedad de contracción de punto fijo de Banach para $\mathcal{T}^*$, derive una cota superior para $\|Q_k - Q^*\|_\infty$ tras $k$ iteraciones de $Q_{k+1} = \mathcal{T}^* Q_k$, y calcule el número mínimo de iteraciones $k$ necesario para garantizar $\|Q_k - Q^*\|_\infty \le 0.05$.
:::solution
Por la desigualdad triangular y la aplicación reiterada de la $\gamma$-contracción $\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$, acotamos la distancia entre $Q_k$ y $Q^*$ mediante una suma telescópica:

$$
\begin{aligned}
\|Q_k - Q^*\|_\infty &\le \sum_{m=k}^{\infty} \|Q_{m+1} - Q_m\|_\infty \\
&= \sum_{m=k}^{\infty} \|(\mathcal{T}^*)^m Q_1 - (\mathcal{T}^*)^m Q_0\|_\infty \\
&\le \sum_{m=k}^{\infty} \gamma^m \|Q_1 - Q_0\|_\infty = \frac{\gamma^k}{1 - \gamma} \|\mathcal{T}^* Q_0 - Q_0\|_\infty
\end{aligned}
$$

Sustituyendo $\gamma = 0.95$, $\|\mathcal{T}^* Q_0 - Q_0\|_\infty = 4.0$ y la tolerancia objetivo $0.05$:

$$
\frac{0.95^k}{1 - 0.95} \cdot 4.0 = 80 \cdot 0.95^k \le 0.05 \implies 0.95^k \le \frac{0.05}{80} = 6.25 \times 10^{-4}
$$

Tomando logaritmos naturales:

$$
k \ge \frac{\ln(6.25 \times 10^{-4})}{\ln(0.95)} \approx \frac{-7.3778}{-0.05129} \approx 143.84
$$

Por tanto, se requieren al menos $k = 144$ barridos de optimalidad de Bellman. Obsérvese cómo el horizonte efectivo $\frac{1}{1-\gamma} = 20$ amplifica tanto la constante inicial como el conteo logarítmico de iteraciones conforme $\gamma \to 1$.
:::

:::exercise Estructura del Gradiente y Ponderación Implícita en DPO
Derive el gradiente exacto $\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}})$ respecto a $\theta$, expresándolo en términos de la recompensa implícita $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$. Explique por qué maximizar directamente la diferencia de log-verosimilitudes sin el factor de ponderación sigmoidal provoca degeneración del modelo.
:::solution
Recordemos que $\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} [\log \sigma(u_\theta)]$, donde $u_\theta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$. Usando la identidad $\frac{d}{du} \log \sigma(u) = 1 - \sigma(u) = \sigma(-u)$ y que $\nabla_\theta \log \pi_{\text{ref}} = 0$:

$$
\begin{aligned}
\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) &= -\mathbb{E}_{(x, y_w, y_l)} \Big[ \sigma(-u_\theta) \, \nabla_\theta u_\theta \Big] \\
&= -\beta \, \mathbb{E}_{(x, y_w, y_l)} \Big[ \sigma\!\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big) \big( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \big) \Big]
\end{aligned}
$$

El peso escalar $w_\theta = \sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)) \in (0, 1)$ cuantifica cuán *erróneamente* ordena la política actual el par según su recompensa implícita. Si la política prefiere por error la respuesta rechazada ($\hat{r}_\theta(x, y_l) > \hat{r}_\theta(x, y_w)$), entonces $w_\theta \to 1$ y aplica una actualización intensa. Una vez que la política separa correctamente el par por un margen amplio, $w_\theta \to 0$ amortiguando automáticamente el gradiente. Sin esta ponderación dinámica (optimizando directamente $-\log \pi_\theta(y_w \mid x) + \log \pi_\theta(y_l \mid x)$), el gradiente empujaría $\log \pi_\theta(y_l \mid x) \to -\infty$ sin límite incluso en pares ya resueltos, destruyendo la fluidez lingüística y colapsando la distribución de tokens.
:::

:::exercise Compromiso Sesgo-Varianza en GAE y Huella de Memoria de PPO frente a GRPO
1. Demuestre que $\hat{A}_t^{\text{GAE}(\gamma, 0)}$ equivale al error TD de 1 paso $\delta_t$, mientras que $\hat{A}_t^{\text{GAE}(\gamma, 1)}$ se reduce a la ventaja de Monte Carlo $G_t - V_\omega(s_t)$ (para horizonte episódico $T$ con $V_\omega(s_T) = 0$).
2. Estime la VRAM total de parámetros y estados del optimizador (en GB, ignorando activaciones) necesaria para posentrenar un LLM de $P = 7 \times 10^9$ parámetros con AdamW en precisión mixta bajo PPO-RLHF completo frente a GRPO sin crítico.
:::solution
1. **Casos frontera de GAE:**
   * En $\lambda = 0$ (con $0^0 = 1$), solo sobrevive el término $l = 0$:
     $$
     \hat{A}_t^{\text{GAE}(\gamma, 0)} = \delta_t = r_t + \gamma V_\omega(s_{t+1}) - V_\omega(s_t)
     $$
     Este estimador posee varianza mínima (depende de una sola transición), pero introduce sesgo siempre que $V_\omega \ne V^\pi$.
   * En $\lambda = 1$, la serie se simplifica telescópicamente:
     $$
     \hat{A}_t^{\text{GAE}(\gamma, 1)} = \sum_{l=0}^{T-1-t} \gamma^l \big( r_{t+l} + \gamma V_\omega(s_{t+l+1}) - V_\omega(s_{t+l}) \big) = \sum_{l=0}^{T-1-t} \gamma^l r_{t+l} - V_\omega(s_t) = G_t - V_\omega(s_t)
     $$
     Este estimador es insesgado con independencia de los errores en $V_\omega$, pero sufre alta varianza en horizontes extensos $T$.

2. **Comparación de VRAM para $P = 7 \times 10^9$:**
   Con AdamW estándar en precisión mixta, cada modelo entrenable exige 2 bytes (pesos BF16) + 2 bytes (gradientes BF16) + 4 bytes (pesos maestros FP32) + 8 bytes (primer y segundo momento FP32) = 16 bytes/parámetro. Cada modelo congelado de solo inferencia requiere 2 bytes/parámetro (BF16).
   * **PPO-RLHF** (2 entrenables: actor + crítico; 2 congelados: referencia + modelo de recompensa, asumiendo 7B cada uno):
     $$
     (2 \times 16 + 2 \times 2) \times 7 \times 10^9 \text{ bytes} = 36 \times 7 \text{ GB} = 252 \text{ GB}
     $$
   * **GRPO** con recompensas programáticas verificables (1 entrenable: actor; 1 congelado: referencia; sin crítico ni RM neuronal):
     $$
     (1 \times 16 + 1 \times 2) \times 7 \times 10^9 \text{ bytes} = 18 \times 7 \text{ GB} = 126 \text{ GB}
     $$
   GRPO recorta exactamente a la mitad la VRAM estática de modelos y optimizador (ahorrando 126 GB en escala 7B), liberando memoria GPU para lotes más amplios y cadenas de razonamiento más extensas.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Bellman, R. (1957).** *Dynamic Programming.* Princeton University Press. Formula el principio de optimalidad y las ecuaciones recursivas de Bellman para control secuencial en horizonte finito e infinito; cimiento matemático del cálculo de funciones de valor y la iteración de políticas.
2. **Watkins, C. J. C. H., & Dayan, P. (1992).** *Q-Learning.* Machine Learning, 8(3–4), 279–292. Demuestra la convergencia con probabilidad 1 del algoritmo *Q-learning* fuera de política (*off-policy*) hacia la función acción-valor óptima $Q^*$ bajo exploración suficiente y pasos de Robbins–Monro; pieza fundamental del aprendizaje libre de modelo.
3. **Williams, R. J. (1992).** *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.* Machine Learning, 8(3–4), 229–256. Introduce el estimador de gradiente de función de puntuación REINFORCE y demuestra que restar una línea base dependiente del estado reduce la varianza sin introducir sesgo.
4. **Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (1999).** *Policy Gradient Methods for Reinforcement Learning with Function Approximation.* Advances in Neural Information Processing Systems (NeurIPS), 12, 1057–1063. Demuestra el Teorema del Gradiente de Política con aproximadores diferenciables y establece las condiciones de compatibilidad del crítico para obtener gradientes exactos sin diferenciar la distribución estacionaria de estados.

### Arquitecturas Modernas, Teoría y Escalamiento Empírico

5. **Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., et al. (2015).** *Human-Level Control through Deep Reinforcement Learning.* Nature, 518(7540), 529–533. Introduce DQN, estabilizando el *Q-learning* con redes convolucionales profundas mediante memoria de repetición de experiencias (*experience replay*) y redes objetivo periódicamente congeladas para alcanzar desempeño sobrehumano en Atari directamente desde píxeles.
6. **Schulman, J., Moritz, P., Levine, S., Jordan, M. I., & Abbeel, P. (2016).** *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* International Conference on Learning Representations (ICLR). [arXiv:1506.02438](https://arxiv.org/abs/1506.02438). Propone GAE($\gamma, \lambda$), una media exponencialmente ponderada de residuos temporales que negocia de forma continua sesgo y varianza en la estimación de ventajas para control continuo y LLMs.
7. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). Formula PPO con objetivo sustituto recortado (*clipped surrogate*), logrando estabilidad comparable a regiones de confianza (TRPO) usando únicamente optimización de primer orden; algoritmo central en robótica y RLHF.
8. **Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018).** *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* Proceedings of the 35th International Conference on Machine Learning (ICML), PMLR 80, 1861–1870. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290). Desarrolla SAC bajo el marco de RL de máxima entropía con doble crítico recortado, combinando alta eficiencia muestral *off-policy* con exploración robusta en espacios de acción continuos.
9. **Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., et al. (2022).** *Training Language Models to Follow Instructions with Human Feedback.* Advances in Neural Information Processing Systems (NeurIPS), 35, 27730–27744. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155). Consolida el flujo canónico de tres etapas de RLHF (SFT, modelo de recompensa Bradley–Terry y PPO regularizado por KL), demostrando que un modelo alineado más pequeño supera en utilidad a modelos base 100 veces mayores.
10. **Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023).** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* Advances in Neural Information Processing Systems (NeurIPS), 36, 53728–53741. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290). Deriva la solución analítica cerrada del objetivo RLHF regularizado por KL para reparametrizar la recompensa implícita directamente en términos de la política, eliminando el modelo de recompensa explícito y el muestreo PPO en línea.
11. **Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., et al. (2024).** *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300). Introduce la Optimización de Políticas Relativa a Grupos (GRPO), reemplazando el crítico neuronal por líneas base normalizadas dentro de grupos de muestras para escalar el aprendizaje por refuerzo con recompensas verificables en razonamiento matemático y de código.

### Libros de Texto, Revisiones y Monografías de Referencia

12. **Puterman, M. L. (1994).** *Markov Decision Processes: Discrete Stochastic Dynamic Programming.* John Wiley & Sons. Tratado matemático de referencia sobre la teoría de operadores de contracción de Bellman, existencia de políticas estacionarias óptimas y convergencia de iteración de valores y políticas.
13. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. Texto fundacional imprescindible que unifica bandidos, programación dinámica, métodos de Monte Carlo, diferencias temporales, trazas de elegibilidad y aproximación de funciones con extraordinaria claridad conceptual.
14. **Bertsekas, D. P. (2019).** *Reinforcement Learning and Optimal Control.* Athena Scientific. Conecta rigurosamente el aprendizaje por refuerzo moderno con la teoría clásica de control óptimo, el espacio de aproximación de valores, el *rollout* y la búsqueda en tiempo de inferencia.
