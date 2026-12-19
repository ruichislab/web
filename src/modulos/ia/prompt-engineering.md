# Ingeniería de Prompts y Razonamiento en Tiempo de Inferencia

¿Alguna vez le pediste ayuda a un asistente de IA y recibiste una respuesta genérica y poco útil, mientras otra persona le hace una pregunta ligeramente mejor a la misma herramienta y obtiene resultados sorprendentes? La diferencia es la **ingeniería de prompts**: la habilidad práctica de comunicarte con claridad con la IA para que entienda tu meta, adopte el tono adecuado y resuelva problemas complejos con cuidado. Esta lección comienza con hábitos sencillos y sin matemáticas que cualquiera puede aplicar hoy mismo, y avanza progresivamente hasta la teoría formal, los algoritmos de razonamiento y las técnicas de investigación que llevan a los modelos modernos al límite.

> **Idea clave:** Un Transformer de profundidad fija asigna una cantidad constante de cómputo secuencial por cada token emitido. Generar tokens explícitos de razonamiento intermedio externaliza la memoria de trabajo hacia la caché de claves y valores (KV cache), elevando redes neuronales de profundidad acotada desde circuitos de umbral de profundidad constante ($\mathsf{TC}^0$) hasta cómputo secuencial polinomialmente acotado.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina que contratas a un **practicante brillante en su primer día de oficina**. Esta persona ha leído millones de libros, domina decenas de idiomas y escribe a toda velocidad, pero todavía no te conoce, no sabe quiénes son tus clientes y no puede leerte la mente.

Si pasas frente a su escritorio y dices al vuelo *"Escríbeme un informe para el viernes"*, recibirás un documento genérico y algo desenfocado. No porque el practicante sea incapaz, sino porque tus instrucciones omitieron todo lo importante. Ahora imagina que le entregas una guía breve: para quién es el informe, qué tono debe usar, dos ejemplos de informes pasados que te gustaron y una indicación clara: *"Primero ordena los datos clave, verifica las cifras y recién después redacta el resumen final."* De pronto, exactamente el mismo practicante entrega un trabajo que parece hecho por un colega con años de experiencia.

En eso consiste realmente la ingeniería de prompts. No estás reprogramando ni entrenando de nuevo a la IA. Simplemente estás guiando lo que ya sabe mediante contexto claro, ejemplos concretos y espacio para pensar un problema paso a paso.

### Cómo Funciona en 3 Pasos Simples

1. **Define el rol, la meta y el formato:** Dile al asistente a quién está ayudando, qué resultado buscas y cómo debe entregarlo (por ejemplo, una lista de cinco puntos, un correo breve de tres frases o una tabla comparativa). Unos límites claros eliminan de inmediato el relleno vago.
2. **Muestra uno o dos ejemplos en lugar de solo describir:** Las personas aprenden mucho más rápido con ejemplos, y los asistentes de IA también. Incluir una pequeña muestra del estilo o la estructura exacta que prefieres alinea al asistente con mucha más precisión que un párrafo largo lleno de adjetivos abstractos.
3. **Pídele pensar paso a paso en tareas difíciles:** Cuando una consulta implica planificación, lógica o varias piezas a la vez, pedirle a la IA que desarrolle su razonamiento paso a paso equivale a darle una hoja de borrador. Resolver cada etapa en orden evita respuestas apresuradas y hace que cualquier error sea fácil de detectar.

### Ejemplo de la Vida Real

Supón que tienes una entrevista de trabajo importante la próxima semana y quieres practicar con un asistente de IA. Si escribes *"Ayúdame a prepararme para una entrevista"*, probablemente recibirás la misma lista genérica de diez consejos que aparece en cualquier página web.

En cambio, prueba un prompt estructurado: *"Actúa como una gerente de contratación amable que me entrevista para un puesto de líder de operaciones con clientes en una empresa mediana de software. Hazme una pregunta realista a la vez, espera mi respuesta y luego dame dos cosas: un punto fuerte de lo que dije y una forma concreta de mejorarlo. Antes de tu primera pregunta, dime las tres habilidades que vas a evaluar."* En segundos, el asistente pasa de ser un buscador genérico a convertirse en un entrenador personalizado, usando exactamente el mismo modelo, solo mejor guiado.

### Lo Que Acabas de Aprender

- **Las instrucciones claras desbloquean capacidad real:** Un buen prompt no modifica el modelo; simplemente orienta su conocimiento hacia lo que necesitas.
- **Los ejemplos superan a las descripciones vagas:** Añadir una o dos muestras breves de tu formato o tono preferido mejora drásticamente la calidad y consistencia.
- **Pensar paso a paso funciona como una hoja de borrador:** Darle espacio al asistente para dividir un problema complejo en partes pequeñas produce respuestas mucho más fiables que exigir una solución instantánea en una sola línea.

:::quickcheck Cómo Arreglar una Petición Vaga
Carlos quiere que un asistente de IA le ayude a ahorrar dinero cada mes, así que escribe: "Arregla mi presupuesto". El asistente le responde con consejos genéricos como "prepara café en casa" y "cancela suscripciones". ¿Qué dos detalles podría añadir Carlos para obtener un plan realmente útil?
:::answer
Podría compartir su contexto real (sus ingresos mensuales, gastos fijos y meta de ahorro) y especificar el formato que desea (por ejemplo: "Organiza un presupuesto mensual realista en cinco categorías y dame tres pasos concretos para revisar primero mis mayores gastos variables"). Dar contexto real y un formato claro sustituye de inmediato los consejos genéricos por un plan a medida.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Antes de 2020, adaptar una representación lingüística preentrenada a una tarea específica exigía ajuste fino basado en gradientes sobre todo o parte del vector de parámetros $\theta \in \mathbb{R}^P$. Este paradigma cambió cuando Brown et al. (2020) observaron que los Transformers autorregresivos suficientemente grandes exhiben **Aprendizaje en Contexto (*In-Context Learning*, ICL)**: condicionar la generación sobre una secuencia de $k$ ejemplos entrada-salida $S_k = \{(x_i, y_i)\}_{i=1}^k$ seguida de una consulta $x_{\text{query}}$ induce adaptación a la tarea únicamente a través de la dinámica de activaciones en la pasada hacia adelante.

Sin embargo, el prompting estándar de cero o pocos disparos (*zero-shot* y *few-shot*) se estancaba drásticamente en aritmética multipaso, manipulación simbólica y planificación algorítmica. Wei et al. (2022) demostraron que anteponer demostraciones con derivaciones intermedias en lenguaje natural —**Cadena de Pensamiento (*Chain-of-Thought*, CoT)**— producía saltos notables de precisión en tareas de razonamiento complejo, un efecto que Kojima et al. (2022) lograron activar en modo *zero-shot* mediante prefijos de elicitación simples. Investigaciones posteriores reformularon el prompting desde la redacción estática de instrucciones hacia la **búsqueda en inferencia y la marginalización probabilística**: Wang et al. (2023) introdujeron la **Autoconsistencia (*Self-Consistency*)** para marginalizar sobre múltiples trayectorias muestreadas; Yao et al. (2023) generalizaron los trazos lineales en un **Árbol de Pensamientos (*Tree of Thoughts*, ToT)** con retroceso (*backtracking*); Lightman et al. (2023) establecieron que los **Modelos de Recompensa de Procesos (PRM)** entrenados para evaluar pasos intermedios superan a los verificadores de resultado final; y Snell et al. (2024) formalizaron las **leyes de escalado del cómputo en inferencia**, probando que la asignación óptima de cómputo durante la decodificación puede igualar o superar a modelos más de un orden de magnitud mayores en parámetros.

Formalmente, sea $\mathcal{V}$ un vocabulario finito de tokens, $x \in \mathcal{V}^n$ la especificación de un problema y $y \in \mathcal{Y}$ el espacio de respuestas objetivo. Dada una política congelada $\pi_\theta(w_t \mid w_{<t})$ y un presupuesto de cómputo en inferencia $C_{\text{test}}$ (medido en FLOPs o tokens generados), el problema del razonamiento en inferencia consiste en diseñar un operador de condicionamiento $\Phi$, un procedimiento de decodificación/búsqueda $\mathcal{A}$ y un verificador opcional $V_\phi$ que maximicen la utilidad esperada:

$$
\max_{\Phi, \mathcal{A}} \; \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \left[ \mathbb{I}\!\left(\mathcal{A}\!\left(\pi_\theta, \Phi(x), V_\phi; C_{\text{test}}\right) = y^*\right) \right]
$$

sujeto a la restricción de invarianza paramétrica $\Delta\theta = \mathbf{0}$ y al presupuesto computacional $\operatorname{FLOPs}(\mathcal{A}) \le C_{\text{test}}$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathcal{V}$ | Conjunto finito, $\lvert\mathcal{V}\rvert = V$ | Vocabulario de tokens |
| $\theta$ | $\mathbb{R}^P$ | Parámetros congelados del Transformer |
| $x, y$ | $\mathcal{V}^n, \mathcal{V}^m$ | Prompt de entrada y secuencia de respuesta final |
| $z = (z_1, \dots, z_T)$ | $\mathcal{V}^T$ | Traza latente de razonamiento (*Chain-of-Thought*) |
| $S_k$ | $(\mathcal{X} \times \mathcal{Y})^k$ | Conjunto de $k$ demostraciones en contexto |
| $c$ | $\mathcal{C}$ | Concepto latente de tarea que rige la distribución de datos |
| $\ell_t$ | $\mathbb{R}^V$ | Logits crudos previos a softmax en el paso $t$ |
| $\tau$ | $\mathbb{R}_{>0}$ | Temperatura de muestreo |
| $M_t$ | $\{0, -\infty\}^V$ | Máscara aditiva de gramática en el paso $t$ |
| $r_\phi(x, z_{\le j})$ | $[0, 1]$ | Puntuación del Modelo de Recompensa de Procesos en el paso $j$ |
| $L, d$ | $\mathbb{N}^2$ | Número de capas del Transformer y dimensión oculta |
| $C_{\text{test}}$ | $\mathbb{R}_{>0}$ | Presupuesto de cómputo en inferencia (FLOPs) |

### 2.1 Formulación Bayesiana del Aprendizaje en Contexto

Una explicación teórica fundamental propuesta por Xie et al. (2022) modela los corpus de preentrenamiento como una mezcla de conceptos latentes $c \in \mathcal{C}$ (por ejemplo, dominios de razonamiento, formatos documentales o procesos ocultos de Markov). Bajo este modelo generativo, un Transformer autorregresivo que minimiza la pérdida de entropía cruzada aprende la distribución predictiva marginal sobre secuencias.

> **Definición:** **Aprendizaje en Contexto Bayesiano.** Dado un prompt de demostración $S_k = (x_1, y_1, \dots, x_k, y_k)$ muestreado desde un concepto objetivo $c^* \in \mathcal{C}$ y una consulta $x$, la distribución predictiva óptima de Bayes marginaliza sobre la creencia a posteriori respecto a los conceptos latentes:
> $$
> P(y \mid S_k, x) = \int_{\mathcal{C}} P(y \mid x, c) \, P(c \mid S_k, x) \, dc.
> $$

Aplicando la regla de Bayes a la distribución a posteriori del concepto se obtiene:

$$
P(c \mid S_k) = \frac{P(S_k \mid c) \, P(c)}{\int_{\mathcal{C}} P(S_k \mid c') \, P(c') \, dc'} \propto P(c) \exp\!\left( \sum_{i=1}^{k} \log P(x_i, y_i \mid S_{i-1}, c) \right).
$$

Asumiendo independencia condicional de los ejemplos dado $c$ y comparando cualquier concepto rival $c \neq c^*$ frente al concepto verdadero $c^*$, la razón logarítmica de momios escala linealmente con el número de demostraciones $k$:

$$
\log \frac{P(c \mid S_k)}{P(c^* \mid S_k)} = \log \frac{P(c)}{P(c^*)} - k \cdot \frac{1}{k}\sum_{i=1}^{k} \log \frac{P(x_i, y_i \mid c^*)}{P(x_i, y_i \mid c)}.
$$

Por la Ley Fuerte de los Grandes Números, el promedio empírico converge casi seguramente a la divergencia de Kullback-Leibler $D_{\mathrm{KL}}\!\left(P(\cdot \mid c^*) \,\|\, P(\cdot \mid c)\right) > 0$ siempre que $c$ sea distinguible de $c^*$. En consecuencia, cuando $k \to \infty$, la distribución a posteriori $P(c \mid S_k)$ se concentra exponencialmente rápido en $c^*$, explicando cómo el ICL recupera predicciones específicas de tarea sin actualizaciones de gradiente. De manera complementaria, en Transformers con atención lineal, Akyürek et al. (2023) y von Oswald et al. (2023) probaron que una cabeza de atención implementa implícitamente un paso de descenso de gradiente sobre un objetivo de mínimos cuadrados en contexto:

$$
\Delta W_{\text{eff}} = -\eta \sum_{i=1}^{k} \left(W_0 x_i - y_i\right) x_i^\top,
$$

estableciendo una dualidad exacta entre la agregación de contexto por atención y la mesa-optimización.

### 2.2 Expresividad de la Decodificación con Cadena de Pensamiento

Sin tokens intermedios, un Transformer de profundidad fija calcula $y$ en una sola pasada hacia adelante de profundidad $L$. Los análisis de complejidad de circuitos (Merrill & Sabharwal, 2023; Feng et al., 2023) fijan cotas estrictas sobre las funciones que estas redes pueden representar.

> **Teorema:** **Expresividad de la Cadena de Pensamiento (Feng et al., 2023; Merrill & Sabharwal, 2024).** Sea $\mathcal{T}_{L, d}$ una familia de Transformers de precisión logarítmica y profundidad constante $L = O(1)$. Sin pasos intermedios de decodificación, todo lenguaje decidido por $\mathcal{T}_{L, d}$ pertenece a la clase de circuitos de umbral de profundidad constante $\mathsf{TC}^0$ (la cual, bajo las conjeturas estándar $\mathsf{TC}^0 \subsetneq \mathsf{NC}^1 \subseteq \mathsf{P}$, no puede evaluar fórmulas booleanas arbitrarias, resolver alcanzabilidad en grafos generales ni ejecutar programación dinámica). Con $T(n)$ pasos autorregresivos de Cadena de Pensamiento, $\mathcal{T}_{L, d}$ simula cualquier máquina de Turing determinista en tiempo $T(n)$, ampliando la expresividad hasta $\mathsf{DTIME}(T(n))$ (y hasta $\mathsf{P}$ cuando $T(n) = \operatorname{poly}(n)$).

Probabilísticamente, introducir una traza explícita de razonamiento $z = (z_1, \dots, z_T)$ sustituye la estimación directa $P_\theta(y \mid x)$ por la marginalización sobre trayectorias latentes:

$$
P_\theta(y \mid x) = \sum_{z \in \mathcal{Z}} P_\theta(z \mid x) \, P_\theta(y \mid x, z) = \sum_{z \in \mathcal{Z}} \left( \prod_{t=1}^{T} P_\theta(z_t \mid x, z_{<t}) \right) P_\theta(y \mid x, z).
$$

La suma exacta sobre $\mathcal{Z} = \mathcal{V}^T$ es intratable pues $|\mathcal{Z}| = V^T$. La **Autoconsistencia** (Wang et al., 2023) aproxima esta marginal mediante muestreo de Monte Carlo de $K$ trayectorias independientes $z^{(1)}, \dots, z^{(K)} \stackrel{\text{i.i.d.}}{\sim} P_\theta(z \mid x; \tau)$ y extracción de sus respuestas finales $y^{(i)} = \operatorname{Extract}(z^{(i)})$:

$$
\hat{y}_{\text{SC}} = \arg\max_{y \in \mathcal{Y}} \sum_{i=1}^{K} \mathbb{I}\!\left(y^{(i)} = y\right).
$$

Cuando un Modelo de Recompensa de Procesos $r_\phi(x, z_{\le j}) \in [0, 1]$ evalúa cada paso lógico $z_j$ ($j = 1, \dots, m$), las trayectorias se puntúan mediante agregación por producto o mínimo:

$$
s_{\text{PRM}}^{\text{prod}}(z) = \prod_{j=1}^{m} r_\phi(x, z_{\le j}), \qquad s_{\text{PRM}}^{\text{min}}(z) = \min_{1 \le j \le m} r_\phi(x, z_{\le j}),
$$

dando lugar a la **Autoconsistencia Ponderada por Verificador**:

$$
\hat{y}_{\text{VW}} = \arg\max_{y \in \mathcal{Y}} \sum_{i=1}^{K} s_{\text{PRM}}\!\left(z^{(i)}\right) \cdot \mathbb{I}\!\left(y^{(i)} = y\right).
$$

### 2.3 Políticas de Decodificación y Enmascaramiento Gramatical

En el paso $t$, dados los logits $\ell_t \in \mathbb{R}^V$, la temperatura $\tau > 0$, el umbral núcleo (*top-p*) $p \in (0, 1]$ y el estado $q_t$ de un autómata finito determinista (DFA) o de pila que reconoce una gramática formal $\mathcal{G}$ (como un esquema JSON o una gramática libre de contexto de SQL), la decodificación restringida define una máscara aditiva:

$$
M_t(v) = \begin{cases} 0 & \text{si } \delta(q_t, v) \text{ admite una continuación válida en } \mathcal{G}, \\ -\infty & \text{en caso contrario.} \end{cases}
$$

La distribución enmascarada y escalada por temperatura resulta:

$$
\tilde{P}_t(v) = \frac{\exp\!\left((\ell_t(v) + M_t(v)) / \tau\right)}{\sum_{u \in \mathcal{V}} \exp\!\left((\ell_t(u) + M_t(u)) / \tau\right)}.
$$

El muestreo núcleo (*top-p*) restringe el soporte al subconjunto mínimo $\mathcal{V}_t^{(p)} \subseteq \mathcal{V}$ que cumple $\sum_{v \in \mathcal{V}_t^{(p)}} \tilde{P}_t(v) \ge p$, renormalizando las probabilidades sobre $\mathcal{V}_t^{(p)}$.

### 2.4 Optimización de Cómputo en Inferencia y Complejidad Asintótica

Siguiendo a Snell et al. (2024), sea $C_{\text{test}}$ el total de FLOPs en inferencia. Para un Transformer decodificador con $L$ capas, dimensión oculta $d$, longitud de prompt $n$ y longitud de razonamiento $T$:

1. **Fase de Prefill:** Procesar $n$ tokens del prompt cuesta $O\!\left(L(n d^2 + n^2 d)\right)$ FLOPs y llena una caché KV de tamaño $O(L n d_{\text{kv}})$ elementos.
2. **Traza Autorregresiva Única (CoT):** Generar $T$ tokens secuencialmente con caché KV cuesta:
   $$
   \mathcal{C}_{\text{rollout}}(n, T) = O\!\left(L \left( T d^2 + (n T + T^2) d \right)\right)
   $$
   FLOPs, con memoria pico de caché KV $O(L (n + T) d_{\text{kv}})$.
3. **Autoconsistencia Paralela ($K$ trayectorias):** Compartir la caché KV del prefill mediante caché de prefijos (*RadixAttention* / *PagedAttention*) amortiza el prefill a $O(1)$ entre ramas, obteniendo un costo total $O\!\left(L(n d^2 + n^2 d) + K L (T d^2 + (n T + T^2) d)\right)$ y una memoria pico $O\!\left(L(n + K T) d_{\text{kv}}\right)$.
4. **Búsqueda por Haz Guiada por PRM (ancho $B$, factor de ramificación $M$, $m$ pasos):** Mantiene $B$ ramas KV activas, expande $B \cdot M$ candidatos por paso y poda mediante $r_\phi$, requiriendo $O(B \cdot M \cdot m)$ evaluaciones de paso con memoria activa acotada por $O(B L (n + T) d_{\text{kv}})$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los sistemas de razonamiento en producción desacoplan tres subsistemas ortogonales: (1) un **Motor de Caché KV con Prefijo Compartido** que evita recalcular el estado del prompt entre ramas paralelas; (2) un **Compilador de Máscaras Gramaticales** que precalcula transiciones del DFA en mapas de bits sobre $\mathcal{V}$ añadiendo $< 50\,\mu\text{s}$ por token; y (3) un **Orquestador de Búsqueda y Verificación** que coordina rollouts paralelos, puntuación paso a paso con PRM y detención temprana cuando el consenso supera un umbral estadístico.

A continuación se presenta una implementación de referencia en PyTorch que ejecuta muestreo núcleo con enmascaramiento gramatical y Autoconsistencia Ponderada por PRM con formas tensoriales explícitas.

```python
from __future__ import annotations
from collections import defaultdict
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F


def constrained_nucleus_sample(
    logits: torch.Tensor,          # Forma: (B, V)
    valid_token_mask: torch.Tensor, # Forma: (B, V), bool (True = permitido por gramática)
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Aplica enmascaramiento gramatical, escalado por temperatura y muestreo núcleo (top-p).

    Retorna:
        next_tokens: Forma (B, 1), IDs de tokens muestreados.
        log_probs:   Forma (B, 1), log-probabilidades bajo la política restringida.
    """
    assert logits.ndim == 2 and valid_token_mask.shape == logits.shape
    if temperature <= 0.0:
        raise ValueError("La temperatura debe ser estrictamente positiva para muestreo estocástico.")

    # 1. Aplicar máscara aditiva gramatical: tokens inválidos -> -inf
    masked_logits = logits.masked_fill(~valid_token_mask, float("-inf"))  # (B, V)

    # Verificar que ningún estado gramatical quede sin tokens válidos
    has_valid = valid_token_mask.any(dim=-1, keepdim=True)                # (B, 1)
    if not bool(has_valid.all()):
        raise RuntimeError("Conjunto vacío de tokens válidos en decodificación restringida.")

    scaled_logits = masked_logits / temperature                           # (B, V)
    probs = F.softmax(scaled_logits, dim=-1)                              # (B, V)

    # 2. Ordenar probabilidades descendentemente para truncamiento núcleo
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)  # (B, V)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)                      # (B, V)

    # Retener tokens hasta incluir el primer token que cruza top_p
    remove_mask = cumulative_probs > top_p                                # (B, V)
    remove_mask[:, 1:] = remove_mask[:, :-1].clone()
    remove_mask[:, 0] = False                                             # Conservar siempre el top-1

    filtered_probs = sorted_probs.masked_fill(remove_mask, 0.0)           # (B, V)
    filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)

    # 3. Muestrear de la distribución truncada y mapear a índices del vocabulario
    sampled_rank = torch.multinomial(filtered_probs, num_samples=1)       # (B, 1)
    next_tokens = torch.gather(sorted_indices, dim=-1, index=sampled_rank)  # (B, 1)

    log_probs_full = F.log_softmax(scaled_logits, dim=-1)                 # (B, V)
    selected_log_probs = torch.gather(log_probs_full, dim=-1, index=next_tokens)  # (B, 1)
    return next_tokens, selected_log_probs


def prm_weighted_self_consistency(
    step_rewards: torch.Tensor,    # Forma: (K, M), probabilidades PRM en (0, 1]
    step_valid_mask: torch.Tensor, # Forma: (K, M), bool (True = paso activo, False = relleno)
    extracted_answers: List[str],  # Longitud K
    aggregation: str = "min",      # "min" o "prod"
) -> Tuple[str, Dict[str, float]]:
    """
    Agrega K trayectorias Chain-of-Thought usando puntuaciones de un Modelo de Recompensa de Procesos.
    Calcula la masa de probabilidad marginal ponderada por verificador para cada respuesta candidata.
    """
    K, M = step_rewards.shape
    assert step_valid_mask.shape == (K, M)
    assert len(extracted_answers) == K

    eps = 1e-8
    clamped = step_rewards.clamp(min=eps, max=1.0)                        # (K, M)

    if aggregation == "min":
        # Sustituir posiciones de relleno por +inf antes de tomar el mínimo por fila
        masked_scores = clamped.masked_fill(~step_valid_mask, float("inf"))
        trace_weights = masked_scores.min(dim=-1).values                  # (K,)
    elif aggregation == "prod":
        # Producto en espacio logarítmico para estabilidad numérica en trazas largas
        log_scores = torch.log(clamped).masked_fill(~step_valid_mask, 0.0)
        trace_weights = torch.exp(log_scores.sum(dim=-1))                 # (K,)
    else:
        raise ValueError(f"Modo de agregación no soportado: {aggregation}")

    answer_scores: Dict[str, float] = defaultdict(float)
    for ans, weight in zip(extracted_answers, trace_weights.tolist()):
        answer_scores[ans] += weight

    best_answer = max(answer_scores.items(), key=lambda kv: kv[1])[0]
    total_mass = sum(answer_scores.values()) + eps
    normalized_dist = {ans: sc / total_mass for ans, sc in answer_scores.items()}
    return best_answer, normalized_dist
```

### Consideraciones de Ingeniería en Producción

- **Caché de Prefijos y Memoria KV en Árbol:** Al ejecutar Autoconsistencia ($K \in [8, 64]$) o Árbol de Pensamientos, el empaquetado ingenuo duplica el prompt de sistema y los ejemplos *few-shot* $K$ veces en HBM. Motores como vLLM (*Automatic Prefix Caching*) y SGLang (*RadixAttention*) indexan los bloques KV en un árbol de prefijos, compartiendo páginas físicas entre ramas y reduciendo el consumo de memoria entre un 40% y un 80%.
- **Compilación Gramatical de Latencia Nula:** Evaluar expresiones regulares o gramáticas libres de contexto sobre $V \approx 128{,}000$ tokens en cada paso genera un cuello de botella severo en CPU. Herramientas como Outlines y XGrammar precompilan los estados en máscaras de bits por vocabulario, solapando la consulta de máscara con la pasada en GPU.
- **Detención Temprana Adaptativa:** Muestrear un $K=64$ fijo desperdicia cómputo en consultas fáciles donde los primeros 5 caminos coinciden por unanimidad. La consistencia adaptativa actualiza una distribución de Dirichlet a posteriori sobre las respuestas candidatas y detiene la generación en cuanto la probabilidad de que el líder sea la verdadera mayoría supera $1 - \alpha$ (p. ej., $99\%$), recortando el gasto promedio de tokens entre 3x y 5x sin degradar precisión.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

### Comparación de Paradigmas de Razonamiento en Inferencia

| Método | Multiplicador de Cómputo (vs. Zero-Shot) | Memoria KV Pico | Requiere Verificador | Mejora Empírica (MATH / GSM8K / Planificación) | Régimen Óptimo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Zero-Shot Directo | $1\times$ | $O(n)$ | No | Línea base | Clasificación, síntesis de recuperación |
| Few-Shot ICL ($k=4\text{--}8$) | $1.2\times\text{--}2\times$ (prefill) | $O(n + k\bar{l})$ | No | Mejora moderada en formato y dominio | Adaptación estilística/esquema con pocos datos |
| CoT Estándar | $3\times\text{--}10\times$ (decode) | $O(n + T)$ | No | Salto drástico en aritmética y lógica | Razonamiento multipaso general |
| Autoconsistencia ($K=16\text{--}64$) | $K\times$ CoT | $O(n + K T)$ | No | $+5\text{ a }+18$ pts sobre CoT simple | Respuestas cerradas verificables |
| Tree of Thoughts (BFS/DFS) | $10\times\text{--}100\times$ | $O(n + B T)$ | Autoeval. / Heurística | Resuelve acertijos con anticipación (Game of 24) | Búsqueda combinatoria y planificación |
| Beam Search Guiado por PRM | $8\times\text{--}64\times$ | $O(n + B T)$ | Sí (PRM) | Supera modelos $14\times$ mayores en MATH | Matemáticas/código con verificadores de paso |
| CoT Largo Entrenado por RL (o1/R1) | $10\times\text{--}100\times$ (secuencial) | $O(n + T_{\text{long}})$ | Integrado en política | Frontera en AIME, Olimpiadas y SWE | Autocorrección profunda en flujo único |

> **Modo de fallo:** **Cadena de Pensamiento Infiel y Racionalización Post-Hoc.** Turpin et al. (2023) demostraron que los modelos de lenguaje producen con frecuencia trazas CoT fluidas y aparentemente coherentes que omiten deliberadamente sesgos presentes en el prompt (como el orden de las opciones o sugerencias sutiles del usuario). Por tanto, la traza emitida $z$ no garantiza fidelidad causal respecto al cómputo interno en el flujo residual; puede actuar como racionalización post-hoc y no como registro auditable.

> **Modo de fallo:** **Distorsión Distribucional por Decodificación Estrictamente Restringida.** Tam et al. (2024) mostraron que imponer máscaras rígidas de esquema JSON *durante* la fase de razonamiento degrada la precisión analítica en benchmarks multipaso. Al restringir la sintaxis y suprimir espacio de borrador, la máscara distorsiona el proceso inferencial; en producción conviene separar el razonamiento libre ($z$) de una pasada final de extracción restringida ($y$).

> **Modo de fallo:** **Fragilidad ante el Prompt y Sobre-Razonamiento (*Overthinking*).** La precisión del aprendizaje en contexto puede oscilar entre 10 y 30 puntos porcentuales ante perturbaciones semánticamente invariantes como el orden de los ejemplos, los delimitadores o las etiquetas (Zhao et al., 2021). En el extremo opuesto, asignar presupuestos excesivos de tokens a problemas sencillos induce *sobre-razonamiento*, donde el modelo duda de una derivación correcta inicial e introduce una contradicción espuria.

### Fronteras Abiertas de Investigación

1. **Razonamiento en Espacio Latente Continuo:** En lugar de proyectar cada paso intermedio hacia tokens discretos del vocabulario (lo cual impone un cuello de botella de $\log_2 V \approx 17$ bits por token), las arquitecturas emergentes retroalimentan estados ocultos continuos de la última capa directamente como embeddings de entrada durante múltiples ciclos recurrentes.
2. **Enrutamiento Óptimo según Dificultad:** Estimar dinámicamente la dificultad $d(x)$ antes de generar para asignar la proporción óptima entre revisión secuencial y búsqueda paralela (Snell et al., 2024).
3. **Integración con Verificadores Formales:** Acoplar generadores neuronales de CoT con demostradores automáticos de teoremas (Lean 4, Coq) y solucionadores SMT (Z3) para obtener recompensas de paso $r(x, z_{\le j}) \in \{0, 1\}$ matemáticamente sólidas en vez de heurísticas aprendidas.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Probabilidad de Votación Mayoritaria en Autoconsistencia y Cota de Hoeffding
Suponga que un modelo de lenguaje genera trayectorias Chain-of-Thought independientes para un problema matemático de verificación binaria, donde cada trayectoria alcanza la respuesta correcta con probabilidad $p = 0.65$ y, en caso de error, produce una única respuesta incorrecta competidora con probabilidad $1 - p = 0.35$ (escenario de peor caso con error concentrado).
1. Bajo este escenario de dos respuestas, calcule la probabilidad exacta de que la Autoconsistencia con $K = 5$ muestras seleccione la respuesta correcta.
2. Usando la desigualdad de Hoeffding, derive una cota superior para la probabilidad de fallo en función de $K$ y $p > 0.5$, y halle el $K$ mínimo que garantiza una probabilidad de fallo $\le 0.01$ cuando $p = 0.65$.
:::solution
1. Sea $X \sim \operatorname{Binomial}(K, p)$ el número de trayectorias correctas en $K = 5$ muestras con $p = 0.65$ y $q = 1 - p = 0.35$. La votación mayoritaria acierta si y solo si $X \ge 3$:
$$
P(X \ge 3) = \binom{5}{3} p^3 q^2 + \binom{5}{4} p^4 q + \binom{5}{5} p^5.
$$
Evaluando cada término:
- $\binom{5}{3} (0.65)^3 (0.35)^2 = 10 \times 0.274625 \times 0.1225 = 0.336415625$
- $\binom{5}{4} (0.65)^4 (0.35)^1 = 5 \times 0.17850625 \times 0.35 = 0.3123859375$
- $\binom{5}{5} (0.65)^5 = 1 \times 0.1160290625 = 0.1160290625$

Sumando se obtiene $P(X \ge 3) \approx 0.7648$ (una ganancia de $+11.48$ puntos porcentuales frente a una sola muestra). Si los errores se dispersan entre múltiples respuestas incorrectas distintas, la precisión real es estrictamente mayor porque la respuesta correcta solo necesita pluralidad.

2. La votación mayoritaria falla cuando $\bar{X}_K = \frac{1}{K}\sum_{i=1}^K X_i \le \frac{1}{2}$, equivalente a $\mathbb{E}[\bar{X}_K] - \bar{X}_K \ge p - \frac{1}{2}$. Como $X_i \in [0, 1]$, la desigualdad de Hoeffding establece:
$$
P\!\left(\bar{X}_K \le \frac{1}{2}\right) \le \exp\!\left(-2 K \left(p - \frac{1}{2}\right)^2\right).
$$
Exigiendo que la cota sea $\le \delta = 0.01$ con $p - 0.5 = 0.15$:
$$
-2 K (0.15)^2 \le \ln(0.01) \implies K \ge \frac{\ln(100)}{2 \times 0.0225} = \frac{4.6052}{0.045} \approx 102.34.
$$
Por tanto, $K = 103$ trayectorias garantizan una probabilidad de fallo inferior al $1\%$ bajo la cota conservadora de Hoeffding (la inversión binomial exacta requiere menos muestras, $K \approx 57$, pues Hoeffding no explota que la varianza $p(1-p)$ es menor que $1/4$).
:::

:::exercise Tasa de Concentración A Posteriori en el Aprendizaje en Contexto Bayesiano
En el marco bayesiano de Xie et al. (2022), suponga dos conceptos latentes equiprobables $c_1, c_2$ con distribución a priori uniforme $P(c_1) = P(c_2) = 0.5$. Bajo el concepto verdadero $c_1$, las etiquetas binarias satisfacen $P(y=1 \mid x, c_1) = 0.8$; bajo el distractor $c_2$, $P(y=1 \mid x, c_2) = 0.4$ (asuma igual marginal $P(x \mid c)$).
1. Calcule la razón logarítmica a posteriori esperada por ejemplo, $D_{\mathrm{KL}}(P(\cdot \mid c_1) \| P(\cdot \mid c_2))$.
2. ¿Aproximadamente cuántas demostraciones i.i.d. $k$ se requieren en esperanza para que la probabilidad a posteriori $P(c_1 \mid S_k)$ supere $0.99$?
:::solution
1. Como $P(x \mid c_1) = P(x \mid c_2)$, la divergencia KL se reduce a la divergencia entre dos distribuciones de Bernoulli con parámetros $p_1 = 0.8$ y $p_2 = 0.4$:
$$
D_{\mathrm{KL}}(p_1 \,\|\, p_2) = 0.8 \ln\!\left(\frac{0.8}{0.4}\right) + 0.2 \ln\!\left(\frac{0.2}{0.6}\right) = 0.8 \ln(2) - 0.2 \ln(3).
$$
Usando $\ln(2) \approx 0.6931$ y $\ln(3) \approx 1.0986$:
$$
D_{\mathrm{KL}}(p_1 \,\|\, p_2) \approx 0.5545 - 0.2197 = 0.3348 \text{ nats por ejemplo.}
$$
2. Exigir $P(c_1 \mid S_k) \ge 0.99$ equivale a requerir una razón logarítmica de momios a posteriori:
$$
\log \frac{P(c_1 \mid S_k)}{P(c_2 \mid S_k)} \ge \ln\!\left(\frac{0.99}{0.01}\right) = \ln(99) \approx 4.5951 \text{ nats.}
$$
Dado que los log-momios a priori son $\ln(0.5/0.5) = 0$ y la razón logarítmica de verosimilitud esperada crece como $k \cdot D_{\mathrm{KL}}$, necesitamos:
$$
k \ge \frac{4.5951}{0.3348} \approx 13.72 \implies k = 14 \text{ demostraciones.}
$$
Obsérvese que si el modelo tiene una creencia a priori descalibrada (p. ej., $P(c_1) = 10^{-4}$ para un formato de tarea inusual), el $k$ necesario aumenta aditivamente en $\frac{\ln((1 - P(c_1))/P(c_1))}{D_{\mathrm{KL}}} \approx 27.5$, explicando por qué las tareas atípicas requieren sustancialmente más ejemplos en contexto.
:::

:::exercise Escalado de Memoria de Caché KV en Búsqueda en Árbol de Pensamientos
Considere un Transformer de 70B parámetros con Atención de Consultas Agrupadas (GQA), $L = 80$ capas, $n_{\text{kv}} = 8$ cabezas clave-valor y dimensión por cabeza $d_h = 128$, almacenado en BF16 (2 bytes por elemento). Un prompt tiene $n = 2{,}048$ tokens y una búsqueda por haz guiada por PRM mantiene $B = 16$ ramas activas de razonamiento, cada una de longitud $T = 1{,}024$ tokens generados.
1. Calcule la memoria total de caché KV en gigabytes (GB, base $10^9$ bytes) **sin** compartición de prefijo.
2. Calcule la memoria **con** caché KV de prefijo compartido (almacenando una sola vez los $n = 2{,}048$ tokens del prompt) y determine el porcentaje de memoria ahorrado.
:::solution
Primero calculamos el costo de caché KV por token a través de todas las capas (factor 2 para tensores Key y Value, y 2 bytes por elemento en BF16):
$$
\text{Bytes/token} = 2 \times L \times n_{\text{kv}} \times d_h \times 2 = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680 \text{ bytes} \approx 0.3277 \text{ MB/token.}
$$
1. **Sin compartición de prefijo:** Cada una de las $B = 16$ ramas almacena $n + T = 2{,}048 + 1{,}024 = 3{,}072$ tokens:
$$
\text{Mem}_{\text{ingenua}} = 16 \times 3{,}072 \times 327{,}680 \text{ bytes} = 16{,}106{,}127{,}360 \text{ bytes} \approx 16.11 \text{ GB.}
$$
2. **Con caché KV de prefijo compartido:** El prompt ($2{,}048$ tokens) se almacena una sola vez y cada rama almacena únicamente sus $T = 1{,}024$ tokens divergentes:
$$
\text{Total de tokens} = 2{,}048 + 16 \times 1{,}024 = 18{,}432 \text{ tokens.}
$$
$$
\text{Mem}_{\text{compartida}} = 18{,}432 \times 327{,}680 \text{ bytes} = 6{,}039{,}797{,}760 \text{ bytes} \approx 6.04 \text{ GB.}
$$
La reducción de memoria es:
$$
1 - \frac{18{,}432}{49{,}152} = 1 - 0.375 = 62.5\%.
$$
Compartir el prefijo libera más de 10 GB de HBM en una sola consulta, ampliando directamente el ancho de haz $B$ viable en aceleradores con memoria restringida.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., Hesse, C., Chen, M., Sigler, E., Litwin, M., Gray, S., Chess, B., Clark, J., Berner, C., McCandlish, S., Radford, A., Sutskever, I., & Amodei, D. (2020).** *Language Models are Few-Shot Learners.* Advances in Neural Information Processing Systems (NeurIPS), 33, 1877–1901. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165).
   Demuestra que escalar modelos autorregresivos a 175 mil millones de parámetros habilita el aprendizaje en contexto (*in-context learning*) sin actualizar pesos mediante ejemplos en el prompt. Constituye el punto de partida empírico de la ingeniería de prompts moderna como interfaz programable.

2. **Xie, S. M., Raghunathan, A., Liang, P., & Ma, T. (2022).** *An Explanation of In-context Learning as Implicit Bayesian Inference.* International Conference on Learning Representations (ICLR).
   Formaliza el aprendizaje en contexto como inferencia bayesiana implícita donde el modelo infiere un concepto latente compartido a partir de las demostraciones del prompt, incluso bajo desajuste de distribución. Es lectura clave para comprender por qué la coherencia estructural de los ejemplos gobierna la precisión final.

3. **Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022).** *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 35, 24824–24837. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903).
   Muestra que incluir trazas intermedias de razonamiento en demostraciones *few-shot* desbloquea saltos drásticos en aritmética, sentido común y razonamiento simbólico en modelos de gran escala. Sienta las bases directas de todo el paradigma de razonamiento explícito en tiempo de inferencia.

4. **Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022).** *Large Language Models are Zero-Shot Reasoners.* Advances in Neural Information Processing Systems (NeurIPS), 35, 22199–22213.
   Revela que una sola instrucción desencadenante (*«Let's think step by step»*) basta para inducir razonamiento multipaso sin ejemplos previos en un amplio conjunto de tareas lógicas. Demuestra la sensibilidad del espacio latente de los LLMs frente a pistas mínimas de estructuración cognitiva.

### Arquitecturas Modernas, Estudios Empíricos y Sistemas

5. **Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023).** *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* International Conference on Learning Representations (ICLR).
   Sustituye la decodificación voraz por muestreo diverso de múltiples cadenas de pensamiento seguido de agregación por mayoría sobre la respuesta final. Prueba que marginalizar sobre múltiples trayectorias de razonamiento reduce drásticamente la varianza en problemas matemáticos y lógicos.

6. **Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).** *ReAct: Synergizing Reasoning and Acting in Language Models.* International Conference on Learning Representations (ICLR).
   Integra trazas de razonamiento en lenguaje natural con llamadas iterativas a herramientas y fuentes externas en un bucle unificado. Es la referencia fundacional de los agentes basados en LLMs que mitigan alucinaciones verificando hechos durante la deducción.

7. **Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023).** *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 36. [arXiv:2305.10601](https://arxiv.org/abs/2305.10601).
   Generaliza la cadena lineal de pensamiento a una búsqueda deliberada en árbol (BFS/DFS) con autoevaluación de estados intermedios y retroceso (*backtracking*). Demuestra cómo combinar modelos generativos con algoritmos clásicos de búsqueda para resolver problemas combinatorios de planificación.

8. **Feng, G., Zhang, B., Gu, Y., Ye, H., He, D., & Wang, L. (2023).** *Towards Revealing the Mystery behind Chain of Thought: A Theoretical Perspective.* Advances in Neural Information Processing Systems (NeurIPS), 36.
   Prueba mediante teoría de circuitos que los Transformers de profundidad acotada no pueden resolver aritmética general ni programación dinámica en una sola pasada, pero sí logran hacerlo al emitir tokens intermedios paso a paso. Aporta la justificación matemática rigurosa de por qué la cadena de pensamiento amplía la clase de complejidad expresiva.

9. **Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., & Cobbe, K. (2024).** *Let's Verify Step by Step.* International Conference on Learning Representations (ICLR).
   Compara modelos de recompensa por resultado (ORM) frente a modelos de recompensa por proceso (PRM) en matemáticas competitivas, evidenciando la superioridad de supervisar cada paso intermedio. Constituye un pilar técnico para la búsqueda guiada por verificadores en sistemas de razonamiento de frontera.

10. **Snell, C., Lee, J., Xu, K., & Kumar, A. (2025).** *Scaling LLM Test-Time Compute Optimally Can Be More Effective Than Scaling Model Parameters.* International Conference on Learning Representations (ICLR).
    Analiza leyes óptimas de asignación de cómputo en tiempo de prueba mediante búsqueda dirigida por verificadores y revisión iterativa condicionada a la dificultad del problema. Muestra cuándo un modelo más pequeño con presupuesto optimizado de inferencia supera a uno mucho mayor en una sola pasada.

### Libros de Texto, Revisiones y Estándares Técnicos

11. **Liu, P., Yuan, W., Fu, J., Jiang, Z., Hayashi, H., & Neubig, G. (2023).** *Pre-train, Prompt, and Predict: A Systematic Survey of Prompting Methods in Natural Language Processing.* ACM Computing Surveys, 55(9), Article 195, 1–35.
    Ofrece la taxonomía académica más sistemática del paradigma basado en prompts, cubriendo ingeniería de plantillas, prompts continuos, verbalizadores y aprendizaje multitarea. Es lectura imprescindible para situar las técnicas prácticas dentro de una tipología formal de PLN.

12. **Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023).** *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.* Advances in Neural Information Processing Systems (NeurIPS), 36.
    Demuestra empíricamente que las explicaciones en cadena de pensamiento pueden racionalizar *a posteriori* sesgos ocultos en el prompt sin reflejar los factores causales reales de la predicción. Es una advertencia crítica para no confundir trazas plausibles de texto con interpretabilidad fiel o auditoría segura.

13. **Qiao, S., Ou, Y., Zhang, N., Chen, X., Yao, Y., Deng, S., Tan, C., Huang, F., & Chen, H. (2023).** *Reasoning with Language Model Prompting: A Survey.* Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL), pp. 5368–5393.
    Sintetiza el panorama completo de estrategias de elicitación de razonamiento, descomposición de problemas, verificación externa y conjuntos de referencia evaluativos. Proporciona una guía estructurada para comparar métodos según el tipo de razonamiento (matemático, lógico, simbólico y de sentido común).

