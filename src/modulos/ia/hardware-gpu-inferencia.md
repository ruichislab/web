# Hardware de IA, Microarquitectura GPU y Sistemas de Inferencia Eficiente

Cuando un asistente de IA responde a tu mensaje palabra por palabra, podrías imaginar que el chip está sudando al máximo resolviendo millones de operaciones matemáticas difíciles; sin embargo, en realidad pasa la mayor parte del tiempo esperando quieto a que los datos lleguen desde la memoria. Comprender por qué mover información importa más que la velocidad bruta de cálculo es el secreto detrás de una IA rápida y económica a escala global. Tras construir esta intuición desde cero, esta lección profundiza en el codiseño completo de la ingeniería moderna de inferencia: microarquitectura sistólica y Tensor Cores, el modelo Roofline, teselado consciente de E/S (*FlashAttention*), cuantización de baja precisión (FP8, INT4/AWQ), memoria virtual *PagedAttention* y decodificación especulativa matemáticamente exacta.

> **Idea clave:** La inferencia autorregresiva de LLMs se divide en dos regímenes físicamente opuestos: el *prefill* (procesar el prompt en paralelo) está limitado por cómputo con alta intensidad aritmética, mientras que el *decode* (emitir tokens secuencialmente) está severamente limitado por el ancho de banda HBM porque cada token generado debe leer todos los $P$ parámetros del modelo salvo que se amortice en lotes concurrentes grandes.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Antes de explorar diagramas de chips y límites de rendimiento, visualicemos por qué servir un modelo de IA con rapidez se parece mucho a gestionar el tráfico en hora pico.

Imagina una fábrica ultramoderna capaz de ensamblar diez mil juguetes por minuto: ese es el **cerebro calculador de un chip gráfico (GPU)**. Justo al lado hay una bodega gigantesca que guarda los millones de números donde vive el conocimiento de la IA: esa es la **memoria de la GPU**. Conectando la bodega con la fábrica existe una **carretera**.

Si esa conexión es una **autopista ancha de varios carriles** por donde circulan camiones llenos hasta el tope, la fábrica trabaja sin pausa a toda velocidad. Eso ocurre cuando la IA lee tu pregunta completa de golpe: cada camión llega repleto de trabajo útil y mantiene ocupados todos los carriles y todas las máquinas.

Ahora imagina qué pasa cuando la IA empieza a redactar su respuesta **una palabra a la vez**. Para elegir una sola palabra nueva, el chip debe transportar todo el manual completo del modelo desde la bodega por la carretera, hacer un breve cálculo, emitir una palabra y volver a cargar todo el manual otra vez para la siguiente palabra. De pronto, la fábrica ultrarrápida se queda esperando como autos atascados en un **camino de un solo carril**. El límite ya no es qué tan rápido calcula la fábrica, sino qué tan rápido puede entregar los datos la carretera de memoria.

### Cómo Funciona en 3 Pasos Simples

1. **Leer tu mensaje es una carrera por autopista despejada.** Al enviar tu pregunta, el chip procesa todas sus palabras en paralelo. Como reutiliza los mismos números cargados para cientos de palabras a la vez, los motores de cálculo trabajan casi a máxima potencia.
2. **Escribir la respuesta crea un atasco de memoria.** Como cada palabra nueva depende de la palabra inmediatamente anterior, el chip las produce en fila. Traer miles de millones de números desde la memoria solo para producir una sola palabra deja a las calculadoras rápidas esperando entregas.
3. **Los ingenieros vencen el atasco con tres trucos ingeniosos.** Primero, **empacan los números en versiones más compactas** (guardando valores redondeados en lugar de decimales larguísimos) para que cada camión transporte el doble o el cuádruple de conocimiento. Segundo, **organizan la memoria corta de la conversación en páginas ordenadas y reutilizables** en vez de reservar estantes gigantes medio vacíos. Tercero, **usan un ayudante pequeño y veloz que adelanta varias palabras probables a la vez**, permitiendo que el modelo principal verifique todas juntas en un único viaje por la carretera.

### Ejemplo de la Vida Real

Piensa en usar un asistente de IA popular a las ocho de la noche, cuando miles de personas conversan al mismo tiempo. Primero notas una breve pausa antes de que aparezca la primera palabra: esa es la fase rápida de lectura en paralelo que digiere tu mensaje. Luego las palabras fluyen en tu pantalla a ritmo constante: esa es la fase de escritura limitada por la carretera de memoria.

En lugar de atender a una sola persona por un camino de un solo carril, los servidores modernos de IA **agrupan a decenas de usuarios en el mismo viaje compartido**. Cada vez que el chip trae los números del modelo desde la memoria, genera la siguiente palabra para treinta conversaciones simultáneas. Todos reciben respuestas fluidas mientras el proveedor reduce drásticamente el consumo eléctrico y el costo de hardware.

### Lo Que Acabas de Aprender

- **La velocidad de memoria suele importar más que la velocidad de cálculo:** Los chips modernos calculan mucho más rápido de lo que la memoria logra alimentarlos, convirtiendo el transporte de datos —y no la aritmética— en el límite principal al chatear.
- **Leer y escribir se comportan como tareas opuestas:** Procesar tu pregunta en paralelo aprovecha al máximo el chip, mientras que generar palabras una por una satura el tráfico de memoria.
- **Empacar mejor y compartir viajes multiplica la rapidez:** Reducir el tamaño de los números almacenados, evitar desperdicio en la memoria de conversación, atender varios usuarios por viaje y verificar varias palabras adelantadas juntas acelera enormemente la respuesta sin perder calidad.

:::quickcheck ¿Por qué actualizar a un chip con calculadora más rápida casi no acelera un chat individual?
Imagina que compras un chip nuevo capaz de hacer el doble de cálculos por segundo que tu chip anterior, pero su autopista de memoria transfiere datos exactamente a la misma velocidad. Cuando una sola persona conversa palabra por palabra con un modelo grande, ¿las respuestas llegarán de repente el doble de rápido?
:::answer
No: las respuestas llegarán casi a la misma velocidad. Al generar una palabra a la vez para un solo usuario, el chip pasa casi todo el tiempo esperando que los números del modelo viajen desde la memoria por la carretera. Mientras no se ensanche el camino de memoria, se reduzcan los datos transportados o se agrupe más trabajo en cada viaje, una calculadora más rápida solo termina antes su breve trabajo y vuelve a esperar.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Durante las últimas dos décadas, la capacidad de cómputo pico de los aceleradores (FLOP/s) creció más de $1000\times$ gracias a motores matriciales especializados —las **TPU** de arreglos sistólicos de Google (Jouppi et al., 2017) y los **Tensor Cores** de NVIDIA (desde Volta hasta Hopper H100 y Blackwell B200)—, mientras el ancho de banda de la memoria HBM creció apenas $\sim 30\times$. Este creciente **Muro de la Memoria** (*Memory Wall*, Gholami et al., 2024) dejó severamente subutilizada la ejecución ingenua de los Transformers.

Cuatro hitos transformaron los sistemas de inferencia en producción entre 2022 y 2025:
1. **Atención Consciente de E/S (*FlashAttention*, Dao et al., 2022):** Teseló la autoatención dentro de la rápida SRAM en chip ($O(20\text{--}50\text{ MB})$ a $\sim 20\text{ TB/s}$) mediante reescalado *softmax* en línea, eliminando la materialización cuadrática $O(N^2)$ de las matrices de atención en HBM.
2. **Cuantización Post-Entrenamiento (LLM.int8(), GPTQ, AWQ, FP8):** Comprimió pesos y activaciones de 16 bits a 8 o 4 bits mitigando canales atípicos emergentes (Dettmers et al., 2022; Lin et al., 2024), multiplicando directamente el ancho de banda efectivo de HBM.
3. **Memoria Virtual KV y Loteo Continuo (Orca, vLLM/*PagedAttention*, Kwon et al., 2023):** Sustituyó la reserva contigua estática de caché KV por paginación no contigua estilo sistema operativo y planificación a nivel de iteración, eliminando $> 60\%$ de fragmentación y elevando el caudal entre $2\times$ y $4\times$.
4. **Decodificación Especulativa sin Pérdida (Leviathan et al., 2023; Chen et al., 2023):** Empleó un modelo borrador ligero para proponer $\gamma$ tokens candidatos verificados en paralelo por el modelo objetivo en una sola pasada rica en cómputo, rompiendo la barrera de un token por lectura de pesos sin alterar la distribución exacta de salida.

Formalmente, un motor de servicio planifica un flujo estocástico de peticiones $\{r_i\}$ con longitudes de prompt $n_i$ y salida $T_i$ sobre un clúster de $G$ aceleradores, optimizando tres Objetivos de Nivel de Servicio (SLO) acoplados:
- **Tiempo al Primer Token (TTFT):** Latencia de cola más *prefill*, $t_{\text{TTFT}} \le \tau_{\text{prefill}}$.
- **Tiempo por Token de Salida (TPOT / Latencia Inter-Token):** Tiempo medio de paso de decodificación, $t_{\text{TPOT}} \le \tau_{\text{decode}}$.
- **Caudal Útil (*Goodput*):** Tokens totales por segundo por dólar o vatio emitidos por peticiones que cumplen ambos SLO simultáneamente.

---

## 2. Fundamentos Matemáticos y Formalismo

### Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $F_{\text{peak}}$ | $\mathbb{R}_{>0}$ (FLOP/s) | Techo de cómputo matricial del acelerador para un tipo numérico |
| $\beta_{\text{HBM}}$ | $\mathbb{R}_{>0}$ (bytes/s) | Ancho de banda pico de la memoria HBM fuera de chip |
| $I_{\text{op}}, I^*$ | FLOPs/byte | Intensidad aritmética operacional y punto de cresta $F_{\text{peak}} / \beta_{\text{HBM}}$ |
| $P$ | $\mathbb{N}$ | Número total de parámetros del modelo |
| $b_w$ | $\mathbb{R}_{>0}$ (bytes) | Bytes almacenados por peso ($2$ en BF16, $1$ en FP8/INT8, $0.5$ en INT4) |
| $B, S$ | $\mathbb{N}^2$ | Tamaño de lote concurrente y longitud de secuencia |
| $L, n_{\text{kv}}, d_h$ | $\mathbb{N}^3$ | Número de capas, cabezas KV (GQA) y dimensión por cabeza |
| $M_{\text{SRAM}}$ | $\mathbb{R}_{>0}$ (bytes) | Capacidad de SRAM en chip |
| $\Delta, b$ | $\mathbb{R}_{>0}, \mathbb{N}$ | Paso de cuantización uniforme y ancho en bits |
| $p(x), q(x)$ | $\Delta(\mathcal{V})$ | Distribuciones autorregresivas del modelo objetivo y del borrador |
| $\gamma, \alpha, c$ | $\mathbb{N}, [0,1], \mathbb{R}_{>0}$ | Longitud especulativa, tasa media de aceptación, razón de tiempos borrador/objetivo |

### 2.1 Modelo Roofline y Regímenes de Prefill frente a Decode

> **Definición:** **Modelo Roofline y Punto de Cresta (Williams et al., 2009).** Para un núcleo computacional que ejecuta $W_{\text{flops}}$ operaciones transfiriendo $Q_{\text{bytes}}$ bytes entre HBM y las unidades de cómputo, su **intensidad aritmética** es $I_{\text{op}} = W_{\text{flops}} / Q_{\text{bytes}}$. El rendimiento alcanzable está acotado por:
> $$
> P_{\text{att}}\!\left(I_{\text{op}}\right) = \min\!\left(F_{\text{peak}}, \; \beta_{\text{HBM}} \cdot I_{\text{op}}\right), \qquad I^* = \frac{F_{\text{peak}}}{\beta_{\text{HBM}}}.
> $$
> Los núcleos con $I_{\text{op}} < I^*$ están **limitados por ancho de banda de memoria**; los núcleos con $I_{\text{op}} \ge I^*$ están **limitados por cómputo**.

Para una NVIDIA H100 SXM5 ejecutando GEMMs densas en BF16, $F_{\text{peak}} = 989\text{ TFLOP/s}$ y $\beta_{\text{HBM}} = 3.35\text{ TB/s}$, dando un punto de cresta:

$$
I^*_{\text{H100, BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2 \text{ FLOPs/byte.}
$$

> **Proposición:** **Intensidad Operacional en Prefill frente a Decode.** Considere una proyección lineal $Y = X W^\top$ con $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ almacenada a $b_w$ bytes/parámetro y $T$ tokens activos simultáneos ($T = B \cdot S$ en prefill; $T = B$ en decode). El cómputo exige $W_{\text{flops}} = 2 T d_{\text{out}} d_{\text{in}}$ FLOPs y el tráfico HBM es $Q_{\text{bytes}} = b_w d_{\text{out}} d_{\text{in}} + b_a T (d_{\text{in}} + d_{\text{out}})$ bytes. En el régimen $T \ll \min(d_{\text{in}}, d_{\text{out}})$:
> $$
> I_{\text{op}}(T) = \frac{2 T d_{\text{out}} d_{\text{in}}}{b_w d_{\text{out}} d_{\text{in}} + b_a T (d_{\text{in}} + d_{\text{out}})} \approx \frac{2 T}{b_w}.
> $$

Las consecuencias son inmediatas:
- **Decode de Petición Única ($B = 1$, BF16 $b_w = 2$):** $I_{\text{op}} \approx 1\text{ FLOP/byte} \ll I^* \approx 295$. Más del $99.6\%$ de los Tensor Cores permanecen ociosos esperando a HBM.
- **Tamaño Crítico de Lote en Decode:** Saturar el cómputo exige $B^* \approx \frac{b_w}{2} I^*$. Reducir los pesos de BF16 ($b_w = 2$) a INT4 ($b_w = 0.5$) cuadruplica la intensidad aritmética y recorta la latencia mínima de decode hasta en $4\times$:
  $$
  t_{\text{decode}}^{\min}(B, S) = \frac{b_w P + 2 b_{\text{kv}} B L S n_{\text{kv}} d_h}{\beta_{\text{HBM}}}.
  $$
- **Prefill ($T = B \cdot S \ge 512$):** $I_{\text{op}}$ supera con holgura $I^*$, saturando los Tensor Cores.

### 2.2 Error de Cuantización y Cuantización Consciente de Activaciones (AWQ)

La cuantización uniforme simétrica a $b$ bits mapea un peso real $w \in [-w_{\max}, w_{\max}]$ con paso $\Delta = \frac{w_{\max}}{2^{b-1} - 1}$ hacia $\hat{w} = \Delta \cdot \operatorname{clip}\!\left(\lfloor w / \Delta \rceil, -(2^{b-1}-1), 2^{b-1}-1\right)$. Modelando el error de redondeo $\epsilon = \hat{w} - w$ como uniforme en $[-\Delta/2, \Delta/2]$ se obtiene el error cuadrático medio:

$$
\mathbb{E}\!\left[\epsilon^2\right] = \frac{1}{\Delta} \int_{-\Delta/2}^{\Delta/2} u^2 \, du = \frac{\Delta^2}{12}, \qquad \operatorname{SQNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\mathbb{E}[w^2]}{\Delta^2 / 12}\right) \approx 6.02\, b + C_{\text{dist}}.
$$

Cada bit perdido cuadruplica el ruido cuadrático ($6.02\text{ dB}$). En LLMs mayores a 6B parámetros, los valores atípicos emergentes en activaciones concentran magnitudes extremas en menos del $1\%$ de los canales de entrada $j$. Como el error de salida es $\Delta y = \sum_j (\hat{W}_{:, j} - W_{:, j}) x_j$, cuantizar los pesos que multiplican un $x_j$ enorme destruye la precisión. **AWQ** (Lin et al., 2024) introduce un reescalado por canal algebraicamente invariante $s \in \mathbb{R}_{>0}^{d_{\text{in}}}$:

$$
y = W x = \left(W \operatorname{diag}(s)\right)\!\left(\operatorname{diag}(s)^{-1} x\right),
$$

eligiendo $s_j = \left(\frac{1}{N}\sum_n |x_{n,j}|\right)^\beta$ ($\beta \in [0, 1]$). Amplificar una columna saliente de pesos por $s_j > 1$ sin agrandar el paso $\Delta$ del grupo reduce su error efectivo en factor $1/s_j$ conservando núcleos INT4 uniformes sin rutas de precisión mixta.

### 2.3 Atención Consciente de E/S (FlashAttention) y PagedAttention

La atención estándar materializa $S = Q K^\top \in \mathbb{R}^{N \times N}$ y $P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}$ en HBM, generando $\Theta(N d + N^2)$ accesos HBM. **FlashAttention** (Dao et al., 2022) particiona $Q, K, V$ en bloques que caben en SRAM de tamaño $M_{\text{SRAM}}$, manteniendo máximos parciales $m_i$ y denominadores $\ell_i$ por fila mediante reescalado *softmax* en línea:

$$
m_{\text{nuevo}} = \max(m_{\text{ant}}, \tilde{m}), \qquad \ell_{\text{nuevo}} = e^{m_{\text{ant}} - m_{\text{nuevo}}} \ell_{\text{ant}} + e^{\tilde{m} - m_{\text{nuevo}}} \tilde{\ell},
$$

reduciendo el tráfico HBM exacto a $\Theta\!\left(\frac{N^2 d^2}{M_{\text{SRAM}}}\right)$ —una reducción de E/S de $5\times\text{--}10\times$ en contextos largos.

Durante decode, **PagedAttention** (Kwon et al., 2023) divide la caché KV lógica de cada secuencia en páginas fijas de $B_{\text{tok}}$ tokens (típicamente $B_{\text{tok}} = 16$) enlazadas mediante tablas de bloques a direcciones físicas no contiguas. Solo la última página parcialmente ocupada desperdicia espacio, acotando la fragmentación interna a menos de $B_{\text{tok}} - 1$ tokens por solicitud ($< 4\%$) y permitiendo compartición *Copy-on-Write* de prefijos entre ramas paralelas.

### 2.4 Decodificación Especulativa: Teorema de Exactitud y Aceleración Esperada

> **Teorema:** **Decodificación Especulativa sin Pérdida (Leviathan et al., 2023; Chen et al., 2023).** Sean $q(\cdot \mid x_{<t})$ una distribución borrador rápida y $p(\cdot \mid x_{<t})$ la distribución del modelo objetivo. Muestree un candidato $x \sim q$, acéptelo con probabilidad $A(x) = \min\!\left(1, \frac{p(x)}{q(x)}\right)$ y, en caso de rechazo, remuestree un token sustituto desde la distribución residual:
> $$
> p'(x) = \frac{\max\!\left(0, \, p(x) - q(x)\right)}{\sum_{v \in \mathcal{V}} \max\!\left(0, \, p(v) - q(v)\right)}.
> $$
> Entonces el token finalmente emitido sigue **exactamente** la distribución objetivo $p(x)$.

**Demostración:** Obsérvese que la probabilidad global de aceptación es $\alpha = \sum_v q(v) \min\!\left(1, \frac{p(v)}{q(v)}\right) = \sum_v \min(p(v), q(v))$. Por tanto, la probabilidad de rechazo resulta:

$$
1 - \alpha = \sum_{v \in \mathcal{V}} \left(p(v) - \min(p(v), q(v))\right) = \sum_{v \in \mathcal{V}} \max(0, p(v) - q(v)),
$$

exactamente igual al denominador de $p'(x)$. La probabilidad total de emitir cualquier token $x \in \mathcal{V}$ suma la aceptación directa más el remuestreo tras rechazo:

$$
P_{\text{spec}}(x) = q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right) + (1 - \alpha) \cdot \frac{\max(0, p(x) - q(x))}{1 - \alpha} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x). \quad \blacksquare
$$

Como cada verificación paralela de $\gamma$ tokens borrador produce entre $1$ y $\gamma + 1$ tokens, bajo tasa de aceptación i.i.d. $\alpha$, el número esperado de tokens emitidos por ciclo es la serie geométrica truncada:

$$
\mathbb{E}[N_{\text{tok}}] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}.
$$

Si cada paso borrador cuesta $c \cdot t_{\text{target}}$ ($c \ll 1$) y verificar $\gamma$ tokens en paralelo cuesta $\approx t_{\text{target}}$, la aceleración esperada en tiempo real es:

$$
\text{Aceleración}(\gamma, \alpha, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}.
$$

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los motores de servicio en producción (vLLM, TensorRT-LLM, SGLang) integran: (1) **Pools Desagregados de Prefill y Decode** (DistServe / Splitwise), aislando nodos saturados de cómputo (*prefill*) de nodos sensibles a latencia (*decode*) y transfiriendo cachés KV por NVLink/InfiniBand RDMA; (2) **CUDA Graphs**, capturando el grafo estático de ejecución de decode para suprimir los $5\text{--}20\,\mu\text{s}$ de sobrecosto de lanzamiento en CPU por núcleo; y (3) **Verificación Especulativa y Asignadores Paginados**.

La siguiente implementación de referencia en PyTorch presenta el núcleo exacto de verificación por muestreo de rechazo en decodificación especulativa y un analizador de latencia Roofline con formas tensoriales explícitas.

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import torch


def speculative_verify_step(
    draft_tokens: torch.Tensor,   # Forma: (gamma,), int64 IDs propuestos
    draft_probs: torch.Tensor,    # Forma: (gamma, V), q(v | prefijo, x_{<i})
    target_probs: torch.Tensor,   # Forma: (gamma + 1, V), p(v | prefijo, x_{<i})
) -> Tuple[torch.Tensor, int]:
    """
    Ejecuta verificación exacta por muestreo de rechazo para gamma tokens borrador
    según Leviathan et al. (2023). Retorna los tokens aceptados más un token
    de bonificación o remuestreado (longitud en [1, gamma + 1]) y el total aceptado.
    """
    gamma, V = draft_probs.shape
    assert draft_tokens.shape == (gamma,)
    assert target_probs.shape == (gamma + 1, V)

    device = draft_tokens.device
    eps = 1e-12

    # Extraer p(x_i) y q(x_i) a lo largo del eje del vocabulario: Forma (gamma,)
    idx = draft_tokens.unsqueeze(-1)                                      # (gamma, 1)
    p_x = torch.gather(target_probs[:gamma], dim=-1, index=idx).squeeze(-1)  # (gamma,)
    q_x = torch.gather(draft_probs, dim=-1, index=idx).squeeze(-1)           # (gamma,)

    accept_probs = torch.clamp(p_x / (q_x + eps), max=1.0)                # (gamma,)
    uniform_draws = torch.rand(gamma, device=device, dtype=p_x.dtype)     # (gamma,)
    accepted_mask = uniform_draws <= accept_probs                         # (gamma,)

    # Localizar primer índice de rechazo (o gamma si todos son aceptados)
    reject_indices = torch.nonzero(~accepted_mask, as_tuple=False).flatten()
    if reject_indices.numel() > 0:
        first_reject = int(reject_indices[0].item())
        # Remuestrear desde la residual normalizada max(0, p - q) en first_reject
        residual = torch.clamp(
            target_probs[first_reject] - draft_probs[first_reject], min=0.0
        )                                                                 # (V,)
        residual_sum = residual.sum()
        if residual_sum > eps:
            residual = residual / residual_sum
        else:
            residual = target_probs[first_reject]
        next_token = torch.multinomial(residual, num_samples=1)           # (1,)
        emitted = torch.cat([draft_tokens[:first_reject], next_token], dim=0)
        return emitted, first_reject
    else:
        # Todos los gamma tokens aceptados: muestrear token extra desde p_{gamma}
        bonus_token = torch.multinomial(target_probs[gamma], num_samples=1)  # (1,)
        emitted = torch.cat([draft_tokens, bonus_token], dim=0)
        return emitted, gamma


@dataclass(frozen=True)
class AcceleratorSpec:
    name: str
    peak_tflops: float      # Techo de cómputo denso (TFLOP/s) para el dtype activo
    hbm_bw_tb_s: float      # Ancho de banda HBM fuera de chip (TB/s)
    hbm_capacity_gb: float  # Capacidad total de HBM (GB)

    @property
    def ridge_point(self) -> float:
        """Punto de cresta I* en FLOPs/byte."""
        return self.peak_tflops / self.hbm_bw_tb_s


def estimate_decode_step_ms(
    spec: AcceleratorSpec,
    num_params_b: float,     # Miles de millones de parámetros (p. ej., 70.0)
    bytes_per_weight: float, # 2.0 (BF16), 1.0 (FP8), 0.5 (INT4)
    batch_size: int,
    seq_len: int,
    num_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_kv: float = 2.0,
) -> Tuple[float, float, str]:
    """
    Calcula la cota inferior Roofline de latencia de decode (ms), la intensidad aritmética
    y el régimen cuello de botella ('memory-bound' vs 'compute-bound').
    """
    params = num_params_b * 1e9
    weight_bytes = params * bytes_per_weight
    kv_bytes = 2.0 * batch_size * num_layers * seq_len * n_kv_heads * head_dim * bytes_per_kv
    total_bytes = weight_bytes + kv_bytes

    flops = 2.0 * params * batch_size + 4.0 * batch_size * num_layers * seq_len * n_kv_heads * head_dim
    intensity = flops / total_bytes

    t_mem_s = total_bytes / (spec.hbm_bw_tb_s * 1e12)
    t_comp_s = flops / (spec.peak_tflops * 1e12)
    regime = "memory-bound" if t_mem_s >= t_comp_s else "compute-bound"
    return max(t_mem_s, t_comp_s) * 1e3, intensity, regime
```

### Mejores Prácticas de Ingeniería en Producción

- **Prefill Fragmentado (*Chunked Prefill*) y Desagregación:** Mezclar un *prefill* de 32K tokens con decodificaciones en curso congela la latencia inter-token de todos los usuarios durante cientos de milisegundos. Los planificadores modernos dividen los prefills largos en bloques de 512–2,048 tokens (Sarathi-Serve) o separan físicamente los pools de prefill y decode sobre RDMA.
- **GEMMs FP8 en Hopper/Blackwell:** Utilizar pesos y activaciones FP8 (E4M3) duplica el techo de los Tensor Cores ($1{,}979\text{ TFLOP/s}$ en H100) y reduce a la mitad el tráfico de pesos HBM, conservando perplejidad prácticamente intacta ($< 0.1\%$ de degradación) mediante escalas dinámicas por bloque.
- **Paralelismo Tensorial frente a Pipeline:** Para decode de baja latencia en modelos de 70B–405B, el **Paralelismo Tensorial intra-nodo por NVLink (TP=4 o TP=8)** suma linealmente el ancho de banda HBM entre GPUs ($8 \times 3.35 = 26.8\text{ TB/s}$) con latencias AllReduce inferiores a $\sim 15\,\mu\text{s}$ por capa.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

### Comparación de Hardware de Aceleración y Técnicas de Inferencia

| Hardware / Técnica | Mecanismo Clave | Perfil Cómputo / Ancho de Banda | Impacto en Latencia (TPOT / TTFT) | Ganancia de Caudal | Compromiso Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA H100 SXM5 (BF16 / FP8) | Hopper Tensor Cores + HBM3 | $989 / 1{,}979\text{ TFLOP/s}$; $3.35\text{ TB/s}$ | Referencia base | Alta con FP8 + loteo | Punto de cresta alto ($295\text{--}590$ FLOPs/B) |
| NVIDIA B200 (FP8 / FP4) | Blackwell Tensor Cores + HBM3e | $\approx 4.5 / 9.0\text{ PFLOP/s}$; $8.0\text{ TB/s}$ | $\sim 2.4\times$ mayor BW decode | Escalado masivo FP4 y NVLink5 | Envolvente térmica y refrigeración líquida |
| Google TPU v5p / Trillium | MXU sistólico + ICI Toro 3D | Alta bisección ICI, HBM2e/3 | Latencia muy determinista | Líder en TCO a megaescala | Restricciones de formas estáticas XLA |
| ASICs basados en SRAM (Groq / Cerebras) | SRAM en chip elimina HBM | $80\text{ TB/s+}$ en chip | TPOT ultrabajo ($< 2\text{ ms}$) | Altísima velocidad por usuario | Muchos chips para modelos de 70B+ |
| FlashAttention-2 / 3 | Teselado SRAM + TMA asíncrono | $\Theta(N^2 d^2 / M)$ E/S HBM | $2\times\text{--}4\times$ prefill largo | Habilita contextos de 128K+ | Kernels CUDA específicos por arquitectura |
| PagedAttention + Loteo Continuo | Páginas KV + sched. iteración | $< 4\%$ fragmentación KV | Leve costo de tabla de bloques | $2\times\text{--}4\times$ goodput | Indirección en tabla de bloques |
| INT4 Solo Pesos (AWQ / GPTQ) | Pesos 4-bit, cómputo FP16 | $4\times$ compresión BW pesos | $2.5\times\text{--}3.5\times$ TPOT lote bajo | Decae en lotes grandes $B$ | Ligera pérdida en matemáticas/código |
| Decodificación Especulativa (Draft / EAGLE) | Verificación paralela de $\gamma$ tok | Cambia FLOPs ociosos por tokens | $2\times\text{--}3.5\times$ aceleración TPOT | Cae en lotes grandes $B$ | Sensible a tasa de aceptación $\alpha$ |

> **Modo de fallo:** **Valores Atípicos Emergentes que Rompen la Cuantización INT8 Ingenua.** Dettmers et al. (2022) descubrieron que en Transformers mayores a $\sim 6.7\text{B}$ parámetros emergen dimensiones sistemáticas de activación con magnitudes $20\times\text{--}100\times$ mayores que la mediana en todas las capas. La cuantización INT8 por tensor estira el paso $\Delta$ para abarcar esos extremos, colapsando el $99.9\%$ restante de canales hacia cero y arruinando la perplejidad si no se aplica SmoothQuant, escalado AWQ o FP8 por bloques.

> **Modo de fallo:** **Colapso de la Decodificación Especulativa en Lotes Altos o Temperatura Alta.** Dado que la verificación procesa $B \cdot (\gamma + 1)$ tokens simultáneamente, en cuanto $B \cdot (\gamma + 1)$ supera el punto de cresta $I^*$, la verificación deja de ser gratuita y se vuelve limitada por cómputo, anulando la aceleración. Asimismo, una temperatura alta o un cambio de dominio reducen $\alpha$, haciendo que el costo $\gamma c$ del borrador ralentice la generación frente a decodificación estándar.

> **Modo de fallo:** **Cascadas de Expulsión de Caché KV.** Bajo picos súbitos de peticiones de contexto largo, las páginas físicas saturan la HBM, forzando al planificador a expulsar páginas a DRAM por PCIe o recomputar prefijos. Sin control estricto de admisión y enrutamiento consciente de prefijos, las colas de latencia (p99 TTFT/TPOT) se degradan catastróficamente.

### Fronteras Abiertas de Investigación

1. **Punto Flotante de Microescalado (MXFP4 / NVFP4):** Formatos flotantes nativos de 4 bits con exponentes compartidos de 8 bits cada 16–32 elementos, acercando la precisión de FP8 a los núcleos Tensor de 4 bits en silicio Blackwell.
2. **Cabezas Especulativas en Espacio de Características (Medusa y EAGLE):** Sustituir modelos borradores separados por cabezas ligeras que predicen tokens futuros directamente desde los estados ocultos penúltimos del modelo objetivo, elevando $\alpha > 0.85$ con verificación en árbol.
3. **Arquitecturas Híbridas Subcuadráticas de Espacio de Estados:** Intercalar capas de atención global con atención de ventana deslizante o capas recurrentes lineales (Mamba-2 / Jamba) para acotar el crecimiento de memoria KV a $O(1)$ en contextos de millones de tokens.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Latencia Roofline en Decode y Tamaño Crítico de Lote en H100 SXM5
Una NVIDIA H100 SXM5 ofrece $F_{\text{peak}} = 989\text{ TFLOP/s}$ (BF16) y $\beta_{\text{HBM}} = 3.35\text{ TB/s}$. Considere servir un Transformer denso de $P = 70\text{B}$ con caché KV despreciable (prompt corto) durante decode autorregresivo.
1. Calcule el TPOT teórico mínimo en $B = 1$ (y tokens/segundo máximos) si los pesos se almacenan en (a) BF16 ($b_w = 2$ bytes, en 2 GPUs con $6.70\text{ TB/s}$ combinados asumiendo escalado ideal TP=2) y (b) INT4 solo pesos ($b_w = 0.5$ bytes, en 1 sola GPU con $3.35\text{ TB/s}$).
2. Usando la aproximación Roofline $I_{\text{op}}(B) \approx \frac{2 B}{b_w}$, determine el tamaño crítico de lote $B^*$ para pasar de limitado por memoria a limitado por cómputo en una H100 (aritmética BF16) para pesos BF16 frente a INT4.
:::solution
1. **Latencia mínima de decode en $B = 1$:**
- **(a) BF16 en 2 GPUs H100 (TP=2):** El volumen de pesos es $2 \times 70\text{ GB} = 140\text{ GB}$ y el ancho de banda agregado es $6{,}700\text{ GB/s}$:
$$
t_{\text{TPOT}}^{\text{BF16}} \ge \frac{140\text{ GB}}{6{,}700\text{ GB/s}} \approx 20.90\text{ ms} \implies \text{máx. } 47.9\text{ tokens/s.}
$$
- **(b) INT4 solo pesos en 1 GPU H100:** El volumen de pesos es $0.5 \times 70\text{ GB} = 35\text{ GB}$ con $3{,}350\text{ GB/s}$:
$$
t_{\text{TPOT}}^{\text{INT4}} \ge \frac{35\text{ GB}}{3{,}350\text{ GB/s}} \approx 10.45\text{ ms} \implies \text{máx. } 95.7\text{ tokens/s.}
$$
Una sola GPU en INT4 logra el **doble** de velocidad por usuario que 2 GPUs en BF16 (a mitad de costo de hardware) únicamente por comprimir el tráfico de pesos.

2. **Tamaño crítico de lote $B^*$:**
El punto de cresta BF16 de H100 es $I^* = \frac{989}{3.35} \approx 295.2\text{ FLOPs/byte}$. Igualando $\frac{2 B^*}{b_w} = I^*$ se obtiene $B^* = \frac{b_w}{2} I^*$:
- **Pesos BF16 ($b_w = 2$):** $B^* \approx 295$ secuencias concurrentes.
- **Pesos INT4 ($b_w = 0.5$, descuantizados a BF16 en registros):** $B^* \approx 0.25 \times 295.2 \approx 74$ secuencias concurrentes.
Por ello, la cuantización solo-pesos INT4 pierde ventaja de latencia frente a BF16 cuando el lote crece hacia $B \gtrsim 150\text{--}300$, pues ambos saturan el mismo techo de Tensor Cores BF16 (mientras FP8 o FP4 nativos también duplican o cuadruplican $F_{\text{peak}}$).
:::

:::exercise Optimización de Aceleración Esperada en Decodificación Especulativa
Un sistema de decodificación especulativa combina un modelo borrador de 1B y un objetivo de 70B con razón de latencia $c = 0.05$ y tasa media de aceptación por token $\alpha = 0.80$.
1. Calcule el número esperado de tokens emitidos por verificación $\mathbb{E}[N_{\text{tok}}]$ y la aceleración en tiempo real para $\gamma = 3$, $\gamma = 5$ y $\gamma = 10$.
2. Explique intuitivamente por qué la aceleración sube al principio con $\gamma$ y luego cae para $\gamma$ demasiado grande.
:::solution
Recordando $\mathbb{E}[N_{\text{tok}}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$ y $\text{Aceleración} = \frac{\mathbb{E}[N_{\text{tok}}]}{\gamma c + 1}$, con $1 - \alpha = 0.20$:
1. Evaluando cada longitud $\gamma$:
- **$\gamma = 3$:** $\alpha^4 = 0.8^4 = 0.4096$.
$$
\mathbb{E}[N_{\text{tok}}] = \frac{1 - 0.4096}{0.20} = 2.952, \qquad \text{Aceleración} = \frac{2.952}{3(0.05) + 1} = \frac{2.952}{1.15} \approx 2.57\times.
$$
- **$\gamma = 5$:** $\alpha^6 = 0.8^6 = 0.262144$.
$$
\mathbb{E}[N_{\text{tok}}] = \frac{1 - 0.262144}{0.20} = 3.689, \qquad \text{Aceleración} = \frac{3.689}{5(0.05) + 1} = \frac{3.689}{1.25} \approx 2.95\times.
$$
- **$\gamma = 10$:** $\alpha^{11} = 0.8^{11} \approx 0.08590$.
$$
\mathbb{E}[N_{\text{tok}}] = \frac{1 - 0.08590}{0.20} = 4.571, \qquad \text{Aceleración} = \frac{4.571}{10(0.05) + 1} = \frac{4.571}{1.50} \approx 3.05\times.
$$
(Para $\gamma = 15$, $\mathbb{E}[N_{\text{tok}}] \approx 4.859$ y el denominador vale $1.75$, cayendo la aceleración a $2.78\times$.)
2. Al crecer $\gamma$, el rendimiento marginal esperado de redactar un token adicional decae exponencialmente como $\alpha^\gamma$ (acotado por $\frac{1}{1-\alpha} = 5$ tokens), mientras el costo secuencial del borrador $\gamma c$ crece linealmente sin límite. Superado el óptimo ($\gamma^* \approx 8\text{--}10$), los tokens tardíos casi siempre se descartan por rechazos previos.
:::

:::exercise Complejidad de E/S HBM en FlashAttention frente a Atención Estándar
Considere una cabeza de atención con longitud $N = 16{,}384$ y dimensión $d_h = 128$ en BF16 ($2$ bytes/elemento), con capacidad SRAM disponible $M_{\text{SRAM}} = 256\text{ KB}$ ($131{,}072$ elementos BF16).
1. Estime el volumen de lecturas/escrituras HBM de la **atención estándar materializada** (leyendo y escribiendo las matrices $S$ y $P$ de tamaño $N \times N$ en BF16).
2. Usando la expresión de E/S de FlashAttention $\Theta\!\left(\frac{N^2 d_h^2}{M_{\text{SRAM}}}\right)$ elementos en BF16, calcule el orden de magnitud de la reducción en tráfico HBM.
:::solution
1. **Tráfico HBM de atención estándar para $S$ y $P$:**
La matriz de atención posee $N^2 = (16{,}384)^2 \approx 2.684 \times 10^8$ entradas. En BF16 ($2$ bytes/entrada), una sola matriz $N \times N$ ocupa $\approx 536.9\text{ MB}$. La atención estándar ejecuta: escribir $S$ ($536.9\text{ MB}$), leer $S$ y escribir $P$ en softmax ($1{,}073.7\text{ MB}$), y leer $P$ para $PV$ ($536.9\text{ MB}$), totalizando $\approx 2.15\text{ GB}$ de tráfico HBM para **una sola cabeza de una sola capa** (frente a los $16.8\text{ MB}$ de $Q, K, V, O$).
2. **Tráfico HBM de FlashAttention:**
Evaluando el término principal en elementos:
$$
\text{Elementos}_{\text{FA}} \approx \frac{(16{,}384)^2 \times 128^2}{131{,}072} = \frac{2.684 \times 10^8 \times 16{,}384}{131{,}072} \approx 3.355 \times 10^7 \text{ elementos} \implies \approx 67.1\text{ MB}
$$
(hasta un factor constante pequeño de $2\text{--}4\times$ por la transferencia de bloques $Q, K, V, O$, es decir $\approx 134\text{--}268\text{ MB}$). Frente a $2.15\text{ GB}$, FlashAttention recorta el tráfico HBM entre $8\times$ y $16\times$ sin reservar jamás memoria $O(N^2)$.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Williams, S., Waterman, A., & Patterson, D. (2009).** *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM, 52(4), 65–76. Introduce el modelo visual Roofline y el concepto de intensidad aritmética para diagnosticar si un núcleo está limitado por cómputo o por ancho de banda de memoria; constituye la herramienta analítica central para explicar la asimetría entre *prefill* y *decode*.
2. **Jouppi, N. P., Young, C., Patil, N., Patterson, D., Agrawal, G., Bajwa, R., ... & Yoon, D. H. (2017).** *In-Datacenter Performance Analysis of a Tensor Processing Unit.* Proceedings of the 44th Annual International Symposium on Computer Architecture (ISCA), pp. 1–12. Presenta la microarquitectura de arreglos sistólicos de la primera TPU de Google y cuantifica ganancias de un orden de magnitud en rendimiento por vatio frente a CPUs y GPUs contemporáneas en inferencia neuronal.
3. **Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022).** *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* Advances in Neural Information Processing Systems (NeurIPS), 35, 16344–16359. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135). Diseña un algoritmo exacto de atención teselada dentro de la SRAM en chip mediante *softmax* en línea, evitando materializar matrices cuadráticas en HBM y multiplicando la velocidad en contextos largos.
4. **Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022).** *Orca: A Distributed Serving System for Transformer-Based Generative Models.* Proceedings of the 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 521–538. Propone el loteo continuo a nivel de iteración (*iteration-level scheduling*), permitiendo insertar nuevas peticiones y retirar secuencias terminadas en cada paso de decodificación sin esperar al prompt más largo del lote.

### Sistemas Modernos, Escalamiento e Investigación en Seguridad

5. **Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023).** *Efficient Memory Management for Large Language Model Serving with PagedAttention.* Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), pp. 611–626. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180). Traslada la paginación de memoria virtual de sistemas operativos a la caché KV en vLLM, reduciendo el desperdicio por fragmentación por debajo del 4 % y elevando el caudal multiusuario entre 2x y 4x.
6. **Leviathan, Y., Kalman, M., & Matias, Y. (2023).** *Fast Inference from Transformers via Speculative Decoding.* Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202, pp. 19274–19286. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192). Demuestra matemáticamente que generar tokens candidatos con un modelo borrador ligero y verificarlos en paralelo mediante muestreo por rechazo acelera la inferencia 2x–3x preservando de forma exacta la distribución objetivo.
7. **Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022).** *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* Advances in Neural Information Processing Systems (NeurIPS), 35, 30318–30332. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339). Descubre la aparición de canales atípicos de gran magnitud por encima de 6.7B parámetros y propone descomposición en precisión mixta para reducir a la mitad la memoria de inferencia sin pérdida de exactitud.
8. **Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).** *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* International Conference on Learning Representations (ICLR). [arXiv:2210.17323](https://arxiv.org/abs/2210.17323). Adapta la cuantización de segundo orden basada en la inversa del Hessiano para comprimir modelos de 175B parámetros a 3–4 bits en pocas horas de GPU con degradación mínima de perplejidad.
9. **Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024).** *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration.* Proceedings of Machine Learning and Systems (MLSys), 6. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978). Demuestra que proteger cerca del 1 % de pesos alineados con activaciones salientes mediante escalado por canal permite cuantización INT4 rápida en hardware sin sobreajustarse al conjunto de calibración.
10. **Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., & Zhang, H. (2024).** *DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized Large Language Model Serving.* Proceedings of the 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI). Elimina la interferencia mutua entre fases al asignar *prefill* (limitado por cómputo) y *decode* (limitado por ancho de banda) a conjuntos separados de GPUs, maximizando el *goodput* bajo SLOs estrictos de TTFT y TPOT.

### Libros de Texto, Benchmarks y Referencias de Ingeniería

11. **Dao, T. (2024).** *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* International Conference on Learning Representations (ICLR). [arXiv:2307.08691](https://arxiv.org/abs/2307.08691). Reduce las operaciones fuera de multiplicaciones matriciales y mejora el reparto de trabajo entre *warps* dentro de los multiprocesadores GPU, alcanzando entre 50 % y 73 % de la utilización pico teórica de Tensor Cores.
12. **Gholami, A., Yao, Z., Kim, S., Hooper, C., Mahoney, M. W., & Keutzer, K. (2024).** *AI and Memory Wall.* IEEE Micro, 44(3), 33–39. Cuantifica la brecha creciente entre el escalamiento histórico de FLOPs y el ancho de banda DRAM/HBM, enmarcando el movimiento de datos como el principal límite físico del hardware para LLMs.
13. **Hennessy, J. L., & Patterson, D. A. (2019).** *Computer Architecture: A Quantitative Approach* (6th ed.). Morgan Kaufmann. Obra de referencia indispensable sobre jerarquías de memoria, microarquitectura SIMT de GPUs, aceleradores específicos de dominio y modelado cuantitativo Roofline para ingeniería de sistemas de IA.

