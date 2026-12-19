# Grandes Modelos de Lenguaje (LLMs)

Cada vez que tu teléfono completa un mensaje de texto por ti, estás viendo a un pariente diminuto de un **Gran Modelo de Lenguaje (LLM)**. Ahora imagina escalar ese sencillo juego de adivinar la siguiente palabra a un sistema que ha leído miles de millones de páginas de libros, sitios web, manuales y código, y ocurre algo asombroso: para acertar la siguiente palabra en cualquier tema del mundo, el modelo se ve obligado a aprender gramática, hechos, lógica y resolución de problemas en el camino. Partiendo de esa intuición cercana, esta lección asciende al rigor científico de posgrado de los LLMs como distribuciones de probabilidad autorregresivas sobre secuencias discretas de tokens, cubriendo cuatro pilares esenciales: **objetivos de modelado del lenguaje en teoría de la información**, **geometría de tokenización subpalabra**, **alineamiento y optimización de razonamiento en post-entrenamiento** y **física de inferencia limitada por ancho de banda de memoria (caché KV, techos *roofline* de *prefill*/*decode* y Mezcla Dispersa de Expertos)**.

> **Idea clave:** La predicción del siguiente token no es coincidencia superficial de patrones: por la dualidad de codificación de fuentes de Shannon, reducir la entropía cruzada hacia la entropía real del lenguaje obliga a un LLM a descubrir representaciones internas compactas de lógica, causalidad y conocimiento del mundo; sin embargo, al momento de servirlo, la decodificación autorregresiva está **estrictamente limitada por el ancho de banda HBM**, convirtiendo la geometría de la caché KV y la precisión numérica en el cuello de botella decisivo.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Al ver a un asistente de inteligencia artificial escribir poesía, depurar código o explicar historia, es fácil suponer que esconde un cerebro misterioso imposible de entender. En realidad, el truco central detrás de todo Gran Modelo de Lenguaje parte de una idea cotidiana que ya conoces: un **super-autocompletado**.

Imagina a un amigo que pasó mil vidas leyendo casi todos los libros públicos, enciclopedias, recetas, manuales técnicos y conversaciones jamás escritos. Si comienzas una frase —"Para hornear pan de masa madre, primero debes..."— tu amigo no busca una ficha guardada en un archivador. En cambio, predice la palabra más sensata que sigue ("mezclar"), la añade a la frase, predice la siguiente ("harina") y repite ese ciclo una y otra vez hasta construir una guía completa y coherente.

¿Por qué un juego tan simple produce inteligencia real? Piensa en una novela policíaca cuya última frase dice: *"Por lo tanto, el verdadero ladrón debe ser..."* No puedes adivinar el nombre correcto repitiendo frases bonitas de memoria: tienes que seguir la trama, cruzar las coartadas y deducir quién estuvo en cada lugar. A escala masiva, volverse excelente prediciendo la siguiente palabra obliga al modelo a construir un mapa interno de cómo funciona el mundo.

### Cómo Funciona en 3 Pasos Simples

1. **Cortar el texto en piezas manejables (Tokens).** Antes de leer nada, el modelo divide las frases en fragmentos frecuentes llamados **tokens**: palabras cortas completas como "sol" o piezas reutilizables como "in-", "creí" y "-ble". Esto mantiene su diccionario compacto y le permite manejar jerga, palabras nuevas y decenas de idiomas sin atascarse.
2. **Leer la biblioteca y practicar predicciones (Preentrenamiento).** El modelo recorre billones de piezas de texto. En cada fragmento, tapa la pieza siguiente, intenta adivinarla, comprueba la respuesta real y ajusta suavemente sus perillas internas para acertar un poco mejor la próxima vez. Tras miles de millones de rondas, absorbe gramática, hechos, programación y patrones de razonamiento.
3. **Aprender buenos modales y hábitos útiles (Post-entrenamiento).** Un autocompletado crudo solo continúa textos: si le haces una pregunta, podría responder con cinco preguntas más como si fuera un examen. Por eso los entrenadores lo guían con ejemplos de respuestas claras, honestas y útiles, premiando las que realmente resuelven el problema del usuario de forma segura y convirtiendo un predictor en un verdadero asistente.

### Ejemplo de la Vida Real

Piensa en cocinar la cena junto a un chef experimentado que conoce miles de recetas. Le dices: *"Tengo pollo, limones, ajo y romero; dame un plan de cena en 20 minutos."*

Al presionar Enviar, el LLM lee primero toda tu petición de un solo barrido, como el chef observando los ingredientes sobre la encimera. Luego escribe su respuesta **una pieza de palabra a la vez**, releyendo lo que ya escribió en cada paso para mantener coherentes los tiempos y pasos. Si mantienes baja su "perilla de creatividad", te dará siempre la receta clásica y confiable de pollo al limón; si la subes un poco, explorará combinaciones más originales sin perder el sentido.

### Lo Que Acabas de Aprender

- **Los LLMs son un super-autocompletado a escala mundial:** Escriben respuestas pieza por pieza prediciendo qué sigue con mayor naturalidad a partir de todo lo escrito hasta ese momento.
- **Predecir bien obliga a comprender de verdad:** Para acertar la siguiente palabra en lógica, código o historias de misterio, el modelo no puede limitarse a copiar frases; debe comprimir reglas, hechos y causa-efecto en su memoria.
- **El acompañamiento convierte al predictor en asistente:** El preentrenamiento aporta conocimiento general, mientras que el post-entrenamiento le enseña a seguir instrucciones, ser útil y sostener una conversación segura.

:::quickcheck ¿Por qué un LLM a veces suena muy seguro aunque un dato sea incorrecto?
Imagina que le preguntas a un LLM el año exacto de publicación de un boletín local poco conocido que apenas vio durante su entrenamiento, y responde con fluidez dando una fecha convincente pero falsa. Según cómo funciona la predicción de la siguiente palabra, ¿por qué ocurrió eso?
:::answer
Porque el LLM construye su respuesta eligiendo las piezas de palabras más probables según el patrón de la frase, no consultando un archivador verificado. Cuando no recuerda con firmeza un dato raro, un año con aspecto realista sigue pareciendo una continuación más natural que detenerse; por eso conectar los LLMs con buscadores o documentos reales es tan importante cuando se exige precisión factual estricta.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La formulación matemática del modelado del lenguaje nace con Claude Shannon (1948, 1951), quien definió la tasa de entropía del inglés y modeló el texto como un proceso de Márkov de orden $n$. Durante medio siglo, los modelos estadísticos de $n$-gramas con suavizado de Kneser–Ney dominaron el reconocimiento de voz y la traducción automática, pero chocaron frontalmente contra la **maldición de la dimensionalidad**: estimar tablas de transición sobre un vocabulario $|\mathcal{V}| = 50{,}000$ para un contexto $n = 5$ exige $|\mathcal{V}|^5 \approx 3.1 \times 10^{23}$ entradas, asignando probabilidad cero a casi cualquier frase nueva.

Yoshua Bengio et al. (2003) superaron esta dispersión discreta al introducir los **Modelos Neuronales Probabilísticos del Lenguaje**, proyectando tokens discretos en embeddings distribuidos continuos $E \in \mathbb{R}^{|\mathcal{V}| \times D}$ para que palabras semánticamente afines compartan fuerza estadística. Cuatro hitos posteriores transformaron los modelos de lenguaje en motores cognitivos de propósito general:

1. **Tokenización por Subpalabras (2016):** Sennrich, Haddow y Birch adaptaron **Byte-Pair Encoding (BPE)** a la traducción neuronal de vocabulario abierto, eliminando tokens desconocidos mientras mantenían $|\mathcal{V}|$ compacto ($32\text{K}$–$256\text{K}$).
2. **Preentrenamiento Autorregresivo No Supervisado (2018–2020):** Radford et al. (GPT-1, GPT-2) y Brown et al. (GPT-3, 175B parámetros) demostraron que escalar Transformers decodificadores hace emerger el **aprendizaje en contexto (ICL)**: adaptarse a tareas nuevas solo a partir de ejemplos en el *prompt*, sin actualizar gradientes.
3. **Escalado Óptimo en Cómputo y Alineamiento Post-Entrenamiento (2022–2023):** Hoffmann et al. (2022) establecieron las leyes conjuntas de escalado parámetro–datos, mientras Ouyang et al. (2022, InstructGPT) definieron el flujo moderno de post-entrenamiento —**Ajuste Fino Supervisado (SFT)** seguido de **Aprendizaje por Refuerzo a partir de Retroalimentación Humana (RLHF)**— alineando predictores crudos para seguir instrucciones de forma útil, veraz y segura.
4. **MoE Disperso y RL con Recompensas Verificables (2024–Presente):** Los LLMs de frontera desacoplan la capacidad total de conocimiento de los FLOPs por token mediante **Mezcla Dispersa de Expertos (MoE)** y superan la imitación mediante **RL con Recompensas Verificables (RLVR)**, asignando cómputo dinámico en tiempo de prueba a cadenas de pensamiento multipaso.

### Formulación Formal del Problema

Dado un vocabulario finito de subpalabras $\mathcal{V}$ de tamaño $V = |\mathcal{V}|$ y un tokenizador $\tau: \Sigma^* \to \mathcal{V}^*$ que mapea cadenas de bytes UTF-8 a secuencias de tokens $x = (x_1, \dots, x_T) \in \mathcal{V}^T$, un LLM autorregresivo define una distribución condicional parametrizada por $\theta \in \mathbb{R}^N$ mediante la regla exacta de la cadena de la probabilidad:

$$
p_\theta(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} p_\theta\big(x_t \mid x_1, \dots, x_{t-1}\big) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
$$

En cada paso $t$, el Transformer mapea $x_{<t}$ a un estado oculto final $h_t \in \mathbb{R}^D$, proyecta mediante la matriz de salida $W_U \in \mathbb{R}^{V \times D}$ a logits $z_t = W_U h_t \in \mathbb{R}^V$, y devuelve $p_\theta(x_t = v \mid x_{<t}) = \frac{\exp(z_{t, v})}{\sum_{v' \in \mathcal{V}} \exp(z_{t, v'})}$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathcal{V}, V$ | Conjunto finito, $\mathbb{Z}_{> 0}$ | Vocabulario de subpalabras y su cardinalidad ($V \in [32\text{K}, 256\text{K}]$) |
| $x_{1:T}, x_{<t}$ | $\mathcal{V}^T, \mathcal{V}^{t-1}$ | Secuencia de $T$ tokens y prefijo causal estricto anterior al token $t$ |
| $z_t$ | $\mathbb{R}^V$ | Vector de logits del siguiente token en el paso $t$ ($z_t = W_U h_t$) |
| $\mathcal{L}_{\text{NLL}}, \text{PPL}, \text{BPB}$ | $\mathbb{R}_{> 0}$ | Log-verosimilitud negativa (nats/token), Perplejidad y Bits por Byte |
| $\tau, k, p$ | $\mathbb{R}_{> 0}, \mathbb{Z}_{> 0}, (0, 1]$ | Temperatura de muestreo, corte Top-$k$ y masa acumulada Nucleus Top-$p$ |
| $N, N_{\text{active}}$ | $\mathbb{Z}_{> 0}$ | Parámetros totales y parámetros activos por token (en MoE: $N_{\text{active}} \ll N$) |
| $L, H_{kv}, d_h$ | $\mathbb{Z}_{> 0}$ | Profundidad del Transformer, cabezas clave–valor por capa y dim. por cabeza |
| $s_{\text{bytes}}, \text{BW}_{\text{HBM}}$ | Bytes, Bytes/s | Precisión de almacenamiento (2 en bf16, 1 en fp8) y ancho de banda HBM |
| $M_{\text{KV}}$ | Bytes | Memoria VRAM total consumida por los tensores cacheados de claves y valores |

### 2.1 Entropía Cruzada, Perplejidad y Bits por Byte Invariantes al Tokenizador

> **Definición:** **Entropía Cruzada Autorregresiva y Perplejidad.** Sobre un corpus de evaluación de $T$ tokens extraído de la distribución real $P_{\text{data}}$, la log-verosimilitud negativa empírica (NLL) y la **Perplejidad (PPL)** se definen como:
> $$
> \mathcal{L}_{\text{NLL}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t}), \qquad \text{PPL}(\theta) = \exp\!\big(\mathcal{L}_{\text{NLL}}(\theta)\big) = \left(\prod_{t=1}^{T} \frac{1}{p_\theta(x_t \mid x_{<t})}\right)^{1/T}
> $$

En esperanza, $\mathbb{E}_{P_{\text{data}}}[\mathcal{L}_{\text{NLL}}(\theta)] = H(P_{\text{data}}, p_\theta) = H(P_{\text{data}}) + D_{\text{KL}}(P_{\text{data}} \,\|\, p_\theta)$. Como la entropía intrínseca $H(P_{\text{data}})$ no depende de $\theta$, minimizar la NLL del siguiente token equivale estrictamente a minimizar la divergencia de Kullback–Leibler hacia adelante respecto a la distribución verdadera del lenguaje.

**Error Crítico — La Perplejidad No Es Comparable entre Tokenizadores Distintos:** Un tokenizador con vocabulario más grande empaqueta más caracteres por token, inflando la perplejidad por token incluso si el modelo asigna *mayor* probabilidad a la misma cadena exacta de bytes UTF-8. Para comparar modelos con vocabularios diferentes de manera justa, las evaluaciones de posgrado normalizan por la longitud exacta en bytes $N_{\text{bytes}}$ usando **Bits por Byte (BPB)**:

$$
\text{BPB}(\theta) = \frac{N_{\text{tokens}}}{N_{\text{bytes}}} \cdot \frac{\mathcal{L}_{\text{NLL}}(\theta)}{\ln 2} = -\frac{1}{N_{\text{bytes}}} \sum_{t=1}^{N_{\text{tokens}}} \log_2 p_\theta(x_t \mid x_{<t})
$$

> **Proposición:** **Dualidad de Compresión Sin Pérdida (Codificación de Fuentes de Shannon).** Combinar cualquier LLM autorregresivo $p_\theta$ con un codificador aritmético produce un código binario prefijo sin pérdida cuya longitud comprimida para una cadena $S$ cumple $|C(S)| \le N_{\text{bytes}} \cdot \text{BPB}(\theta) + 2$ bits. Reducir los BPB exige extraer regularidades predictivas cada vez más profundas —gramática, matemáticas, hechos y estructura algorítmica— directamente en $\theta$.

### 2.2 Geometría de Decodificación: Temperatura, Top-$k$, Nucleus (Top-$p$) y Min-$p$

La decodificación voraz ($\arg\max_v z_{t,v}$) maximiza la verosimilitud local en cada paso pero suele colapsar en bucles repetitivos degenerados porque los modos planos de alta probabilidad carecen de la entropía del conjunto típico (Holtzman et al., 2020). El muestreo en producción reescala los logits con una temperatura $\tau > 0$:

$$
p_\tau(v \mid x_{<t}) = \frac{\exp(z_{t,v} / \tau)}{\sum_{v' \in \mathcal{V}} \exp(z_{t,v'} / \tau)}
$$

Cuando $\tau \to 0^+$, $p_\tau$ colapsa al argmax; cuando $\tau \to \infty$, tiende a la distribución uniforme $\text{Unif}(\mathcal{V})$. Para truncar la cola larga poco fiable de $10^5$ tokens improbables adaptándose dinámicamente a la entropía del modelo, el **Muestreo Nucleus (Top-$p$)** restringe el soporte al subconjunto más pequeño $\mathcal{V}^{(p)} \subseteq \mathcal{V}$ cuya masa acumulada alcanza $p \in (0, 1]$:

$$
\mathcal{V}^{(p)} = \arg\min_{S \subseteq \mathcal{V}} |S| \quad \text{s.a.} \quad \sum_{v \in S} p_\tau(v \mid x_{<t}) \ge p
$$

De modo análogo, el **Muestreo Min-$p$** conserva cada token que cumpla $p_\tau(v \mid x_{<t}) \ge p_{\min} \cdot \max_{v'} p_\tau(v' \mid x_{<t})$, ajustando el umbral proporcionalmente a la confianza máxima del modelo.

### 2.3 Física de Sistemas en Inferencia: Memoria Caché KV y Límites Roofline

El despliegue autorregresivo de LLMs se divide en dos regímenes físicos radicalmente distintos:

1. **Fase de Prefill (Procesamiento del Prompt):** Todos los $T_{\text{prompt}}$ tokens de entrada se procesan en paralelo en una sola pasada hacia adelante. Cada matriz de pesos $W \in \mathbb{R}^{D \times D}$ se lee una sola vez desde HBM y se multiplica contra $B \cdot T_{\text{prompt}}$ vectores, logrando alta intensidad aritmética $\text{AI}_{\text{prefill}} \approx \frac{B T_{\text{prompt}}}{s_{\text{bytes}}}$ FLOPs/byte: **limitada por cómputo** en los *tensor cores* (punto de inflexión de una H100 en BF16 $\approx 989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295$ FLOPs/byte).
2. **Fase de Decodificación (Generación Token a Token):** Generar un nuevo token por secuencia ($T = 1$) reutiliza claves y valores previos cacheados en lugar de recomputar la atención $O(T^2)$. La VRAM total requerida por la **caché KV** a lo largo de $L$ capas con $H_{kv}$ cabezas clave–valor es:

$$
M_{\text{KV}} = \underbrace{2}_{\text{K y V}} \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_h \cdot s_{\text{bytes}}
$$

En cada paso de decodificación, la GPU debe leer desde HBM **todos los pesos activos del modelo** ($N_{\text{active}} \cdot s_{\text{bytes}}$) más **toda la caché KV** ($M_{\text{KV}}$) tan solo para ejecutar $2 B N_{\text{active}}$ FLOPs. Para lotes pequeños ($B \ll 295$), la intensidad aritmética $\text{AI}_{\text{decode}} \approx \frac{B}{s_{\text{bytes}}}$ cae órdenes de magnitud por debajo del techo de cómputo: **estrictamente limitada por ancho de banda de memoria**. Esto fija la cota inferior exacta de latencia por token generado (TPOT):

$$
\text{TPOT}_{\min} \approx \frac{N_{\text{active}} \cdot s_{\text{bytes}} + M_{\text{KV}}}{\text{BW}_{\text{HBM}}}
$$

### 2.4 Enrutamiento en Mezcla Dispersa de Expertos (MoE)

Para escalar el conocimiento total $N$ sin incrementar linealmente $N_{\text{active}}$ (ni los FLOPs de *prefill* ni el tráfico HBM de decodificación), MoE sustituye cada FFN densa por $E$ expertos paralelos $\{E_1, \dots, E_E\}$ y un enrutador ligero $G(x) = \text{softmax}(x W_g) \in \Delta^E$ que activa solo los $k$ mejores expertos por token (típicamente $k = 2$ u $8$ de $E = 64$–$256$):

$$
\text{MoE}(x) = \sum_{i \in \text{TopK}(G(x))} \frac{G_i(x)}{\sum_{j \in \text{TopK}(G(x))} G_j(x)}\, E_i(x)
$$

Una pérdida auxiliar de balanceo de carga $\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^E f_i P_i$ (o balanceo dinámico por sesgos sin pérdida auxiliar) evita el colapso del enrutador hacia unos pocos expertos.

### Tabla de Costos Arquitectónicos y de Servicio en LLMs

| Régimen del Sistema | Recurso Cuello de Botella | Costo Asintótico por Token Generado | Optimización de Ingeniería Principal |
| :--- | :--- | :--- | :--- |
| Prefill ($T_{\text{prompt}}$ tokens) | FLOPs de Tensor Cores | $O(T_{\text{prompt}} N_{\text{active}} + L T_{\text{prompt}}^2 D)$ total | FlashAttention, *chunked prefill*, GEMMs FP8 |
| Decodificación ($B = 1$, baja latencia) | Ancho de banda HBM ($\text{BW}_{\text{HBM}}$) | $\Theta(N_{\text{active}} s_{\text{bytes}} + L T H_{kv} d_h s_{\text{bytes}})$ bytes | Cuantización (FP8/INT4), GQA/MLA, Decodificación Especulativa |
| Decodificación en Lotes Altos | Capacidad VRAM ($M_{\text{KV}}$) | $O(B \cdot T \cdot L \cdot H_{kv} \cdot d_h)$ bytes | *Continuous batching*, PagedAttention (vLLM), caché de prefijos |
| Servicio MoE Disperso | Interconexión All-to-All y VRAM | $O(N_{\text{active}})$ FLOPs, $O(N_{\text{total}})$ VRAM de pesos | Paralelismo de expertos sobre NVLink, pesos FP8 |

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los motores de inferencia de producción (vLLM, SGLang, TensorRT-LLM) combinan un ciclo en dos fases **Prefill + Decodificación con Caché KV**, muestreo vectorizado en FP32 y presupuestación exacta de VRAM. La implementación autocontenida en PyTorch a continuación ofrece: (1) un **Muestreador Vectorizado con Temperatura, Top-$k$, Nucleus Top-$p$ y Min-$p$**, (2) un motor completo en dos fases con caché KV incremental, y (3) un **Estimador de Física de Caché KV y Techo Roofline HBM**.

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    active_params: int
    dtype_bytes: int = 2                 # 2 para bf16/fp16, 1 para fp8


def estimate_serving_physics(
    cfg: ModelConfig,
    batch_size: int,
    seq_len: int,
    hbm_bandwidth_tb_s: float = 3.35,    # NVIDIA H100 SXM5 = 3.35 TB/s
) -> dict[str, float]:
    """Calcula GB exactos de cache KV y techo teorico de latencia TPOT en decodificacion."""
    kv_bytes = 2 * batch_size * seq_len * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * cfg.dtype_bytes
    weight_bytes = cfg.active_params * cfg.dtype_bytes
    total_bytes_per_step = weight_bytes + kv_bytes
    bw_bytes_s = hbm_bandwidth_tb_s * 1e12
    min_tpot_ms = (total_bytes_per_step / bw_bytes_s) * 1e3
    max_tok_per_s_per_user = 1000.0 / min_tpot_ms
    return {
        "weights_gb": weight_bytes / (1024 ** 3),
        "kv_cache_gb": kv_bytes / (1024 ** 3),
        "min_tpot_ms": min_tpot_ms,
        "max_user_tok_s": max_tok_per_s_per_user,
        "max_total_tok_s": max_tok_per_s_per_user * batch_size,
    }


def sample_next_token(
    logits: torch.Tensor,                # [B, V] logits crudos del siguiente token
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    min_p: float = 0.0,
) -> torch.Tensor:
    """
    Muestreador vectorizado numericamente estable con soporte greedy,
    temperatura, Top-k, Nucleus (Top-p) y filtrado Min-p.
    Returns:
        next_tokens: [B, 1] indices muestreados del vocabulario.
    """
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)        # [B, 1]

    # Operar en FP32 para evitar errores de redondeo bf16 en vocabularios grandes (128K+)
    scaled = logits.float() / temperature                        # [B, V]

    # 1. Truncado opcional Top-k
    if top_k > 0 and top_k < scaled.size(-1):
        kth_vals = torch.topk(scaled, top_k, dim=-1).values[:, -1:]  # [B, 1]
        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))

    # 2. Truncado opcional Min-p relativo a la probabilidad maxima
    if min_p > 0.0:
        probs_pre = F.softmax(scaled, dim=-1)                    # [B, V]
        max_probs = probs_pre.max(dim=-1, keepdim=True).values   # [B, 1]
        scaled = scaled.masked_fill(probs_pre < (min_p * max_probs), float("-inf"))

    # 3. Truncado opcional Nucleus (Top-p)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)  # [B, V]
        sorted_probs = F.softmax(sorted_logits, dim=-1)          # [B, V]
        cum_probs = torch.cumsum(sorted_probs, dim=-1)           # [B, V]

        # Desplazar 1 posicion para conservar SIEMPRE el primer token que cruza top_p
        remove_sorted = (cum_probs - sorted_probs) > top_p       # [B, V]
        remove_sorted[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_sorted, float("-inf"))

        # Devolver los logits filtrados a sus posiciones originales en el vocabulario
        scaled = torch.empty_like(scaled).scatter_(dim=-1, index=sorted_idx, src=sorted_logits)

    probs = F.softmax(scaled, dim=-1)                            # [B, V]
    return torch.multinomial(probs, num_samples=1)               # [B, 1]


@torch.inference_mode()
def autoregressive_generate(
    forward_fn: Callable[
        [torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]],
        Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]],
    ],
    prompt_ids: torch.Tensor,            # [B, T_prompt]
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> torch.Tensor:
    """
    Motor en dos fases: Prefill paralelo + Decodificacion incremental con cache KV.
    Args:
        forward_fn: model(input_ids [B, T_step], kv_caches) -> (logits [B, T_step, V], new_caches)
    Returns:
        full_sequence: [B, T_prompt + T_gen]
    """
    generated = prompt_ids                                       # [B, T_prompt]

    # Fase 1: Prefill (limitado por computo, procesa los T_prompt tokens en paralelo)
    logits, kv_caches = forward_fn(prompt_ids, None)             # [B, T_prompt, V]
    next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p)  # [B, 1]
    generated = torch.cat([generated, next_token], dim=1)        # [B, T_prompt + 1]
    finished = (next_token.squeeze(-1) == eos_token_id)          # [B]

    # Fase 2: Decodificacion incremental (limitada por ancho de banda HBM, T_step = 1)
    for _ in range(max_new_tokens - 1):
        if bool(finished.all()):
            break
        logits, kv_caches = forward_fn(next_token, kv_caches)    # [B, 1, V]
        next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p)
        # Mantener EOS en secuencias ya finalizadas dentro del lote
        next_token = torch.where(
            finished.unsqueeze(-1),
            torch.full_like(next_token, eos_token_id),
            next_token,
        )
        generated = torch.cat([generated, next_token], dim=1)
        finished = finished | (next_token.squeeze(-1) == eos_token_id)

    return generated
```

### Notas de Arquitectura de Servicio en Producción

1. **PagedAttention y Continuous Batching:** Reservar tensores contiguos de caché KV para `max_seq_len` desperdicia $60$–$80\%$ de la VRAM por fragmentación interna. **PagedAttention** (Kwon et al., 2023, vLLM) divide la caché KV de cada solicitud en bloques virtuales no contiguos de tamaño fijo (p. ej., 16 tokens/bloque) gestionados mediante una tabla de páginas, eliminando fragmentación y habilitando compartición *zero-copy* de prefijos comunes (*prefix caching*).
2. **Decodificación Especulativa (Aceleración Sin Pérdida):** Como la decodificación está limitada por ancho de banda HBM, verificar $K = 4$–$8$ tokens candidatos en paralelo cuesta prácticamente el mismo tiempo HBM que generar 1 solo token. La decodificación especulativa propone $K$ tokens con un modelo borrador ligero (o cabezas de predicción multitoken) y aplica muestreo por rechazo exacto frente al LLM objetivo, garantizando **idéntica distribución matemática de salida** con aceleraciones de $2\times$–$3\times$.
3. **Muestreo de Logits en FP32:** En vocabularios modernos ($V = 128{,}000$–$256{,}000$), acumular `cumsum(sorted_probs)` en `bfloat16` introduce graves errores de redondeo que impiden que la suma alcance $1.0$. Elevar los logits finales `[B, V]` a `float32` antes de aplicar softmax y filtrado Nucleus es obligatorio en producción.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Los LLMs de frontera se construyen mediante un ciclo de vida en varias etapas donde cada fase optimiza una función objetivo distinta.

| Etapa del Ciclo de Vida | Objetivo de Entrenamiento | Escala Típica de Datos | Capacidad Principal Adquirida | Riesgo Principal de Fallo |
| :--- | :--- | :--- | :--- | :--- |
| Preentrenamiento | Entropía cruzada del siguiente token (NLL) | $10^{12}$–$10^{14}$ tokens crudos | Conocimiento del mundo, sintaxis, priors amplios | Toxicidad, falta de obediencia, memorización |
| Entrenamiento Intermedio Largo | NLL con base RoPE extendida | $10^{10}$–$10^{11}$ docs largos | Coherencia en contextos de $128\text{K}$–$1\text{M}$ | Regresión en contexto corto si la mezcla falla |
| Ajuste Fino Supervisado (SFT) | NLL enmascarada en turnos del asistente | $10^4$–$10^6$ diálogos curados | Formato conversacional, uso de herramientas | Techo de imitación, memorización superficial |
| Optimización de Preferencias (RLHF/DPO) | Recompensa Bradley–Terry regularizada con KL | $10^4$–$10^6$ pares preferidos | Utilidad, tono y calibración de seguridad | Adulación (*sycophancy*), sesgo de verbosidad |
| RL de Razonamiento Verificable (RLVR/GRPO) | Recompensa de resultado (tests, pruebas) | $10^4$–$10^6$ problemas verificables | Autocorrección, planificación multipaso, CoT | Cadenas infieles, latencia por sobrepensamiento |

> **Modo de fallo:** **Alucinación como Consecuencia Estructural de la Calibración por Máxima Verosimilitud.** Un LLM entrenado exclusivamente bajo verosimilitud del siguiente token recibe recompensa por asignar probabilidad a continuaciones plausibles incluso cuando un hecho consultado apareció una sola vez o nunca figuró en el corpus. Bajo entropía cruzada estándar sin penalización explícita de abstención epistémica, producir una invención fluida incurre en menor pérdida que abstenerse, generando falsedades sintácticamente impecables salvo que se ancle mediante RAG, verificación con herramientas o post-entrenamiento consciente de incertidumbre.

> **Modo de fallo:** **Patologías de Tokenización e Impuesto de Fertilidad Multilingüe.** Al operar BPE sobre frecuencias estadísticas de bytes y no sobre caracteres ni dígitos, los LLMs padecen ceguera sistemática al conteo de letras dentro de subpalabras y aritmética inconsistente según la segmentación arbitraria de cifras (`1234` frente a `12` + `34`). Además, los vocabularios dominados por inglés imponen un **impuesto de fertilidad** de $2\times$–$5\times$ más tokens por oración en escrituras no latinas e idiomas de bajos recursos, reduciendo proporcionalmente el contexto efectivo y multiplicando latencia y costo.

### Fronteras Abiertas de Investigación

1. **Leyes de Escalado en Tiempo de Prueba (*Test-Time Compute*):** Más allá de escalar parámetros $N$ y datos $D$, asignar tokens adaptativos de razonamiento y búsqueda guiada por verificadores en inferencia abre un eje ortogonal donde modelos compactos superan a modelos estáticos mucho mayores en matemáticas formales e ingeniería de software.
2. **Arquitecturas a Nivel de Bytes sin Tokenizador:** Reemplazar los tokenizadores estáticos BPE por parches dinámicos basados en entropía de bytes promete eliminar simultáneamente la ceguera de caracteres, la inequidad multilingüe y los *glitch tokens*.
3. **Incertidumbre Calibrada y Razonamiento Fiel:** Garantizar que la cadena de pensamiento emitida refleje fielmente el cómputo causal interno que produce la respuesta final —y que el modelo se abstenga fiablemente ante alta incertidumbre epistémica— sigue siendo una prioridad abierta en despliegues científicos y críticos.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Presupuesto Exacto de Memoria Caché KV: GQA frente a MHA
Considere un LLM Transformer de 70B parámetros con $L = 80$ capas, $H_q = 64$ cabezas de consulta y dimensión por cabeza $d_h = 128$, almacenado en `bfloat16` ($s_{\text{bytes}} = 2$). Compare el servicio de un lote de $B = 16$ usuarios concurrentes con longitud de contexto $T = 32{,}768$ tokens bajo:
1. Atención Multicabeza estándar ($H_{kv} = 64$).
2. Atención de Consultas Agrupadas con factor de grupo $G = 8$ ($H_{kv} = 8$).
Exprese ambos resultados en gibibytes ($\text{GiB} = 2^{30}$ bytes) y compárelos con un nodo de 8 GPUs H100 ($640\text{ GiB}$ HBM totales, reservando $\approx 130\text{ GiB}$ para los pesos `bf16` del modelo de 70B).
:::solution
Usando $M_{\text{KV}} = 2 \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_h \cdot s_{\text{bytes}}$:
1. **MHA Estándar ($H_{kv} = 64$):**
- Por token en las 80 capas:
$$
m_{\text{MHA}} = 2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440\text{ bytes} = 2.50\text{ MiB/token}
$$
- Para $B = 16$ usuarios con $T = 32{,}768$ tokens ($524{,}288$ tokens totales cacheados):
$$
M_{\text{KV}}^{\text{MHA}} = 524{,}288 \times 2.50\text{ MiB} = 1{,}310{,}720\text{ MiB} = \mathbf{1{,}280\text{ GiB}}
$$
Esto supera más de $2.5\times$ toda la HBM disponible en el nodo de 8 H100 ($510\text{ GiB}$ libres), haciendo imposible servir un lote de 16 usuarios sin *offloading* o cuantización agresiva.
2. **GQA ($H_{kv} = 8$, $G = 8$):**
- Por token en las 80 capas: $m_{\text{GQA}} = m_{\text{MHA}} / 8 = 0.3125\text{ MiB/token}$ ($320\text{ KiB/token}$).
- Caché KV total para $B = 16, T = 32{,}768$:
$$
M_{\text{KV}}^{\text{GQA}} = \frac{1{,}280}{8} = \mathbf{160\text{ GiB}}
$$
Sumado a los $\sim 130\text{ GiB}$ de pesos ($290\text{ GiB}$ en total), GQA cabe holgadamente en un nodo de 8 H100 dejando $350\text{ GiB}$ libres para lotes mayores o contextos de $128\text{K}$.
:::

:::exercise Techo Roofline de Ancho de Banda HBM en Decodificación Autorregresiva
Suponga que sirve un LLM denso de 70B parámetros ($N = 7 \times 10^{10}$) para un único usuario ($B = 1$) con contexto corto (de modo que $M_{\text{KV}} \ll N \cdot s_{\text{bytes}}$) en GPUs NVIDIA H100, cada una con $3.35\text{ TB/s}$ ($3.35 \times 10^{12}$ bytes/s) de ancho de banda HBM y $989\text{ TFLOPS}$ de cómputo en BF16.
1. Calcule la velocidad máxima teórica de generación (tokens/s) con pesos en `bf16` ($s_{\text{bytes}} = 2$) paralelizados idealmente en 2 GPUs H100 ($\text{BW}_{\text{agg}} = 6.70\text{ TB/s}$).
2. Calcule la utilización de cómputo de GPU (TFLOPS efectivos divididos por $1{,}978\text{ TFLOPS}$ agregados) en ese techo de ancho de banda, y explique por qué cuantizar los pesos de `bf16` a `fp8` ($s_{\text{bytes}} = 1$) casi duplica la velocidad de generación para un usuario.
:::solution
1. En `bf16`, el tamaño total de los pesos es $W_{\text{bytes}} = 7 \times 10^{10} \times 2 = 1.40 \times 10^{11}$ bytes ($140\text{ GB}$). Cada token generado debe leer los $140\text{ GB}$ completos desde HBM. Despreciando la sobrecarga de comunicación entre las 2 H100 ($\text{BW}_{\text{agg}} = 6.70 \times 10^{12}$ bytes/s):
$$
\text{TPOT}_{\min} = \frac{1.40 \times 10^{11}}{6.70 \times 10^{12}} \approx 0.0209\text{ s} = 20.9\text{ ms/token}
$$
$$
\text{Rendimiento}_{\max} = \frac{1}{0.0209} \approx \mathbf{47.9\text{ tokens/s}}
$$
2. Generar un token ejecuta $2 N = 1.40 \times 10^{11}$ FLOPs ($0.14\text{ TFLOP}$). A $47.9\text{ tokens/s}$, el cómputo efectivo es apenas:
$$
47.9 \times 0.14\text{ TFLOP} \approx 6.70\text{ TFLOPS}
$$
Frente a los $1{,}978\text{ TFLOPS}$ pico de las 2 H100, la utilización de los *tensor cores* es solamente $\frac{6.70}{1{,}978} \approx \mathbf{0.34\%}$: las GPUs permanecen ociosas más del $99.6\%$ del tiempo esperando transferencias desde HBM. Cuantizar los pesos a `fp8` reduce $W_{\text{bytes}}$ a la mitad ($70\text{ GB}$), dividiendo por dos el tiempo de lectura HBM y casi duplicando la velocidad de decodificación ($\sim 95.7\text{ tokens/s}$, e incluso permitiendo ejecutarlo en una sola H100 de $80\text{ GB}$).
:::

:::exercise Comparación Justa entre Tokenizadores mediante Bits por Byte (BPB)
Dos LLMs se evalúan sobre exactamente el mismo pasaje de evaluación de $10{,}000$ bytes en inglés:
- El **Modelo A** emplea un tokenizador de vocabulario grande que divide el texto en $2{,}500$ tokens ($4.0$ bytes/token) y logra una perplejidad por token $\text{PPL}_A = 12.0$.
- El **Modelo B** emplea un vocabulario más pequeño que divide el mismo texto en $4{,}000$ tokens ($2.5$ bytes/token) y logra $\text{PPL}_B = 6.0$.

Calcule los **Bits por Byte (BPB)** exactos y la longitud total comprimida en bits de ambos modelos. ¿Cuál es realmente el mejor modelo de lenguaje sobre ese pasaje?
:::solution
Recordemos que $\text{BPB} = \frac{N_{\text{tokens}}}{N_{\text{bytes}}} \cdot \log_2(\text{PPL})$ (puesto que $\mathcal{L}_{\text{NLL}} / \ln 2 = \ln(\text{PPL}) / \ln 2 = \log_2(\text{PPL})$).
- **Modelo A:**
$$
\text{BPB}_A = \frac{2{,}500}{10{,}000} \cdot \log_2(12.0) = 0.25 \times 3.58496 \approx \mathbf{0.8962\text{ bits/byte}}
$$
Longitud total comprimida: $10{,}000 \times 0.8962 \approx 8{,}962$ bits.
- **Modelo B:**
$$
\text{BPB}_B = \frac{4{,}000}{10{,}000} \cdot \log_2(6.0) = 0.40 \times 2.58496 \approx \mathbf{1.0340\text{ bits/byte}}
$$
Longitud total comprimida: $10{,}000 \times 1.0340 \approx 10{,}340$ bits.

Aunque el Modelo B exhibe una perplejidad por token equivalente a la **mitad** de la del Modelo A ($6.0$ frente a $12.0$), el **Modelo A es sustancialmente superior**, asignando una probabilidad $2^{10340 - 8962} = 2^{1378}$ veces mayor exactamente al mismo pasaje. Nunca deben compararse perplejidades brutas por token entre modelos con tokenizadores distintos.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Shannon, C. E.** (1948). A Mathematical Theory of Communication. *Bell System Technical Journal*, 27(3), 379–423. — Fundó la teoría de la información al definir entropía, entropía cruzada y los límites de codificación de fuente que gobiernan directamente la predicción del siguiente token y la evaluación en bits por byte en los LLMs. Estudia la Parte I sobre fuentes discretas de Markov y la dualidad entre modelado probabilístico y compresión sin pérdidas.
2. **Bengio, Y., Ducharme, R., Vincent, P., & Janvin, C.** (2003). A Neural Probabilistic Language Model. *Journal of Machine Learning Research (JMLR)*, 3, 1137–1155. — Introdujo representaciones distribuidas continuas de palabras entrenadas conjuntamente con un estimador neuronal de probabilidad del siguiente término, superando la maldición de la dimensionalidad de las tablas discretas de n-gramas. Estudia la Sección 2 sobre cómo la geometría compartida de *embeddings* permite generalizar a secuencias no vistas.
3. **Sennrich, R., Haddow, B., & Birch, A.** (2016). Neural Machine Translation of Rare Words with Subword Units. *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL)*, 1715–1725. — Adaptó *Byte-Pair Encoding* (BPE) desde la compresión de datos al modelado neuronal de vocabulario abierto, eliminando fallos por palabras fuera de vocabulario con vocabularios compactos. Estudia el Algoritmo 1 sobre fusiones iterativas por frecuencia y su impacto en la fertilidad de tokens entre idiomas.
4. **Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I.** (2019). Language Models are Unsupervised Multitask Learners. *OpenAI Technical Report*. — Presentó GPT-2 y BPE a nivel de bytes, demostrando que escalar la predicción causal del siguiente token sobre texto web diverso induce resumen, traducción y respuesta a preguntas *zero-shot* sin supervisión específica. Estudia el diseño de tokenización a nivel de bytes y la evaluación de transferencia sin ejemplos previos.
5. **Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., ... & Amodei, D.** (2020). Language Models are Few-Shot Learners. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 1877–1901. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165). — Demostró con GPT-3 de 175B parámetros que los modelos autorregresivos escalados realizan aprendizaje en contexto a partir de demostraciones en el prompt sin actualizar gradientes. Estudia la Sección 3 que compara curvas de escalamiento *zero-shot*, *one-shot* y *few-shot* en razonamiento y comprensión lectora.

### Arquitecturas Modernas, Escalamiento y Sistemas

1. **Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D.** (2020). Scaling Laws for Neural Language Models. *Preprint*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361). — Estableció leyes de potencia suaves entre la pérdida de entropía cruzada en prueba y el tamaño del modelo, el volumen de datos y el cómputo de entrenamiento a lo largo de varios órdenes de magnitud. Estudia los exponentes empíricos y la distinción entre regímenes limitados por cómputo y limitados por datos.
2. **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., de Las Casas, D., ... & Sifre, L.** (2022). Training Compute-Optimal Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 30016–30030. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556). — Demostró con Chinchilla (70B parámetros entrenados sobre 1.4T tokens) que el preentrenamiento óptimo en cómputo escala parámetros y tokens en proporción similar, corrigiendo asignaciones previas dominadas por tamaño. Estudia las curvas isoFLOP de la Sección 3 y el giro práctico hacia el sobreentrenamiento óptimo para inferencia.
3. **Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., ... & Lowe, R.** (2022). Training Language Models to Follow Instructions with Human Feedback. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 27730–27744. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155). — Formalizó la canalización de post-entrenamiento de InstructGPT en tres fases —ajuste fino supervisado, modelado de recompensa y PPO regularizado por KL— para alinear modelos base con la intención humana. Estudia la Sección 3.5 sobre la penalización KL que contiene el *reward hacking* y el impuesto de alineamiento.
4. **Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Rozière, B., ... & Lample, G.** (2023). LLaMA: Open and Efficient Foundation Language Models. *Preprint*. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971). — Popularizó el plano moderno de decodificadores de pesos abiertos combinando RMSNorm, bloques SwiGLU y RoPE, demostrando que modelos más compactos entrenados mucho más allá del óptimo de Chinchilla dominan la economía de servicio. Estudia la Sección 2 para conocer las decisiones arquitectónicas adoptadas en los LLMs abiertos.
5. **Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I.** (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 611–626. — Tomó la paginación de memoria virtual de los sistemas operativos para eliminar la fragmentación de caché KV en vLLM, logrando desperdicio casi nulo y compartición de prefijos *copy-on-write* entre solicitudes en lote. Estudia la Sección 4 sobre tablas de bloques y *batching* continuo por iteración para alto rendimiento.

### Libros de Texto, Revisiones y Especificaciones

1. **Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y.** (2020). The Curious Case of Neural Text Degeneration. *International Conference on Learning Representations (ICLR)*. — Diagnosticó por qué la decodificación que maximiza verosimilitud cae en bucles repetitivos e introdujo el muestreo núcleo (top-p) para truncar dinámicamente la cola poco fiable de la distribución. Estudia las gráficas de masa de probabilidad que comparan *beam search*, top-k y muestreo núcleo.
2. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.** (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, 53728–53741. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290). — Derivó una reparametrización en forma cerrada del objetivo RLHF con restricción KL que alinea LLMs directamente desde pares de preferencia mediante entropía cruzada binaria sin muestreos de RL en línea. Estudia la Sección 4 para el vínculo analítico entre cocientes logarítmicos de política y recompensas implícitas de Bradley-Terry.
3. **Jurafsky, D., & Martin, J. H.** (2025). *Speech and Language Processing* (3.ª ed., borrador). Pearson / Edición Abierta. — Brinda un libro de texto de posgrado de referencia y actualización continua sobre tokenización subpalabra, modelado neuronal del lenguaje, perplejidad, ajuste por instrucciones y alineamiento de preferencias. Estudia los Capítulos 7–10 para derivaciones paso a paso que conectan el modelado clásico con los LLMs Transformer modernos.
