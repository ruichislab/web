# IA de Código Abierto e Inferencia Local: Cuantización de Pesos, Techo de Ancho de Banda y Enrutamiento Disperso

Ejecutar Modelos de Lenguaje Grandes de frontera en estaciones de trabajo domésticas, portátiles y servidores empresariales aislados transforma la IA de una API en la nube tarifada por token en cómputo local soberano sin fuga de datos. Lograr que Transformers de decenas de miles de millones de parámetros operen de forma interactiva sobre RAM y VRAM finitas descansa en tres avances matemáticos y de sistemas: la cuantización sub-byte por grupos (GGUF *k-quants*, GPTQ, AWQ), la ingeniería orientada al techo de ancho de banda (*Roofline*, Atención Agrupada GQA, núcleos fusionados de descuantización y decodificación especulativa) y las arquitecturas dispersas *Mixture-of-Experts* (MoE) que desacoplan la capacidad almacenada del tráfico de memoria por token. Esta monografía desarrolla el formalismo matemático, la arquitectura de inferencia local, los compromisos empíricos y los modos de fallo de la IA abierta y en dispositivo.

> **Idea clave:** La decodificación autorregresiva de un LLM para un solo usuario posee una intensidad aritmética cercana a 1 FLOP por byte —órdenes de magnitud por debajo del punto de cresta de cómputo de las GPUs modernas—, por lo que la velocidad local está acotada fundamentalmente por el ancho de banda de memoria dividido entre los bytes activos leídos por token, no por los TFLOPs brutos.

---

## 1. Contexto Histórico y Formulación del Problema

La democratización de los modelos fundacionales locales atravesó cuatro puntos de inflexión en cinco años:

- **Monolitos exclusivos de la nube (2020–2022):** Tras GPT-3 ($175\text{B}$ parámetros que exigían $\sim 350\,\text{GB}$ en FP16), la inferencia de frontera requería clústeres multinodo con memoria HBM. Las primeras publicaciones abiertas (GPT-J, OPT-175B, BLOOM) replicaban huellas densas en FP16 inaccesibles para estaciones de trabajo individuales.
- **Catalizador de pesos abiertos e inferencia cuantizada en CPU/Metal (2023):** La publicación de LLaMA (7B–65B) coincidió con `llama.cpp` (GGML/GGUF) de Georgi Gerganov y algoritmos de cuantización post-entrenamiento a 4 bits (GPTQ, AWQ, QLoRA). Comprimir pesos de 16 bits a $\sim 4.5$ bits redujo un modelo de 7B de $14\,\text{GB}$ a $\sim 4.2\,\text{GB}$, habilitando inferencia local fluida en memoria unificada Apple Silicon y GPUs domésticas.
- **Codiseño arquitectónico para eficiencia de inferencia (2023–2024):** Familias abiertas (Llama 3, Mistral/Mixtral, Qwen2.5, Gemma, DeepSeek) adoptaron Atención de Consultas Agrupadas (GQA), Atención Latente Multicabeza (MLA) y *Sparse Mixture-of-Experts* (MoE). GQA redujo la caché KV entre $4\times$ y $8\times$, mientras los MoE dispersos alcanzaron calidad de modelos densos de 70B transfiriendo solo $12\text{B}\text{–}37\text{B}$ parámetros activos por token.
- **Razonamiento de pesos abiertos y ecosistemas locales nativos (2025–presente):** Modelos destilados de razonamiento (derivados de DeepSeek-R1, Qwen3, Llama 4 MoE) combinados con estaciones de memoria unificada, núcleos tensoriales FP4/INT4 y motores locales estandarizados (llama.cpp, Ollama, vLLM, MLX) convirtieron equipos locales en motores privados de programación, investigación y agentes autónomos.

Formalmente, dado un Transformer preentrenado con $N$ parámetros, $L$ capas y restricciones de hardware $(\text{VRAM}_{\max}, \text{BW}_{\text{mem}}, \text{FLOPs}_{\max})$, el despliegue local resuelve un problema multiobjetivo restringido: determinar un operador de cuantización $\mathcal{Q}$, precisión de caché KV $b_{\text{kv}}$ y política dispersa que minimicen la degradación de perplejidad $\Delta \operatorname{PPL}(\mathcal{Q})$ maximizando los tokens decodificados por segundo ($\text{tok/s}$) sujeto a memoria residente $M_{\text{total}} \le \text{VRAM}_{\max}$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $N, N_{\text{active}}$ | $\mathbb{Z}_+$ | Parámetros totales del modelo y parámetros activos leídos por token decodificado |
| $\mathbf{W}, \hat{\mathbf{W}}$ | $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | Matriz de pesos en precisión completa y aproximación descuantizada |
| $b_w, b_{\text{eff}}$ | $\mathbb{R}_+$ | Ancho nominal en bits y bits efectivos por peso (bpw) incluyendo metadatos |
| $g, s, z$ | $\mathbb{Z}_+, \mathbb{R}_+, \mathbb{Z}$ | Tamaño de grupo de cuantización, factor de escala de bloque y punto cero |
| $L, n_{\text{kv}}, d_h$ | $\mathbb{Z}_+$ | Número de capas, cabezas KV (GQA) y dimensión por cabeza |
| $S, B$ | $\mathbb{Z}_+$ | Longitud total de contexto (prompt + generación) y tamaño de lote |
| $\text{BW}_{\text{mem}}, F_{\text{peak}}$ | $\text{bytes/s}, \text{FLOPs/s}$ | Ancho de banda sostenido de memoria y cómputo pico del hardware |
| $I, I_{\text{ridge}}$ | $\text{FLOPs/byte}$ | Intensidad aritmética operacional y punto de cresta Roofline $F_{\text{peak}} / \text{BW}_{\text{mem}}$ |
| $E, k$ | $\mathbb{Z}_+$ | Total de expertos MoE por capa y expertos Top-$k$ enrutados por token |

### Formalismo de Cuantización por Grupos y K-Quantization GGUF

La cuantización asimétrica uniforme proyecta un bloque contiguo $\mathbf{w} \in \mathbb{R}^g$ de $g$ pesos sobre enteros de $b_w$ bits $q \in \{0, 1, \dots, 2^{b_w} - 1\}$ mediante escala $s$ y punto cero $z$:

$$
s = \frac{\max(\mathbf{w}) - \min(\mathbf{w})}{2^{b_w} - 1}, \qquad z = \operatorname{round}\!\left(-\frac{\min(\mathbf{w})}{s}\right), \qquad q_i = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w_i}{s}\right) + z,\, 0,\, 2^{b_w} - 1\right)
$$

La descuantización reconstruye $\hat{w}_i = s (q_i - z)$. Modelando el error de redondeo $e_i = \hat{w}_i - w_i$ como uniforme en $[-s/2, +s/2]$ se obtiene el ECM granular clásico $\mathbb{E}[e_i^2] = s^2 / 12$, demostrando que cada bit adicional divide $s$ a la mitad y mejora la relación señal-ruido de cuantización (SQNR) en $10\log_{10}(4) \approx 6.02\,\text{dB}$.

> **Definición:** Dado que cada bloque de $g$ pesos debe almacenar metadatos de escala y punto cero que consumen $b_{\text{meta}}$ bits totales, el coste real de almacenamiento se expresa en **bits efectivos por peso (bpw)**:

$$
b_{\text{eff}} = b_w + \frac{b_{\text{meta}}}{g}
$$

La **k-quantization** de GGUF (p. ej. `Q4_K_M`) comprime adicionalmente los metadatos mediante **superbloques** de dos niveles de $G = 256$ pesos subdivididos en $8$ subbloques de $g = 32$ pesos: las escalas y mínimos de cada subbloque se cuantizan a $6$ bits, anclados por dos escalares FP16 de superbloque (`d`, `dmin`), dando:

$$
b_{\text{eff}}(\text{Q4\_K}) = 4 + \frac{8 \times (6 + 6) + 2 \times 16}{256} = 4 + \frac{128}{256} = 4.50\,\text{bpw}
$$

Las recetas de precisión mixta como `Q4_K_M` promueven selectivamente tensores sensibles (`attention.wv`, `feed_forward.w2`, embeddings de salida) a `Q6_K`, elevando el promedio global a $\sim 4.85\,\text{bpw}$ mientras preservan $> 99\%$ de la perplejidad en FP16.

Para proteger canales críticos cuyas activaciones exhiben valores atípicos extremos (Dettmers et al., 2022), **Activation-Aware Weight Quantization (AWQ)** introduce un vector de escalado por canal $\mathbf{s} \in \mathbb{R}_+^{d_{\text{in}}}$ resolviendo:

$$
\min_{\mathbf{s}} \;\; \left\lVert \mathcal{Q}(\mathbf{W} \operatorname{diag}(\mathbf{s})) \left(\operatorname{diag}(\mathbf{s})^{-1} \mathbf{X}\right) - \mathbf{W} \mathbf{X} \right\rVert_F^2
$$

Escalar columnas de pesos prominentes antes del redondeo reduce su error relativo sin necesitar rutas mixtas FP16 en inferencia. De modo complementario, **GPTQ** minimiza el error de salida ponderado por la matriz hessiana $(\mathbf{W} - \hat{\mathbf{W}}) \mathbf{H} (\mathbf{W} - \hat{\mathbf{W}})^\top$ con $\mathbf{H} = 2\mathbf{X}\mathbf{X}^\top$, compensando los errores de redondeo mediante actualización analítica de las columnas restantes con $\mathbf{H}^{-1}$.

### Huella de VRAM y Escalamiento de la Caché KV

La memoria residente total para inferencia local suma los pesos cuantizados estáticos, las cachés dinámicas de Claves y Valores (KV) en todas las $L$ capas y los búferes temporales de activación:

$$
M_{\text{total}} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{act}}
$$

$$
M_{\text{weights}} = N \cdot \frac{b_{\text{eff}}}{8}, \qquad M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b_{\text{kv}} \quad \text{[bytes]}
$$

Aquí el factor $2$ contabiliza tensores Key y Value, y $b_{\text{kv}}$ son bytes por elemento KV ($2$ en FP16/BF16, $1$ en FP8/Q8\_0, $0.5$ en Q4\_0). La Atención Agrupada (GQA) reduce $n_{\text{kv}}$ de $n_q$ (p. ej. $64$) a $8$, recortando $M_{\text{KV}}$ por un factor de $8\times$ y haciendo viables ventanas locales de $32\text{k}\text{–}128\text{k}$ tokens.

### Modelo Roofline y Rendimiento Acotado por Ancho de Banda

Sean $\text{FLOPs}(B, S_{\text{step}})$ y $\text{Bytes}(B, S_{\text{step}})$ las operaciones aritméticas y el tráfico total de memoria HBM/DRAM necesarios para procesar $S_{\text{step}}$ tokens en paralelo con lote $B$. La **intensidad aritmética operacional** es $I = \text{FLOPs} / \text{Bytes}$.

> **Teorema:** **Techo de Ancho de Banda en Decodificación.** Durante la decodificación autorregresiva con lote unitario ($B = 1$), generar $1$ token exige $\approx 2 N_{\text{active}}$ FLOPs mientras lee desde memoria todos los pesos activos ($N_{\text{active}} \cdot b_{\text{eff}} / 8$ bytes) más la caché KV ($M_{\text{KV}}$ bytes). Despreciando KV en contextos cortos, la intensidad aritmética queda estrictamente acotada por la densidad de cuantización:

$$
I_{\text{decode}}(B) \approx \frac{2 B \cdot N_{\text{active}}}{N_{\text{active}} \cdot (b_{\text{eff}} / 8)} = \frac{16 B}{b_{\text{eff}}} \quad \text{[FLOPs/byte]}
$$

En FP16 ($b_{\text{eff}} = 16$) con $B = 1$, $I_{\text{decode}} = 1\,\text{FLOP/byte}$; incluso en 4 bits ($b_{\text{eff}} = 4.5$), $I_{\text{decode}} \approx 3.56\,\text{FLOPs/byte}$. Como los aceleradores modernos tienen puntos de cresta $I_{\text{ridge}} = F_{\text{peak}} / \text{BW}_{\text{mem}} \in [100, 350]\,\text{FLOPs/byte}$ (p. ej. RTX 4090 con $\sim 330\,\text{TFLOP/s}$ FP16 sobre $1.008\,\text{TB/s}$ arroja $I_{\text{ridge}} \approx 327$), la decodificación individual cae profundamente en el régimen **limitado por ancho de banda**, imponiendo el techo exacto:

$$
\text{tok/s}_{\max} \le \frac{\text{BW}_{\text{mem}}}{N_{\text{active}} \cdot (b_{\text{eff}} / 8) + M_{\text{KV}}}
$$

En contraste, el prellenado (*prefill*) procesa $S_{\text{prompt}}$ tokens simultáneamente mediante productos matriz-matriz (GEMM), elevando la intensidad a $I_{\text{prefill}} \approx \frac{16 S_{\text{prompt}}}{b_{\text{eff}}} \gg I_{\text{ridge}}$, situándolo en el régimen **limitado por cómputo**.

### Enrutamiento Disperso Mixture-of-Experts (MoE)

Un Transformer MoE disperso reemplaza las capas FFN densas por $E$ redes expertas paralelas $\{f_1, \dots, f_E\}$ gobernadas por un enrutador lineal $\mathbf{W}_g \in \mathbb{R}^{E \times d}$ que activa únicamente los Top-$k$ expertos ($k \ll E$, p. ej. $k=2$ de $8$ o $k=8$ de $64$) por token $\mathbf{x} \in \mathbb{R}^d$:

$$
\mathbf{p}(\mathbf{x}) = \operatorname{softmax}(\mathbf{W}_g \mathbf{x}), \qquad \mathbf{y} = \sum_{i \in \operatorname{TopK}(\mathbf{p}(\mathbf{x}), k)} \tilde{p}_i(\mathbf{x})\, f_i(\mathbf{x})
$$

donde $\tilde{p}_i$ son los pesos de compuerta renormalizados. Para impedir el **colapso de enrutamiento** (enviar todos los tokens a un solo experto), el entrenamiento incorpora una pérdida auxiliar diferenciable de balanceo de carga (Switch Transformer / Mixtral) sobre el lote $\mathcal{B}$:

$$
\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^{E} f_i \cdot P_i, \qquad f_i = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{\mathbf{x} \in \mathcal{B}} \mathbb{I}(i \in \operatorname{TopK}(\mathbf{x})), \qquad P_i = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{\mathbf{x} \in \mathcal{B}} p_i(\mathbf{x})
$$

Minimizar $\sum_i f_i P_i$ promueve utilización uniforme ($f_i = P_i = 1/E$). En inferencia local, MoE desacopla la capacidad en RAM/VRAM ($\propto N_{\text{total}}$) de la velocidad limitada por ancho de banda ($\propto N_{\text{active}}$): un MoE $8\times 7\text{B}$ cuantizado ($47\text{B}$ totales, $13\text{B}$ activos) transfiere $3.6\times$ menos bytes por token que un modelo denso de $47\text{B}$.

### Complejidad Asintótica y Decodificación Especulativa

- **Decodificación Densa:** Tráfico de $\mathcal{O}(N)$ bytes/token y escaneo KV de $\mathcal{O}(L S d)$ por token.
- **Decodificación MoE:** Tráfico de $\mathcal{O}(N_{\text{active}})$ bytes/token con huella residente $\mathcal{O}(N_{\text{total}})$.
- **Decodificación Especulativa sin Pérdida:** Un modelo borrador diminuto propone $\gamma$ tokens verificados en una sola pasada paralela del modelo objetivo (subiendo la intensidad aritmética de $B=1$ a $B=\gamma+1$ casi sin latencia extra). Con media de tokens aceptados $\mathbb{E}[\tau] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$ (tasa de aceptación $\alpha$) y razón de latencias $c = t_{\text{draft}} / t_{\text{target}}$, la aceleración exacta es:

$$
\text{Aceleración}_{\text{spec}} = \frac{\mathbb{E}[\tau]}{1 + \gamma \cdot c}
$$

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los motores de inferencia local de alto rendimiento (`llama.cpp`, `MLX`, `vLLM`, `ExLlamaV2`) aplican cuatro optimizaciones críticas de bajo nivel:

1. **Mapeo en Memoria sin Copia (`mmap`) y Núcleos Fusionados Dequant-GEMV:** Los archivos GGUF almacenan tensores alineados con encabezados completos, permitiendo al sistema operativo mapear modelos multigigabyte directamente con `mmap`. Los núcleos CUDA/Metal/AVX-512 cargan enteros de 4 bits en registros, desempaquetan escalas al vuelo y acumulan en FP16/BF16 sin escribir jamás pesos descuantizados de vuelta a la HBM.
2. **Memoria Unificada frente a Descarga por PCIe:** Las GPUs discretas ofrecen altísimo ancho de banda ($\sim 1.0\,\text{TB/s}$ en RTX 4090) pero VRAM acotada ($24\,\text{GB}$); desbordar capas hacia RAM por PCIe 4.0 x16 ($\sim 25\,\text{GB/s}$) impone un precipicio de $40\times$. Los SoC de memoria unificada (Apple M Ultra/Max, AMD Strix Halo) exponen $64\text{–}512\,\text{GB}$ directamente a la GPU a $400\text{–}800\,\text{GB/s}$, corriendo modelos cuantizados de 70B–405B sin cuello PCIe.
3. **PagedAttention y Caché KV de Prefijos:** Motores de loteo continuo (`vLLM`, `SGLang`) virtualizan la memoria KV en bloques físicos de tamaño fijo, eliminando fragmentación interna y compartiendo páginas KV de *system prompts* entre agentes concurrentes.
4. **Decodificación Restringida por Gramática (GBNF / JSON):** Los motores locales compilan gramáticas libres de contexto en máscaras deterministas sobre logits antes del muestreo, garantizando $100\%$ de llamadas a herramientas sintácticamente válidas incluso en modelos compactos de 7B–14B.

La implementación en Python/NumPy construye un cuantizador de 4 bits por grupos (calculando bpw efectivo y SQNR) junto a un simulador de techo Roofline, VRAM y velocidad de decodificación.

```python
import math
import numpy as np


def groupwise_quantize_4bit(
    weight: np.ndarray, group_size: int = 32, scale_bits: int = 16, zero_bits: int = 16
) -> dict:
    """Cuantizacion asimetrica de pesos a 4 bits por grupos con metricas SQNR y bpw."""
    # weight: [out_dim, in_dim]
    orig_shape = weight.shape
    flat = weight.astype(np.float32).reshape(-1)
    pad = (-flat.size) % group_size
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant")
    groups = flat.reshape(-1, group_size)  # [num_groups, g]

    w_min = groups.min(axis=1, keepdims=True)  # [num_groups, 1]
    w_max = groups.max(axis=1, keepdims=True)  # [num_groups, 1]
    scales = np.maximum((w_max - w_min) / 15.0, 1e-8)  # 2^4 - 1 = 15
    zeros = np.round(-w_min / scales).clip(0, 15)  # [num_groups, 1]

    q_int = np.clip(np.round(groups / scales) + zeros, 0, 15).astype(np.uint8)  # [G, g]
    # Simula almacenamiento FP16 de las escalas por grupo
    scales_fp16 = scales.astype(np.float16).astype(np.float32)
    dequant = (q_int.astype(np.float32) - zeros) * scales_fp16
    reconstructed = dequant.reshape(-1)[: weight.size].reshape(orig_shape)

    signal_power = float(np.mean(weight.astype(np.float32) ** 2))
    noise_power = float(np.mean((weight.astype(np.float32) - reconstructed) ** 2))
    sqnr_db = 10.0 * math.log10(signal_power / max(noise_power, 1e-12))
    effective_bpw = 4.0 + (scale_bits + zero_bits) / group_size

    return {
        "q_int": q_int,
        "scales": scales_fp16,
        "zeros": zeros.astype(np.uint8),
        "reconstructed": reconstructed,
        "sqnr_db": sqnr_db,
        "effective_bpw": effective_bpw,
    }


def estimate_local_llm_roofline(
    total_params_b: float,
    active_params_b: float,
    effective_bpw: float,
    num_layers: int,
    n_kv_heads: int,
    head_dim: int,
    context_len: int,
    kv_bytes_per_elem: float,
    mem_bandwidth_gbs: float,
    peak_tflops: float,
    vram_gb: float,
    efficiency: float = 0.78,
) -> dict:
    """Calcula huella VRAM, cache KV, intensidad aritmetica y tok/s de decodificacion."""
    weights_gb = (total_params_b * 1e9) * (effective_bpw / 8.0) / 1e9
    active_weights_gb = (active_params_b * 1e9) * (effective_bpw / 8.0) / 1e9
    kv_cache_gb = (2.0 * num_layers * n_kv_heads * head_dim * context_len * kv_bytes_per_elem) / 1e9
    activation_overhead_gb = 0.8  # buferes temporales de activacion y runtime CUDA/Metal
    total_vram_gb = weights_gb + kv_cache_gb + activation_overhead_gb

    bytes_per_token_gb = active_weights_gb + kv_cache_gb
    flops_per_token_tflops = (2.0 * active_params_b * 1e9) / 1e12
    arith_intensity = (flops_per_token_tflops * 1e12) / (bytes_per_token_gb * 1e9)
    ridge_point = (peak_tflops * 1e12) / (mem_bandwidth_gbs * 1e9)

    bw_ceiling_tps = (mem_bandwidth_gbs / bytes_per_token_gb) * efficiency
    compute_ceiling_tps = (peak_tflops / flops_per_token_tflops) * efficiency
    achievable_tps = min(bw_ceiling_tps, compute_ceiling_tps)

    return {
        "fits_in_vram": total_vram_gb <= vram_gb,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_cache_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "decode_arithmetic_intensity": round(arith_intensity, 2),
        "hardware_ridge_point": round(ridge_point, 1),
        "regime": "memory-bandwidth-bound" if arith_intensity < ridge_point else "compute-bound",
        "est_decode_tok_s": round(achievable_tps, 1),
    }
```

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Los formatos de cuantización y las topologías intercambian fidelidad de perplejidad, presupuesto de VRAM y velocidad sostenida en hardware local (NVIDIA RTX 4090 $24\,\text{GB}$ a $1008\,\text{GB/s}$, Apple M3/M4 Max $128\,\text{GB}$ a $400\text{–}546\,\text{GB/s}$).

| Precisión / Topología | BPW Efectivo | Pesos Modelo 70B | Delta Perplejidad (vs FP16) | Velocidad Relativa (1 Usuario) | Compatibilidad Hardware | Caso de Uso Óptimo |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FP16 / BF16 Denso** | $16.0\,\text{bpw}$ | $140.0\,\text{GB}$ | $0.00$ (referencia) | $1.0\times$ | Multi-GPU / RAM unificada grande | Evaluación base y ajuste fino |
| **INT8 / FP8 (W8A8)** | $8.0\text{–}8.5\,\text{bpw}$ | $70.0\text{–}74.4\,\text{GB}$ | $< +0.02$ (prácticamente sin pérdida) | $\sim 1.8\times$ | Tensor Cores H100/Ada / CPU | Servicio empresarial de alta precisión |
| **4 bits por Grupo (`Q4_K_M` / AWQ)** | $4.5\text{–}4.9\,\text{bpw}$ | $39.4\text{–}42.9\,\text{GB}$ | $+0.05\text{–}0.15$ (mínima) | $\sim 3.0\text{–}3.3\times$ | Universal (CUDA, Metal, CPU) | Óptimo de Pareto estándar en IA local |
| **Extremo 2 bits / 1.58 bits (`IQ2` / BitNet)** | $1.6\text{–}2.5\,\text{bpw}$ | $14.0\text{–}21.9\,\text{GB}$ | $+0.5\text{–}2.5$ (PTQ); bajo si QAT | $\sim 4.5\text{–}6.0\times$ | Núcleos de tabla / ternarios | Dispositivos móviles y borde limitados |
| **MoE Disperso + 4 bits (`Q4_K_M`)** | $4.8\,\text{bpw}$ | Alto total, bajo activo | Iguala denso $2\times\text{–}3\times$ activos | $\sim 2.5\text{–}5.0\times$ vs denso equivalente | Memoria unificada amplia / multi-GPU | Agentes locales rápidos de código y análisis |

> **Modo de fallo:** **Amplificación por Activaciones Atípicas en Cuantización Ingenua.** Dettmers et al. descubrieron que los Transformers por encima de $\sim 6.7\text{B}$ parámetros desarrollan valores atípicos sistemáticos ($> 100\times$ la magnitud típica) concentrados en $< 0.1\%$ de las dimensiones ocultas en todas las capas. La cuantización ingenua por tensor (*Round-to-Nearest*) expande el rango dinámico para abarcar esos picos, colapsando el $99.9\%$ de pesos normales en unos pocos enteros y disparando la perplejidad. El escalado por grupos ($g \le 128$), suavizado AWQ o rotaciones de Hadamard (QuaRot) son indispensables.

> **Modo de fallo:** **Precipicio OOM de Caché KV y Asfixia de Ancho de Banda en Contexto Largo.** Dimensionar hardware local mirando únicamente el archivo de pesos ignora que un contexto de $128\text{k}$ tokens en FP16 puede consumir $20\text{–}40\,\text{GB}$ de caché KV en un modelo 70B. Aún peor, leer $20\,\text{GB}$ de caché KV en cada token generado reduce drásticamente los $\text{tok/s}$ salvo que se habilite cuantización de caché KV (`Q8_0`/`Q4_0`) o compresión MLA.

> **Modo de fallo:** **Confusión entre Pesos Abiertos y Código Abierto y Remoción de Alineamiento.** Los lanzamientos de "pesos abiertos" (con licencias comunitarias que restringen uso comercial o derivados) difieren de licencias OSI verdaderas (Apache 2.0, MIT). Además, una vez distribuidos los pesos crudos, el ajuste de rechazo de seguridad puede revertirse económicamente mediante LoRA o ablación de representaciones, desplazando la seguridad desde el secreto de pesos hacia el aislamiento de aplicaciones y la rendición legal de cuentas.

### Fronteras Abiertas de Investigación

1. **Preentrenamiento Nativo en 1.58 Bits (BitNet b1.58):** Entrenar pesos directamente en $\{-1, 0, +1\}$ reemplaza multiplicaciones en coma flotante por sumas enteras, recortando energía y tráfico de memoria en un orden de magnitud sin degradación post-entrenamiento.
2. **Descarga Heterogénea CPU-GPU-NPU para MoE:** Mantener en VRAM de alto ancho de banda los expertos "calientes" mientras se transfieren bajo demanda expertos "fríos" desde RAM DDR5/LPDDR5X mediante precarga predictiva.
3. **Decodificación Especulativa sin Sobrecarga en Dispositivo (Medusa / EAGLE):** Acoplar cabezas borradoras ligeras directamente sobre los estados ocultos penúltimos del modelo objetivo para duplicar la velocidad local sin cargar un segundo modelo completo.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Presupuesto Local de VRAM y Techo Roofline para un Modelo 70B
Considere un Transformer GQA de 70B parámetros ($N = 70 \times 10^9$, $L = 80$ capas, $n_{\text{kv}} = 8$ cabezas KV, $d_h = 128$) cuantizado a `Q4_K_M` con $b_{\text{eff}} = 4.85\,\text{bpw}$, generando para un solo usuario ($B = 1$) a longitud de contexto $S = 16{,}384$ tokens con caché KV en FP16 ($b_{\text{kv}} = 2\,\text{bytes}$).
1. Calcule la memoria de pesos $M_{\text{weights}}$ y de caché KV $M_{\text{KV}}$ en GB ($10^9$ bytes).
2. ¿Cabe esta configuración en una sola GPU doméstica de $24\,\text{GB}$? ¿Cabe en una estación de trabajo Apple M3 Max de $64\,\text{GB}$ de memoria unificada ($\text{BW}_{\text{mem}} = 400\,\text{GB/s}$)?
3. Calcule la velocidad teórica máxima ($\text{tok/s}_{\max}$) y la velocidad realista al $80\%$ de eficiencia de ancho de banda en la estación de $400\,\text{GB/s}$.
:::solution
1. Memoria estática de pesos cuantizados:

$$
M_{\text{weights}} = 70 \times 10^9 \times \frac{4.85}{8} = 42.44 \times 10^9\,\text{bytes} = 42.44\,\text{GB}
$$

Memoria dinámica de caché KV para $S = 16{,}384$ tokens en FP16 ($2\,\text{bytes}$):

$$
M_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 16{,}384 \times 2 = 5.369 \times 10^9\,\text{bytes} \approx 5.37\,\text{GB}
$$

La memoria residente total (más $\sim 1\,\text{GB}$ de activaciones temporales) es $\approx 48.8\,\text{GB}$.

2. No cabe en una sola GPU de $24\,\text{GB}$ (exigiría dos GPUs de $24\text{–}32\,\text{GB}$ o descarga pesada a CPU por PCIe, desplomando la velocidad). Sí cabe limpiamente en una estación de $64\,\text{GB}$ de memoria unificada (con límite cableado de GPU en macOS de $\sim 48\text{–}54\,\text{GB}$).

3. Cada token generado debe leer todos los pesos activos más toda la caché KV de $16\text{k}$: $M_{\text{step}} = 42.44 + 5.37 = 47.81\,\text{GB/token}$.

$$
\text{tok/s}_{\max} = \frac{400\,\text{GB/s}}{47.81\,\text{GB/token}} \approx 8.37\,\text{tok/s}, \qquad \text{tok/s}_{\text{real}} \approx 0.80 \times 8.37 \approx 6.7\,\text{tok/s}
$$

Cuantizar la caché KV de FP16 a Q8\_0 reduce $M_{\text{KV}}$ a la mitad ($2.68\,\text{GB}$), liberando $2.7\,\text{GB}$ de RAM y elevando la velocidad a $\sim 7.1\,\text{tok/s}$.
:::

:::exercise Bits Efectivos por Peso y Ahorro de Superbloques
Un cuantizador asimétrico de 4 bits divide los pesos en grupos de tamaño $g$. Cada grupo almacena una escala FP16 ($16\,\text{bits}$) y un punto cero de 4 bits ($4\,\text{bits}$).
1. Calcule los bits efectivos por peso $b_{\text{eff}}$ para $g = 32$ y $g = 128$.
2. Suponga que pasamos a cuantización de superbloques en dos niveles (bloques de $256$ pesos con $8$ subbloques de $g = 32$) donde cada subbloque guarda una escala de $6$ bits y un mínimo de $6$ bits, anclados por dos escalares FP16 por superbloque. Calcule $b_{\text{eff}}$ exacto y el ahorro de memoria respecto a $g = 32$ plano en un modelo de 70B.
:::solution
1. Usando $b_{\text{eff}} = b_w + \frac{b_{\text{meta}}}{g}$ con $b_{\text{meta}} = 16 + 4 = 20\,\text{bits}$:
- Para $g = 32$: $b_{\text{eff}} = 4 + \frac{20}{32} = 4 + 0.625 = 4.625\,\text{bpw}$.
- Para $g = 128$: $b_{\text{eff}} = 4 + \frac{20}{128} = 4 + 0.15625 = 4.156\,\text{bpw}$.

2. En el superbloque de dos niveles ($G = 256$ pesos), los bits de metadatos por superbloque son $8 \times (6 + 6) + 2 \times 16 = 96 + 32 = 128\,\text{bits}$:

$$
b_{\text{eff}}^{\text{super}} = 4 + \frac{128}{256} = 4.500\,\text{bpw}
$$

En un modelo de 70B, reducir $b_{\text{eff}}$ de $4.625$ a $4.500\,\text{bpw}$ ahorra $0.125 \times 70 \times 10^9 / 8 \approx 1.09\,\text{GB}$ de VRAM manteniendo la precisión fina del grupo $g = 32$.
:::

:::exercise Tamaño de Lote de Cruce en el Modelo Roofline
Una RTX 4090 entrega $F_{\text{peak}} = 330\,\text{TFLOP/s}$ en cómputo tensorial FP16 y $\text{BW}_{\text{mem}} = 1{,}008\,\text{GB/s}$ de ancho de banda de memoria. Suponga que servimos un LLM denso de 8B cuantizado a $b_{\text{eff}} = 4.5\,\text{bpw}$ (pesos en 4 bits, multiplicación acumulada en FP16) en contexto corto (despreciando caché KV).
1. Calcule el punto de cresta Roofline $I_{\text{ridge}}$ en FLOPs/byte.
2. ¿Qué tamaño de lote concurrente mínimo $B^*$ se requiere en decodificación autorregresiva para pasar del régimen limitado por ancho de banda al régimen limitado por cómputo?
:::solution
1. El punto de cresta del hardware es el cociente entre cómputo pico y ancho de banda de memoria:

$$
I_{\text{ridge}} = \frac{330 \times 10^{12}\,\text{FLOP/s}}{1{,}008 \times 10^9\,\text{bytes/s}} \approx 327.4\,\text{FLOPs/byte}
$$

2. Con lote $B$ en decodificación, cada peso activo se lee una vez ($4.5 / 8 = 0.5625\,\text{bytes}$) y se reutiliza en $B$ vectores ejecutando $2B$ FLOPs:

$$
I_{\text{decode}}(B) = \frac{2 B}{0.5625} \approx 3.556 B \;\ge\; 327.4 \implies B^* = \left\lceil \frac{327.4}{3.556} \right\rceil = 93 \text{ secuencias concurrentes}
$$

Con $B = 1$, los núcleos tensoriales operan apenas al $1 / 93 \approx 1.1\%$ de su pico de FLOPs. Esto demuestra por qué el loteo continuo o la decodificación especulativa ($\gamma$ tokens verificados en paralelo) multiplican el rendimiento global casi sin añadir latencia por paso.
:::

---

## 6. Literatura Primaria y Referencias

1. **Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017).** *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* International Conference on Learning Representations (ICLR).
2. **Fedus, W., Zoph, B., & Shazeer, N. (2022).** *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* Journal of Machine Learning Research (JMLR), 23(120), pp. 1–39.
3. **Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022).** *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* Advances in Neural Information Processing Systems (NeurIPS), 35, pp. 30318–30332.
4. **Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).** *GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers.* International Conference on Learning Representations (ICLR).
5. **Leviathan, Y., Kalman, M., & Matias, Y. (2023).** *Fast Inference from Transformers via Speculative Decoding.* Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202, pp. 19274–19286.
6. **Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023).** *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 4895–4901.
7. **Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024).** *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* Proceedings of Machine Learning and Systems (MLSys), 6.
8. **Jiang, A. Q., Sablayrolles, A., Roux, A., Mensch, A., Savary, B., Bamford, C., Chaplot, D. S., Casas, D. d. L., Hanna, E. B., Bressand, F., Lengyel, G., Bour, G., Lample, G., Lavaud, L. R., Saulnier, L., Lachaux, M.-A., Stock, P., Subramanian, S., Yang, S., Antoniak, S., Le Scao, T., Gervet, T., Lavril, T., Wang, T., Lacroix, T., & El Sayed, W. (2024).** *Mixtral of Experts.* [arXiv:2401.04088](https://arxiv.org/abs/2401.04088).
