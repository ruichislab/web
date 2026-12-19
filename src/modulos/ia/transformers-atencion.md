# Arquitectura Transformer y Autoatención

La arquitectura Transformer (Vaswani et al., 2017) sustituyó la recurrencia secuencial por la **autoatención multicabeza**, reduciendo la longitud de camino entre dos posiciones cualesquiera de una secuencia a $O(1)$ y exponiendo un paralelismo masivo de multiplicación matricial sobre todos los tokens simultáneamente. En la última década, el Transformer evolucionó de un modelo codificador–decodificador de traducción automática hasta convertirse en la columna vertebral universal de la inteligencia artificial moderna en lenguaje, visión, audio, código y biología estructural. A nivel de posgrado, dominar los Transformers exige comprender el escalado exacto de varianza en la atención, la geometría rotacional relativa (**RoPE**), la eficiencia de ancho de banda de la **Atención de Consultas Agrupadas (GQA)** y el **mosaico en SRAM consciente de E/S (FlashAttention)** que conecta la complejidad algorítmica con la jerarquía de memoria de las GPUs.

> **Idea clave:** La autoatención es un **suavizador de núcleo dependiente de los datos y equivariante a permutaciones** sobre representaciones de tokens; las codificaciones posicionales (como RoPE) rompen la simetría de permutación, mientras que las innovaciones modernas de sistemas (GQA y FlashAttention) resuelven el tráfico cuadrático en HBM y el cuello de botella de la caché KV sin sacrificar exactitud matemática.

---

## 1. Contexto Histórico y Formulación del Problema

Antes de 2017, la transducción de secuencias dependía principalmente de Redes Neuronales Recurrentes (RNN) y variantes con compuertas como LSTM (Hochreiter y Schmidhuber, 1997) y GRU (Cho et al., 2014). En un codificador–decodificador recurrente (Sutskever et al., 2014), la actualización $h_t = f(h_{t-1}, x_t)$ imponía dos cuellos de botella estructurales: (i) la **dependencia secuencial** a lo largo del tiempo impedía paralelizar el entrenamiento sobre la longitud $T$, infrautilizando los *tensor cores* de la GPU; y (ii) la **compresión de información en ancho fijo** forzaba todo el historial previo por un único vector $h_t \in \mathbb{R}^d$, degradando severamente las dependencias a largo plazo a través de $O(T)$ pasos.

Bahdanau, Cho y Bengio (2015) introdujeron la **atención cruzada aditiva**, permitiendo al decodificador consultar dinámicamente todos los estados del codificador en cada paso. Vaswani et al. (2017) llevaron esta idea a su conclusión lógica en *"Attention Is All You Need"*, eliminando por completo la recurrencia en favor de capas apiladas de autoatención multicabeza y bloques feedforward por posición. Desde 2017, el Transformer canónico en producción ha convergido hacia cuatro mejoras arquitectónicas decisivas sobre el diseño original:

1. **Topología Residual Pre-RMSNorm** (Xiong et al., 2020; Zhang y Sennrich, 2019), sustituyendo Post-LayerNorm por su superior estabilidad de gradiente.
2. **Embeddings Posicionales Rotatorios (RoPE)** (Su et al., 2021), reemplazando sumas sinusoidales absolutas por rotaciones de fase relativas que preservan normas.
3. **Atención de Consultas Agrupadas (GQA)** (Ainslie et al., 2023), compartiendo proyecciones clave–valor entre grupos de cabezas de consulta para reducir drásticamente el tráfico de caché KV.
4. **FlashAttention Consciente de E/S** (Dao et al., 2022), eliminando la materialización $O(T^2)$ en HBM mediante *softmax en línea* por bloques dentro de la SRAM en chip de la GPU.

### Formulación Formal del Problema

Dada una secuencia de entrada de $T$ embeddings $X = [x_1, \dots, x_T]^\top \in \mathbb{R}^{T \times D}$, un Transformer calcula una representación contextualizada $Y \in \mathbb{R}^{T \times D}$ mediante $L$ capas residuales que alternan **mezcla de tokens** (autoatención multicabeza, acoplando posiciones $1 \dots T$) y **mezcla de canales** (MLP con compuertas aplicado independientemente a cada posición sobre las dimensiones $1 \dots D$), opcionalmente sujeta a una máscara causal triangular inferior para que la posición $i$ atienda únicamente a posiciones $j \le i$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $X$ | $\mathbb{R}^{B \times T \times D}$ | Tensor de estados ocultos ($B$: lote, $T$: longitud de secuencia, $D$: dim. del modelo) |
| $H_q, H_{kv}, d_h$ | $\mathbb{Z}_{> 0}$ | Número de cabezas de consulta, de clave–valor ($H_{kv} \mid H_q$) y dim. por cabeza ($D = H_q d_h$) |
| $W^Q, W^K, W^V, W^O$ | $\mathbb{R}^{D \times H_q d_h}$, $\mathbb{R}^{D \times H_{kv} d_h}$, $\mathbb{R}^{D \times D}$ | Matrices aprendidas de proyección de consulta, clave, valor y salida |
| $Q, K, V$ | $\mathbb{R}^{T \times d_h}$ (por cabeza) | Matrices de consultas, claves y valores para una cabeza individual |
| $M_{\text{causal}}$ | $\{0, -\infty\}^{T \times T}$ | Máscara causal aditiva ($0$ si $j \le i$, $-\infty$ si $j > i$) |
| $R_{\Theta, m}$ | $\text{SO}(2)^{d_h/2} \subset \mathbb{R}^{d_h \times d_h}$ | Matriz de rotación ortogonal diagonal por bloques RoPE en la posición $m$ |
| $M_{\text{SRAM}}$ | Bytes (o elementos) | Capacidad de memoria compartida rápida SRAM por Multiprocesador de Streaming |
| $B_r, B_c$ | $\mathbb{Z}_{> 0}$ | Tamaño de bloque en filas de $Q$ y columnas de $K, V$ en FlashAttention |

### 2.1 Atención por Producto Punto Escalado y Estabilización de Varianza

> **Definición:** **Atención por Producto Punto Escalado (Vaswani et al., 2017).** Dadas matrices por cabeza $Q, K, V \in \mathbb{R}^{T \times d_h}$ y una máscara causal opcional $M \in \{0, -\infty\}^{T \times T}$, la atención calcula:
> $$
> \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right) V \in \mathbb{R}^{T \times d_h}
> $$
> aplicando $\text{softmax}$ fila por fila sobre el índice de clave $j \in \{1, \dots, T\}$.

**Por qué el factor $\frac{1}{\sqrt{d_h}}$ es matemáticamente indispensable.** Suponga que las coordenadas de una consulta $q \in \mathbb{R}^{d_h}$ y una clave $k \in \mathbb{R}^{d_h}$ son variables aleatorias independientes con media cero y varianza unitaria ($\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$, $\text{Var}(q_r) = \text{Var}(k_r) = 1$). Su producto punto sin escalar $s = q^\top k = \sum_{r=1}^{d_h} q_r k_r$ cumple:

$$
\mathbb{E}[s] = 0, \qquad \text{Var}(s) = \sum_{r=1}^{d_h} \text{Var}(q_r k_r) = \sum_{r=1}^{d_h} \text{Var}(q_r)\,\text{Var}(k_r) = d_h
$$

Sin escalado, la desviación estándar de los logits crece como $\sqrt{d_h}$ ($\approx 11.3$ con $d_h = 128$), empujando a softmax hacia vértices *one-hot* donde el jacobiano $\frac{\partial p}{\partial s} = \text{diag}(p) - p p^\top$ colapsa a cero. Dividir por $\sqrt{d_h}$ restaura exactamente varianza unitaria $\text{Var}\!\left(q^\top k / \sqrt{d_h}\right) = 1$ independientemente de $d_h$.

### 2.2 Atención Multicabeza y de Consultas Agrupadas (MHA / GQA / MQA)

Para atender simultáneamente a subespacios sintácticos, semánticos y posicionales distintos, la atención reparte $D$ en $H_q$ cabezas de consulta y $H_{kv}$ cabezas clave–valor con razón de grupo $G = H_q / H_{kv} \in \mathbb{Z}_{> 0}$. Cada cabeza $h \in \{0, \dots, H_q - 1\}$ consulta a la cabeza clave–valor $g(h) = \lfloor h / G \rfloor$:

$$
O_h = \text{Attention}\big(X W_h^Q,\; X W_{g(h)}^K,\; X W_{g(h)}^V\big) \in \mathbb{R}^{T \times d_h}, \qquad \text{GQA}(X) = \text{Concat}(O_0, \dots, O_{H_q - 1})\, W^O
$$

Elegir $H_{kv} = H_q$ recupera la **Atención Multicabeza (MHA)** estándar; elegir $H_{kv} = 1$ produce **Atención Multiconsulta (MQA)** (Shazeer, 2019); valores intermedios (p. ej., $H_q = 64, H_{kv} = 8$, $G = 8$) dan **GQA** (Ainslie et al., 2023), reduciendo el tamaño y ancho de banda de la caché KV en un factor $G = H_q / H_{kv}$ con degradación casi nula en perplejidad.

### 2.3 Embeddings Posicionales Rotatorios (RoPE)

Dado que la autoatención es equivariante ante permutaciones ($\text{Attn}(\Pi X) = \Pi \text{Attn}(X)$ para toda matriz de permutación $\Pi$), es necesario inyectar orden posicional. **RoPE** (Su et al., 2021) divide cada vector consulta o clave de dimensión $d_h$ en $d_h / 2$ planos 2D y rota el plano $i \in \{0, \dots, d_h/2 - 1\}$ en la posición $m$ por el ángulo $m \theta_i$, con frecuencias $\theta_i = b^{-2i / d_h}$ (base típica $b = 10{,}000$ o $500{,}000$ en contextos largos):

$$
R_{\Theta, m} = \bigoplus_{i=0}^{d_h/2 - 1} \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix} \in \mathbb{R}^{d_h \times d_h}
$$

> **Proposición:** **Propiedad de Desplazamiento Relativo Exacto de RoPE.** Para toda consulta $q$ en la posición $m$ y clave $k$ en la posición $n$, las rotaciones $q_m = R_{\Theta, m} q$ y $k_n = R_{\Theta, n} k$ satisfacen:
> $$
> \langle R_{\Theta, m} q,\; R_{\Theta, n} k \rangle = q^\top R_{\Theta, m}^\top R_{\Theta, n} k = q^\top R_{\Theta, n - m} k
> $$
> Por tanto, cada logit de atención depende **exclusivamente del desplazamiento relativo $n - m$**, mientras que la ortogonalidad garantiza $\|R_{\Theta, m} q\|_2 = \|q\|_2$ (cero distorsión de norma).

### 2.4 FlashAttention: Softmax en Línea y Complejidad de E/S en HBM

La atención estándar materializa la matriz de puntuaciones $S = Q K^\top / \sqrt{d_h} \in \mathbb{R}^{T \times T}$ y de probabilidades $P = \text{softmax}(S) \in \mathbb{R}^{T \times T}$ en la memoria HBM de la GPU ($\sim 3.35\text{ TB/s}$ en H100), mientras que la SRAM en chip opera un orden de magnitud más rápido ($\sim 20\text{ TB/s}$ agregados) pero alberga apenas $\sim 100$–$228\text{ KB}$ por Multiprocesador de Streaming. Al estar softmax limitado por memoria, leer y escribir matrices $O(T^2)$ domina el tiempo de ejecución para $T \ge 2{,}048$.

**FlashAttention** (Dao et al., 2022) fusiona $Q K^\top$, enmascaramiento causal, softmax y $P V$ en un único kernel CUDA por mosaicos empleando **softmax en línea** (Milakov y Gimelshein, 2018). Particionando $Q$ en bloques de filas $Q_i \in \mathbb{R}^{B_r \times d_h}$ y $K, V$ en bloques de columnas $K_j, V_j \in \mathbb{R}^{B_c \times d_h}$ que caben en SRAM, cada bloque $j$ actualiza el máximo por fila $m_i$, el denominador $\ell_i$ y el acumulador de salida $O_i$:

$$
S_{ij} = \frac{Q_i K_j^\top}{\sqrt{d_h}}, \qquad \tilde{m}_{ij} = \text{rowmax}(S_{ij}), \qquad \tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij}), \qquad \tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij})
$$

$$
m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij}), \qquad \ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} \ell_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{\ell}_{ij}
$$

$$
O_i^{\text{new}} = \text{diag}(\ell_i^{\text{new}})^{-1} \Big(\text{diag}(\ell_i)\, e^{m_i - m_i^{\text{new}}}\, O_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}}\, \tilde{P}_{ij} V_j\Big)
$$

> **Teorema:** **Complejidad de E/S en HBM de FlashAttention (Dao et al., 2022).** Sea $T$ la longitud de secuencia, $d_h$ la dimensión por cabeza y $M_{\text{SRAM}}$ el tamaño de SRAM en chip con $M_{\text{SRAM}} \ge \Omega(d_h)$. Mientras la atención estándar incurre en $\Theta(T d_h + T^2)$ accesos a HBM y $O(T^2)$ memoria auxiliar, FlashAttention calcula la atención **matemáticamente exacta** con:
> $$
> \text{E/S HBM} = \Theta\!\left(\frac{T^2 d_h^2}{M_{\text{SRAM}}}\right), \qquad \text{Memoria Auxiliar} = O(T)
> $$
> Durante la retropropagación, FlashAttention evita guardar $P \in \mathbb{R}^{T \times T}$ almacenando únicamente el vector log-sum-exp $L_i = m_i + \log \ell_i$ de tamaño $O(T)$ y recomputando los bloques $S_{ij}, P_{ij}$ al vuelo en SRAM.

### Comparativa de Complejidad de Mezcla de Secuencias

| Arquitectura | FLOPs de Prefill (por capa) | Memoria HBM (activaciones) | Costo de Decodificación (token $t$) | Profundidad Secuencial | Longitud Máxima de Camino |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Atención Estándar | $O(T^2 D + T D^2)$ | $O(H_q T^2 + T D)$ | $O(t D + D^2)$ | $O(1)$ | $O(1)$ |
| FlashAttention + GQA | $O(T^2 D + T D^2)$ | $O(T D)$ | $O\!\left(\frac{H_{kv}}{H_q} t D + D^2\right)$ E/S | $O(1)$ | $O(1)$ |
| RNN / LSTM | $O(T D^2)$ | $O(T D)$ | $O(D^2)$ | $O(T)$ (secuencial) | $O(T)$ |
| SSM Selectivo (Mamba) | $O(T D d_{\text{state}})$ | $O(T D)$ | $O(D d_{\text{state}})$ | $O(\log T)$ (escaneo paralelo) | $O(1)$ estado comprimido |

---

## 3. Arquitectura de Sistemas e Implementación en Producción

El módulo PyTorch siguiente implementa un **Bloque Decodificador Transformer Moderno de Producción** tal como se utiliza en modelos de frontera (Llama 3, Mistral, Gemma, Qwen): Pre-RMSNorm con acumulación en FP32, RoPE con tablas precalculadas de coseno/seno, GQA con QK-Norm opcional y caché KV incremental, despacho al backend fusionado de FlashAttention (`F.scaled_dot_product_attention`) y una red feedforward SwiGLU.

```python
from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))              # [D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).type_as(x) * self.weight        # [B, ..., D]


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float = 500_000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precalcula tablas cos y sin para RoPE: devuelve ([T_max, d_h/2], [T_max, d_h/2])."""
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )                                                            # [d_h/2]
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)  # [T_max]
    angles = torch.outer(positions, inv_freq)                    # [T_max, d_h/2]
    return torch.cos(angles), torch.sin(angles)                  # [T_max, d_h/2] cada una


def apply_rope(
    x: torch.Tensor,         # [B, H, T, d_h]
    cos: torch.Tensor,       # [T, d_h/2]
    sin: torch.Tensor,       # [T, d_h/2]
) -> torch.Tensor:
    """Aplica rotacion exacta diagonal por bloques 2D a los pares (x_2i, x_{2i+1})."""
    x_even = x[..., 0::2].float()                                # [B, H, T, d_h/2]
    x_odd = x[..., 1::2].float()                                 # [B, H, T, d_h/2]
    cos_b = cos.unsqueeze(0).unsqueeze(0)                        # [1, 1, T, d_h/2]
    sin_b = sin.unsqueeze(0).unsqueeze(0)                        # [1, 1, T, d_h/2]

    out_even = x_even * cos_b - x_odd * sin_b                    # [B, H, T, d_h/2]
    out_odd = x_even * sin_b + x_odd * cos_b                     # [B, H, T, d_h/2]
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)   # [B, H, T, d_h]
    return out.type_as(x)


class GroupedQueryAttention(nn.Module):
    """
    GQA de produccion con RoPE, QK-Norm opcional, soporte de cache KV
    y FlashAttention fusionado mediante PyTorch SDPA.
    """

    def __init__(
        self,
        dim: int,
        n_q_heads: int,
        n_kv_heads: int,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        assert dim % n_q_heads == 0
        assert n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_q_heads
        self.n_rep = n_q_heads // n_kv_heads

        self.wq = nn.Linear(dim, n_q_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_q_heads * self.head_dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if use_qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,                                         # [B, T, D]
        cos: torch.Tensor,                                       # [T, d_h/2]
        sin: torch.Tensor,                                       # [T, d_h/2]
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape

        # Proyectar y dividir en cabezas
        q = self.wq(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)    # [B, H_q, T, d_h]
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)   # [B, H_kv, T, d_h]
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)   # [B, H_kv, T, d_h]

        # QK-Norm estabiliza la magnitud de logits de atencion a gran escala
        q = apply_rope(self.q_norm(q), cos, sin)                 # [B, H_q, T, d_h]
        k = apply_rope(self.k_norm(k), cos, sin)                 # [B, H_kv, T, d_h]

        # Concatenar con la cache KV incremental en decodificacion autorregresiva
        if kv_cache is not None:
            k_past, v_past = kv_cache                            # [B, H_kv, T_past, d_h]
            k = torch.cat([k_past, k], dim=2)                    # [B, H_kv, T_tot, d_h]
            v = torch.cat([v_past, v], dim=2)                    # [B, H_kv, T_tot, d_h]
        new_cache = (k, v)

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)      # [B, H_q, T_tot, d_h]
            v_attn = v.repeat_interleave(self.n_rep, dim=1)      # [B, H_q, T_tot, d_h]
        else:
            k_attn, v_attn = k, v

        # Mascara causal en prefill (T > 1); decodificacion de 1 token atiende a todo el pasado
        is_causal = (kv_cache is None) and (T > 1)
        attn_out = F.scaled_dot_product_attention(
            q, k_attn, v_attn, attn_mask=None, dropout_p=0.0, is_causal=is_causal
        )                                                        # [B, H_q, T, d_h]

        merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)  # [B, T, D]
        return self.wo(merged), new_cache


class TransformerDecoderBlock(nn.Module):
    """Bloque Transformer Pre-RMSNorm completo con GQA + SwiGLU."""

    def __init__(self, dim: int, n_q_heads: int, n_kv_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_q_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, ffn_dim, bias=False)        # [H_ffn, D]
        self.w_up = nn.Linear(dim, ffn_dim, bias=False)          # [H_ffn, D]
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)        # [D, H_ffn]

    def forward(
        self,
        x: torch.Tensor,                                         # [B, T, D]
        cos: torch.Tensor,                                       # [T, d_h/2]
        sin: torch.Tensor,                                       # [T, d_h/2]
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_delta, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache)
        x = x + attn_delta                                       # [B, T, D]
        h = self.ffn_norm(x)                                     # [B, T, D]
        ffn_delta = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x + ffn_delta, new_cache                          # [B, T, D]
```

### Notas de Ejecución en Hardware y Kernels

1. **Precisión en RoPE:** Calcular ángulos y rotaciones trigonométricas en `float32` (`x[..., 0::2].float()`) evita errores severos de cuantización de fase en posiciones largas ($m \ge 32{,}768$), donde la mantisa de 7 bits de `bfloat16` colapsaría ángulos de tokens adyacentes al mismo valor.
2. **Despacho a FlashAttention Fusionado:** `F.scaled_dot_product_attention` despacha automáticamente a kernels fusionados FlashAttention-2 / cuDNN en GPUs Ampere y Hopper cuando los tensores están en `bf16`/`fp16` sin máscaras densas arbitrarias. En PyTorch 2.5+, activar `enable_gqa=True` evita incluso materializar las copias `repeat_interleave` de $K, V$ en HBM.
3. **QK-Norm para Estabilidad a Gran Escala:** Normalizar $Q$ y $K$ por cabeza con `RMSNorm` justo antes de RoPE acota la magnitud de los productos punto independientemente del crecimiento de normas de pesos, eliminando los picos de entropía de atención que históricamente provocaban divergencias en Transformers de decenas de miles de millones de parámetros.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

| Variante de Atención | Memoria Caché KV (por token y capa, bf16) | Calidad vs. MHA Completa | Rendimiento en Decodificación | Comportamiento en Contexto Largo |
| :--- | :--- | :--- | :--- | :--- |
| MHA Estándar ($H_{kv} = H_q$) | $4 H_q d_h$ bytes ($4 D$) | Línea base ($100\%$) | Limitada por ancho de banda HBM | Memoria exacta global, altísima VRAM |
| Atención de Consultas Agrupadas (GQA, $G=8$) | $\frac{4 D}{8} = 0.5 D$ bytes | Prácticamente idéntica ($\Delta \text{PPL} < 0.5\%$) | Lotes $4\times$–$7\times$ mayores | Estándar dominante en LLMs de frontera |
| Atención Multiconsulta (MQA, $H_{kv} = 1$) | $4 d_h$ bytes | Leve degradación en recuperación compleja | Velocidad máxima de decodificación | Caché KV mínima, menor capacidad |
| Atención Latente Multicabeza (MLA) | $2 (d_c + d_R)$ bytes (latente bajo rango) | Iguala o supera a MHA | Alta (absorbe proyecciones en $W^Q, W^O$) | Comprime caché KV $10\times$–$20\times$ |
| Atención de Ventana Deslizante ($W$) | $4 H_{kv} d_h \cdot \min(T, W)$ total | Pierde recuerdo exacto más allá de $L \cdot W$ | Caché $O(1)$ más allá de $W$ | Memoria lineal, campo receptivo acotado |

> **Modo de fallo:** **Sumideros de Atención (*Attention Sinks*), Colapso de Entropía y Fallo de Extrapolación en RoPE.** Como los pesos softmax deben sumar $1$ incluso cuando ningún token previo resulta semánticamente relevante, los Transformers depositan sistemáticamente la masa de probabilidad sobrante en el primer token (`<BOS>`), creando un **sumidero de atención**; expulsar el primer token en ventanas deslizantes dispara inmediatamente la perplejidad. Asimismo, evaluar un modelo RoPE más allá de su longitud de preentrenamiento $T_{\text{train}}$ expone fases rotacionales nunca vistas, provocando explosión de perplejidad salvo que se escale la frecuencia base (ABF / interpolación NTK / YaRN) con preentrenamiento continuo en contexto largo.

> **Modo de fallo:** **Degradación de Recuperación *"Perdido en el Medio"* (*Lost in the Middle*).** Incluso cuando la ventana formal supera los $128\text{K}$ tokens, evaluaciones controladas de recuperación de información (Liu et al., 2024) muestran una curva de precisión en forma de U: los modelos recuperan hechos con fiabilidad al inicio (primacía) y al final (recencia) del contexto, pero omiten detalles críticos sepultados en el centro debido a la dilución de atención entre $10^5$ logits competidores.

### Fronteras Abiertas de Investigación

1. **Compresión Latente de Caché KV (MLA) y Atención Dispersa Nativa:** La Atención Latente Multicabeza proyecta claves y valores conjuntamente en un vector latente comprimido $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H_q d_h$) almacenado en inferencia, mientras que kernels entrenables de atención dispersa por bloques reducen el cómputo de *prefill* de $O(T^2)$ a $O(T \sqrt{T})$ o $O(T \log T)$ en contextos de millones de tokens.
2. **Arquitecturas Híbridas Atención + Modelos de Espacio de Estados (SSM):** Intercalar capas de autoatención global (para recuperación asociativa exacta) con capas lineales recurrentes/SSM como Mamba o Gated DeltaNet (para compresión barata de contexto local) ofrece procesamiento en flujo con memoria constante sin perder recuperación puntual.
3. **Atención Diferencial y Acotación Suave de Logits:** Reducir el ruido de atención mediante mapas diferenciales (restando pares de distribuciones de atención) y acotación suave de logits ($\text{cap} \cdot \tanh(S / \text{cap})$) sigue refinando la relación señal–ruido en capas profundas.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Escalado de Varianza del Producto Punto y Saturación de Softmax
Sean $q, k \in \mathbb{R}^{d_h}$ vectores aleatorios independientes con entradas i.i.d. $q_r, k_r \sim \mathcal{N}(0, 1)$, y suponga que una consulta atiende a $T$ claves independientes $\{k_1, \dots, k_T\}$.
1. Demuestre rigurosamente que $\text{Var}\!\left(\frac{q^\top k}{\sqrt{d_h}}\right) = 1$.
2. Suponga $d_h = 128$ y que se omite accidentalmente el factor $1/\sqrt{d_h}$. Estime la desviación estándar de $s_j = q^\top k_j$ y calcule el orden de magnitud de la norma del jacobiano de softmax $\left\|\frac{\partial p}{\partial s}\right\|_F$ cuando un logit supera al segundo mayor en $2\sigma$.
:::solution
1. Sea $Z = \frac{1}{\sqrt{d_h}} \sum_{r=1}^{d_h} q_r k_r$. Por independencia y media nula de $q_r$ y $k_r$:
$$
\mathbb{E}[q_r k_r] = \mathbb{E}[q_r]\,\mathbb{E}[k_r] = 0
$$
$$
\text{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] - (\mathbb{E}[q_r k_r])^2 = \mathbb{E}[q_r^2]\,\mathbb{E}[k_r^2] = 1 \cdot 1 = 1
$$
Como los términos $q_r k_r$ son mutuamente independientes para $r = 1, \dots, d_h$:
$$
\text{Var}(Z) = \frac{1}{d_h} \sum_{r=1}^{d_h} \text{Var}(q_r k_r) = \frac{d_h}{d_h} = 1
$$
2. Sin escalar en $d_h = 128$, $\sigma = \sqrt{128} \approx 11.31$. Una brecha de $2\sigma \approx 22.63$ entre el logit máximo $s_{(1)}$ y el segundo $s_{(2)}$ produce una razón de probabilidades $\frac{p_{(2)}}{p_{(1)}} = e^{-22.63} \approx 1.49 \times 10^{-10}$, de modo que $p_{(1)} \approx 1 - 1.5 \times 10^{-10}$ y $p_{(j)} \le 1.5 \times 10^{-10}$ para $j \ge 2$. Dado que el jacobiano de softmax tiene entradas diagonales $p_j(1 - p_j)$ y fuera de diagonal $-p_i p_j$, todas sus componentes son $O(10^{-10})$, dando $\left\|\frac{\partial p}{\partial s}\right\|_F \approx \sqrt{2} \times 1.5 \times 10^{-10} \approx 2.1 \times 10^{-10}$, anulando el flujo de gradiente hacia $W^Q$ y $W^K$.
:::

:::exercise Demostración de la Propiedad de Posición Relativa de RoPE
Considere un subespacio 2D ($d_h = 2$) con matriz de rotación:
$$
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
$$
1. Demuestre algebraicamente que $R(m\theta)^\top R(n\theta) = R((n - m)\theta)$ para cualesquiera enteros $m, n$.
2. Explique por qué extender esta identidad a la matriz diagonal por bloques $R_{\Theta, m} \in \mathbb{R}^{d_h \times d_h}$ hace que RoPE sea compatible con caché KV en tiempo lineal durante la decodificación autorregresiva, frente a sesgos relativos aditivos sobre la matriz $T \times T$.
:::solution
1. Calculamos explícitamente el producto usando $R(m\theta)^\top = \begin{pmatrix} \cos(m\theta) & \sin(m\theta) \\ -\sin(m\theta) & \cos(m\theta) \end{pmatrix}$:
$$
R(m\theta)^\top R(n\theta) = \begin{pmatrix} \cos(m\theta)\cos(n\theta) + \sin(m\theta)\sin(n\theta) & -\cos(m\theta)\sin(n\theta) + \sin(m\theta)\cos(n\theta) \\ -\sin(m\theta)\cos(n\theta) + \cos(m\theta)\sin(n\theta) & \sin(m\theta)\sin(n\theta) + \cos(m\theta)\cos(n\theta) \end{pmatrix}
$$
Aplicando las identidades trigonométricas de diferencia angular $\cos(a - b) = \cos a \cos b + \sin a \sin b$ y $\sin(a - b) = \sin a \cos b - \cos a \sin b$ con $a = n\theta, b = m\theta$:
$$
R(m\theta)^\top R(n\theta) = \begin{pmatrix} \cos((n - m)\theta) & -\sin((n - m)\theta) \\ \sin((n - m)\theta) & \cos((n - m)\theta) \end{pmatrix} = R((n - m)\theta)
$$
2. Al ser $R_{\Theta, m}$ diagonal por bloques sobre los $d_h/2$ planos, $R_{\Theta, m}^\top R_{\Theta, n} = R_{\Theta, n - m}$ se cumple en todas las $d_h$ coordenadas. Cada clave $k_n$ se rota **una sola vez** en su índice absoluto $n$ para obtener $\tilde{k}_n = R_{\Theta, n} k_n$ y se guarda inmutable en la caché KV; toda consulta futura $\tilde{q}_m = R_{\Theta, m} q_m$ recupera automáticamente productos internos de desplazamiento relativo exacto sin modificar jamás claves previas ni materializar una tabla de sesgo $T \times T$.
:::

:::exercise Análisis de Tráfico HBM en FlashAttention
Compare el volumen aproximado de lecturas/escrituras en HBM (en bytes, `bf16` = 2 bytes/elemento) y el pico de memoria para una única cabeza de atención con longitud de secuencia $T = 16{,}384$ y dimensión $d_h = 128$ bajo:
1. Atención materializada ingenua (escribiendo y leyendo $S \in \mathbb{R}^{T \times T}$ y $P \in \mathbb{R}^{T \times T}$).
2. FlashAttention con presupuesto de SRAM en chip $M_{\text{SRAM}} = 65{,}536$ elementos ($128\text{ KB}$ en bf16) y enmascaramiento causal.
:::solution
1. **Atención ingenua (por cabeza):**
- Cada tensor $Q, K, V, O$ ocupa $T d_h = 16{,}384 \times 128 = 2.10 \times 10^6$ elementos ($4.19\text{ MB}$).
- Las matrices $S$ y $P$ contienen cada una $T^2 = (16{,}384)^2 = 2.68 \times 10^8$ elementos ($536.9\text{ MB}$ cada una).
- La pasada hacia adelante escribe $S$, lee $S$ y escribe $P$ en softmax, y lee $P$ para $PV$: $4 T^2 \approx 1.07 \times 10^9$ elementos $\approx \mathbf{2.15\text{ GB}}$ de tráfico HBM **por cada cabeza** (y $1.07\text{ GB}$ de pico de VRAM por cabeza, superando $34\text{ GB}$ en 32 cabezas).
2. **FlashAttention (por cabeza):**
- Con $M_{\text{SRAM}} = 65{,}536$ elementos, el tamaño de bloque es $B_r \approx B_c \approx \frac{M_{\text{SRAM}}}{4 d_h} = \frac{65{,}536}{512} = 128$.
- El número de bloques de $Q$ es $T / B_r = 128$. Al omitir el triángulo superior mediante enmascaramiento causal ($50\%$ de los bloques), FlashAttention lee $K, V$ a través de SRAM con un volumen aproximado de $\frac{1}{2} \cdot 128 \cdot (2 T d_h) \approx 2.68 \times 10^8$ elementos ($\approx \mathbf{0.54\text{ GB}}$ de tráfico HBM, una reducción de $4\times$), y el **pico de memoria HBM** para las matrices $S$ y $P$ cae de $1.07\text{ GB}$ por cabeza a **cero exacto**, ahorrando $34\text{ GB}$ de VRAM en 32 cabezas.
:::

---

## 6. Literatura Primaria y Referencias

1. **Bahdanau, D., Cho, K., & Bengio, Y. (2015).** *Neural Machine Translation by Jointly Learning to Align and Translate.* International Conference on Learning Representations (ICLR 2015).
2. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017).** *Attention Is All You Need.* Advances in Neural Information Processing Systems (NeurIPS), 30, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).
3. **Shazeer, N. (2019).** *Fast Transformer Decoding: One Write-Head is All You Need.* [arXiv:1911.02150](https://arxiv.org/abs/1911.02150).
4. **Xiong, R., Yang, Y., He, D., et al. (2020).** *On Layer Normalization in the Transformer Architecture.* Proceedings of ICML, PMLR 119, 10524–10533.
5. **Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024).** *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing, 568, 127063, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).
6. **Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022).** *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* Advances in Neural Information Processing Systems (NeurIPS), 35, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135).
7. **Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023).** *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* Proceedings of EMNLP 2023, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245).
8. **Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024).** *Lost in the Middle: How Language Models Use Long Contexts.* Transactions of the Association for Computational Linguistics (TACL), 12, 157–173.
