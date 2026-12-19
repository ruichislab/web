# Video Generativo y Simulación Temporal: Difusión Espaciotemporal, Transformers y Dinámica de Mundos

Sintetizar video coherente de alta definición es fundamentalmente más difícil que generar imágenes estáticas porque un clip de video es un tensor tetradimensional que muestrea una escena física tridimensional sometida a leyes de conservación, proyección perspectiva, oclusiones y transporte de luz. Los modelos modernos de video generativo resuelven este problema comprimiendo píxeles crudos mediante autoencoders variacionales espaciotemporales causales 3D (VAE 3D), dividiendo los volúmenes latentes en parches espaciotemporales procesados por Diffusion Transformers (DiT) e integrando campos de velocidad condicionales mediante *Rectified Flow* y *Classifier-Free Guidance*. Esta monografía desarrolla los fundamentos matemáticos, la arquitectura de sistemas distribuidos, los compromisos empíricos y los modos de fallo físicos de la generación de video y los simuladores neuronales de mundos.

> **Idea clave:** Reemplazar las U-Net 2D de resolución fija por compresión latente causal 3D y Diffusion Transformers de atención completa unifica imágenes y videos de duración y relación de aspecto arbitrarias como secuencias de longitud variable de parches espaciotemporales, habilitando persistencia geométrica 3D emergente y movimiento de cámara fluido a gran escala.

---

## 1. Contexto Histórico y Formulación del Problema

El modelado generativo de video evolucionó a través de cuatro generaciones arquitectónicas, transitando desde la extrapolación en espacio de píxeles hasta Transformers latentes espaciotemporales escalables:

- **Predicción recurrente de cuadros y GANs de video (2015–2020):** Los enfoques iniciales entrenaron ConvLSTMs y redes generativas adversarias 3D (VGAN, MoCoGAN, DVD-GAN) para factorizar el video en códigos de contenido estático y movimiento dinámico. Las pérdidas MSE en espacio de píxeles promediaban futuros multimodales produciendo desenfoque tras pocos cuadros, mientras los objetivos adversarios sufrían colapso de modos y parpadeo temporal.
- **Tokenizadores discretos autorregresivos de video (2021–2022):** Inspirados en VQ-VAE y GPT, modelos como VideoGPT y Phenaki cuantizaron bloques espaciotemporales en diccionarios visuales discretos y entrenaron Transformers causales para predecir fichas futuras. Aunque estructuralmente limpios, la cuantización discreta imponía techos de fidelidad y acumulaba sesgo de exposición en secuencias largas.
- **Difusión latente de video con U-Net 2D inflada (2022–2023):** Video Diffusion Models (Ho et al., 2022) y Stable Video Diffusion (SVD) adaptaron modelos latentes de imagen preentrenados insertando capas factorizadas de convolución temporal 1D y atención temporal entre bloques espaciales 2D. Esto permitió clips cortos fotorrealistas ($2\text{–}4\,\text{s}$), pero los VAEs puramente 2D carecían de compresión temporal, generando vibración en texturas finas y limitada coherencia global 3D.
- **VAEs causales 3D, DiT espaciotemporales y modelos de mundo Rectified Flow (2024–presente):** Arquitecturas representadas por Sora, CogVideoX, HunyuanVideo y Wan sustituyeron las U-Net 2D por VAEs espaciotemporales 3D (comprimiendo el tiempo en $4\times$ y el espacio en $8\times 8$) acoplados a Diffusion Transformers (DiT) puros entrenados mediante *flow matching* / *Rectified Flow*. La atención conjunta 3D con *3D Rotary Positional Embeddings* (3D RoPE) habilitó trayectorias HD coherentes de $5\text{–}20\,\text{s}$, órbitas de cámara consistentes y simuladores interactivos condicionados por acciones.

Formalmente, sea $\mathbf{V} \in \mathbb{R}^{T \times H \times W \times 3}$ un clip RGB continuo de $T$ cuadros con resolución espacial $H \times W$, y sea $\mathbf{c}$ la información de condicionamiento (embeddings de texto, cuadros de referencia iniciales, trayectorias de cámara o acciones de un agente). El problema de video generativo busca una distribución condicional $p_\theta(\mathbf{V} \mid \mathbf{c})$ que maximice simultáneamente:

1. **Fidelidad perceptual cuadro a cuadro** coherente con las estadísticas de imágenes naturales;
2. **Coherencia temporal** preservando identidad de objetos, iluminación y flujo óptico suave en $t \in \{1, \dots, T\}$; y
3. **Plausibilidad física** respetando geometría proyectiva 3D, permanencia bajo oclusión y causalidad dinámica.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathbf{V}$ | $\mathbb{R}^{T \times H \times W \times 3}$ | Tensor de video RGB crudo ($T$ cuadros, altura $H$, anchura $W$) |
| $\mathbf{z}_0 = E_\phi(\mathbf{V})$ | $\mathbb{R}^{T' \times H' \times W' \times C}$ | Volumen latente comprimido del VAE 3D ($T' = \lceil T / c_t \rceil$, $H' = H/c_h$, $W' = W/c_w$) |
| $\mathbf{x} \in \mathbb{R}^{N \times d}$ | $\mathbb{R}^{N \times d}$ | Secuencia de $N$ fichas espaciotemporales que ingresan a los bloques DiT |
| $(p_t, p_h, p_w)$ | $\mathbb{Z}_+^3$ | Pasos de parcheado temporal, vertical y horizontal en DiT |
| $\mathbf{z}_t$ | $\mathbb{R}^{T' \times H' \times W' \times C}$ | Estado latente ruidoso en tiempo continuo de flujo $t \in [0, 1]$ |
| $\mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c})$ | $\mathbb{R}^{T' \times H' \times W' \times C}$ | Campo de velocidad condicional parametrizado por pesos DiT $\theta$ |
| $w \ge 1$ | $\mathbb{R}_{\ge 1}$ | Escala de extrapolación de *Classifier-Free Guidance* (CFG) |
| $\mathbf{u}_{t \to t+1}$ | $\mathbb{R}^{H \times W \times 2}$ | Campo denso de flujo óptico 2D entre el cuadro $t$ y el cuadro $t+1$ |

### Autoencoder Variacional Espaciotemporal Causal 3D (VAE 3D)

Operar directamente en espacio de píxeles sobre un clip de $5\,\text{s}$ a $24\,\text{fps}$ en $1080\text{p}$ ($T=120, H=1080, W=1920$) implica $7.46 \times 10^8$ valores escalares. Un VAE causal 3D comprime $\mathbf{V}$ conjuntamente en tiempo y espacio por factores $(c_t, c_h, c_w)$ (usualmente $(4, 8, 8)$) hacia un volumen latente compacto $\mathbf{z}_0 \in \mathbb{R}^{T' \times H' \times W' \times C}$ con $C \in \{16, 32\}$.

> **Definición:** Una **Convolución Causal 3D** con núcleo temporal de tamaño $k_t$ aplica relleno estrictamente en el pasado ($k_t - 1$ cuadros antes de $t = 0$) y cero cuadros en el futuro, garantizando que el cuadro latente $t'$ dependa exclusivamente de cuadros de entrada $\le c_t t'$. En consecuencia, el primer cuadro ($T = 1$) se codifica de forma independiente sin fuga temporal, unificando los espacios latentes de imagen y video.

El VAE 3D se entrena minimizando un negativo de la cota ELBO regularizado con pérdidas perceptuales y adversarias:

$$
\mathcal{L}_{\text{3D-VAE}}(\phi, \psi) = \mathbb{E}_{q_\phi(\mathbf{z}_0 \mid \mathbf{V})} \left[\lVert \mathbf{V} - D_\psi(\mathbf{z}_0) \rVert_1 + \lambda_{\text{perc}} \mathcal{L}_{\text{LPIPS}}(\mathbf{V}, D_\psi(\mathbf{z}_0)) + \lambda_{\text{adv}} \mathcal{L}_{\text{GAN}}(D_\psi(\mathbf{z}_0))\right] + \beta_{\text{KL}} D_{\text{KL}}\!\left(q_\phi(\mathbf{z}_0 \mid \mathbf{V}) \,\Vert\, \mathcal{N}(\mathbf{0}, \mathbf{I})\right)
$$

Fijar $\beta_{\text{KL}} \in [10^{-6}, 10^{-5}]$ evita el colapso posterior mientras mantiene marginales latentes de varianza aproximadamente unitaria para la difusión posterior.

### Parcheado Espaciotemporal en Diffusion Transformers (DiT) y adaLN-Zero

Dado un tensor latente $\mathbf{z}_t \in \mathbb{R}^{T' \times H' \times W' \times C}$, una capa convolucional 3D con núcleo y paso $(p_t, p_h, p_w)$ transforma el volumen en una secuencia plana de $N$ fichas espaciotemporales de dimensión oculta $d$:

$$
N = \left\lfloor \frac{T'}{p_t} \right\rfloor \cdot \left\lfloor \frac{H'}{p_h} \right\rfloor \cdot \left\lfloor \frac{W'}{p_w} \right\rfloor, \qquad \mathbf{X} = \operatorname{Patchify}_{3\text{D}}(\mathbf{z}_t) \in \mathbb{R}^{N \times d}
$$

Para admitir duraciones y proporciones arbitrarias sin interpolar rejillas posicionales fijas, cada cabeza de atención aplica **3D Rotary Positional Embeddings (3D RoPE)** particionando la dimensión de cabeza $d_h$ en tres subespacios ortogonales $(d_t, d_h^{(y)}, d_h^{(x)})$ rotados independientemente según las coordenadas $(t_i, y_i, x_i)$:

$$
\mathbf{R}_{3\text{D}}(t_i, y_i, x_i) = \operatorname{diag}\!\left(\mathbf{R}_{\Theta_t}(t_i),\, \mathbf{R}_{\Theta_y}(y_i),\, \mathbf{R}_{\Theta_x}(x_i)\right) \in \mathrm{SO}(d_h)
$$

Como $\mathbf{R}_{3\text{D}}(p_i)^\top \mathbf{R}_{3\text{D}}(p_j) = \mathbf{R}_{3\text{D}}(p_j - p_i)$, los productos internos de atención dependen estrictamente del desplazamiento relativo 3D $(\Delta t, \Delta y, \Delta x)$.

El instante $t$ y el condicionamiento global $\mathbf{c}_{\text{pool}}$ modulan cada bloque DiT mediante **adaptive LayerNorm-Zero (adaLN-Zero)**, que predice seis vectores de modulación $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2) = \operatorname{MLP}(\mathbf{e}_t + \mathbf{e}_c)$ con compuertas $\alpha_1, \alpha_2$ inicializadas en cero:

$$
\mathbf{H}' = \mathbf{H} + \alpha_1 \odot \operatorname{MSA}\!\left((1 + \gamma_1) \odot \operatorname{LN}(\mathbf{H}) + \beta_1\right)
$$

$$
\mathbf{H}_{\text{out}} = \mathbf{H}' + \alpha_2 \odot \operatorname{FFN}\!\left((1 + \gamma_2) \odot \operatorname{LN}(\mathbf{H}') + \beta_2\right)
$$

Inicializar $\alpha_1, \alpha_2$ en cero hace que cada bloque DiT arranque el entrenamiento como la función identidad, estabilizando la optimización a escala de decenas de miles de millones de parámetros.

### Difusión Latente Rectified Flow y Classifier-Free Guidance (CFG)

Mientras los primeros modelos de video utilizaban esquemas DDPM preservadores de varianza, los modelos DiT de frontera adoptan **Rectified Flow** (interpolación lineal) entre el latente limpio $\mathbf{z}_0 \sim p_{\text{data}}$ y ruido gaussiano estándar $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$
\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol{\epsilon}, \qquad t \in [0, 1]
$$

Derivar respecto al tiempo produce una velocidad objetivo constante $\mathbf{v}^* = \frac{d\mathbf{z}_t}{dt} = \boldsymbol{\epsilon} - \mathbf{z}_0$. La red DiT $\mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c})$ se entrena bajo ponderación temporal logit-normal $\pi_{\text{ln}}(t)$ (concentrando capacidad en niveles intermedios de ruido donde se define la estructura global de movimiento):

$$
\mathcal{L}_{\text{RF}}(\theta) = \mathbb{E}_{t \sim \pi_{\text{ln}},\, \mathbf{z}_0,\, \boldsymbol{\epsilon}} \left[ \left\lVert \mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c}) - (\boldsymbol{\epsilon} - \mathbf{z}_0) \right\rVert_2^2 \right]
$$

> **Proposición:** Bajo la trayectoria lineal de Rectified Flow $\mathbf{z}_t = (1-t)\mathbf{z}_0 + t\boldsymbol{\epsilon}$, la velocidad óptima de Bayes $\mathbf{v}^*(\mathbf{z}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{z}_0 \mid \mathbf{z}_t]$ es algebraicamente equivalente a la función *score* $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$ mediante:

$$
\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = -\frac{\mathbf{z}_t + (1 - t)\,\mathbf{v}^*(\mathbf{z}_t, t)}{t}
$$

Para reforzar la adherencia al texto en inferencia, **Classifier-Free Guidance (CFG)** descarta aleatoriamente $\mathbf{c} \leftarrow \varnothing$ durante el entrenamiento (p. ej. en el $10\%$ de los pasos) y extrapola la velocidad condicional alejándola de la incondicional al integrar la EDO de $t = 1$ hasta $t = 0$:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{z}_t, t, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{z}_t, t, \varnothing) + w \left(\mathbf{v}_\theta(\mathbf{z}_t, t, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{z}_t, t, \varnothing)\right)
$$

Esto equivale a muestrear de una distribución implícita agudizada proporcional a $p_t(\mathbf{z}_t) \cdot p_t(\mathbf{c} \mid \mathbf{z}_t)^w$.

### Formalismo de Coherencia Temporal y Consistencia Física

El desruido generativo puro no impone explícitamente cinemática newtoniana. La coherencia temporal cuantitativa se evalúa y regulariza mediante el **error de deformación por flujo óptico** entre cuadros decodificados contiguos $\hat{\mathbf{I}}_t$ y $\hat{\mathbf{I}}_{t+1}$ usando una máscara de oclusión $\mathbf{M}_{\text{occ}} \in \{0, 1\}^{H \times W}$:

$$
\mathcal{L}_{\text{warp}}(\hat{\mathbf{V}}) = \frac{1}{T - 1} \sum_{t=1}^{T-1} \frac{\left\lVert \mathbf{M}_{\text{occ}}^{(t)} \odot \left(\hat{\mathbf{I}}_t - \mathcal{W}(\hat{\mathbf{I}}_{t+1}, \mathbf{u}_{t \to t+1})\right) \right\rVert_1}{\lVert \mathbf{M}_{\text{occ}}^{(t)} \rVert_1}
$$

donde $\mathcal{W}(\cdot, \mathbf{u})$ denota deformación bilineal inversa según el flujo $\mathbf{u}_{t \to t+1}$. En modelos de mundo condicionados por acciones que predicen estados latentes $\mathbf{z}_{t+1}$ desde controles $\mathbf{a}_t$, la consistencia física mide además **residuos de geometría epipolar** ($\mathbf{p}_{t+1}^\top \mathbf{F}_{t \to t+1} \mathbf{p}_t = 0$ en fondos rígidos estáticos bajo la matriz fundamental $\mathbf{F}$) y deriva energética en despliegues multipaso.

### Complejidad Asintótica: Atención Completa 3D frente a Factorizada

Sea $N_t = T'/p_t$ y $N_s = (H'/p_h)(W'/p_w)$, de modo que el total de fichas espaciotemporales es $N = N_t \cdot N_s$:

- **Autoatención Completa 3D:** $\mathcal{O}(L \cdot (N_t N_s)^2 d + L \cdot N_t N_s d^2)$. Captura directamente trayectorias diagonales de largo alcance cámara-objeto en una sola capa, pero escala cuadráticamente tanto con resolución como con duración.
- **Atención Factorizada Espacial + Temporal:** Alterna atención espacial sobre $N_s$ fichas por cuadro y atención temporal sobre $N_t$ cuadros por coordenada espacial: $\mathcal{O}(L \cdot (N_t N_s^2 + N_s N_t^2) d)$. Reduce drásticamente los FLOPs cuando $N_t$ y $N_s$ son grandes, aunque no vincula directamente un objeto veloz entre $(t, y_1, x_1)$ y $(t+\Delta t, y_2, x_2)$ sin paso de mensajes multicapa.
- **Memoria con FlashAttention-2/3:** Reduce la memoria de activaciones de atención de $\mathcal{O}(N^2)$ a $\mathcal{O}(N)$ por bloques en SRAM, mientras **Ring Attention / DeepSpeed-Ulysses** particionan $N$ entre $P$ GPUs alcanzando cómputo $\mathcal{O}(N^2 / P)$ por dispositivo.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Servir modelos DiT de video con miles de millones de parámetros en producción exige coordinar cuatro subsistemas críticos:

1. **Paralelismo de Secuencia (Ulysses + Ring Attention):** Una secuencia latente HD de $10\,\text{s}$ supera fácilmente $N = 80{,}000$ fichas, desbordando la memoria de activaciones de una sola GPU. DeepSpeed-Ulysses particiona la secuencia entre $P$ GPUs y realiza transposiciones *all-to-all* hacia las cabezas de atención, mientras Ring Attention encadena bloques KV entre nodos cuando $N$ supera el número de cabezas.
2. **Mosaico Temporal (*Temporal Tiling*) en el Decodificador VAE 3D:** Aunque la difusión opera en latentes comprimidos $\mathbf{z}_0$, decodificar simultáneamente el tensor completo $\mathbf{V} \in \mathbb{R}^{120 \times 1080 \times 1920 \times 3}$ dispara la VRAM por encima de $40\,\text{GB}$. Los sistemas en producción decodifican rebanadas temporales solapadas de $8\text{–}16$ cuadros latentes usando cachés causales y fundido lineal en las fronteras.
3. **Desplazamiento de Pasos Temporales y Destilación:** Los videos de alta resolución presentan mayor redundancia espacial que imágenes pequeñas; desplazar la agenda de ruido mediante $t' = \frac{\alpha t}{1 + (\alpha - 1) t}$ con $\alpha \in [3, 7]$ concentra más pasos de EDO en el régimen de ruido alto donde emerge el movimiento macroscópico. La destilación progresiva o de consistencia reduce $50$ pasos CFG a $4\text{–}8$ pasos deterministas.
4. **Reescritura Cinematográfica de Prompts y Codificadores Multimodales:** Las instrucciones breves del usuario se expanden con un LLM hacia descripciones detalladas de lente, iluminación y trayectoria codificadas por modelos textuales duales (p. ej. T5-XXL + CLIP o MLLM congelado) e inyectadas por atención cruzada o atención conjunta MMDiT.

La implementación de referencia en PyTorch construye un parcheador espaciotemporal 3D, un bloque DiT adaLN-Zero y un muestreador de Euler para *Rectified Flow* con CFG y seguimiento explícito de formas tensoriales.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpacetimePatchify3D(nn.Module):
    """Proyecta latentes de video de un VAE 3D en una secuencia de fichas DiT."""

    def __init__(
        self,
        in_channels: int = 16,
        hidden_dim: int = 768,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, z: torch.Tensor):
        # z: [B, C, T', H', W']
        x = self.proj(z)  # [B, D, T_p, H_p, W_p]
        grid_shape = x.shape[2:]  # (T_p, H_p, W_p)
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, D], N = T_p * H_p * W_p
        return tokens, grid_shape


class AdaLNZeroDiTBlock(nn.Module):
    """Bloque Diffusion Transformer con condicionamiento adaptive LayerNorm-Zero."""

    def __init__(self, hidden_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        # Regresion de (shift1, scale1, gate1, shift2, scale2, gate2)
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        nn.init.zeros_(self.ada_mlp[1].weight)
        nn.init.zeros_(self.ada_mlp[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], cond: [B, D] (tiempo t + embedding textual global)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_mlp(cond).chunk(6, dim=-1)
        # Expansion a [B, 1, D] para difusion sobre N fichas espaciotemporales
        h1 = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)  # [B, N, D]
        x = x + gate1.unsqueeze(1) * attn_out

        h2 = self.norm2(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.ffn(h2)  # [B, N, D]
        return x


class MiniVideoDiT(nn.Module):
    """Diffusion Transformer minimo de video latente 3D con muestreo Rectified Flow CFG."""

    def __init__(
        self,
        in_channels: int = 16,
        hidden_dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patchify = SpacetimePatchify3D(in_channels, hidden_dim, patch_size)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.blocks = nn.ModuleList(
            [AdaLNZeroDiTBlock(hidden_dim, num_heads) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        patch_vol = patch_size[0] * patch_size[1] * patch_size[2]
        self.unpatch_proj = nn.Linear(hidden_dim, in_channels * patch_vol)
        nn.init.zeros_(self.unpatch_proj.weight)
        nn.init.zeros_(self.unpatch_proj.bias)

    def unpatchify(self, tokens: torch.Tensor, grid_shape: tuple[int, int, int]) -> torch.Tensor:
        # tokens: [B, N, C * p_t * p_h * p_w] -> [B, C, T', H', W']
        b = tokens.shape[0]
        tp, hp, wp = grid_shape
        pt, ph, pw = self.patch_size
        x = tokens.view(b, tp, hp, wp, self.in_channels, pt, ph, pw)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return x.view(b, self.in_channels, tp * pt, hp * ph, wp * pw)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        # z_t: [B, C, T', H', W'], t: [B, 1], text_emb: [B, D]
        tokens, grid_shape = self.patchify(z_t)  # [B, N, D]
        cond = self.time_mlp(t) + text_emb  # [B, D]
        for blk in self.blocks:
            tokens = blk(tokens, cond)
        vel_tokens = self.unpatch_proj(self.final_norm(tokens))  # [B, N, C*vol]
        return self.unpatchify(vel_tokens, grid_shape)  # [B, C, T', H', W']

    @torch.no_grad()
    def sample_rectified_flow_cfg(
        self,
        shape: tuple[int, int, int, int, int],
        cond_emb: torch.Tensor,
        uncond_emb: torch.Tensor,
        steps: int = 25,
        cfg_scale: float = 6.0,
        shift_alpha: float = 3.0,
    ) -> torch.Tensor:
        # Integra desde ruido puro (t=1) hasta latente limpio (t=0)
        device = cond_emb.device
        z = torch.randn(shape, device=device)  # [B, C, T', H', W']
        u = torch.linspace(1.0, 0.0, steps + 1, device=device)
        # Desplazamiento temporal dependiente de resolucion
        timesteps = (shift_alpha * u) / (1.0 + (shift_alpha - 1.0) * u)

        for i in range(steps):
            t_curr, t_next = timesteps[i], timesteps[i + 1]
            dt = t_next - t_curr  # paso negativo integrando 1 -> 0
            t_batch = torch.full((shape[0], 1), t_curr.item(), device=device)
            v_uncond = self.forward(z, t_batch, uncond_emb)
            v_cond = self.forward(z, t_batch, cond_emb)
            v_guided = v_uncond + cfg_scale * (v_cond - v_uncond)
            z = z + dt * v_guided
        return z  # [B, C, T', H', W']
```

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

La evaluación del video generativo requiere conjuntos multidimensionales como **VBench** (desglosando consistencia de sujeto, suavidad de movimiento, calidad estética y parpadeo temporal) junto con Frechet Video Distance (FVD), ya que FVD aislado correlaciona débilmente con la percepción humana de corrección física.

| Clase Arquitectónica | Sistemas Representativos | Compresión Latente | Coherencia Temporal | Realismo Físico 3D | Coste de Inferencia (5s 720p) | Control Interactivo |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GAN 3D / Píxel Recurrente** | DVD-GAN, MoCoGAN | Ninguna (píxeles) | Baja ($< 2\,\text{s}$ antes de colapso) | Muy bajo; desenfoque y colapso | Muy bajo | Vector latente limitado |
| **U-Net 2D Inflada LDM** | Video LDM, Stable Video Diffusion | VAE 2D ($1\times 8 \times 8$) | Moderada; parpadeo en textura fina | Moderado; paneos cortos | Moderado ($1\text{–}2$ A100-min eq.) | Imagen a video / LoRA de cámara |
| **DiT Factorizado Espacio-Tiempo** | Latte, Open-Sora 1.x | VAE Causal 3D ($4\times 8 \times 8$) | Alta en $4\text{–}8\,\text{s}$ | Moderado-alto; falla en oclusión veloz | Moderado-alto | Texto + condicionamiento visual |
| **DiT Espaciotemporal 3D + RF** | Sora, CogVideoX, HunyuanVideo, Wan | VAE Causal 3D ($4\times 8 \times 8$) | Muy alta ($10\text{–}20\,\text{s}$ multiplano) | Alta persistencia geométrica e iluminación | Alto (atención $\mathcal{O}(N^2)$) | Texto, cuadros clave, cámara |
| **Modelo de Mundo Causal AR** | GameNGen, Genie, Oasis | VAE por bloques + KV-cache | Indefinida en streaming (deriva larga) | Alto localmente; degrada en largo plazo | Tiempo real ($10\text{–}30\,\text{fps}$ destilado) | Acciones cuadro a cuadro |

> **Modo de fallo:** **Violación de Leyes de Conservación y Permanencia de Objetos.** Como Rectified Flow maximiza la verosimilitud estadística visual en lugar de resolver ecuaciones diferenciales de cuerpos rígidos o fluidos, los DiT de video violan con frecuencia la conservación de masa y momento: un vaso se rompe sin derrame consistente, dedos se fusionan al manipular objetos o un peatón ocluido cambia de identidad al reaparecer detrás de una columna. La plausibilidad superficial enmascara la ausencia de un simulador físico explícito.

> **Modo de fallo:** **Deriva en Despliegues Autorregresivos y Olvido de Largo Horizonte.** En modelos de mundo causales interactivos que condicionan cada cuadro nuevo en cuadros generados previamente, pequeños errores de distribución se acumulan exponencialmente. Sin memoria geométrica 3D explícita o recuperación de cuadros clave pasados, rotar la cámara virtual $360^\circ$ suele revelar una habitación alucinada incompatible con la escena original.

> **Modo de fallo:** **Sobresaturación CFG y Parpadeo de Alta Frecuencia.** Fijar *Classifier-Free Guidance* en $w > 9$ para forzar adherencia literal al texto infla la varianza de las velocidades predichas, saturando canales de color en contraste artificial e induciendo vibración temporal en texturas finas (follaje, reflejos de agua, rótulos de texto). Se requieren técnicas de reescalado dinámico o *Adaptive Projected Guidance* (APG) para amortiguar el sobreimpulso ortogonal.

### Fronteras Abiertas de Investigación

1. **Simuladores de Mundo Anclados en Física:** Integrar motores diferenciables de cuerpos rígidos, representaciones *3D Gaussian Splatting* o condicionamiento explícito de poses para garantizar conservación exacta y consistencia 3D bajo trayectorias arbitrarias de cámara.
2. **Atención de Video Subcuadrática Dispersa o Lineal:** Sustituir la atención densa 3D $\mathcal{O}(N^2)$ por atención espaciotemporal dispersa por bloques adaptada a hardware (o híbridos espacio-estado) para habilitar generación nativa de minutos en $4\text{K}$ a $60\,\text{fps}$.
3. **Sincronización Audiovisual Conjunta:** Cogenerar latentes de video 3D y latentes de códecs neuronales de audio dentro de un único DiT multimodal para que pasos, sincronización labial y reverberación coincidan físicamente de origen.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Conteo de Fichas Espaciotemporales y Escalamiento de Atención
Considere un clip de video $1080\text{p}$ ($H = 1088, W = 1920$, ajustado a múltiplos de $16$) de $5\,\text{s}$ a $24\,\text{fps}$ ($T = 120$ cuadros). Se codifica con un VAE causal 3D de compresión $(c_t, c_h, c_w) = (4, 8, 8)$ e ingresa a un DiT con tamaño de parche $(p_t, p_h, p_w) = (1, 2, 2)$ y dimensión oculta $d = 2048$.
1. Calcule las dimensiones del tensor latente $(T', H', W')$ y el número total de fichas espaciotemporales $N$.
2. Calcule la razón de operaciones de producto interno de atención entre Autoatención Completa 3D ($N^2$) y Atención Factorizada Espacial+Temporal ($N_t N_s^2 + N_s N_t^2$).
3. ¿Cuántos gigabytes ocuparía una única matriz materializada de puntuaciones de atención FP16 ($N \times N$) por cabeza sin FlashAttention?
:::solution
1. Aplicando la compresión del VAE 3D $(4, 8, 8)$:

$$
T' = \frac{120}{4} = 30, \qquad H' = \frac{1088}{8} = 136, \qquad W' = \frac{1920}{8} = 240
$$

Aplicando el parcheador DiT $(1, 2, 2)$ se obtienen fichas temporales $N_t$ y fichas espaciales por cuadro $N_s$:

$$
N_t = \frac{30}{1} = 30, \qquad N_s = \frac{136}{2} \times \frac{240}{2} = 68 \times 120 = 8{,}160
$$

$$
N = N_t \cdot N_s = 30 \times 8{,}160 = 244{,}800 \text{ fichas}
$$

2. Comparando pares de producto interno:
- Autoatención Completa 3D: $N^2 = (30 \times 8{,}160)^2 = 900 \cdot N_s^2 \approx 5.993 \times 10^{10}$ pares.
- Atención Factorizada: $N_t N_s^2 + N_s N_t^2 = 30 N_s^2 + 900 N_s \approx 30.11 \cdot N_s^2 \approx 2.005 \times 10^9$ pares.
La razón de aceleración en pares de atención es:

$$
\frac{N^2}{N_t N_s^2 + N_s N_t^2} = \frac{N_t N_s}{N_s + N_t} = \frac{30 \times 8{,}160}{8{,}160 + 30} \approx 29.89\times
$$

3. Una única matriz $N \times N$ en FP16 ($2\,\text{bytes}$) requiere:

$$
\text{Memoria} = 244{,}800^2 \times 2\,\text{bytes} \approx 1.199 \times 10^{11}\,\text{bytes} \approx 111.6\,\text{GiB por cabeza}
$$

Incluso para una sola cabeza de atención (de $16\text{–}32$ cabezas), materializar la matriz de puntuaciones supera toda la memoria de una GPU H100 de $80\,\text{GB}$, demostrando por qué FlashAttention y el Paralelismo de Secuencia son matemáticamente obligatorios en DiT de video HD.
:::

:::exercise Equivalencia entre Velocidad de Rectified Flow y Score
Sea $\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\boldsymbol{\epsilon}$ con $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ independiente de $\mathbf{z}_0$.
1. Usando la fórmula de Tweedie para corrupción gaussiana, deduzca la relación exacta entre el *score* marginal $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$ y la esperanza condicional $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t]$.
2. Exprese la velocidad óptima de Bayes $\mathbf{v}^*(\mathbf{z}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{z}_0 \mid \mathbf{z}_t]$ únicamente en función de $\mathbf{z}_t$, $t$ y $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$.
:::solution
1. Condicionado a $\mathbf{z}_0$, se cumple $\mathbf{z}_t \sim \mathcal{N}((1 - t)\mathbf{z}_0, t^2 \mathbf{I})$, por lo que el *score* condicional es:

$$
\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t \mid \mathbf{z}_0) = -\frac{\mathbf{z}_t - (1 - t)\mathbf{z}_0}{t^2} = -\frac{\boldsymbol{\epsilon}}{t}
$$

Tomando la esperanza posterior sobre $\mathbf{z}_0 \mid \mathbf{z}_t$ (mediante la identidad de Bayes $\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = \mathbb{E}[\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t \mid \mathbf{z}_0) \mid \mathbf{z}_t]$) resulta:

$$
\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = -\frac{1}{t}\,\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] \implies \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] = -t\,\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)
$$

2. De $\mathbf{z}_t = (1 - t)\mathbf{z}_0 + t\boldsymbol{\epsilon}$, despejamos $\mathbf{z}_0 = \frac{\mathbf{z}_t - t\boldsymbol{\epsilon}}{1 - t}$ (para $t \in (0, 1)$) y sustituimos en $\mathbf{v}^*(\mathbf{z}_t, t)$:

$$
\mathbf{v}^*(\mathbf{z}_t, t) = \mathbb{E}\!\left[\boldsymbol{\epsilon} - \frac{\mathbf{z}_t - t\boldsymbol{\epsilon}}{1 - t} \,\middle|\, \mathbf{z}_t\right] = \frac{\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] - \mathbf{z}_t}{1 - t}
$$

Al reemplazar $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{z}_t] = -t\,\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)$ obtenemos la identidad exacta:

$$
\mathbf{v}^*(\mathbf{z}_t, t) = -\frac{\mathbf{z}_t + t\,\nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t)}{1 - t} \iff \nabla_{\mathbf{z}_t} \log p_t(\mathbf{z}_t) = -\frac{\mathbf{z}_t + (1 - t)\,\mathbf{v}^*(\mathbf{z}_t, t)}{t}
$$

Esto demuestra que entrenar Rectified Flow recupera exactamente la EDO de flujo de probabilidad de la difusión basada en *score* sin ponderaciones singulares cerca de $t \to 0$ o $t \to 1$.
:::

:::exercise Amplificación de Varianza bajo Classifier-Free Guidance
Suponga que la distribución incondicional de $\mathbf{z}_0$ es una gaussiana isotrópica $p(\mathbf{z}_0) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, mientras que la distribución condicionada al texto $\mathbf{c}$ es $p(\mathbf{z}_0 \mid \mathbf{c}) = \mathcal{N}(\boldsymbol{\mu}_c, \sigma_c^2 \mathbf{I})$ con $\sigma_c^2 < 1$. Muestre cómo una escala CFG $w > 1$ modifica la media y varianza efectivas de la distribución implícita $p_w(\mathbf{z}_0 \mid \mathbf{c}) \propto p(\mathbf{z}_0)^{1-w} p(\mathbf{z}_0 \mid \mathbf{c})^w$, y explique por qué un valor grande de $w$ degrada el realismo del video.
:::solution
Tomando el logaritmo de la densidad salvo constantes aditivas:

$$
\log p_w(\mathbf{z}_0 \mid \mathbf{c}) = -\frac{1 - w}{2}\lVert \mathbf{z}_0 \rVert_2^2 - \frac{w}{2\sigma_c^2}\lVert \mathbf{z}_0 - \boldsymbol{\mu}_c \rVert_2^2 + \text{const}
$$

Completando el cuadrado resulta $p_w(\mathbf{z}_0 \mid \mathbf{c}) = \mathcal{N}(\boldsymbol{\mu}_w, \sigma_w^2 \mathbf{I})$ con precisión efectiva (inversa de varianza) y media dadas por:

$$
\frac{1}{\sigma_w^2} = (1 - w) + \frac{w}{\sigma_c^2} = 1 + w\left(\frac{1}{\sigma_c^2} - 1\right), \qquad \boldsymbol{\mu}_w = \frac{w / \sigma_c^2}{1 + w(1/\sigma_c^2 - 1)}\,\boldsymbol{\mu}_c
$$

Al crecer $w$ por encima de $1$:
1. La varianza efectiva $\sigma_w^2$ colapsa hacia $0$, suprimiendo la diversidad estocástica natural del movimiento y las texturas.
2. Cuando $\sigma_c^2 \approx 1$ (modos condicionales amplios), la media efectiva es empujada más allá de $\boldsymbol{\mu}_c$ hacia normas extremas fuera de distribución ($\lVert \boldsymbol{\mu}_w \rVert > \lVert \boldsymbol{\mu}_c \rVert$), manifestándose visualmente como colores sobresaturados, bordes artificiales de alto contraste y parpadeo temporal al decodificar con el VAE 3D.
:::

---

## 6. Literatura Primaria y Referencias

1. **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* Advances in Neural Information Processing Systems (NeurIPS), 33, pp. 6840–6851, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239).
2. **Ho, J., & Salimans, T. (2021).** *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications.
3. **Ho, J., Salimans, T., Gritsenko, A., Chan, W., Norouzi, M., & Fleet, D. J. (2022).** *Video Diffusion Models.* Advances in Neural Information Processing Systems (NeurIPS), 35, pp. 8633–8646.
4. **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022).** *High-Resolution Image Synthesis with Latent Diffusion Models.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10684–10695, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752).
5. **Peebles, W., & Xie, S. (2023).** *Scalable Diffusion Models with Transformers (DiT).* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 4195–4205, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748).
6. **Liu, X., Gong, C., & Liu, Q. (2023).** *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* International Conference on Learning Representations (ICLR), [arXiv:2209.03003](https://arxiv.org/abs/2209.03003).
7. **Brooks, T., Peebles, B., Holmes, C., DePue, W., Guo, Y., Jing, L., Schnurr, D., Taylor, J., Luhman, T., Luhman, E., Ng, C., Wang, R., & Ramesh, A. (2024).** *Video Generation Models as World Simulators.* OpenAI Technical Report.
8. **Huang, Z., He, Y., Yu, J., Zhang, F., Si, C., Jiang, Y., Zhang, Y., Wu, T., Jin, Q., Chanpaisit, N., Wang, Y., Chen, X., Wang, L., Lin, D., Qiao, Y., & Liu, Z. (2024).** *VBench: Comprehensive Benchmark Suite for Video Generative Models.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 21807–21818.
