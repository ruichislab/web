# Inteligencia Artificial Multimodal: Alineamiento Contrastivo, Fusión Transmodal y Tokenización Nativa

Los seres humanos no experimentamos el mundo únicamente a través del texto: vemos rostros, escuchamos el tono de una voz, leemos señales en la calle y conectamos todas esas pistas sin esfuerzo dentro de una sola mente. La **IA multimodal** moderna lleva ese mismo superpoder a las máquinas, permitiendo que un único sistema comprenda y genere conjuntamente texto, fotografías, audio, video e incluso acciones físicas. Comenzamos esta lección con un recorrido accesible y sin matemáticas sobre cómo la IA une distintos sentidos, antes de avanzar hacia la ingeniería y los fundamentos formales del alineamiento contrastivo (CLIP, SigLIP), los conectores transmodales y los Transformers nativos de fusión temprana.

> **Idea clave:** Los modelos multimodales de fusión temprana eliminan el cuello de botella de transcripción con pérdida de las tuberías en cascada al proyectar modalidades heterogéneas en un espacio representacional compartido antes de la autoatención, habilitando interacciones transmodales a nivel de token desde la Capa 1 —a costa de una fuerte inflación de tokens visuales e inestabilidad de optimización transmodal.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Cierra los ojos y piensa en una tormenta eléctrica. Al instante, tu cerebro conecta un cielo gris oscuro, el destello brillante de un rayo, el retumbar grave del trueno y la palabra escrita "tormenta". No tienes a una personita dentro de la cabeza redactando un informe escrito de lo que vieron tus ojos para pasarlo por debajo de una puerta a otra personita que solo sabe leer texto. Tus sentidos se encuentran en un mismo vecindario mental compartido.

Durante décadas, la inteligencia artificial no funcionaba así. Los programas de visión solo entendían píxeles, los de habla solo entendían sonido y los de lenguaje solo entendían texto. Para hacerlos colaborar, los ingenieros encadenaban programas separados como en el juego del teléfono descompuesto: una aplicación de oído convertía la voz en texto plano, una de cerebro leía el texto y una de boca leía la respuesta en voz alta. Cada vez que la información cruzaba una frontera, se perdían pistas valiosas como el sarcasmo en una voz, un cable roto en una foto o la estructura exacta de un gráfico. La **IA multimodal** derriba esos muros para que imágenes, sonidos y palabras convivan en el mismo mapa mental.

### Cómo Funciona en 3 Pasos Simples

1. **Cortar cada sentido en piezas de rompecabezas:** Ya sea una oración, una fotografía o una grabación de voz, la IA primero divide la entrada en pequeños bloques uniformes. Las frases se dividen en trozos de palabras, las imágenes en cuadrículas de pequeños cuadros y el audio en breves fragmentos de sonido.
2. **Traducir todos los sentidos a un mismo mapa:** A continuación, la IA aprende a colocar pistas equivalentes de distintos sentidos una al lado de la otra en el mismo gran mapa mental. La foto de una taza humeante de café, el sonido del líquido al servirse y las palabras "café caliente de la mañana" aterrizan en el mismo vecindario, mientras que una montaña nevada cae muy lejos.
3. **Razonar con todos los sentidos a la vez:** Una vez que las palabras, los cuadros de imagen y los fragmentos de sonido hablan el mismo idioma común, un solo modelo de IA puede mirarlos todos juntos. Así puede detectar un error diminuto dentro de una captura de pantalla, notar duda en tu voz o dibujar un esquema para responder una pregunta hablada, sin perder detalle por intermediarios torpes.

### Ejemplo de la Vida Real

Imagina tomar una foto del interior de tu refrigerador a la hora de la cena y preguntarle a un asistente por voz: "¿Qué comida rápida puedo preparar con lo que queda en el estante del medio?". Un asistente antiguo de solo texto estaría ciego. Un sistema encadenado torpemente quizá solo devolvería etiquetas genéricas como "verdura, botella, frasco", sin notar que la espinaca ya está marchita o que el frasco de salsa está casi vacío. Una IA multimodal moderna observa los ingredientes exactos del estante central, escucha tu tono apresurado, lee la etiqueta borrosa del condimento y responde con voz natural dándote una receta de diez minutos ajustada a lo que de verdad tienes.

### Lo Que Acabas de Aprender

- **Multimodal significa multisensorial:** En vez de trabajar solo con texto, la IA multimodal procesa combinaciones de imágenes, sonido, video y palabras juntas.
- **Un mapa compartido vence al teléfono descompuesto:** Reunir todos los sentidos en un espacio común evita que los detalles visuales y vocales se pierdan al traducirse entre programas separados.
- **Las imágenes consumen más piezas que las palabras:** Una sola foto detallada se divide en cientos de cuadros visuales, por eso analizar imágenes o videos exige mucho más esfuerzo de cómputo que leer una frase corta.

:::quickcheck ¿Por qué una IA multimodal unificada supera a una cadena de programas separados?
Supón que una persona envía un mensaje de voz con tono frustrado mientras muestra la foto de una luz roja parpadeando en el enrutador Wi-Fi de su casa. ¿Por qué una sola IA multimodal nativa resuelve esto mejor que tres programas independientes conectados en fila (voz a texto, luego un etiquetador de imágenes y después un chat de texto)?
:::answer
Cuando se encadenan programas separados, cada paso recorta detalles vitales: el conversor de voz a texto borra la frustración del tono y un etiquetador básico quizá solo escriba la palabra "enrutador" sin indicar qué lucecita exacta está parpadeando en rojo. Una IA multimodal nativa examina las pistas de audio y los detalles visuales al mismo tiempo en un espacio común, lo que le permite responder con empatía e identificar de inmediato el indicador exacto del problema.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Los sistemas multimodales de primera generación operaban como **pipelines en cascada** frágiles: una red de Reconocimiento Automático del Habla (ASR) transcribía audio a texto, un detector de objetos extraía etiquetas de cajas delimitadoras, un modelo de lenguaje razonaba únicamente sobre texto y un sintetizador de voz (TTS) generaba la respuesta. El encadenamiento descarta prosodia, geometría espacial y microdetalles visuales en cada interfaz, multiplicando latencia y errores a lo largo de la cadena.

El paradigma moderno emergió en tres oleadas diferenciadas:
1. **Alineamiento Contrastivo de Codificadores Duales (2021–2023):** Radford et al. (2021) presentaron **CLIP**, alineando un Vision Transformer (ViT) y un Transformer textual mediante pérdida InfoNCE simétrica sobre 400 millones de pares imagen-texto. Esto estableció el reconocimiento visual *zero-shot* y proveyó columnas visuales reutilizables, perfeccionadas luego por **SigLIP** (Zhai et al., 2023) al eliminar la dependencia de la normalización global por lote.
2. **Conectores Modulares de Fusión Tardía (2022–2023):** Para dotar a LLMs congelados de razonamiento visual, **Flamingo** (Alayrac et al., 2022) insertó capas de atención cruzada con compuerta condicionadas en un *Perceiver Resampler*; **BLIP-2** (Li et al., 2023) tendió un puente ligero mediante un *Querying Transformer* (Q-Former); y **LLaVA** (Liu et al., 2023) probó que un simple MLP de dos capas proyectando parches ViT directamente al espacio de tokens del LLM logra seguimiento de instrucciones visuales competitivo.
3. **Fusión Temprana Nativa y Modelos Omnidireccionales (2024–presente):** Sistemas como **Chameleon** (Team et al., 2024), Gemini, GPT-4o y los modelos **Visión-Lenguaje-Acción (VLA)** (Brohan et al., 2023) unifican tokenizadores discretos o continuos de texto, imagen, audio y control motor dentro de una sola red autorregresiva (o híbrida autorregresiva-difusión) entrenada de extremo a extremo sobre secuencias intercaladas.

Formalmente, sea $\mathcal{M} = \{\text{text}, \text{img}, \text{aud}, \text{vid}, \text{act}\}$ un conjunto de modalidades sensoriales y motoras, cada una con un codificador/tokenizador $\mathcal{E}_m : \mathcal{X}_m \to \mathcal{S}_m$ que produce $N_m$ tokens discretos o embeddings continuos en $\mathbb{R}^d$. Dada una secuencia multimodal intercalada $X = (x^{(1)}, x^{(2)}, \dots, x^{(K)})$ con $x^{(k)} \in \mathcal{X}_{m_k}$, el modelado multimodal unificado optimiza parámetros $\theta$ maximizando ya sea la información mutua transmodal $I(\mathcal{E}_{m_1}(x^{(1)}); \mathcal{E}_{m_2}(x^{(2)}))$ (alineamiento) o la verosimilitud autorregresiva conjunta:

$$
\max_{\theta} \; \mathbb{E}_{X \sim \mathcal{D}_{\text{multi}}} \left[ \sum_{t=1}^{S} \log P_\theta\!\left(w_t \mid w_{<t}\right) \right], \qquad w_t \in \bigcup_{m \in \mathcal{M}} \mathcal{V}_m.
$$

---

## 2. Fundamentos Matemáticos y Formalismo

### Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $(I_i, T_i)$ | $\mathbb{R}^{C \times H \times W} \times \mathcal{V}_{\text{txt}}^{S_t}$ | Par imagen-descripción dentro de un minilote de tamaño $N$ |
| $f_I, f_T$ | $\mathcal{X}_I \to \mathbb{R}^d, \; \mathcal{X}_T \to \mathbb{R}^d$ | Redes codificadoras y proyectoras de imagen y texto |
| $u_i, v_i$ | $\mathbb{S}^{d-1} \subset \mathbb{R}^d$ | Embeddings de imagen y texto normalizados en $L_2$ ($\|u_i\|_2 = \|v_i\|_2 = 1$) |
| $\tau$ | $\mathbb{R}_{>0}$ | Temperatura entrenable de la softmax contrastiva |
| $s_{ij}$ | $\mathbb{R}$ | Similitud coseno escalada por temperatura $u_i^\top v_j / \tau$ |
| $H, W, P$ | $\mathbb{N}^3$ | Alto, ancho de imagen y lado del parche ViT |
| $N_p$ | $\mathbb{N}$ | Número de parches espaciales $N_p = (H/P)(W/P)$ |
| $\mathcal{E} = \{e_k\}_{k=1}^K$ | $\mathbb{R}^{K \times d_z}$ | Libro de códigos discreto VQ-VAE / RVQ de tamaño $K$ |
| $z_e(x), z_q(x)$ | $\mathbb{R}^{d_z}$ | Latente continuo del codificador y vector más cercano del libro |
| $S_{\text{vis}}, S_{\text{txt}}$ | $\mathbb{N}^2$ | Longitudes de secuencia de tokens visuales y textuales |
| $L, d$ | $\mathbb{N}^2$ | Profundidad del Transformer y dimensión oculta |

### 2.1 Alineamiento Contrastivo InfoNCE Simétrico (CLIP) y SigLIP

Dado un lote de $N$ pares imagen-texto emparejados $\{(I_i, T_i)\}_{i=1}^{N}$, los codificadores duales producen vectores unitarios $u_i = f_I(I_i) / \|f_I(I_i)\|_2$ y $v_j = f_T(T_j) / \|f_T(T_j)\|_2$, conformando la matriz de similitudes escaladas $S \in \mathbb{R}^{N \times N}$ con entradas $s_{ij} = (u_i^\top v_j) / \tau$.

> **Definición:** **Pérdida InfoNCE Simétrica (CLIP, Radford et al., 2021).** El objetivo de CLIP promedia las entropías cruzadas imagen-a-texto y texto-a-imagen sobre los $N$ pares positivos en la diagonal frente a los $N - 1$ negativos del lote:
> $$
> \mathcal{L}_{\text{CLIP}} = -\frac{1}{2N} \sum_{i=1}^{N} \left[ \log \frac{\exp(s_{ii})}{\sum_{j=1}^{N} \exp(s_{ij})} + \log \frac{\exp(s_{ii})}{\sum_{j=1}^{N} \exp(s_{ji})} \right].
> $$

> **Teorema:** **Cota Inferior de Información Mutua de InfoNCE (van den Oord et al., 2018; Poole et al., 2019).** Sea $(I, T) \sim p(I, T)$ un par positivo y $\{T_j\}_{j=2}^{N}$ sean $N - 1$ negativos independientes muestreados de la marginal $p(T)$. Para cualquier función crítica $g(I, T)$ que define $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g) = -\mathbb{E}\!\left[\log \frac{e^{g(I, T)}}{\sum_{j=1}^N e^{g(I, T_j)}}\right]$, la información mutua satisface:
> $$
> I(I; T) \ge \log N - \mathcal{L}_{\text{InfoNCE}}^{(N)}(g),
> $$
> alcanzándose asintóticamente la igualdad cuando $N \to \infty$ y la crítica óptima recupera la razón logarítmica de densidades $g^*(I, T) = \log \frac{p(T \mid I)}{p(T)} + c(I)$.

Debido a que $\log N$ acota superiormente la información mutua estimable, CLIP demanda tamaños de lote globales masivos ($N = 32{,}768$ a $65{,}536$), obligando a costosas sincronizaciones AllGather entre aceleradores. **SigLIP** (Zhai et al., 2023) sustituye la softmax acoplada al lote por pérdidas logísticas binarias independientes por pares usando etiquetas $z_{ij} = +1$ si $i = j$ y $z_{ij} = -1$ si $i \neq j$, junto a una escala entrenable $a > 0$ y sesgo negativo $b \in \mathbb{R}$:

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log \frac{1}{1 + \exp\!\left(-z_{ij}\!\left(a \, u_i^\top v_j + b\right)\right)}.
$$

Al eliminar el denominador global $\sum_j \exp(s_{ij})$, SigLIP habilita evaluación distribuida por bloques con bajo consumo de memoria y rendimiento superior tanto en lotes pequeños como masivos.

### 2.2 Fusión Transmodal: Conectores Tardíos frente a Tokenización Discreta Temprana

Una imagen $I \in \mathbb{R}^{C \times H \times W}$ dividida en parches no solapados de $P \times P$ genera $N_p = \frac{H W}{P^2}$ vectores $X_p \in \mathbb{R}^{N_p \times (P^2 C)}$. Dos paradigmas arquitectónicos principales integran estas señales en decodificadores lingüísticos:

1. **Proyección Continua de Fusión Tardía (LLaVA / Resampler):** Un ViT preentrenado transforma los parches en estados visuales $H_v = \operatorname{ViT}(I) \in \mathbb{R}^{N_p \times d_v}$. Para comprimir la secuencia, un **Fusor Espacial Pixel-Shuffle $2\times 2$** concatena vecindarios $2\times 2$ en forma $\frac{N_p}{4} \times 4 d_v$ y los proyecta mediante un MLP $W_2 \sigma(W_1 \cdot)$ hacia la dimensión $d$ del LLM:
   $$
   E_{\text{vis}} = W_2 \, \operatorname{GELU}\!\left(W_1 \, \operatorname{Merge}_{2\times 2}(H_v)\right) \in \mathbb{R}^{(N_p/4) \times d}.
   $$
   Alternativamente, **Q-Former / Perceiver Resampler** comprime $N_p$ estados visuales en un conjunto fijo de $N_q \ll N_p$ consultas aprendidas $Q \in \mathbb{R}^{N_q \times d}$ vía atención cruzada $\operatorname{softmax}\!\left(\frac{Q K_v^\top}{\sqrt{d_k}}\right) V_v$. Aunque preserva el lenguaje preentrenado, la fusión tardía no genera imágenes ni audio nativamente sin decodificadores externos.

2. **Tokenización Discreta de Fusión Temprana Nativa (VQ-VAE / RVQ):** Para generar cualquier modalidad autorregresivamente, los latentes continuos $z_e(x) \in \mathbb{R}^{d_z}$ se cuantizan sobre un libro de códigos $\mathcal{E} = \{e_1, \dots, e_K\}$ por vecino más cercano:
   $$
   q(x) = \arg\min_{k \in \{1, \dots, K\}} \|z_e(x) - e_k\|_2^2, \qquad z_q(x) = e_{q(x)}.
   $$
   Dado que $\arg\min$ posee gradiente nulo casi en todas partes, el entrenamiento aplica el **Estimador Directo (*Straight-Through Estimator*)** $\hat{z}_q = z_e + \operatorname{sg}(z_q - z_e)$ minimizando el objetivo VQ-VAE:
   $$
   \mathcal{L}_{\text{VQ}} = \|x - \mathcal{D}(\hat{z}_q)\|_2^2 + \|\operatorname{sg}(z_e) - e_{q(x)}\|_2^2 + \beta \|z_e - \operatorname{sg}(e_{q(x)})\|_2^2.
   $$
   En audio de alta fidelidad (EnCodec, SoundStream, Moshi), la **Cuantización Vectorial Residual (RVQ)** encadena $Q$ libros de códigos ($Q \in [8, 32]$), donde el libro $c$ cuantiza el residuo $r^{(c)} = r^{(c-1)} - e_{q_c}$ a $12.5\text{--}75\text{ Hz}$, resultando en una tasa acústica de $f_s \cdot Q \cdot \log_2 K$ bits/segundo.

3. **Híbrido Temprano Autorregresivo + Difusión/Flujo (Transfusion):** Para evitar artefactos de discretización en imágenes, los modelos híbridos optimizan entropía cruzada discreta sobre tokens de texto y emparejamiento de flujo (*flow matching*) o difusión continua sobre parches de imagen dentro de los mismos pesos del Transformer, usando máscaras causales en texto y bidireccionales dentro de cada imagen:
   $$
   \mathcal{L}_{\text{híbrido}} = \mathcal{L}_{\text{LM}}(w_{\text{text}}) + \lambda_{\text{diff}} \, \mathbb{E}_{t, \epsilon}\!\left[\left\| v_\theta\!\left(x_t, t, c_{\text{ctx}}\right) - (\epsilon - x_0) \right\|_2^2\right].
   $$

### 2.3 El Fenómeno de la Brecha de Modalidad (*Modality Gap*)

Liang et al. (2022) demostraron que, incluso tras la convergencia de CLIP, los embeddings de imagen $\{u_i\}$ y texto $\{v_j\}$ permanecen linealmente separables sobre la hiperesfera unitaria $\mathbb{S}^{d-1}$, ocupando dos conos estrechos y disjuntos separados por una distancia euclidiana media $\Delta_{\text{gap}} = \|\bar{u} - \bar{v}\|_2 \approx 0.8\text{--}1.0$. Este *efecto cono* nace de la geometría de inicialización de redes profundas y es preservado por InfoNCE, que solo depende de márgenes relativos de productos punto y no de alinear los centroides absolutos.

### 2.4 Complejidad Asintótica Exacta

Considere un Transformer multimodal de $L$ capas y dimensión $d$ procesando $S_{\text{txt}}$ tokens textuales y $F$ fotogramas de video de resolución $H \times W$ con parche $P$ y factor de fusión espacial $m^2$ (p. ej., $m = 2$):
- **Conteo de Tokens Visuales:** $S_{\text{vis}} = F \cdot \frac{H W}{m^2 P^2}$. Un video de 60 segundos a 2 fps ($F = 120$) en $448 \times 448$ con $P = 14, m = 2$ genera $S_{\text{vis}} = 120 \times \frac{1{,}024}{4} = 30{,}720$ tokens.
- **Complejidad de Prefill en Autoatención:** $O\!\left(L (S_{\text{txt}} + S_{\text{vis}})^2 d + L (S_{\text{txt}} + S_{\text{vis}}) d^2\right)$. Los tokens visuales dominan rápidamente el término cuadrático y la memoria de caché KV $O(L (S_{\text{txt}} + S_{\text{vis}}) d_{\text{kv}})$.
- **Multiplicación Matricial Contrastiva:** Calcular $S = U V^\top / \tau$ para lote global $N$ cuesta $O(N^2 d)$ FLOPs y $O(N^2)$ memoria para la matriz de logits, volviéndose prohibitivo más allá de $N > 65{,}536$ sin particionado por bloques estilo SigLIP.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los sistemas multimodales en producción resuelven tres retos críticos de ingeniería: (1) **Teselado Dinámico de Relación de Aspecto (AnyRes / NaViT)** para que documentos OCR y capturas panorámicas no sufran deformación; (2) **QK-Norm y Regularización z-Loss** para impedir explosiones de norma al entrenar modelos de fusión temprana sobre distribuciones de entropía heterogéneas (Chameleon, Team et al., 2024); y (3) **Desacoplamiento del Codificador Visual y Caché Multimodal**, ejecutando el ViT de manera asíncrona respecto a la decodificación textual.

A continuación se presenta una implementación de referencia en PyTorch que integra las pérdidas CLIP InfoNCE y SigLIP junto a un proyector visual con compresión Pixel-Shuffle $2\times 2$ y formas tensoriales explícitas.

```python
from __future__ import annotations
import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveAlignmentLoss(nn.Module):
    """
    Implementa tanto la pérdida CLIP InfoNCE simétrica como SigLIP sigmoidea por pares,
    con log-temperatura entrenable acotada para estabilidad numérica.
    """

    def __init__(self, init_temp: float = 0.07, max_logit_scale: float = 100.0) -> None:
        super().__init__()
        # Almacenar log(1 / tau), acotado <= ln(100) según Radford et al. (2021)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))
        self.max_log_scale = math.log(max_logit_scale)
        # Sesgo negativo entrenable en SigLIP para compensar el desbalance N*(N-1)
        self.siglip_bias = nn.Parameter(torch.tensor(-10.0))

    def clip_loss(
        self,
        image_emb: torch.Tensor,  # Forma: (N, D)
        text_emb: torch.Tensor,   # Forma: (N, D)
    ) -> torch.Tensor:
        u = F.normalize(image_emb, p=2, dim=-1)                           # (N, D)
        v = F.normalize(text_emb, p=2, dim=-1)                            # (N, D)

        scale = self.logit_scale.clamp(max=self.max_log_scale).exp()      # Escalar
        logits = scale * (u @ v.T)                                        # (N, N)
        targets = torch.arange(logits.shape[0], device=logits.device)     # (N,)

        loss_i2t = F.cross_entropy(logits, targets)
        loss_t2i = F.cross_entropy(logits.T, targets)
        return 0.5 * (loss_i2t + loss_t2i)

    def siglip_loss(
        self,
        image_emb: torch.Tensor,  # Forma: (N, D)
        text_emb: torch.Tensor,   # Forma: (N, D)
    ) -> torch.Tensor:
        N = image_emb.shape[0]
        u = F.normalize(image_emb, p=2, dim=-1)                           # (N, D)
        v = F.normalize(text_emb, p=2, dim=-1)                            # (N, D)

        scale = self.logit_scale.clamp(max=self.max_log_scale).exp()      # Escalar
        logits = scale * (u @ v.T) + self.siglip_bias                     # (N, N)

        # z_ij = +1 en la diagonal, -1 fuera de la diagonal
        labels = 2.0 * torch.eye(N, device=logits.device) - 1.0           # (N, N)
        loss_matrix = -F.logsigmoid(labels * logits)                      # (N, N)
        return loss_matrix.sum() / float(N)


class PixelShuffleVisionProjector(nn.Module):
    """
    Comprime una malla 2D de embeddings ViT por un factor m x m (2x2 = 4x menos tokens)
    mediante concatenación espacial en canales y proyección MLP al espacio del LLM.
    """

    def __init__(self, d_vis: int, d_llm: int, merge_factor: int = 2) -> None:
        super().__init__()
        self.m = merge_factor
        in_dim = d_vis * (merge_factor ** 2)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_llm, bias=True),
            nn.GELU(),
            nn.Linear(d_llm, d_llm, bias=True),
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,  # Forma: (B, H_p * W_p, d_vis)
        grid_hw: Tuple[int, int],    # (H_p, W_p), divisibles por merge_factor
    ) -> torch.Tensor:
        """
        Retorna tokens visuales comprimidos de forma: (B, (H_p/m)*(W_p/m), d_llm)
        """
        B, N_p, d_vis = patch_tokens.shape
        H_p, W_p = grid_hw
        assert H_p * W_p == N_p, "El conteo de tokens debe coincidir con H_p * W_p."
        assert H_p % self.m == 0 and W_p % self.m == 0, "Las dimensiones deben dividir por merge_factor."

        x = patch_tokens.view(B, H_p, W_p, d_vis)                         # (B, H_p, W_p, d_vis)
        x = x.view(B, H_p // self.m, self.m, W_p // self.m, self.m, d_vis)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()                      # (B, H_p/m, W_p/m, m, m, d_vis)
        x = x.view(B, (H_p // self.m) * (W_p // self.m), self.m * self.m * d_vis)
        return self.mlp(x)                                                # (B, N_p / m^2, d_llm)
```

### Consideraciones de Ingeniería en Producción

- **Estabilidad de Optimización en Fusión Temprana:** En Chameleon (Team et al., 2024), los Transformers Pre-Norm estándar divergían a partir de 7B parámetros debido a la competencia entre tokens visuales y textuales en el flujo residual. Los modelos de fusión temprana en producción incorporan **QK-Norm** (normalización de capa aplicada a las proyecciones $Q$ y $K$ en cada cabeza) y penalización auxiliar **z-loss** $\lambda_z (\log \sum_v e^{\ell_v})^2$ para anclar la escala de los logits.
- **Relación de Aspecto Nativa y Empaquetado de Secuencias:** Redimensionar imágenes a $224 \times 224$ destruye la legibilidad de documentos y capturas de interfaz. Los codificadores modernos (Qwen2-VL, NaViT) aplican **Embeddings Posicionales Rotatorios 2D (2D-RoPE)** sobre secuencias de parches de resolución variable sin distorsión.
- **Audio Full-Duplex en Tiempo Real:** Los modelos de voz nativa intercalan tokens semánticos gruesos (libro 1) por delante de tokens acústicos residuales (libros 2–8) con un **patrón de retardo escalonado** (Copet et al., 2023), logrando latencias de turno conversacional $< 300\text{ ms}$ e interrupciones naturales.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

### Comparación Arquitectónica de Paradigmas Multimodales

| Clase de Arquitectura | Etapa de Fusión | Generación Transmodal Nativa | Eficiencia de Tokens Visuales | Fidelidad de Alineamiento | Estabilidad de Entrenamiento | Nicho Principal en Producción |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Codificador Dual (CLIP / SigLIP) | Tardía (producto punto) | No (solo recuperación) | N/A (vector único) | Semántica global gruesa | Alta | Búsqueda *zero-shot*, columna visual de VLM |
| VLM con Conector (LLaVA / Qwen-VL) | Entrada media (MLP/merge) | Solo texto | Moderada ($64\text{--}1{,}024$ tok/img) | Fuerte OCR y QA visual | Alta (congelado/por fases) | IA documental, agentes GUI, descripción |
| Resampler / Cross-Attn (Flamingo / BLIP-2) | Capas de atención cruzada | Solo texto | Alta ($32\text{--}64$ consultas fijas) | Puede perder OCR fino | Alta | QA de video y múltiples imágenes a escala |
| Fusión Temprana Discreta (Chameleon) | Capa 1 (vocab. unificado) | Sí (texto + imagen) | Baja ($1{,}024$ tok VQ/img) | Razonamiento + generación | Frágil (exige QK-Norm) | Generación intercalada texto-imagen |
| Fusión Temprana Híbrida (Transfusion / Omni) | Capa 1 (AR + Difusión) | Sí (alta fidelidad) | Adaptativa | Frontera en todas las tareas | Compleja (multipérdida) | Asistentes nativos de voz y video en vivo |
| Visión-Lenguaje-Acción (RT-2 / OpenVLA) | Unificada c/ bins motores | Texto + acciones 7-DoF | Alta (control en tiempo real) | Control físico anclado | Moderada (escasez datos) | Manipulación robótica generalista |

> **Modo de fallo:** **Alucinación de Objetos y Dominancia del Prior Lingüístico.** Evaluados en benchmarks como POPE y HallusionBench, los LLMs multimodales afirman con frecuencia la presencia de objetos que suelen coocurrir en texto pero faltan en la imagen (p. ej., declarar un teclado al ver un monitor). Al estar $P(y \mid I, x)$ dominado por fuertes priors lingüísticos entrenados sobre billones de tokens textuales, una atención visual débil lleva al decodificador a alucinar por expectativa estadística.

> **Modo de fallo:** **Ceguera Composicional en Codificadores Contrastivos.** Benchmarks como Winoground y ARO (Yuksekgonul et al., 2023) muestran que los codificadores duales tipo CLIP se comportan a menudo como "bolsas de conceptos", fallando al distinguir *"el caballo come la hierba"* de *"la hierba come el caballo"* o al asignar atributos de color a objetos distintos. Al carecer los pies de foto web de negativos composicionales duros, la pérdida contrastiva premia la detección aislada sobre la sintaxis relacional.

> **Modo de fallo:** **Explosión de Tokens Visuales en Video Largo.** Codificar 10 minutos de video a 1 fps y $512$ tokens/fotograma produce $307{,}200$ tokens, saturando la caché KV en HBM y diluyendo los pesos de atención. En producción se requiere muestreo adaptativo de fotogramas clave, agrupación temporal jerárquica o compresión recurrente de estado.

### Fronteras Abiertas de Investigación

1. **Fundaciones Unificadas Autorregresivo-Difusión:** Entrenar conjuntamente predicción discreta del siguiente token y emparejamiento de flujo continuo dentro de un mismo Transformer (Transfusion, Show-o) para aunar razonamiento simbólico y síntesis visual fotorrealista.
2. **Modelos Espaciales y de Mundo 3D:** Avanzar desde parches 2D hacia representaciones de escena 3D condicionadas por pose de cámara y simuladores físicos predictivos.
3. **Políticas VLA Encarnadas de Lazo Cerrado:** Escalar políticas visuomotoras de alta frecuencia ($20\text{--}50\text{ Hz}$) con fragmentación de acciones capaces de transferirse *zero-shot* entre morfologías robóticas distintas.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Explosión de Tokens Visuales en Video y Compresión Pixel-Shuffle
Un LLM multimodal procesa un video instructivo de 30 segundos muestreado a $2$ fotogramas por segundo ($F = 60$ fotogramas) con resolución $448 \times 448$ usando un Vision Transformer con tamaño de parche $P = 14$.
1. Calcule el número crudo de tokens visuales $S_{\text{vis}}^{\text{crudo}}$ antes de la compresión espacial.
2. Calcule el conteo comprimido $S_{\text{vis}}^{\text{fusionado}}$ tras aplicar un fusor espacial Pixel-Shuffle $2 \times 2$ ($m = 2$).
3. Dado que los FLOPs de autoatención en prefill escalan cuadráticamente con $S^2$, calcule el factor exacto de reducción en el cómputo de la matriz de atención ($Q K^\top$ y $A V$) logrado por el fusor $2 \times 2$ (ignorando tokens textuales).
:::solution
1. Para cada fotograma de $448 \times 448$ con $P = 14$:
$$
H_p = W_p = \frac{448}{14} = 32 \implies N_p = 32 \times 32 = 1{,}024 \text{ parches/fotograma.}
$$
A lo largo de $F = 60$ fotogramas:
$$
S_{\text{vis}}^{\text{crudo}} = 60 \times 1{,}024 = 61{,}440 \text{ tokens visuales.}
$$
2. Aplicar fusión espacial $2 \times 2$ ($m^2 = 4$) reduce los tokens por fotograma a $N_p / 4 = 256$:
$$
S_{\text{vis}}^{\text{fusionado}} = 60 \times 256 = 15{,}360 \text{ tokens visuales.}
$$
3. Como el cómputo de puntajes de autoatención escala como $O(S^2)$:
$$
\text{Factor de Reducción} = \frac{\left(S_{\text{vis}}^{\text{crudo}}\right)^2}{\left(S_{\text{vis}}^{\text{fusionado}}\right)^2} = \left(\frac{61{,}440}{15{,}360}\right)^2 = 4^2 = 16\times.
$$
Una simple compresión espacial $2\times 2$ recorta la memoria de caché KV en $4\times$ y reduce los FLOPs cuadráticos de atención en $16\times$, razón por la cual prácticamente todos los VLM de producción fusionan parches antes del LLM.
:::

:::exercise Crítica Óptima de InfoNCE y Cota de Información Mutua
Considere un lote InfoNCE con un par positivo $(I, T_1) \sim p(I, T)$ y $N - 1$ descripciones negativas independientes $T_2, \dots, T_N \stackrel{\text{i.i.d.}}{\sim} p(T)$. Suponga que la función de puntuación alcanza su forma óptima de Bayes $g^*(I, T) = \log \frac{p(T \mid I)}{p(T)}$.
1. Sustituya $g^*$ en la pérdida $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*)$ y simplifique el cociente dentro del logaritmo.
2. Usando la aproximación $\frac{1}{N-1}\sum_{j=2}^{N} \frac{p(T_j \mid I)}{p(T_j)} \approx \mathbb{E}_{T' \sim p(T)}\!\left[\frac{p(T' \mid I)}{p(T')}\right] = 1$ para $N$ grande, muestre que $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) \approx \log N - I(I; T)$.
:::solution
1. Sea $r(I, T) = \frac{p(T \mid I)}{p(T)} = \exp(g^*(I, T))$. Sustituyendo en el objetivo InfoNCE:
$$
\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) = -\mathbb{E}\!\left[\log \frac{r(I, T_1)}{r(I, T_1) + \sum_{j=2}^{N} r(I, T_j)}\right] = \mathbb{E}\!\left[\log\!\left(1 + \frac{1}{r(I, T_1)} \sum_{j=2}^{N} r(I, T_j)\right)\right].
$$
2. Para cada negativo $T_j \sim p(T)$ se cumple:
$$
\mathbb{E}_{T_j \sim p(T)}\!\left[r(I, T_j)\right] = \int p(T_j) \frac{p(T_j \mid I)}{p(T_j)} \, dT_j = \int p(T_j \mid I) \, dT_j = 1.
$$
Por la Ley de los Grandes Números, para $N$ grande $\sum_{j=2}^{N} r(I, T_j) \approx N - 1$. Eliminando el término $+1$ dentro del logaritmo (lo cual acota inferiormente la pérdida):
$$
\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) \ge \mathbb{E}_{(I, T_1) \sim p(I, T)}\!\left[\log\!\left(\frac{N - 1}{r(I, T_1)}\right)\right] = \log(N - 1) - \mathbb{E}_{p(I, T)}\!\left[\log \frac{p(T \mid I)}{p(T)}\right].
$$
Reconociendo el segundo término como la información mutua exacta $I(I; T) = \mathbb{E}_{p(I, T)}\!\left[\log \frac{p(I, T)}{p(I)p(T)}\right]$, resulta $\mathcal{L}_{\text{InfoNCE}}^{(N)}(g^*) \approx \log N - I(I; T)$, probando que $I(I; T) \ge \log N - \mathcal{L}_{\text{InfoNCE}}^{(N)}$ (y evidenciando por qué un $N$ pequeño limita la información mutua representable a $\log N$ nats).
:::

:::exercise Estabilidad del Acotamiento de Temperatura en CLIP
En CLIP, la pérdida imagen-a-texto para el ancla $i$ es $\ell_i = -\log p_{ii}$ donde $p_{ij} = \frac{\exp((u_i^\top v_j)/\tau)}{\sum_k \exp((u_i^\top v_k)/\tau)}$.
1. Derive el gradiente $\frac{\partial \ell_i}{\partial c_{ij}}$ respecto a la similitud coseno cruda $c_{ij} = u_i^\top v_j$ tanto para $j = i$ como para $j \neq i$.
2. Explique matemáticamente por qué Radford et al. (2021) acotan la temperatura inversa entrenable a $1 / \tau \le 100$ (es decir, $\tau \ge 0.01$).
:::solution
1. Escribiendo $s_{ij} = c_{ij} / \tau$, tenemos $\ell_i = -s_{ii} + \log \sum_{k=1}^{N} \exp(s_{ik})$. Diferenciando respecto a $s_{ij}$ se obtiene $\frac{\partial \ell_i}{\partial s_{ij}} = p_{ij} - \delta_{ij}$, con $\delta_{ij} = 1$ si $j = i$ y $0$ en otro caso. Aplicando la regla de la cadena $\frac{\partial s_{ij}}{\partial c_{ij}} = \frac{1}{\tau}$:
$$
\frac{\partial \ell_i}{\partial c_{ij}} = \begin{cases} -\dfrac{1 - p_{ii}}{\tau} & \text{si } j = i, \\[8pt] +\dfrac{p_{ij}}{\tau} & \text{si } j \neq i. \end{cases}
$$
2. Se observan dos mecanismos de fallo acoplados cuando $\tau \to 0^+$:
- **Explosión de Gradientes:** El factor $1/\tau$ diverge linealmente, amplificando la norma del gradiente en cualquier par mal etiquetado o ruidoso de la web (donde $1-p_{ii} \approx 1$) y desestabilizando el entrenamiento en FP16/BF16.
- **Colapso en el Negativo Más Duro:** La softmax concentra prácticamente todo el peso del gradiente en un único negativo extremo (frecuentemente un falso negativo en lotes web), ignorando negativos moderadamente difíciles y degradando la uniformidad de los embeddings en $\mathbb{S}^{d-1}$. Acotar $1/\tau \le 100$ limita simultáneamente la magnitud del gradiente y la agudeza de la softmax.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **van den Oord, A., Li, Y., & Vinyals, O. (2018).** *Representation Learning with Contrastive Predictive Coding.* arXiv preprint, [arXiv:1807.03748](https://arxiv.org/abs/1807.03748). Introduce la pérdida contrastiva InfoNCE y demuestra que minimizarla maximiza una cota inferior de la información mutua entre representaciones emparejadas. Constituye la base matemática del preentrenamiento contrastivo visión-lenguaje moderno.
2. **Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* International Conference on Learning Representations (ICLR), [arXiv:2010.11929](https://arxiv.org/abs/2010.11929). Establece el Vision Transformer (ViT) al tokenizar imágenes en proyecciones lineales de parches procesados por bloques estándar de autoatención. Proporciona el codificador visual subyacente a casi todos los modelos visión-lenguaje contemporáneos.
3. **Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021).** *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR 139, 8748–8763, [arXiv:2103.00020](https://arxiv.org/abs/2103.00020). Entrena codificadores duales de imagen y texto con pérdida InfoNCE simétrica sobre 400 millones de pares imagen-texto, habilitando clasificación y recuperación visual *zero-shot*. Lectura fundamental sobre espacios semánticos compartidos y escalamiento contrastivo.
4. **Liang, W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. (2022).** *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.* Advances in Neural Information Processing Systems (NeurIPS), 35, 17612–17625. Revela que los *embeddings* de imagen y texto en modelos contrastivos ocupan conos separados en la hiperesfera debido a la geometría de inicialización y a la baja temperatura de *softmax*. Análisis geométrico crucial que explica por qué las similitudes cruzadas requieren calibración.
5. **Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023).** *Sigmoid Loss for Language Image Pre-Training (SigLIP).* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 11975–11986. Sustituye la normalización *softmax* global del lote por clasificación binaria sigmoidea por pares imagen-texto, desacoplando el cálculo de la pérdida de sincronizaciones *all-gather* masivas. Receta de preentrenamiento estándar en codificadores visuales modernos de alta resolución.

### Arquitecturas Modernas, Sistemas Clínicos y Físicos

6. **Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., et al. (2022).** *Flamingo: A Visual Language Model for Few-Shot Learning.* Advances in Neural Information Processing Systems (NeurIPS), 35, 23716–23736. Introduce el *Perceiver Resampler* y capas de atención cruzada con compuertas para inyectar secuencias arbitrarias de imágenes y videos intercalados en un LLM congelado. Pionero en el aprendizaje en contexto multimodal *few-shot* sin reentrenar el modelo de lenguaje.
7. **Li, J., Li, D., Savarese, S., & Hoi, S. (2023).** *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models.* Proceedings of the 40th International Conference on Machine Learning (ICML), PMLR 202, 19730–19742. Propone el ligero *Querying Transformer* (Q-Former) entrenado en dos etapas para conectar codificadores visuales congelados y LLMs congelados mediante un presupuesto fijo de consultas visuales aprendidas. Demuestra alineación multimodal eficiente en cómputo.
8. **Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023).** *Visual Instruction Tuning (LLaVA).* Advances in Neural Information Processing Systems (NeurIPS), 36, 34892–34916. Muestra que una proyección lineal o MLP simple que conecta un ViT de CLIP con un LLM ajustado por instrucciones, junto con datos sintéticos de seguimiento visual, logra un razonamiento multimodal abierto robusto. Plano de referencia para arquitecturas VLM de fusión tardía.
9. **Brohan, A., Brown, N., Carbajal, J., Chebotar, Y., Chen, X., Choromanski, K., et al. (2023).** *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control.* Conference on Robot Learning (CoRL), PMLR 229, 2165–2183. Coajusta grandes modelos visión-lenguaje sobre datos web de VQA y tokens discretizados de acciones robóticas, logrando razonamiento semántico emergente en manipulación física. Puente decisivo entre los *transformers* multimodales y el control corporeizado.
10. **Chameleon Team (2024).** *Chameleon: Mixed-Modal Early-Fusion Foundation Models.* Meta FAIR Technical Report. Entrena un único *transformer* autorregresivo de fusión temprana sobre vocabularios discretos unificados de imagen y texto usando *QK-Norm* y estabilización arquitectónica. Demuestra comprensión y generación nativa intercalada de texto e imagen sin codificadores modales separados.

### Libros de Texto, Revisiones y Estándares

11. **Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019).** *Multimodal Machine Learning: A Survey and Taxonomy.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 41(2), 423–443. Organiza el aprendizaje multimodal en cinco desafíos técnicos centrales —representación, traducción, alineación, fusión y coaprendizaje—, estableciendo un vocabulario conceptual duradero. Revisión clásica que enmarca las decisiones de diseño de los VLMs modernos.
12. **Yue, X., Ni, Y., Zhang, K., Zheng, T., Liu, R., Zhang, G., et al. (2024).** *MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 9556–9567. Evalúa modelos multimodales en 11,500 preguntas de nivel universitario distribuidas en 30 disciplinas y formatos visuales heterogéneos (diagramas, partituras, radiografías, estructuras químicas). Estándar de evaluación para medir razonamiento experto más allá de la descripción superficial.
13. **Prince, S. J. D. (2023).** *Understanding Deep Learning.* MIT Press, Cambridge, MA. Libro de texto moderno y riguroso que cubre *transformers*, mecanismos de atención, arquitecturas visuales, modelos de variables latentes y generación con derivaciones geométricas claras. Proporciona una base unificada sólida para el estudio de posgrado de sistemas neuronales multimodales.
