# Visión Computacional: De Redes Convolucionales a Vision Transformers y Detección en Tiempo Real

Cuando miras la fotografía de un perro corriendo por un parque, tu cerebro reconoce al instante al animal, la pelota y el césped en menos de un parpadeo; para una computadora, sin embargo, esa misma foto no es más que una enorme planilla con millones de números que indican el brillo de cada puntito de color. La **Visión Computacional** es la disciplina que enseña a las máquinas a transformar esas cuadrículas numéricas en comprensión real del mundo visual: identificar objetos, ubicar dónde están y distinguir cada contorno en tiempo real. Partiendo de una intuición cotidiana y avanzando de forma gradual hacia el rigor de posgrado, este módulo formaliza la percepción visual como un problema inverso de inferencia en alta dimensión: recuperar representaciones semánticas, geométricas y físicas estructuradas a partir de matrices brutas de intensidad fotónica capturadas por sensores ópticos. Dado que las imágenes naturales residen en variedades de baja dimensión inmersas en espacios de píxeles de millones de dimensiones pero exhiben variaciones severas de iluminación, pose, escala y oclusión, los sesgos inductivos arquitectónicos determinan tanto la eficiencia muestral como el techo asintótico de desempeño. Durante la última década, el campo evolucionó de descriptores locales diseñados manualmente a Redes Neuronales Convolucionales (CNNs) jerárquicamente equivariantes, *Vision Transformers* (ViTs) con atención global, detectores de una sola etapa sin anclas (YOLO), transformadores de predicción de conjuntos (DETR) y modelos fundacionales de segmentación interactiva (SAM).

> **Idea clave:** El eje arquitectónico central de la visión computacional moderna es el compromiso entre el **sesgo inductivo geométrico incorporado** (localidad espacial y equivariancia traslacional en convoluciones, óptimas en regímenes de datos pequeños o medios) y el **enrutamiento global dependiente del contenido** (autoatención sobre parches de imagen, que escala de forma superior con grandes volúmenes de preentrenamiento y alineamiento multimodal).

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina que un amigo te entrega un gigantesco cuaderno de pintar por números con millones de casillas diminutas, cada una marcada solo con un código de color, y te pide que adivines qué aparece en la imagen sin alejarte de la página. Si miras casilla por casilla, todo parece un caos sin sentido. Pero en cuanto das un paso atrás, tu vista agrupa los puntos cercanos en bordes oscuros y claros, esos bordes forman orejas triangulares y un hocico, y de pronto ves con total claridad un perro jugando en el jardín.

Eso es exactamente lo que la **Visión Computacional** logra para las computadoras. Para una cámara digital, una fotografía no contiene "personas", "semáforos" ni "bicicletas": contiene únicamente una cuadrícula ordenada de puntitos llamados **píxeles**, donde cada píxel guarda cuánta luz roja, verde y azul llegó al sensor. El reto de la visión computacional es construir sistemas capaces de dar ese "paso atrás" de manera automática, pasando de puntitos aislados a formas, objetos y escenas completas, incluso cuando cambia la luz, el ángulo de la cámara o parte del objeto queda tapada.

### Cómo Funciona en 3 Pasos Simples

1. **Leer la cuadrícula de píxeles:** La cámara convierte la escena en una tabla gigante de intensidades de color y brillo. Cada pequeño bloque de vecinos guarda pistas locales sobre contrastes, líneas y texturas.
2. **Construir comprensión de lo simple a lo complejo:** Los modelos clásicos de visión deslizan pequeñas lupas llamadas filtros por toda la imagen: las primeras etapas detectan bordes y esquinas, las intermedias reconocen partes como ruedas o ventanas, y las finales reconocen un automóvil completo. Los modelos más recientes también pueden dividir la foto en pequeños mosaicos cuadrados y comparar todos los mosaicos entre sí al mismo tiempo para captar el contexto global de la escena.
3. **Responder qué hay y dónde está:** Según la tarea, el sistema elige una respuesta distinta: asignar una etiqueta general a toda la foto (clasificación), dibujar recuadros alrededor de cada objeto y nombrarlo (detección), o colorear con precisión cada píxel que pertenece a un objeto específico (segmentación).

### Ejemplo de la Vida Real

Piensa en la cámara de tu teléfono inteligente cuando tomas una foto en modo retrato. En una fracción de segundo, el sistema de visión computacional examina la cuadrícula de píxeles, localiza el rostro y la silueta de la persona —incluso con mechones de cabello o luz de atardecer—, separa con precisión cada píxel que pertenece al sujeto frente a los del fondo y aplica un desenfoque suave solo detrás de ella. La misma familia de técnicas permite a los automóviles con asistencia a la conducción detectar peatones y carriles en tiempo real, a los médicos localizar tumores diminutos en radiografías y a los lectores automáticos escanear documentos o códigos desde cualquier ángulo.

### Lo Que Acabas de Aprender

- **Las computadoras ven números, no objetos:** Toda imagen digital es una cuadrícula de píxeles de color; la visión computacional traduce esos números en significado visual.
- **Reconocer es una jerarquía de pistas:** Los sistemas combinan detalles locales (bordes y texturas) y relaciones globales entre regiones para identificar objetos aunque cambie la luz o la posición.
- **Tres niveles de comprensión visual:** Clasificar dice *qué* aparece en la foto, detectar señala *dónde* está cada objeto con una caja, y segmentar traza su contorno exacto píxel por píxel.

:::quickcheck Distinguir Entre Clasificación, Detección y Segmentación
Un sistema de asistencia en carretera analiza el video de la cámara frontal de un vehículo. Necesita saber exactamente cuántos ciclistas hay en la calle, dónde está ubicado cada uno y qué área exacta de la calzada está libre para avanzar con seguridad. ¿Bastaría con usar un modelo de simple clasificación de imágenes? ¿Por qué?
:::answer
No bastaría. Un modelo de **clasificación** solo produciría una etiqueta global para toda la imagen (por ejemplo, "hay un ciclista"), sin decir cuántos hay ni en qué parte de la vía se encuentran. Para conducir con seguridad el sistema necesita **detección de objetos** (para ubicar a cada ciclista con su propia caja en tiempo real) y **segmentación** (para delimitar con precisión píxel por píxel la superficie transitable de la carretera).
:::

---

## 1. Contexto Histórico y Formulación del Problema

La visión computacional clásica se sustentaba en histogramas manuales de bordes y gradientes multiescala como SIFT (Lowe, 2004) y HOG (Dalal & Triggs, 2005) acoplados a máquinas de vectores de soporte lineales. Inspirados por el descubrimiento de Hubel y Wiesel (1959) de células simples y complejas selectivas a la orientación en la corteza visual de mamíferos, el Neocognitrón de Fukushima (1980) y LeNet-5 de LeCun et al. (1998) introdujeron filtros convolucionales con pesos compartidos entrenados de extremo a extremo mediante retropropagación.

El punto de inflexión del aprendizaje profundo llegó cuando Krizhevsky et al. (2012) entrenaron AlexNet en GPUs sobre el benchmark ImageNet (1,2 millones de imágenes etiquetadas en 1.000 clases), reduciendo el error top-5 en más de 10 puntos porcentuales. Las conexiones residuales de ResNet (He et al., 2016) resolvieron la degradación de optimización en redes ultraprofundas habilitando autopistas de gradiente sin obstáculos a través de cientos de capas. En paralelo, la detección de objetos migró de propuestas de regiones en múltiples etapas (familia R-CNN) a regresión densa en una pasada con YOLO (Redmon et al., 2016) y emparejamiento bipartito de conjuntos en DETR (Carion et al., 2020). Posteriormente, Dosovitskiy et al. (2021) demostraron que los *Vision Transformers* (ViTs) puros sobre parches de $16 \times 16$ superan a las CNNs cuando se preentrenan a escala, unificando la arquitectura visual con los grandes modelos de lenguaje e impulsando modelos fundacionales autosupervisados como DINOv2 y segmentación guiada por prompts como SAM (Kirillov et al., 2023).

Formalmente, dado un tensor de imagen de entrada $I \in \mathbb{R}^{C \times H \times W}$, las tareas canónicas de inferencia visual se especifican como:

1. **Clasificación de Imágenes:** Aprender $f_\theta: \mathbb{R}^{C \times H \times W} \to \Delta(\{1, \dots, K\})$ minimizando la entropía cruzada sobre probabilidades posteriores de clase.
2. **Detección de Objetos:** Predecir un conjunto de cardinalidad variable $\hat{\mathcal{Y}} = \{(\hat{\mathbf{b}}_m, \hat{c}_m, \hat{s}_m)\}_{m=1}^M$, donde $\hat{\mathbf{b}}_m = (x_c, y_c, w, h) \in [0, 1]^4$ parametriza una caja delimitadora alineada a los ejes, $\hat{c}_m$ es la categoría semántica y $\hat{s}_m \in [0, 1]$ es la puntuación de confianza.
3. **Segmentación Densa:** Generar un mapa de etiquetas por píxel $M \in \{1, \dots, K\}^{H \times W}$ (segmentación semántica) o un conjunto de máscaras binarias por instancia $\{M_m \in \{0, 1\}^{H \times W}\}_{m=1}^M$ (segmentación de instancias y panóptica).

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $I$ | $\mathbb{R}^{C_{\text{in}} \times H \times W}$ | Imagen de entrada o mapa de características espaciales |
| $K$ | $\mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$ | Banco de filtros convolucionales 2D |
| $s, p, d$ | $\mathbb{Z}_{\ge 0}$ | Paso (*stride*), relleno con ceros (*padding*) y dilatación |
| $H_{\text{out}}, W_{\text{out}}$ | $\mathbb{Z}_{>0}$ | Altura y anchura espacial de salida tras convolución |
| $P$ | $\mathbb{Z}_{>0}$ | Lado del parche cuadrado en ViT (p. ej., $P \in \{14, 16\}$) |
| $N$ | $\mathbb{Z}_{>0}$ | Número de tokens visuales de parche, $N = HW / P^2$ |
| $D$ | $\mathbb{Z}_{>0}$ | Dimensión de incrustación del flujo residual del Transformer |
| $\mathbf{E}, \mathbf{E}_{\text{pos}}$ | $\mathbb{R}^{(P^2 C) \times D},\, \mathbb{R}^{(N+1) \times D}$ | Matrices de proyección lineal de parches y codificación posicional |
| $B, B^*$ | $[0, W] \times [0, H]$ | Regiones de caja delimitadora predicha y verdadera |
| $\text{IoU}(B, B^*)$ | $[0, 1]$ | Razón geométrica de Intersección sobre Unión |

### Convolución Discreta 2D, Equivariancia y Campos Receptivos

> **Definición:** Dado un tensor de características $I \in \mathbb{R}^{C_{\text{in}} \times H \times W}$ y un tensor de filtros $K \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$ con paso $s$, relleno $p$ y dilatación $d$, la **correlación cruzada discreta 2D** (denominada convolución en bibliotecas de aprendizaje profundo) produce $Y = I * K \in \mathbb{R}^{C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$:
> $$
> Y[c_{\text{out}}, i, j] = b_{c_{\text{out}}} + \sum_{c=0}^{C_{\text{in}}-1} \sum_{u=0}^{k_h-1} \sum_{v=0}^{k_w-1} K[c_{\text{out}}, c, u, v] \, I\big[c,\; s\cdot i + d\cdot u - p,\; s\cdot j + d\cdot v - p\big]
> $$
> con dimensiones espaciales de salida exactas:
> $$
> H_{\text{out}} = \left\lfloor \frac{H + 2p - d(k_h - 1) - 1}{s} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W + 2p - d(k_w - 1) - 1}{s} \right\rfloor + 1
> $$

> **Teorema (Equivariancia Traslacional y Crecimiento del Campo Receptivo):** Sea $(T_{\Delta} I)[c, y, x] = I[c, y - \Delta_y, x - \Delta_x]$ el operador de traslación espacial por $\Delta = (\Delta_y, \Delta_x) \in \mathbb{Z}^2$ sobre una malla discreta ilimitada. Para paso unitario ($s = 1$), la convolución 2D es estrictamente equivariante a traslaciones:
> $$
> (T_{\Delta} I) * K = T_{\Delta}(I * K)
> $$
> Adicionalmente, apilar $L$ capas convolucionales con tamaños de filtro $k_l$ y pasos $s_l$ induce un campo receptivo teórico $r_L$ regido por la recurrencia exacta:
> $$
> r_l = r_{l-1} + (k_l - 1) \prod_{m=1}^{l-1} s_m, \qquad r_0 = 1
> $$

*Derivación.* Sustituyendo $(T_{\Delta} I)$ en la suma de convolución de paso unitario obtenemos:

$$
((T_{\Delta} I) * K)[c_{\text{out}}, i, j] = b_{c_{\text{out}}} + \sum_{c, u, v} K[c_{\text{out}}, c, u, v] \, I[c, (i - \Delta_y) + d u, (j - \Delta_x) + d v] = (I * K)[c_{\text{out}}, i - \Delta_y, j - \Delta_x]
$$

que coincide exactamente con $T_{\Delta}(I * K)$. Nótese que un paso $s > 1$ reduce la equivariancia completa al subretículo $s\mathbb{Z}^2$, mientras que el relleno finito con ceros introduce efectos de frontera que permiten a las CNNs profundas codificar posición absoluta implícita.

### Proyección de Parches y Autoatención en Vision Transformers (ViT)

Un *Vision Transformer* prescinde de filtros locales convolucionales en favor de interacciones globales por pares. Primero, una imagen $I \in \mathbb{R}^{C \times H \times W}$ se particiona en $N = HW / P^2$ parches disjuntos $\mathbf{x}_p^n \in \mathbb{R}^{P^2 C}$ para $n = 1, \dots, N$. Una proyección lineal $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$ (implementada equivalentemente como una convolución 2D de núcleo $P$ y paso $P$) proyecta cada parche al ancho $D$ del Transformer, antepone un token aprendible de clase $\mathbf{x}_{\text{cls}} \in \mathbb{R}^{1 \times D}$ e inyecta información posicional $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$:

$$
\mathbf{Z}_0 = \big[\, \mathbf{x}_{\text{cls}};\; \mathbf{x}_p^1 \mathbf{E};\; \mathbf{x}_p^2 \mathbf{E};\; \dots;\; \mathbf{x}_p^N \mathbf{E} \,\big] + \mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}
$$

Cada uno de los $L$ bloques Transformer Pre-Norm actualiza $\mathbf{Z}_{\ell-1}$ mediante Autoatención Multicabeza (MHSA) con $h$ cabezas ($d_h = D/h$) y un MLP puntual con activación GELU:

$$
\mathbf{Z}'_\ell = \mathbf{Z}_{\ell-1} + \operatorname{MHSA}\big(\operatorname{LN}(\mathbf{Z}_{\ell-1})\big), \qquad \mathbf{Z}_\ell = \mathbf{Z}'_\ell + \operatorname{MLP}\big(\operatorname{LN}(\mathbf{Z}'_\ell)\big)
$$

$$
\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_h}}\right)\mathbf{V}
$$

Al atender cada token directamente sobre los $N$ tokens restantes desde la capa $\ell = 1$, el ViT posee un campo receptivo global inmediato. Los ViTs contemporáneos reemplazan las incrustaciones posicionales 1D fijas por **Codificaciones Posicionales Rotatorias 2D (2D-RoPE)**, permitiendo extrapolar limpiamente a relaciones de aspecto y resoluciones arbitrarias durante la inferencia.

### Pérdidas de Detección de Objetos, Emparejamiento Bipartito y Métricas

Los detectores densos de objetos optimizan una pérdida compuesta que acopla geometría de cajas delimitadoras con clasificación bajo desequilibrio extremo de clases:

1. **Pérdida de Regresión Complete IoU (CIoU):** Las pérdidas estándar $\ell_1/\ell_2$ sobre coordenadas dependen de la escala y están desacopladas del solapamiento espacial. Dadas una caja predicha $B = (x_c, y_c, w, h)$ y una referencia $B^* = (x_c^*, y_c^*, w^*, h^*)$, definimos $\text{IoU}(B, B^*) = \frac{|B \cap B^*|}{|B \cup B^*|}$. CIoU extiende $1 - \text{IoU}$ con penalizaciones normalizadas por distancia entre centros y consistencia de relación de aspecto:

$$
\mathcal{L}_{\text{CIoU}}(B, B^*) = 1 - \text{IoU}(B, B^*) + \frac{\rho^2(\mathbf{c}, \mathbf{c}^*)}{c_{\text{diag}}^2} + \alpha v
$$

donde $\rho(\mathbf{c}, \mathbf{c}^*)$ es la distancia euclidiana entre centros, $c_{\text{diag}}$ es la diagonal de la menor caja envolvente que cubre $B \cup B^*$, $v = \frac{4}{\pi^2}\big(\arctan\frac{w^*}{h^*} - \arctan\frac{w}{h}\big)^2$ y $\alpha = \frac{v}{(1 - \text{IoU}) + v}$ (tratado como coeficiente de ponderación no diferenciado).

2. **Pérdida Focal (*Focal Loss*):** Los detectores de una etapa evalúan $10^4$–$10^5$ ubicaciones espaciales por imagen, casi todas de fondo. La Pérdida Focal atenúa los negativos fáciles mediante el factor modulador $(1 - p_t)^\gamma$ ($\gamma \ge 0$):

$$
\mathcal{L}_{\text{FL}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad p_t = \begin{cases} p & \text{si } y = 1 \\ 1 - p & \text{si } y = 0 \end{cases}
$$

3. **Emparejamiento Bipartito Húngaro (DETR):** Para suprimir anclas manuales y la Supresión No Máxima (NMS) voraz, DETR predice un conjunto fijo de $M$ ranuras y halla la permutación óptima $\hat{\sigma} \in \mathfrak{S}_M$ entre etiquetas verdaderas $y$ (rellenadas con $\varnothing$ "sin objeto") y predicciones $\hat{y}$ mediante el algoritmo húngaro en tiempo $O(M^3)$:

$$
\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_M} \sum_{i=1}^{M} \mathcal{L}_{\text{match}}\big(y_i, \hat{y}_{\sigma(i)}\big)
$$

4. **Precisión Media Promedio (mAP):** Para cada clase $c$ y umbral IoU $\tau$, las predicciones ordenadas por confianza trazan la curva Precisión $P(r)$ frente a Exhaustividad (*Recall*) $r \in [0, 1]$. La Precisión Promedio integra la envolvente monótona interpolada $\text{AP}_c(\tau) = \int_0^1 \max_{r' \ge r} P(r') \, dr$. La métrica estándar COCO promedia sobre todas las clases y 10 umbrales $\tau \in \{0.50, 0.55, \dots, 0.95\}$:

$$
\text{mAP}_{@[.50:.95]} = \frac{1}{10 \, |\mathcal{C}|} \sum_{c \in \mathcal{C}} \sum_{\tau \in \{0.50, \dots, 0.95\}} \text{AP}_c(\tau)
$$

### Complejidad Asintótica

* **Convolución 2D Estándar:** $O(H_{\text{out}} W_{\text{out}} C_{\text{in}} C_{\text{out}} k_h k_w)$ operaciones MAC (multiplicar-acumular) y $O(C_{\text{in}} C_{\text{out}} k_h k_w)$ parámetros. La **convolución separable en profundidad** (MobileNet/ConvNeXt) factoriza la mezcla espacial y por canal en $O(H_{\text{out}} W_{\text{out}} C_{\text{in}} (k_h k_w + C_{\text{out}}))$, reduciendo FLOPs por un factor $\frac{1}{C_{\text{out}}} + \frac{1}{k_h k_w}$.
* **Bloque Vision Transformer:** Las proyecciones y el MLP cuestan $O(N D^2)$, mientras la autoatención cuesta $O(N^2 D)$ con $N = HW / P^2$. Por ello, la atención global escala cuadráticamente con el área en píxeles, $O((HW)^2 D / P^4)$. Las arquitecturas jerárquicas por ventanas (Swin Transformer) restringen la atención a ventanas locales $W_s \times W_s$, restaurando escalado lineal $O(N W_s^2 D)$ respecto al número de píxeles.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

El despliegue visual de alto rendimiento explota el diseño de memoria y la fusión de núcleos en hardware. Las bibliotecas GPU modernas (cuDNN, TensorRT) ejecutan convoluciones mediante **GEMM implícito (`im2col`)** para saturar Tensor Cores o **filtrado mínimo de Winograd** $F(2\times 2, 3\times 3)$, que reduce en $2.25\times$ las multiplicaciones en núcleos $3 \times 3$ a costa de una leve sensibilidad numérica en FP16. Cambiar el orden en memoria de NCHW a **NHWC (`torch.channels_last`)** asegura canales contiguos para cargas vectorizadas. En ViTs, FlashAttention fusiona $\mathbf{Q}\mathbf{K}^\top$ y softmax en SRAM para evitar materializar la matriz de atención $O(B h N^2)$ en HBM.

A continuación se presenta una implementación de referencia en PyTorch de un bloque codificador Vision Transformer junto con la función de pérdida CIoU vectorizada utilizada en detectores sin anclas.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTEncoderBlock(nn.Module):
    """Bloque Vision Transformer Pre-Norm acelerado con FlashAttention vía SDPA."""

    def __init__(self, embed_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x))                                # [B, N, 3*D]
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)    # [B, N, 3, H, d_h]
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)           # cada uno [B, H, N, d_h]

        attn_out = F.scaled_dot_product_attention(q, k, v)           # [B, H, N, d_h]
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)         # [B, N, D]
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """Convierte tensores [B, C, H, W] en secuencias de tokens [B, N + 1, D]."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        assert img_size % patch_size == 0
        num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: [B, C, H, W]
        tokens = self.proj(img).flatten(2).transpose(1, 2)           # [B, N, D]
        cls = self.cls_token.expand(img.shape[0], -1, -1)            # [B, 1, D]
        return torch.cat([cls, tokens], dim=1) + self.pos_embed      # [B, N + 1, D]


def ciou_loss(
    pred_xyxy: torch.Tensor,    # [M, 4] (x1, y1, x2, y2)
    target_xyxy: torch.Tensor,  # [M, 4] (x1, y1, x2, y2)
    eps: float = 1e-7,
) -> torch.Tensor:
    """Pérdida vectorizada Complete IoU (CIoU) para regresión de cajas."""
    px1, py1, px2, py2 = pred_xyxy.unbind(dim=-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(dim=-1)

    inter_w = (torch.minimum(px2, tx2) - torch.maximum(px1, tx1)).clamp_min(0.0)
    inter_h = (torch.minimum(py2, ty2) - torch.maximum(py1, ty1)).clamp_min(0.0)
    inter = inter_w * inter_h                                        # [M]

    pw, ph = (px2 - px1).clamp_min(eps), (py2 - py1).clamp_min(eps)
    tw, th = (tx2 - tx1).clamp_min(eps), (ty2 - ty1).clamp_min(eps)
    union = pw * ph + tw * th - inter + eps
    iou = inter / union                                              # [M]

    # Diagonal al cuadrado de la caja envolvente mínima
    cw = (torch.maximum(px2, tx2) - torch.minimum(px1, tx1)).clamp_min(eps)
    ch = (torch.maximum(py2, ty2) - torch.minimum(py1, ty1)).clamp_min(eps)
    c2 = cw.pow(2) + ch.pow(2) + eps

    # Distancia euclidiana al cuadrado entre centros
    rho2 = ((px1 + px2 - tx1 - tx2).pow(2) + (py1 + py2 - ty1 - ty2).pow(2)) * 0.25

    # Término de consistencia de relación de aspecto
    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / ((1.0 - iou) + v + eps)

    return (1.0 - iou + rho2 / c2 + alpha * v).mean()
```

**Notas de Sistemas y Estabilidad Numérica:**
* **Desacoplamiento del Gradiente de $\alpha$ en CIoU:** Obsérvese `with torch.no_grad(): alpha = ...`. Tratar $\alpha$ como peso prioritario constante evita explosiones de gradientes de segundo orden sobre la relación de aspecto cuando una caja predicha está casi degenerada ($w \to 0$ o $h \to 0$).
* **Cuantización en el Borde (INT8):** Las CNNs se cuantizan limpiamente a INT8 mediante calibración posentrenamiento porque BatchNorm se pliega algebraicamente en los pesos de la convolución ($W' = \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} W$). En cambio, los ViTs suelen presentar canales con valores atípicos de gran magnitud en activaciones de LayerNorm/MLP, requiriendo escalado por canal o entrenamiento consciente de cuantización (QAT).

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

| Familia Arquitectónica | Mezcla Espacial | Campo Receptivo | Complejidad (Resolución $H\times W$) | Latencia Típica (T4/A100) | Fortaleza Principal | Limitación Central |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ResNet-50 / ConvNeXt** | Convolución $3\times 3$ / $7\times 7$ | Local, crece con profundidad | $O(HW)$ | Muy rápida (1–3 ms) | Gran eficiencia con pocos datos; despliegue INT8 trivial | Contexto de largo alcance limitado sin fuerte submuestreo |
| **ViT (B/16, L/14)** | MHSA global | Global desde Capa 1 | $O((HW)^2 / P^4)$ | Media (escala cuadrática) | Leyes de escalamiento superiores; fusión multimodal nativa | Exige gran volumen de preentrenamiento; pierde objetos diminutos |
| **Swin Transformer** | MHSA en ventanas desplazadas | Pirámide jerárquica | $O(HW \cdot W_s^2)$ | Rápida-Media | Backbone multiescala directo para detección/segmentación densa | Indexación de ventanas desplazadas compleja en NPUs de borde |
| **YOLO (v8 / v11)** | CSPDarknet + FPN sin anclas | FPN multiescala | $O(HW)$ | Ultrarrápida (>100 FPS) | Detección en tiempo real con excelente razón mAP/latencia | Depende de NMS (salvo variantes dual-head); sufre en oclusión extrema |
| **DETR / RT-DETR** | Híbrido CNN + Decoder Transformer | Global + atención cruzada | $O(N^2 + M N)$ | Rápida (RT-DETR >70 FPS) | Emparejamiento húngaro fin a fin; elimina heurísticas NMS | Convergencia más lenta sin atención deformable y consultas con ruido |
| **SAM (ViT-H + Mask Dec.)** | ViT alta res. + atención cruzada | Global + decodificador fino | Codificador pesado, decodificador ligero | Codificador ~50 ms; decodificador <5 ms | Segmentación *zero-shot* guiada por prompts en cualquier dominio | Codificador costoso; bordes ambiguos requieren múltiples máscaras |

> **Modo de fallo:** **Sesgo hacia Texturas y Fragilidad Adversarial.** Geirhos et al. (2019) demostraron que las CNNs entrenadas en ImageNet priorizan la textura local de alta frecuencia sobre la silueta global del objeto (clasificando una silueta de gato rellena con textura de piel de elefante como un elefante). De forma estrechamente relacionada, los clasificadores neuronales son vulnerables a perturbaciones adversariales imperceptibles acotadas en norma $\delta$ ($\|\delta\|_\infty \le 8/255$) generadas mediante Descenso de Gradiente Proyectado (PGD), que explotan direcciones no robustas de alta frecuencia alineadas con las fronteras de clase. Los ViTs exhiben un sesgo hacia la forma sensiblemente mayor que las CNNs, pero aún requieren entrenamiento adversarial o suavizado aleatorio para obtener robustez certificada.

> **Modo de fallo:** **Aliasing y Ruptura de Invariancia ante Desplazamientos.** Aunque la convolución continua es equivariante a traslaciones, las convoluciones con paso $s = 2$ y el *max-pooling* violan el teorema de muestreo de Nyquist-Shannon siempre que los mapas de características contienen frecuencias espaciales superiores a la mitad de la tasa de muestreo. Zhang (2019) probó que desplazar una imagen de entrada un único píxel puede alterar la predicción top-1 de una ResNet estándar hasta en un 10% de los casos. Insertar filtros paso bajo *BlurPool* antes de submuestrear restaura la consistencia frente a traslaciones.

> **Modo de fallo:** **Cuello de Botella de Resolución en Parches para Objetos Pequeños.** En un ViT estándar con $P = 16$, un objeto de $12 \times 12$ píxeles dentro de una imagen aérea o médica de $1024 \times 1024$ colapsa en una fracción de un único token de parche, destruyendo la localización fina. Los sistemas productivos de visión-lenguaje y diagnóstico médico mitigan esto mediante teselado dinámico de alta resolución (dividiendo la imagen en recortes superpuestos más una miniatura global) o tallos convolucionales híbridos que alimentan Redes Piramidales de Características (FPNs).

**Fronteras Abiertas de Investigación:** La vanguardia en visión computacional converge en **representaciones autosupervisadas del mundo** (DINOv2, I-JEPA) que aprenden geometría y semántica densas sin supervisión textual, **arquitecturas de resolución nativa** (NaViT con 2D-RoPE) que eliminan redimensionamientos destructivos y distorsiones de relación de aspecto, y **reconstrucción espacial 3D en una sola pasada** (unificando *3D Gaussian Splatting* con estimación de profundidad y pose por transformadores) para conectar la percepción 2D con la robótica física.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Campo Receptivo y Eficiencia Computacional de Núcleos Pequeños Apilados
Compare una única convolución 2D estándar de $5 \times 5$ frente a dos convoluciones 2D estándar apiladas de $3 \times 3$ (ambas con paso $s = 1$, dilatación $d = 1$, relleno preservando dimensión y $C_{\text{in}} = C_{\text{out}} = C$ canales):
1. Verifique mediante la recurrencia del campo receptivo que ambas alcanzan exactamente el mismo campo receptivo espacial.
2. Calcule la razón exacta de parámetros y FLOPs entre ambos diseños.
3. Si las dos capas $3 \times 3$ se reemplazan por bloques separables en profundidad $3 \times 3$ para $C = 256$, ¿qué fracción de los parámetros de la convolución $5 \times 5$ original permanece?
:::solution
1. **Verificación del campo receptivo:**
   * Una capa $5 \times 5$ ($k_1 = 5, s_1 = 1$): $r_1 = 1 + (5 - 1) \cdot 1 = 5$.
   * Dos capas $3 \times 3$ apiladas ($k_1 = k_2 = 3, s_1 = s_2 = 1$):
     $$
     r_1 = 1 + (3 - 1) \cdot 1 = 3, \qquad r_2 = 3 + (3 - 1) \cdot 1 = 5
     $$
   Ambas obtienen exactamente un campo receptivo de $5 \times 5$, mientras que la versión apilada introduce una no linealidad adicional entre capas.

2. **Razón de parámetros y FLOPs:**
   Ignorando sesgos, una capa $5 \times 5$ tiene $25 C^2$ parámetros y $25 H W C^2$ MACs. Dos capas $3 \times 3$ tienen $2 \times 9 C^2 = 18 C^2$ parámetros y $18 H W C^2$ MACs. La razón es:
   $$
   \frac{18 C^2}{25 C^2} = 0.72
   $$
   Apilar dos núcleos $3 \times 3$ reduce en **28%** tanto el número de parámetros como el cómputo, aumentando además la expresividad representacional.

3. **Reducción separable en profundidad para $C = 256$:**
   Cada bloque separable $3 \times 3$ requiere $9 C$ (espacial por canal) $+ C^2$ (puntual $1 \times 1$) parámetros. Dos bloques exigen $2(9C + C^2)$ parámetros. Respecto a $25 C^2$:
   $$
   \frac{2(9 C + C^2)}{25 C^2} = \frac{2}{25}\left(\frac{9}{256} + 1\right) \approx 0.0828
   $$
   Solo permanece el **8.28%** del presupuesto de parámetros original del filtro $5 \times 5$, una compresión superior a $12\times$.
:::

:::exercise Escalado Cuadrático por Resolución en Vision Transformers
Considere un codificador ViT-Base ($D = 768$, tamaño de parche $P = 16$, ignorando el token `[CLS]` por simplicidad) que procesa una imagen cuya altura y anchura se duplican de $224 \times 224$ a $448 \times 448$.
1. ¿Por qué factor crece el número de tokens $N$?
2. Calcule el factor de escalado para (a) los FLOPs de proyecciones lineales y MLP ($O(N D^2)$) y (b) los FLOPs de la matriz de puntajes de atención $\mathbf{Q}\mathbf{K}^\top$ ($O(N^2 D)$).
3. Calcule la memoria exacta de la matriz de atención (en MB, precisión FP16, lote $B = 1$, $h = 12$ cabezas) si se materializa ingenuamente sin FlashAttention a $448 \times 448$ frente a $1024 \times 1024$.
:::solution
1. **Escalado del conteo de tokens:**
   A $224 \times 224$: $N_1 = (224 / 16)^2 = 14^2 = 196$.
   A $448 \times 448$: $N_2 = (448 / 16)^2 = 28^2 = 784$.
   Duplicar ambas dimensiones espaciales multiplica $N$ por un factor de $4\times$.

2. **Escalado de FLOPs:**
   * Las proyecciones lineales y el MLP escalan linealmente en $N$: **incremento de $4\times$**.
   * La autoatención por pares ($\mathbf{Q}\mathbf{K}^\top$ y $\mathbf{A}\mathbf{V}$) escala como $N^2$: **incremento de $4^2 = 16\times$**.

3. **Memoria de la matriz de atención ingenua (FP16 = 2 bytes/elemento):**
   El tensor materializado de atención tiene forma $[B, h, N, N]$, ocupando $2 B h N^2$ bytes.
   * A $448 \times 448$ ($N = 784$): $2 \times 1 \times 12 \times 784^2 \approx 1.475 \times 10^7\text{ bytes} \approx 14.07\text{ MB}$ por capa.
   * A $1024 \times 1024$ ($N = 64^2 = 4096$): $2 \times 1 \times 12 \times 4096^2 = 4.0265 \times 10^8\text{ bytes} \approx 384.0\text{ MB}$ por capa (más de $4.6\text{ GB}$ a través de 12 capas solo con $B = 1$). Esto explica por qué FlashAttention teselado consciente de E/S (que reduce la memoria de atención de $O(N^2)$ a $O(N)$) es indispensable en ViTs de alta resolución.
:::

:::exercise Gradientes Nulos de la Pérdida IoU Simple sobre Cajas Disjuntas
Considere una caja predicha $B = [0, 0, 2, 2]$ y una caja verdadera $B^* = [4, 0, 6, 2]$ (en coordenadas $(x_1, y_1, x_2, y_2)$).
1. Calcule $\mathcal{L}_{\text{IoU}}(B, B^*) = 1 - \text{IoU}(B, B^*)$ y su gradiente $\nabla_B \mathcal{L}_{\text{IoU}}$. ¿Por qué se estanca la optimización?
2. Calcule el valor exacto de $\mathcal{L}_{\text{CIoU}}(B, B^*)$ y muestre explícitamente por qué genera un gradiente restaurador no nulo que desplaza $B$ hacia $B^*$.
:::solution
1. **Pérdida IoU simple:**
   Como $x_2 = 2 < x_1^* = 4$, la intersección es $|B \cap B^*| = 0$, por lo que $\text{IoU}(B, B^*) = 0$ y $\mathcal{L}_{\text{IoU}} = 1$. Más aún, para cualquier perturbación infinitesimal de $B$ que permanezca disjunta de $B^*$, la intersección sigue siendo idénticamente nula, produciendo:
   $$
   \nabla_B \mathcal{L}_{\text{IoU}} = \mathbf{0}
   $$
   Por ello, la pérdida IoU simple no entrega señal direccional cuando las cajas no se solapan, paralizando la localización en etapas tempranas.

2. **Pérdida CIoU:**
   * Centros: $\mathbf{c} = (1, 1)$ y $\mathbf{c}^* = (5, 1)$, luego $\rho^2(\mathbf{c}, \mathbf{c}^*) = (5 - 1)^2 + (1 - 1)^2 = 16$.
   * Caja envolvente mínima: $[0, 0, 6, 2]$, con ancho $c_w = 6$ y alto $c_h = 2$, luego $c_{\text{diag}}^2 = 6^2 + 2^2 = 40$.
   * Relaciones de aspecto: ambas cajas son cuadrados $2 \times 2$, así que $w/h = w^*/h^* = 1 \implies v = 0$ y $\alpha v = 0$.
   * En consecuencia:
     $$
     \mathcal{L}_{\text{CIoU}}(B, B^*) = 1 - 0 + \frac{16}{40} + 0 = 1.4
     $$
   Diferenciar el cociente de distancias $\frac{\rho^2(\mathbf{c}, \mathbf{c}^*)}{c_{\text{diag}}^2}$ respecto a $x_c$ produce una derivada estrictamente negativa $\frac{\partial \mathcal{L}_{\text{CIoU}}}{\partial x_c} < 0$, de modo que el descenso por gradiente desplaza inmediatamente $B$ hacia la derecha hasta lograr solapamiento con $B^*$.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Hubel, D. H., & Wiesel, T. N. (1959).** *Receptive Fields of Single Neurones in the Cat's Striate Cortex.* Journal of Physiology, 148(3), 574–591. Descubre células simples y complejas selectivas a orientación y posición en la corteza visual de mamíferos, inspirando directamente la jerarquía de campos receptivos locales y pooling en redes convolucionales.
2. **LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998).** *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 86(11), 2278–2324. Formaliza LeNet-5 y demuestra cómo las convoluciones con pesos compartidos, el submuestreo espacial y la retropropagación de extremo a extremo aprenden características visuales equivariantes superiores a los extractores manuales.
3. **Lowe, D. G. (2004).** *Distinctive Image Features from Scale-Invariant Keypoints.* International Journal of Computer Vision (IJCV), 60(2), 91–110. Introduce SIFT para detectar y describir puntos clave invariantes a escala, rotación y cambios moderados de iluminación; culminación de la visión computacional geométrica clásica y referencia imprescindible para emparejamiento 3D.
4. **Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012).** *ImageNet Classification with Deep Convolutional Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS), 25, 1097–1105. Muestra con AlexNet que el entrenamiento en GPU de CNNs profundas sobre un millón de imágenes etiquetadas reduce drásticamente el error de reconocimiento visual, desencadenando la transición definitiva al aprendizaje profundo en visión.

### Arquitecturas Modernas, Teoría y Escalamiento Empírico

5. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385). Introduce las conexiones residuales de identidad en ResNet, resolviendo la degradación de gradientes en redes convolucionales muy profundas y estableciendo la columna vertebral estándar para clasificación, detección y segmentación.
6. **Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016).** *You Only Look Once: Unified, Real-Time Object Detection.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 779–788. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640). Reformula la detección de objetos como una regresión densa de cajas delimitadoras y probabilidades de clase en una sola pasada de red, habilitando inferencia en tiempo real para robótica y sistemas embebidos.
7. **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *Focal Loss for Dense Object Detection.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2980–2988. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002). Diagnostica el desequilibrio extremo entre fondo y objetos en detectores de una etapa e introduce la Pérdida Focal $(1 - p_t)^\gamma$, permitiendo que detectores densos como RetinaNet igualen o superen a arquitecturas de dos etapas.
8. **Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020).** *End-to-End Object Detection with Transformers.* European Conference on Computer Vision (ECCV), 213–229. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872). Plantea DETR como predicción directa de conjuntos mediante emparejamiento bipartito húngaro y consultas de objeto aprendidas, eliminando cajas ancla manuales y la supresión no máxima (NMS).
9. **Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* International Conference on Learning Representations (ICLR). [arXiv:2010.11929](https://arxiv.org/abs/2010.11929). Demuestra que un Transformer puro aplicado a secuencias de parches de imagen supera a las CNNs cuando se preentrena a gran escala, unificando el modelado visual y lingüístico.
10. **Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., et al. (2023).** *Segment Anything.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 4015–4026. [arXiv:2304.02643](https://arxiv.org/abs/2304.02643). Introduce el modelo fundacional de segmentación guiada por prompts (SAM) junto con el motor de datos SA-1B de más de mil millones de máscaras, habilitando segmentación *zero-shot* generalizada.
11. **Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (2024).** *DINOv2: Learning Robust Visual Features without Supervision.* Transactions on Machine Learning Research (TMLR). [arXiv:2304.07193](https://arxiv.org/abs/2304.07193). Muestra que la autodestilación discriminativa a escala sobre datos cuidadosamente curados produce representaciones ViT multipropósito sobresalientes en profundidad, segmentación y correspondencia geométrica sin etiquetas manuales.

### Libros de Texto, Revisiones y Monografías de Referencia

12. **Hartley, R., & Zisserman, A. (2004).** *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press. Tratado matemático definitivo sobre geometría proyectiva, calibración de cámaras, geometría epipolar y reconstrucción 3D, indispensable para visión geométrica y percepción espacial.
13. **Forsyth, D. A., & Ponce, J. (2011).** *Computer Vision: A Modern Approach* (2nd ed.). Pearson. Texto clásico de posgrado que desarrolla con rigor la formación óptica de imágenes, filtrado lineal, estereoscopía, flujo óptico y reconocimiento visual estadístico.
14. **Szeliski, R. (2022).** *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Referencia integral y actualizada que conecta procesamiento de imágenes clásico, geometría multivista y arquitecturas profundas modernas con enfoque algorítmico y de ingeniería de sistemas.
