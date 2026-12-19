# Deep Learning: Cómo las Máquinas Aprenden por Capas

¿Cómo logra tu teléfono entender lo que dices en un lugar ruidoso, traducir un letrero en tiempo real o reconocer el rostro de un amigo con poca luz? El secreto es el **Aprendizaje Profundo (*Deep Learning*)**: apilar muchas capas sencillas de aprendizaje una encima de otra para que una máquina construya comprensión paso a paso, igual que pasamos de letras a palabras y de palabras a historias completas. Partiendo de una intuición cotidiana y avanzando de forma gradual hacia el rigor de posgrado, este módulo explica por qué apilar capas funciona tan bien y cómo la ingeniería moderna mantiene estables redes ultraprofundas. Formalmente, el aprendizaje profundo es la subdisciplina del aprendizaje automático centrada en entrenar arquitecturas composicionales de gran profundidad con decenas o cientos de capas capaces de extraer abstracciones jerárquicas directamente a partir de datos crudos de alta dimensión —píxeles, ondas acústicas, secuencias de tokens o grafos moleculares—, logrando una **ventaja exponencial en eficiencia representacional** regida por cuatro principios fundamentales: la **expresividad por separación de profundidad**, la **propagación residual de señal y gradiente**, la **dinámica de normalización invariante a escala** y las **leyes empíricas de escalado** que vinculan parámetros, datos y presupuesto de cómputo.

> **Idea clave:** La profundidad no es simplemente capacidad apilada: es un sesgo inductivo hacia la **jerarquía composicional**. Entrenar modelos muy profundos funciona porque las autopistas de identidad residuales, la pre-normalización y la optimización adaptativa estabilizan el espectro de los jacobianos a través de cientos de capas.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina intentar descifrar una fotografía llena de detalles dentro de una sola sala gigante con cientos de ayudantes gritando a la vez: el trabajo se vuelve caótico e ineficiente de inmediato. Ahora imagina una agencia de detectives en un edificio alto donde cada piso tiene una tarea sencilla y pasa sus notas al piso de arriba. El piso 1 solo detecta pistas básicas como bordes brillantes, sombras y líneas cortas. El piso 2 agrupa esas líneas en formas simples como círculos, arcos y franjas. El piso 3 combina esas formas en piezas reconocibles como ojos, pelaje o ruedas de bicicleta. Al llegar al último piso, el equipo reúne todas las piezas y anuncia: "Es un perro sentado junto a una bicicleta roja".

Esa cadena de montaje piso por piso es el **Aprendizaje Profundo**. La palabra "profundo" simplemente significa que la red tiene muchas capas apiladas entre los datos crudos de la planta baja y la decisión final en la cima. En vez de obligar a una persona a inventar pistas complicadas a mano, cada capa descubre bloques reutilizables para el piso superior, igual que leer progresa naturalmente de trazos a letras, luego a palabras y finalmente a ideas completas.

Sin embargo, aparece un obstáculo famoso: ¿qué sucede cuando el edificio crece hasta 100 pisos? Si cada corrección desde el último piso tuviera que susurrarse escalera por escalera hacia abajo —como en el juego del teléfono roto—, el mensaje se volvería puro ruido mucho antes de llegar a la entrada. El aprendizaje profundo moderno resuelve esto añadiendo un **ascensor exprés** junto a las escaleras. Ese atajo lleva una copia limpia de la señal directamente entre pisos, de modo que cada capa solo necesita sumar pequeños ajustes en lugar de cargar todo el mensaje desde cero.

### Cómo Funciona en 3 Pasos Simples

1. **Apilar especialistas sencillos en capas:** En lugar de pedirle a una sola capa plana que resuelva de golpe un problema complejo del mundo real, el aprendizaje profundo coloca muchas capas pequeñas en secuencia para que los primeros pisos aprendan piezas universales y los pisos superiores las combinen en conceptos completos.
2. **Mantener las señales claras en cada piso:** Los atajos directos y los controles constantes de equilibrio evitan que las señales y las correcciones de error se desvanezcan o se desborden al viajar a través de decenas de capas.
3. **Crecer con previsibilidad al sumar datos y práctica:** Una cualidad notable del aprendizaje profundo es su escalado constante: darle a un modelo profundo bien construido más ejemplos, más capas y más tiempo de entrenamiento mejora de forma continua sus habilidades en lugar de estancarse pronto.

### Ejemplo de la Vida Real

Piensa en tocar el micrófono de tu teléfono para dictar un mensaje dentro de una cafetería ruidosa. El audio crudo entra por los pisos inferiores como pequeñas vibraciones de sonido. Las primeras capas separan los tonos de voz humana del tintineo de tazas y las conversaciones de fondo; las capas intermedias agrupan esos tonos en sílabas y palabras cotidianas; las capas superiores analizan toda la frase para entender que dijiste "nos vemos en la casa" y no "nos vemos en la caza". Nadie programó a mano reglas de acentos ni filtros de cafetería: las capas apiladas aprendieron toda esa escalera de comprensión directamente a partir de miles de horas de habla grabada.

### Lo Que Acabas de Aprender

- **La profundidad construye comprensión paso a paso:** Apilar capas permite transformar píxeles o sonidos crudos en partes simples, luego en objetos y finalmente en significado completo.
- **Los atajos hacen posibles modelos muy profundos:** Los caminos directos mantienen claras las señales y las correcciones incluso a través de cientos de pisos apilados.
- **Las capas reutilizables superan la fuerza bruta:** Combinar bloques compartidos piso por piso resuelve problemas complejos con mucha mayor eficiencia que intentar memorizar cada caso en una sola capa plana.

:::quickcheck Por Qué el Teléfono Roto Frena a los Equipos Largos
Imagina una fila de 50 personas que intenta pasar una corrección desde la última persona hasta la primera susurrando de oído en oído, y cada susurro pierde claridad. Cuando el mensaje llega a la persona 1, ya no se entiende nada. ¿Cómo resuelve un "atajo exprés" este problema dentro de una red profunda?
:::answer
Un atajo exprés ofrece a la señal y a su corrección un carril directo y limpio junto a las capas apiladas, permitiendo que el mensaje llegue intacto a los primeros pisos sin distorsionarse tras cincuenta relevos. Así, cada piso solo tiene que añadir un ajuste pequeño y útil sobre esa señal clara.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Aunque las arquitecturas conexionistas jerárquicas se remontan al Neocognitron de Kunihiko Fukushima (1980) y a la red convolucional LeNet-5 de Yann LeCun (1998), las redes profundas siguieron siendo imprácticas durante las décadas de 1990 y 2000 por tres barreras entrelazadas: el desvanecimiento de gradientes en composiciones profundas, la escasez de datos etiquetados y el bajo rendimiento de multiplicación matricial en CPUs.

La revolución moderna del aprendizaje profundo cristalizó en cuatro hitos sucesivos:

1. **Visión Profunda Acelerada por GPU (2012):** Alex Krizhevsky, Ilya Sutskever y Geoffrey Hinton entrenaron **AlexNet** (8 capas, 60M de parámetros, ReLU, Dropout) en dos GPUs CUDA, reduciendo el error top-5 en ImageNet ILSVRC del $26.2\%$ al $15.3\%$ y demostrando que las jerarquías aprendidas de extremo a extremo superan ampliamente a los descriptores diseñados a mano (SIFT/HOG).
2. **Aprendizaje Residual y Normalización (2015–2016):** Batch Normalization (Ioffe y Szegedy, 2015), Layer Normalization (Ba et al., 2016) y las **Redes Residuales** (He et al., 2016) resolvieron el *problema de degradación* —en el cual redes ingenuas de 56 capas exhibían mayor error *de entrenamiento* que redes de 20 capas—, habilitando optimización estable a profundidades superiores a $100$–$1{,}000$ capas.
3. **Fundamentos Teóricos de Profundidad y Sobrepamaretrización (2016–2019):** Telgarsky (2016) demostró la separación exponencial por profundidad para redes ReLU; Zhang et al. (2017) probaron que las redes profundas sobreparametrizadas pueden memorizar etiquetas aleatorias y aun así generalizar en distribuciones reales; y Jacot et al. (2018) introdujeron el **Neural Tangent Kernel (NTK)** para analizar el flujo de gradiente en el límite de ancho infinito.
4. **Leyes de Escalado Óptimas en Cómputo (2020–Presente):** Kaplan et al. (2020) y Hoffmann et al. (2022, Chinchilla) descubrieron que la pérdida de entropía cruzada en prueba sigue leyes de potencia suaves a lo largo de más de seis órdenes de magnitud en parámetros $N$, tokens de entrenamiento $D$ y FLOPs de cómputo $C$, transformando el deep learning en una ingeniería cuantitativa de escalado.

### Formulación Formal del Problema

Dadas entradas crudas $x \in \mathbb{R}^{d_0}$ extraídas de una variedad estructurada de alta dimensión (imágenes naturales o secuencias lingüísticas), el aprendizaje profundo busca una composición de $L$ capas $f_\theta = T_L \circ T_{L-1} \circ \dots \circ T_1$ que simultáneamente: (i) mantenga activaciones hacia adelante y jacobianos hacia atrás bien condicionados a través de toda la profundidad $L$, (ii) ajuste la distribución de datos dentro de un presupuesto fijo de cómputo $C$ (FLOPs) y memoria $M$ (bytes de HBM), y (iii) minimice el error de generalización fuera de muestra $L(N, D)$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $x_\ell$ | $\mathbb{R}^{B \times d}$ | Estado oculto del flujo residual al entrar a la capa $\ell \in \{0, \dots, L-1\}$ |
| $\mathcal{F}_\ell(\cdot; \theta_\ell)$ | $\mathbb{R}^d \to \mathbb{R}^d$ | Sub-bloque residual parametrizado (Atención, Convolución o MLP SwiGLU) |
| $\text{RMSNorm}(x)$ | $\mathbb{R}^d \to \mathbb{R}^d$ | Operador de normalización Root Mean Square con escala $\gamma \in \mathbb{R}^d$ |
| $\Theta_t(x, x')$ | $\mathbb{R}^{d_L \times d_L}$ | Neural Tangent Kernel empírico $\nabla_\theta f_{\theta_t}(x) \nabla_\theta f_{\theta_t}(x')^\top$ |
| $N, D, C$ | $\mathbb{R}_{> 0}$ | Parámetros sin embeddings, tamaño del corpus (tokens) y FLOPs totales |
| $E, A, B, \alpha, \beta$ | $\mathbb{R}_{> 0}$ | Piso de entropía irreducible y coeficientes/exponentes empíricos de escalado |
| $M_{\text{act}}, k$ | $\mathbb{Z}_{> 0}$ | Pico de memoria de activaciones y número de segmentos con *checkpointing* |

### 2.1 Expresividad Exponencial de la Profundidad

Una red neuronal ReLU particiona su espacio de entrada $\mathbb{R}^{d_0}$ en politopos convexos sobre cada uno de los cuales $f_\theta$ es afín. ¿Cuántas regiones lineales distintas puede generar la profundidad frente a la anchura?

> **Teorema:** **Separación Exponencial por Profundidad (Montúfar et al., 2014; Telgarsky, 2016).**
> 1. *(Conteo de regiones lineales)* Una red ReLU de profundidad $L$ y ancho uniforme $m \ge d_0$ puede expresar funciones con al menos $\Omega\!\left(\left(\frac{m}{d_0}\right)^{d_0 (L - 1)} m^{d_0}\right)$ regiones lineales distintas —crecimiento **exponencial en la profundidad $L$**—, mientras que una sola capa oculta con presupuesto total de $m L$ neuronas genera a lo sumo $O((m L)^{d_0})$ regiones (**polinómico en la anchura**).
> 2. *(Separación de Telgarsky)* Para todo entero $k \ge 1$, existe una red ReLU de profundidad $O(k^3)$ y ancho constante $g_k: [0,1] \to [0,1]$ (una onda diente de sierra con $2^{k^3}$ segmentos) tal que *cualquier* red más superficial de profundidad $O(k)$ requiere ancho $\Omega(2^k)$ para aproximar $g_k$ con error $L_1$ constante.

### 2.2 Redes Residuales y Autopistas de Gradiente sin Obstrucciones

En una cadena profunda ingenua $x_{\ell+1} = \mathcal{F}_\ell(x_\ell)$, el gradiente retropropagado multiplica $L$ jacobianos secuencialmente, induciendo decaimiento o explosión exponencial. Una **Red Residual Pre-Norm** reformula cada capa como una perturbación aditiva sobre una autopista de identidad:

$$
x_{\ell+1} = x_\ell + \mathcal{F}_\ell\big(\text{Norm}(x_\ell); \theta_\ell\big)
$$

Desplegar esta recursión desde cualquier capa $\ell$ hasta la capa final $L$ produce una suma telescópica exacta:

$$
x_L = x_\ell + \sum_{k = \ell}^{L - 1} \mathcal{F}_k\big(\text{Norm}(x_k); \theta_k\big)
$$

Diferenciando la pérdida escalar $\mathcal{L}$ respecto a $x_\ell$ por regla de la cadena se obtiene la **identidad fundamental del gradiente residual**:

$$
\frac{\partial \mathcal{L}}{\partial x_\ell} = \frac{\partial \mathcal{L}}{\partial x_L} \frac{\partial x_L}{\partial x_\ell} = \frac{\partial \mathcal{L}}{\partial x_L} \left( I_d + \frac{\partial}{\partial x_\ell} \sum_{k = \ell}^{L - 1} \mathcal{F}_k\big(\text{Norm}(x_k); \theta_k\big) \right)
$$

Dado que el término identidad $I_d$ transporta $\frac{\partial \mathcal{L}}{\partial x_L}$ directamente hasta cualquier capa previa $\ell$ independientemente de $L$, los gradientes no pueden desvanecerse aunque los pesos de la rama residual sean arbitrariamente pequeños. No obstante, obsérvese la varianza hacia adelante: si cada rama aporta varianza independiente $\sigma_F^2$, entonces $\text{Var}(x_L) = \text{Var}(x_0) + L \sigma_F^2$, creciendo linealmente con $L$. Escalar la proyección de salida de cada rama residual por $\frac{1}{\sqrt{2L}}$ (convención de GPT-2 y Llama para $2L$ sub-bloques: $L$ de atención + $L$ MLP) mantiene la varianza del flujo residual en $O(1)$ sin depender de la profundidad $L$.

### 2.3 Operadores de Normalización e Invariancia a Escala

Para un vector de activaciones $x \in \mathbb{R}^d$, **LayerNorm** (Ba et al., 2016) centra y reescala a través de las características, mientras que **RMSNorm** (Zhang y Sennrich, 2019) elimina el centrado de la media ahorrando una pasada de reducción en memoria mientras preserva la invariancia al reescalado:

$$
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad \text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}}
$$

donde $\mu = \frac{1}{d}\sum_i x_i$ y $\sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2$. Ambos operadores satisfacen invariancia a escala positiva $\text{Norm}(\alpha x) = \text{Norm}(x)$ para $\alpha > 0$. En consecuencia, para toda matriz $W$ que precede a la normalización, $\nabla_{\alpha W} \mathcal{L} = \frac{1}{\alpha} \nabla_W \mathcal{L}$, estabilizando automáticamente el tamaño efectivo de paso frente a derivas en la norma de los pesos. Ubicar la normalización **dentro** de la rama residual (**Pre-Norm**: $x + \mathcal{F}(\text{Norm}(x))$) conserva limpia la ruta de identidad $I_d$, mientras que **Post-Norm** ($\text{Norm}(x + \mathcal{F}(x))$) atenúa el atajo residual a través del jacobiano de cada normalización y exige un calentamiento (*warmup*) delicado de la tasa de aprendizaje para no diverger.

### 2.4 Neural Tangent Kernel y Leyes de Escalado Óptimas en Cómputo

En el límite de flujo de gradiente en tiempo continuo $\frac{d\theta_t}{dt} = -\eta \nabla_\theta \mathcal{L}(\theta_t)$ bajo error cuadrático sobre las entradas $\mathcal{X}$, las predicciones $f_t = f_{\theta_t}(\mathcal{X})$ evolucionan según:

$$
\frac{d f_t}{dt} = -\eta\, \Theta_t(\mathcal{X}, \mathcal{X})\, (f_t - y), \qquad \Theta_t(x, x') = \nabla_\theta f_{\theta_t}(x)\, \nabla_\theta f_{\theta_t}(x')^\top
$$

> **Proposición:** **Límite del Neural Tangent Kernel (Jacot, Gabriel y Hongler, 2018).** Bajo parametrización NTK estándar cuando el ancho oculto $m \to \infty$, $\Theta_t$ converge en probabilidad a un núcleo determinista invariante en el tiempo $\Theta_\infty$ durante todo el entrenamiento, reduciendo el entrenamiento profundo no lineal a regresión lineal con kernel; sin embargo, las redes reales de ancho finito escapan de este régimen perezoso (*lazy regime*) para ejecutar aprendizaje no lineal de características.

A escala macroscópica, la pérdida empírica de entropía cruzada en prueba $L(N, D)$ de modelos autorregresivos profundos obedece la **ley paramétrica de escalado Chinchilla** (Hoffmann et al., 2022):

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad \text{sujeta a } C \approx 6 N D
$$

Formando el lagrangiano $\mathcal{J}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda(6 N D - C)$ e igualando $\frac{\partial \mathcal{J}}{\partial N} = \frac{\partial \mathcal{J}}{\partial D} = 0$ resulta $\alpha A N^{-\alpha} = \beta B D^{-\beta}$. Resolviendo junto con $6 N D = C$ obtenemos la asignación óptima en cómputo:

$$
N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^{a}, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^{b}, \qquad a = \frac{\beta}{\alpha + \beta}, \quad b = \frac{\alpha}{\alpha + \beta}
$$

donde $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$. Empíricamente, Hoffmann et al. midieron $\alpha \approx 0.34$ y $\beta \approx 0.28$, produciendo $a \approx 0.45$–$0.50$ y $b \approx 0.50$–$0.55$: el tamaño del modelo $N$ y los tokens de entrenamiento $D$ deben escalar **aproximadamente en la misma proporción** ($\approx 20$ tokens por parámetro para optimalidad estricta en cómputo de entrenamiento).

### Complejidad del Checkpointing de Activaciones (Rematerialización)

| Estrategia de Entrenamiento | Pico de Memoria de Activaciones | FLOPs Totales de Entrenamiento | Caso de Uso Práctico |
| :--- | :--- | :--- | :--- |
| Retropropagación estándar ($L$ capas guardadas) | $O(L \cdot B d)$ | $6 B P$ ($1\times$ fwd + $2\times$ bwd) | Modelos pequeños/medianos con VRAM holgada |
| Checkpointing total (cada bloque) | $O(B d)$ por bloque activo | $8 B P$ ($2\times$ fwd + $2\times$ bwd, $+33\%$) | Transformers profundos y contextos largos |
| Checkpointing óptimo en $\sqrt{L}$ segmentos | $O(\sqrt{L} \cdot B d)$ | $\le 8 B P$ (memoria sublineal) | Redes ultraprofundas ($L > 100$) |

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Entrenar redes profundas en producción exige gestionar simultáneamente la **estabilidad numérica** (`bfloat16` con *autocast*, Pre-RMSNorm, proyecciones residuales escaladas por profundidad), el **muro de memoria HBM** (*activation checkpointing*) y los **calendarios de optimización** (*warmup* lineal + decaimiento coseno). La siguiente implementación de referencia en PyTorch muestra una pila profunda Pre-RMSNorm con bloques SwiGLU, escalado $1/\sqrt{2L}$, *checkpointing* selectivo y entrenamiento en precisión mixta.

```python
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    """RMSNorm de produccion con reduccion en FP32 para estabilidad numerica en bf16."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))              # [D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Elevar a fp32 antes del cuadrado medio para evitar perdida de precision en bf16
        x_fp32 = x.float()                                       # [B, ..., D]
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * inv_rms).type_as(x)                      # [B, ..., D]
        return out * self.weight                                 # [B, ..., D]


class PreNormSwiGLUResidualBlock(nn.Module):
    """
    Bloque residual profundo Pre-RMSNorm con MLP compuerta SwiGLU.
    La proyeccion de salida W_down se escala por 1 / sqrt(2 * num_layers)
    para acotar la varianza del flujo residual a O(1) a cualquier profundidad L.
    """

    def __init__(self, dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)     # [H, D]
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)       # [H, D]
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)     # [D, H]

        nn.init.normal_(self.w_gate.weight, mean=0.0, std=1.0 / math.sqrt(dim))
        nn.init.normal_(self.w_up.weight, mean=0.0, std=1.0 / math.sqrt(dim))
        residual_std = 1.0 / math.sqrt(hidden_dim * 2.0 * num_layers)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=residual_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, T, D] -> Devuelve: [B, T, D]."""
        h = self.norm(x)                                         # [B, T, D]
        gated = F.silu(self.w_gate(h)) * self.w_up(h)            # [B, T, H]
        delta = self.w_down(gated)                               # [B, T, D]
        return x + delta                                         # [B, T, D]


class DeepResidualStack(nn.Module):
    """Pila profunda Pre-Norm de L capas con soporte de activation checkpointing."""

    def __init__(
        self,
        d_in: int,
        dim: int,
        d_out: int,
        num_layers: int = 24,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        hidden_dim = int(8 * dim / 3)                            # equivalente en parametros a MLP 4*D
        self.in_proj = nn.Linear(d_in, dim, bias=False)          # [D, D_in]
        self.blocks = nn.ModuleList(
            [PreNormSwiGLUResidualBlock(dim, hidden_dim, num_layers) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(dim)
        self.out_proj = nn.Linear(dim, d_out, bias=False)        # [C, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x [B, T, D_in] -> Devuelve: logits [B, T, C]."""
        h = self.in_proj(x)                                      # [B, T, D]
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                # Recomputa activaciones del bloque durante backward para ahorrar VRAM
                h = checkpoint(block, h, use_reentrant=False)    # [B, T, D]
            else:
                h = block(h)                                     # [B, T, D]
        h = self.final_norm(h)                                   # [B, T, D]
        return self.out_proj(h)                                  # [B, T, C]


def train_step_bf16(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_batch: torch.Tensor,   # [B, T, D_in]
    y_batch: torch.Tensor,   # [B, T] etiquetas enteras
    max_grad_norm: float = 1.0,
) -> float:
    """Paso unico de entrenamiento en precision mixta bf16 con recorte global de gradiente."""
    optimizer.zero_grad(set_to_none=True)
    device_type = x_batch.device.type
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        logits = model(x_batch)                                  # [B, T, C]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_batch.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return float(loss.detach().item())
```

### Notas de Sistemas Distribuidos y Hardware

1. **Acumulación en FP32 dentro de Normalización y Softmax:** Convertir temporalmente a `float32` dentro de `RMSNorm` (`x.float()`) añade FLOPs despreciables (la normalización está limitada por ancho de banda de memoria, no por cómputo) y elimina errores graves de redondeo al elevar al cuadrado y sumar sobre dimensiones ocultas grandes ($D \ge 4{,}096$) en `bfloat16`.
2. **Paralelismo en Entrenamiento Distribuido:** Cuando el estado del modelo excede la HBM de una GPU ($80$ GB en H100), los sistemas combinan **FSDP / ZeRO-3** (particionando parámetros, gradientes y momentos de AdamW entre $P_{\text{data}}$ GPUs) con **Paralelismo Tensorial (TP)** (dividiendo matrices de peso dentro del nodo vía NVLink) y **Paralelismo en Tubería (PP)** (repartiendo capas entre nodos con planificación de micro-lotes 1F1B).
3. **Sobreentrenamiento Óptimo para Inferencia:** Aunque Chinchilla prescribe $\approx 20$ tokens por parámetro para optimizar el cómputo de *entrenamiento*, en producción se entrenan modelos compactos con $10\times$–$100\times$ más tokens (p. ej., 8B parámetros sobre 15T tokens $\approx 1{,}875$ tokens/parámetro) para amortizar el costo de entrenamiento en miles de millones de consultas de inferencia de baja latencia.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

| Decisión de Diseño | Opción A | Opción B | Compromiso Cuantitativo y Práctica Recomendada |
| :--- | :--- | :--- | :--- |
| Tipo de Normalización | BatchNorm (estadísticas de lote) | RMSNorm / LayerNorm (por token) | BatchNorm falla con lotes pequeños o secuencias variables; RMSNorm es $10$–$15\%$ más rápida que LayerNorm con igual calidad |
| Ubicación Residual | Post-Norm: $\text{Norm}(x + \mathcal{F}(x))$ | Pre-Norm: $x + \mathcal{F}(\text{Norm}(x))$ | Pre-Norm entrena establemente en $L > 100$ sin *warmup* frágil; Post-Norm ofrece representaciones levemente más agudas si converge |
| Gestión de Memoria | Backprop estándar ($O(L)$ VRAM) | Activation Checkpointing ($O(\sqrt{L})$ VRAM) | Checkpointing intercambia $\sim 33\%$ de FLOPs extra por $4\times$–$10\times$ mayor tamaño de lote o longitud de contexto |
| Particionado Multi-GPU | DDP (replica todo el estado) | FSDP / ZeRO-3 (particiona pesos/grads/opt) | DDP minimiza comunicación; FSDP reduce la memoria por GPU en $N_{\text{GPU}}\times$ usando `AllGather` + `ReduceScatter` |

> **Modo de fallo:** **Picos de Pérdida (*Loss Spikes*) e Inestabilidad Representacional a Gran Escala.** En modelos profundos ($L \ge 48$, $N \ge 10^{10}$), picos súbitos de norma de gradiente ($10\times$–$100\times$ sobre la base) contaminan el segundo momento $v_t$ de AdamW y degradan irreversiblemente la pérdida de validación. Sus causas incluyen el crecimiento descontrolado de logits de atención, explosión de varianza residual y lotes corruptos o repetitivos. Se mitiga con QK-Norm, inicialización escalada por profundidad, regularización `z-loss` y reversión automática de *checkpoints*.

> **Modo de fallo:** **Aprendizaje de Atajos (*Shortcut Learning*) y Olvido Catastrófico.** Las redes profundas minimizan el riesgo empírico explotando las correlaciones predictivas más simples disponibles —como clasificar radiografías por la tipografía del hospital en lugar de la patología (**aprendizaje de atajos**)—. Además, actualizar pesos compartidos secuencialmente en una nueva tarea sobreescribe representaciones críticas de tareas anteriores (**olvido catastrófico**) salvo que se apliquen búferes de repetición, adaptadores de bajo rango o consolidación elástica de pesos.

### Fronteras Abiertas de Investigación

1. **Grokking (Generalización Retardada):** En tareas algorítmicas, redes profundas con *weight decay* pueden memorizar el conjunto de entrenamiento en cientos de pasos (pérdida de entrenamiento casi nula, precisión en prueba aleatoria) y luego saltar bruscamente al $100\%$ de precisión en prueba decenas de miles de pasos después, cuando la regularización poda los circuitos memorizadores en favor de algoritmos compactos generalizadores.
2. **Más Allá de Chinchilla — Muro de Datos y Escalado Sintético:** A medida que se agota el texto web público de alta calidad ($\sim 10^{13}$–$10^{14}$ tokens), la investigación pivota hacia leyes de escalado restringidas por datos repetidos, datos sintéticos filtrados por verificadores y escalado del cómputo en tiempo de inferencia.
3. **Aprendizaje Continuo y en Tiempo de Prueba:** Diseñar arquitecturas profundas capaces de adaptar pesos o estados rápidos de memoria en línea sin olvido catastrófico sigue siendo un desafío abierto clave para pasar de modelos estáticos a aprendices permanentes.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Derivación Lagrangiana de los Exponentes de Escalado Chinchilla
Suponga que la pérdida de entropía cruzada en prueba sigue $L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$ con $\alpha, \beta, A, B > 0$, sujeta a un presupuesto fijo de cómputo $C = 6 N D$.
1. Emplee multiplicadores de Lagrange para derivar los exponentes óptimos $a$ y $b$ tales que $N_{\text{opt}}(C) \propto C^a$ y $D_{\text{opt}}(C) \propto C^b$.
2. Evalúe $a$ y $b$ para $\alpha = 0.34$ y $\beta = 0.28$. Si su presupuesto de cómputo aumenta $100\times$, ¿por qué factores multiplicativos debe escalar $N$ y $D$?
:::solution
1. Definimos el lagrangiano $\mathcal{J}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda(6 N D - C)$. Igualando las derivadas parciales a cero:
$$
\frac{\partial \mathcal{J}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6 \lambda D = 0 \implies 6 \lambda N D = \alpha A N^{-\alpha}
$$
$$
\frac{\partial \mathcal{J}}{\partial D} = -\beta B D^{-\beta - 1} + 6 \lambda N = 0 \implies 6 \lambda N D = \beta B D^{-\beta}
$$
Igualando ambas expresiones obtenemos $\alpha A N^{-\alpha} = \beta B D^{-\beta}$. Sustituyendo $D = \frac{C}{6 N}$:
$$
\alpha A N^{-\alpha} = \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta} \implies N^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^{\beta}
$$
Extrayendo la raíz $(\alpha + \beta)$-ésima resulta $N_{\text{opt}}(C) \propto C^a$ con $a = \frac{\beta}{\alpha + \beta}$, y simétricamente $D_{\text{opt}}(C) = \frac{C}{6 N_{\text{opt}}(C)} \propto C^{1 - a} = C^b$ con $b = \frac{\alpha}{\alpha + \beta}$.
2. Sustituyendo $\alpha = 0.34$ y $\beta = 0.28$:
$$
a = \frac{0.28}{0.34 + 0.28} = \frac{0.28}{0.62} \approx 0.4516, \qquad b = \frac{0.34}{0.62} \approx 0.5484
$$
Al multiplicar el cómputo por $100\times$:
- El número de parámetros debe escalar por $100^{0.4516} \approx 8.00\times$.
- Los tokens de entrenamiento deben escalar por $100^{0.5484} \approx 12.50\times$.
(Verificación: $8.00 \times 12.50 = 100.0\times$ de cómputo total.)
:::

:::exercise Control de la Varianza del Flujo Residual a Profundidad $L$
Considere una red residual Pre-Norm $x_{\ell+1} = x_\ell + c \cdot \mathcal{F}_\ell(\text{RMSNorm}(x_\ell))$ para $\ell = 0, \dots, L - 1$, donde $x_0$ tiene varianza $1$ por coordenada y cada rama sin escalar $\mathcal{F}_\ell(\text{RMSNorm}(x_\ell))$ tiene media cero, varianza $1$ por coordenada y no está correlacionada con $x_\ell$ al inicio.
1. Calcule $\text{Var}(x_L)$ en función de $L$ y la constante de escalado $c$.
2. Elija $c$ tal que $\text{Var}(x_L) = 2$ (acotada en $O(1)$ independientemente de $L$). ¿Qué ocurre con $\text{Var}(x_L)$ en $L = 96$ capas (192 sub-bloques) si $c = 1$?
:::solution
1. Como $\mathcal{F}_\ell(\text{RMSNorm}(x_\ell))$ tiene media cero y es no correlacionada con $x_\ell$ al inicio:
$$
\text{Var}(x_{\ell+1}) = \text{Var}(x_\ell) + c^2\, \text{Var}\big(\mathcal{F}_\ell(\text{RMSNorm}(x_\ell))\big) = \text{Var}(x_\ell) + c^2
$$
Desplegando desde $\ell = 0$ hasta $L$ con $\text{Var}(x_0) = 1$:
$$
\text{Var}(x_L) = 1 + L c^2
$$
2. Imponiendo $1 + L c^2 = 2$ resulta $c = \frac{1}{\sqrt{L}}$ (o $\frac{1}{\sqrt{2L}}$ cuando cada capa contiene dos sub-bloques residuales: Atención y MLP). Si en cambio $c = 1$ con $L = 96$ capas (192 sub-bloques), $\text{Var}(x_L) = 1 + 192 = 193$, inflando la desviación estándar de las activaciones casi $14\times$ en la parte superior de la red y distorsionando la escala de los logits.
:::

:::exercise Número Óptimo de Segmentos en Gradient Checkpointing
Suponga una red uniforme de $L$ capas que requiere $m$ bytes de memoria de activaciones por capa durante la retropropagación. Dividimos las $L$ capas en $k$ segmentos contiguos de longitud $L / k$, guardando únicamente el tensor de entrada en el límite de cada segmento durante la pasada hacia adelante ($k$ tensores) y recomputando las $L / k$ activaciones de un segmento activo a la vez durante la pasada hacia atrás.
1. Exprese el pico total de memoria de activaciones $M(k)$ en función de $L$, $m$ y $k$.
2. Minimice $M(k)$ respecto a $k$ para hallar el intervalo óptimo de *checkpointing* y la reducción exacta de memoria para $L = 100$ capas.
:::solution
1. En el pico de memoria durante la retropropagación de cualquier segmento activo, almacenamos (i) los $k$ límites de segmento guardados y (ii) las $L / k$ activaciones recomputadas dentro del segmento activo:
$$
M(k) = m \left(k + \frac{L}{k}\right)
$$
2. Derivando respecto a $k$ e igualando a cero (o aplicando la desigualdad MA–MG):
$$
\frac{d M}{d k} = m \left(1 - \frac{L}{k^2}\right) = 0 \implies k^* = \sqrt{L}
$$
En $k^* = \sqrt{L}$, el pico de memoria es $M(k^*) = 2 m \sqrt{L} = O(\sqrt{L})$. Para $L = 100$ capas, la retropropagación estándar requiere $100 m$ bytes, mientras que el *checkpointing* óptimo ($k^* = 10$ segmentos de 10 capas) requiere solo $20 m$ bytes: una **reducción de $5\times$ en VRAM** a cambio de una pasada adicional hacia adelante ($+33\%$ de FLOPs totales).
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012).** *ImageNet Classification with Deep Convolutional Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS), 25, 1097–1105. Demuestra mediante AlexNet que las redes convolucionales profundas aceleradas por GPU con ReLU y *dropout* reducen drásticamente el error en ImageNet, inaugurando la era moderna del aprendizaje profundo a gran escala.
2. **Ioffe, S., & Szegedy, C. (2015).** *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* Proceedings of the 32nd International Conference on Machine Learning (ICML), PMLR 37, 448–456. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). Introduce la normalización de activaciones por mini-lote con parámetros afines aprendibles, suavizando el paisaje de optimización y permitiendo tasas de aprendizaje significativamente mayores en redes profundas.
3. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385). Formula las conexiones residuales $x + \mathcal{F}(x)$ que eliminan el problema de degradación en redes de cientos de capas al preservar una autopista de identidad para el flujo del gradiente; una de las ideas arquitectónicas más influyentes de la historia de la IA.
4. **Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016).** *Layer Normalization.* [arXiv:1607.06450](https://arxiv.org/abs/1607.06450). Normaliza las activaciones a lo largo de la dimensión de características por cada ejemplo individual, eliminando la dependencia del tamaño de lote y estabilizando redes recurrentes y Transformers profundos.
5. **Telgarsky, M. (2016).** *Benefits of Depth in Neural Networks.* Proceedings of the 29th Annual Conference on Learning Theory (COLT), PMLR 49, 1517–1539. [arXiv:1602.04485](https://arxiv.org/abs/1602.04485). Demuestra un teorema formal de separación por profundidad: existen funciones composicionales representables por una red ReLU de profundidad $\Theta(k^3)$ que requieren anchura exponencial $\Omega(2^k)$ en redes menos profundas.

### Arquitecturas Modernas, Teoría y Escalamiento Empírico

6. **Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017).** *Understanding Deep Learning Requires Rethinking Generalization.* International Conference on Learning Representations (ICLR). [arXiv:1611.03530](https://arxiv.org/abs/1611.03530). Demuestra mediante pruebas de aleatorización que las redes profundas estándar memorizan fácilmente etiquetas completamente aleatorias con pérdida cero, desafiando las explicaciones clásicas basadas únicamente en capacidad uniforme y motivando el estudio de la regularización implícita.
7. **Jacot, A., Gabriel, F., & Hongler, C. (2018).** *Neural Tangent Kernel: Convergence and Generalization in Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS), 31, 8571–8580. [arXiv:1806.07572](https://arxiv.org/abs/1806.07572). Prueba que, en el límite de anchura infinita, el entrenamiento por flujo de gradiente sigue un descenso lineal respecto al Núcleo Tangente Neuronal (NTK) constante, proporcionando un marco analítico exacto para convergencia global y dinámica en régimen perezoso.
8. **Frankle, J., & Carbin, M. (2019).** *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.* International Conference on Learning Representations (ICLR). [arXiv:1803.03635](https://arxiv.org/abs/1803.03635). Muestra empíricamente que las redes densas inicializadas aleatoriamente contienen subredes dispersas ("boletos ganadores") capaces de igualar el desempeño completo al entrenarse desde sus pesos iniciales; clave para entender la sobreparametrización y la poda estructurada.
9. **Zhang, B., & Sennrich, R. (2019).** *Root Mean Square Layer Normalization.* Advances in Neural Information Processing Systems (NeurIPS), 32, 12381–12392. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467). Propone RMSNorm, simplificando LayerNorm al prescindir del recentrado de media y conservar únicamente la invarianza de escala; reduce sobrecarga de memoria y latencia y es estándar en LLMs modernos.
10. **Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020).** *Scaling Laws for Neural Language Models.* [arXiv:2001.08361](https://arxiv.org/abs/2001.08361). Descubre leyes de potencia suaves que gobiernan la pérdida de entropía cruzada en función del tamaño del modelo, volumen de datos y presupuesto de cómputo a lo largo de varios órdenes de magnitud.
11. **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. (2022).** *Training Compute-Optimal Large Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 35, 30016–30030. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556). Establece las leyes de escala de Chinchilla, demostrando que bajo presupuesto fijo de FLOPs los parámetros y los tokens de entrenamiento deben escalar proporcionalmente ($\approx 20$ tokens por parámetro) para minimizar la pérdida.

### Libros de Texto, Revisiones y Monografías de Referencia

12. **LeCun, Y., Bengio, Y., & Hinton, G. (2015).** *Deep Learning.* Nature, 521(7553), 436–444. Síntesis histórica y conceptual de los tres pioneros del área que articula el aprendizaje de representaciones distribuidas, redes convolucionales y modelos secuenciales para audiencias científicas amplias.
13. **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning.* MIT Press. Monografía clásica de nivel posgrado que cubre teoría de optimización, regularización profunda, convoluciones, modelado de secuencias y modelos generativos profundos con rigor matemático sistemático.
14. **Prince, S. J. D. (2023).** *Understanding Deep Learning.* MIT Press. Texto contemporáneo excepcionalmente claro que integra redes residuales, normalización, Transformers, teoría del paisaje de pérdida, difusión y aprendizaje por refuerzo con derivaciones visuales y analíticas actualizadas.
