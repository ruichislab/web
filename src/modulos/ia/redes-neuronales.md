# Redes Neuronales Artificiales: El Motor Matemático del Aprendizaje Automático

A primera vista, una red neuronal artificial suena misteriosa, casi como un cerebro digital brillante; sin embargo, por debajo está construida con algo sorprendentemente concreto: filas de pequeños tomadores de decisiones conectados entre sí como un equipo ajustando perillas en una gran consola de sonido. Cada unidad escucha pistas de entrada, decide cuánto importa cada una y pasa su señal hacia adelante hasta que toda la red emite un veredicto. Partiendo de una intuición cotidiana y avanzando de forma gradual hacia el rigor de posgrado, este módulo desglosa cómo esas piezas sencillas e interconectadas se convierten en el motor matemático de la IA moderna. Formalmente, las Redes Neuronales Artificiales (RNA) son grafos computacionales parametrizados y diferenciables construidos mediante la composición de transformaciones afines lineales y no linealidades elemento a elemento o estructuradas, que aprenden representaciones jerárquicas de características de manera conjunta con la frontera de decisión mediante diferenciación automática en modo inverso (**retropropagación** o *backpropagation*) y optimización estocástica de primer orden, dominadas por su teoría de aproximación funcional, el cálculo matricial exacto de propagación de jacobianos, la dinámica de inicialización preservadora de varianza y las restricciones numéricas y de hardware del entrenamiento no convexo a gran escala.

> **Idea clave:** El poder de una red neuronal no radica en su fidelidad biológica, sino en componer multiplicaciones matriciales diferenciables con activaciones no lineales para que el **aprendizaje de representaciones y la optimización de la tarea ocurran simultáneamente** mediante gradientes exactos por regla de la cadena en modo inverso.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina estar frente a una enorme consola de sonido de estudio cubierta de cientos de pequeñas perillas de volumen organizadas en filas. El sonido de los instrumentos entra por la primera fila de perillas, viaja por filas intermedias que mezclan armonías y tonos, y finalmente sale por los altavoces del estudio. Al principio, todas las perillas están giradas al azar, así que la canción que sale por los altavoces suena como ruido molesto. Escuchas con atención, notas que la batería tapa la voz y rastreas hacia atrás desde los altavoces hasta las perillas responsables, girando cada una una fracción diminuta. Después de escuchar cientos de tomas y hacer miles de pequeños ajustes, toda la pared de perillas trabaja en armonía y produce audio nítido de estudio de manera automática.

Una **red neuronal artificial** funciona exactamente de la misma manera. A pesar de su nombre inspirado en el cerebro, no ocurre ningún pensamiento misterioso en su interior. Cada "neurona" es simplemente un pequeño puesto de control que recibe pistas, asigna un nivel de importancia a cada una (la posición de su perilla, llamada **peso**), añade un umbral propio sobre qué tan dispuesta está a activarse y envía una señal a la siguiente fila. De forma decisiva, cada unidad tiene un interruptor incorporado: si las pistas combinadas son débiles, permanece en silencio; cuando superan cierto umbral, se enciende. Apilar filas de estos pequeños interruptores permite que la red capture patrones curvos y flexibles que una sola regla recta jamás podría describir.

### Cómo Funciona en 3 Pasos Simples

1. **Enviar las pistas hacia adelante:** La información cruda —como los diminutos puntos de brillo de una foto o los datos de un pronóstico del clima— entra en la primera fila de unidades. Cada unidad combina sus pistas según la posición actual de sus perillas, decide con qué fuerza encenderse y pasa su señal a la fila siguiente hasta producir una respuesta final.
2. **Medir el error:** En la salida, la red entrega su mejor conjetura —por ejemplo, "80 por ciento seguro de que este número escrito a mano es un 7". Comparamos esa respuesta con el valor verdadero para saber qué tan lejos quedó.
3. **Rastrear el fallo hacia atrás y girar las perillas:** Partiendo del error en la salida, la red retrocede fila por fila preguntándole a cada perilla: "Si te hubieras girado un poquito más arriba o más abajo, ¿habría estado más cerca nuestra respuesta final?". Cada perilla se mueve un pequeño paso en la dirección útil, y repetir este ciclo con miles de ejemplos afina toda la consola.

### Ejemplo de la Vida Real

Piensa en la aplicación de tu banco cuando escanea un cheque escrito a mano con la cámara del teléfono. Nadie escribe un "4" o un "9" exactamente igual que otra persona: unos lo inclinan, otros le ponen lazos y otros escriben con prisa. Una red neuronal recibe los diminutos cuadros claros y oscuros de la imagen en su entrada. Las primeras unidades reaccionan a pequeños trazos inclinados y curvas; las unidades intermedias reconocen esquinas, bucles y líneas cruzadas; y las últimas unidades combinan esas pistas para votar por el dígito correcto. Incluso con caligrafía desordenada, una red bien ajustada acierta en una fracción de segundo.

### Lo Que Acabas de Aprender

- **Piezas simples crean comportamiento inteligente:** Una red neuronal consiste en capas de pequeñas unidades que ajustan perillas para ponderar pistas y pasar señales de principio a fin.
- **Los umbrales desbloquean patrones complejos:** Permitir que cada unidad guarde silencio o se active deja que muchas unidades juntas tracen fronteras curvas y sutiles en vez de líneas rígidas.
- **La corrección viaja hacia atrás:** El entrenamiento consiste en revisar el error final y retroceder paso a paso para que cada perilla sepa qué giro diminuto mejora la próxima predicción.

:::quickcheck Por Qué los Ajustes Gigantes Salen Mal
Imagina que intentas lograr agua tibia en una ducha muy sensible, pero en lugar de girar la llave con suavidad, la mueves de golpe de completamente helada a hirviendo cada vez que la sientes mal. ¿Qué ocurre y cómo refleja esto el ajuste de las perillas en una red neuronal?
:::answer
Te pasas del punto ideal una y otra vez, rebotando sin parar entre agua helada y agua hirviendo sin estabilizarte nunca en el medio. En una red neuronal, girar las perillas con pasos demasiado grandes produce exactamente ese mismo rebote descontrolado; el aprendizaje estable requiere **ajustes pequeños y constantes** para que las perillas converjan con suavidad hacia el equilibrio correcto.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La abstracción matemática de la neurona nació con Warren McCulloch y Walter Pitts (1943), quienes demostraron que redes de unidades binarias de umbral pueden computar circuitos lógicos booleanos arbitrarios. Frank Rosenblatt (1958) introdujo el **Perceptrón**, dotando a la unidad de umbral de una regla iterativa de actualización de pesos con convergencia demostrada para clases linealmente separables. Sin embargo, el análisis geométrico de Marvin Minsky y Seymour Papert en *Perceptrons* (1969) demostró que los perceptrones de una sola capa no pueden representar predicados no linealmente separables como la paridad (`XOR`), precipitando la primera gran contracción en la investigación conexionista.

El campo superó este obstáculo gracias a dos hitos teóricos y algorítmicos. Primero, Rumelhart, Hinton y Williams (1986) popularizaron la **retropropagación**, aplicando la diferenciación automática en modo inverso (derivada anteriormente por Linnainmaa, 1970, y Werbos, 1974) para entrenar representaciones ocultas en redes multicapa. Segundo, George Cybenko (1989) y Kurt Hornik (1991) demostraron los **Teoremas de Aproximación Universal**, probando que incluso una sola capa oculta suficientemente ancha con activación no polinómica es densa en el espacio de funciones continuas sobre compactos de $\mathbb{R}^d$. No obstante, escalar redes más allá de dos o tres capas siguió siendo frágil hasta que Glorot y Bengio (2010) y He et al. (2015) analizaron la propagación de varianza de activaciones y gradientes, estableciendo esquemas de inicialización rigurosos junto con activaciones no saturantes (ReLU, GELU, SiLU) y optimizadores adaptativos (Kingma y Ba, 2015; Loshchilov y Hutter, 2019).

### Formulación Formal del Problema

Sea $x \in \mathbb{R}^{d_0}$ un vector de entrada y $y \in \mathcal{Y}$ un objetivo. Una red neuronal feedforward de $L$ capas (Perceptrón Multicapa, MLP) define una familia parametrizada de funciones $f_\theta: \mathbb{R}^{d_0} \to \mathbb{R}^{d_L}$, donde $\theta = \{(W^{(\ell)}, b^{(\ell)})\}_{\ell=1}^L$ agrupa todas las matrices de pesos y vectores de sesgo. Dado un conjunto de entrenamiento $\{(x_i, y_i)\}_{i=1}^N$ y una función de pérdida diferenciable $\ell(f_\theta(x), y)$, el entrenamiento resuelve el problema generalmente no convexo de minimización del riesgo empírico:

$$
\hat{\theta} \in \arg\min_{\theta \in \mathbb{R}^P} \mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell\big(f_\theta(x_i), y_i\big) + \frac{\lambda}{2} \sum_{\ell=1}^{L} \|W^{(\ell)}\|_F^2
$$

donde $P = \sum_{\ell=1}^L (d_\ell d_{\ell-1} + d_\ell)$ es el número total de parámetros y $\|\cdot\|_F$ denota la norma de Frobenius.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $X$ | $\mathbb{R}^{B \times d_0}$ | Mini-lote de $B$ vectores de entrada de dimensión $d_0$ |
| $W^{(\ell)}, b^{(\ell)}$ | $\mathbb{R}^{d_\ell \times d_{\ell-1}}, \mathbb{R}^{d_\ell}$ | Matriz de pesos y vector de sesgo de la capa $\ell \in \{1, \dots, L\}$ |
| $z^{(\ell)}, a^{(\ell)}$ | $\mathbb{R}^{d_\ell}$ | Vectores de pre-activación y post-activación en la capa $\ell$ ($a^{(0)} = x$) |
| $Z^{(\ell)}, A^{(\ell)}$ | $\mathbb{R}^{B \times d_\ell}$ | Pre-activaciones y post-activaciones por lote de $B$ muestras |
| $\phi(\cdot), \phi'(\cdot)$ | $\mathbb{R} \to \mathbb{R}$ | Función de activación no lineal elemento a elemento y su derivada |
| $\delta^{(\ell)}$ | $\mathbb{R}^{d_\ell}$ | Sensibilidad local de error (adjunto) $\nabla_{z^{(\ell)}} \mathcal{L}$ |
| $J^{(\ell)}$ | $\mathbb{R}^{d_\ell \times d_{\ell-1}}$ | Jacobiano entre capas $\frac{\partial a^{(\ell)}}{\partial a^{(\ell-1)}}$ |
| $\odot$ | Operador binario | Producto de Hadamard (elemento a elemento) |
| $\mathcal{L}(\theta)$ | $\mathbb{R}$ | Objetivo escalar de mini-lote (pérdida más regularización) |

### 2.1 Recursión hacia Adelante y Aproximación Universal

> **Definición:** **Red Neuronal Feedforward de $L$ Capas.** Partiendo de $a^{(0)} = x \in \mathbb{R}^{d_0}$, la red calcula recursivamente para $\ell = 1, \dots, L - 1$:
> $$
> z^{(\ell)} = W^{(\ell)} a^{(\ell-1)} + b^{(\ell)}, \qquad a^{(\ell)} = \phi\big(z^{(\ell)}\big)
> $$
> seguido de la lectura afín de salida $f_\theta(x) = z^{(L)} = W^{(L)} a^{(L-1)} + b^{(L)} \in \mathbb{R}^{d_L}$ (aplicando mapas de salida como softmax dentro de la función de pérdida por estabilidad numérica).

> **Teorema:** **Teorema de Aproximación Universal (Cybenko, 1989; Hornik, 1991; Leshno et al., 1993).** Sea $K \subset \mathbb{R}^{d_0}$ un conjunto compacto y $\phi: \mathbb{R} \to \mathbb{R}$ cualquier función de activación continua y no polinómica. Entonces, para toda función continua $g \in C(K)$ y toda tolerancia $\varepsilon > 0$, existe un ancho finito $m \in \mathbb{Z}_{> 0}$ y parámetros $\{w_j \in \mathbb{R}^{d_0}, b_j \in \mathbb{R}, v_j \in \mathbb{R}\}_{j=1}^m$ tales que:
> $$
> \sup_{x \in K} \left| g(x) - \sum_{j=1}^{m} v_j\, \phi\big(w_j^\top x + b_j\big) \right| < \varepsilon
> $$

De manera crucial, este teorema garantiza la *existencia* de un aproximador superficial, pero no su *eficiencia*: alcanzar precisión $\varepsilon$ sobre funciones Lipschitz genéricas en $\mathbb{R}^{d_0}$ con una única capa oculta requiere ancho $m = \Omega(\varepsilon^{-d_0})$, una maldición exponencial de la dimensionalidad que motiva las arquitecturas composicionales profundas.

### 2.2 Retropropagación en Modo Inverso y Propagación de Jacobianos

Estimar $\nabla_\theta \mathcal{L}$ por diferencias finitas exigiría $O(P)$ pasadas hacia adelante, algo intratable cuando $P \ge 10^6$. La diferenciación automática en modo inverso calcula las $P$ derivadas parciales en **una pasada hacia adelante más una pasada hacia atrás**, almacenando activaciones intermedias y propagando los adjuntos $\delta^{(\ell)} = \frac{\partial \mathcal{L}}{\partial z^{(\ell)}} \in \mathbb{R}^{d_\ell}$ desde la salida hacia la entrada.

En la capa de salida $L$, $\delta^{(L)} = \frac{\partial \mathcal{L}}{\partial z^{(L)}}$ (para entropía cruzada con probabilidades softmax $p = \text{softmax}(z^{(L)})$ y etiqueta *one-hot* $y$, se simplifica exactamente a $\delta^{(L)} = p - y$). Para cada capa oculta $\ell = L - 1, \dots, 1$, la regla de la cadena multivariante a través de $z^{(\ell)} \to a^{(\ell)} \to z^{(\ell+1)}$ produce:

$$
\delta^{(\ell)} = \frac{\partial \mathcal{L}}{\partial z^{(\ell)}} = \left(\frac{\partial a^{(\ell)}}{\partial z^{(\ell)}}\right)^\top \left(\frac{\partial z^{(\ell+1)}}{\partial a^{(\ell)}}\right)^\top \frac{\partial \mathcal{L}}{\partial z^{(\ell+1)}} = \Big((W^{(\ell+1)})^\top \delta^{(\ell+1)}\Big) \odot \phi'\big(z^{(\ell)}\big)
$$

Una vez obtenido $\delta^{(\ell)}$, los gradientes de parámetros para un ejemplo individual resultan inmediatamente:

$$
\frac{\partial \mathcal{L}}{\partial W^{(\ell)}} = \delta^{(\ell)} \big(a^{(\ell-1)}\big)^\top \in \mathbb{R}^{d_\ell \times d_{\ell-1}}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(\ell)}} = \delta^{(\ell)} \in \mathbb{R}^{d_\ell}
$$

En notación matricial por lotes con $A^{(\ell-1)} \in \mathbb{R}^{B \times d_{\ell-1}}$ y $\Delta^{(\ell)} \in \mathbb{R}^{B \times d_\ell}$ (donde cada fila ya incluye el factor $1/B$ del promedio sobre el lote):

$$
\nabla_{W^{(\ell)}} \mathcal{L} = \big(\Delta^{(\ell)}\big)^\top A^{(\ell-1)}, \qquad \nabla_{b^{(\ell)}} \mathcal{L} = \mathbf{1}_B^\top \Delta^{(\ell)}, \qquad \Delta^{(\ell-1)} = \Big(\Delta^{(\ell)} W^{(\ell)}\Big) \odot \phi'\big(Z^{(\ell-1)}\big)
$$

Inspeccionar el jacobiano completo entrada-salida revela por qué fallan las redes profundas ingenuas:

$$
\frac{\partial a^{(L-1)}}{\partial a^{(0)}} = \prod_{\ell = L-1}^{1} J^{(\ell)}, \qquad J^{(\ell)} = \text{diag}\!\Big(\phi'\big(z^{(\ell)}\big)\Big) W^{(\ell)}
$$

Si los valores singulares típicos de $J^{(\ell)}$ promedian $\gamma \neq 1$, la norma del gradiente escala exponencialmente con la profundidad como $\gamma^L$, desvaneciéndose a cero si $\gamma < 1$ o explotando hacia `Inf`/`NaN` si $\gamma > 1$.

### 2.3 Inicialización Preservadora de Varianza (Glorot y Kaiming)

Para mantener tanto la varianza de la señal hacia adelante como la varianza del gradiente hacia atrás en $O(1)$ al inicio del entrenamiento, asumimos pesos $W_{ij}^{(\ell)}$ i.i.d. con media cero y varianza $\sigma_W^2$, sesgos $b^{(\ell)} = 0$ y entradas $a_j^{(\ell-1)}$ independientes de $W^{(\ell)}$ con igual segundo momento:

$$
\text{Var}\big(z_i^{(\ell)}\big) = \text{Var}\!\left(\sum_{j=1}^{d_{\ell-1}} W_{ij}^{(\ell)} a_j^{(\ell-1)}\right) = d_{\ell-1}\, \text{Var}\big(W_{ij}^{(\ell)}\big)\, \mathbb{E}\!\left[\big(a_j^{(\ell-1)}\big)^2\right]
$$

1. **Activaciones Lineales / Simétricas (Glorot / Xavier, 2010):** Cerca de cero, $\tanh(z) \approx z$, por lo que $\mathbb{E}[(a_j^{(\ell-1)})^2] \approx \text{Var}(z_j^{(\ell-1)})$. Exigir $\text{Var}(z^{(\ell)}) = \text{Var}(z^{(\ell-1)})$ impone $\sigma_W^2 = \frac{1}{d_{\ell-1}}$ hacia adelante y $\sigma_W^2 = \frac{1}{d_\ell}$ hacia atrás; Glorot adopta la media armónica:
$$
\text{Var}\big(W_{ij}^{(\ell)}\big) = \frac{2}{d_{\ell-1} + d_\ell}
$$
2. **Unidades Lineales Rectificadas (He / Kaiming, 2015):** Para $a = \text{ReLU}(z) = \max(0, z)$ con $z$ simétrico de media cero, exactamente la mitad de la distribución se anula, dando $\mathbb{E}[(a_j^{(\ell-1)})^2] = \frac{1}{2}\text{Var}(z_j^{(\ell-1)})$. Preservar la varianza exige por tanto:
$$
\frac{1}{2}\, d_{\ell-1}\, \text{Var}\big(W_{ij}^{(\ell)}\big) = 1 \implies \text{Var}\big(W_{ij}^{(\ell)}\big) = \frac{2}{d_{\ell-1}}
$$

### Complejidad Computacional y de Memoria

| Operación / Estado | Complejidad Asintótica | Contabilidad Práctica (MLP denso, $P$ parámetros, lote $B$) |
| :--- | :--- | :--- |
| Pasada hacia adelante (GEMMs) | $O\!\left(B \sum_{\ell=1}^L d_{\ell-1} d_\ell\right)$ | $\approx 2 B P$ FLOPs ($1$ producto + $1$ suma por peso) |
| Pasada hacia atrás (grad. datos + pesos) | $O\!\left(B \sum_{\ell=1}^L d_{\ell-1} d_\ell\right)$ | $\approx 4 B P$ FLOPs ($2\times$ adelante: $\Delta W$ y $\Delta^\top A$) |
| Paso completo de entrenamiento | $O(B P)$ | $\approx 6 B P$ FLOPs por paso de optimización |
| Caché de activaciones (backprop) | $O\!\left(B \sum_{\ell=1}^{L-1} d_\ell\right)$ | Escala linealmente con profundidad $L$ y tamaño de lote $B$ |
| Estados de AdamW en precisión mixta | $O(P)$ | $16P$ bytes ($2P$ pesos bf16 + $2P$ grads + $4P$ maestro fp32 + $8P$ $m,v$) |

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Las bibliotecas modernas (PyTorch, JAX, Triton) ejecutan las multiplicaciones matriciales en *tensor cores* de GPU en `bfloat16`/`fp16` mientras mantienen copias maestras de pesos y momentos del optimizador en `float32` para evitar que actualizaciones pequeñas se redondeen a cero. Estructuralmente, los MLP actuales estabilizan el flujo de gradientes con **Pre-RMSNorm**, **activaciones suaves GELU o compuertas SwiGLU**, **recorte global por norma de gradiente** (*gradient clipping*) y **decaimiento de pesos desacoplado (AdamW)**.

La siguiente implementación de referencia en NumPy expone de forma transparente el cálculo matricial analítico completo (adelante y atrás) de un MLP de 2 capas con Pre-RMSNorm, GELU, inicialización de He/Glorot, entropía cruzada estabilizada por *log-sum-exp*, recorte global de gradiente y AdamW.

```python
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


def gelu_forward_backward(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aproximacion tanh de GELU y su derivada analitica exacta.
    Args:
        z: [B, D] tensor de pre-activacion.
    Returns:
        (out [B, D], d_out_dz [B, D])
    """
    c = np.sqrt(2.0 / np.pi)
    inner = c * (z + 0.044715 * (z ** 3))                        # [B, D]
    t = np.tanh(inner)                                           # [B, D]
    out = 0.5 * z * (1.0 + t)                                    # [B, D]
    sech2 = 1.0 - t * t                                          # [B, D]
    d_inner = c * (1.0 + 3.0 * 0.044715 * (z ** 2))              # [B, D]
    d_out_dz = 0.5 * (1.0 + t) + 0.5 * z * sech2 * d_inner       # [B, D]
    return out, d_out_dz


class RMSNorm:
    """Normalizacion Root Mean Square con jacobiano inverso exacto."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.gamma = np.ones((1, dim), dtype=np.float64)         # [1, D]
        self.eps = eps
        self._cache: Tuple[np.ndarray, np.ndarray] = (np.empty(0), np.empty(0))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Normaliza sobre el ultimo eje: [B, D] -> [B, D]."""
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)  # [B, 1]
        self._cache = (x, inv_rms)
        return (x * inv_rms) * self.gamma                        # [B, D]

    def backward(self, dout: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calcula (dx [B, D], dgamma [1, D]) desde el gradiente entrante dout [B, D]."""
        x, inv_rms = self._cache
        D = x.shape[-1]
        x_hat = x * inv_rms                                      # [B, D]
        dgamma = np.sum(dout * x_hat, axis=0, keepdims=True)     # [1, D]
        dy = dout * self.gamma                                   # [B, D]
        proj = np.sum(dy * x_hat, axis=-1, keepdims=True) / D    # [B, 1]
        dx = inv_rms * (dy - x_hat * proj)                       # [B, D]
        return dx, dgamma


class AnalyticalMLP:
    """
    MLP de 2 capas con Pre-RMSNorm, retropropagacion analitica,
    AdamW desacoplado y recorte global de norma L2 del gradiente.
    """

    def __init__(self, d_in: int, d_hidden: int, d_out: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.norm = RMSNorm(d_in)
        # Inicializacion He para capa oculta GELU/ReLU; Glorot para salida
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_hidden, d_in))       # [H, D]
        self.b1 = np.zeros((1, d_hidden), dtype=np.float64)                         # [1, H]
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / d_hidden), size=(d_out, d_hidden))  # [C, H]
        self.b2 = np.zeros((1, d_out), dtype=np.float64)                            # [1, C]

        self.step_count = 0
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        for name, param in self.named_params().items():
            self.m[name] = np.zeros_like(param)
            self.v[name] = np.zeros_like(param)

    def named_params(self) -> Dict[str, np.ndarray]:
        return {
            "gamma": self.norm.gamma,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
        }

    def forward_backward(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        Args:
            X: [B, D] caracteristicas de entrada.
            y: [B] etiquetas enteras en [0, C-1].
        Returns:
            (perdida_entropia_cruzada, gradientes_por_parametro)
        """
        B = X.shape[0]
        # --- Pasada hacia adelante ---
        x_norm = self.norm.forward(X)                            # [B, D]
        z1 = x_norm @ self.W1.T + self.b1                        # [B, H]
        a1, dgelu = gelu_forward_backward(z1)                    # [B, H], [B, H]
        logits = a1 @ self.W2.T + self.b2                        # [B, C]

        # Log-softmax numericamente estable y perdida NLL
        shifted = logits - np.max(logits, axis=1, keepdims=True) # [B, C]
        log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_z                              # [B, C]
        probs = np.exp(log_probs)                                # [B, C]
        loss = -float(np.mean(log_probs[np.arange(B), y]))

        # --- Retropropagacion analitica ---
        dlogits = probs.copy()                                   # [B, C]
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= float(B)                                      # [B, C]

        dW2 = dlogits.T @ a1                                     # [C, H]
        db2 = np.sum(dlogits, axis=0, keepdims=True)             # [1, C]
        da1 = dlogits @ self.W2                                  # [B, H]

        dz1 = da1 * dgelu                                        # [B, H]
        dW1 = dz1.T @ x_norm                                     # [H, D]
        db1 = np.sum(dz1, axis=0, keepdims=True)                 # [1, H]
        dx_norm = dz1 @ self.W1                                  # [B, D]
        _, dgamma = self.norm.backward(dx_norm)                  # [1, D]

        grads = {"gamma": dgamma, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        return loss, grads

    def adamw_step(
        self,
        grads: Dict[str, np.ndarray],
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> float:
        """Aplica recorte global de norma L2 del gradiente y paso AdamW desacoplado."""
        self.step_count += 1
        total_norm_sq = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = float(np.sqrt(total_norm_sq))
        clip_coef = min(1.0, max_grad_norm / (grad_norm + 1e-12))

        params = self.named_params()
        for name, p in params.items():
            g = grads[name] * clip_coef
            # Aplicar weight decay solo a matrices 2D (excluir sesgos y escalas de norma)
            if p.ndim == 2 and name.startswith("W"):
                p -= lr * weight_decay * p
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * g
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (g * g)
            m_hat = self.m[name] / (1.0 - beta1 ** self.step_count)
            v_hat = self.v[name] / (1.0 - beta2 ** self.step_count)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        return grad_norm
```

### Compromisos de Hardware y Precisión Numérica

1. **Precisión Mixta `bfloat16` frente a `float16`:** En GPUs, `fp16` (5 bits de exponente, máximo $65{,}504$) sufre desbordamientos y subdesbordamientos frecuentes durante la retropropagación, exigiendo escalado dinámico de pérdida (*loss scaling*). Los aceleradores modernos (NVIDIA Ampere/Hopper, Google TPU) prefieren `bfloat16` (8 bits de exponente, mismo rango dinámico que `fp32` hasta $\approx 3.4 \times 10^{38}$ con 7 bits de mantisa), eliminando inestabilidades de escalado mientras ahorran $2\times$ de ancho de banda de memoria.
2. **Decaimiento de Pesos Desacoplado (AdamW):** En Adam estándar con penalización $\ell_2$ sumada a la pérdida, el término de regularización queda dividido por $\sqrt{\hat{v}_t}$, debilitando el encogimiento en parámetros con gradientes históricos grandes. Loshchilov y Hutter (2019) demostraron que desacoplar el decaimiento ($W \leftarrow (1 - \eta \lambda) W - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$) restaura la regularización isotrópica y mejora consistentemente la generalización.
3. **Regularización Selectiva:** Las escalas de normalización (`RMSNorm`/`LayerNorm` $\gamma$) y los sesgos se excluyen del *weight decay* para que las capas de normalización puedan calibrar libremente la amplitud de salida sin competir contra la penalización.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

La geometría de la función de activación gobierna directamente el flujo de gradientes, la suavidad representacional y el rendimiento de cómputo en hardware.

| Función de Activación | Fórmula $\phi(z)$ | Rango de $\phi'(z)$ | Centrada en Cero | Riesgo de Neuronas Muertas | Rol Moderno Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Sigmoid | $\frac{1}{1 + e^{-z}}$ | $(0, 0.25]$ | No | Saturación severa | Probabilidades binarias / compuertas |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(0, 1]$ | Sí | Saturación para $\lvert z \rvert > 3$ | Compuertas recurrentes, control acotado |
| ReLU | $\max(0, z)$ | $\{0, 1\}$ | No | Moderado–Alto (*dying ReLU*) | CNN clásicas, inferencia ultrarrápida |
| LeakyReLU ($\alpha$) | $\max(\alpha z, z)$ | $\{\alpha, 1\}$ | Casi centrada | Eliminado | Discriminadores GAN, MLPs tabulares |
| GELU | $z \cdot \Phi(z)$ | $[-0.17, 1.17]$ | Casi centrada | Eliminado | MLPs de BERT, ViT, GPT-2/GPT-3 |
| SwiGLU | $\text{SiLU}(x W_1) \odot (x W_2)$ | Suave, positiva no acotada | Casi centrada | Eliminado | LLMs de frontera (PaLM, Llama, Qwen) |

> **Modo de fallo:** **Desvanecimiento/Explosión de Gradientes y Síndrome de ReLU Muerta.** Al apilar activaciones saturantes (como Sigmoid, donde $\max_z \sigma'(z) = 0.25$) sin normalización ni conexiones residuales, los gradientes retropropagados decaen al menos como $4^{-L}$, anulándose por debajo de la precisión `fp32` en menos de 15 capas. Por el contrario, con ReLU y una tasa de aprendizaje excesiva, un único paso grande puede desplazar el sesgo de una neurona a valores negativos tales que $z_i < 0$ para todo el conjunto de datos; como $\phi'(z) = 0$ para $z < 0$, la unidad recibe gradiente cero de forma irreversible.

> **Modo de fallo:** **Colapso de Rango (*Rank Collapse*) y Cuellos de Botella Representacionales.** En MLPs profundos mal inicializados o sin rutas residuales, las similitudes coseno entre representaciones de entradas distintas convergen hacia $1$ cuando $L \to \infty$ (todas las entradas colapsan a un subespacio de rango 1). Aunque la pérdida de entrenamiento descienda inicialmente, el colapso de rango destruye la diversidad direccional del gradiente e impide la generalización.

### Fronteras Abiertas de Investigación

1. **Parametrización de Actualización Máxima ($\mu$P) frente al Régimen NTK:** En el límite de ancho infinito del *Neural Tangent Kernel* (NTK) bajo parametrización estándar, los pesos apenas se mueven y la red degenera en una máquina de kernel fija sin aprendizaje de características. La teoría $\mu$P (Yang et al., 2021) deriva escalados exactos de inicialización y tasas de aprendizaje que preservan el aprendizaje real de representaciones y permiten transferir hiperparámetros de modelos pequeños a modelos masivos sin reajuste.
2. **Superposición e Interpretabilidad Mecanística:** Las redes neuronales suelen codificar más conceptos independientes que neuronas disponibles ($M \gg d$) disponiendo vectores de características en politopos casi ortogonales (superposición), lo que explica la polisemia neuronal y motiva el uso de autoencoders dispersos para aislar circuitos internos.
3. **Conectividad Lineal de Modos:** Empíricamente, dos redes entrenadas desde semillas aleatorias distintas suelen residir en la misma cuenca de baja pérdida módulo permutaciones de neuronas, desafiando la intuición clásica de mínimos locales aislados en optimización no convexa de alta dimensión.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Inicialización Preservadora de Varianza para LeakyReLU
Considere una capa $z^{(\ell)} = W^{(\ell)} a^{(\ell-1)}$ con $a^{(\ell-1)} = \text{LeakyReLU}_\alpha(z^{(\ell-1)})$, donde $\text{LeakyReLU}_\alpha(z) = z$ si $z > 0$ y $\alpha z$ si $z \le 0$ ($\alpha \in [0, 1]$). Suponga que $z^{(\ell-1)}$ posee una distribución simétrica de media cero con varianza $v$, y que los pesos $W_{ij}^{(\ell)}$ son i.i.d. con media $0$ y varianza $\sigma_W^2$, independientes de $a^{(\ell-1)}$.
1. Calcule $\mathbb{E}\big[(a_j^{(\ell-1)})^2\big]$ en función de $v$ y $\alpha$.
2. Derive la varianza exacta $\sigma_W^2$ que preserva $\text{Var}(z_i^{(\ell)}) = v$, y verifique que recupera la inicialización de He en $\alpha = 0$ y la lineal en $\alpha = 1$.
:::solution
1. Por simetría de la distribución de $z = z_j^{(\ell-1)}$ centrada en cero, $\mathbb{P}(z > 0) = \mathbb{P}(z \le 0) = \frac{1}{2}$ y $\mathbb{E}[z^2 \mid z > 0] = \mathbb{E}[z^2 \mid z \le 0] = v$. Por la ley de la esperanza total:
$$
\mathbb{E}[a^2] = \frac{1}{2}\mathbb{E}[z^2 \mid z > 0] + \frac{1}{2}\mathbb{E}[\alpha^2 z^2 \mid z \le 0] = \frac{1 + \alpha^2}{2}\, v
$$
2. Como $W_{ij}^{(\ell)}$ tiene media $0$ y es independiente de $a_j^{(\ell-1)}$, resulta $\mathbb{E}[z_i^{(\ell)}] = 0$ y:
$$
\text{Var}(z_i^{(\ell)}) = d_{\ell-1}\, \sigma_W^2\, \mathbb{E}[(a_j^{(\ell-1)})^2] = d_{\ell-1}\, \sigma_W^2\, \frac{1 + \alpha^2}{2}\, v
$$
Imponiendo $\text{Var}(z_i^{(\ell)}) = v$ se obtiene la inicialización exacta de Kaiming para LeakyReLU:
$$
\sigma_W^2 = \frac{2}{(1 + \alpha^2)\, d_{\ell-1}}
$$
En los casos límite: para $\alpha = 0$ (ReLU) se obtiene $\sigma_W^2 = \frac{2}{d_{\ell-1}}$; para $\alpha = 1$ (identidad lineal) se obtiene $\sigma_W^2 = \frac{1}{d_{\ell-1}}$.
:::

:::exercise Contabilidad Exacta de FLOPs en Pasada Adelante y Atrás
Considere una capa lineal por lotes $Y = X W^\top + \mathbf{1}_B b^\top$ con $X \in \mathbb{R}^{B \times d_{\text{in}}}$, $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ y $b \in \mathbb{R}^{d_{\text{out}}}$.
1. Escriba las multiplicaciones matriciales exactas de retropropagación para $\nabla_X \mathcal{L}$ y $\nabla_W \mathcal{L}$ dado el gradiente entrante $G = \nabla_Y \mathcal{L} \in \mathbb{R}^{B \times d_{\text{out}}}$.
2. Cuente exactamente las operaciones de punto flotante (multiplicación-suma = 2 FLOPs) de la pasada hacia adelante y de ambas GEMMs hacia atrás, demostrando por qué un paso completo de entrenamiento cuesta aproximadamente $6 B d_{\text{in}} d_{\text{out}}$ FLOPs.
:::solution
1. Dado $G = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{B \times d_{\text{out}}}$:
- Gradiente respecto a la entrada (propagado a la capa previa): $\nabla_X \mathcal{L} = G W \in \mathbb{R}^{B \times d_{\text{in}}}$.
- Gradiente respecto a los pesos (para el optimizador): $\nabla_W \mathcal{L} = G^\top X \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.
2. Multiplicar una matriz $(m \times k)$ por una $(k \times n)$ requiere $m n k$ productos y $m n (k - 1) \approx m n k$ sumas, es decir, $2 m n k$ FLOPs:
- Adelante $X W^\top$: $(B \times d_{\text{in}}) \cdot (d_{\text{in}} \times d_{\text{out}}) \implies 2 B d_{\text{in}} d_{\text{out}}$ FLOPs.
- Atrás gradiente de entrada $G W$: $(B \times d_{\text{out}}) \cdot (d_{\text{out}} \times d_{\text{in}}) \implies 2 B d_{\text{in}} d_{\text{out}}$ FLOPs.
- Atrás gradiente de pesos $G^\top X$: $(d_{\text{out}} \times B) \cdot (B \times d_{\text{in}}) \implies 2 B d_{\text{in}} d_{\text{out}}$ FLOPs.

Sumando las tres multiplicaciones obtenemos $2 + 2 + 2 = 6 B d_{\text{in}} d_{\text{out}}$ FLOPs, es decir, $6 B$ FLOPs por parámetro de peso.
:::

:::exercise Cuantificación del Desvanecimiento Exponencial en Redes Sigmoid Profundas
Suponga una red escalar en cadena de $L = 20$ capas que calcula $a^{(\ell)} = \sigma(w_\ell a^{(\ell-1)})$ con la sigmoide estándar $\sigma(z) = (1 + e^{-z})^{-1}$ y pesos acotados $|w_\ell| \le 1$ para todo $\ell = 1, \dots, 20$.
1. Demuestre que $\sup_{z \in \mathbb{R}} \sigma'(z) = \frac{1}{4}$.
2. Obtenga una cota superior para $\left|\frac{\partial a^{(20)}}{\partial a^{(0)}}\right|$ e interprete qué sucede con el gradiente en precisión simple IEEE-754 (`fp32`, épsilon de máquina $\approx 1.19 \times 10^{-7}$).
:::solution
1. Derivando $\sigma(z) = (1 + e^{-z})^{-1}$ obtenemos $\sigma'(z) = \sigma(z)(1 - \sigma(z))$. Sea $p = \sigma(z) \in (0, 1)$; la expresión cuadrática $p(1 - p) = \frac{1}{4} - \left(p - \frac{1}{2}\right)^2$ alcanza su máximo global estricto de $\frac{1}{4}$ en $p = \frac{1}{2}$ (es decir, en $z = 0$).
2. Aplicando la regla de la cadena a través de las $L = 20$ capas:
$$
\left|\frac{\partial a^{(20)}}{\partial a^{(0)}}\right| = \prod_{\ell=1}^{20} \left|w_\ell\, \sigma'(z^{(\ell)})\right| \le \prod_{\ell=1}^{20} \left(1 \cdot \frac{1}{4}\right) = 4^{-20} = 2^{-40} \approx 9.09 \times 10^{-13}
$$
Incluso en el punto de operación más favorable ($z^{(\ell)} = 0$ en cada capa), los gradientes de la primera capa se atenúan en más de 12 órdenes de magnitud respecto a la salida. En `fp32`, sumar una actualización de orden $10^{-13}$ a un parámetro de orden $O(1)$ cae cinco órdenes de magnitud por debajo del épsilon de máquina ($1.19 \times 10^{-7}$), redondeándose a **cero exacto** e impidiendo cualquier aprendizaje en las capas iniciales.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **McCulloch, W. S., & Pitts, W. (1943).** *A Logical Calculus of the Ideas Immanent in Nervous Activity.* Bulletin of Mathematical Biophysics, 5(4), 115–133. Propone el primer modelo matemático formal de la neurona de umbral lineal y demuestra que redes de unidades binarias pueden realizar proposiciones lógicas arbitrarias; origen conceptual del conexionismo computacional.
2. **Rosenblatt, F. (1958).** *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain.* Psychological Review, 65(6), 386–408. Introduce la regla de aprendizaje del perceptrón para clasificación lineal mediante actualización iterativa por errores, sentando las bases geométricas de los hiperplanos separadores y el análisis de convergencia en pasos finitos.
3. **Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986).** *Learning Representations by Back-Propagating Errors.* Nature, 323(6088), 533–536. Populariza la diferenciación automática en modo inverso (retropropagación) para entrenar perceptrones multicapa con unidades ocultas, demostrando que las representaciones internas pueden aprenderse de extremo a extremo mediante la regla de la cadena.
4. **Cybenko, G. (1989).** *Approximation by Superpositions of a Sigmoidal Function.* Mathematics of Control, Signals and Systems, 2(4), 303–314. Demuestra mediante el teorema de Hahn–Banach y representación de Riesz que las redes de una sola capa oculta con activación sigmoidal son densas en el espacio de funciones continuas sobre compactos de $\mathbb{R}^d$; primera prueba clásica de aproximación universal.
5. **Hornik, K. (1991).** *Approximation Capabilities of Multilayer Feedforward Networks.* Neural Networks, 4(2), 251–257. Generaliza la aproximación universal demostrando que la capacidad aproximadora proviene de la arquitectura multicapa *feedforward* y no de la sigmoide en particular, bastando cualquier activación continua, acotada y no constante (y posteriormente cualquier función no polinómica).

### Arquitecturas Modernas, Teoría y Escalamiento Empírico

6. **Glorot, X., & Bengio, Y. (2010).** *Understanding the Difficulty of Training Deep Feedforward Neural Networks.* Proceedings of the 13th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 9, 249–256. Analiza el colapso y la explosión de varianza de activaciones y gradientes a través de la profundidad, derivando la inicialización Xavier/Glorot para preservar la escala espectral en activaciones simétricas.
7. **He, K., Zhang, X., Ren, S., & Sun, J. (2015).** *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.* Proceedings of the IEEE International Conference on Computer Vision (ICCV), 1026–1034. [arXiv:1502.01852](https://arxiv.org/abs/1502.01852). Deriva la inicialización Kaiming/He ($\text{Var}(W) = 2 / d_{\text{in}}$) teniendo en cuenta el factor de atenuación $1/2$ de ReLU e introduce PReLU, habilitando el entrenamiento estable desde cero de redes rectificadas profundas.
8. **Kingma, D. P., & Ba, J. (2015).** *Adam: A Method for Stochastic Optimization.* International Conference on Learning Representations (ICLR). [arXiv:1412.6980](https://arxiv.org/abs/1412.6980). Propone un optimizador estocástico de primer orden que combina promedios móviles exponenciales de primer y segundo momento con corrección de sesgo; caballo de batalla de la optimización de redes neuronales modernas.
9. **Hendrycks, D., & Gimpel, K. (2016).** *Gaussian Error Linear Units (GELUs).* [arXiv:1606.08415](https://arxiv.org/abs/1606.08415). Introduce la activación suave y no monótona $\text{GELU}(x) = x\Phi(x)$, que pondera las entradas según su probabilidad acumulada gaussiana y evita el problema de neuronas muertas; estándar de facto en bloques *feedforward* de Transformers modernos.
10. **Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization.* International Conference on Learning Representations (ICLR). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). Demuestra que la regularización $\ell_2$ y el decaimiento de pesos no son equivalentes en optimizadores adaptativos y formula **AdamW**, desacoplando el decaimiento multiplicativo del precondicionador de varianza para mejorar sustancialmente la generalización.

### Libros de Texto, Revisiones y Monografías de Referencia

11. **Goodfellow, I., Bengio, Y., & Courville, A. (2016).** *Deep Learning.* MIT Press. Texto de posgrado de referencia que consolida álgebra lineal, optimización no convexa, retropropagación en grafos computacionales, regularización y representaciones distribuidas en redes neuronales profundas.
12. **Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018).** *Automatic Differentiation in Machine Learning: A Survey.* Journal of Machine Learning Research (JMLR), 18(153), 1–43. [arXiv:1502.05767](https://arxiv.org/abs/1502.05767). Revisión rigurosa que contrasta la diferenciación simbólica, numérica y automática (modos directo e inverso), explicando los fundamentos de programación diferenciable detrás de PyTorch y JAX.
13. **Bishop, C. M., & Bishop, H. (2024).** *Deep Learning: Foundations and Concepts.* Springer. Tratado moderno que unifica redes neuronales clásicas, cálculo matricial de gradientes, regularización, arquitecturas profundas contemporáneas e inferencia probabilística con derivaciones claras de principio a fin.
