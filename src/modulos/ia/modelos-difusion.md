# Modelos de Difusión, EDEs Basadas en Score y Flow Matching

¿Cómo logra una inteligencia artificial pintar una fotografía impresionante, componer un sonido realista o diseñar una molécula nunca antes vista a partir de una simple frase que escribes? Los modelos modernos de difusión y de flujo consiguen esta hazaña aprendiendo a transformar estática pura y sin sentido en creaciones nítidas y detalladas, un paso suave a la vez. En esta lección comenzamos con intuición cotidiana y sencilla —sin necesidad de ecuaciones— antes de escalar paso a paso hacia las matemáticas de nivel posgrado de la difusión por eliminación de ruido, las ecuaciones diferenciales estocásticas basadas en *score*, los Transformers latentes y el *flow matching* por transporte óptimo.

> **Idea clave:** La difusión por eliminación de ruido, las ecuaciones diferenciales estocásticas basadas en *score* y el *flow matching* por transporte óptimo son instancias matemáticamente unificadas de transporte de medida en tiempo continuo: una red neuronal estima el *score* de Stein $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ o el campo de velocidad marginal $v_t(\mathbf{x})$ cuya ecuación diferencial transporta determinista o estocásticamente ruido gaussiano hacia la variedad de los datos.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina encender un televisor antiguo sin señal. La pantalla está cubierta de nieve parpadeante en blanco y negro: pura estática aleatoria. Ahora imagina a un escultor maestro observando esa pared de estática y retirando con delicadeza diminutos granos de ruido, poco a poco. Primero aparecen formas vagas: un cielo cálido, la curva de una colina. Unas pasadas después surgen contornos más definidos: pinos, una cabaña de madera, ventanas iluminadas. En la última pasada desaparece todo rastro de estática, dejando atrás una fotografía nítida y realista que jamás había existido.

Ese es el gran secreto detrás de los **modelos de difusión**, los motores que impulsan herramientas como Midjourney, Stable Diffusion y Flux. En lugar de intentar pintar una obra compleja de un solo salto arriesgado, un modelo de difusión divide la creación en decenas de pequeños pasos manejables de limpieza. Y lo mejor es cómo aprende a limpiar la estática: primero observa el proceso exactamente inverso, tomando fotos reales y cubriéndolas poco a poco de nieve hasta que no queda nada reconocible.

### Cómo Funciona en 3 Pasos Simples

1. **Practicar arruinando fotos a propósito (Adición de ruido):** Durante el entrenamiento, la IA toma millones de imágenes reales —por ejemplo, un perro en la playa— y espolvorea un poquito de estática aleatoria encima, luego un poco más y otro poco más, hasta que la foto se convierte en pura nieve de televisor. Como la IA ve cada etapa del desorden, sabe con exactitud qué estática se agregó en cada instante.
2. **Convertirse en experta restauradora (Limpieza inversa):** Luego, la IA practica el juego al revés. Le entregamos una foto borrosa y a medio ensuciar y le preguntamos: "¿Qué puntos de aquí son solo estática aleatoria y cómo empujamos la imagen de vuelta hacia la claridad?". Tras practicar millones de veces junto con descripciones de texto, el modelo se vuelve asombrosamente hábil para detectar ruido y convertir manchas difusas en pelaje, olas y luz solar.
3. **Crear de la nada siguiendo tus palabras (Generación guiada):** Cuando escribes una instrucción como "un astronauta cabalgando en Marte", le damos a la IA una pantalla nueva de estática totalmente aleatoria. Paso a paso, la IA quita lo que parece ruido mientras orienta suavemente las formas emergentes para que coincidan con tu frase. Mejoras más recientes llamadas **emparejamiento de flujo** (*flow matching*) incluso enseñan a la IA a tomar una autopista recta desde la estática hasta la imagen final, acelerando enormemente el proceso sin perder calidad.

### Ejemplo de la Vida Real

Piensa en restaurar una fotografía familiar dañada o en limpiar el vapor de un espejo del baño después de una ducha caliente. No adivinas cada pestaña de un solo golpe. Al principio, al pasar la mano quitas una capa de niebla y solo distingues el contorno general del rostro. Otra pasada revela los ojos y el cabello. Un último toque suave deja cada detalle cristalino. Cuando creas un cartel para un evento escolar o una ilustración para un artículo con un generador de imágenes de IA, el sistema ejecuta ese mismo ciclo de desempañado decenas de veces en pocos segundos, guiado por tus palabras para que la imagen final coincida con la escena que imaginaste.

### Lo Que Acabas de Aprender

- **Crear es limpiar en sentido inverso:** Los modelos de difusión aprenden a fabricar imágenes nuevas practicando cómo eliminar estática aleatoria un pequeño paso a la vez.
- **Muchos pasos pequeños superan un gran intento:** Dividir una tarea artística difícil en refinamientos breves evita resultados borrosos o deformados y conserva detalles nítidos.
- **El texto funciona como brújula:** Tu descripción escrita dirige cada paso de limpieza para que la escena que surge corresponda a tu idea en lugar de convertirse en una foto al azar.

:::quickcheck ¿Por qué limpiar la estática en muchos pasos pequeños en vez de un solo salto?
Supón que le pides a un generador de imágenes de IA que convierta una pantalla llena de nieve aleatoria en el paisaje nocturno de una ciudad. ¿Por qué el modelo obtiene resultados muchísimo más nítidos y realistas al limpiar la estática en 20 a 50 pasos graduales en lugar de intentar adivinar toda la foto de rascacielos en un solo intento?
:::answer
Adivinar una escena detallada completa a partir de estática pura de un solo golpe es demasiado ambiguo: existen millones de ciudades posibles, así que un único intento tiende a promediarlas en una mancha borrosa. Al trabajar en pasos pequeños, cada ronda solo resuelve un reto de limpieza sencillo: primero cielo y horizonte, luego siluetas de edificios y al final ventanas y luces. Cada paso consolida decisiones coherentes para que la imagen final quede limpia y definida.
:::

---

## 1. Contexto Histórico y Formulación del Problema

Los cimientos probabilísticos del modelado generativo por difusión provienen de dos corrientes convergentes. Sohl-Dickstein et al. (2015) se inspiraron en la termodinámica fuera del equilibrio para destruir progresivamente la estructura de los datos mediante un núcleo de difusión de Markov y aprender la trayectoria inversa por inferencia variacional. De forma independiente, Hyvärinen (2005) y Vincent (2011) formularon el emparejamiento de *score* (*score matching*) y su variante de eliminación de ruido, que Song y Ermon (2019) escalaron mediante dinámica de Langevin multiescala.

Ho, Jain y Abbeel (2020) desbloquearon una calidad perceptual sin precedentes con los Modelos Probabilísticos de Difusión por Eliminación de Ruido (DDPM), probando que reparametrizar la cota variacional para predecir el ruido gaussiano inyectado $\boldsymbol{\epsilon}$ estabiliza drásticamente el entrenamiento. Song et al. (2021) unificaron DDPM y *score matching* en Ecuaciones Diferenciales Estocásticas (EDEs) en tiempo continuo y demostraron la existencia de una Ecuación Diferencial Ordinaria (EDO) de Flujo de Probabilidad determinista con idénticas densidades marginales. Dos saltos arquitectónicos habilitaron el despliegue productivo: los Modelos de Difusión Latente (Rombach et al., 2022) comprimieron las imágenes en un espacio latente perceptual mediante VAEs, y los *Diffusion Transformers* (Peebles & Xie, 2023) sustituyeron las redes U-Net convolucionales por transformadores escalables. Más recientemente, *Conditional Flow Matching* (Lipman et al., 2023) y *Rectified Flows* (Liu et al., 2023; Esser et al., 2024) enderezaron las trayectorias hacia rutas cuasilineales de transporte óptimo, reduciendo en un orden de magnitud los pasos de muestreo.

Formalmente, dadas observaciones i.i.d. $\{\mathbf{x}^{(i)}\}_{i=1}^N \sim p_{\text{data}}$ en $\mathbb{R}^d$ (opcionalmente emparejadas con condicionamientos $c$, como incrustaciones textuales o mapas espaciales), el problema generativo consiste en aprender un modelo parametrizado $p_\theta(\mathbf{x} \mid c)$ que (1) aproxime con precisión $p_{\text{data}}(\mathbf{x} \mid c)$ cubriendo todos sus modos y (2) permita muestreo veloz y controlable minimizando el Número de Evaluaciones de Función (NFE).

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathbf{x}_0, \mathbf{x}_t$ | $\mathbb{R}^d$ | Muestra limpia y estado con ruido en el instante $t$ (convención DDPM) |
| $\beta_t, \alpha_t, \bar{\alpha}_t$ | $(0, 1)$ | Calendario de varianza, $\alpha_t = 1 - \beta_t$, señal acumulada $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$ |
| $\boldsymbol{\epsilon}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ | Vector de ruido gaussiano isotrópico estándar |
| $\mathbf{s}_\theta(\mathbf{x}_t, t)$ | $\mathbb{R}^d$ | Red de *score* que aproxima $\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t)$ |
| $\mathbf{f}(\mathbf{x}, t), g(t)$ | $\mathbb{R}^d,\, \mathbb{R}_{>0}$ | Campo de deriva y coeficiente escalar de difusión de la EDE directa |
| $\mathbf{w}_t, \bar{\mathbf{w}}_t$ | $\mathbb{R}^d$ | Procesos de Wiener (movimiento browniano) directo e inverso |
| $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$ | $\mathbb{R}^{C_z \times H/f \times W/f}$ | Representación latente VAE perceptual con factor de compresión $f$ |
| $v_\theta(\mathbf{x}_t, t)$ | $\mathbb{R}^d$ | Campo de velocidad dependiente del tiempo en *Flow Matching* |
| $w_{\text{cfg}}$ | $\mathbb{R}_{\ge 1}$ | Escala de Guía Libre de Clasificador (CFG) |

### Proceso Directo DDPM, Cota Variacional y Equivalencia con Score

> **Definición:** Un **proceso directo de difusión DDPM** en tiempo discreto sobre $t \in \{1, \dots, T\}$ es una cadena de Markov gaussiana fija con calendario de varianzas $\{\beta_t\}_{t=1}^T$:
> $$
> q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\; \beta_t \mathbf{I}\right)
> $$
> Definiendo $\alpha_t = 1 - \beta_t$ y $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$, la distribución marginal en cualquier paso $t$ admite una forma cerrada gaussiana exacta:
> $$
> q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right), \qquad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}
> $$

Para invertir la cadena, parametrizamos un proceso de Markov inverso $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I})$ partiendo de $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$. La desigualdad de Jensen produce la cota superior variacional sobre la log-verosimilitud negativa (ELBO negativo):

$$
\mathbb{E}_{q}\big[-\log p_\theta(\mathbf{x}_0)\big] \le \mathbb{E}_q \left[ \underbrace{D_{\text{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0) \,\|\, p(\mathbf{x}_T)\big)}_{\mathcal{L}_T} + \sum_{t=2}^{T} \underbrace{D_{\text{KL}}\big(q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \,\|\, p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)\big)}_{\mathcal{L}_{t-1}} - \log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1) \right]
$$

De manera crucial, condicionar en $\mathbf{x}_0$ vuelve analíticamente tratable la posterior directa $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0), \tilde{\beta}_t \mathbf{I})$ mediante el teorema de Bayes:

$$
\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon} \right), \qquad \tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\,\beta_t
$$

Parametrizar $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ con la misma estructura mediante una red predictora de ruido $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ colapsa cada divergencia KL $\mathcal{L}_{t-1}$ en un error cuadrático ponderado. Al omitir la ponderación temporal se obtiene el objetivo simplificado de DDPM:

$$
\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1,\dots,T\},\, \mathbf{x}_0 \sim p_{\text{data}},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon},\; t\right) \right\|_2^2 \right]
$$

Al diferenciar la log-densidad condicional $\log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\|\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0\|_2^2}{2(1 - \bar{\alpha}_t)} + \text{const}$, recuperamos la equivalencia exacta de **Tweedie / Score Matching**:

$$
\nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0}{1 - \bar{\alpha}_t} = -\frac{\boldsymbol{\epsilon}}{\sqrt{1 - \bar{\alpha}_t}} \implies \mathbf{s}_\theta(\mathbf{x}_t, t) = -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{1 - \bar{\alpha}_t}}
$$

### EDEs en Tiempo Continuo y la EDO de Flujo de Probabilidad

El límite continuo $T \to \infty$ unifica DDPM (EDE con Preservación de Varianza) y *Score Matching* (EDE con Explosión de Varianza) en una única ecuación diferencial estocástica de Itô sobre $t \in [0, 1]$:

$$
d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}_t
$$

> **Teorema (EDE Inversa de Anderson y EDO de Flujo de Probabilidad):** Para toda EDE directa de Itô $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}_t$ con densidades marginales suaves $p_t(\mathbf{x})$, el proceso invertido en el tiempo obedece la EDE inversa:
> $$
> d\mathbf{x} = \Big[ \mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \Big] dt + g(t)\,d\bar{\mathbf{w}}_t
> $$
> Más aún, existe una **EDO determinista de Flujo de Probabilidad** cuyas trayectorias inducen exactamente las mismas densidades marginales $\{p_t(\mathbf{x})\}_{t \in [0, 1]}$:
> $$
> d\mathbf{x} = \left[ \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \right] dt
> $$

*Bosquejo de demostración.* La densidad marginal directa $p_t(\mathbf{x})$ evoluciona conforme a la ecuación de Fokker-Planck $\frac{\partial p_t}{\partial t} = -\nabla \cdot (\mathbf{f} p_t) + \frac{1}{2} g(t)^2 \Delta p_t$. Reescribir el laplaciano usando $\Delta p_t = \nabla \cdot (p_t \nabla \log p_t)$ transforma Fokker-Planck en una ecuación de continuidad (Liouville) pura:

$$
\frac{\partial p_t}{\partial t} = -\nabla \cdot \left( \left[ \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \right] p_t(\mathbf{x}) \right)
$$

que corresponde exactamente a la evolución de densidad de la EDO determinista anterior. Esta formulación habilita integradores numéricos de alto orden (DDIM, DPM-Solver++, Heun) capaces de sintetizar muestras nítidas en 10–30 pasos en lugar de 1.000, así como la evaluación exacta de verosimilitud mediante el estimador de traza de Hutchinson.

### Guía Libre de Clasificador (CFG)

Para imponer fidelidad estricta a un condicionamiento $c$ (como una descripción textual) sin entrenar un clasificador externo sobre imágenes ruidosas, la **Guía Libre de Clasificador** sustituye aleatoriamente $c \leftarrow \varnothing$ durante el entrenamiento (típicamente con probabilidad $0.1$) para que una sola red aprenda ambos *scores*. En inferencia, el *score* guiado extrapola en la dirección del gradiente implícito del clasificador $\nabla_{\mathbf{x}_t} \log p_t(c \mid \mathbf{x}_t) = \nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t \mid c) - \nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t)$:

$$
\tilde{\boldsymbol{\epsilon}}_\theta(\mathbf{x}_t, t, c) = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) + w_{\text{cfg}} \Big( \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) \Big)
$$

Fijar $w_{\text{cfg}} > 1$ equivale a muestrear de la distribución inclinada $\tilde{p}(\mathbf{x} \mid c) \propto p(\mathbf{x})\, p(c \mid \mathbf{x})^{w_{\text{cfg}}}$, intercambiando diversidad por precisión semántica.

### Conditional Flow Matching y Flujos Rectificados de Transporte Óptimo

Las EDEs clásicas de difusión describen curvas pronunciadas entre ruido y datos, obligando a los integradores a dar pasos pequeños limitados por la curvatura. **Flow Matching** (Lipman et al., 2023) regresa directamente un campo de velocidad continuo $v_\theta(\mathbf{x}_t, t)$ que resuelve $\frac{d\mathbf{x}_t}{dt} = v_\theta(\mathbf{x}_t, t)$ desde ruido $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ en $t = 0$ hacia datos $\mathbf{x}_1 \sim p_{\text{data}}$ en $t = 1$. Definiendo el interpolante lineal de **Transporte Óptimo (Rectified Flow)**:

$$
\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{d\mathbf{x}_t}{dt} = \mathbf{x}_1 - \mathbf{x}_0
$$

entrenamos $v_\theta$ con el objetivo **Conditional Flow Matching (CFM)**:

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim p(t),\, \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),\, \mathbf{x}_1 \sim p_{\text{data}}} \left[ \left\| v_\theta\!\big((1 - t)\mathbf{x}_0 + t\mathbf{x}_1,\; t\big) - (\mathbf{x}_1 - \mathbf{x}_0) \right\|_2^2 \right]
$$

Dado que las trayectorias rectas minimizan la curvatura (y el *reflow* iterativo elimina cruces entre trayectorias), modelos basados en Flujos Rectificados como Stable Diffusion 3 y Flux logran alta fidelidad en 15–28 pasos de Euler y se destilan limpiamente a 1–4 pasos.

### Complejidad Asintótica

* **Difusión en Espacio de Píxeles:** Sintetizar una imagen $H \times W$ con $S$ pasos y CFG exige $2 S$ pasadas hacia adelante (condicional + incondicional), con costo $O(S \cdot C_{\text{net}}(H, W))$.
* **Difusión Latente (factor VAE $f = 8$):** Comprimir $512 \times 512 \times 3$ a $64 \times 64 \times 4$ (o $16$ canales en SD3/Flux) reduce el área espacial en $f^2 = 64\times$. En un *Diffusion Transformer* (DiT) con parche $P$, el conteo de tokens cae en $f^2 = 64\times$, reduciendo los FLOPs de autoatención $O(N^2 D)$ por un factor de **$f^4 = 4096\times$** por paso.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los generadores de imagen y video en producción (SDXL, Stable Diffusion 3, Flux) integran cuatro subsistemas modulares: (1) codificadores textuales congelados (p. ej., CLIP + T5-XXL), (2) un VAE perceptual regularizado por KL que proyecta píxeles a latentes estandarizados, (3) un *Multimodal Diffusion Transformer* (MM-DiT) con Normalización de Capa Adaptativa (`adaLN-Zero`) modulada por el instante $t$ y el texto, y (4) adaptadores espaciales como **ControlNet** (copias entrenables del codificador acopladas mediante convoluciones $1 \times 1$ inicializadas en cero para preservar intacto el modelo base al iniciar).

A continuación se presenta una implementación de referencia en PyTorch que abarca predicción $\epsilon$ de DDPM y *Conditional Flow Matching* de transporte óptimo con un integrador EDO de Heun de segundo orden y CFG.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """Calendario coseno de señal acumulada de Nichol & Dhariwal para t en [0, 1]."""
    # t: [B]
    f_t = torch.cos(((t + s) / (1.0 + s)) * (math.pi / 2.0)).pow(2)
    f_0 = math.cos((s / (1.0 + s)) * (math.pi / 2.0)) ** 2
    return (f_t / f_0).clamp(1e-5, 0.9999)  # [B]


def ddpm_epsilon_loss(
    eps_model: nn.Module,
    x_0: torch.Tensor,        # [B, C, H, W] tensor latente limpio
    cond: torch.Tensor,       # [B, L, D] incrustaciones de condicionamiento
) -> torch.Tensor:
    """Objetivo continuo DDPM de predicción de ruido gaussiano."""
    B = x_0.shape[0]
    t = torch.rand(B, device=x_0.device, dtype=x_0.dtype)             # [B] en [0, 1]
    alpha_bar = cosine_alpha_bar(t).view(B, 1, 1, 1)                  # [B, 1, 1, 1]
    eps = torch.randn_like(x_0)                                       # [B, C, H, W]

    x_t = torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1.0 - alpha_bar) * eps
    eps_pred = eps_model(x_t, t, cond)                                # [B, C, H, W]
    return F.mse_loss(eps_pred, eps)


def rectified_flow_loss(
    vel_model: nn.Module,
    x_1: torch.Tensor,        # [B, C, H, W] latente de datos limpio (t = 1)
    cond: torch.Tensor,       # [B, L, D]
    null_cond: torch.Tensor,  # [B, L, D]
    p_uncond: float = 0.1,
) -> torch.Tensor:
    """Pérdida Conditional Flow Matching de transporte óptimo con muestreo logit-normal."""
    B = x_1.shape[0]
    # Muestreo logit-normal de t (Esser et al., 2024) concentra capacidad en ruido intermedio
    t = torch.sigmoid(torch.randn(B, device=x_1.device, dtype=x_1.dtype))  # [B] en (0, 1)
    t_view = t.view(B, 1, 1, 1)                                            # [B, 1, 1, 1]

    x_0 = torch.randn_like(x_1)                                            # [B, C, H, W] ruido
    x_t = (1.0 - t_view) * x_0 + t_view * x_1                              # [B, C, H, W]
    target_v = x_1 - x_0                                                   # [B, C, H, W]

    # Abandono aleatorio de condicionamiento para Classifier-Free Guidance
    drop_mask = (torch.rand(B, 1, 1, device=x_1.device) < p_uncond)        # [B, 1, 1]
    eff_cond = torch.where(drop_mask, null_cond, cond)                     # [B, L, D]

    pred_v = vel_model(x_t, t, eff_cond)                                   # [B, C, H, W]
    return F.mse_loss(pred_v, target_v)


@torch.no_grad()
def sample_heun_cfg(
    vel_model: nn.Module,
    shape: tuple,             # (B, C, H, W)
    cond: torch.Tensor,       # [B, L, D]
    null_cond: torch.Tensor,  # [B, L, D]
    num_steps: int = 25,
    cfg_scale: float = 5.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Integrador EDO de Heun de segundo orden para Rectified Flow con CFG."""
    B = shape[0]
    x = torch.randn(shape, device=device)                             # [B, C, H, W] en t = 0
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device)       # [num_steps + 1]

    def guided_vel(x_cur: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
        t_batch = t_scalar.expand(B)                                  # [B]
        # Apilar rama condicional e incondicional para saturar Tensor Cores en GPU
        x_in = torch.cat([x_cur, x_cur], dim=0)                       # [2B, C, H, W]
        t_in = torch.cat([t_batch, t_batch], dim=0)                   # [2B]
        c_in = torch.cat([null_cond, cond], dim=0)                    # [2B, L, D]
        v_uncond, v_cond = vel_model(x_in, t_in, c_in).chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)             # [B, C, H, W]

    for i in range(num_steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        v0 = guided_vel(x, t0)                                        # [B, C, H, W]
        x_euler = x + dt * v0                                         # Paso predictor
        if i < num_steps - 1:
            v1 = guided_vel(x_euler, t1)                              # Evaluación correctora
            x = x + 0.5 * dt * (v0 + v1)                              # Regla trapezoidal
        else:
            x = x_euler
    return x
```

**Notas de Sistemas y Estabilidad Numérica:**
* **Media Móvil Exponencial (EMA):** Mantener una copia sombra en FP32 actualizada mediante $\theta_{\text{EMA}} \leftarrow 0.9999\,\theta_{\text{EMA}} + 0.0001\,\theta$. Los pesos crudos de AdamW en modelos de difusión exhiben artefactos severos de alta frecuencia sin suavizado EMA.
* **Estandarización Latente:** Los VAEs generan latentes cuya desviación estándar empírica difiere de $1.0$; multiplicarlos por una constante calibrada garantiza varianza unitaria en $t = 0/1$ para respetar la relación señal-ruido teórica del calendario.
* **Zero-Terminal-SNR y Predicción $v$:** Los calendarios discretos clásicos dejan una señal residual $\bar{\alpha}_T \approx 0.004 > 0$, filtrando la luminancia media en $\mathbf{x}_T$. Reescalar el calendario para imponer $\bar{\alpha}_T = 0$ y predecir velocidad ($v$) elimina el sesgo hacia exposiciones grisáceas.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

| Paradigma Generativo | Objetivo de Entrenamiento | NFEs Típicos | Cobertura Modal | Estabilidad | Eficiencia a Alta Resolución | Limitación Principal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **VAEs** | ELBO variacional | 1 | Alta | Alta | Muy rápida | Reconstrucciones borrosas bajo decodificador gaussiano factorizado |
| **GANs (StyleGAN3)** | Minimax adversarial | 1 | Baja–Media | Frágil | Inferencia veloz | Colapso modal; débil condicionamiento textual abierto |
| **DDPM en Píxeles** | MSE de ruido ($\mathcal{L}_{\text{simple}}$) | 500–1.000 | Muy Alta | Muy Alta | Prohibitiva sobre $256^2$ | Costo computacional extremo por paso y alta latencia |
| **Difusión Latente (U-Net / SDXL)** | Predicción $\epsilon$ / $v$ latente | 25–50 (DPM-Solver) | Muy Alta | Muy Alta | Alta (compresión VAE $8\times$) | Escalado de U-Net se satura; el VAE degrada tipografía fina |
| **Flow-Matching DiT (SD3 / Flux)** | Conditional Flow Matching OT | 15–30 (Euler/Heun) | Muy Alta | Muy Alta | Alta; leyes de escala limpias | Alto conteo de parámetros (2B–12B) + codificador T5 pesado |
| **Modelos Destilados / Consistencia** | Destilación de trayectorias | 1–4 | Media–Alta | Media | Generación interactiva sub-segundo | Ligera pérdida de microtextura y diversidad frente al maestro |

> **Modo de fallo:** **Sesgo de Exposición y SNR Terminal No Nula.** Cuando un calendario discreto termina en $\sqrt{\bar{\alpha}_T} > 0$, la red nunca observa ruido gaussiano isotrópico puro durante el entrenamiento y aprende a extraer el brillo promedio DC de la mínima señal filtrada $\sqrt{\bar{\alpha}_T}\mathbf{x}_0$. En inferencia, muestrear de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ exacto posee media nula, atrapando las imágenes cerca del gris medio e impidiendo escenas nocturnas oscuras o fondos blancos puros. Exigir *Zero-Terminal-SNR* (Lin et al., 2024) o emplear *Flow Matching* con frontera exacta $t = 0$ resuelve completamente esta anomalía.

> **Modo de fallo:** **Sobresaturación por CFG y Deriva Semántica.** Aumentar $w_{\text{cfg}}$ por encima de 7–10 amplifica el vector diferencial $\boldsymbol{\epsilon}_\theta(\cdot, c) - \boldsymbol{\epsilon}_\theta(\cdot, \varnothing)$, empujando los latentes fuera de la variedad válida del decodificador VAE. Esto produce recorte cromático tipo neón, texturas artificiales y colapso en la diversidad de poses. Las mitigaciones incluyen umbralizado dinámico, CFG reescalado (normalizando la desviación estándar guiada a la condicional) y destilación de guía.

> **Modo de fallo:** **Memorización Literal de Datos de Entrenamiento.** Carlini et al. (2023) demostraron que los modelos de difusión memorizan y reproducen casi píxel a píxel imágenes fuertemente duplicadas en el conjunto de entrenamiento (como fotografías de banco o logotipos con descripciones únicas). La mitigación exige deduplicación perceptual estricta (SSCD / agrupamiento pHash) en los corpus, diversificación sintética de pies de foto y salvaguardas de privacidad diferencial o filtrado de salida.

**Fronteras Abiertas de Investigación:** Las líneas más activas comprenden **transformadores multimodales unificados autorregresivos y de difusión** capaces de razonamiento textual y síntesis visual nativa, **modelos de difusión discreta enmascarada** que llevan la generación paralela no autorregresiva al texto y al diseño de proteínas, **modelos de atajo y flujo medio en 1 paso** sin inestabilidad adversarial, y **modelos espaciotemporales del mundo en video** con consistencia física tridimensional prolongada.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Marginal Directa en Forma Cerrada de DDPM por Inducción
Partiendo de la transición de Markov $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\sqrt{\alpha_t}\mathbf{x}_{t-1}, (1 - \alpha_t)\mathbf{I})$ con $\alpha_t = 1 - \beta_t$, demuestre por inducción matemática que para todo $t \ge 1$:
$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\bar{\boldsymbol{\epsilon}}_t, \qquad \bar{\boldsymbol{\epsilon}}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \qquad \bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s
$$
:::solution
**Caso base ($t = 1$):** Por definición de la primera transición, $\mathbf{x}_1 = \sqrt{\alpha_1}\,\mathbf{x}_0 + \sqrt{1 - \alpha_1}\,\boldsymbol{\epsilon}_1$ con $\boldsymbol{\epsilon}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y $\bar{\alpha}_1 = \alpha_1$. La afirmación se cumple.

**Paso inductivo:** Supongamos válida la hipótesis para $t - 1$: $\mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1}}\,\bar{\boldsymbol{\epsilon}}_{t-1}$ con $\bar{\boldsymbol{\epsilon}}_{t-1} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Aplicando la transición en $t$ con ruido independiente $\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$
\begin{aligned}
\mathbf{x}_t &= \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_t \\
&= \sqrt{\alpha_t \bar{\alpha}_{t-1}}\,\mathbf{x}_0 + \underbrace{\sqrt{\alpha_t(1 - \bar{\alpha}_{t-1})}\,\bar{\boldsymbol{\epsilon}}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_t}_{\mathbf{z}}
\end{aligned}
$$

Como $\bar{\boldsymbol{\epsilon}}_{t-1}$ y $\boldsymbol{\epsilon}_t$ son gaussianas isotrópicas independientes de media cero, su combinación lineal $\mathbf{z}$ es gaussiana de media cero cuya varianza isotrópica equivale a la suma de los cuadrados de sus coeficientes:

$$
\sigma_z^2 = \alpha_t(1 - \bar{\alpha}_{t-1}) + (1 - \alpha_t) = \alpha_t - \alpha_t \bar{\alpha}_{t-1} + 1 - \alpha_t = 1 - \bar{\alpha}_t
$$

Por tanto $\mathbf{z} \stackrel{d}{=} \sqrt{1 - \bar{\alpha}_t}\,\bar{\boldsymbol{\epsilon}}_t$ con $\bar{\boldsymbol{\epsilon}}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ y $\sqrt{\alpha_t \bar{\alpha}_{t-1}} = \sqrt{\bar{\alpha}_t}$, cerrando la inducción.
:::

:::exercise Equivalencia Exacta de Gradientes entre Flow Matching Condicional y Marginal
Sea $v_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$ el campo de velocidad marginal intratable inducido por la variable condicionante $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1)$, y definamos los objetivos $\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, \mathbf{x}_t}[\|v_\theta(\mathbf{x}_t, t) - v_t(\mathbf{x}_t)\|_2^2]$ y $\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, \mathbf{z}, \mathbf{x}_t \mid \mathbf{z}}[\|v_\theta(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\|_2^2]$. Demuestre que $\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)$ para todo $\theta$.
:::solution
Expandimos la norma euclidiana al cuadrado en $\mathcal{L}_{\text{CFM}}(\theta)$:

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, \mathbf{z}, \mathbf{x}_t} \Big[ \|v_\theta(\mathbf{x}_t, t)\|_2^2 - 2\langle v_\theta(\mathbf{x}_t, t),\, \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\rangle + \|\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\|_2^2 \Big]
$$

El tercer término no depende de $\theta$. Aplicando la ley de la esperanza iterada (propiedad de la torre) al término cruzado condicionando en $(t, \mathbf{x}_t)$:

$$
\begin{aligned}
\mathbb{E}_{t, \mathbf{z}, \mathbf{x}_t} \big[ \langle v_\theta(\mathbf{x}_t, t),\, \mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z})\rangle \big] &= \mathbb{E}_{t, \mathbf{x}_t} \Big[ \big\langle v_\theta(\mathbf{x}_t, t),\; \mathbb{E}[\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z}) \mid \mathbf{x}_t] \big\rangle \Big] \\
&= \mathbb{E}_{t, \mathbf{x}_t} \big[ \langle v_\theta(\mathbf{x}_t, t),\, v_t(\mathbf{x}_t)\rangle \big]
\end{aligned}
$$

Al comparar con la expansión de $\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, \mathbf{x}_t}[\|v_\theta(\mathbf{x}_t, t)\|_2^2 - 2\langle v_\theta(\mathbf{x}_t, t), v_t(\mathbf{x}_t)\rangle + \|v_t(\mathbf{x}_t)\|_2^2]$, obtenemos $\mathcal{L}_{\text{CFM}}(\theta) = \mathcal{L}_{\text{FM}}(\theta) + C$, donde $C = \mathbb{E}[\|\mathbf{u}_t\|_2^2] - \mathbb{E}[\|v_t\|_2^2]$ es estrictamente independiente de $\theta$. Diferenciar respecto a $\theta$ demuestra que $\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)$ idénticamente.
:::

:::exercise Compresión de Atención en Espacio Latente y Sobrecarga de Inferencia con CFG
Un *Diffusion Transformer* (DiT) emplea tamaño de parche $P = 2$ y dimensión oculta $D = 1152$.
1. Calcule el número exacto de tokens $N$ y la razón de FLOPs de autoatención ($\propto N^2 D$) al operar directamente sobre una imagen de $512 \times 512$ píxeles frente a un tensor latente VAE submuestreado $8\times$ de tamaño espacial $64 \times 64$.
2. Si el muestreo con un integrador EDO de Heun de segundo orden toma $S = 25$ pasos con Guía Libre de Clasificador ($w_{\text{cfg}} = 5.0$), ¿cuántas pasadas completas hacia adelante de la red (por imagen individual) se ejecutan en total?
:::solution
1. **Conteo de tokens y razón de FLOPs de atención:**
   * En espacio de píxeles $512 \times 512$ con $P = 2$: $N_{\text{pix}} = (512 / 2)^2 = 256^2 = 65{,}536$ tokens.
   * En espacio latente $64 \times 64$ con $P = 2$: $N_{\text{lat}} = (64 / 2)^2 = 32^2 = 1{,}024$ tokens.
   * El número de tokens cae en un factor $65{,}536 / 1{,}024 = 64\times$. Dado que la autoatención global escala como $O(N^2 D)$, la razón de FLOPs de atención es:
     $$
     \frac{N_{\text{pix}}^2}{N_{\text{lat}}^2} = 64^2 = 4{,}096\times
     $$
   La compresión latente vuelve computacionalmente viable el entrenamiento y la inferencia de DiTs de alta resolución al reducir el costo de atención en más de tres órdenes de magnitud.

2. **NFEs totales para Heun + CFG:**
   Un integrador de Heun de segundo orden evalúa el campo vectorial dos veces por paso (predictor + corrector), salvo en el último paso donde basta Euler (1 evaluación), lo que suma $2(S - 1) + 1 = 2S - 1$ evaluaciones del campo EDO. Para $S = 25$, son $49$ evaluaciones guiadas. Como CFG exige tanto una pasada condicional como una incondicional por evaluación, el total de pasadas individuales de la red es:
   $$
   \text{NFEs totales} = 2 \times (2 \cdot 25 - 1) = 98 \text{ pasadas hacia adelante}
   $$
   En producción, las ramas condicional e incondicional se apilan en un lote de tamaño $2$ para ejecutarse en paralelo sobre los Tensor Cores de la GPU.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Vincent, P. (2011).** *A Connection Between Score Matching and Denoising Autoencoders.* Neural Computation, 23(7), 1661–1674. Demuestra que minimizar el objetivo de un autoencoder de eliminación de ruido equivale matemáticamente a estimar el *score* de Stein de una densidad suavizada por núcleos de Parzen. Es el puente teórico esencial entre las redes de *denoising* y el modelado generativo basado en *scores*.
2. **Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., & Ganguli, S. (2015).** *Deep Unsupervised Learning Using Nonequilibrium Thermodynamics.* Proceedings of the 32nd International Conference on Machine Learning (ICML), PMLR 37, 2256–2265. Introduce el proceso estocástico hacia adelante y la cadena inversa aprendida inspirados en termodinámica de no equilibrio, derivando la cota variacional inferior sobre la log-verosimilitud. Lectura obligada para comprender la formulación probabilística original de la difusión.
3. **Song, Y., & Ermon, S. (2019).** *Generative Modeling by Estimating Gradients of the Data Distribution.* Advances in Neural Information Processing Systems (NeurIPS), 32, 11895–11907. Propone las *Noise Conditional Score Networks* (NCSN) entrenadas mediante *denoising score matching* multiescala y muestreadas con dinámica de Langevin recocida, superando el colapso del *score* en regiones de baja densidad. Artículo clave que conecta la estimación de gradientes de densidad con la generación iterativa de muestras.
4. **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* Advances in Neural Information Processing Systems (NeurIPS), 33, 6840–6851, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). Formula el objetivo simplificado de predicción de ruido $\epsilon$ (una reponderación del ELBO) y alcanza fidelidad visual competitiva con GANs de referencia. Referencia indispensable para la parametrización en tiempo discreto y el diseño de calendarios de varianza.
5. **Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021).** *Score-Based Generative Modeling through Stochastic Differential Equations.* International Conference on Learning Representations (ICLR), [arXiv:2011.13456](https://arxiv.org/abs/2011.13456). Unifica DDPM y NCSN como discretizaciones de ecuaciones diferenciales estocásticas (SDE) en tiempo continuo e introduce la *Probability Flow ODE* para evaluación exacta de verosimilitud y muestreo determinista. Piedra angular matemática de la teoría moderna de difusión continua.

### Arquitecturas Modernas, Sistemas Clínicos y Físicos

6. **Ho, J., & Salimans, T. (2022).** *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. Sustituye los gradientes de clasificadores externos por entrenamiento conjunto condicional e incondicional con descarte de etiquetas, permitiendo regular el compromiso entre fidelidad y diversidad en inferencia. Mecanismo estándar de condicionamiento en modelos contemporáneos de imagen, audio y video.
7. **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022).** *High-Resolution Image Synthesis with Latent Diffusion Models.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 10684–10695, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752). Traslada el proceso de difusión del espacio de píxeles a un espacio latente perceptualmente comprimido mediante un autoencoder con condicionamiento por atención cruzada, reduciendo drásticamente el cómputo sin sacrificar calidad. Constituye el plano arquitectónico de Stable Diffusion y de los generadores latentes actuales.
8. **Peebles, W., & Xie, S. (2023).** *Scalable Diffusion Models with Transformers.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 4195–4205, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748). Reemplaza la U-Net convolucional por un Vision Transformer sobre parches condicionado mediante normalización adaptativa (`adaLN-Zero`), estableciendo leyes de escalamiento limpias entre Gflops y FID. Es la columna vertebral dominante en sistemas de frontera de imagen y video.
9. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023).** *Flow Matching for Generative Modeling.* International Conference on Learning Representations (ICLR), [arXiv:2210.02747](https://arxiv.org/abs/2210.02747). Desarrolla entrenamiento libre de simulación para flujos normalizadores continuos mediante regresión de campos vectoriales sobre trayectorias condicionales de transporte óptimo. Produce trayectorias de integración más rectas que requieren menos evaluaciones de red en muestreo.
10. **Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., et al. (2024).** *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235. Combina flujo rectificado, muestreo logit-normal de pasos temporales y un *Multimodal Diffusion Transformer* (MMDiT) con pesos diferenciados para tokens de texto e imagen. Demuestra mejoras sustanciales en tipografía, adherencia al *prompt* y escalamiento en Stable Diffusion 3.

### Libros de Texto, Revisiones y Estándares

11. **Karras, T., Aittala, M., Aila, T., & Laine, S. (2022).** *Elucidating the Design Space of Diffusion-Based Generative Models (EDM).* Advances in Neural Information Processing Systems (NeurIPS), 35, 26565–26577, [arXiv:2206.00364](https://arxiv.org/abs/2206.00364). Desacopla precondicionamiento, calendarios de ruido, ponderación de pérdida y solucionadores ODE de Heun de segundo orden en una taxonomía modular de ingeniería. Actúa como la guía práctica de diseño más rigurosa para entrenar y muestrear modelos de difusión con alta eficiencia.
12. **Carlini, N., Hayes, J., Nasr, M., Jagielski, M., Sehwag, V., Tramèr, F., Balle, B., Ippolito, D., & Wallace, E. (2023).** *Extracting Training Data from Diffusion Models.* 32nd USENIX Security Symposium, 5253–5270. Demuestra que los modelos de difusión a gran escala memorizan y reproducen casi textualmente imágenes duplicadas del conjunto de entrenamiento bajo consultas dirigidas, exponiendo riesgos de privacidad y propiedad intelectual. Lectura esencial para auditar deduplicación y despliegue responsable.
13. **Yang, L., Zhang, Z., Song, Y., Hong, S., Xu, R., Zhao, Y., Zhang, W., Cui, B., & Yang, M.-H. (2023).** *Diffusion Models: A Comprehensive Survey of Methods and Applications.* ACM Computing Surveys, 56(4), Article 105, 1–39. Ofrece una taxonomía sistemática de formulaciones de difusión, aceleración de muestreo, maximización de verosimilitud y aplicaciones en visión, audio, moléculas y texto. Mapa de referencia ideal para ubicar contribuciones especializadas dentro del campo global.
