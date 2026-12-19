# Robótica Inteligente e IA Física: Control Visuomotor, Políticas de Difusión y Modelos Fundacionales Corpóreos

Un chatbot puede cometer un error de escritura y simplemente presionar borrar, pero un robot físico vive en el mundo real: donde la gravedad jala, las tazas resbalan, los cables se enredan y cada movimiento tiene consecuencias reales. La **robótica e IA física** moderna conecta cámaras y lenguaje directamente con manos y piernas robóticas, enseñando a las máquinas a adaptarse al instante en vez de repetir rutinas rígidas de fábrica. En esta lección partimos de intuición cotidiana y clara —sin ecuaciones— antes de escalar hacia la física y la ingeniería de posgrado del control de cuerpos rígidos, las Políticas de Difusión Visuomotora, los modelos Visión-Lenguaje-Acción (VLA) y la transferencia *sim-to-real*.

> **Idea clave:** La manipulación robótica en el mundo real es intrínsecamente multimodal y de lazo cerrado: regresar estimaciones puntuales de acciones paso a paso falla catastróficamente al promediar trayectorias incompatibles, mientras que las políticas generativas condicionales que predicen bloques de acciones en horizonte deslizante preservan la multimodalidad y suprimen el error acumulado temporal.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Observa tu propia mano la próxima vez que tomes una taza llena de café sobre una mesa desordenada. No sacas una regla para medir la distancia exacta al asa, ni calculas el peso de la cerámica, ni escribes un programa paso a paso antes de mover el brazo. En cambio, tus ojos, las yemas de tus dedos y tus músculos conversan en un ciclo suave y constante: te acercas, sientes que la taza se inclina ligeramente, ajustas el agarre de forma automática y la levantas sin derramar una gota.

Los robots tradicionales de fábrica jamás podían hacer eso. Trabajaban dentro de jaulas metálicas de seguridad repitiendo exactamente la misma soldadura sobre piezas atornilladas en el mismo milímetro: si un tornillo se corría dos centímetros, el robot soldaba el aire. La **IA física** libera a los robots de esas jaulas conectando cámaras, sensores de tacto e instrucciones humanas directamente a un control motor fluido, permitiéndoles aprender habilidades flexibles observando a personas y practicando en gimnasios virtuales seguros.

### Cómo Funciona en 3 Pasos Simples

1. **Aprender observando y practicando en un gimnasio virtual:** En lugar de programar a mano un millón de reglas frágiles, los ingenieros enseñan a los robots de dos maneras. Para tareas delicadas con las manos —como doblar ropa o servir té—, una persona guía suavemente al robot con un control remoto unas decenas de veces para que la IA observe e imite. Para movimientos atléticos —como caminar sobre piedras o subir escaleras—, el robot practica miles de millones de caídas dentro de un simulador físico estilo videojuego donde cambian al azar la gravedad, la fricción del suelo y el peso para prepararlo ante sorpresas reales.
2. **Planear ráfagas cortas de movimiento fluido, no clics bruscos:** En vez de adivinar un diminuto giro de motor a la vez, las políticas robóticas modernas miran por sus cámaras y trazan un bloque breve y suave de movimiento próximo, como el siguiente medio segundo al estirarse y agarrar. Y algo vital: eligen un camino claro (rodear una botella por la izquierda O por la derecha) en vez de promediar ambos caminos y chocar de frente contra ella.
3. **Volver a mirar y corregir al instante:** Aunque el robot haya planeado un tramo breve de movimiento, nunca cierra los ojos. Cada fracción de segundo vuelve a observar, comprueba si la taza se deslizó o alguien movió la mesa, y actualiza con suavidad el siguiente bloque mientras sus controles de seguridad mantienen las articulaciones dóciles y seguras.

### Ejemplo de la Vida Real

Imagina pedirle a un robot asistente doméstico: "Por favor recoge los platos del desayuno y pon la taza en el fregadero". Sobre la mesa hay una taza de cerámica medio escondida detrás de una caja de cereal y una cuchara resbaladiza. Un robot Visión-Lenguaje-Acción entiende tu frase, localiza la taza con sus cámaras en la cabeza y la muñeca, traza una curva suave alrededor de la caja de cereal, ajusta sus dedos en cuanto siente la forma del asa y deposita la taza con cuidado en el fregadero, aunque nunca antes haya visto tu mesa ni tu taza favorita.

### Lo Que Acabas de Aprender

- **Los robots reales viven en un ciclo continuo de ajuste:** A diferencia de un chat de texto, la IA física debe combinar vista, tacto y movimiento constantemente bajo gravedad y fricción reales.
- **Elegir un camino claro vence al promedio:** Cuando existen dos maneras válidas de rodear un obstáculo, las políticas robóticas generativas escogen una trayectoria limpia en lugar de estrellarse por el medio.
- **La práctica virtual acelera la destreza real:** Entrenar robots en mundos simulados variados —y con demostraciones humanas— les permite adaptarse a hogares y almacenes reales sin rieles fijos de fábrica.

:::quickcheck ¿Por qué promediar dos buenas trayectorias robóticas provoca un choque?
Supón que una persona enseña a un robot a tomar una manzana colocada detrás de un vaso alto de agua. La mitad de las veces la persona rodea el vaso por la izquierda y la otra mitad por la derecha. Si un robot sencillo intenta copiar el promedio de esos movimientos humanos, ¿qué sucede y cómo lo solucionan las políticas robóticas modernas?
:::answer
El promedio entre "rodear el vaso por la izquierda" y "rodear el vaso por la derecha" es "ir en línea recta por el centro", lo que termina tirando el vaso de agua al suelo. Las políticas robóticas generativas modernas solucionan esto aprendiendo el conjunto completo de opciones válidas y comprometiéndose con suavidad a un solo camino completo (bien por la izquierda o bien por la derecha) en lugar de mezclar decisiones incompatibles.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La autonomía robótica evolucionó a través de cuatro eras metodológicas diferenciadas, sustituyendo gradualmente cadenas rígidas de percepción y planificación diseñadas manualmente por control visuomotor aprendido de extremo a extremo:

- **Cinemática analítica, dinámica y arquitectura Sentir-Planificar-Actuar (1960–2005):** Los manipuladores industriales operaban en celdas estructuradas mediante cinemática directa e inversa exacta, parametrización Denavit-Hartenberg, control por par calculado y planificadores por muestreo (RRT, PRM). Aunque lograban repetibilidad submilimétrica en piezas rígidas conocidas, fallaban ante desorden no modelado, objetos deformables o fricción incierta.
- **Robótica probabilística y control basado en optimización (2005–2017):** La Localización y Mapeo Simultáneos (SLAM), el filtrado bayesiano (EKF, filtros de partículas) y el Control Predictivo basado en Modelos (MPC) no lineal hicieron posibles vehículos autónomos y cuadrúpedos dinámicos (MIT Cheetah, Boston Dynamics Spot). Sin embargo, el MPC exige modelos analíticos precisos y dificulta especificar funciones de coste densas directamente desde píxeles RGB.
- **Aprendizaje por refuerzo profundo Sim-to-Real (2018–2022):** Motores físicos masivamente paralelos en GPU (Isaac Gym, MuJoCo MJX) permitieron entrenar políticas de locomoción y manipulación diestra sobre miles de millones de pasos en horas. La aleatorización de dominio (*Domain Randomization*) y la destilación maestro-estudiante con información privilegiada (*Rapid Motor Adaptation*) cruzaron la brecha *sim-to-real* sin ajuste físico posterior.
- **Políticas visuomotoras generativas y modelos fundacionales VLA (2023–presente):** Combinar hardware accesible de teleoperación (ALOHA) con arquitecturas generativas por bloques de acción (ACT, Diffusion Policy) resolvió tareas bimanuales ricas en contacto directamente desde cámaras. En paralelo, modelos Visión-Lenguaje-Acción (RT-2, OpenVLA y políticas VLA por *flow matching*) coentrenaron modelos visión-lenguaje sobre grandes colecciones robóticas multicuerpo (Open X-Embodiment), habilitando generalización física de vocabulario abierto.

Formalmente, un robot corpóreo interactúa con el entorno físico modelado como un Proceso de Decisión de Markov Parcialmente Observable (POMDP) $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, \Omega, R, \gamma)$ acoplado a mecánica continua de cuerpos rígidos. Dada una historia de observaciones $\mathbf{O}_t = (\mathbf{o}_{t-T_o+1}, \dots, \mathbf{o}_t)$ compuesta por cuadros RGB-D multivista, propiocepción articular $\mathbf{q}_t$ y una instrucción opcional en lenguaje natural $\ell$, la política $\pi_\theta(\mathbf{A}_t \mid \mathbf{O}_t, \ell)$ emite un bloque de acciones $\mathbf{A}_t = (\mathbf{a}_t, \dots, \mathbf{a}_{t+T_a-1})$ que maximiza el retorno esperado respetando restricciones duras de cinemática, par motor y seguridad anticolisión.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $\mathbf{q}, \dot{\mathbf{q}}, \ddot{\mathbf{q}}$ | $\mathbb{R}^{n_q}$ | Posiciones, velocidades y aceleraciones articulares generalizadas ($n_q$ GDL) |
| $\boldsymbol{\tau}$ | $\mathbb{R}^{n_q}$ | Vector de pares motores aplicados en los actuadores |
| $\mathbf{M}(\mathbf{q}), \mathbf{C}(\mathbf{q}, \dot{\mathbf{q}})$ | $\mathbb{R}^{n_q \times n_q}$ | Matriz de inercia simétrica definida positiva y matriz de Coriolis |
| $\mathbf{O}_t$ | $\mathbb{R}^{T_o \times d_o}$ | Ventana histórica de observaciones de longitud $T_o$ (visión + propiocepción) |
| $\mathbf{A}_t$ | $\mathbb{R}^{T_a \times d_a}$ | Bloque de acciones de horizonte de predicción $T_a$ (ejecutado $T_e \le T_a$ pasos) |
| $\boldsymbol{\epsilon}_\theta(\mathbf{A}_t^k, \mathbf{O}_t, k)$ | $\mathbb{R}^{T_a \times d_a}$ | Red condicional de desruido en la iteración de difusión $k \in \{1, \dots, K\}$ |
| $\xi \sim p(\xi)$ | $\mathbb{R}^{d_\xi}$ | Vector de parámetros físicos aleatorizados (masa, fricción $\mu$, latencia) |
| $H$ | $\mathbb{Z}_+$ | Horizonte del episodio de tarea o horizonte predictivo MPC |

### Dinámica de Manipuladores de Cuerpos Rígidos y Control Óptimo (MPC)

Las ecuaciones continuas de movimiento para un robot articulado de $n_q$ grados de libertad sometido a una llave de fuerzas externas de contacto $\mathbf{F}_{\text{ext}} \in \mathbb{R}^6$ obedecen la formulación de Euler-Lagrange:

$$
\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} + \mathbf{C}(\mathbf{q}, \dot{\mathbf{q}})\dot{\mathbf{q}} + \mathbf{g}(\mathbf{q}) = \boldsymbol{\tau} + \mathbf{J}(\mathbf{q})^\top \mathbf{F}_{\text{ext}}
$$

donde $\mathbf{g}(\mathbf{q}) \in \mathbb{R}^{n_q}$ es el vector gravitatorio y $\mathbf{J}(\mathbf{q}) \in \mathbb{R}^{6 \times n_q}$ es el jacobiano geométrico del efector final. Definiendo el estado $\mathbf{x}_t = [\mathbf{q}_t^\top, \dot{\mathbf{q}}_t^\top]^\top \in \mathbb{R}^{2 n_q}$ y la dinámica discreta $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$, el Control Predictivo basado en Modelos (MPC) de horizonte finito resuelve en cada ciclo de control:

$$
\min_{\mathbf{u}_{0:H-1}} \;\; \Phi(\mathbf{x}_H) + \sum_{t=0}^{H-1} \ell(\mathbf{x}_t, \mathbf{u}_t) \qquad \text{sujeto a} \quad \mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t), \quad \mathbf{u}_t \in \mathcal{U}_{\text{safe}}, \quad h(\mathbf{x}_t) \ge 0
$$

Para dinámicas linealizadas localmente $\mathbf{x}_{t+1} = \mathbf{A}_t \mathbf{x}_t + \mathbf{B}_t \mathbf{u}_t$ y coste cuadrático $\frac{1}{2}\mathbf{x}_t^\top \mathbf{Q} \mathbf{x}_t + \frac{1}{2}\mathbf{u}_t^\top \mathbf{R} \mathbf{u}_t$, la ganancia óptima de realimentación $\mathbf{K}_t$ satisface la recursión discreta hacia atrás de Riccati:

$$
\mathbf{K}_t = (\mathbf{R} + \mathbf{B}_t^\top \mathbf{P}_{t+1} \mathbf{B}_t)^{-1} \mathbf{B}_t^\top \mathbf{P}_{t+1} \mathbf{A}_t, \qquad \mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t
$$

El control de impedancia de bajo nivel traduce las consignas articulares aprendidas $\mathbf{q}_{\text{des}}$ en pares dóciles y seguros mediante realimentación proporcional-derivativa con compensación gravitatoria:

$$
\boldsymbol{\tau} = \mathbf{K}_p (\mathbf{q}_{\text{des}} - \mathbf{q}) + \mathbf{K}_d (\dot{\mathbf{q}}_{\text{des}} - \dot{\mathbf{q}}) + \mathbf{g}(\mathbf{q})
$$

### Política de Difusión Visuomotora y Bloques de Acción en Horizonte Deslizante

La Clonación de Comportamiento (BC) clásica ajusta una política determinista $\pi_\theta(\mathbf{O}_t)$ mediante Error Cuadrático Medio sobre demostraciones expertas $\mathcal{D} = \{(\mathbf{O}_t, \mathbf{A}_t)\}$. Sin embargo, cuando los operadores humanos resuelven una tarea por múltiples trayectorias válidas (p. ej. rodear un obstáculo por la izquierda o la derecha), la regresión MSE predice la media condicional $\mathbb{E}[\mathbf{A}_t \mid \mathbf{O}_t]$, dirigiendo el robot directamente contra el obstáculo.

> **Definición:** Una **Política de Difusión Visuomotora** modela la distribución condicional completa de bloques de acción $p_\theta(\mathbf{A}_t \mid \mathbf{O}_t)$ como el proceso inverso de un corrompido gaussiano de $K$ pasos sobre un horizonte temporal de $T_a$ acciones futuras, ejecutando las primeras $T_e \le T_a$ acciones en horizonte deslizante antes de volver a observar y replanificar.

Dado un bloque experto limpio $\mathbf{A}_t^0 \in \mathbb{R}^{T_a \times d_a}$ y una agenda de varianza $\bar{\alpha}_k = \prod_{s=1}^k (1 - \beta_s)$, el entrenamiento minimiza la pérdida simplificada de emparejamiento de *score* condicional:

$$
\mathcal{L}_{\text{DP}}(\theta) = \mathbb{E}_{(\mathbf{O}_t, \mathbf{A}_t^0) \sim \mathcal{D},\, k \sim \mathcal{U}\{1,\dots,K\},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_k}\,\mathbf{A}_t^0 + \sqrt{1 - \bar{\alpha}_k}\,\boldsymbol{\epsilon},\, \mathbf{O}_t,\, k\right) \right\rVert_2^2 \right]
$$

En inferencia, partiendo de ruido isotrópico $\mathbf{A}_t^K \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, la política desruida iterativamente mediante pasos DDPM/Langevin (o DDIM determinista en $10\text{–}16$ pasos para tiempo real):

$$
\mathbf{A}_t^{k-1} = \frac{1}{\sqrt{\alpha_k}} \left(\mathbf{A}_t^k - \frac{1 - \alpha_k}{\sqrt{1 - \bar{\alpha}_k}}\,\boldsymbol{\epsilon}_\theta(\mathbf{A}_t^k, \mathbf{O}_t, k)\right) + \sigma_k \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

Predecir bloques de horizonte $T_a$ en vez de pasos aislados elimina pausas muertas de las demostraciones, genera trayectorias temporalmente suaves y reduce el horizonte efectivo de decisión de $H$ a $H / T_e$.

### Modelos Visión-Lenguaje-Acción (VLA)

Los modelos fundacionales VLA unifican conocimiento semántico a escala web con control robótico expresando comandos motores continuos dentro del espacio de tokens o de *flow matching* de un Modelo Visión-Lenguaje (VLM):

- **VLAs Autorregresivos Discretos (RT-2, OpenVLA):** Cada dimensión continua de acción $a_j \in [a_j^{\min}, a_j^{\max}]$ (típicamente 7 GDL: $\Delta x, \Delta y, \Delta z, \Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}, \text{pinza}$) se discretiza en $B = 256$ cuantiles asignados a los tokens menos frecuentes del vocabulario del LLM. El entrenamiento minimiza entropía cruzada estándar sobre los tokens de acción condicionados en parches visuales $\mathbf{V}_t$ e instrucción $\ell$:

$$
\mathcal{L}_{\text{VLA-AR}}(\theta) = -\sum_{j=1}^{d_a} \log P_\theta\!\left(b_j \mid b_{<j},\, \operatorname{ViT}(\mathbf{I}_t),\, \ell,\, \mathbf{q}_t\right)
$$

- **VLAs Continuos con Flow Matching (estilo $\pi_0$):** Para eliminar el error de discretización y la lentitud autorregresiva a altas frecuencias de control ($50\,\text{Hz}$), los VLA modernos acoplan un **Experto de Acción** continuo entrenado con *Conditional Flow Matching* sobre bloques $\mathbf{A}_t \in \mathbb{R}^{T_a \times d_a}$, atendiendo directamente sobre la caché KV del tronco VLM.

### Transferencia Sim-to-Real y Aleatorización de Dominio

Sea $J(\pi; \xi) = \mathbb{E}_{\tau \sim \pi, \mathcal{T}_\xi}\left[\sum_{t=0}^{H-1} \gamma^t r(\mathbf{s}_t, \mathbf{a}_t)\right]$ el retorno esperado de la política $\pi$ en un simulador parametrizado por $\xi \in \Xi$ (masas de eslabones, holguras de engranajes, fricción del terreno $\mu$, amortiguamiento y extrínsecos de cámara).

> **Teorema:** Bajo **Aleatorización de Dominio (*Domain Randomization*)**, maximizar el retorno esperado sobre una distribución suficientemente amplia de parámetros físicos $p(\xi)$ produce una política $\pi^*$ cuyo desempeño en los parámetros reales desconocidos $\xi_{\text{real}} \in \operatorname{supp}(p)$ queda acotado inferiormente por su riesgo en el peor caso cuando se combina con identificación en línea o adaptación condicionada al historial:

$$
\max_{\pi} \;\; \mathbb{E}_{\xi \sim p(\xi)} \left[ J(\pi; \xi) \right]
$$

En **Rapid Motor Adaptation (RMA)**, una política maestro privilegiada $\pi_{\text{priv}}(\mathbf{a}_t \mid \mathbf{s}_t, \mathbf{e}_t)$ aprende locomoción óptima usando factores físicos exactos $\mathbf{e}_t = E_{\text{priv}}(\xi)$. Luego un módulo estudiante $\hat{\mathbf{e}}_t = \phi(\mathbf{s}_{t-k:t}, \mathbf{a}_{t-k:t-1})$ se entrena por regresión supervisada $\min_\phi \mathbb{E}[\lVert \hat{\mathbf{e}}_t - \mathbf{e}_t \rVert_2^2]$ para inferir rigidez del suelo y masa cargada en milisegundos únicamente a partir del historial propioceptivo.

### Complejidad Asintótica y Restricciones de Tiempo Real

- **MPC Lineal-Cuadrático (iLQR / Riccati):** $\mathcal{O}(H \cdot (n_x^3 + n_x^2 n_u))$ por iteración; opera a $100\text{–}500\,\text{Hz}$ para $n_x \le 36$ en CPUs embebidas.
- **Política de Difusión Visuomotora (U-Net Temporal 1D / Transformer):** $\mathcal{O}(K_{\text{DDIM}} \cdot L \cdot T_a d^2)$ por bloque de acciones; con $K_{\text{DDIM}} = 10$ pasos en GPU de borde (Jetson Orin / RTX 4090), la inferencia toma $15\text{–}40\,\text{ms}$, sosteniendo control en horizonte deslizante a $10\text{–}50\,\text{Hz}$.
- **VLA Autorregresivo de 7B:** Generar $7$ tokens discretos exige $7$ pasos secuenciales limitados por ancho de banda de memoria ($\sim 150\text{–}250\,\text{ms}$ en una GPU, limitando el lazo a $3\text{–}6\,\text{Hz}$ salvo que se acelere con cuantización, bloques de acción o expertos de *flow matching*).

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Desplegar políticas neuronales en hardware físico exige una **arquitectura jerárquica de doble frecuencia** que desacopla el razonamiento semántico lento de los reflejos rápidos y la verificación formal de seguridad:

1. **Sistema 2 (Planificador Semántico / VLM, $1\text{–}5\,\text{Hz}$):** Interpreta instrucciones en lenguaje natural, descompone tareas multietapa en submetas y supervisa éxito o recuperación visual.
2. **Sistema 1 (Política Visuomotora / Experto de Acción, $10\text{–}50\,\text{Hz}$):** Consume cámaras sincronizadas de muñeca y tercera persona más propiocepción para emitir bloques $\mathbf{A}_t$ suaves de forma asíncrona mediante ensamblado temporal (promedio ponderado exponencial de bloques solapados).
3. **Servocontrol de Bajo Nivel y Filtro de Seguridad ($500\text{–}1000\,\text{Hz}$):** Un sistema operativo en tiempo real (Linux PREEMPT\_RT) ejecuta control de impedancia PD, saturación de pares/velocidades y filtros por Funciones Barrera de Control (CBF) mediante programación cuadrática ($\dot{h}(\mathbf{x}, \mathbf{u}) + \alpha h(\mathbf{x}) \ge 0$), garantizando prevención dura de colisiones incluso si la red neuronal emite un pico anómalo.

La implementación de referencia en PyTorch muestra una Política de Difusión Visuomotora temporal 1D en horizonte deslizante (desruidador condicionado con FiLM e inferencia DDIM) acoplada a un controlador de par articular PD con compensación gravitatoria.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalTemporalDenoiser(nn.Module):
    """Desruidador convolucional temporal 1D con modulacion FiLM para Diffusion Policy."""

    def __init__(
        self,
        action_dim: int = 7,
        obs_dim: int = 128,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.obs_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.in_conv = nn.Conv1d(action_dim, hidden_dim, kernel_size=3, padding=1)
        self.mid_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.out_conv = nn.Conv1d(hidden_dim, action_dim, kernel_size=3, padding=1)
        # Escala y desplazamiento FiLM condicionados en (observacion, paso de difusion)
        self.film = nn.Linear(hidden_dim, hidden_dim * 2)
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.norm2 = nn.GroupNorm(8, hidden_dim)

    def forward(
        self, noisy_actions: torch.Tensor, obs_cond: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        # noisy_actions: [B, T_a, d_a], obs_cond: [B, obs_dim], timestep: [B, 1]
        x = noisy_actions.transpose(1, 2)  # [B, d_a, T_a]
        cond = self.time_mlp(timestep) + self.obs_mlp(obs_cond)  # [B, H]
        gamma, beta = self.film(cond).chunk(2, dim=-1)  # cada uno [B, H]

        h = F.silu(self.norm1(self.in_conv(x)))  # [B, H, T_a]
        h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = h + F.silu(self.norm2(self.mid_conv(h)))  # bloque temporal residual [B, H, T_a]
        eps_pred = self.out_conv(h).transpose(1, 2)  # [B, T_a, d_a]
        return eps_pred


class VisuomotorDiffusionPolicy(nn.Module):
    """Perdida de entrenamiento y muestreador rapido DDIM en horizonte deslizante."""

    def __init__(
        self,
        action_dim: int = 7,
        obs_dim: int = 128,
        action_horizon: int = 16,
        train_steps: int = 100,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.train_steps = train_steps
        self.denoiser = ConditionalTemporalDenoiser(action_dim, obs_dim)

        # Agenda lineal de varianza beta
        betas = torch.linspace(1e-4, 2e-2, train_steps)  # [K]
        alphas = 1.0 - betas
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))  # [K]

    def compute_loss(self, clean_actions: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        # clean_actions: [B, T_a, d_a], obs_cond: [B, obs_dim]
        b = clean_actions.shape[0]
        k = torch.randint(0, self.train_steps, (b,), device=clean_actions.device)  # [B]
        noise = torch.randn_like(clean_actions)  # [B, T_a, d_a]
        alpha_bar = self.alphas_cumprod[k].view(b, 1, 1)  # [B, 1, 1]
        noisy_actions = torch.sqrt(alpha_bar) * clean_actions + torch.sqrt(1.0 - alpha_bar) * noise
        t_norm = k.float().unsqueeze(-1) / self.train_steps  # [B, 1]
        eps_pred = self.denoiser(noisy_actions, obs_cond, t_norm)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def sample_ddim(
        self, obs_cond: torch.Tensor, ddim_steps: int = 10, exec_horizon: int = 8
    ) -> torch.Tensor:
        # Muestreo determinista DDIM para control de baja latencia en tiempo real
        b = obs_cond.shape[0]
        device = obs_cond.device
        actions = torch.randn(b, self.action_horizon, self.action_dim, device=device)
        step_indices = torch.linspace(self.train_steps - 1, 0, ddim_steps, device=device).long()

        for i in range(ddim_steps):
            k = step_indices[i]
            t_norm = torch.full((b, 1), k.item() / self.train_steps, device=device)
            eps = self.denoiser(actions, obs_cond, t_norm)  # [B, T_a, d_a]
            ab_curr = self.alphas_cumprod[k]
            ab_prev = self.alphas_cumprod[step_indices[i + 1]] if i + 1 < ddim_steps else torch.tensor(1.0, device=device)
            pred_x0 = (actions - torch.sqrt(1.0 - ab_curr) * eps) / torch.sqrt(ab_curr)
            actions = torch.sqrt(ab_prev) * pred_x0 + torch.sqrt(1.0 - ab_prev) * eps

        return actions[:, :exec_horizon, :]  # [B, T_e, d_a] rebanada en horizonte deslizante


def pd_impedance_safety_controller(
    q: torch.Tensor,
    dq: torch.Tensor,
    q_des: torch.Tensor,
    gravity_torque: torch.Tensor,
    kp: float = 120.0,
    kd: float = 20.0,
    tau_limit: float = 40.0,
) -> torch.Tensor:
    """Controlador docil de par articular a 1 kHz con saturacion dura de seguridad."""
    # q, dq, q_des, gravity_torque: [n_q]
    tau = kp * (q_des - q) - kd * dq + gravity_torque
    return torch.clamp(tau, min=-tau_limit, max=tau_limit)  # [n_q]
```

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Los paradigmas de control robótico se evalúan mediante tasas de éxito en bancos estándar de manipulación (RLBench, CALVIN, LIBERO, SIMPLER), destreza bimanual real (doblado textil, enrutado de cables), recuperación ante perturbaciones en locomoción y frecuencia de lazo cerrado.

| Paradigma de Control | Sistemas Representativos | Frecuencia de Control | Soporte Multimodal | Generalización Semántica Zero-Shot | Requerimiento de Datos / Cómputo | Cuello de Botella Principal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MPC / Cinemática Analítica** | Drake, Crocoddyl, Spot MPC | Muy alta ($200\text{–}1000\,\text{Hz}$) | No (óptimo local unimodal) | Nula (coste manual) | Cero datos de entrenamiento | Exige modelo exacto de geometría y contacto |
| **RL Sim-to-Real + Domain Rand.** | Isaac Gym PPO, RMA | Alta ($50\text{–}200\,\text{Hz}$) | Moderada (política estocástica) | Baja (tarea/morfología fija) | Miles de millones de pasos sim | Diseño de recompensas y brecha física |
| **Imitación por Bloques de Acción** | Diffusion Policy, ACT (ALOHA) | Alta ($10\text{–}50\,\text{Hz}$) | Distribución multimodal nativa | Baja-moderada (por tarea) | $50\text{–}300$ teleoperaciones/tarea | Esfuerzo de teleoperación y cambio covariable |
| **VLA Autorregresivo Discreto** | RT-2, OpenVLA (7B) | Baja ($3\text{–}8\,\text{Hz}$) | Alta vía distribución de tokens | Alta (prior VLM abierto) | Cientos de miles de episodios | Latencia autorregresiva y error de cuantización |
| **VLA Flow-Matching + Experto** | VLA Dual estilo $\pi_0$ | Alta ($20\text{–}50\,\text{Hz}$) | Multimodal continuo nativo | Alta (semántica + destreza) | Multicuerpo + post-entrenamiento | Memoria GPU y calibración entre morfologías |

> **Modo de fallo:** **Desplazamiento Covariable y Error Cuadrático Acumulado en Clonación de Comportamiento.** En imitación pura fuera de línea, una pequeña probabilidad de error por paso $\epsilon$ empuja al robot ligeramente fuera de la distribución de estados expertos $d_{\pi^*}$. Como la política nunca observó estados de recuperación, los errores se acumulan en un episodio de horizonte $H$, haciendo que el coste acumulado esperado crezca cuadráticamente como $\mathcal{O}(\epsilon H^2)$ (Ross, Gordon y Bagnell, 2011). Se mitiga mediante bloques de acción (reduciendo el horizonte efectivo a $H / T_e$), conjuntos correctivos interactivos con humano en el lazo (DAgger / HG-DAgger) e inyección de ruido propioceptivo durante las demostraciones.

> **Modo de fallo:** **Brecha de Realidad en Contacto Rico con Deformables y Fluidos.** Aunque la locomoción de cuerpos rígidos transfiere con gran éxito desde simuladores Isaac/MuJoCo mediante *Domain Randomization*, la histéresis de fricción microscópica, el enredo de cables, el rasgado textil y los reflejos especulares en objetos translúcidos siguen mal aproximados por motores físicos en tiempo real, provocando fallos en ensamblaje fino o manipulación de telas.

> **Modo de fallo:** **Latencia de Inferencia y Desfase en el Lazo de Control.** Ejecutar un VLA de miles de millones de parámetros de manera síncrona dentro del lazo de realimentación introduce un retardo de transporte $\Delta t_{\text{inf}}$. En tareas de contacto rígido (inserción de clavijas), un desfase no compensado convierte la realimentación negativa estabilizadora en oscilación positiva inestable, con riesgo de daño mecánico si no se desacopla mediante bloques asíncronos y control de impedancia dócil.

### Fronteras Abiertas de Investigación

1. **Fusión Sensorial Visuotáctil:** Integrar pieles táctiles ópticas de alta resolución (GelSight, Digit) con visión y sensores de fuerza-par para percibir microdeslizamientos y normales de contacto durante manipulaciones ocluidas.
2. **Espacios de Acción Universales entre Morfologías:** Diseñar representaciones motoras latentes agnósticas al cuerpo físico que transfieran destreza sin fricción entre pinzas paralelas, manos antropomórficas de cinco dedos y humanoides bimanuales.
3. **Aprendizaje por Refuerzo en Línea Real y Modelos de Mundo:** Combinar preentrenamiento VLA fuera de línea con ajuste fino seguro por RL eficiente en muestras en robots físicos para superar la velocidad y fiabilidad de la teleoperación humana.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Colapso Bimodal en Regresión MSE frente a Política de Difusión
Considere un robot plano que se aproxima a un obstáculo circular frente a él en el estado $o$. La mitad de las demostraciones humanas lo rodean por la izquierda con acción $a = -1$ y la otra mitad por la derecha con acción $a = +1$, de modo que la distribución experta real es $p^*(a \mid o) = \frac{1}{2}\delta(a + 1) + \frac{1}{2}\delta(a - 1)$.
1. Deduzca el minimizador global único $\hat{a}_{\text{MSE}}$ del objetivo L2 estándar de Clonación de Comportamiento $\mathcal{L}_{\text{MSE}}(\hat{a}) = \mathbb{E}_{a \sim p^*(\cdot \mid o)}[(\hat{a} - a)^2]$ y explique su consecuencia física.
2. Explique matemáticamente cómo una Política de Difusión condicional $\boldsymbol{\epsilon}_\theta(a_k, o, k)$ evita este fallo durante la inferencia.
:::solution
1. Derivando $\mathcal{L}_{\text{MSE}}(\hat{a})$ respecto a $\hat{a}$ e igualando a cero:

$$
\frac{d}{d\hat{a}} \left[\frac{1}{2}(\hat{a} + 1)^2 + \frac{1}{2}(\hat{a} - 1)^2\right] = (\hat{a} + 1) + (\hat{a} - 1) = 2\hat{a} = 0 \implies \hat{a}_{\text{MSE}} = 0
$$

Físicamente, la acción $\hat{a} = 0$ dirige el robot en línea recta contra el centro del obstáculo, una región con densidad de probabilidad nula bajo la distribución experta.

2. Una Política de Difusión estima el *score* dependiente del tiempo $\nabla_{a_k} \log p_k(a_k \mid o)$ de la mezcla suavizada $p_k(a_k \mid o) = \frac{1}{2}\mathcal{N}(-\sqrt{\bar{\alpha}_k}, 1 - \bar{\alpha}_k) + \frac{1}{2}\mathcal{N}(+\sqrt{\bar{\alpha}_k}, 1 - \bar{\alpha}_k)$. Partiendo de una muestra gaussiana $a_K \sim \mathcal{N}(0, 1)$, cualquier asimetría inicial ($a_K > 0$ o $a_K < 0$) sitúa la partícula en la cuenca de atracción de uno de los modos, y el campo *score* conduce la trayectoria limpiamente hacia $+1$ o $-1$ con probabilidad $1/2$ cada uno, sin colapsar jamás en el promedio inválido $0$.
:::

:::exercise Cota de Error Acumulado en Clonación de Comportamiento
Suponga que un robot ejecuta una tarea de horizonte $H$ pasos donde el coste acotado $c(s, a) \in [0, 1]$ vale $0$ sobre la trayectoria experta y hasta $1$ siempre que el robot sale de distribución. Bajo una política determinista $\hat{\pi}$ cuya probabilidad de error en un paso sobre la distribución de estados expertos satisface $\Pr[\hat{\pi}(s) \neq \pi^*(s)] \le \epsilon$, deduzca la cota superior del coste acumulado esperado $J(\hat{\pi})$ y analice cómo los bloques de acción de longitud ejecutada $T_e$ modifican el factor de acumulación.
:::solution
En el paso $t \in \{0, 1, \dots, H-1\}$, la probabilidad de cometer el *primer* error exactamente en $t$ (habiendo permanecido en la distribución experta en $0, \dots, t-1$) está acotada por $\epsilon$. Una vez ocurrido el error en $t$, el robot ingresa en estados no vistos y en el peor caso incurre en coste máximo $1$ durante todos los $H - t$ pasos restantes. Sumando sobre $t = 0, \dots, H-1$:

$$
J(\hat{\pi}) \le \sum_{t=0}^{H-1} \epsilon (H - t) = \epsilon \sum_{j=1}^{H} j = \epsilon \frac{H(H + 1)}{2} = \mathcal{O}(\epsilon H^2)
$$

En cambio, ejecutar bloques coherentes de longitud $T_e$ reduce las fronteras de decisión en lazo abierto de $H$ a $M = H / T_e$. Si cada bloque tiene probabilidad de desvío $\epsilon_{\text{chunk}}$ y coste restante máximo $(M - m) T_e$, la cota pasa a ser:

$$
J_{\text{chunk}} \le \epsilon_{\text{chunk}} T_e \frac{M(M+1)}{2} \approx \frac{\epsilon_{\text{chunk}}}{2 T_e} H^2
$$

Así, siempre que el generador por bloques mantenga $\epsilon_{\text{chunk}} \approx \epsilon$, el bloqueado reduce la deriva acumulada por un factor $T_e$, mientras que DAgger (recolectar correcciones interactivas sobre $d_{\hat{\pi}}$) reduce la dependencia asintótica de $\mathcal{O}(\epsilon H^2)$ a $\mathcal{O}(\epsilon H)$.
:::

:::exercise Latencia del Lazo en Tiempo Real y Presupuesto de Pasos DDIM
Un brazo robótico de 7 GDL opera una Política de Difusión en horizonte deslizante a $f_{\text{ctrl}} = 20\,\text{Hz}$ (cada ciclo dura $50\,\text{ms}$) con horizonte de ejecución $T_e = 4$ pasos por bloque. La captura de cámara más la codificación visual ViT toma $18\,\text{ms}$, y cada paso hacia adelante de desruido de la red de acción toma $6.5\,\text{ms}$ en la GPU embarcada.
1. Si la política corre de modo síncrono (bloqueando al robot durante la inferencia), ¿cuántos pasos DDIM $K_{\text{sync}}$ caben en un único ciclo de $50\,\text{ms}$?
2. Si el sistema corre asíncronamente en doble búfer (calculando el siguiente bloque mientras el controlador de bajo nivel ejecuta los $T_e = 4$ pasos actuales), ¿cuántos pasos DDIM $K_{\text{async}}$ son sostenibles sin detener el brazo?
:::solution
1. En un ciclo síncrono de $50\,\text{ms}$, el presupuesto restante tras $18\,\text{ms}$ de percepción visual es $50 - 18 = 32\,\text{ms}$. Dividiendo por $6.5\,\text{ms}$ por paso:

$$
K_{\text{sync}} = \left\lfloor \frac{32}{6.5} \right\rfloor = 4 \text{ pasos DDIM}
$$

Cuatro pasos suelen resultar insuficientes para trayectorias precisas de contacto sin destilación previa.

2. En un esquema asíncrono de doble búfer, ejecutar $T_e = 4$ acciones a $20\,\text{Hz}$ concede una ventana completa de $4 \times 50\,\text{ms} = 200\,\text{ms}$ para calcular el bloque siguiente. Restando los $18\,\text{ms}$ de percepción quedan $182\,\text{ms}$:

$$
K_{\text{async}} = \left\lfloor \frac{182}{6.5} \right\rfloor = 28 \text{ pasos DDIM}
$$

Ejecutar $12\text{–}16$ pasos DDIM concluye cómodamente en $\sim 120\,\text{ms}$, dejando un margen de seguridad de $80\,\text{ms}$ contra variabilidad del sistema operativo mientras produce trayectorias suaves y precisas.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Ross, S., Gordon, G. J., & Bagnell, D. (2011).** *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger).* Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 15, 627–635. Demuestra que la clonación de comportamiento ingenua sufre error acumulado cuadrático $O(\epsilon T^2)$ por desplazamiento de covariables y prueba que consultar iterativamente al experto reduce el arrepentimiento a lineal $O(\epsilon T)$. Artículo teórico fundacional del aprendizaje por imitación en robótica.
2. **Levine, S., Finn, C., Darrell, T., & Abbeel, P. (2016).** *End-to-End Training of Deep Visuomotor Policies.* Journal of Machine Learning Research (JMLR), 17(39), 1–40. Demuestra búsqueda guiada de políticas que mapean píxeles crudos de cámara directamente a torques articulares para tareas de manipulación con contacto rico como enroscar tapas e insertar piezas. Trabajo histórico que inauguró el control visuomotor profundo de extremo a extremo.
3. **Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017).** *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 23–30. Demuestra que aleatorizar texturas no fotorrealistas, iluminación y parámetros de cámara durante el entrenamiento en simulación obliga a las políticas visuales a generalizar *zero-shot* al hardware físico real. Metodología central de transferencia *sim-to-real* vigente en locomoción y manipulación.
4. **Kumar, A., Fu, Z., Pathak, D., & Malik, J. (2021).** *RMA: Rapid Motor Adaptation for Legged Robots.* Robotics: Science and Systems (RSS). Combina una política base de aprendizaje por refuerzo con un módulo de adaptación rápida en línea que infiere fricción del terreno, carga útil y desgaste motor desde el historial propioceptivo en tiempo real. Permite a cuadrúpedos atravesar superficies deformables y resbaladizas nunca vistas sin usar visión.
5. **Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B., & Song, S. (2023).** *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* Robotics: Science and Systems (RSS) / International Journal of Robotics Research (IJRR, 2024), [arXiv:2303.04137](https://arxiv.org/abs/2303.04137). Formula el control robótico como difusión condicional de eliminación de ruido sobre bloques de acciones en horizonte deslizante, capturando demostraciones humanas multimodales sin promediado destructivo de modos. Se ha consolidado como un paradigma principal para manipulación diestra.

### Arquitecturas Modernas, Sistemas Clínicos y Físicos

6. **Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. (2023).** *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA & ACT).* Robotics: Science and Systems (RSS). Presenta *Action Chunking with Transformers* (ACT) entrenado como VAE condicional junto con un sistema abierto de teleoperación bimanual de bajo costo, resolviendo tareas de contacto fino con apenas 50 demostraciones. Muestra cómo predecir secuencias de acciones mitiga el error acumulado.
7. **Brohan, A., Brown, N., Carbajal, J., Chebotar, Y., Chen, X., Choromanski, K., et al. (2023).** *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control.* Conference on Robot Learning (CoRL), PMLR 229, 2165–2183. Unifica preentrenamiento visión-lenguaje a escala web con acciones robóticas tokenizadas dentro de un mismo *transformer*, desbloqueando generalización semántica *zero-shot* ante objetos e instrucciones inéditas. Definió la clase moderna de modelos Visión-Lenguaje-Acción (VLA).
8. **Open X-Embodiment Collaboration (O'Neill, A., Rehman, A., Maddukuri, A., Gupta, A., Padalkar, A., Lee, A., et al.) (2024).** *Open X-Embodiment: Robotic Learning Datasets and RT-X Models.* IEEE International Conference on Robotics and Automation (ICRA), 6892–6903. Reúne más de un millón de trayectorias reales a través de 22 morfologías robóticas distintas y 527 habilidades, demostrando transferencia positiva entre cuerpos diferentes en políticas generalistas. Hito empírico que establece principios de escalamiento de datos en IA física.
9. **Kim, M. J., Pertsch, K., Karamcheti, S., Xiao, T., Balakrishna, A., Nair, S., et al. (2024).** *OpenVLA: An Open-Source Vision-Language-Action Model.* Conference on Robot Learning (CoRL). Entrena un modelo VLA abierto de 7B parámetros que fusiona representaciones visuales DINOv2 y SigLIP con una base Llama 2 sobre 970,000 trayectorias de Open X-Embodiment, superando a modelos cerrados mayores y admitiendo ajuste fino LoRA en GPUs de consumo. Línea base abierta esencial para investigación y despliegue de VLAs.
10. **Black, K., Brown, N., Driess, D., Esmail, A., Equi, M., Finn, C., et al. (2024).** *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control.* Physical Intelligence Technical Report. Acopla un VLM preentrenado con un experto de acción continuo por *Flow Matching* capaz de generar trayectorias motoras suaves a 50 Hz para tareas bimanuales diestras como doblar ropa y recoger mesas. Demuestra cómo las cabezas de flujo continuo superan las limitaciones de cuantización de los tokens VLA discretos.

### Libros de Texto, Revisiones y Estándares

11. **Lynch, K. M., & Park, F. C. (2017).** *Modern Robotics: Mechanics, Planning, and Control.* Cambridge University Press, Cambridge. Libro de texto de posgrado de referencia que presenta cinemática de cuerpos rígidos en $\mathrm{SE}(3)$, teoría de tornillos, dinámica lagrangiana, planificación de trayectorias y control de impedancia bajo un formalismo unificado de grupos de Lie. Base física indispensable para diseñar controladores robóticos aprendidos.
12. **Tedrake, R. (2023).** *Robotic Manipulation: Perception, Planning, and Control.* MIT Course Notes. Conecta la percepción geométrica clásica, la mecánica de contacto, la optimización de trayectorias y el aprendizaje visuomotor moderno mediante simulaciones ejecutables. Referencia fundamental que tiende un puente entre la teoría matemática de control y la manipulación aprendida contemporánea.
13. **ISO 10218-1/2 & ISO/TS 15066 (2011–2025).** *Robotics — Safety Requirements for Industrial Robots and Collaborative Robots.* International Organization for Standardization, Geneva. Estándares internacionales de seguridad que especifican límites de fuerza y torque, monitoreo de velocidad y separación, y capas de parada de emergencia en hardware para colaboración humano-robot. Referencia obligatoria de ingeniería para desplegar políticas físicas aprendidas en entornos compartidos con personas.
