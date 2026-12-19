# Robótica Inteligente e IA Física: Control Visuomotor, Políticas de Difusión y Modelos Fundacionales Corpóreos

A diferencia de los agentes de software que operan en entornos digitales reversibles, los robots corpóreos actúan de forma continua en el espacio físico sometidos a inercia de cuerpos rígidos, dinámicas de contacto unilaterales, fricción de Coulomb, observabilidad parcial y plazos estrictos de tiempo real. La IA física moderna tiende un puente entre la mecánica analítica y el control óptimo clásico con el aprendizaje de políticas visuomotoras multimodales: las Políticas de Difusión Visuomotora capturan trayectorias humanas multimodales complejas, los modelos fundacionales Visión-Lenguaje-Acción (VLA) anclan el razonamiento semántico directamente en comandos motores, y los simuladores físicos masivamente paralelos en GPU junto con *Domain Randomization* permiten transferencia *sim-to-real* *zero-shot* para locomoción ágil. Esta monografía desarrolla los fundamentos matemáticos, la arquitectura de control de doble frecuencia, los compromisos empíricos y los modos de fallo físicos de la robótica a nivel de posgrado.

> **Idea clave:** La manipulación robótica en el mundo real es intrínsecamente multimodal y de lazo cerrado: regresar estimaciones puntuales de acciones paso a paso falla catastróficamente al promediar trayectorias incompatibles, mientras que las políticas generativas condicionales que predicen bloques de acciones en horizonte deslizante preservan la multimodalidad y suprimen el error acumulado temporal.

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

## 6. Literatura Primaria y Referencias

1. **Ross, S., Gordon, G. J., & Bagnell, D. (2011).** *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger).* Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 15, pp. 627–635.
2. **Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017).** *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pp. 23–30.
3. **Kumar, A., Fu, Z., Pathak, D., & Malik, J. (2021).** *RMA: Rapid Motor Adaptation for Legged Robots.* Robotics: Science and Systems (RSS).
4. **Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B., & Song, S. (2023).** *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* Robotics: Science and Systems (RSS) / International Journal of Robotics Research (IJRR, 2024), [arXiv:2303.04137](https://arxiv.org/abs/2303.04137).
5. **Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. (2023).** *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA & ACT).* Robotics: Science and Systems (RSS).
6. **Brohan, A., Brown, N., Carbajal, J., Chebotar, Y., Chen, X., Choromanski, K., Ding, T., Driess, D., Dubey, A., Finn, C., Florence, P., Fu, C., Arenas, M. G., Gopalakrishnan, K., Han, K., Hausman, K., Herzog, A., Hsu, J., Ichter, B., Irpan, A., Joshi, N., Julian, R., Kalashnikov, D., Kuang, Y., Leal, I., Lee, L., Lee, T.-W. E., Levine, S., Lu, Y., Michalewski, H., Mordatch, I., Pertsch, K., Rao, K., Reymann, K., Ryoo, M., Salazar, G., Sanketi, P., Sermanet, P., Singh, J., Singh, A., Soricut, R., Tran, H., Vanhoucke, V., Vuong, Q., Wahid, A., Welker, S., Wohlhart, P., Wu, J., Xia, F., Xiao, T., Xu, P., Xu, S., Yu, T., & Zitkovich, B. (2023).** *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control.* Conference on Robot Learning (CoRL).
7. **Kim, M. J., Pertsch, K., Karamcheti, S., Xiao, T., Balakrishna, A., Nair, S., Rafailov, R., Foster, E., Lam, G., Sanketi, P., Vuong, Q., Kollar, T., Burchfiel, B., Tedrake, R., Sadigh, D., Levine, S., Liang, P., & Finn, C. (2024).** *OpenVLA: An Open-Source Vision-Language-Action Model.* Conference on Robot Learning (CoRL).
