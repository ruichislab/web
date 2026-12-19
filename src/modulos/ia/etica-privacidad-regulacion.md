# Ética, Privacidad y Regulación en Inteligencia Artificial

Cuando un sistema de IA recomienda una canción equivocada, no pasa nada grave. Cuando una IA ayuda a decidir quién recibe un crédito hipotecario, una entrevista laboral o atención médica urgente, la equidad y la privacidad afectan directamente la vida y la dignidad de las personas. Esta lección explica primero la ética, la privacidad y las leyes de IA en un lenguaje claro y cotidiano —para que reconozcas tus derechos y detectes riesgos reales— y luego te guía paso a paso hacia las matemáticas formales de privacidad, los teoremas de equidad y los marcos regulatorios globales que aplican ingenieros y legisladores.

> **Idea clave:** La privacidad, la equidad y la utilidad predictiva no fallan de manera independiente, sino que obedecen compromisos matemáticos estrictos. La privacidad diferencial acota la memorización individual con un costo irreducible en complejidad muestral que escala con la dimensión $\sqrt{d}/(n\varepsilon)$, mientras que tasas base desiguales entre grupos demográficos hacen algebraicamente imposible satisfacer simultáneamente la calibración y la igualdad de tasas de error para cualquier predictor imperfecto.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Piensa en cómo la sociedad mantiene seguros **los alimentos y los edificios**. Cuando abre un restaurante en tu barrio, no simplemente cruzamos los dedos esperando que el dueño sea honesto. Contamos con etiquetas claras de ingredientes, inspecciones de higiene y reglas proporcionales al riesgo: la cocina de un hospital que prepara comida para pacientes delicados pasa por controles mucho más estrictos que el puesto de limonada de un niño en la esquina.

La ética, la privacidad y la regulación de la IA siguen exactamente esa misma lógica. Como los sistemas de IA aprenden a partir de millones de registros de personas reales, dos peligros cotidianos pueden colarse en silencio. Primero, un sistema entrenado con datos privados puede memorizar sin querer y revelar detalles de una persona concreta. Segundo, si las decisiones humanas del pasado contenían prejuicios, la IA puede absorber esas viejas costumbres y repetirlas automáticamente a gran escala. Las reglas modernas de IA existen para evitar ambos daños sin frenar las herramientas útiles del día a día.

### Cómo Funciona en 3 Pasos Simples

1. **Proteger los datos personales para que nadie quede expuesto:** Borrar tu nombre de una hoja de cálculo rara vez basta para mantenerte anónimo, porque tu fecha de nacimiento, código postal y hábitos de compra aún pueden señalarte con precisión. Las técnicas modernas de privacidad añaden un pequeño desenfoque aleatorio controlado durante el entrenamiento para que la IA aprenda tendencias generales sin memorizar la historia privada de ninguna persona individual.
2. **Auditar las decisiones para detectar injusticias ocultas:** Antes de dejar que un programa filtre solicitudes o calcule riesgos, los equipos responsables comprueban si el sistema comete muchas más falsas alarmas o rechazos injustos en un grupo que en otro, reconociendo que decidir qué es "justo" es siempre una decisión humana y ética, no un simple ajuste matemático.
3. **Ajustar las reglas al nivel de riesgo real:** Las leyes modernas de IA dividen los sistemas por niveles de riesgo. Herramientas cotidianas como filtros de correo o recomendadores de películas tienen exigencias mínimas; los asistentes conversacionales deben avisarte con claridad que estás hablando con una IA; y los sistemas de alto impacto en salud, empleo, banca o justicia requieren pruebas rigurosas, documentación clara y supervisión humana real.

### Ejemplo de la Vida Real

Imagina solicitar por internet el **alquiler de un apartamento o un préstamo bancario**. Detrás de la pantalla, un sistema automático puede evaluar tu solicitud en milisegundos. Si esa herramienta aprendió de décadas de registros antiguos donde ciertos barrios eran rechazados injustamente, la IA podría penalizar en silencio a buenos solicitantes de esas zonas —aunque nunca se haya escrito el género ni el origen en el formulario— usando simplemente el código postal o el historial laboral como sustitutos.

Al mismo tiempo, piensa en **historiales médicos o conversaciones privadas** que escribes en un asistente en línea. Sin reglas sólidas de privacidad, los datos confidenciales que compartes hoy podrían guardarse, reutilizarse o incluso reaparecer en futuros entrenamientos. Entender cómo funcionan las protecciones de privacidad y las leyes basadas en riesgo te ayuda a hacer las preguntas correctas tanto como ciudadano como profesional que usa IA en su trabajo.

### Lo Que Acabas de Aprender

- **Borrar nombres no garantiza privacidad real:** Los registros personales aún pueden identificarte al cruzar detalles cotidianos, por lo que las defensas modernas protegen la huella individual desde el entrenamiento.
- **La equidad es una decisión humana respaldada por pruebas:** El software refleja los datos con los que aprende, y equilibrar distintos tipos de errores exige responsabilidad humana, no fe ciega en un algoritmo.
- **Las buenas leyes de IA se ajustan al riesgo:** Las herramientas cotidianas siguen siendo ágiles, mientras que los sistemas que afectan la salud, el empleo, el crédito o los derechos legales exigen transparencia y supervisión humana estricta.

:::quickcheck ¿Por Qué Distintas Herramientas de IA Tienen Reglas Distintas?
Un hospital utiliza una herramienta de IA para ayudar a los médicos a detectar señales tempranas de tumores en radiografías, mientras que una aplicación de música usa IA para armar tu lista de canciones del viernes por la tarde. Bajo la regulación moderna basada en riesgos, ¿por qué el sistema del hospital enfrenta pruebas estrictas, auditorías y supervisión humana obligatoria mientras la aplicación de música no?
:::answer
Porque el daño real de un error es completamente distinto. Si la aplicación de música falla con una canción, presionas "siguiente" y pierdes dos segundos. Si la herramienta del hospital pasa por alto un tumor o genera falsas alarmas constantes, están en juego la salud y la vida de un paciente. La regulación basada en riesgos concentra las exigencias fuertes allí donde un error puede afectar gravemente la seguridad, los derechos o el sustento de las personas.
:::

---

## 1. Contexto Histórico y Formulación del Problema

El linaje institucional de la gobernanza algorítmica antecede en medio siglo al aprendizaje profundo moderno. En Estados Unidos, la *Fair Credit Reporting Act* (1970) y la *Equal Credit Opportunity Act* (1974) establecieron los primeros mandatos legales de explicación ante decisiones adversas y escrutinio de impacto dispar en calificación crediticia automatizada, mientras que el Informe Belmont (1979) codificó los principios de beneficencia, respeto a las personas y justicia en la investigación con sujetos humanos. Durante tres décadas, sin embargo, los sistemas estadísticos de decisión se basaron en modelos lineales generalizados de baja dimensión cuyos coeficientes podían auditarse directamente.

Dos acontecimientos rompieron ese equilibrio a mediados de la década de 2010. Primero, la investigación de ProPublica en 2016 sobre el sistema de evaluación de reincidencia COMPAS (Angwin et al.) expuso una colisión matemática profunda: el proveedor demostró que COMPAS estaba bien calibrado entre grupos raciales (igual Valor Predictivo Positivo), mientras que ProPublica probó que los acusados afroamericanos que no reincidían tenían casi el doble de probabilidad de ser clasificados erróneamente como alto riesgo frente a acusados blancos (Tasas de Falsos Positivos desiguales). En menos de un año, Chouldechova (2017) y Kleinberg, Mullainathan y Raghavan (2017) demostraron que dicha tensión no era un defecto de programación, sino un teorema fundamental de la probabilidad siempre que difieran las tasas base entre grupos. Segundo, las redes neuronales de alta capacidad entrenadas en corpus de escala web exhibieron memorización literal y vulnerabilidad a Ataques de Inferencia de Membresía (Shokri et al., 2017), dejando obsoleta la anonimización ad hoc (eliminación de identificadores directos o $k$-anonimato) frente a ataques de enlace con información auxiliar.

Los regímenes regulatorios evolucionaron en paralelo desde leyes de protección de datos hacia una gobernanza del ciclo de vida completo de la IA:

- **RGPD (Reglamento (UE) 2016/679):** Codificó la minimización de datos, la limitación de finalidad, las Evaluaciones de Impacto de Protección de Datos (EIPD) y derechos cualificados frente a decisiones únicamente automatizadas (Artículo 22).
- **Marco de Gestión de Riesgos de IA del NIST (AI RMF 1.0, 2023):** Estableció una taxonomía operativa sociotécnica articulada en cuatro funciones continuas: *Gobernar*, *Mapear*, *Medir* y *Gestionar*.
- **Reglamento de IA de la UE (Reglamento (UE) 2024/1689):** Introdujo una arquitectura vinculante de seguridad de producto en cuatro niveles de riesgo: (i) *Riesgo Inaceptable* (prácticas prohibidas como puntuación social y extracción indiscriminada de rostros), (ii) *Sistemas de Alto Riesgo* (biometría, infraestructuras críticas, crédito, empleo, dispositivos médicos y aplicación de la ley, sujetos a evaluaciones de conformidad obligatorias, gobernanza de datos, trazabilidad y supervisión humana), (iii) *Riesgo Limitado* (obligaciones de transparencia para medios sintéticos y sistemas conversacionales) y (iv) *Riesgo Mínimo*, complementado por un régimen específico para modelos de IA de Propósito General (GPAI) con riesgo sistémico activado por un cómputo acumulado de entrenamiento superior a $10^{25}$ operaciones de punto flotante (FLOPs).

Formalmente, el problema de aprendizaje bajo restricciones de gobernanza busca un mecanismo aleatorio de entrenamiento $\mathcal{M}: \mathcal{D} \to \Theta$ que produzca parámetros $\theta \in \Theta$ y una política de decisión $\hat{Y} = f_\theta(X)$ minimizando la pérdida poblacional esperada sujeto simultáneamente a restricciones de privacidad, equidad grupal y auditabilidad regulatoria:

$$
\min_{\mathcal{M},\, f_\theta} \; \mathbb{E}_{(X, A, Y) \sim \mathcal{P},\, \theta \sim \mathcal{M}(D)} \left[ \ell\big(f_\theta(X), Y\big) \right]
$$

sujeto a:

$$
\mathcal{M} \text{ satisface } (\varepsilon, \delta)\text{-DP}, \qquad \Phi_{\text{fair}}(f_\theta, \mathcal{P}, A) \le \tau_{\text{fair}}, \qquad \mathcal{A}_{\text{audit}}(D, \theta) \in \mathcal{C}_{\text{reg}}.
$$

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $X$ | $\mathcal{X} \subseteq \mathbb{R}^d$ | Vector de atributos observados de un individuo |
| $A$ | $\mathcal{A} = \{0, 1\}$ | Atributo demográfico protegido (pertenencia a grupo) |
| $Y, \hat{Y}$ | $\{0, 1\}$ | Etiqueta binaria real y decisión binaria del modelo |
| $S$ | $[0, 1]$ | Puntuación continua de riesgo emitida por el modelo |
| $p_a$ | $[0, 1]$ | Tasa base del grupo, $p_a = \mathbb{P}(Y = 1 \mid A = a)$ |
| $D, D'$ | $\mathcal{Z}^n$ | Conjuntos de datos vecinos que difieren a lo sumo en un registro |
| $\mathcal{M}$ | $\mathcal{Z}^n \to \mathcal{R}$ | Mecanismo aleatorio de entrenamiento o consulta |
| $\varepsilon, \delta$ | $\mathbb{R}_{\ge 0} \times [0, 1)$ | Parámetro de pérdida de privacidad y probabilidad de fallo en $(\varepsilon, \delta)$-DP |
| $\Delta_2 f$ | $\mathbb{R}_{\ge 0}$ | Sensibilidad global $\ell_2$ de la consulta $f$: $\sup_{D \sim D'} \lVert f(D) - f(D') \rVert_2$ |
| $C, \sigma$ | $\mathbb{R}_{>0}$ | Norma de recorte de gradiente por muestra y multiplicador de ruido gaussiano |
| $q, T$ | $(0, 1] \times \mathbb{N}$ | Tasa de submuestreo de Poisson $B/n$ y número de pasos de SGD |
| $\alpha$ | $(1, \infty)$ | Orden de la divergencia de Rényi en Privacidad Diferencial de Rényi (RDP) |

### Privacidad Diferencial y Formalismo de DP-SGD

> **Definición:** (Privacidad Diferencial $(\varepsilon, \delta)$; Dwork et al., 2006) Un mecanismo aleatorio $\mathcal{M}: \mathcal{Z}^n \to \mathcal{R}$ satisface privacidad diferencial $(\varepsilon, \delta)$ si para todo par de conjuntos vecinos $D, D' \in \mathcal{Z}^n$ que difieren en un único registro y para todo subconjunto medible de salidas $E \subseteq \mathcal{R}$,
> $$
> \mathbb{P}\big[\mathcal{M}(D) \in E\big] \le e^{\varepsilon}\,\mathbb{P}\big[\mathcal{M}(D') \in E\big] + \delta.
> $$

La privacidad diferencial posee dos propiedades estructurales clave para arquitecturas modulares de aprendizaje automático: *invarianza bajo posprocesamiento* (ninguna función $h$ independiente de los datos aplicada a $\mathcal{M}(D)$ degrada $(\varepsilon, \delta)$) y *composición*. Para una consulta vectorial $f: \mathcal{Z}^n \to \mathbb{R}^d$ con sensibilidad global $\Delta_2 f$, añadir ruido gaussiano isotrópico $\mathcal{M}(D) = f(D) + \mathcal{N}(0, \sigma_{\text{abs}}^2 I_d)$ garantiza $(\varepsilon, \delta)$-DP siempre que:

$$
\sigma_{\text{abs}} \ge \frac{\Delta_2 f \sqrt{2 \ln(1.25 / \delta)}}{\varepsilon} \qquad \text{para } \varepsilon \in (0, 1).
$$

Para contabilizar la privacidad de forma ajustada a lo largo de miles de iteraciones de descenso de gradiente estocástico, los sistemas modernos emplean **Privacidad Diferencial de Rényi (RDP)** (Mironov, 2017). Un mecanismo satisface $(\alpha, \rho)$-RDP si para todo par vecino $D \sim D'$, la divergencia de Rényi de orden $\alpha > 1$ cumple:

$$
D_\alpha\big(\mathcal{M}(D) \,\|\, \mathcal{M}(D')\big) = \frac{1}{\alpha - 1} \ln \mathbb{E}_{z \sim \mathcal{M}(D')} \left[ \left( \frac{\mathbb{P}[\mathcal{M}(D) = z]}{\mathbb{P}[\mathcal{M}(D') = z]} \right)^\alpha \right] \le \rho.
$$

Para el mecanismo gaussiano con multiplicador $\sigma = \sigma_{\text{abs}} / \Delta_2 f$, la garantía RDP exacta es $\rho(\alpha) = \frac{\alpha}{2\sigma^2}$. Bajo composición adaptativa de $T$ pasos idénticos, los valores RDP se suman linealmente: $\rho_{\text{total}}(\alpha) = T \cdot \rho(\alpha)$. Cuando cada paso emplea submuestreo de Poisson con tasa $q = B/n$ (como en DP-SGD con umbral de recorte por muestra $C$ tal que $\Delta_2 = C$), la amplificación por submuestreo reduce la divergencia por paso a $O\big(q^2 \alpha / \sigma^2\big)$ para $\alpha$ moderados, obteniendo un costo compuesto total de:

$$
\varepsilon_{\text{total}} = O\!\left( \frac{q \sqrt{T \ln(1/\delta)}}{\sigma} \right).
$$

La conversión de cualquier garantía $(\alpha, \rho_{\text{total}}(\alpha))$-RDP a privacidad $(\varepsilon, \delta)$-DP estándar para un $\delta \in (0, 1)$ objetivo se obtiene minimizando sobre $\alpha > 1$:

$$
\varepsilon(\delta) = \min_{\alpha > 1} \left\{ \rho_{\text{total}}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right\}.
$$

De manera crucial, $(\varepsilon, \delta)$-DP acota directamente la ventaja del adversario óptimo en un Ataque de Inferencia de Membresía (MIA), donde se intenta distinguir si un registro objetivo $z^*$ perteneció a $D$ (hipótesis $H_1$) o fue excluido (hipótesis $H_0$).

> **Proposición:** (Cota Bayesiana Óptima de Inferencia de Membresía) Para todo mecanismo $\mathcal{M}$ que satisface $(\varepsilon, \delta)$-DP y toda prueba binaria de membresía $\phi: \mathcal{R} \to \{0, 1\}$ bajo distribución a priori uniforme $\mathbb{P}(H_0) = \mathbb{P}(H_1) = 1/2$, la ventaja del adversario $\mathrm{Adv}_{\mathrm{MIA}} = \mathbb{P}(\phi(\mathcal{M}(D)) = 1 \mid H_1) - \mathbb{P}(\phi(\mathcal{M}(D)) = 1 \mid H_0)$ cumple:
> $$
> \mathrm{Adv}_{\mathrm{MIA}} \le \frac{e^{\varepsilon} - 1 + 2\delta}{e^{\varepsilon} + 1}.
> $$

*Esquema de demostración:* Sean $\mathrm{TPR} = \mathbb{P}(\phi = 1 \mid H_1)$ y $\mathrm{FPR} = \mathbb{P}(\phi = 1 \mid H_0)$. Aplicando las desigualdades de $(\varepsilon, \delta)$-DP tanto a la región de aceptación $E = \{\phi = 1\}$ como a su complemento $E^c = \{\phi = 0\}$, se obtienen $\mathrm{TPR} \le e^\varepsilon \mathrm{FPR} + \delta$ y $1 - \mathrm{FPR} \le e^\varepsilon (1 - \mathrm{TPR}) + \delta$. Al sumar ambas desigualdades resulta $(1 + e^\varepsilon)(\mathrm{TPR} - \mathrm{FPR}) \le e^\varepsilon - 1 + 2\delta$, de donde se sigue la cota inmediatamente. Para $\varepsilon = 1.0$ y $\delta = 10^{-5}$, $\mathrm{Adv}_{\mathrm{MIA}} \le 0.462$; para $\varepsilon = 10$, la cota degenera a $0.9999$, evidenciando por qué valores elevados de $\varepsilon$ ofrecen protección empírica débil frente a ataques dirigidos.

### Criterios Estadísticos de Equidad y Teoremas de Imposibilidad

> **Definición:** (Criterios Canónicos de Equidad Grupal) Sea $\hat{Y} \in \{0, 1\}$ un predictor binario y $S \in [0, 1]$ una puntuación continua con atributo protegido $A \in \{0, 1\}$:
> 1. **Paridad Demográfica (Estadística):** $\hat{Y} \perp A$, es decir, $\mathbb{P}(\hat{Y} = 1 \mid A = 0) = \mathbb{P}(\hat{Y} = 1 \mid A = 1)$.
> 2. **Probabilidades Igualadas (*Equalized Odds* / Separación):** $\hat{Y} \perp A \mid Y$, exigiendo igual $\mathrm{FPR}_a = \mathbb{P}(\hat{Y} = 1 \mid Y = 0, A = a)$ e igual $\mathrm{FNR}_a = \mathbb{P}(\hat{Y} = 0 \mid Y = 1, A = a)$ para todo $a \in \mathcal{A}$.
> 3. **Paridad Predictiva / Calibración Intragrupo (Suficiencia):** $Y \perp A \mid \hat{Y}$ (o $Y \perp A \mid S$), exigiendo igual Valor Predictivo Positivo $\mathrm{PPV}_a = \mathbb{P}(Y = 1 \mid \hat{Y} = 1, A = a)$ para todo $a \in \mathcal{A}$.

> **Teorema:** (Teorema de Imposibilidad de Equidad; Chouldechova, 2017; Kleinberg et al., 2017) Para cualquier predictor binario $\hat{Y}$ evaluado en el grupo $a \in \{0, 1\}$ con tasa base $p_a \in (0, 1)$, valor predictivo positivo $\mathrm{PPV}_a \in (0, 1)$, tasa de falsos positivos $\mathrm{FPR}_a$ y tasa de falsos negativos $\mathrm{FNR}_a$, se cumple la identidad algebraica exacta:
> $$
> \mathrm{FPR}_a = \frac{p_a}{1 - p_a} \cdot \frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} \cdot (1 - \mathrm{FNR}_a).
> $$
> En consecuencia, siempre que las tasas base difieran entre grupos ($p_0 \neq p_1$) y el predictor sea imperfecto ($\mathrm{PPV}_a < 1$ y $\mathrm{FNR}_a < 1$), es matemáticamente imposible satisfacer de forma simultánea la Paridad Predictiva ($\mathrm{PPV}_0 = \mathrm{PPV}_1$) y las Probabilidades Igualadas ($\mathrm{FPR}_0 = \mathrm{FPR}_1$ y $\mathrm{FNR}_0 = \mathrm{FNR}_1$).

*Derivación:* Fijando el grupo $a$ y omitiendo el condicionamiento explícito en $A = a$ para mayor claridad, las probabilidades relativas (*odds*) de un falso positivo dado $\hat{Y} = 1$ cumplen por el teorema de Bayes:

$$
\frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} = \frac{\mathbb{P}(Y = 0 \mid \hat{Y} = 1)}{\mathbb{P}(Y = 1 \mid \hat{Y} = 1)} = \frac{\mathbb{P}(\hat{Y} = 1 \mid Y = 0)\,\mathbb{P}(Y = 0)}{\mathbb{P}(\hat{Y} = 1 \mid Y = 1)\,\mathbb{P}(Y = 1)} = \frac{\mathrm{FPR}_a \cdot (1 - p_a)}{(1 - \mathrm{FNR}_a) \cdot p_a}.
$$

Despejando $\mathrm{FPR}_a$ se obtiene directamente:

$$
\mathrm{FPR}_a = \frac{p_a}{1 - p_a} \cdot \frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} \cdot (1 - \mathrm{FNR}_a).
$$

Si imponemos $\mathrm{PPV}_0 = \mathrm{PPV}_1 = v \in (0, 1)$ y $\mathrm{FNR}_0 = \mathrm{FNR}_1 = \beta \in [0, 1)$, la razón entre las tasas de falsos positivos queda rígidamente determinada por la razón de las *odds* previas:

$$
\frac{\mathrm{FPR}_1}{\mathrm{FPR}_0} = \frac{p_1 / (1 - p_1)}{p_0 / (1 - p_0)} \neq 1 \quad \text{siempre que } p_1 \neq p_0.
$$

Por tanto, exigir calibración entre grupos con tasas base distintas *fuerza* necesariamente una mayor tasa de falsos positivos en el grupo con tasa base superior, a menos que se sesgue deliberadamente $\mathrm{FNR}_a$ o se alcance predicción perfecta sin error.

### Complejidad Cuantitativa y Escalamiento Privacidad-Utilidad

En la minimización empírica de riesgo convexa $L$-Lipschitz sobre un espacio paramétrico de dimensión $d$ con $n$ muestras, Bassily, Smith y Thakurta (2014) demostraron que el exceso de riesgo empírico óptimo minimax de cualquier algoritmo $(\varepsilon, \delta)$-DP escala como:

$$
\mathbb{E}\big[\hat{L}(\theta_{\text{priv}})\big] - \hat{L}(\theta^*) = \Theta\!\left( \frac{\sqrt{d \ln(1/\delta)}}{n \varepsilon} \right).
$$

Esta cota explica dos fenómenos esenciales en sistemas reales. Primero, entrenar desde cero modelos de miles de millones de parámetros bajo privacidad estricta ($\varepsilon \le 2$) provoca degradaciones severas salvo que $n$ sea masivo o se reduzca la dimensión efectiva $d$ mediante ajuste fino eficiente en parámetros (como LoRA, reduciendo $d$ entre $100\times$ y $1000\times$). Segundo, DP-SGD ingenuo requiere calcular gradientes por muestra $g_i = \nabla_\theta \ell(\theta; z_i)$ antes del recorte, elevando la memoria de activaciones en $O(B)$ frente a la retropropagación estándar por minilotes, salvo que se apliquen técnicas de *ghost clipping* o *Book Keeping* (BK) que calculan las normas por muestra directamente desde activaciones y gradientes de salida con sobrecosto de memoria $O(1)$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Un sistema de IA confiable en producción separa la gobernanza en dos planos de software verificables: (1) un **motor de entrenamiento privado** que ejecuta recorte por muestra, calibración de ruido gaussiano y contabilidad RDP exacta, y (2) un **auditor posdespliegue de equidad y calibración** integrado en compuertas CI/CD para medir brechas entre grupos y verificar los residuos de la identidad de imposibilidad antes de promover modelos a producción.

```python
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class DPSGDConfig:
    clip_norm: float = 1.0          # C: cota L2 de recorte por muestra
    noise_multiplier: float = 1.1   # sigma: desviacion estandar = sigma * C
    learning_rate: float = 0.05
    batch_size: int = 256
    dataset_size: int = 50_000
    target_delta: float = 1e-5


class RDPAccountant:
    """Contador analitico de RDP usando cotas superiores para submuestreo gaussiano."""

    def __init__(self, orders: List[float] | None = None) -> None:
        self.orders = orders or [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 32.0, 64.0]
        self.rdp_totals = np.zeros(len(self.orders), dtype=np.float64)

    def step(self, q: float, sigma: float, steps: int = 1) -> None:
        """Acumula RDP bajo submuestreo de Poisson (cota valida para q <= 0.1)."""
        for idx, alpha in enumerate(self.orders):
            if q >= 1.0:
                per_step = alpha / (2.0 * sigma ** 2)
            else:
                # En auditorias de produccion, utilizar cuadratura numerica (Opacus / dp-accounting).
                term1 = (q ** 2) * alpha * (alpha - 1.0) / (2.0 * (sigma ** 2))
                per_step = min(alpha / (2.0 * sigma ** 2), term1 / (alpha - 1.0) * (1.0 + 2.0 * q))
            self.rdp_totals[idx] += steps * per_step

    def get_epsilon(self, delta: float) -> Tuple[float, float]:
        """Convierte el RDP acumulado a la garantia (epsilon, delta)-DP mas ajustada."""
        eps_candidates = [
            rdp + math.log(1.0 / delta) / (alpha - 1.0)
            for alpha, rdp in zip(self.orders, self.rdp_totals)
        ]
        best_idx = int(np.argmin(eps_candidates))
        return float(eps_candidates[best_idx]), float(self.orders[best_idx])


def dp_sgd_logistic_step(
    weights: np.ndarray,       # forma: (d,)
    bias: float,
    x_batch: np.ndarray,       # forma: (B, d)
    y_batch: np.ndarray,       # forma: (B,)
    cfg: DPSGDConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """Un paso de DP-SGD para regresion logistica binaria con recorte por muestra."""
    B, d = x_batch.shape
    logits = x_batch @ weights + bias                     # forma: (B,)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    errors = probs - y_batch                              # forma: (B,)

    # Gradientes por muestra: forma (B, d + 1)
    grad_w = errors[:, None] * x_batch                    # forma: (B, d)
    grad_b = errors[:, None]                              # forma: (B, 1)
    per_sample_grads = np.concatenate([grad_w, grad_b], axis=1)

    # Recorte L2 por muestra: g_bar_i = g_i / max(1, ||g_i||_2 / C)
    norms = np.linalg.norm(per_sample_grads, axis=1, keepdims=True)
    clip_factors = np.minimum(1.0, cfg.clip_norm / np.maximum(norms, 1e-12))
    clipped_grads = per_sample_grads * clip_factors
    clip_fraction = float(np.mean(norms.squeeze() > cfg.clip_norm))

    # Suma de gradientes recortados mas ruido gaussiano calibrado N(0, (sigma * C)^2 I)
    noisy_sum = clipped_grads.sum(axis=0) + rng.normal(
        loc=0.0, scale=cfg.noise_multiplier * cfg.clip_norm, size=(d + 1,)
    )
    mean_noisy_grad = noisy_sum / B

    new_weights = weights - cfg.learning_rate * mean_noisy_grad[:-1]
    new_bias = bias - cfg.learning_rate * float(mean_noisy_grad[-1])
    return new_weights, new_bias, clip_fraction


def audit_group_fairness(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Calcula Paridad Demografica, Equalized Odds, PPV, ECE y residuo de Chouldechova."""
    y_pred = (y_score >= threshold).astype(int)
    report: Dict[str, Dict[str, float]] = {}

    for g in sorted(np.unique(group).tolist()):
        mask = group == g
        yt, yp, ys = y_true[mask], y_pred[mask], y_score[mask]

        tp = float(np.sum((yt == 1) & (yp == 1)))
        fp = float(np.sum((yt == 0) & (yp == 1)))
        tn = float(np.sum((yt == 0) & (yp == 0)))
        fn = float(np.sum((yt == 1) & (yp == 0)))

        base_rate = float(np.mean(yt))
        pos_rate = float(np.mean(yp))
        fpr = fp / max(fp + tn, 1.0)
        fnr = fn / max(fn + tp, 1.0)
        ppv = tp / max(tp + fp, 1.0)

        # Error de Calibracion Esperado (ECE) por grupo
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            in_bin = (ys >= lo) & (ys < hi if hi < 1.0 else ys <= hi)
            if np.any(in_bin):
                ece += float(np.mean(in_bin)) * abs(float(np.mean(yt[in_bin])) - float(np.mean(ys[in_bin])))

        # Verifica la identidad de Chouldechova: FPR == (p/(1-p)) * ((1-PPV)/PPV) * (1-FNR)
        if 0.0 < base_rate < 1.0 and 0.0 < ppv < 1.0:
            implied_fpr = (base_rate / (1.0 - base_rate)) * ((1.0 - ppv) / ppv) * (1.0 - fnr)
            identity_residual = abs(fpr - implied_fpr)
        else:
            identity_residual = 0.0

        report[f"group_{g}"] = {
            "base_rate": base_rate,
            "selection_rate": pos_rate,
            "fpr": fpr,
            "fnr": fnr,
            "ppv": ppv,
            "ece": ece,
            "chouldechova_residual": identity_residual,
        }

    g0, g1 = report["group_0"], report["group_1"]
    report["disparities"] = {
        "demographic_parity_diff": abs(g0["selection_rate"] - g1["selection_rate"]),
        "equalized_odds_fpr_diff": abs(g0["fpr"] - g1["fpr"]),
        "equalized_odds_fnr_diff": abs(g0["fnr"] - g1["fnr"]),
        "ppv_diff": abs(g0["ppv"] - g1["ppv"]),
    }
    return report
```

En entornos productivos (como Opacus en PyTorch o JAX Privacy), esta arquitectura de auditoría se combina con **registros criptográficos de procedencia** (instantáneas de datos, normas de recorte, semillas aleatorias y presupuestos de privacidad), **Model Cards** (Mitchell et al., 2019) y **Datasheets for Datasets** (Gebru et al., 2021) para cumplir los Artículos 10–15 del Reglamento de IA de la UE para sistemas de alto riesgo.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Seleccionar un mecanismo de privacidad o mitigación de sesgo implica compromisos de ingeniería explícitos entre utilidad estadística, garantías formales, sobrecosto computacional y superficie residual de ataque.

| Mecanismo / Control de Gobernanza | Garantía Matemática Formal | Impacto Típico en Utilidad | Sobrecosto de Cómputo / Latencia | Vulnerabilidad Residual Principal |
| :--- | :--- | :--- | :--- | :--- |
| SGD Estándar + Limpieza Heurística | Ninguna (desidentificación heurística) | Línea base ($0\%$) | $1\times$ | Ataques de enlace, extracción literal, MIA |
| DP-SGD ($\varepsilon = 1.0, \delta = 10^{-5}$) | $(\varepsilon, \delta)$-DP de peor caso por registro | Moderado-alto (caída $3$–$15\%$ desde cero; $1$–$3\%$ con LoRA) | $1.5\times$–$3\times$ (*ghost clipping*) | Pérdida dispar de precisión en colas minoritarias |
| DP-SGD ($\varepsilon = 8.0, \delta = 10^{-5}$) | DP de peor caso débil; defensa empírica fuerte frente a MIA | Bajo ($<2\%$ con modelos preentrenados) | $1.5\times$–$3\times$ | Extracción dirigida de *canaries* a $\varepsilon$ alto |
| PATE (Ensamble Docente + Agregación Ruidosa) | $(\varepsilon, \delta)$-DP sobre etiquetas del estudiante | Bajo-moderado si existe corpus público sin etiquetar | Alto ($K$ modelos docentes) | Requiere datos públicos sin etiquetar del dominio |
| Federated Averaging + Agregación Segura | Oculta actualizaciones individuales al servidor | Similar a SGD centralizado en IID; cae en no-IID | Alto tráfico de red + MPC | Fuga por gradientes agregados sin DP a nivel usuario |
| Optimización de Umbrales Posprocesamiento (Hardt et al.) | *Equalized Odds* exacto en validación | Caída $1$–$5\%$ en precisión; rompe calibración grupal | Insignificante ($O(N \log N)$ una vez) | El cambio de distribución rompe umbrales; requiere $A$ en inferencia |
| Pila de Cumplimiento de Alto Riesgo (UE AI Act) | Responsabilidad procedimental y legal (Art. 9–15) | Indirecto (restringe modelos opacos o descalibrados) | Alto costo organizacional y auditoría | Teatro de cumplimiento si las métricas ignoran deriva en producción |

> **Modo de fallo:** **Impacto Dispar de la Privacidad Diferencial (Bagdasaryan et al., 2019).** Dado que los subgrupos minoritarios y las clases de cola aparecen con menor frecuencia en los minilotes, sus gradientes apuntan en direcciones distintas y presentan normas mayores que las de la mayoría. El recorte uniforme por muestra a norma $C$ trunca desproporcionadamente las actualizaciones de minorías, mientras el ruido gaussiano isotrópico ahoga su señal agregada más débil. Así, aplicar DP-SGD puede ampliar la brecha de precisión entre grupos mayoritarios y minoritarios incluso mientras protege formalmente la privacidad individual.

> **Modo de fallo:** **Equidad por Desconocimiento (*Fairness Through Unawareness*) y Redlining por Variables Proxy.** Eliminar el atributo protegido $A$ del vector $X$ ofrece garantía nula de equidad. En conjuntos socioeconómicos de alta dimensión, códigos postales, patrones de navegación y metadatos de dispositivos reconstruyen $A$ con elevada información mutua $I(X; A) \approx H(A)$. Peor aún, prohibir la recolección de $A$ impide auditar el impacto dispar o medir $\Delta\mathrm{FPR}$ y $\Delta\mathrm{FNR}$ en producción.

> **Modo de fallo:** **Sesgo de Etiqueta y Distorsión de Medición.** Todas las definiciones estadísticas de equidad asumen que la etiqueta observada $Y$ coincide con la verdad subyacente. En la práctica, las etiquetas sustitutas (como historiales de arresto en lugar de reincidencia real, o gasto sanitario en lugar de gravedad fisiológica, documentado por Obermeyer et al., 2019) codifican sesgos sistémicos. Optimizar cualquier clasificador —incluso uno que satisfaga *Equalized Odds* respecto al sustituto sesgado $\tilde{Y}$— perpetúa sistemáticamente el daño de asignación.

### Fronteras Abiertas de Investigación

1. **Desaprendizaje Automático Certificado (*Certified Machine Unlearning*):** Cumplir el Artículo 17 del RGPD ("Derecho de Supresión") sin reentrenar desde cero exige algoritmos cuya distribución de parámetros tras borrar $S \subset D$ sea $(\varepsilon, \delta)$-indistinguible del reentrenamiento sobre $D \setminus S$. Para redes profundas no convexas y LLMs, el desaprendizaje exacto sigue abierto y los métodos heurísticos de ascenso de gradiente sufren olvido catastrófico o recuperación bajo *prompts* adversarios.
2. **Computación Confidencial y Gobernanza Verificable:** Combinar Entornos de Ejecución Confiables (TEE) con pruebas de conocimiento cero para entrenamiento o inferencia (zkML) busca permitir a reguladores verificar que un modelo desplegado realmente cumplió las cotas declaradas de DP-SGD y auditorías de sesgo sin exponer los pesos propietarios.
3. **Umbrales de Cómputo frente a Umbrales de Capacidad en GPAI:** El disparador de $10^{25}$ FLOPs del Reglamento de IA de la UE es un proxy estático. Las ganancias de eficiencia algorítmica y el escalamiento de cómputo en tiempo de inferencia implican que la regulación futura deberá migrar hacia evaluaciones empíricas de capacidades peligrosas mediante *red-teaming* estandarizado.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Cuantificación de la Brecha de Imposibilidad de Chouldechova
Considere un clasificador de riesgo clínico o crediticio desplegado sobre dos poblaciones demográficas con tasas base reales $p_0 = 0.20$ y $p_1 = 0.40$. Suponga que el equipo de ingeniería impone Paridad Predictiva estricta tal que $\mathrm{PPV}_0 = \mathrm{PPV}_1 = 0.60$, e impone también Igualdad de Oportunidades (igual Tasa de Verdaderos Positivos, y por ende igual Tasa de Falsos Negativos) en $\mathrm{FNR}_0 = \mathrm{FNR}_1 = 0.25$.
1. Utilizando la identidad de Chouldechova, calcule las Tasas de Falsos Positivos exactas $\mathrm{FPR}_0$ y $\mathrm{FPR}_1$ forzadas por estas restricciones.
2. ¿Cuál es la razón resultante $\mathrm{FPR}_1 / \mathrm{FPR}_0$ y por qué ninguna ingeniería de características ni arquitectura neuronal puede eliminar esta discrepancia sin relajar la igualdad de PPV o de FNR (salvo clasificación perfecta)?
:::solution
1. Recordemos la identidad exacta de Chouldechova para el grupo $a \in \{0, 1\}$:
$$
\mathrm{FPR}_a = \frac{p_a}{1 - p_a} \cdot \frac{1 - \mathrm{PPV}_a}{\mathrm{PPV}_a} \cdot (1 - \mathrm{FNR}_a).
$$
Primero calculamos el factor común a ambos grupos:
$$
\frac{1 - \mathrm{PPV}}{\mathrm{PPV}} \cdot (1 - \mathrm{FNR}) = \frac{1 - 0.60}{0.60} \cdot (1 - 0.25) = \frac{0.40}{0.60} \cdot 0.75 = \frac{2}{3} \cdot \frac{3}{4} = 0.50.
$$
Ahora multiplicamos por las *odds* de la tasa base de cada grupo $\frac{p_a}{1 - p_a}$:
- Para el grupo $0$ ($p_0 = 0.20$):
$$
\mathrm{FPR}_0 = \frac{0.20}{0.80} \cdot 0.50 = 0.25 \cdot 0.50 = 0.125 \quad (12.5\%).
$$
- Para el grupo $1$ ($p_1 = 0.40$):
$$
\mathrm{FPR}_1 = \frac{0.40}{0.60} \cdot 0.50 = \frac{2}{3} \cdot 0.50 \approx 0.3333 \quad (33.33\%).
$$
2. La razón entre tasas de falsos positivos es:
$$
\frac{\mathrm{FPR}_1}{\mathrm{FPR}_0} = \frac{0.3333}{0.125} = \frac{2/3}{1/4} = \frac{8}{3} \approx 2.667.
$$
El grupo $1$ sufre una tasa de falsos positivos $2.67\times$ superior únicamente como consecuencia algebraica de sus *odds* previas más elevadas ($2/3$ frente a $1/4$). Como la identidad se deduce exclusivamente de la regla de Bayes sobre la matriz de confusión $2 \times 2$, ninguna arquitectura o regularización puede eludirla salvo que (a) $\mathrm{PPV}_0 = \mathrm{PPV}_1 = 1$ y $\mathrm{FNR}_0 = \mathrm{FNR}_1 = 0$ (predicción sin error, dando $\mathrm{FPR}_0 = \mathrm{FPR}_1 = 0$), o (b) se relaje explícitamente uno de los criterios según prioridades normativas del dominio.
:::

:::exercise Calibración del Mecanismo Gaussiano y Cota de Inferencia de Membresía
Un equipo de analítica desea publicar un vector promedio ruidoso $f(D) = \frac{1}{n}\sum_{i=1}^n x_i \in \mathbb{R}^d$ sobre $n = 10{,}000$ registros de usuarios donde cada registro está recortado a $\|x_i\|_2 \le 2.0$.
1. Calcule la sensibilidad global exacta $\Delta_2 f$ especificando la definición de adyacencia de conjuntos vecinos utilizada.
2. Determine la desviación estándar mínima del ruido gaussiano $\sigma_{\text{abs}}$ necesaria para garantizar $(\varepsilon = 0.5, \delta = 10^{-5})$-DP.
3. Calcule la cota superior correspondiente sobre la ventaja Bayesiana óptima del Ataque de Inferencia de Membresía $\mathrm{Adv}_{\mathrm{MIA}}$.
:::solution
1. Bajo **adyacencia por reemplazo** ($D$ y $D'$ tienen igual tamaño $n$ y difieren en un registro $x_k$ frente a $x'_k$), el cambio máximo en norma $\ell_2$ ocurre cuando $x_k = -x'_k$ en la frontera $\|x_k\|_2 = \|x'_k\|_2 = 2.0$:
$$
\Delta_2 f = \sup_{D \sim D'} \left\| \frac{1}{n}(x_k - x'_k) \right\|_2 = \frac{2 \cdot 2.0}{10{,}000} = 4.0 \times 10^{-4}.
$$
(Bajo **adyacencia por inserción/eliminación** con denominador fijo $n$, se obtiene $\Delta_2 f = 2.0 / 10{,}000 = 2.0 \times 10^{-4}$.)
2. Aplicando la fórmula de calibración gaussiana para $\varepsilon \in (0, 1)$:
$$
\sigma_{\text{abs}} \ge \frac{\Delta_2 f \sqrt{2 \ln(1.25 / \delta)}}{\varepsilon}.
$$
Calculamos $\ln(1.25 / 10^{-5}) = \ln(1.25 \times 10^5) \approx 11.7361$, por lo cual:
$$
\sqrt{2 \times 11.7361} = \sqrt{23.4721} \approx 4.8448.
$$
Para adyacencia por reemplazo ($\Delta_2 f = 4.0 \times 10^{-4}$) y $\varepsilon = 0.5$:
$$
\sigma_{\text{abs}} \ge \frac{4.0 \times 10^{-4} \times 4.8448}{0.5} \approx 3.876 \times 10^{-3}.
$$
3. Aplicando la cota de ventaja MIA:
$$
\mathrm{Adv}_{\mathrm{MIA}} \le \frac{e^{0.5} - 1 + 2 \times 10^{-5}}{e^{0.5} + 1} \approx \frac{1.64872 - 1 + 0.00002}{1.64872 + 1} \approx \frac{0.64874}{2.64872} \approx 0.2449.
$$
En consecuencia, ningún adversario que intente inferir si un registro individual contribuyó al promedio publicado puede superar una ventaja de $24.5\%$ sobre el azar (precisión balanceada máxima $\le 62.25\%$).
:::

:::exercise Dimensionalidad Paramétrica y Escalamiento de DP-SGD en Modelos Fundacionales
Empleando el escalamiento minimax de exceso de riesgo empírico de Bassily-Smith-Thakurta $\Theta\!\left(\frac{\sqrt{d \ln(1/\delta)}}{n \varepsilon}\right)$, explique cuantitativamente por qué ajustar un LLM de $7\text{B}$ parámetros mediante adaptadores LoRA con $d_{\text{LoRA}} = 1.6 \times 10^7$ parámetros entrenables bajo DP-SGD logra una precisión drásticamente superior a $(\varepsilon, \delta, n)$ fijos frente al ajuste completo de todos los parámetros, y calcule el factor teórico de reducción de la razón ruido-señal.
:::solution
En DP-SGD, el ruido gaussiano isotrópico $\mathcal{N}(0, \sigma^2 C^2 I_d)$ se inyecta de manera independiente en cada coordenada entrenable. La norma $\ell_2$ cuadrática esperada del vector de ruido escala linealmente con el número de parámetros entrenables $d$:
$$
\mathbb{E}\big[\|\eta\|_2^2\big] = d\,\sigma^2 C^2 \implies \sqrt{\mathbb{E}\big[\|\eta\|_2^2\big]} = \sigma C \sqrt{d}.
$$
Mientras tanto, la norma del gradiente de señal útil está acotada como máximo por $C$ con independencia de $d$. Bajo ajuste completo, $d_{\text{full}} = 7 \times 10^9$; bajo ajuste con LoRA, $d_{\text{LoRA}} = 1.6 \times 10^7$. Como el exceso de riesgo escala con $\sqrt{d}$ para $(n, \varepsilon, \delta)$ fijos, congelar el modelo base preentrenado (que depende únicamente de datos públicos y por tanto no consume presupuesto de privacidad sobre el conjunto privado) reduce el factor de exceso de riesgo en:
$$
\sqrt{\frac{d_{\text{full}}}{d_{\text{LoRA}}}} = \sqrt{\frac{7 \times 10^9}{1.6 \times 10^7}} = \sqrt{437.5} \approx 20.92\times.
$$
Lograr un exceso de riesgo equivalente con DP-SGD sobre todos los parámetros requeriría recopilar $20.9\times$ más registros privados $n$ o relajar el presupuesto $\varepsilon$ por un factor de $20.9\times$, destruyendo la garantía práctica de privacidad.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Dwork, C., McSherry, F., Nissim, K., & Smith, A. (2006).** *Calibrating Noise to Sensitivity in Private Data Analysis.* Proceedings of the Third Theory of Cryptography Conference (TCC 2006), Lecture Notes in Computer Science, Vol. 3876, pp. 265–284.
   Introduce la definición matemática de Privacidad Diferencial y el mecanismo de Laplace calibrado a la sensibilidad global de una consulta. Sienta el fundamento formal que permite cuantificar rigurosamente la fuga de información individual ante cualquier adversario con conocimiento auxiliar.

2. **Hardt, M., Price, E., & Srebro, N. (2016).** *Equality of Opportunity in Supervised Learning.* Advances in Neural Information Processing Systems (NeurIPS 2016), Vol. 29, pp. 3315–3323.
   Formaliza las definiciones de igualdad de oportunidades y probabilidades igualadas (*equalized odds*) como criterios de equidad supervisada, junto con algoritmos de posprocesamiento óptimos. Es referencia central para trasladar exigencias normativas de no discriminación a restricciones verificables sobre tasas de error.

3. **Chouldechova, A. (2017).** *Fair Prediction with Disparate Impact: A Study of Bias in Recidivism Prediction Instruments.* Big Data, 5(2), 153–163.
   Demuestra algebraicamente que cuando las tasas base difieren entre grupos demográficos, un evaluador de riesgo bien calibrado no puede igualar simultáneamente las tasas de falsos positivos y falsos negativos. Explica con claridad matemática el debate central sobre equidad en decisiones algorítmicas de alto impacto.

4. **Kleinberg, J., Mullainathan, S., & Raghavan, M. (2017).** *Inherent Trade-Offs in the Fair Determination of Risk Scores.* Proceedings of the 8th Innovations in Theoretical Computer Science Conference (ITCS 2017), LIPIcs Vol. 67, pp. 43:1–43:23.
   Prueba el teorema general de imposibilidad que muestra que calibración intragrupo, balance para la clase positiva y balance para la clase negativa son mutuamente incompatibles salvo en casos triviales. Lectura obligatoria para comprender por qué toda métrica de equidad conlleva una elección normativa explícita.

### Arquitecturas Modernas, Estudios Empíricos y Sistemas

5. **Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016).** *Deep Learning with Differential Privacy.* Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS 2016), pp. 308–318. [arXiv:1607.00133](https://arxiv.org/abs/1607.00133).
   Presenta el algoritmo DP-SGD (recorte de gradiente por ejemplo más ruido gaussiano) y el contador de momentos (*moments accountant*) para entrenar redes neuronales profundas con garantías formales de privacidad. Habilita el entrenamiento privado a gran escala controlando con precisión el presupuesto acumulado $(\varepsilon, \delta)$.

6. **Mironov, I. (2017).** *Rényi Differential Privacy.* Proceedings of the 30th IEEE Computer Security Foundations Symposium (CSF 2017), pp. 263–275.
   Formula la Privacidad Diferencial de Rényi (RDP), ofreciendo cotas de composición mucho más ajustadas y analíticamente tratables que la composición avanzada clásica para mecanismos gaussianos reiterados. Constituye el motor contable estándar de librerías modernas de entrenamiento privado como Opacus y TensorFlow Privacy.

7. **Buolamwini, J., & Gebru, T. (2018).** *Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification.* Proceedings of the 1st Conference on Fairness, Accountability and Transparency (FAT* 2018), PMLR 81, pp. 77–91.
   Realiza una auditoría interseccional pionera sobre clasificadores comerciales de análisis facial, revelando brechas de error superiores a treinta puntos porcentuales entre grupos demográficos. Demuestra por qué las métricas agregadas de exactitud ocultan fallos sistémicos que solo emergen bajo evaluación desagregada.

8. **Bagdasaryan, E., Poursaeed, O., & Shmatikov, V. (2019).** *Differential Privacy Has Disparate Impact on Model Accuracy.* Advances in Neural Information Processing Systems (NeurIPS 2019), Vol. 32.
   Evidencia que el recorte de gradientes y la inyección de ruido de DP-SGD degradan de forma desproporcionada la precisión sobre subgrupos subrepresentados y clases de cola larga. Ilustra una tensión crítica del mundo real entre la privacidad formal y la equidad algorítmica.

9. **Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019).** *Dissecting Racial Bias in an Algorithm Used to Manage the Health of Populations.* Science, 366(6464), 447–453.
   Audita un algoritmo clínico desplegado a escala nacional y descubre que emplear el gasto sanitario histórico como variable sustituta (*proxy*) de necesidad médica introdujo un sesgo racial severo. Constituye el caso empírico más instructivo sobre cómo la elección de la etiqueta objetivo determina la equidad real de un sistema.

### Libros de Texto, Revisiones y Estándares Técnicos

10. **Dwork, C., & Roth, A. (2014).** *The Algorithmic Foundations of Differential Privacy.* Foundations and Trends in Theoretical Computer Science, 9(3–4), 211–407.
    La monografía matemática definitiva sobre privacidad diferencial, abarcando mecanismos de Laplace y gaussianos, teoremas de composición, posprocesamiento y cotas de utilidad. Es la referencia indispensable para dominar las demostraciones detrás de las garantías formales de privacidad.

11. **Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019).** *Model Cards for Model Reporting.* Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT* 2019), pp. 220–229.
    Establece el estándar práctico de tarjetas de modelo (*Model Cards*) para documentar usos previstos, evaluaciones desagregadas por subgrupo, límites operativos y riesgos éticos antes del despliegue. Ha sido adoptado globalmente por laboratorios, plataformas abiertas y reguladores.

12. **Barocas, S., Hardt, M., & Narayanan, A. (2023).** *Fairness and Machine Learning: Limitations and Opportunities.* MIT Press.
    Tratado integral de nivel posgrado que unifica criterios estadísticos de equidad, causalidad, procesos de recolección de datos y marcos jurídicos antidiscriminación. Imprescindible para ir más allá de fórmulas aisladas y abordar sistemas sociotécnicos completos.

13. **National Institute of Standards and Technology (NIST). (2023).** *Artificial Intelligence Risk Management Framework (AI RMF 1.0, NIST AI 100-1).* U.S. Department of Commerce.
    Define el estándar técnico operativo más influyente para gestionar riesgos de IA mediante cuatro funciones continuas (*Govern, Map, Measure, Manage*). Proporciona una arquitectura práctica para auditar confiabilidad, privacidad, transparencia y resiliencia durante todo el ciclo de vida del sistema.

14. **Parlamento Europeo y Consejo de la Unión Europea (2024).** *Reglamento (UE) 2024/1689 por el que se establecen normas armonizadas en materia de inteligencia artificial (Reglamento de Inteligencia Artificial).* Diario Oficial de la Unión Europea, DO L, 2024/1689.
    Primera legislación integral y vinculante sobre inteligencia artificial a escala continental, estructurada por niveles de riesgo con obligaciones específicas para sistemas de alto riesgo y modelos de uso general (GPAI). Es la referencia jurídica primaria para ingeniería de cumplimiento normativo global.

