# Machine Learning: Cómo Aprenden las Máquinas a Partir de Ejemplos

Imagina intentar escribir una lista estricta de reglas para distinguir cualquier foto de un perro de cualquier foto de un gato: sin importar cuántas reglas redactes, un cachorro muy peludo o un ángulo raro de cámara las romperá todas. El Aprendizaje Automático (*Machine Learning*, ML) le da la vuelta al problema: en lugar de programar instrucciones rígidas paso a paso, le mostramos a la computadora miles de ejemplos y dejamos que descubra los patrones por sí sola. Partiendo de una intuición cotidiana y avanzando de forma gradual hacia el rigor de posgrado, este módulo construye las bases matemáticas y algorítmicas de cómo las máquinas aprenden a partir de datos finitos. Formalmente, un algoritmo de ML selecciona una hipótesis dentro de una clase estructurada de funciones minimizando una pérdida empírica regularizada sobre una muestra extraída de una distribución de probabilidad desconocida, articulado sobre tres pilares interdependientes: la **teoría estadística del aprendizaje** (que caracteriza cuándo el desempeño en muestras finitas garantiza generalización fuera de muestra), la **optimización numérica** (que resuelve problemas de minimización de riesgo convexos y no convexos en alta dimensión de manera estable y eficiente) y el **diseño del sesgo inductivo** (que alinea la geometría de hipótesis, la regularización y las representaciones con la estructura causal del proceso generador de datos).

> **Idea clave:** Ajustar los datos de entrenamiento es trivial si se dispone de suficiente capacidad; el reto científico central del machine learning es la **generalización**: controlar la brecha entre el riesgo empírico sobre la muestra de entrenamiento y el riesgo poblacional en datos nuevos sin destruir la capacidad de capturar la señal real subyacente.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Imagina que vas a un mercado local un domingo y quieres elegir un aguacate en su punto perfecto. Si alguien te entrega una regla rígida de manual —"compra solo frutos verde oscuro que pesen entre 170 y 210 gramos"—, esa lista fallará en cuanto aparezca otra variedad, una temporada distinta o un lote más pequeño. Ahora imagina una estrategia mucho mejor: haces las compras junto a un vendedor con experiencia durante varias semanas. Cada vez que pruebas con suavidad la firmeza del aguacate, miras el color bajo el tallo y luego lo abres en casa, tu mente ajusta silenciosamente qué se siente "en su punto". Después de cincuenta intentos, puedes acercarte a una canasta completamente nueva de aguacates que jamás tocaste y elegir uno perfecto al primer intento.

Eso es el **Aprendizaje Automático** en una sola idea: en lugar de darle a una computadora una lista congelada de reglas escritas por humanos, le damos muchos ejemplos y dejamos que afine su propio criterio mediante la experiencia. En la programación tradicional, un humano escribe las reglas y la máquina las aplica a los datos para obtener respuestas. En el aprendizaje automático invertimos el orden: le entregamos datos junto con respuestas reales, y la máquina descubre las reglas por cuenta propia.

### Cómo Funciona en 3 Pasos Simples

1. **Reunir ejemplos reales con sus resultados:** Comenzamos con una colección de casos pasados y lo que ocurrió de verdad —como miles de apartamentos alquilados con su tamaño, barrio y precio mensual, o miles de correos marcados como "basura" o "seguro".
2. **Adivinar, medir el error y corregir:** La computadora observa cada ejemplo, hace una predicción, compara su intento con el resultado verdadero y ajusta ligeramente sus hábitos internos para equivocarse menos la próxima vez. Repetir este ciclo miles de veces transforma conjeturas torpes en un instinto afinado.
3. **Responder bien ante casos nuevos:** Recordar ejemplos pasados es fácil: cualquier cuaderno puede memorizar. La prueba real llega cuando aparece un caso completamente nuevo. Un sistema bien entrenado usa los patrones generales que descubrió —y no coincidencias pasajeras— para acertar en datos nunca vistos.

### Ejemplo de la Vida Real

Piensa en el filtro de correo basura (*spam*) que protege tu bandeja de entrada. Hace años, los programadores escribían reglas manuales como "bloquea cualquier mensaje que contenga la palabra lotería". Los estafadores simplemente escribían "l0tería" con un cero y pasaban sin problema. Un filtro de aprendizaje automático funciona más bien como un lector experimentado: estudia millones de mensajes que personas reales marcaron como basura o conservaron como correo legítimo. Sin que nadie escriba reglas fijas, detecta combinaciones sutiles de pistas —remitentes sospechosos, frases con falsa urgencia, enlaces extraños y formatos inusuales— y se adapta automáticamente cada vez que surgen engaños nuevos. Exactamente la misma lógica impulsa las alertas de fraude bancario, las recomendaciones de películas y los pronósticos del clima.

### Lo Que Acabas de Aprender

- **Los ejemplos reemplazan los manuales rígidos:** El aprendizaje automático permite que las computadoras descubran patrones útiles directamente de datos pasados en vez de depender de listas frágiles escritas a mano.
- **El aprendizaje nace de corregir errores:** Un modelo mejora haciendo predicciones, comprobando cuánto se equivocó y ajustando poco a poco sus criterios para acercarse cada vez más.
- **Memorizar no es aprender:** El objetivo verdadero es la **generalización**: desempeñarse con acierto en situaciones nuevas que el sistema nunca había visto antes.

:::quickcheck Memorizar frente a Aprender de Verdad
Supón que un estudiante se prepara para el examen de conducir memorizando exactamente las respuestas de veinte tarjetas de práctica ("la pregunta 4 es la B"), sin entender qué significan las señales de tránsito. El día del examen aparecen fotos de calles nuevas y preguntas redactadas de otra forma, y el estudiante reprueba. ¿Qué lección central del aprendizaje automático ilustra esta situación?
:::answer
El estudiante sufrió **sobreajuste** con el material de práctica: memorizó detalles superficiales de los ejemplos de entrenamiento en lugar de comprender las reglas reales de conducción. En aprendizaje automático, un modelo que solo memoriza los datos de entrenamiento fracasa en el mundo real; aprender de verdad significa capturar patrones generales que sigan funcionando ante ejemplos completamente nuevos.
:::

---

## 1. Contexto Histórico y Formulación del Problema

El linaje conceptual del aprendizaje automático estadístico comienza con el programa de damas automejorado de Arthur Samuel (1959), que popularizó el término *machine learning*, y con el Perceptrón de Frank Rosenblatt (1958), acompañado por el teorema de convergencia en pasos finitos de Novikoff para datos linealmente separables. Durante las décadas de 1970 y 1980, la disciplina maduró desde el reconocimiento empírico de patrones hacia una teoría matemática rigurosa mediante dos marcos fundacionales: la **teoría estadística del aprendizaje de Vapnik–Chervonenkis (VC)** (1971, 1998), que acotó la convergencia uniforme de medias empíricas sobre clases infinitas de funciones, y el modelo de aprendizaje **Probablemente Aproximadamente Correcto (PAC)** de Leslie Valiant (1984), que unificó la complejidad muestral estadística con la tratabilidad computacional en tiempo polinómico.

En los años noventa y dos mil, estos fundamentos teóricos cristalizaron en algoritmos decisivos: Cortes y Vapnik (1995) introdujeron las **Máquinas de Vectores de Soporte (SVM)** de margen máximo junto con los Espacios de Hilbert con Núcleo Reproductor (RKHS); Tibshirani (1996) formalizó la recuperación dispersa penalizada por $\ell_1$ (**Lasso**); Breiman (2001) demostró cotas de reducción de varianza para los **Bosques Aleatorios (*Random Forests*)**; y Friedman (2001) formuló los **Árboles Potenciados por Gradiente (GBDT)** como descenso de gradiente en espacio de funciones. En la última década, los hallazgos empíricos en regímenes sobreparametrizados —especialmente el fenómeno de **doble descenso (*double descent*)** (Belkin et al., 2019)— han impulsado la extensión de las cotas clásicas de convergencia uniforme para incorporar la regularización algorítmica implícita y el sobreajuste benigno.

### Formulación Formal del Problema

Sea $\mathcal{X} \subseteq \mathbb{R}^d$ un espacio de entradas, $\mathcal{Y}$ un espacio de salidas (p. ej., $\mathbb{R}$ en regresión o $\{1, \dots, C\}$ en clasificación multiclase) y $\mathcal{D}$ una distribución conjunta desconocida sobre $\mathcal{X} \times \mathcal{Y}$. Dada una muestra finita de entrenamiento $S = \{(x_i, y_i)\}_{i=1}^N \overset{\text{i.i.d.}}{\sim} \mathcal{D}^N$, una clase de hipótesis $\mathcal{H} \subseteq \mathcal{Y}^{\mathcal{X}}$ y una función de pérdida no negativa $\ell: \mathcal{Y} \times \mathcal{Y} \to \mathbb{R}_{\ge 0}$, buscamos una hipótesis $\hat{h}_S \in \mathcal{H}$ que minimice el **riesgo poblacional verdadero**:

$$
R(h) = \mathbb{E}_{(x, y) \sim \mathcal{D}}\big[\ell(h(x), y)\big]
$$

Como $\mathcal{D}$ es desconocida, los algoritmos minimizan en su lugar el **riesgo empírico** $\hat{R}_S(h) = \frac{1}{N}\sum_{i=1}^N \ell(h(x_i), y_i)$ más una penalización de complejidad $\lambda \Omega(h)$. Sea $h^* = \arg\min_{h \in \mathcal{Y}^\mathcal{X}} R(h)$ el predictor óptimo de Bayes y $h_{\mathcal{H}}^* = \arg\min_{h \in \mathcal{H}} R(h)$ el mejor predictor dentro de $\mathcal{H}$. El exceso total de riesgo de una hipótesis aprendida $\hat{h}_S$ se descompone exactamente en tres fuentes de error:

$$
R(\hat{h}_S) - R(h^*) = \underbrace{\big[R(h_{\mathcal{H}}^*) - R(h^*)\big]}_{\text{Error de aproximación}} + \underbrace{\big[R(\hat{h}_{\text{ERM}}) - R(h_{\mathcal{H}}^*)\big]}_{\text{Error de estimación}} + \underbrace{\big[R(\hat{h}_S) - R(\hat{h}_{\text{ERM}})\big]}_{\text{Error de optimización}}
$$

Cada decisión de modelado en ML negocia compromisos entre estos tres términos: ampliar $\mathcal{H}$ reduce el error de aproximación pero incrementa el error de estimación, mientras que la parada temprana (*early stopping*) o la optimización estocástica intercambian error de optimización por regularización implícita.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $X$ | $\mathbb{R}^{N \times d}$ | Matriz de diseño con $N$ ejemplos y $d$ características |
| $y$ | $\mathbb{R}^N$ o $\{0, \dots, C-1\}^N$ | Vector objetivo de respuestas continuas o etiquetas de clase |
| $w$ | $\mathbb{R}^d$ | Vector de parámetros (pesos) de un modelo lineal |
| $\mathcal{H}$ | $\subseteq \mathcal{Y}^{\mathcal{X}}$ | Espacio de hipótesis de predictores candidatos |
| $R(h), \hat{R}_S(h)$ | $\mathbb{R}_{\ge 0}$ | Riesgo poblacional bajo $\mathcal{D}$ y riesgo empírico sobre la muestra $S$ |
| $\Omega(w), \lambda$ | $\mathbb{R}_{\ge 0}$ | Funcional de penalización regularizadora e intensidad de regularización |
| $d_{\text{VC}}(\mathcal{H})$ | $\mathbb{Z}_{\ge 0} \cup \{\infty\}$ | Dimensión de Vapnik–Chervonenkis de la clase binaria $\mathcal{H}$ |
| $U \Sigma V^\top$ | $\mathbb{R}^{N \times r} \times \mathbb{R}^{r \times r} \times \mathbb{R}^{r \times d}$ | Descomposición en Valores Singulares (SVD) reducida de $X$ |
| $\kappa(X)$ | $[1, \infty)$ | Número de condición espectral $\sigma_{\max}(X) / \sigma_{\min}(X)$ |
| $K(x, x')$ | $\mathcal{X} \times \mathcal{X} \to \mathbb{R}$ | Función núcleo (*kernel*) semidefinida positiva de Mercer que induce un RKHS |

### 2.1 Descomposición Sesgo–Varianza–Ruido

Considere un problema de regresión donde $y = f^*(x) + \epsilon$ con ruido irreducible de media nula $\mathbb{E}[\epsilon \mid x] = 0$ y varianza $\text{Var}(\epsilon \mid x) = \sigma_\epsilon^2$. Sea $\hat{f}_S$ un estimador entrenado sobre una muestra aleatoria $S \sim \mathcal{D}^N$, y sea $\bar{f}(x) = \mathbb{E}_S[\hat{f}_S(x)]$ su predicción esperada a través de realizaciones de $S$. Para cualquier punto de prueba fijo $x$, el error cuadrático esperado se descompone exactamente:

$$
\begin{aligned}
\mathbb{E}_{S, \epsilon}\big[(y - \hat{f}_S(x))^2\big] &= \mathbb{E}_{S, \epsilon}\big[(f^*(x) + \epsilon - \hat{f}_S(x))^2\big] \\
&= \mathbb{E}_\epsilon[\epsilon^2] + \mathbb{E}_S\big[(f^*(x) - \hat{f}_S(x))^2\big] \\
&= \sigma_\epsilon^2 + \mathbb{E}_S\big[(f^*(x) - \bar{f}(x) + \bar{f}(x) - \hat{f}_S(x))^2\big] \\
&= \underbrace{\sigma_\epsilon^2}_{\text{Ruido irreducible}} + \underbrace{\big(f^*(x) - \bar{f}(x)\big)^2}_{\text{Sesgo}^2(\hat{f}(x))} + \underbrace{\mathbb{E}_S\big[(\hat{f}_S(x) - \bar{f}(x))^2\big]}_{\text{Var}(\hat{f}(x))}
\end{aligned}
$$

El término cruzado $2(f^*(x) - \bar{f}(x))\mathbb{E}_S[\bar{f}(x) - \hat{f}_S(x)]$ se anula idénticamente por definición de $\bar{f}(x)$, y $\epsilon$ es independiente de $S$ con esperanza cero.

### 2.2 ERM Regularizado, Contracción Espectral y Equivalencia MAP

> **Definición:** **Minimización del Riesgo Estructural (Tikhonov / Ridge y Lasso).** La minimización de la pérdida cuadrática con regularización $\ell_2$ (Ridge) o $\ell_1$ (Lasso) resuelve:
> $$
> \hat{w}_{\text{ridge}} = \arg\min_{w \in \mathbb{R}^d} \frac{1}{2} \|X w - y\|_2^2 + \frac{\lambda}{2} \|w\|_2^2, \qquad \hat{w}_{\text{lasso}} = \arg\min_{w \in \mathbb{R}^d} \frac{1}{2} \|X w - y\|_2^2 + \lambda \|w\|_1
> $$

Igualar a cero el gradiente del objetivo estrictamente convexo de Ridge produce las ecuaciones normales $(X^\top X + \lambda I_d) w = X^\top y$. Sustituyendo la SVD reducida $X = U \Sigma V^\top$ (con valores singulares $\sigma_1 \ge \dots \ge \sigma_r > 0$, $U^\top U = I_r$, $V^\top V = I_r$), obtenemos la acción espectral exacta de la regresión Ridge:

$$
\hat{w}_{\text{ridge}} = V (\Sigma^2 + \lambda I_r)^{-1} \Sigma U^\top y = \sum_{j=1}^{r} \frac{\sigma_j}{\sigma_j^2 + \lambda} (u_j^\top y)\, v_j
$$

Las predicciones ajustadas $\hat{y} = X \hat{w}_{\text{ridge}} = \sum_{j=1}^r \frac{\sigma_j^2}{\sigma_j^2 + \lambda} (u_j^\top y)\, u_j$ contraen agresivamente hacia cero las direcciones de baja varianza ($\sigma_j^2 \ll \lambda$) mientras preservan casi intactas las direcciones de alta señal ($\sigma_j^2 \gg \lambda$). La traza de la matriz suavizadora $H_\lambda = X(X^\top X + \lambda I_d)^{-1} X^\top$ define los **grados de libertad efectivos**:

$$
\text{df}(\lambda) = \text{tr}(H_\lambda) = \sum_{j=1}^{r} \frac{\sigma_j^2}{\sigma_j^2 + \lambda} \in (0, r]
$$

Desde el punto de vista bayesiano, asumiendo una verosimilitud gaussiana $y \mid X, w \sim \mathcal{N}(Xw, \sigma^2 I_N)$ y un prior gaussiano isotrópico $w \sim \mathcal{N}(0, \tau^2 I_d)$, maximizar el log-posterior $\log p(w \mid X, y) \propto -\frac{1}{2\sigma^2}\|Xw - y\|_2^2 - \frac{1}{2\tau^2}\|w\|_2^2$ es matemáticamente idéntico a Ridge con $\lambda = \sigma^2 / \tau^2$. Sustituir el prior gaussiano por un prior de Laplace factorizado $p(w_j) = \frac{1}{2b}\exp(-|w_j|/b)$ produce Lasso con $\lambda = \sigma^2 / b$, cuya geometría $\ell_1$ induce dispersión exacta ($\hat{w}_j = 0$).

### 2.3 Cotas de Generalización y el Teorema del Representador

> **Teorema:** **Cota Uniforme de Generalización VC (Vapnik y Chervonenkis, 1971).** Sea $\mathcal{H}$ una clase binaria con dimensión VC finita $d_{\text{VC}} = d_{\text{VC}}(\mathcal{H}) < \infty$ bajo pérdida 0–1. Para toda distribución $\mathcal{D}$ y nivel de confianza $\delta \in (0, 1)$, con probabilidad al menos $1 - \delta$ sobre una muestra i.i.d. $S$ de tamaño $N > d_{\text{VC}}$, toda $h \in \mathcal{H}$ satisface simultáneamente:
> $$
> R(h) \le \hat{R}_S(h) + \sqrt{\frac{8 d_{\text{VC}} \ln\!\left(\frac{2eN}{d_{\text{VC}}}\right) + 8 \ln\!\left(\frac{4}{\delta}\right)}{N}}
> $$

Por tanto, alcanzar un exceso de error $\varepsilon$ con probabilidad $1 - \delta$ exige una complejidad muestral $N = O\!\left(\frac{d_{\text{VC}} \log(1/\varepsilon) + \log(1/\delta)}{\varepsilon^2}\right)$ en el régimen agnóstico. Paralelamente, el **Teorema No Free Lunch** de Wolpert y Macready demuestra que, promediado uniformemente sobre todas las distribuciones posibles $\mathcal{D}$, ningún algoritmo supera al azar, probando que todo aprendiz exitoso depende de un **sesgo inductivo** adecuado.

Para extender los modelos lineales a fronteras no lineales preservando la convexidad, mapeamos las entradas a un espacio de Hilbert $\mathcal{H}_K$ mediante $\phi: \mathcal{X} \to \mathcal{H}_K$ dotado de un kernel de Mercer $K(x, x') = \langle \phi(x), \phi(x') \rangle_{\mathcal{H}_K}$. Por el **Teorema del Representador** (Kimeldorf y Wahba, 1971; Schölkopf et al., 2001), todo minimizador $f^* \in \mathcal{H}_K$ de $\sum_{i=1}^N \ell(f(x_i), y_i) + \lambda \|f\|_{\mathcal{H}_K}^2$ admite una expansión finito-dimensional en el subespacio generado por los puntos de entrenamiento:

$$
f^*(x) = \sum_{i=1}^{N} \alpha_i K(x_i, x)
$$

Incluso cuando $\mathcal{H}_K$ es de dimensión infinita (como el kernel RBF $K(x, x') = \exp(-\gamma \|x - x'\|_2^2)$), la optimización se reduce a resolver un problema dual de dimensión $N$ sobre la matriz de Gram $G_{ij} = K(x_i, x_j)$.

### Comparativa de Complejidad Asintótica

| Algoritmo | Tiempo de Entrenamiento | Memoria de Entrenamiento | Tiempo de Inferencia (por consulta) |
| :--- | :--- | :--- | :--- |
| Regresión Ridge (SVD / Cholesky) | $O(N d \min(N, d))$ | $O(N d + d^2)$ | $O(d)$ |
| Regresión Softmax (SGD mini-lote, $E$ épocas) | $O(E N d C)$ | $O(d C + B d)$ | $O(d C)$ |
| SVM con Kernel / Kernel Ridge exacto | $O(N^2 d + N^3)$ | $O(N^2)$ | $O(N_{\text{sv}} d)$ |
| GBDT por Histogramas ($M$ árboles, prof. $D$, $B_h$ bins) | $O(M N d + M 2^D d B_h)$ | $O(N d + M 2^D)$ | $O(M D)$ |
| $k$-NN Exacto (Fuerza Bruta) | $O(1)$ | $O(N d)$ | $O(N d)$ |

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Traducir fórmulas matemáticas de forma ingenua a código suele fallar en producción debido a matrices mal condicionadas y desbordamientos en punto flotante. Por ejemplo, resolver Ridge formando explícitamente las ecuaciones normales $X^\top X$ **eleva al cuadrado el número de condición** ($\kappa(X^\top X) = \kappa(X)^2$), destruyendo la precisión numérica ante colinealidad ($\kappa(X) \ge 10^8$ agota la precisión IEEE-754 float64). Calcular directamente la SVD reducida mantiene estabilidad $O(\kappa(X))$ y permite evaluar arbitrariamente muchos valores de $\lambda$ en tiempo $O(r)$ sin refactorizar.

A continuación se presenta una implementación de referencia en NumPy de (1) **Regresión Ridge Estabilizada por SVD** con grados de libertad efectivos analíticos y validación cruzada generalizada (GCV), y (2) **Regresión Softmax Multiclase con regularización $\ell_2$** estabilizada mediante *log-sum-exp*.

```python
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


class StabilizedSVDRidge:
    """
    Regresion Ridge numericamente estable mediante SVD reducida.
    Evita formar X^T X (que eleva al cuadrado el numero de condicion) y calcula
    grados de libertad efectivos y puntuacion GCV exacta en forma cerrada.
    """

    def __init__(self, lambdas: np.ndarray) -> None:
        self.lambdas: np.ndarray = np.asarray(lambdas, dtype=np.float64)  # [L]
        self.best_lambda: float = 0.0
        self.w: np.ndarray = np.empty(0)                                  # [D]
        self.bias: float = 0.0
        self.x_mean: np.ndarray = np.empty(0)                             # [D]
        self.x_std: np.ndarray = np.empty(0)                              # [D]

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Args:
            X: [N, D] matriz de diseno de entrenamiento.
            y: [N] vector objetivo continuo.
        Returns:
            Diccionario con gcv_errors [L] y effective_df [L].
        """
        N, D = X.shape
        # Estandarizar estrictamente dentro de fit(), nunca con estadisticas de prueba
        self.x_mean = X.mean(axis=0)                                      # [D]
        self.x_std = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)  # [D]
        Xc = (X - self.x_mean) / self.x_std                               # [N, D]
        self.bias = float(y.mean())
        yc = y - self.bias                                                # [N]

        # SVD reducida: Xc = U @ diag(s) @ Vt
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)                 # [N, R], [R], [R, D]
        uty = U.T @ yc                                                    # [R]
        s2 = s ** 2                                                       # [R]
        y_norm2 = float(np.dot(yc, yc))
        proj_norm2 = float(np.dot(uty, uty))
        orth_resid2 = max(0.0, y_norm2 - proj_norm2)                      # residuo fuera de col(X)

        L = self.lambdas.shape[0]
        gcv = np.empty(L, dtype=np.float64)                               # [L]
        dfs = np.empty(L, dtype=np.float64)                               # [L]

        for idx, lam in enumerate(self.lambdas):
            shrink = s2 / (s2 + lam)                                      # [R]
            df = float(np.sum(shrink)) + 1.0                              # +1 por el intercepto
            dfs[idx] = df
            rss = orth_resid2 + float(np.sum(((1.0 - shrink) * uty) ** 2))
            denom = max(1e-12, (1.0 - df / N) ** 2)
            gcv[idx] = (rss / N) / denom

        best_idx = int(np.argmin(gcv))
        self.best_lambda = float(self.lambdas[best_idx])
        filter_factors = s / (s2 + self.best_lambda)                      # [R]
        self.w = Vt.T @ (filter_factors * uty)                            # [D]
        return {"gcv_errors": gcv, "effective_df": dfs}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice respuestas para X [M, D] -> [M]."""
        Xn = (X - self.x_mean) / self.x_std                               # [M, D]
        return Xn @ self.w + self.bias                                    # [M]


class SoftmaxClassifierL2:
    """
    Regresion Softmax multiclase regularizada con L2 y estabilizacion
    numerica log-sum-exp para calculo exacto de perdida y gradientes.
    """

    def __init__(self, num_features: int, num_classes: int, l2_reg: float = 1e-3) -> None:
        self.D = num_features
        self.C = num_classes
        self.l2_reg = l2_reg
        self.W = np.zeros((self.D, self.C), dtype=np.float64)             # [D, C]
        self.b = np.zeros((1, self.C), dtype=np.float64)                  # [1, C]

    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        """Log-softmax numericamente estable sobre el ultimo eje: [B, C] -> [B, C]."""
        max_logits = np.max(logits, axis=1, keepdims=True)                # [B, 1]
        shifted = logits - max_logits                                     # [B, C]
        log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))    # [B, 1]
        return shifted - log_z                                            # [B, C]

    def loss_and_grad(
        self, X_batch: np.ndarray, y_batch: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Args:
            X_batch: [B, D] matriz de caracteristicas.
            y_batch: [B] etiquetas enteras en [0, C-1].
        Returns:
            (perdida_total, grad_W [D, C], grad_b [1, C])
        """
        B = X_batch.shape[0]
        logits = X_batch @ self.W + self.b                                # [B, C]
        log_probs = self._log_softmax(logits)                             # [B, C]
        probs = np.exp(log_probs)                                         # [B, C]

        nll = -float(np.mean(log_probs[np.arange(B), y_batch]))
        reg = 0.5 * self.l2_reg * float(np.sum(self.W * self.W))
        loss = nll + reg

        # d(NLL)/d(logits) = (probs - one_hot(y)) / B
        dlogits = probs.copy()                                            # [B, C]
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= float(B)                                               # [B, C]

        grad_W = X_batch.T @ dlogits + self.l2_reg * self.W               # [D, C]
        grad_b = np.sum(dlogits, axis=0, keepdims=True)                   # [1, C]
        return loss, grad_W, grad_b
```

### Notas de Ingeniería de Sistemas y Producción

1. **Pipelines sin Fuga de Datos (*Zero-Leakage*):** Estadísticas como `x_mean`, `x_std`, codificaciones objetivo (*target encoding*) y proyecciones PCA deben calcularse **estrictamente dentro de cada pliegue de entrenamiento**. Estandarizar todo el conjunto antes de la validación cruzada filtra momentos de la distribución de prueba e infla artificialmente las métricas.
2. **Exclusión del Intercepto en la Regularización:** Tanto `self.bias` en `StabilizedSVDRidge` como `self.b` en `SoftmaxClassifierL2` se excluyen deliberadamente de la penalización $\ell_2$. Penalizar el sesgo rompe la equivariancia ante traslaciones y sesga las predicciones hacia cero cuando la media objetivo es distinta de cero o existen clases desbalanceadas.
3. **Despliegue Tabular y Compromisos de Hardware:** En datos tabulares estructurados ($N \in [10^3, 10^7]$, $d \in [10, 10^3]$), los GBDT por histogramas (LightGBM, XGBoost, CatBoost) dominan tanto en tiempo de entrenamiento como en precisión predictiva porque sus particiones alineadas con los ejes son invariantes a transformaciones monótonas y explotan la localidad de caché L1/L2 en CPU. Compiladores como Treelite traducen ensambles a código C sin ramificaciones con latencias p99 inferiores al milisegundo.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Los estudios empíricos sistemáticos sobre cientos de conjuntos de datos tabulares heterogéneos (p. ej., Grinsztajn, Oyallon y Varoquaux, NeurIPS 2022) evidencian diferencias estructurales profundas entre las familias clásicas de ML y las redes neuronales profundas.

| Familia de Modelos | Régimen Óptimo de Datos | Sesgo Inductivo | Robustez ante Variables Irrelevantes | Calidad de Calibración | Interpretabilidad |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ridge / Lasso / Logística | Alta dimensión dispersa ($d \gg N$) o señal lineal | Linealidad global / suavidad aditiva | Alta (Lasso selecciona soporte disperso) | Excelente (regla de puntuación propia) | Pesos exactos por coeficiente |
| SVM con Kernel (RBF) | $N$ mediano ($< 5 \times 10^4$), variedades suaves | Invariancia rotacional local en $\ell_2$ | Baja (el ruido distorsiona la distancia euclídea) | Requiere calibración de Platt o isotónica | Baja (vectores de soporte densos) |
| Random Forests | Datos tabulares ruidosos, poco ajuste manual | *Bagging* constante a trozos por ejes | Alta (submuestreo aleatorio de variables) | Moderada (la varianza contrae colas) | Permutación y TreeSHAP |
| GBDT por Histogramas (XGBoost / LightGBM) | Tabulares estructurados ($10^3$–$10^7$ filas), tipos mixtos | Interacciones aditivas alineadas a ejes | Alta (particiones por ganancia ignoran ruido) | Fuerte con calibración isotónica o temperatura | TreeSHAP exacto en tiempo polinómico |
| MLP Profundos / Transformers Tabulares | $N$ masivo, modalidades homogéneas o perceptuales | Variedades composicionales suaves | Débil sin regularización intensa | Frecuentemente descalibrados bajo cambio | Baja (aproximaciones por gradiente) |

> **Modo de fallo:** **Fuga Temporal y Fuga del Objetivo (*Data & Target Leakage*).** En ML en producción, la causa más frecuente de degradación catastrófica entre evaluación *offline* y despliegue real es la fuga de datos: incluir variables generadas causalmente *después* del instante de predicción, repartir registros de una misma entidad (usuario o paciente) entre entrenamiento y prueba, o aplicar sobremuestreo sintético (SMOTE) *antes* de dividir la validación cruzada. Estos sistemas alcanzan ROC-AUC *offline* superiores a $0.99$ pero colapsan a desempeño aleatorio en producción.

> **Modo de fallo:** **Cambio de Covariables (*Covariate Shift*), Deriva de Concepto y Correlaciones Espurias.** El ERM clásico supone que entrenamiento y despliegue provienen i.i.d. de la misma distribución $\mathcal{D}$. Bajo **cambio de covariables** ($P_{\text{test}}(X) \ne P_{\text{train}}(X)$ con $P(Y \mid X)$ constante), se requiere reponderación por importancia $w(x) = \frac{p_{\text{test}}(x)}{p_{\text{train}}(x)}$ para recuperar estimaciones insesgadas; bajo **deriva de concepto** ($P_{\text{test}}(Y \mid X) \ne P_{\text{train}}(Y \mid X)$), los modelos históricos pueden volverse activamente anticorrelacionados con la realidad si no se monitoriza continuamente su calibración.

### Fronteras Abiertas de Investigación

1. **Sobreajuste Benigno y Doble Descenso:** La teoría VC clásica predice un deterioro monótono del error de prueba cuando un modelo interpola datos ruidosos ($\hat{R}_S(h) = 0$). Caracterizar exactamente cuándo los interpoladores de norma mínima logran generalización casi óptima de Bayes en regímenes sobreparametrizados ($d \gg N$) constituye un frente activo de la teoría moderna del aprendizaje.
2. **Optimización Distribucionalmente Robusta (DRO):** En lugar de minimizar el riesgo promedio bajo $\mathcal{D}$, DRO minimiza el riesgo en el peor caso sobre una bola de ambigüedad $\mathcal{P} = \{Q : D_f(Q \,\|\, \mathcal{D}) \le \rho\}$ alrededor de la distribución empírica, protegiendo contra fallos en subgrupos minoritarios y cambios de covariables.
3. **Predicción Conformal:** Proporciona garantías de cobertura en muestras finitas y libres de distribución $\mathbb{P}(Y_{\text{new}} \in \hat{C}(X_{\text{new}})) \ge 1 - \alpha$ sobre cualquier predictor de caja negra asumiendo únicamente intercambiabilidad, habilitando cuantificación rigurosa de incertidumbre en ingeniería crítica.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Equivalencia Bayesiana MAP de las Regresiones Ridge y Lasso
Suponga que las observaciones siguen $y_i = w^\top x_i + \epsilon_i$ con ruido gaussiano independiente $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$ para $i = 1, \dots, N$.
1. Derive el objetivo exacto de Máximo A Posteriori (MAP) para $w \in \mathbb{R}^d$ bajo un prior gaussiano isotrópico $w_j \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)$, y exprese la penalización equivalente $\lambda_{\text{ridge}}$ en función de $\sigma^2$ y $\tau^2$.
2. Repita la derivación bajo un prior independiente de Laplace $p(w_j) = \frac{1}{2b}\exp(-|w_j|/b)$, expresando $\lambda_{\text{lasso}}$ en función de $\sigma^2$ y $b$, y explique geométricamente por qué el prior de Laplace produce ceros exactos mientras que el gaussiano no.
:::solution
1. Por la regla de Bayes, $\hat{w}_{\text{MAP}} = \arg\max_w \big[\log p(y \mid X, w) + \log p(w)\big]$. Sustituyendo la verosimilitud y el prior gaussianos (omitiendo constantes independientes de $w$):
$$
\log p(y \mid X, w) + \log p(w) = -\frac{1}{2\sigma^2} \|X w - y\|_2^2 - \frac{1}{2\tau^2} \|w\|_2^2 + C
$$
Multiplicando por $-\sigma^2$ convertimos la maximización en minimización:
$$
\hat{w}_{\text{MAP}} = \arg\min_{w \in \mathbb{R}^d} \frac{1}{2} \|X w - y\|_2^2 + \frac{\sigma^2}{2\tau^2} \|w\|_2^2
$$
Comparando con $\frac{1}{2}\|Xw - y\|_2^2 + \frac{\lambda_{\text{ridge}}}{2}\|w\|_2^2$ resulta $\lambda_{\text{ridge}} = \frac{\sigma^2}{\tau^2}$: mayor ruido de observación $\sigma^2$ o menor varianza a priori $\tau^2$ exigen mayor contracción.
2. Bajo el prior de Laplace, $\log p(w) = -\frac{1}{b}\|w\|_1 - d \log(2b)$. Multiplicando el log-posterior negativo por $\sigma^2$ obtenemos:
$$
\hat{w}_{\text{MAP}} = \arg\min_{w \in \mathbb{R}^d} \frac{1}{2} \|X w - y\|_2^2 + \frac{\sigma^2}{b} \|w\|_1
$$
Así, $\lambda_{\text{lasso}} = \frac{\sigma^2}{b}$. Geométricamente, la bola de restricción $\ell_1$ $\{w : \|w\|_1 \le t\}$ es un politopo cruzado con vértices agudos sobre los ejes coordenados, donde las curvas de nivel elípticas de la pérdida cuadrática suelen hacer contacto primero, anulando coordenadas exactas. En cambio, la bola $\ell_2$ es estrictamente suave en todo punto, por lo que la tangencia ocurre casi seguramente fuera de los ejes.
:::

:::exercise Contracción Espectral, Condicionamiento y Grados de Libertad Efectivos
Una matriz de diseño centrada $X \in \mathbb{R}^{100 \times 3}$ posee valores singulares $\sigma_1 = 10$, $\sigma_2 = 2$ y $\sigma_3 = 0.01$.
1. Calcule el número de condición de $X$ frente al de la matriz de ecuaciones normales $X^\top X$, y explique la consecuencia en punto flotante al resolver mínimos cuadrados ordinarios.
2. Bajo regresión Ridge con $\lambda = 1$, calcule el factor de contracción $\frac{\sigma_j^2}{\sigma_j^2 + \lambda}$ para cada modo singular y los grados de libertad efectivos totales $\text{df}(\lambda)$.
:::solution
1. El número de condición de $X$ es $\kappa(X) = \frac{\sigma_1}{\sigma_3} = \frac{10}{0.01} = 10^3$. Formar $X^\top X$ eleva al cuadrado todos los valores singulares, dando $\kappa(X^\top X) = \frac{\sigma_1^2}{\sigma_3^2} = 10^6$. En general, si $\kappa(X) = 10^8$, entonces $\kappa(X^\top X) = 10^{16}$, superando el épsilon de máquina de IEEE-754 float64 ($\approx 2.2 \times 10^{-16}$) y provocando la pérdida catastrófica de todos los dígitos significativos al usar Cholesky sobre $X^\top X$.
2. Con $\lambda = 1$ y $\sigma^2 = (100, 4, 10^{-4})$:
- Modo 1: $\frac{100}{100 + 1} = \frac{100}{101} \approx 0.9901$
- Modo 2: $\frac{4}{4 + 1} = \frac{4}{5} = 0.8000$
- Modo 3: $\frac{10^{-4}}{10^{-4} + 1} \approx 0.0001$

Sumando los tres modos obtenemos los grados de libertad efectivos:
$$
\text{df}(1) = 0.9901 + 0.8000 + 0.0001 \approx 1.7902
$$
La regresión Ridge preserva el $99\%$ de la dirección dominante de señal mientras suprime el $99.99\%$ de la dirección casi colineal de ruido $\sigma_3$.
:::

:::exercise Dimensión VC y Complejidad Muestral Agnóstica
La dimensión VC de los semiespacios lineales $\{x \mapsto \text{sign}(w^\top x + b)\}$ en $\mathbb{R}^d$ es $d_{\text{VC}} = d + 1$.
1. Usando la cota estándar $\varepsilon = \sqrt{\frac{8 d_{\text{VC}} \ln(2eN/d_{\text{VC}}) + 8 \ln(4/\delta)}{N}}$, explique cómo escala el tamaño muestral requerido $N$ con la dimensión $d$ y la tolerancia de error $\varepsilon$.
2. Suponga que expandimos $d = 50$ variables originales a todas las características polinómicas de grado 2 (interacciones cuadráticas y términos lineales). Calcule la nueva dimensión VC y el factor multiplicativo aproximado de datos adicionales necesarios para mantener constante la brecha de generalización VC.
:::solution
1. Despejando $N$ en $\varepsilon^2 \approx \frac{8 d_{\text{VC}} \ln(2eN/d_{\text{VC}}) + 8 \ln(4/\delta)}{N}$ se obtiene que $N$ escala **linealmente** en $d_{\text{VC}}$ (salvo factores logarítmicos) y **cuadráticamente** en $1/\varepsilon$: $N = \tilde{O}\!\left(\frac{d_{\text{VC}} + \log(1/\delta)}{\varepsilon^2}\right)$. Reducir a la mitad la brecha tolerable $\varepsilon$ exige aproximadamente $4$ veces más datos etiquetados.
2. Para $d = 50$ características originales, los semiespacios lineales tienen $d_{\text{VC}}^{(1)} = 50 + 1 = 51$. Expandir a todos los monomios de grado 2 añade $d = 50$ términos cuadráticos y $\binom{50}{2} = \frac{50 \times 49}{2} = 1{,}225$ interacciones cruzadas, produciendo una nueva dimensión:
$$
d' = 50 + 50 + 1{,}225 = 1{,}325
$$
Por consiguiente, la nueva dimensión VC es $d_{\text{VC}}^{(2)} = d' + 1 = 1{,}326$. Para sostener la misma cota VC de generalización, el tamaño muestral debe multiplicarse por aproximadamente:
$$
\frac{d_{\text{VC}}^{(2)}}{d_{\text{VC}}^{(1)}} = \frac{1{,}326}{51} = 26\times
$$
Esto explica por qué la expansión polinómica explícita sin regularización $\ell_2$ o de margen induce sobreajuste severo en conjuntos de tamaño moderado.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Hoerl, A. E., & Kennard, R. W. (1970).** *Ridge Regression: Biased Estimation for Nonorthogonal Problems.* Technometrics, 12(1), 55–67. Introduce la regularización $\ell_2$ (Tikhonov) y demuestra que un sesgo espectral controlado en los valores singulares pequeños reduce estrictamente el error cuadrático medio frente a mínimos cuadrados ordinarios bajo colinealidad; lectura esencial para comprender la geometría de la contracción espectral.
2. **Vapnik, V. N., & Chervonenkis, A. Ya. (1971).** *On the Uniform Convergence of Relative Frequencies of Events to Their Probabilities.* Theory of Probability and Its Applications, 16(2), 264–280. Establece la dimensión combinatoria VC y demuestra condiciones necesarias y suficientes para la convergencia uniforme de medias empíricas sobre clases infinitas de conjuntos; piedra angular de las cotas de generalización en muestras finitas.
3. **Valiant, L. G. (1984).** *A Theory of the Learnable.* Communications of the ACM, 27(11), 1134–1142. Formula el marco Probablemente Aproximadamente Correcto (PAC), acoplando por primera vez la complejidad muestral estadística con la tratabilidad computacional en tiempo polinómico; indispensable para entender qué hace que una clase de conceptos sea aprendible de manera eficiente.
4. **Cortes, C., & Vapnik, V. (1995).** *Support-Vector Networks.* Machine Learning, 20(3), 273–297. Introduce las Máquinas de Vectores de Soporte (SVM) de margen blando junto con el truco del núcleo para separación no lineal en Espacios de Hilbert con Núcleo Reproductor (RKHS); referente clásico sobre dualidad convexa y generalización dependiente del margen.
5. **Tibshirani, R. (1996).** *Regression Shrinkage and Selection via the Lasso.* Journal of the Royal Statistical Society: Series B, 58(1), 267–288. Propone la penalización convexa $\ell_1$ para lograr contracción y selección simultánea de variables en alta dimensión; lectura fundamental para comprender la geometría de la dispersión y los métodos de gradiente proximal.

### Arquitecturas Modernas, Teoría y Escalamiento Empírico

6. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32. Demuestra cotas de error de generalización para ensambles de árboles de decisión decorrelacionados en función de la fortaleza individual y la correlación entre árboles; explica por qué el *bagging* con muestreo aleatorio de características reduce drásticamente la varianza sin inflar el sesgo.
7. **Friedman, J. H. (2001).** *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics, 29(5), 1189–1232. Unifica el *boosting* como descenso de gradiente funcional sobre espacios de árboles de regresión para pérdidas diferenciables arbitrarias; base teórica directa de todos los sistemas modernos de árboles potenciados.
8. **Bartlett, P. L., & Mendelson, S. (2002).** *Rademacher and Gaussian Complexities: Risk Bounds and Structural Results.* Journal of Machine Learning Research (JMLR), 3, 463–482. Desarrolla cotas de generalización dependientes de los datos basadas en la complejidad de Rademacher, afinando drásticamente las cotas VC del peor caso para métodos de núcleos, redes neuronales y ensambles.
9. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754). Combina expansiones de segundo orden con regularización de hojas, búsqueda consciente de dispersión y diseño de memoria amigable con caché para escalar GBDTs a miles de millones de ejemplos; lectura obligatoria para ingeniería de ML tabular en producción.
10. **Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019).** *Reconciling Modern Machine-Learning Practice and the Classical Bias–Variance Trade-Off.* Proceedings of the National Academy of Sciences (PNAS), 116(32), 15849–15854. [arXiv:1812.11118](https://arxiv.org/abs/1812.11118). Caracteriza la curva de riesgo de doble descenso (*double descent*), reconciliando el régimen clásico en forma de U con la generalización empírica de modelos interpolantes sobreparametrizados de norma mínima.

### Libros de Texto, Revisiones y Monografías de Referencia

11. **Vapnik, V. N. (1998).** *Statistical Learning Theory.* John Wiley & Sons. Tratado definitivo sobre la Minimización del Riesgo Empírico y Estructural, el principio de convergencia uniforme y las propiedades estadísticas de las máquinas de núcleos; referencia primaria para el análisis matemático riguroso de la generalización.
12. **Bishop, C. M. (2006).** *Pattern Recognition and Machine Learning.* Springer. Presenta una síntesis magistral del aprendizaje automático desde la perspectiva bayesiana y probabilística, conectando regresión regularizada, modelos lineales generalizados, métodos de núcleos, EM e inferencia variacional en un lenguaje unificado.
13. **Hastie, T., Tibshirani, R., & Friedman, J. (2009).** *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer. Monografía de referencia en aprendizaje estadístico que integra fundamentos geométricos y asintóticos de regresión penalizada, árboles, *boosting*, SVMs y validación cruzada con análisis empírico profundo.
