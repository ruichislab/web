# Ingeniería de Datos de Entrenamiento: Leyes de Escala, Deduplicación Masiva y Dinámica de Datos Sintéticos

Si alguna vez te has preguntado por qué dos modelos de inteligencia artificial del mismo tamaño pueden rendir de formas radicalmente distintas —uno claro y riguroso, otro repetitivo e impreciso—, la respuesta casi siempre está en lo que leyeron antes de nacer. Así como un estudiante aprende mejor con pocos libros claros y bien editados que con montañas de folletos repetidos, la calidad de los datos de entrenamiento define el techo real de cualquier modelo moderno. Una vez construida esta intuición desde cero, esta lección profundiza en la ingeniería formal de corpus a escala de frontera: leyes de escala óptimas en cómputo, deduplicación subcuadrática mediante *Locality-Sensitive Hashing*, filtrado educativo por clasificadores y estabilidad estocástica bajo generación recursiva de datos sintéticos.

> **Idea clave:** Bajo las leyes de escala óptimas en cómputo, el número de parámetros y los tokens únicos deben crecer proporcionalmente ($N \propto C^{0.5}, D \propto C^{0.5}$); al saturarse el texto humano público de alta calidad, las mejoras dependen de maximizar la densidad informativa por token mediante deduplicación rigurosa, optimización de mezclas y datos sintéticos anclados en verificadores que eviten el colapso de modelos.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Antes de explorar leyes de escala y algoritmos para filtrar billones de páginas web, entendamos por qué la dieta informativa de una inteligencia artificial importa tanto como el tamaño de su cerebro.

Imagina que estás formando a un aprendiz brillante que aprenderá todo lo que sabe exclusivamente de los libros que coloques en su biblioteca. Si llenas los estantes con millones de volantes publicitarios, páginas web rotas y cien fotocopias exactas del mismo anuncio, el aprendiz pasará semanas leyendo basura una y otra vez. En lugar de comprender principios generales, terminará memorizando frases repetidas y absorbiendo errores. En cambio, si curas una biblioteca más pequeña pero impecable —libros de texto claros, enciclopedias verificadas, buenos artículos y código bien escrito—, el aprendiz se volverá mucho más capaz en la mitad del tiempo.

Con los datos sintéticos ocurre algo igual de intuitivo. Imagina sacar una fotocopia de una foto nítida, luego fotocopiar la fotocopia, y repetir el proceso diez veces seguidas. En cada ronda se pierden los detalles finos y las sombras raras hasta que solo queda una mancha borrosa. Cuando los modelos de IA se entrenan una y otra vez únicamente sobre texto generado por otros modelos de IA, sufren un desgaste parecido llamado **colapso de modelo**: olvidan los matices poco frecuentes y producen respuestas cada vez más planas y erróneas.

### Cómo Funciona en 3 Pasos Simples

1. **Equilibrar el tamaño del cerebro con la cantidad de lectura.** Un modelo gigante entrenado con pocos textos desperdicia su capacidad, mientras que un modelo diminuto no logra absorber una biblioteca entera. Los equipos planifican el entrenamiento para que el tamaño del modelo y la cantidad de texto único y variado crezcan en equilibrio.
2. **Eliminar copias repetidas y ruido antes de entrenar.** Los ingenieros pasan el texto bruto de internet por filtros rápidos que detectan páginas idénticas o casi iguales usando huellas digitales compactas, borran publicidad o menús repetitivos y conservan los documentos más claros, informativos y educativos.
3. **Combinar datos sintéticos verificados con textos humanos reales.** Cuando ya no queda suficiente texto humano nuevo, los equipos generan ejercicios y explicaciones sintéticas —especialmente en matemáticas y programación, donde un programa puede comprobar si la respuesta es correcta— y siempre los mezclan con datos humanos reales en lugar de reemplazarlos.

### Ejemplo de la Vida Real

Piensa en un equipo que quiere entrenar un asistente educativo abierto usando páginas descargadas de toda la web. El archivo inicial pesa varios terabytes, pero al revisarlo descubren que una enorme parte son avisos de cookies repetidos millones de veces, descripciones de productos copiadas en cientos de tiendas y textos traducidos de forma automática y confusa.

Al aplicar deduplicación automática y un clasificador entrenado para reconocer explicaciones claras, el equipo descarta más de tres cuartas partes del material bruto. Aunque el conjunto final es mucho más pequeño, el modelo entrenado con esa biblioteca limpia aprende más rápido, comete menos errores factuales y cuesta menos energía entrenar. Después añaden problemas de matemáticas sintéticos cuyas soluciones fueron verificadas paso a paso por una calculadora automática, manteniéndolos siempre combinados con textos humanos auténticos para preservar la riqueza y diversidad del lenguaje.

### Lo Que Acabas de Aprender

- **Más datos sucios no vencen a menos datos limpios:** Eliminar repeticiones, spam y ruido hace que un modelo aprenda mejor, más rápido y memorice menos fragmentos textuales por accidente.
- **El tamaño del modelo y la lectura deben crecer juntos:** Invertir todo el presupuesto en un modelo enorme sin suficiente texto único desaprovecha tanto el cómputo como el potencial del modelo.
- **Los datos sintéticos necesitan verificación y mezcla real:** Entrenar en cadena solo sobre texto artificial degrada el modelo como una fotocopia repetida, pero filtrar ejemplos sintéticos con verificadores objetivos y mezclarlos con datos humanos reales impulsa el rendimiento de forma segura.

:::quickcheck ¿Por qué borrar millones de páginas repetidas hace que una IA sea mejor y no peor?
Supón que tienes un archivo gigante de internet para entrenar un modelo de lenguaje y descubres que el mismo artículo de noticias aparece copiado doscientas veces en distintos sitios web. Si eliminas ciento noventa y nueve copias y dejas una sola, ¿el modelo perderá conocimiento valioso o aprenderá mejor?
:::answer
Aprenderá mejor. Las copias repetidas no añaden información nueva: desperdician tiempo de entrenamiento, distraen al modelo frente a temas más diversos y lo empujan a memorizar párrafos palabra por palabra en lugar de comprender ideas generales. Conservar una sola versión limpia libera presupuesto para leer mucho más conocimiento distinto.
:::

---

## 1. Contexto Histórico y Formulación del Problema

El papel de los datos de entrenamiento evolucionó desde colecciones académicas etiquetadas manualmente hasta la recolección industrial y la selección matemática de datos a través de cuatro etapas:

- **Corpus académicos curados (1990–2018):** El aprendizaje supervisado dependía de conjuntos etiquetados a mano como Penn Treebank, ImageNet (14M de imágenes) y Wikipedia. La creación de datos era manual, acotada y ligada a métricas específicas.
- **Rastreo web masivo sin filtrado profundo (2019–2021):** Modelos como GPT-2, T5 (C4) y GPT-3 escalaron el preentrenamiento a cientos de miles de millones de tokens extraídos de Common Crawl aplicando filtros heurísticos (detección de idioma, longitud de línea y listas de bloqueo). Sin embargo, la web cruda contiene enorme duplicación de plantillas, spam SEO y ruido que desperdician FLOPs y degradan la generalización.
- **Leyes de escala óptimas en cómputo y ciencia de deduplicación (2022–2023):** Hoffmann et al. (Chinchilla) revirtieron las prescripciones previas centradas en parámetros (Kaplan et al., 2020), demostrando que casi todos los LLMs contemporáneos estaban severamente subentrenados en datos. Paralelamente, Lee et al. (2022) demostraron que eliminar subcadenas exactas y casi duplicados mediante MinHash LSH y arreglos de sufijos reduce la perplejidad de validación y recorta la memorización literal en un orden de magnitud.
- **Currículos filtrados por modelos y datos sintéticos verificables (2024–presente):** Al aproximarse el techo estimado de texto web humano único de calidad ($10^{13}\text{–}10^{14}$ tokens), tuberías como FineWeb-Edu, DCLM y Phi probaron que puntuar valor pedagógico con clasificadores, optimizar pesos de dominio (DoReMi) y generar datos sintéticos formalmente verificados (demostraciones matemáticas, código con pruebas unitarias) multiplican la eficiencia de datos evitando el colapso observado en el entrenamiento sintético recursivo ingenuo.

Formalmente, dado un repositorio crudo multifuente $\mathcal{D}_{\text{raw}} = \bigcup_{k=1}^K \mathcal{D}_k$, un presupuesto fijo de preentrenamiento $C$ (en FLOPs) y una distribución de evaluación objetivo $P_{\text{eval}}$, la ingeniería de datos busca un corpus curado $\mathcal{D}^* = \mathcal{F}(\mathcal{D}_{\text{raw}})$ de $D$ tokens y pesos de mezcla de dominio $\boldsymbol{\alpha} \in \Delta^{K-1}$ que minimicen la entropía cruzada esperada:

$$
\min_{N,\, \mathcal{F},\, \boldsymbol{\alpha}} \;\; \mathbb{E}_{x \sim P_{\text{eval}}} \left[ -\log p_{\theta^*(N, \mathcal{F}, \boldsymbol{\alpha})}(x) \right] \qquad \text{sujeto a} \quad 6 N D(\mathcal{F}) \le C
$$

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $N, D, C$ | $\mathbb{R}_+$ | Parámetros sin embeddings $N$, tokens de entrenamiento $D$, cómputo $C \approx 6ND$ FLOPs |
| $L(N, D)$ | $\mathbb{R}_+$ | Pérdida de validación por entropía cruzada (nats por token) |
| $E, A, B, \alpha, \beta$ | $\mathbb{R}_+$ | Entropía irreducible del lenguaje $E$ y constantes empíricas de Chinchilla |
| $S_k(d)$ | $\mathcal{P}(\Sigma^k)$ | Conjunto de tejas (*shingles*) contiguas de $k$ tokens o caracteres del documento $d$ |
| $J(A, B)$ | $[0, 1]$ | Similitud exacta de Jaccard $\lvert A \cap B \rvert / \lvert A \cup B \rvert$ entre conjuntos de tejas |
| $b, r$ | $\mathbb{Z}_+$ | Bandas LSH ($b$) y filas hash por banda ($r$), firma de longitud $m = b r$ |
| $\boldsymbol{\alpha} \in \Delta^{K-1}$ | $\mathbb{R}_{\ge 0}^K$ | Vector en el símplice de probabilidades de muestreo por dominio ($\sum_{k=1}^K \alpha_k = 1$) |
| $\hat{\mu}_n, \hat{\sigma}_n^2$ | $\mathbb{R}, \mathbb{R}_{\ge 0}$ | Media y varianza muestral en la generación sintética $n$ con $M$ muestras por generación |

### Leyes de Escala Óptimas en Cómputo (Derivación de Chinchilla)

Hoffmann et al. (2022) modelaron la entropía irreducible más los errores por capacidad finita y datos finitos en Transformers autorregresivos mediante la ley paramétrica:

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

Para el preentrenamiento denso de un Transformer (sumando $2ND$ en pasada directa y $4ND$ en retropropagación), el cómputo total satisface $C \approx 6 N D$.

> **Teorema:** **Frontera Óptima de Chinchilla.** Minimizar $L(N, D)$ sujeto a la restricción $C = 6 N D$ produce un tamaño óptimo único de modelo $N_{\text{opt}}(C)$ y de corpus $D_{\text{opt}}(C)$ que escalan como leyes de potencia del cómputo $C$:

$$
N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^b
$$

donde los exponentes y el prefactor se obtienen analíticamente mediante multiplicadores de Lagrange:

$$
a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

**Derivación:** Sustituyendo $D = \frac{C}{6N}$ en $L(N, D)$ resulta $f(N) = E + A N^{-\alpha} + B (C/6)^{-\beta} N^{\beta}$. Igualando $\frac{df}{dN} = 0$:

$$
-\alpha A N^{-\alpha - 1} + \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta - 1} = 0 \implies N^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^{\beta}
$$

Tomar la raíz $(\alpha + \beta)$-ésima entrega inmediatamente $N_{\text{opt}}(C) = G (C/6)^{\beta / (\alpha + \beta)}$ y $D_{\text{opt}}(C) = (C/6) / N_{\text{opt}}(C)$. Empíricamente, Hoffmann et al. ajustaron $\alpha \approx 0.34, \beta \approx 0.28$ (ajustes simétricos posteriores arrojan $\alpha \approx \beta \approx 0.50$), dando $a \approx b \approx 0.50$ y la regla clásica de $\sim 20$ tokens por parámetro para minimizar solo coste de entrenamiento. En producción con alta demanda de inferencia, los modelos modernos *sobreentrenan* deliberadamente ($100\text{–}1000+$ tokens/parámetro) para reducir el coste por consulta al servir modelos más compactos.

Cuando se agotan los tokens únicos de alta calidad $U_D$ y se repiten durante $R_D = D / U_D - 1$ épocas, Muennighoff et al. (2023) demostraron que los tokens efectivos decaen exponencialmente con la repetición:

$$
D' = U_D + U_D R_D^* \left(1 - \exp\!\left(-\frac{R_D}{R_D^*}\right)\right)
$$

con constante empírica $R_D^* \approx 15$: repetir datos de alta calidad hasta $\sim 4$ épocas provoca degradación mínima frente a datos nuevos, mientras que repeticiones excesivas rinden retornos marginales nulos.

### MinHash Locality-Sensitive Hashing (LSH) para Casi-Deduplicación

La deduplicación por hash exacto ignora páginas web que difieren en una fecha o un menú lateral. La casi-deduplicación representa cada documento $d$ como su conjunto de $k$-tejas $S_k(d)$ (usualmente $k = 5$ palabras o $k = 13$ caracteres) y detecta pares por encima de un umbral de Jaccard $s^* \in [0.7, 0.85]$:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}
$$

> **Proposición:** **Insesgamiento de MinHash.** Para cualquier permutación aleatoria uniforme $\pi$ sobre el universo de tejas, defina la firma MinHash $h_\pi(A) = \min_{x \in A} \pi(x)$. Entonces se cumple exactamente $\Pr_{\pi}[h_\pi(A) = h_\pi(B)] = J(A, B)$.

Evaluar $m = b \cdot r$ funciones MinHash independientes produce una firma compacta $\mathbf{s}(d) \in \mathbb{Z}^{b \cdot r}$. Particionando la firma en $b$ bandas de $r$ filas y aplicando hash a cada banda en cubetas, dos documentos se marcan como candidatos duplicados si colisionan en **al menos una** de las $b$ bandas. Para un par con similitud verdadera $s = J(A, B)$, la probabilidad de coincidir en las $r$ filas de una banda es $s^r$, por lo que la probabilidad de colisión candidata sigue la curva S:

$$
P_{\text{cand}}(s) = 1 - \left(1 - s^r\right)^b, \qquad s^* \approx \left(\frac{1}{b}\right)^{1/r}
$$

Ajustar $(b, r)$ calibra la pendiente y el punto de inflexión $s^*$ de la curva S, transformando una comparación cuadrática intratable $\mathcal{O}(\lvert \mathcal{D} \rvert^2)$ en un índice lineal escalable.

### Datos Sintéticos Recursivos y Colapso de Modelos

Al proliferar el texto generado por IA en la web pública, entrenar la Generación $n$ con muestras generadas por la Generación $n-1$ induce **Colapso de Modelos** (Shumailov et al., 2024): desaparecen primero las colas de baja probabilidad hasta converger a una distribución degenerada.

> **Teorema:** **Decaimiento de Varianza en Remuestreo Gaussiano Recursivo.** Considere una distribución de datos gaussiana 1D $\mathcal{N}(\mu_0, \sigma_0^2)$. En cada generación $n = 1, 2, \dots$, se extraen $M$ muestras i.i.d. $X_1^{(n)}, \dots, X_M^{(n)} \sim \mathcal{N}(\hat{\mu}_{n-1}, \hat{\sigma}_{n-1}^2)$ y se ajusta la siguiente generación por Máxima Verosimilitud (MLE):

$$
\hat{\mu}_n = \frac{1}{M} \sum_{i=1}^{M} X_i^{(n)}, \qquad \hat{\sigma}_n^2 = \frac{1}{M} \sum_{i=1}^{M} \left(X_i^{(n)} - \hat{\mu}_n\right)^2
$$

Por el teorema de Cochran, condicionado a $\hat{\sigma}_{n-1}^2$ se cumple $\frac{M \hat{\sigma}_n^2}{\hat{\sigma}_{n-1}^2} \sim \chi^2_{M-1}$, cuya esperanza es $M - 1$. Aplicando la ley de esperanza iterada inductivamente sobre $n$ generaciones resulta el decaimiento exponencial exacto de la varianza:

$$
\mathbb{E}\!\left[\hat{\sigma}_n^2\right] = \left(\frac{M - 1}{M}\right)^n \sigma_0^2 \xrightarrow[n \to \infty]{} 0
$$

Adicionalmente, como $\operatorname{Var}(\hat{\mu}_n \mid \hat{\mu}_{n-1}, \hat{\sigma}_{n-1}^2) = \hat{\sigma}_{n-1}^2 / M$, la varianza total de la deriva de la media tras $n$ generaciones es:

$$
\operatorname{Var}(\hat{\mu}_n) = \sum_{k=0}^{n-1} \frac{\mathbb{E}[\hat{\sigma}_k^2]}{M} = \frac{\sigma_0^2}{M} \sum_{k=0}^{n-1} \left(\frac{M - 1}{M}\right)^k = \sigma_0^2 \left[1 - \left(\frac{M - 1}{M}\right)^n\right] \xrightarrow[n \to \infty]{} \sigma_0^2
$$

Incluso aplicando la corrección insesgada de Bessel $\frac{1}{M-1}$, $\hat{\sigma}_n^2$ forma una martingala no negativa que converge casi seguramente a $0$ (teorema de convergencia de Doob) siempre que se descarten los datos reales originales. Fundamentalmente, Gerstgrasser et al. (2024) demostraron que **acumular** datos sintéticos junto con los datos humanos originales (en vez de reemplazarlos) acota el error de prueba y evita el colapso.

### Análisis de Complejidad Asintótica

- **Comparación Exacta por Pares de Jaccard:** $\mathcal{O}(\lvert \mathcal{D} \rvert^2 \cdot \bar{L})$ — inviable para $\lvert \mathcal{D} \rvert = 10^9$ páginas web ($10^{18}$ comparaciones).
- **Casi-Deduplicación MinHash LSH:** $\mathcal{O}(\lvert \mathcal{D} \rvert \cdot (\bar{L} \cdot b r) + \lvert \mathcal{P}_{\text{cand}} \rvert)$ — lineal en el tamaño del corpus mediante distribución por cubetas en Spark/Datatrove.
- **Deduplicación de Subcadenas por Arreglo de Sufijos:** $\mathcal{O}(N_{\text{bytes}} \log N_{\text{bytes}})$ en construcción, localizando toda subcadena repetida de $50$ tokens a través de terabytes en un recorrido lineal.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Las tuberías de preentrenamiento a escala de petabytes (como FineWeb de HuggingFace, RefinedWeb y DCLM) se ejecutan como Grafos Acíclicos Dirigidos (DAGs) deterministas sobre almacenamiento de objetos:

1. **Extracción Textual y Filtrado de URLs:** Extraer texto limpio de archivos WARC mediante trafilatura/Resiliparse, descartando dominios maliciosos y filtrando idioma con clasificadores fastText.
2. **Deduplicación Multigranular:** Encadenar deduplicación exacta por URL/SHA-256, MinHash LSH a nivel documento ($b = 14\text{–}20, r = 8$ sobre $5$-gramas) y deduplicación de subcadenas exactas por arreglo de sufijos para eliminar avisos legales y plantillas repetidas.
3. **Puntuación Educativa basada en Modelos:** Destilar un anotador LLM de alta capacidad (calificando documentos de $0$ a $5$ en claridad pedagógica) en un codificador rápido o fastText ($\sim 10^5$ documentos/s por núcleo CPU) para retener el $10\text{–}20\%$ superior de la web.
4. **Limpieza PII y Descontaminación de Benchmarks:** Enmascarar correos, teléfonos e IPs mediante expresiones regulares/NER deterministas y purgar solapamientos de $13$-gramas contra bancos de prueba (MMLU, GSM8K, HumanEval) para impedir fugas de evaluación.

La implementación de referencia en Python/NumPy construye un casi-deduplicador MinHash LSH con hashing universal y un simulador Monte Carlo que verifica el decaimiento de varianza en Colapso de Modelos frente a acumulación de datos.

```python
import hashlib
import re
from collections import defaultdict
import numpy as np


class MinHashLSHDeduplicator:
    """Casi-deduplicador MinHash + LSH en flujo usando familias de hashing universal."""

    def __init__(
        self,
        num_bands: int = 20,
        rows_per_band: int = 5,
        shingle_size: int = 5,
        seed: int = 42,
    ):
        self.b = num_bands
        self.r = rows_per_band
        self.m = num_bands * rows_per_band  # numero total de permutaciones MinHash
        self.k = shingle_size
        self.prime = (1 << 61) - 1  # primo de Mersenne > 2^60

        rng = np.random.default_rng(seed)
        # Familia universal: h_i(x) = (a_i * x + c_i) mod prime
        self.a = rng.integers(1, self.prime - 1, size=(self.m,), dtype=np.uint64)
        self.c = rng.integers(0, self.prime - 1, size=(self.m,), dtype=np.uint64)
        self.buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(self.b)]

    def _shingles(self, text: str) -> np.ndarray:
        tokens = re.findall(r"\w+", text.lower())
        if len(tokens) < self.k:
            grams = [" ".join(tokens)]
        else:
            grams = [" ".join(tokens[i : i + self.k]) for i in range(len(tokens) - self.k + 1)]
        # Proyecta cada k-teja unica a un entero de 64 bits
        hashes = [
            int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
            % self.prime
            for g in set(grams)
        ]
        return np.array(hashes, dtype=np.uint64)  # [num_shingles]

    def signature(self, text: str) -> np.ndarray:
        # Calcula firma MinHash de forma [m] sin desbordamiento modular
        sh = self._shingles(text)[:, None]  # [S, 1]
        sig = np.full(self.m, self.prime, dtype=np.uint64)
        for x in sh[:, 0].tolist():
            vals = (self.a.astype(object) * x + self.c.astype(object)) % self.prime
            sig = np.minimum(sig, np.array(vals, dtype=np.uint64))
        return sig  # [b * r]

    def index_and_find_duplicates(self, docs: list[str], verify_threshold: float = 0.75) -> set[tuple[int, int]]:
        sigs = [self.signature(d) for d in docs]
        candidates: set[tuple[int, int]] = set()
        for doc_id, sig in enumerate(sigs):
            bands = sig.reshape(self.b, self.r)  # [b, r]
            for band_idx in range(self.b):
                key = bands[band_idx].tobytes()
                for prev_id in self.buckets[band_idx][key]:
                    candidates.add((min(prev_id, doc_id), max(prev_id, doc_id)))
                self.buckets[band_idx][key].append(doc_id)

        # Verifica candidatos mediante estimacion de Jaccard sobre la firma completa
        verified = set()
        for i, j in candidates:
            est_jaccard = float(np.mean(sigs[i] == sigs[j]))
            if est_jaccard >= verify_threshold:
                verified.add((i, j))
        return verified


def simulate_model_collapse(
    generations: int = 60,
    samples_per_gen: int = 100,
    trials: int = 500,
    accumulate: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simula decaimiento de varianza MLE gaussiana 1D bajo reemplazo vs acumulacion."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(trials)  # [trials]
    var = np.ones(trials)  # [trials], sigma_0^2 = 1.0
    mean_var_history = np.zeros(generations + 1)
    theory_var_history = np.zeros(generations + 1)
    mean_var_history[0] = 1.0
    theory_var_history[0] = 1.0

    pool_sum = np.zeros(trials)
    pool_sq_sum = np.zeros(trials)
    pool_count = 0

    if accumulate:
        x0 = rng.normal(0.0, 1.0, size=(trials, samples_per_gen))  # [trials, M]
        pool_sum += x0.sum(axis=1)
        pool_sq_sum += (x0 ** 2).sum(axis=1)
        pool_count += samples_per_gen
        mu = pool_sum / pool_count
        var = np.maximum(pool_sq_sum / pool_count - mu ** 2, 1e-12)

    for g in range(1, generations + 1):
        x = rng.normal(mu[:, None], np.sqrt(var)[:, None], size=(trials, samples_per_gen))
        if accumulate:
            pool_sum += x.sum(axis=1)
            pool_sq_sum += (x ** 2).sum(axis=1)
            pool_count += samples_per_gen
            mu = pool_sum / pool_count
            var = np.maximum(pool_sq_sum / pool_count - mu ** 2, 1e-12)
        else:
            mu = x.mean(axis=1)
            var = x.var(axis=1)  # denominador MLE M

        mean_var_history[g] = var.mean()
        theory_var_history[g] = ((samples_per_gen - 1.0) / samples_per_gen) ** g

    return mean_var_history, theory_var_history
```

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Las ablaciones controladas de preentrenamiento (fijando arquitectura y presupuesto de FLOPs mientras varía únicamente el corpus) demuestran que la calidad de datos entrega multiplicadores de eficiencia computacional de $2\times\text{–}5\times$ en benchmarks de razonamiento (MMLU, ARC, GSM8K).

| Régimen de Corpus | Conjuntos Representativos | Escala Típica (Tokens) | Densidad Informativa | Riesgo de Memorización Literal | Multiplicador de Cómputo (vs CC Crudo) | Cuello de Botella Principal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Common Crawl Crudo** | Extractos WARC sin filtrar | $> 100\,\text{T}$ | Muy baja (spam, HTML, duplicados) | Muy alto (repetición de plantillas) | $1.0\times$ (base) | Enorme desperdicio de FLOPs en ruido |
| **Web Heurística + Deduplicada** | C4, RefinedWeb, Dolma | $1\text{–}5\,\text{T}$ | Moderada; prosa limpia | Bajo-moderado | $\sim 1.5\text{–}2.0\times$ | Baja densidad STEM y razonamiento |
| **Web Filtrada por Clasificador** | FineWeb-Edu, DCLM-Baseline | $1.3\text{–}4\,\text{T}$ | Alta; fuerte contenido enciclopédico | Bajo | $\sim 3.0\text{–}4.0\times$ | Sesgo del clasificador poda nichos válidos |
| **Libros Curados + Sintéticos Verificados** | Serie Phi, matemáticas/código R1 | $0.1\text{–}2\,\text{T}$ (fase media/post) | Muy alta; lógica paso a paso densa | Muy bajo | $> 5.0\times$ en razonamiento | Disponibilidad de verificadores y diversidad |
| **Web Sintética Recursiva sin Filtro** | Reentrenamiento web autorreferente | Ilimitada | Colapsante (truncamiento de colas) | Baja diversidad / bucles | $< 0.5\times$ (retorno negativo) | Colapso estadístico irreversible de modelos |

> **Modo de fallo:** **Memorización Literal Amplificada por Duplicados y Fuga de Privacidad.** Carlini et al. y Lee et al. demostraron que la probabilidad de memorización crece superlinealmente con la frecuencia de duplicación: un fragmento repetido $100$ veces en el corpus tiene órdenes de magnitud más probabilidad de ser regurgitado textualmente que un pasaje único, exponiendo obras protegidas, claves de API y datos personales (PII) frente a ataques de extracción.

> **Modo de fallo:** **Contaminación Silenciosa de Benchmarks.** Incluso tras deduplicación por documento, preguntas de evaluación de MMLU, GSM8K o competencias de código se filtran en Common Crawl mediante blogs, repositorios GitHub y guías parafraseadas. La contaminación no detectada infla artificialmente las métricas sin mejorar la generalización real; la descontaminación estricta de $n$-gramas y los conjuntos privados dinámicos son obligatorios.

> **Modo de fallo:** **Homogeneización por Clasificadores de Calidad.** Filtrar agresivamente con un clasificador educativo destilado de un único LLM descarta sistemáticamente diálogos coloquiales válidos, dialectos de bajos recursos, ficción creativa y conocimiento cultural no anglosajón, logrando puntuaciones elevadas en exámenes pero menor amplitud en uso real.

### Fronteras Abiertas de Investigación

1. **Generación Sintética Anclada en Verificadores:** Acoplar modelos generativos con verificadores formales (demostradores como Lean, cajas de pruebas unitarias, simuladores físicos) purga las alucinaciones sintéticas, rompiendo la barrera del Colapso de Modelos al inyectar señal externa verificada.
2. **Selección Activa de Datos en Línea (RHO-1 / JEST):** Pasar del filtrado estático fuera de línea a puntuación por token durante el entrenamiento que descarta tokens ya dominados o ruido irreducible en cada lote, reduciendo los FLOPs de preentrenamiento entre $30\%$ y $50\%$.
3. **Atribución Escalable de Datos de Entrenamiento (TRAK / Funciones de Influencia):** Cuantificar el impacto contrafactual exacto de documentos individuales sobre las predicciones del modelo para auditoría de derechos de autor, valoración de datos y desaprendizaje dirigido.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Asignación Óptima en Cómputo de Chinchilla
Usando la ley paramétrica de Hoffmann et al. $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ con $A = 406.4$, $B = 410.7$, $\alpha = 0.34$ y $\beta = 0.28$, considere un presupuesto de cómputo $C = 6 \times 10^{23}\,\text{FLOPs}$ (es decir, $C / 6 = 10^{23}$).
1. Calcule los exponentes $a$ y $b$ y el prefactor $G$.
2. Calcule el número óptimo de parámetros $N_{\text{opt}}$, de tokens $D_{\text{opt}}$ y la razón óptima $D_{\text{opt}} / N_{\text{opt}}$.
3. ¿Por qué los modelos abiertos de producción de $8\text{B}$ parámetros entrenan intencionalmente con $15\,\text{T}$ tokens ($\sim 1{,}875$ tokens/parámetro) desviándose deliberadamente de $N_{\text{opt}}$?
:::solution
1. Aplicando las expresiones derivadas por multiplicadores de Lagrange:

$$
a = \frac{\beta}{\alpha + \beta} = \frac{0.28}{0.34 + 0.28} = \frac{0.28}{0.62} \approx 0.4516, \qquad b = \frac{\alpha}{\alpha + \beta} = \frac{0.34}{0.62} \approx 0.5484
$$

Calculando el prefactor $G$:

$$
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}} = \left(\frac{0.34 \times 406.4}{0.28 \times 410.7}\right)^{\frac{1}{0.62}} = \left(\frac{138.176}{114.996}\right)^{1.6129} \approx (1.2016)^{1.6129} \approx 1.344
$$

2. Para $C / 6 = 10^{23}$:

$$
N_{\text{opt}} = 1.344 \times (10^{23})^{0.4516} = 1.344 \times 10^{10.387} \approx 3.28 \times 10^{10} \text{ parámetros } (\approx 32.8\text{B})
$$

$$
D_{\text{opt}} = \frac{10^{23}}{3.28 \times 10^{10}} \approx 3.05 \times 10^{12} \text{ tokens } (\approx 3.05\text{T})
$$

La razón óptima en esta escala es $D_{\text{opt}} / N_{\text{opt}} \approx 93$ tokens/parámetro (con el ajuste simétrico $\alpha \approx \beta \approx 0.5$ se obtiene la regla clásica de $\sim 20$ tokens/parámetro).

3. Chinchilla minimiza exclusivamente los FLOPs de *entrenamiento* e ignora los FLOPs de *inferencia*. En un modelo desplegado a millones de usuarios, el cómputo total de ciclo de vida es $C_{\text{total}} = 6 N D + 2 N D_{\text{inf}}$. Cuando el volumen servido satisface $D_{\text{inf}} \gg 3 D$, sobreentrenar un modelo compacto de $8\text{B}$ en $15\,\text{T}$ tokens reduce drásticamente la latencia, la VRAM requerida y el coste global del ciclo de vida para un nivel dado de precisión.
:::

:::exercise Diseño de Bandas y Filas en MinHash LSH
Una tubería de deduplicación web emplea $m = 100$ funciones MinHash organizadas en $b = 20$ bandas de $r = 5$ filas cada una.
1. Calcule el umbral aproximado de inflexión de la curva S, $s^* = (1 / b)^{1/r}$.
2. Calcule la probabilidad exacta $P_{\text{cand}}(s)$ de que dos documentos colisionen en al menos una banda cuando su similitud verdadera de Jaccard es (a) $s = 0.80$ (casi-duplicado) y (b) $s = 0.25$ (par no relacionado).
3. Si repartimos los mismos $m = 100$ hashes en $b = 10$ bandas de $r = 10$ filas, ¿cómo cambian los falsos positivos y los falsos negativos?
:::solution
1. El umbral aproximado es:

$$
s^* = \left(\frac{1}{20}\right)^{1/5} = (0.05)^{0.2} \approx 0.549
$$

2. Usando $P_{\text{cand}}(s) = 1 - (1 - s^r)^b$:
- Para $s = 0.80$: $s^5 = 0.80^5 = 0.32768$, por lo que:

$$
P_{\text{cand}}(0.80) = 1 - (1 - 0.32768)^{20} = 1 - (0.67232)^{20} \approx 1 - 0.00035 = 0.99965 \text{ (99.97\% de sensibilidad)}
$$

- Para $s = 0.25$: $s^5 = 0.25^5 = 0.0009766$, por lo que:

$$
P_{\text{cand}}(0.25) = 1 - (1 - 0.0009766)^{20} \approx 20 \times 0.0009766 \approx 0.0193 \text{ (1.93\% de falsos candidatos)}
$$

3. Cambiar a $b = 10, r = 10$ eleva el umbral a $s^* = (0.1)^{0.1} \approx 0.794$. Los falsos positivos en $s = 0.25$ se desploman a $\approx 10 \times 0.25^{10} \approx 9.5 \times 10^{-6}$ (prácticamente cero), mientras la sensibilidad en $s = 0.80$ baja a $1 - (1 - 0.8^{10})^{10} \approx 0.679$ (más falsos negativos). Así, aumentar $r$ intercambia sensibilidad por precisión y velocidad de verificación.
:::

:::exercise Decaimiento Exacto de Varianza bajo Colapso de Modelos
En el modelo recursivo gaussiano 1D con tamaño de muestra $M = 100$ por generación y varianza inicial $\sigma_0^2 = 1.0$:
1. Calcule la varianza esperada exacta $\mathbb{E}[\hat{\sigma}_n^2]$ tras $n = 50$ y $n = 200$ generaciones de reemplazo sintético puro.
2. Calcule la varianza de la deriva de la media $\operatorname{Var}(\hat{\mu}_n)$ en $n = 200$.
3. ¿Cuántas generaciones $n_{1/2}$ transcurren hasta que la varianza esperada pierda la mitad de su dispersión original?
:::solution
1. Usando $\mathbb{E}[\hat{\sigma}_n^2] = \left(\frac{M-1}{M}\right)^n \sigma_0^2 = (0.99)^n$:
- En $n = 50$: $\mathbb{E}[\hat{\sigma}_{50}^2] = (0.99)^{50} \approx 0.6050$.
- En $n = 200$: $\mathbb{E}[\hat{\sigma}_{200}^2] = (0.99)^{200} \approx 0.1340$ (se pierde el $86.6\%$ de la dispersión original de la distribución).

2. La varianza de la media errante en $n = 200$ es:

$$
\operatorname{Var}(\hat{\mu}_{200}) = \sigma_0^2 \left[1 - (0.99)^{200}\right] \approx 1.0 \times (1 - 0.1340) = 0.8660
$$

El modelo individual ha colapsado a un pico estrecho ($\hat{\sigma}_{200}^2 \approx 0.134$) centrado en un punto aleatorio alejado de $\mu_0 = 0$.

3. Resolviendo $(0.99)^{n_{1/2}} = 0.5$:

$$
n_{1/2} = \frac{\ln(0.5)}{\ln(0.99)} \approx \frac{-0.69315}{-0.01005} \approx 69 \text{ generaciones}
$$

En general, para $M$ grande se cumple $n_{1/2} \approx M \ln 2 \approx 0.693 M$.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Broder, A. Z. (1997).** *On the Resemblance and Containment of Documents.* Proceedings of Compression and Complexity of SEQUENCES 1997, IEEE, pp. 21–29. Introduce los *shingles* y las firmas MinHash para aproximar la similitud de Jaccard en tiempo subcuadrático; constituye la piedra angular algorítmica de la deduplicación web a escala de petabytes.
2. **Indyk, P., & Motwani, R. (1998).** *Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality.* Proceedings of the 30th Annual ACM Symposium on Theory of Computing (STOC), pp. 604–613. Formaliza el *Locality-Sensitive Hashing* (LSH) y el análisis de curvas S por bandas, haciendo viable detectar documentos casi duplicados entre miles de millones de páginas sin comparaciones por pares.
3. **Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020).** *Scaling Laws for Neural Language Models.* OpenAI Technical Report. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361). Demuestra leyes de potencia suaves que enlazan pérdida de entropía cruzada, parámetros, datos y cómputo a lo largo de varios órdenes de magnitud, inaugurando el análisis predictivo de escala.
4. **Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022).** *Deduplicating Training Data Makes Language Models Better.* Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL), Vol. 1, pp. 8424–8445. [arXiv:2107.06499](https://arxiv.org/abs/2107.06499). Comprueba empíricamente que la deduplicación exacta y aproximada reduce la perplejidad, acelera la convergencia y disminuye hasta 10 veces la memorización literal del corpus.

### Sistemas Modernos, Escalamiento e Investigación en Seguridad

5. **Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022).** *Training Compute-Optimal Large Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 35. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556). El estudio Chinchilla demuestra que los modelos previos estaban severamente subentrenados y establece que parámetros y tokens únicos deben escalar proporcionalmente (cerca de 20 tokens por parámetro) para ser óptimos en cómputo.
6. **Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Tazi, N., Piktus, A., Pyysalo, S., Wolf, T., & Raffel, C. (2023).** *Scaling Data-Constrained Language Models.* Advances in Neural Information Processing Systems (NeurIPS), 36. Extiende las leyes de escala de Chinchilla a regímenes con datos finitos, demostrando que repetir datos hasta unas 4 épocas conserva casi todo su valor antes de sufrir rendimientos decrecientes exponenciales.
7. **Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024).** *AI Models Collapse When Trained on Recursively Generated Data.* Nature, 631, pp. 755–759. Demuestra analítica y empíricamente que sustituir textos humanos por salidas recursivas de modelos elimina las colas poco frecuentes de la distribución y produce colapso irreversible de varianza.
8. **Gerstgrasser, M., Schaeffer, R., Dey, A., Rafailov, R., Korbak, T., Sleight, H., Agrawal, R., Hughes, J., Pai, D. B., Gromov, A., Roberts, D., Yang, D., Donoho, D. L., & Koyejo, S. (2024).** *Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data.* Conference on Language Modeling (COLM). Demuestra que acumular datos sintéticos junto con el corpus real —en lugar de sobrescribirlo— evita la divergencia asintótica del error de prueba y estabiliza el entrenamiento iterativo.
9. **Xie, S. M., Pham, H., Dong, X., Du, N., Liu, H., Lu, Y., Liang, P., Le, Q. V., Ma, T., & Yu, A. W. (2023).** *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining.* Advances in Neural Information Processing Systems (NeurIPS), 36. Aplica optimización distribucionalmente robusta por grupos con un modelo auxiliar pequeño para aprender pesos óptimos de mezcla entre dominios, acelerando notablemente el preentrenamiento a gran escala.

### Libros de Texto, Benchmarks y Referencias de Ingeniería

10. **Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. (2024).** *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track. Documenta la ingeniería completa de un corpus abierto de 15 billones de tokens y del filtro educativo FineWeb-Edu, aportando ablaciones rigurosas sobre heurísticas, deduplicación y calidad.
11. **Soldaini, L., Kinney, R., Bhagia, A., Schwenk, D., Atkinson, D., Authur, R., ... & Lo, K. (2024).** *Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research.* Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), Vol. 1. Publica un corpus transparente de 3 billones de tokens junto con herramientas abiertas en Rust para anonimización de PII, filtrado de toxicidad y deduplicación reproducible.
12. **Leskovec, J., Rajaraman, A., & Ullman, J. D. (2020).** *Mining of Massive Datasets* (3rd ed.). Cambridge University Press. Texto clásico de posgrado que desarrolla con rigor *shingling*, MinHash, curvas S de LSH, filtros de Bloom y algoritmos de flujo empleados directamente en la curación de corpus masivos.

