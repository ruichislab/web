# Embeddings, Espacios Vectoriales Contrastivos y Búsqueda Aproximada de Vecinos Más Cercanos

¿Cómo sabe un buscador moderno que *"cómo arreglar una llave que gotea"* y *"reparar un grifo de cocina con fuga"* significan exactamente lo mismo aunque apenas compartan una sola palabra? El secreto son los ***embeddings***: convertir palabras, frases, imágenes o canciones en coordenadas dentro de un gigantesco **mapa GPS de ideas**, donde las cosas con significados parecidos viven en el mismo vecindario. Partiendo de esa intuición visual y directa, esta lección avanza hacia la teoría y la ingeniería de posgrado de los espacios vectoriales densos —donde los bicodificadores neuronales moldean variedades métricas sobre la hiperesfera unitaria $\mathbb{S}^{d-1}$ mediante maximización contrastiva de información mutua, y las estructuras de Búsqueda Aproximada de Vecinos Más Cercanos (ANN) como grafos navegables (HNSW, Vamana) y compresión por subespacios (Cuantización por Producto y Binaria) permiten consultar miles de millones de vectores en milisegundos.

> **Idea clave:** La recuperación semántica moderna desacopla el aprendizaje de representaciones de la geometría de búsqueda en dos problemas acoplados: el **aprendizaje métrico contrastivo** moldea una variedad hiperesférica isotrópica maximizando alineamiento y uniformidad, mientras la **indexación ANN sublineal** intercambia una pérdida mínima y acotada de *recall* por ganancias de varios órdenes de magnitud en ancho de banda de memoria y latencia.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Las computadoras no "sienten" lo que significan las palabras: para una máquina cruda, **"perro"** y **"cachorro"** parecen tan distintos entre sí como **"perro"** y **"refrigerador"**, porque sus letras no coinciden. Los buscadores antiguos solo revisaban coincidencias exactas de texto; así, si escribías *"vuelos baratos"* y una página decía *"pasajes aéreos económicos"*, el buscador podía pasarla por alto por completo.

Los ***embeddings*** resuelven este problema construyendo un gigantesco **mapa GPS del significado**. Así como un mapa urbano le asigna a cada cafetería y parque una latitud y longitud para saber al instante qué lugares están cerca, un modelo de embeddings le asigna a cada frase, foto o canción una lista de coordenadas en un gran mapa de ideas. En este mapa, **"perro"** y **"cachorro"** viven puerta con puerta, **"gato"** y **"gatito"** están cruzando la calle en el barrio de Mascotas, y **"refrigerador"** vive a kilómetros de distancia en el distrito de Electrodomésticos.

Una vez que cada elemento tiene su alfiler en este mapa, buscar por significado se vuelve sorprendentemente sencillo: clavas un alfiler en la pregunta del usuario y recoges los alfileres más cercanos.

### Cómo Funciona en 3 Pasos Simples

1. **Convertir cada elemento en coordenadas GPS de significado.** Un modelo de embeddings lee una frase (o analiza una imagen) y devuelve una lista de números que marca su ubicación en el mapa de ideas, capturando tema, tono, intención y contexto a la vez.
2. **Acercar a los amigos y separar a los desconocidos (Entrenar el mapa).** ¿Cómo aprende el modelo a trazar un buen mapa? Durante el entrenamiento observa millones de pares relacionados (como una pregunta y su mejor respuesta) junto con ejemplos ajenos. Suavemente acerca los pares que van juntos y empuja lejos a los que no tienen relación, hasta que todo el mapa forma vecindarios limpios y bien distribuidos.
3. **Usar autopistas rápidas para encontrar a los vecinos más cercanos.** Imagina buscar en un mapa con mil millones de alfileres: medir la distancia uno por uno sería eterno. En su lugar, las bases de datos vectoriales construyen **atajos jerárquicos** —como pasar de autopistas nacionales a avenidas urbanas y luego a calles locales— para ubicar casi con exactitud a los vecinos más cercanos en unos pocos milisegundos.

### Ejemplo de la Vida Real

Piensa en cómo tu aplicación de música recomienda la siguiente canción, o cómo buscas *"atardecer en la playa"* en la galería de tu teléfono aunque jamás le pusiste etiquetas manuales a tus fotos.

Tu teléfono no depende de nombres de archivo como `IMG_4821.jpg`. En cambio, coloca tanto tus fotografías como tu frase de búsqueda sobre el **mismo mapa GPS de significado**. Todas las fotos con cielos dorados, olas y arena caen juntas en el rincón de "atardecer costero". Al escribir *"atardecer en la playa"*, tu consulta aterriza justo en ese vecindario y el teléfono te muestra al instante las fotos más cercanas.

### Lo Que Acabas de Aprender

- **Los embeddings son coordenadas GPS para el significado:** Transforman palabras, documentos o imágenes en ubicaciones dentro de un mapa compartido donde las ideas afines quedan juntas.
- **La cercanía en el mapa equivale a similitud de ideas:** Buscar por significado ya no exige repetir las mismas palabras exactas, sino encontrar los vecinos más próximos al punto de consulta.
- **Los índices inteligentes hacen instantánea la búsqueda masiva:** En lugar de revisar cada documento uno por uno, las rutas rápidas aterrizan en el vecindario correcto en milisegundos.

:::quickcheck ¿Por qué el mapa encontró la respuesta sin ninguna palabra repetida?
Un cliente escribe en el buscador de soporte: *"Me cobraron dos veces en la tarjeta esta mañana."* El artículo de ayuda de la empresa se titula *"Cómo resolver cargos duplicados en tu estado de cuenta."* Un buscador básico por palabras clave no lo coloca primero, pero un buscador con embeddings sí. ¿Por qué?
:::answer
Porque el buscador básico revisa coincidencias exactas de letras y apenas encuentra palabras iguales entre ambas frases. En cambio, un modelo de embeddings ubica ambas expresiones en el mismo vecindario de "doble cobro accidental" en su mapa de significado, por lo que sus coordenadas quedan pegadas y devuelve el artículo correcto de inmediato.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La semántica en espacios vectoriales nació con la hipótesis distribucional (Harris, 1954; Firth, 1957) —las palabras que aparecen en contextos similares comparten significado— operacionalizada en el Análisis Semántico Latente (Deerwester et al., 1990) mediante Descomposición en Valores Singulares truncada de matrices término-documento. Mikolov et al. (2013) y Pennington et al. (2014) sustituyeron las factorizaciones globales dispersas por incrustaciones neuronales densas (Word2Vec *Skip-gram* con muestreo negativo y GloVe), revelando estructura analógica lineal en $\mathbb{R}^d$.

Los vectores estáticos colapsaban palabras polisémicas en un solo punto. Los codificadores Transformer contextuales (BERT, RoBERTa) resolvieron la ambigüedad, y Reimers & Gurevych (2019) junto con Karpukhin et al. (2020, DPR) demostraron que agrupar representaciones Transformer bajo entrenamiento contrastivo de doble codificador supera a BM25 en recuperación semántica de dominio abierto. Avances posteriores unificaron texto e imagen en espacios hiperesféricos compartidos (CLIP, Radford et al., 2021), introdujeron interacción tardía a nivel de token (ColBERT, Khattab & Zaharia, 2020) y habilitaron el truncamiento elástico de dimensiones mediante *Matryoshka Representation Learning* (Kusupati et al., 2022). Paralelamente, la indexación vectorial superó el colapso de los árboles espaciales en alta dimensión mediante Cuantización por Producto (Jégou et al., 2011), grafos *Hierarchical Navigable Small World* (Malkov & Yashunin, 2020) y grafos Vamana optimizados para SSD (DiskANN).

Formalmente, dado un espacio de entradas $\mathcal{X}$ y un corpus $\mathcal{C} = \{x_1, \dots, x_N\} \subset \mathcal{X}$, el problema de representación y recuperación consiste en:

1. Aprender un codificador $f_\theta: \mathcal{X} \to \mathbb{S}^{d-1}$ (o codificadores duales $f_{\theta_q}, f_{\theta_d}$) tal que los pares relevantes $(q, d^+)$ maximicen la similitud $s(f_{\theta_q}(q), f_{\theta_d}(d^+))$ respecto a pares no relevantes $(q, d^-)$.
2. Construir un índice $\mathcal{I}(\mathcal{C})$ que, para cualquier consulta $\mathbf{q} \in \mathbb{R}^d$, aproxime el conjunto exacto de los $k$ vecinos más cercanos $\mathcal{R}_k^*(\mathbf{q}) = \operatorname{arg\,top\text{-}}k_{i \in \{1,\dots,N\}} s(\mathbf{q}, \mathbf{v}_i)$ en tiempo sublineal $o(N d)$ maximizando $\text{Recall@}k = \frac{|\hat{\mathcal{R}}_k(\mathbf{q}) \cap \mathcal{R}_k^*(\mathbf{q})|}{k}$.

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $f_\theta(x)$ | $\mathbb{R}^d$ o $\mathbb{S}^{d-1}$ | Función neuronal de incrustación que proyecta $x$ a dimensión $d$ |
| $\mathbf{q}, \mathbf{k}^+, \mathbf{k}_j^-$ | $\mathbb{S}^{d-1}$ | Vectores unitarios de consulta, clave positiva y $j$-ésima clave negativa |
| $\tau$ | $\mathbb{R}_{>0}$ | Hiperparámetro de temperatura en el softmax contrastivo |
| $B$ | $\mathbb{Z}_{>1}$ | Tamaño de lote contrastivo ($1$ positivo y $B-1$ negativos) |
| $N, d$ | $\mathbb{Z}_{>0}$ | Cardinalidad del corpus y dimensionalidad del *embedding* |
| $M, ef_{\text{search}}$ | $\mathbb{Z}_{>0}$ | Máximo de aristas por nodo en HNSW y ancho de haz de búsqueda |
| $M_{\text{pq}}, K^*$ | $\mathbb{Z}_{>0}$ | Número de subespacios PQ y centroides por subespacio ($2^b$) |
| $\mathbf{c}_{m, k}$ | $\mathbb{R}^{d / M_{\text{pq}}}$ | $k$-ésimo centroide del $m$-ésimo subespacio de Cuantización por Producto |
| $S_{\text{MaxSim}}(Q, D)$ | $\mathbb{R}$ | Puntuación de relevancia por interacción tardía multivector (ColBERT) |

### Equivalencia Métrica Hiperesférica: Coseno, Producto Interno y $\ell_2$

> **Definición:** Para vectores no nulos $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$, la **similitud coseno** es $\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$. Proyectar todos los vectores sobre la hiperesfera unitaria $\mathbb{S}^{d-1} = \{\mathbf{z} \in \mathbb{R}^d : \|\mathbf{z}\|_2 = 1\}$ mediante $\hat{\mathbf{u}} = \mathbf{u}/\|\mathbf{u}\|_2$ induce una equivalencia monótona exacta entre Similitud Coseno, Producto Interno y Distancia Euclidiana al Cuadrado:
> $$
> \|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|_2^2 = \|\hat{\mathbf{u}}\|_2^2 + \|\hat{\mathbf{v}}\|_2^2 - 2\hat{\mathbf{u}}^\top \hat{\mathbf{v}} = 2\big(1 - \cos(\mathbf{u}, \mathbf{v})\big)
> $$

Cuando los vectores **no** están normalizados, la Búsqueda de Máximo Producto Interno (MIPS, $\arg\max_i \mathbf{q}^\top \mathbf{v}_i$) difiere esencialmente de la búsqueda euclidiana: el producto interno no constituye una métrica (viola la desigualdad triangular y la automaximalidad, pues $\|\mathbf{v}\|_2 > \|\mathbf{q}\|_2$ permite $\mathbf{q}^\top \mathbf{v} > \mathbf{q}^\top \mathbf{q}$). En sistemas de recomendación las normas codifican deliberadamente popularidad; en recuperación semántica textual, normalizar sobre $\mathbb{S}^{d-1}$ elimina sesgos espurios de longitud y reduce la similitud coseno a productos punto SIMD ultrarrápidos.

### Pérdida Contrastiva InfoNCE, Información Mutua y Alineamiento-Uniformidad

Los modelos modernos de *embeddings* (E5, BGE, OpenAI text-embedding, CLIP) se entrenan mediante la pérdida **InfoNCE** sobre un lote de $B$ pares positivos $\{(\mathbf{q}_i, \mathbf{k}_i^+)\}_{i=1}^B$ complementados con negativos del lote y negativos difíciles minados:

$$
\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp\!\big(\mathbf{q}_i^\top \mathbf{k}_i^+ / \tau\big)}{\exp\!\big(\mathbf{q}_i^\top \mathbf{k}_i^+ / \tau\big) + \sum_{j \ne i} \exp\!\big(\mathbf{q}_i^\top \mathbf{k}_j^+ / \tau\big)}
$$

> **Teorema (Cota de Información Mutua de InfoNCE y Descomposición Hiperesférica):** Sean $(Q, K)$ variables aleatorias conjuntas con $B - 1$ negativos independientes muestreados de la marginal $p(K)$. Entonces InfoNCE acota inferiormente la información mutua $I(Q; K)$:
> $$
> I(Q; K) \ge \log(B) - \mathcal{L}_{\text{InfoNCE}}
> $$
> Además, Wang e Isola (2020) demostraron que en el límite asintótico $B \to \infty$, $\mathcal{L}_{\text{InfoNCE}} - \log B$ se descompone en dos propiedades geométricas sobre $\mathbb{S}^{d-1}$:
> $$
> \lim_{B \to \infty} \big(\mathcal{L}_{\text{InfoNCE}} - \log B\big) = \underbrace{-\frac{1}{\tau}\,\mathbb{E}_{(q, k^+)} \big[\mathbf{q}^\top \mathbf{k}^+\big]}_{\text{Alineamiento}} + \underbrace{\mathbb{E}_{q}\left[\log \mathbb{E}_{k^-} \!\left[\exp\!\left(\frac{\mathbf{q}^\top \mathbf{k}^-}{\tau}\right)\right]\right]}_{\text{Uniformidad}}
> $$

*Interpretación.* El alineamiento junta los pares positivos para lograr invarianza frente a paráfrasis o cambios de modalidad; la uniformidad empuja los vectores hacia una distribución uniforme sobre $\mathbb{S}^{d-1}$ (maximizando la entropía diferencial) para prevenir el colapso dimensional. La temperatura $\tau$ regula la dureza de los negativos: valores bajos ($\tau \in [0.02, 0.07]$) concentran el gradiente casi exclusivamente en los falsos positivos más cercanos a la frontera de decisión.

### Representaciones Matryoshka e Interacción Tardía (ColBERT)

Los *embeddings* densos convencionales fijan una dimensión rígida $d$. **Matryoshka Representation Learning (MRL)** optimiza una suma anidada de pérdidas contrastivas sobre prefijos dimensionales $m \in \mathcal{M} = \{64, 128, 256, 512, 1024\}$:

$$
\mathcal{L}_{\text{MRL}}(\theta) = \sum_{m \in \mathcal{M}} c_m \, \mathcal{L}_{\text{InfoNCE}}\!\left(\frac{f_\theta(\cdot)_{1:m}}{\|f_\theta(\cdot)_{1:m}\|_2}\right)
$$

Esto concentra la semántica de grano grueso en las primeras coordenadas, permitiendo truncar vectores $4\times$–$8\times$ en producción con mínima pérdida de *recall*. En el extremo opuesto, cuando un solo vector de dimensión $d$ resulta insuficiente para documentos multifacéticos, **ColBERT** conserva un vector normalizado por token ($\mathbf{Q} \in \mathbb{R}^{|Q| \times d_{\text{tok}}}$, $\mathbf{D} \in \mathbb{R}^{|D| \times d_{\text{tok}}}$) y evalúa relevancia mediante **interacción tardía MaxSim**:

$$
S_{\text{MaxSim}}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \; \mathbf{q}_i^\top \mathbf{d}_j
$$

### Teoría de ANN Sublineal: HNSW y Cuantización por Producto (PQ)

**1. Grafos Hierarchical Navigable Small World (HNSW):** HNSW construye una jerarquía multicapa de grafos de proximidad que generaliza las *skip lists* probabilísticas unidimensionales. Al insertar un vector $\mathbf{v}$, su capa máxima $\ell$ se muestrea de una distribución geométrica exponencialmente decreciente:

$$
\ell = \left\lfloor -\ln\big(\operatorname{unif}(0, 1)\big) \cdot m_L \right\rfloor, \qquad m_L = \frac{1}{\ln(M)}
$$

Las capas superiores dispersas contienen enlaces de largo alcance ("autopistas" para enrutamiento grueso); la capa $0$ aloja los $N$ vectores con hasta $2M$ vecinos cercanos elegidos mediante una heurística de diversidad angular. La búsqueda desciende vorazmente hasta la capa $1$ con haz $1$, y ejecuta búsqueda *best-first* en la capa $0$ manteniendo $ef_{\text{search}}$ candidatos activos.

**2. Cuantización por Producto (PQ) y Cálculo Asimétrico de Distancias (ADC):** PQ particiona $\mathbf{x} \in \mathbb{R}^d$ en $M_{\text{pq}}$ subvectores disjuntos $\mathbf{x}^{(m)} \in \mathbb{R}^{d/M_{\text{pq}}}$, entrenando un diccionario $k$-medias $\mathcal{C}_m = \{\mathbf{c}_{m, 1}, \dots, \mathbf{c}_{m, K^*}\}$ independiente por subespacio (habitualmente $K^* = 256 = 2^8$, codificado en 1 byte). Cada vector del corpus se comprime a una tupla de $M_{\text{pq}}$ bytes $(i_1, \dots, i_{M_{\text{pq}}})$, reduciendo la memoria FP32 en un factor $\frac{4d}{M_{\text{pq}}}$. Dada una consulta *sin cuantizar* $\mathbf{q}$, **ADC** precalcula una pequeña tabla de consulta $T[m, k] = \|\mathbf{q}^{(m)} - \mathbf{c}_{m, k}\|_2^2$ en $O(K^* d)$ y aproxima la distancia a cualquier vector comprimido $\tilde{\mathbf{x}}$ con solo $M_{\text{pq}}$ sumas en tabla:

$$
\|\mathbf{q} - \tilde{\mathbf{x}}\|_2^2 \approx \sum_{m=1}^{M_{\text{pq}}} T\big[m,\, i_m(\mathbf{x})\big]
$$

### Complejidad Asintótica

* **Barrido Plano Exacto:** Tiempo de consulta $O(N d)$, memoria $4 N d$ bytes (FP32).
* **IVF-Flat ($n_{\text{list}} \approx \sqrt{N}$ clústeres de Voronoi, sondeando $n_{\text{probe}}$):** Tiempo $O(n_{\text{list}} d + \frac{n_{\text{probe}}}{n_{\text{list}}} N d)$, memoria $4 N d$ bytes.
* **IVF-PQ ($M_{\text{pq}}$ subdiccionarios de tamaño $K^*$):** Tiempo $O(n_{\text{list}} d + K^* d + \frac{n_{\text{probe}}}{n_{\text{list}}} N M_{\text{pq}})$, memoria $N M_{\text{pq}}$ bytes (compresión típica de $32\times$–$64\times$).
* **HNSW:** Complejidad esperada de búsqueda $O(ef_{\text{search}} \cdot M \cdot d \cdot \log N)$ bajo condiciones de mundo pequeño navegable; memoria $O(N(b_{\text{vec}} d + 8 M))$ bytes incluyendo listas de adyacencia (la capa 0 almacena hasta $2M$ identificadores uint32).

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Los motores de búsqueda vectorial en producción (FAISS, Qdrant, Milvus, Vespa, pgvectorscale) están fundamentalmente **limitados por el ancho de banda de memoria** y no por cómputo aritmético: leer 10 millones de vectores FP32 de dimensión 1024 exige transferir 40 GB por consulta. Por ello, las arquitecturas productivas implementan un **embudo en dos etapas**: (1) recorrer en RAM un grafo HNSW o DiskANN usando vectores fuertemente comprimidos (cuantización escalar INT8, PQ o cuantización binaria de 1 bit evaluada con instrucciones SIMD `VPOPCNTDQ` de distancia de Hamming) recuperando $R \cdot k$ candidatos ($R \in [4, 20]$), y (2) reevaluar esos $R \cdot k$ candidatos con vectores FP16/FP32 exactos leídos desde NVMe SSD o archivos mapeados en memoria.

A continuación se presenta una implementación de referencia en PyTorch y NumPy para entrenamiento contrastivo Matryoshka InfoNCE y un cuantizador por producto con búsqueda ADC vectorizada.

```python
import numpy as np
import torch
import torch.nn.functional as F
from typing import Sequence, Tuple


def matryoshka_infonce_loss(
    queries: torch.Tensor,          # [B, D] embeddings de consulta sin normalizar
    positives: torch.Tensor,        # [B, D] embeddings de claves positivas sin normalizar
    dims: Sequence[int] = (64, 128, 256, 512),
    tau: float = 0.05,
) -> torch.Tensor:
    """Pérdida simétrica Matryoshka InfoNCE sobre prefijos dimensionales anidados."""
    B, D = queries.shape
    labels = torch.arange(B, device=queries.device)  # [B] coincidencias en diagonal
    total_loss = queries.new_tensor(0.0)

    for m in dims:
        assert m <= D, f"Dimensión Matryoshka {m} excede dimensión {D}"
        q_m = F.normalize(queries[:, :m].float(), p=2, dim=-1)    # [B, m] en S^{m-1}
        k_m = F.normalize(positives[:, :m].float(), p=2, dim=-1)  # [B, m] en S^{m-1}

        logits = (q_m @ k_m.T) / tau                              # [B, B]
        loss_q2k = F.cross_entropy(logits, labels)
        loss_k2q = F.cross_entropy(logits.T, labels)
        total_loss = total_loss + 0.5 * (loss_q2k + loss_k2q)

    return total_loss / len(dims)


class ProductQuantizerADC:
    """Cuantización por Producto con tablas de consulta ADC (Asymmetric Distance)."""

    def __init__(self, centroids: np.ndarray):
        # centroids: [M_pq, K, d_sub] float32 aprendidos con k-medias por subespacio
        self.centroids = centroids.astype(np.float32)
        self.M_pq, self.K, self.d_sub = centroids.shape
        self.d = self.M_pq * self.d_sub

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Comprime vectores [N, d] float32 a códigos [N, M_pq] uint8."""
        N = vectors.shape[0]
        sub = vectors.reshape(N, self.M_pq, self.d_sub)           # [N, M_pq, d_sub]
        codes = np.empty((N, self.M_pq), dtype=np.uint8)
        for m in range(self.M_pq):
            # Distancias L2 al cuadrado entre [N, d_sub] y [K, d_sub]
            x = sub[:, m, :]                                      # [N, d_sub]
            c = self.centroids[m]                                 # [K, d_sub]
            dists = (
                np.sum(x * x, axis=1, keepdims=True)
                + np.sum(c * c, axis=1, keepdims=True).T
                - 2.0 * (x @ c.T)
            )                                                     # [N, K]
            codes[:, m] = np.argmin(dists, axis=1).astype(np.uint8)
        return codes                                              # [N, M_pq]

    def search_adc(
        self,
        query: np.ndarray,          # [d] float32 consulta exacta sin cuantizar
        codes: np.ndarray,          # [N, M_pq] códigos uint8 de la base de datos
        top_k: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Puntúa N vectores comprimidos mediante O(M_pq) lecturas en tabla por ítem."""
        q_sub = query.reshape(self.M_pq, self.d_sub)              # [M_pq, d_sub]
        # Precalcular tabla de consulta [M_pq, K] de distancias cuadráticas
        diff = self.centroids - q_sub[:, None, :]                 # [M_pq, K, d_sub]
        lut = np.sum(diff * diff, axis=-1)                        # [M_pq, K]

        # Sumar M_pq distancias para los N ítems sin descomprimir vectores
        subspace_idx = np.arange(self.M_pq)[None, :]              # [1, M_pq]
        approx_dists = lut[subspace_idx, codes].sum(axis=1)       # [N]

        idx = np.argpartition(approx_dists, top_k)[:top_k]        # Selección parcial O(N)
        order = idx[np.argsort(approx_dists[idx])]
        return order, approx_dists[order]
```

**Notas de Ingeniería en Producción:**
* **Normalización y Logits en FP32:** Ejecute siempre `F.normalize` y la matriz de similitud `q @ k.T / tau` en FP32. Con $\tau = 0.02$, los logits abarcan $[-50, 50]$, induciendo desbordamiento o ruido de cuantización grave en FP16.
* **Recolección Distribuida de Negativos:** Dado que la cota de información mutua de InfoNCE crece como $\log B$, el entrenamiento multi-GPU utiliza `all_gather` con preservación de gradiente (`GradCache` o `torch.distributed.nn.all_gather`) para ampliar los negativos del lote de $B$ a $W \cdot B$ en $W$ GPUs.
* **Cuantización Binaria + Reevaluación:** Sustituir FP32 por $\operatorname{sign}(\mathbf{v}) \in \{0, 1\}^d$ reduce vectores de 1024 dimensiones de 4.096 bytes a 128 bytes ($32\times$). Combinada con sobremuestreo $10\times$ y reevaluación exacta en FP16, alcanza habitualmente Recall@10 superior al 95% en modelos isotrópicos de alta dimensión ($d \ge 1024$).

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

| Arquitectura de Índice | RAM para 10M × 1024-d | Complejidad de Consulta | Recall@10 Típico | Inserciones / Borrados | Régimen Óptimo en Producción |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Flat (FP32 Exacto)** | ~41.0 GB | $O(N d)$ | 100.0% | Instantáneos | Corpus pequeños ($N < 10^5$) o evaluación exacta |
| **IVF-Flat (FP16)** | ~20.5 GB | $O(n_{\text{list}} d + \frac{n_{\text{probe}}}{n_{\text{list}}} N d)$ | 95–99% | Sencillos (añadir a clúster) | Escala media con consumo de memoria predecible |
| **IVF-PQ ($M_{\text{pq}}=128$, 8 bits)** | ~1.3 GB | $O(n_{\text{list}} d + K^* d + \frac{n_{\text{probe}}}{n_{\text{list}}} N M_{\text{pq}})$ | 80–92% (96%+ con rescore) | Exige reagrupación periódica | Escala de miles de millones con RAM acotada |
| **HNSW (FP16 / SQ8)** | ~23 GB (FP16) / ~13 GB (SQ8) | $O(ef \cdot M \cdot d \cdot \log N)$ | 96–99.5% | Inserción rápida; borrado lógico | RAG productivo de baja latencia (<5 ms p99) y alto *recall* |
| **DiskANN (Vamana + PQ)** | ~1.5 GB RAM + ~22 GB NVMe | $O(L_{\text{beam}} \cdot R \cdot \text{E/S SSD})$ | 95–98% | Soportados (FreshDiskANN) | Corpus de 100M–1B vectores rentables sobre SSD NVMe |
| **HNSW Binario + Rescore** | ~3.0 GB RAM (+ FP16 en SSD) | $O(ef \cdot M \cdot \frac{d}{64} \log N)$ | 94–97% (sobremuestreo $10\times$) | Igual que HNSW | Plataformas SaaS multi-inquilino con $d \ge 1024$ |

> **Modo de fallo:** **Anisotropía y Efecto de Cono Representacional.** Ethayarajh (2019) demostró que los estados ocultos crudos de modelos de lenguaje autorregresivos o enmascarados no llenan $\mathbb{S}^{d-1}$ de forma isotrópica, sino que colapsan en un cono estrecho donde oraciones no relacionadas exhiben similitud coseno $> 0.8$. Indexar directamente *embeddings* de LLMs sin adaptación contrastiva destruye el *recall* de ANN. El ajuste con InfoNCE (presión de uniformidad) o blanqueamiento posentrenamiento restaura la isotropía.

> **Modo de fallo:** **Fenómeno de *Hubness* en Alta Dimensión.** Conforme crece $d$, la distribución del número de veces que un punto aparece entre los $k$ vecinos más cercanos de otros vectores se vuelve fuertemente asimétrica hacia la derecha (Radovanović et al., 2010). Una fracción diminuta de vectores "concentradores" (*hubs*) —usualmente pasajes genéricos cercanos al centroide de la variedad— contaminan los resultados top-$k$ de consultas no relacionadas. El escalado local de similitud cruzada (CSLS) penaliza estos concentradores restando la similitud media de cada vector con su propio vecindario de tamaño $K$: $\operatorname{CSLS}(\mathbf{q}, \mathbf{v}) = 2\cos(\mathbf{q}, \mathbf{v}) - r_T(\mathbf{q}) - r_S(\mathbf{v})$.

> **Modo de fallo:** **Desconexión de Grafos HNSW bajo Filtros de Metadatos.** Las consultas productivas combinan búsqueda vectorial con predicados estructurados (p. ej., `tenant_id = 42 AND fecha >= '2026-01-01'`). El posfiltrado falla drásticamente cuando la selectividad es baja (un 0.5% de filas válidas deja vacíos los 100 primeros candidatos sin filtrar). Por el contrario, el prefiltrado ingenuo durante el recorrido de HNSW fragmenta la conectividad del grafo atrapando la búsqueda voraz en callejones sin salida. Los motores productivos lo resuelven con **planificadores conscientes de cardinalidad**: conmutan a barrido filtrado sobre índice invertido bajo un umbral de selectividad (<1–2%), particionan subgrafos por inquilino o emplean recorridos de dos saltos conscientes de predicados (ACORN).

**Fronteras Abiertas de Investigación:** La investigación actual examina **cotas teóricas de expresividad de vectores únicos** (mostrando que el producto interno de dimensión fija $d$ no puede representar combinaciones arbitrarias de intersecciones multidocumento más allá de rango $d$), **recuperación visual multivector de documentos** (ColPali / ColQwen aplicando MaxSim de ColBERT directamente sobre parches de páginas PDF sin OCR frágil) e **índices unificados disperso-densos** que fusionan expansión léxica neuronal (SPLADE) con vectores Matryoshka.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Ponderación del Gradiente por Temperatura en Negativos Difíciles de InfoNCE
Considere una consulta $\mathbf{q} \in \mathbb{S}^{d-1}$ con clave positiva $\mathbf{k}^+$ y $B - 1$ claves negativas $\{\mathbf{k}_j^-\}_{j=1}^{B-1}$, todas sobre $\mathbb{S}^{d-1}$. Sean $s^+ = \mathbf{q}^\top \mathbf{k}^+$, $s_j^- = \mathbf{q}^\top \mathbf{k}_j^-$ y las probabilidades softmax:
$$
p^+ = \frac{\exp(s^+ / \tau)}{Z}, \qquad p_j^- = \frac{\exp(s_j^- / \tau)}{Z}, \qquad Z = \exp(s^+ / \tau) + \sum_{j=1}^{B-1} \exp(s_j^- / \tau)
$$
Calcule el gradiente exacto $\nabla_{\mathbf{q}} \mathcal{L}_{\text{InfoNCE}}$ (antes de proyectar al espacio tangente de $\mathbb{S}^{d-1}$) y explique cuantitativamente cómo reducir $\tau \to 0^+$ concentra la optimización sobre los negativos difíciles.
:::solution
Escribimos la pérdida para una consulta como $\mathcal{L} = -\frac{s^+}{\tau} + \log Z$. Diferenciando respecto a $\mathbf{q}$ por la regla de la cadena ($\nabla_{\mathbf{q}} s^+ = \mathbf{k}^+$ y $\nabla_{\mathbf{q}} s_j^- = \mathbf{k}_j^-$):

$$
\begin{aligned}
\nabla_{\mathbf{q}} \mathcal{L} &= -\frac{1}{\tau}\,\mathbf{k}^+ + \frac{1}{Z} \left( \frac{1}{\tau}\exp(s^+/\tau)\,\mathbf{k}^+ + \sum_{j=1}^{B-1} \frac{1}{\tau}\exp(s_j^-/\tau)\,\mathbf{k}_j^- \right) \\
&= -\frac{1}{\tau}(1 - p^+)\,\mathbf{k}^+ + \frac{1}{\tau}\sum_{j=1}^{B-1} p_j^- \,\mathbf{k}_j^-
\end{aligned}
$$

Obsérvese que $\sum_{j=1}^{B-1} p_j^- = 1 - p^+$. Así, el gradiente repulsivo aleja $\mathbf{q}$ de una combinación convexa de los negativos ponderada por sus pesos softmax relativos $w_j = \frac{p_j^-}{\sum_r p_r^-} = \frac{\exp(s_j^- / \tau)}{\sum_r \exp(s_r^- / \tau)}$. Conforme $\tau \to 0^+$, $w_j$ converge a una delta de Dirac concentrada en $j^* = \arg\max_j s_j^-$ (el negativo más difícil). Aunque esto afila la separación fina, elegir $\tau$ demasiado pequeño desestabiliza el entrenamiento ante cualquier falso negativo en el lote, ya que un solo negativo mal etiquetado domina todo el gradiente repulsivo.
:::

:::exercise Ingeniería de Memoria para 100 Millones de Embeddings de Dimensión 1536
Un motor de búsqueda en producción debe indexar $N = 10^8$ vectores unitarios de dimensión $d = 1536$. Calcule la huella exacta de memoria bruta (en GB, usando $1\text{ GB} = 10^9\text{ bytes}$) para:
1. Almacenamiento exacto Flat en FP32.
2. Grafo HNSW en memoria con vectores FP16 y $M = 16$ (asumiendo que la capa 0 guarda $2M = 32$ IDs uint32 de 4 bytes por nodo y las capas superiores añaden un overhead $\approx 1/(M-1)$).
3. Cuantización por Producto con $M_{\text{pq}} = 96$ subespacios y $K^* = 256$ centroides por subespacio (códigos de 8 bits), más el tamaño del propio diccionario de centroides.
:::solution
1. **Flat FP32 exacto (4 bytes/flotante):**
   $$
   \text{RAM}_{\text{Flat}} = 10^8 \times 1536 \times 4\text{ bytes} = 6.144 \times 10^{11}\text{ bytes} = 614.4\text{ GB}
   $$

2. **HNSW (vectores FP16 + listas de adyacencia, $M = 16$):**
   * Vectores FP16 (2 bytes/flotante): $10^8 \times 1536 \times 2 = 307.2\text{ GB}$.
   * Enlaces de capa 0 ($2M = 32$ IDs uint32 $\times 4\text{ bytes} = 128\text{ bytes/nodo}$): $10^8 \times 128 = 12.8\text{ GB}$.
   * Sobrecarga de capas superiores ($\approx \frac{M \times 4}{M - 1} \approx 4.27\text{ bytes/nodo}$): $\approx 0.43\text{ GB}$.
   * **Total HNSW-FP16:** $\approx 320.4\text{ GB}$ (requiriendo un clúster distribuido de RAM).

3. **Cuantización por Producto ($M_{\text{pq}} = 96$, $K^* = 256$, $d_{\text{sub}} = 1536 / 96 = 16$):**
   * Códigos comprimidos ($1\text{ byte/subespacio} \implies 96\text{ bytes/vector}$):
     $$
     10^8 \times 96\text{ bytes} = 9.6\text{ GB}
     $$
   * Almacenamiento del diccionario ($M_{\text{pq}} \times K^* \times d_{\text{sub}}$ flotantes FP32):
     $$
     96 \times 256 \times 16 \times 4\text{ bytes} = 1{,}572{,}864\text{ bytes} \approx 1.57\text{ MB}
     $$
   * **Total PQ:** $\approx 9.60\text{ GB}$ — una **compresión de $64\times$** frente a Flat FP32, capaz de residir en un único servidor estándar combinado con reevaluación exacta en NVMe.
:::

:::exercise Concentración de Productos Internos en la Hiperesfera de Alta Dimensión
Suponga que dos vectores $\mathbf{u}, \mathbf{v}$ se muestrean independiente y uniformemente de la hiperesfera unitaria $\mathbb{S}^{d-1}$.
1. Calcule exactamente $\mathbb{E}[\mathbf{u}^\top \mathbf{v}]$ y $\operatorname{Var}(\mathbf{u}^\top \mathbf{v})$.
2. Usando este resultado, compare la desviación estándar de la similitud coseno aleatoria en $d = 64$ frente a $d = 1536$, y explique por qué los umbrales fijos de similitud coseno (p. ej., "aceptar si $\cos > 0.75$") no son transferibles entre modelos ni dimensiones.
:::solution
1. **Media y Varianza:**
   Por invarianza rotacional de la medida uniforme en $\mathbb{S}^{d-1}$, fijamos sin pérdida de generalidad $\mathbf{u} = \mathbf{e}_1 = (1, 0, \dots, 0)^\top$. Entonces $\mathbf{u}^\top \mathbf{v} = v_1$.
   * Por simetría ($v_1 \stackrel{d}{=} -v_1$), $\mathbb{E}[v_1] = 0$.
   * Como $\|\mathbf{v}\|_2^2 = \sum_{i=1}^d v_i^2 = 1$ idénticamente y todas las coordenadas $v_1, \dots, v_d$ son idénticamente distribuidas por simetría permutacional:
     $$
     1 = \mathbb{E}\!\left[\sum_{i=1}^d v_i^2\right] = d\,\mathbb{E}[v_1^2] \implies \operatorname{Var}(\mathbf{u}^\top \mathbf{v}) = \mathbb{E}[v_1^2] = \frac{1}{d}
     $$

2. **Comparación e implicación práctica:**
   * Para $d = 64$: $\sigma = 1/\sqrt{64} = 0.125$.
   * Para $d = 1536$: $\sigma = 1/\sqrt{1536} \approx 0.0255$.
   En alta dimensión, los pares aleatorios se concentran estrechamente cerca de la ortogonalidad ($0 \pm 2/\sqrt{d}$), reduciendo el piso de ruido casi $5\times$ al pasar de $d=64$ a $d=1536$. Además, cada modelo posee un grado propio de anisotropía y calibración de temperatura que desplaza su media base lejos de $0$. Por ello, los umbrales de corte en producción deben calibrarse empíricamente por modelo mediante curvas precisión-exhaustividad de validación (o normalización $z$), nunca codificarse como constantes universales.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J.** (2013). Distributed Representations of Words and Phrases and Their Compositionality. *Advances in Neural Information Processing Systems (NeurIPS)*, 26, 3111–3119. — Introdujo *Skip-gram* con muestreo negativo (Word2Vec), demostrando que la predicción log-bilineal superficial sobre corpus masivos produce espacios vectoriales densos con analogías semánticas lineales emergentes. Estudia la Sección 2.2 sobre el muestreo negativo como aproximación contrastiva eficiente a la normalización softmax completa.
2. **Pennington, J., Socher, R., & Manning, C. D.** (2014). GloVe: Global Vectors for Word Representation. *Proceedings of EMNLP*, 1532–1543. — Unificó la factorización matricial global y las ventanas locales de contexto al ajustar productos escalares directamente contra cocientes logarítmicos de coocurrencia. Estudia la Sección 3 donde se deriva por qué las diferencias entre vectores codifican razones semánticas lineales.
3. **Oord, A. v. d., Li, Y., & Vinyals, O.** (2018). Representation Learning with Contrastive Predictive Coding. *Preprint*. [arXiv:1807.03748](https://arxiv.org/abs/1807.03748). — Formalizó la función de pérdida contrastiva InfoNCE y probó que minimizarla maximiza una cota inferior de la información mutua entre pares positivos que crece con el logaritmo del número de negativos en el lote. Estudia la Sección 2.3 para la cota variacional detrás del entrenamiento moderno de bicodificadores.
4. **Reimers, N., & Gurevych, I.** (2019). Sentence-BERT: Sentence Embeddings Using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP*, 3982–3992. — Resolvió el cuello de botella cuadrático del codificador cruzado de BERT entrenando bicodificadores siameses cuyas representaciones agrupadas se comparan mediante similitud coseno en milisegundos. Estudia las ablaciones de *pooling* y la comparación de rendimiento que redujo la búsqueda semántica de horas a milisegundos.
5. **Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W.-t.** (2020). Dense Passage Retrieval for Open-Domain Question Answering. *Proceedings of EMNLP*, 6769–6781. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906). — Demostró que la recuperación densa con doble codificador entrenada únicamente con negativos en lote y negativos difíciles de BM25 supera al BM25 clásico en QA de dominio abierto. Estudia la Sección 3 sobre minería de negativos difíciles y eficiencia de los negativos en lote.

### Arquitecturas Modernas, Escalamiento y Sistemas

1. **Wang, T., & Isola, P.** (2020). Understanding Contrastive Representation Learning Through Alignment and Uniformity on the Hypersphere. *International Conference on Machine Learning (ICML)*, PMLR 119, 9929–9939. — Caracterizó los *embeddings* contrastivos óptimos sobre la hiperesfera unitaria mediante dos propiedades geométricas: alineamiento de pares positivos y máxima uniformidad global. Estudia el Teorema 1 que muestra cómo la temperatura de softmax equilibra la cohesión de positivos frente al colapso representacional.
2. **Khattab, O., & Zaharia, M.** (2020). ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. *Proceedings of the 43rd International ACM SIGIR Conference*, 39–48. — Preservó la granularidad semántica por token sin la latencia del codificador cruzado precomputando *embeddings* contextuales de cada token y puntuando mediante interacción tardía MaxSim. Estudia la Sección 3 sobre el equilibrio cómputo-precisión entre bicodificadores de vector único y codificadores cruzados.
3. **Kusupati, A., Bhatt, G., Rege, A., Wallingford, M., Sinha, A., Ramanujan, V., Howard-Snyder, W., Chen, K., Kakade, S., Jain, P., & Farhadi, A.** (2022). Matryoshka Representation Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 35, 30233–30249. — Entrenó *embeddings* anidados de granularidad múltiple simultáneamente en varias dimensiones prefijo para truncar un mismo vector al vuelo e intercambiar RAM y latencia por precisión. Estudia la Sección 3 sobre recuperación adaptativa en embudo que combina prefijos cortos con reordenamiento en dimensión completa.
4. **Jégou, H., Douze, M., & Schmid, C.** (2011). Product Quantization for Nearest Neighbor Search. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 33(1), 117–128. — Descompuso vectores de alta dimensión en productos cartesianos de subespacios cuantizados con diccionarios k-means, comprimiendo la memoria entre 16x y 64x con cálculo asimétrico rápido de distancias mediante tablas de consulta (ADC). Estudia la Sección 3 sobre cotas de error en distancia asimétrica frente a simétrica.
5. **Malkov, Y. A., & Yashunin, D. A.** (2020). Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 42(4), 824–836. — Construyó grafos de proximidad multicapa análogos a listas con saltos (*skip lists*), logrando navegación voraz en tiempo logarítmico con alto *recall* en espacios de alta dimensión. Estudia los Algoritmos 1–5 que detallan los parámetros `M`, `efConstruction` y `efSearch` de las bases vectoriales productivas.

### Libros de Texto, Revisiones y Especificaciones

1. **Subramanya, S. J., Devvrit, Kadekodi, R., Krishnaswamy, R., & Simhadri, H. V.** (2019). DiskANN: Fast Accurate Billion-Point Nearest Neighbor Search on a Single Node. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 13766–13776. — Presentó el grafo de proximidad Vamana diseñado para índices de miles de millones de vectores sobre SSD, minimizando lecturas aleatorias NVMe al combinar vectores PQ comprimidos en RAM con vectores completos en disco. Estudia el procedimiento de poda robusta que acota el diámetro del grafo en un solo nodo.
2. **Muennighoff, N., Tazi, N., Magne, L., & Reimers, N.** (2023). MTEB: Massive Text Embedding Benchmark. *Proceedings of EACL*, 2014–2037. — Estableció la batería estándar multitarea que evalúa recuperación, agrupamiento, clasificación, reordenamiento y similitud semántica en 56 conjuntos de datos y decenas de idiomas. Estudia el análisis de correlación entre tareas que explica por qué ningún modelo de *embeddings* domina todas las métricas a la vez.
3. **Douze, M., Guzhva, A., Deng, C., Johnson, J., Szilvasy, G., Mazaré, P.-E., Lomeli, M., Hosseini, L., & Jégou, H.** (2024). *The Faiss Library: Vector Similarity Search Systems Specification*. Meta AI Research Technical Report. — Documenta la arquitectura completa de sistemas de búsqueda vectorial en producción —combinando archivos invertidos IVF, grafos HNSW, cuantización PQ/SQ/binaria y kernels GPU— en un manual unificado de ingeniería. Estudia la taxonomía de *index-factory* y las fórmulas de dimensionamiento memoria-recall.
