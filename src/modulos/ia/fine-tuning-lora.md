# Ajuste Fino Eficiente en Parámetros, LoRA, QLoRA y Adaptación de Bajo Rango

Imagina que tienes una enorme enciclopedia de 50 tomos que ya explica casi todo lo que existe en el mundo, y quieres especializarla para tu clínica o tu despacho de abogados. Nunca destruirías ni volverías a imprimir los 50 pesados volúmenes solo para enseñarle un estilo nuevo: dejarías los libros intactos y pegarías un delgado bloc de notas adhesivas inteligentes justo donde hagan falta ajustes. Esa idea tan práctica es el corazón de **LoRA** y del **Ajuste Fino Eficiente en Parámetros (PEFT)**. Tras construir esa imagen cotidiana desde cero, esta lección asciende a los fundamentos matemáticos y de sistemas de **LoRA (*Low-Rank Adaptation*)**, **QLoRA (*Quantized LoRA*)** y **DoRA (*Weight-Decomposed Low-Rank Adaptation*)**, restringiendo las actualizaciones de pesos a variedades estructuradas de baja dimensión que reducen los parámetros entrenables en dos o tres órdenes de magnitud y permiten la fusión algebraica sin latencia adicional en despliegue.

> **Idea clave:** Los modelos fundacionales preentrenados poseen una *dimensionalidad intrínseca* notablemente baja para la adaptación a tareas específicas. Debido a que la actualización $\Delta W$ concentra su energía en un subespacio de bajo rango, parametrizar $\Delta W = \frac{\alpha}{r} B A$ elimina el costo de los estados del optimizador sobre los pesos base congelados y preserva la geometría representacional preentrenada.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Un gran modelo de inteligencia artificial preentrenado es como una **enciclopedia gigantesca de 50 tomos escrita por expertos**. Ya domina la gramática, la lógica, la historia y la redacción general. Ahora imagina que quieres que ese modelo redacte resúmenes médicos precisos para una clínica pediátrica o responda consultas de clientes con el tono exacto de tu empresa.

El enfoque antiguo —el **ajuste fino completo**— era como **volver a imprimir los 50 tomos de principio a fin** solo para ajustar unos cuantos hábitos. Eso exige salas llenas de computadoras costosas, consume muchísima energía y trae un problema molesto: al reescribir los 50 tomos para que suenen como un historial clínico, el modelo puede borrar sin querer parte de su conocimiento general (lo que se conoce como **olvido**).

**LoRA (Adaptación de Bajo Rango)** propone un atajo mucho más inteligente: **deja la enciclopedia de 50 tomos intacta en el estante y añade encima un delgado paquete de notas adhesivas adaptadoras.** En lugar de modificar miles de millones de ajustes originales, entrenas solo un pequeño conjunto de anotaciones ligeras que guían las respuestas del modelo hacia tu especialidad. Mejor aún: si además comprimes la enciclopedia intacta en una edición de bolsillo mientras entrenas esas notas adhesivas, obtienes **QLoRA**, lo que permite personalizar modelos gigantescos con una sola tarjeta gráfica común en lugar de un centro de datos entero.

### Cómo Funciona en 3 Pasos Simples

1. **Congela la gran enciclopedia base.** Bloqueas todo el conocimiento original del modelo preentrenado para que ninguno de sus miles de millones de ajustes existentes cambie durante el entrenamiento. Esto protege su inteligencia general y reduce drásticamente la memoria necesaria.
2. **Añade pequeñas notas adhesivas entrenables (Adaptadores).** Junto a piezas clave del modelo colocas cuadernillos diminutos —a menudo menos del uno por ciento del tamaño original. Cuando le muestras ejemplos de tu tarea especializada, únicamente se actualizan esas pequeñas notas.
3. **Intercámbialas a voluntad o intégralas sin costo extra.** Como cada paquete de notas pesa muy poco (apenas megabytes en vez de decenas de gigabytes), una empresa puede mantener un solo modelo base y enchufar un "paquete legal", un "paquete médico" o un "paquete de soporte" según el momento. Y si solo necesitas un especialista fijo, puedes fundir las notas directamente dentro del modelo base para que responda sin ninguna demora adicional.

### Ejemplo de la Vida Real

Imagina un pequeño estudio de software que construye tres asistentes de IA: uno resume contratos de alquiler, otro redacta respuestas amables de atención al cliente y el tercero escribe consultas limpias para bases de datos.

Sin LoRA, el estudio tendría que entrenar y almacenar **tres modelos gigantes completamente separados**, pagando el triple de hardware y esperando días ante cada mejora. Con LoRA, alojan **un único modelo base compartido** y entrenan tres adaptadores ligerísimos, cada uno en pocas horas y con una sola GPU de escritorio. Cuando llega una consulta, el servidor combina la enciclopedia compartida con el paquete de notas correspondiente y entrega una respuesta experta al instante.

### Lo Que Acabas de Aprender

- **No necesitas reescribir todo un modelo para especializarlo:** Congelar el modelo base y entrenar pequeños adaptadores conserva su conocimiento general mientras desploma los costos de cómputo.
- **Los adaptadores diminutos permiten múltiples especialistas con un solo motor:** Un mismo modelo base puede atender decenas de roles distintos simplemente intercambiando archivos ligeros de adaptación.
- **La compresión democratiza la personalización:** Combinar adaptadores con almacenamiento compacto del modelo base congelado (QLoRA) lleva el ajuste fino de modelos enormes al alcance de una sola GPU.

:::quickcheck Un modelo base, diez clientes distintos
Una consultora quiere ofrecer a diez empresas diferentes su propio asistente de redacción personalizado, cada uno adaptado a la guía de estilo privada de cada cliente. ¿Por qué mantener un solo modelo base congelado con diez adaptadores LoRA es mucho más conveniente que ejecutar diez entrenamientos completos desde cero?
:::answer
Porque cada adaptador LoRA es solo un pequeño bloque de notas de ajuste en lugar de una copia completa del modelo gigante. La consultora almacena un único modelo base compartido más diez adaptadores ligeros (ahorrando muchísima memoria y costo de GPU), evita borrar las capacidades generales del modelo y puede actualizar el estilo de un cliente en poco tiempo sin afectar a los otros nueve.
:::

---

## 1. Contexto Histórico y Formulación del Problema

El aprendizaje por transferencia clásico en PLN (Howard & Ruder, 2018; Devlin et al., 2019) actualizaba cada peso $\theta \in \mathbb{R}^P$ de un codificador o decodificador preentrenado mediante AdamW. Al escalar los modelos desde BERT-Large ($340\text{M}$) hasta GPT-3 ($175\text{B}$) y Llama-3 ($70\text{B}\text{--}405\text{B}$), el ajuste fino completo chocó contra tres barreras estructurales: (1) un costo de memoria estática de $16P$ bytes bajo AdamW en precisión mixta, (2) olvido catastrófico de capacidades generales de razonamiento y seguimiento de instrucciones bajo distribuciones estrechas, y (3) un costo prohibitivo en despliegue multiinquilino, donde atender a $N$ clientes especializados requería almacenar $N$ checkpoints completos de $P$ parámetros.

Los primeros métodos PEFT insertaron módulos cuello de botella entre subcapas del Transformer (**Adapters**, Houlsby et al., 2019) o antepusieron tokens virtuales continuos entrenables (**Prefix-Tuning**, Li & Liang, 2021). Ambos redujeron los parámetros entrenables, pero los Adapters incrementaban la profundidad secuencial en inferencia (añadiendo latencia) y Prefix-Tuning consumía ventana de contexto útil. Basándose en el hallazgo empírico de Aghajanyan et al. (2021) sobre la baja dimensionalidad intrínseca de la adaptación lingüística, Hu et al. (2022) introdujeron **LoRA**, inyectando matrices paralelas de bajo rango que se absorben algebraicamente en $W_0$ tras el entrenamiento. Posteriormente, Dettmers et al. (2023) combinaron LoRA con cuantización óptima de 4 bits NormalFloat (**QLoRA**), ajustando modelos de 65B parámetros en una sola GPU de 48 GB. Liu et al. (2024) refinaron la geometría con **DoRA**, descomponiendo los pesos en magnitud y dirección para cerrar la brecha restante frente al ajuste fino completo.

Formalmente, dado un conjunto de pesos preentrenados $\theta_0 = \{W_0^{(\ell)}\}_{\ell=1}^{M}$, un conjunto de datos $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$ y una función de pérdida $\mathcal{L}(\theta; \mathcal{D})$, la adaptación de bajo rango resuelve el problema de optimización restringida:

$$
\min_{\{\Delta W^{(\ell)}\}_{\ell=1}^{M}} \; \mathcal{L}\!\left(\{W_0^{(\ell)} + \Delta W^{(\ell)}\}; \mathcal{D}\right) \quad \text{sujeto a} \quad \operatorname{rank}\!\left(\Delta W^{(\ell)}\right) \le r \quad \forall \ell \in \{1, \dots, M\},
$$

con $r \ll \min(d_{\text{out}}^{(\ell)}, d_{\text{in}}^{(\ell)})$, manteniendo congelados los pesos base $W_0^{(\ell)}$ (y opcionalmente cuantizados a $b \in \{4, 8\}$ bits).

---

## 2. Fundamentos Matemáticos y Formalismo

### Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $W_0$ | $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | Matriz de proyección lineal preentrenada y congelada |
| $\Delta W$ | $\mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ | Actualización aditiva de pesos para la tarea |
| $A, B$ | $\mathbb{R}^{r \times d_{\text{in}}}, \mathbb{R}^{d_{\text{out}} \times r}$ | Matrices adaptadoras de proyección descendente y ascendente |
| $r$ | $\mathbb{N}$ | Rango de adaptación ($r \ll \min(d_{\text{out}}, d_{\text{in}})$) |
| $\alpha$ | $\mathbb{R}_{>0}$ | Constante de escalado de LoRA |
| $x, h$ | $\mathbb{R}^{d_{\text{in}}}, \mathbb{R}^{d_{\text{out}}}$ | Vectores de activación de entrada y salida de la capa |
| $P, P_{\text{train}}$ | $\mathbb{N}^2$ | Parámetros totales del modelo y parámetros entrenables del adaptador |
| $Q_X(\cdot)$ | $(0, 1) \to \mathbb{R}$ | Función cuantil (FDA inversa) de la normal estándar $\mathcal{N}(0, 1)$ |
| $c_1, c_2$ | $\mathbb{R}_{>0}$ | Constantes de cuantización por bloques de primer y segundo nivel |
| $m$ | $\mathbb{R}^{d_{\text{out}}}$ | Vector entrenable de magnitudes por fila en DoRA |
| $\|V\|_{\text{row}}$ | $\mathbb{R}^{d_{\text{out}}}$ | Vector de normas euclidianas ($L_2$) por fila de la matriz $V$ |

### 2.1 Anatomía de Memoria: Ajuste Fino Completo frente a PEFT

Bajo entrenamiento estándar en precisión mixta (cómputo en BF16 con copia maestra en FP32 y momentos AdamW $m_t, v_t$), la memoria estática en GPU por cada parámetro entrenable comprende:
- Pesos en BF16: $2$ bytes
- Gradientes en BF16: $2$ bytes
- Copia maestra de pesos en FP32: $4$ bytes
- Primer y segundo momento de AdamW en FP32 ($m_t, v_t$): $4 + 4 = 8$ bytes

La memoria estática total para SFT completo asciende a $16P$ bytes (sin contar activaciones). Para un modelo de $70\text{B}$, esto supone $16 \times 70 \times 10^9 = 1.12\text{ TB}$, exigiendo al menos dieciséis GPUs de 80 GB antes de asignar activaciones. Congelar $W_0$ elimina gradientes, copias maestras y momentos del optimizador para los pesos base:

$$
\text{Mem}_{\text{estática}}^{\text{PEFT}} = b_{\text{base}} P + 16 P_{\text{train}},
$$

donde $b_{\text{base}} = 2$ bytes en LoRA BF16 y $b_{\text{base}} \approx 0.516$ bytes en QLoRA de 4 bits con doble cuantización.

### 2.2 Dinámica Forward, Backward y Fusión en LoRA

> **Definición:** **Adaptación de Bajo Rango (LoRA, Hu et al., 2022).** Para un operador lineal congelado $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA parametriza la matriz adaptada como:
> $$
> W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \; A \in \mathbb{R}^{r \times d_{\text{in}}}.
> $$
> En la inicialización ($t = 0$), las entradas de $A$ se muestrean de una distribución uniforme de Kaiming o gaussiana $\mathcal{N}(0, \sigma^2)$ y $B = \mathbf{0}$, garantizando $\Delta W|_{t=0} = \mathbf{0}$ para que el modelo inicie exactamente en la distribución preentrenada.

Dado un vector de entrada $x \in \mathbb{R}^{d_{\text{in}}}$, la pasada hacia adelante se evalúa sin materializar nunca la matriz densa $BA \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$:

$$
h = W_0 x + \frac{\alpha}{r} B (A x).
$$

Sea $g = \frac{\partial \mathcal{L}}{\partial h} \in \mathbb{R}^{d_{\text{out}}}$ el gradiente proveniente de capas superiores. Por la regla de la cadena matricial, los gradientes respecto a $B$, $A$ y $x$ son:

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} g (A x)^\top \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} (B^\top g) x^\top \in \mathbb{R}^{r \times d_{\text{in}}},
$$

$$
\frac{\partial \mathcal{L}}{\partial x} = W_0^\top g + \frac{\alpha}{r} A^\top (B^\top g) \in \mathbb{R}^{d_{\text{in}}}.
$$

Es crucial notar que aunque $\frac{\partial \mathcal{L}}{\partial W_0}$ nunca se calcula, obtener $\frac{\partial \mathcal{L}}{\partial x}$ aún requiere multiplicar por $W_0^\top$ para retropropagar errores hacia capas previas. En inferencia, la linealidad permite plegar exactamente los adaptadores en $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$, logrando **cero FLOPs y cero latencia adicional**.

> **Proposición:** **Escalado Estabilizado por Rango (rsLoRA, Kalajdzievski, 2023) y Tasas de Aprendizaje Asimétricas (LoRA+, Hayou et al., 2024).** Bajo el escalado estándar $\gamma_r = \frac{\alpha}{r}$, conforme $r \to \infty$, la varianza de $\gamma_r B A x$ decae como $\Theta(1/r)$, provocando desvanecimiento de gradientes e impidiendo que rangos altos mejoren el ajuste. Sustituir el escalado por $\gamma_r = \frac{\alpha}{\sqrt{r}}$ mantiene varianza de activación y normas de gradiente $\Theta(1)$ en todos los rangos. Adicionalmente, bajo escalado de ancho infinito ($\mu\text{P}$), el aprendizaje óptimo de características exige tasas de aprendizaje asimétricas $\eta_B = \lambda \eta_A$ (típicamente $\lambda \in [8, 16]$), ya que $A$ proyecta entradas de alta dimensión ($d_{\text{in}}$) a un cuello de botella de dimensión $r$, mientras $B$ expande de vuelta a $d_{\text{out}}$.

### 2.3 QLoRA: NormalFloat de 4 Bits (NF4) y Doble Cuantización

QLoRA (Dettmers et al., 2023) almacena los pesos congelados $W_0$ en un formato de 4 bits diseñado específicamente para pesos preentrenados, los cuales siguen empíricamente distribuciones normales centradas en cero $w \sim \mathcal{N}(0, \sigma^2)$ dentro de bloques contiguos de tamaño $B_1 = 64$.

> **Definición:** **Cuantización por Cuantiles Óptima en Teoría de la Información (NF4).** Un cuantizador por cuantiles de $k$ bits asigna igual masa de probabilidad esperada bajo $X \sim \mathcal{N}(0, 1)$ a cada intervalo. Para representar exactamente el cero, NF4 construye $2^{k-1} = 8$ cuantiles positivos y $2^{k-1} - 1 = 7$ negativos (más el $0.0$ exacto) usando la función cuantil normal inversa $Q_X$:
> $$
> q_i = \frac{1}{2}\!\left( Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right) \right),
> $$
> normalizados al intervalo $[-1, 1]$ dividiendo por $\max_j |q_j|$.

Para cada bloque $W_{\text{blk}} \in \mathbb{R}^{B_1}$, la constante de cuantización es la escala máxima absoluta $c_1 = \max |W_{\text{blk}}|$ en FP32, lo cual añade $32 / 64 = 0.5$ bits por parámetro. La **Doble Cuantización (DQ)** cuantiza grupos de $B_2 = 256$ constantes de primer nivel $c_1^{\text{FP32}}$ a flotantes de 8 bits ($c_1^{\text{FP8}}$) usando una constante de segundo nivel $c_2^{\text{FP32}}$, reduciendo el sobrecosto de metadatos por peso a:

$$
\text{Sobrecosto}_{\text{DQ}} = \frac{8}{B_1} + \frac{32}{B_1 B_2} = \frac{8}{64} + \frac{32}{64 \times 256} = 0.125 + 0.00195 \approx 0.127 \text{ bits/parám.}
$$

Así, QLoRA almacena $W_0$ a un costo efectivo de $4.127$ bits/parámetro ($\approx 0.516$ bytes/parámetro). Durante el cómputo, cada matriz se descuantiza al vuelo a BF16 en los registros/SRAM de la GPU:

$$
h = \operatorname{dequant}\!\left(c_2^{\text{FP32}}, c_1^{\text{FP8}}, W_0^{\text{NF4}}\right) x + \frac{\alpha}{r} B^{\text{BF16}} \left(A^{\text{BF16}} x\right).
$$

### 2.4 DoRA: Adaptación de Bajo Rango con Descomposición de Pesos

El análisis empírico de Liu et al. (2024) reveló que el ajuste fino completo suele modificar magnitud y dirección con una ligera correlación negativa, mientras que LoRA estándar acopla ambos cambios positivamente. **DoRA** descompone la matriz $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ en un vector entrenable de magnitudes por fila $m \in \mathbb{R}^{d_{\text{out}}}$ (un escalar por neurona de salida) y una matriz direccional $V = W_0 + \Delta V$:

$$
W' = \operatorname{diag}(m) \cdot \frac{W_0 + \frac{\alpha}{r} B A}{\|W_0 + \frac{\alpha}{r} B A\|_{\text{row}}},
$$

donde $\|V\|_{\text{row}, i} = \|V_{i, :}\|_2$ es la norma euclidiana de la fila $i$, con inicialización $m_0 = \|W_0\|_{\text{row}}$ para garantizar $W'|_{t=0} = W_0$. Durante la retropropagación, tratar la norma del denominador $D = \|W_0 + \frac{\alpha}{r} B A\|_{\text{row}}$ como constante desacoplada ($\operatorname{sg}(D)$) ahorra grafo de activaciones preservando la proyección direccional:

$$
\frac{\partial \mathcal{L}}{\partial m_i} = \left\langle \frac{\partial \mathcal{L}}{\partial W'_{i,:}}, \, \frac{V_{i,:}}{\|V_{i,:}\|_2} \right\rangle, \qquad \frac{\partial \mathcal{L}}{\partial V_{i,:}} \approx \frac{m_i}{\|V_{i,:}\|_2} \frac{\partial \mathcal{L}}{\partial W'_{i,:}}.
$$

Al igual que LoRA, $W'$ se fusiona algebraicamente en una sola matriz densa antes de servir en producción.

### 2.5 Complejidad Asintótica Exacta

Para una capa lineal de forma $d_{\text{out}} \times d_{\text{in}}$ procesando un lote $B$ de longitud $S$:
- **Parámetros Entrenables:** $O(r(d_{\text{in}} + d_{\text{out}}))$ para LoRA y $O(r(d_{\text{in}} + d_{\text{out}}) + d_{\text{out}})$ para DoRA, frente a $O(d_{\text{in}} d_{\text{out}})$ en SFT completo —una compresión de $\frac{d_{\text{in}} d_{\text{out}}}{r(d_{\text{in}} + d_{\text{out}})} \approx \frac{d}{2r}$ (para $d = 8{,}192, r = 16$, reducción de $256\times$).
- **FLOPs de Entrenamiento por Paso:** La pasada forward añade $2BSr(d_{\text{in}} + d_{\text{out}})$ FLOPs ($\ll 2BS d_{\text{in}} d_{\text{out}}$). La pasada backward evita calcular $\nabla_{W_0} \mathcal{L}$ ($2BS d_{\text{in}} d_{\text{out}}$ FLOPs), recortando los FLOPs totales en torno a un $30\%$ respecto a SFT completo (aunque QLoRA introduce tráfico extra de descuantización).
- **FLOPs en Inferencia (Fusionado):** Idéntico al modelo base: $2BS d_{\text{in}} d_{\text{out}}$ FLOPs, sobrecosto $O(0)$.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Las arquitecturas PEFT en producción se dividen en dos regímenes: **pipelines de entrenamiento** (que combinan FSDP/ZeRO con kernels NF4 de QLoRA, *gradient checkpointing* y optimizadores paginados en memoria unificada) y **motores de servicio multi-adaptador** (como S-LoRA y Punica), que mantienen un único checkpoint base $W_0$ en HBM y agrupan dinámicamente peticiones de cientos de clientes con distintos adaptadores LoRA mediante kernels CUDA SGMV (*Segmented Gather Matrix-Vector*).

A continuación se ofrece una implementación de referencia en PyTorch de `LoRALinear`, `DoRALinear` y cuantización NF4 por bloques con formas tensoriales explícitas.

```python
from __future__ import annotations
import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Envoltorio Low-Rank Adaptation sobre una capa nn.Linear congelada.
    Soporta escalado estabilizado por rango (rsLoRA) y fusión sin latencia en inferencia.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        use_rslora: bool = True,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.d_out, self.d_in = base_layer.weight.shape
        self.rank = rank
        self.scaling = alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)
        self.merged = False

        # Factores de bajo rango: A ~ Kaiming uniforme, B = 0 => Delta W = 0 al inicio
        self.lora_A = nn.Parameter(torch.empty(rank, self.d_in))          # (r, d_in)
        self.lora_B = nn.Parameter(torch.zeros(self.d_out, rank))         # (d_out, r)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Forma (B, S, d_in) -> retorna (B, S, d_out)
        """
        if self.merged:
            return self.base_layer(x)

        base_out = self.base_layer(x)                                     # (B, S, d_out)
        low_rank = F.linear(self.dropout(x), self.lora_A)                 # (B, S, r)
        delta_out = F.linear(low_rank, self.lora_B) * self.scaling        # (B, S, d_out)
        return base_out + delta_out

    @torch.no_grad()
    def merge_weights(self) -> None:
        if not self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling          # (d_out, d_in)
            self.base_layer.weight.add_(delta_w.to(self.base_layer.weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        if self.merged:
            delta_w = (self.lora_B @ self.lora_A) * self.scaling          # (d_out, d_in)
            self.base_layer.weight.sub_(delta_w.to(self.base_layer.weight.dtype))
            self.merged = False


class DoRALinear(nn.Module):
    """
    Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024).
    Desacopla la magnitud por fila m en R^{d_out} de la actualización direccional de bajo rango.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        self.d_out, self.d_in = base_layer.weight.shape
        self.scaling = alpha / float(rank)

        self.lora_A = nn.Parameter(torch.empty(rank, self.d_in))          # (r, d_in)
        self.lora_B = nn.Parameter(torch.zeros(self.d_out, rank))         # (d_out, r)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Inicializar magnitud m con las normas L2 por fila de W_0
        init_mag = self.base_layer.weight.detach().norm(p=2, dim=1)       # (d_out,)
        self.magnitude = nn.Parameter(init_mag.clone())                   # (d_out,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Forma (B, S, d_in) -> retorna (B, S, d_out)
        """
        delta_w = (self.lora_B @ self.lora_A) * self.scaling              # (d_out, d_in)
        V = self.base_layer.weight + delta_w                              # (d_out, d_in)

        # Desacoplar norma del denominador según Liu et al. (2024) para ahorrar memoria
        row_norm = V.norm(p=2, dim=1, keepdim=True).detach().clamp(min=1e-8)  # (d_out, 1)
        scale = self.magnitude.unsqueeze(1) / row_norm                    # (d_out, 1)
        adapted_weight = scale * V                                        # (d_out, d_in)
        return F.linear(x, adapted_weight, self.base_layer.bias)          # (B, S, d_out)


# Libro de códigos exacto NF4 de 16 niveles (Dettmers et al., 2023) normalizado a [-1, 1]
NF4_CODEBOOK = torch.tensor(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
        0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
        0.7229568362236023, 1.0,
    ],
    dtype=torch.float32,
)


def quantize_nf4_blockwise(
    weight: torch.Tensor,          # Forma: (d_out, d_in)
    block_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Cuantización NF4 por bloques con escala absmax.
    Retorna:
        q_indices: tensor uint8 de forma (num_blocks, block_size) con valores en [0, 15]
        absmax:    tensor fp32 de forma (num_blocks, 1)
    """
    flat = weight.detach().float().reshape(-1)
    assert flat.numel() % block_size == 0, "El total de elementos debe ser divisible por block_size."
    blocks = flat.view(-1, block_size)                                    # (N_blk, B_1)

    absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)      # (N_blk, 1)
    normed = blocks / absmax                                              # (N_blk, B_1)

    codebook = NF4_CODEBOOK.to(weight.device)                             # (16,)
    dists = (normed.unsqueeze(-1) - codebook.view(1, 1, -1)).abs()        # (N_blk, B_1, 16)
    q_indices = dists.argmin(dim=-1).to(torch.uint8)                      # (N_blk, B_1)
    return q_indices, absmax
```

### Mejores Prácticas de Ingeniería en Producción

- **Selección de Módulos Objetivo:** Los trabajos iniciales de LoRA solo adaptaban $W_q$ y $W_v$. Ablaciones posteriores (Dettmers et al., 2023; Biderman et al., 2024) comprobaron que adaptar **todas las capas lineales** —atención ($W_q, W_k, W_v, W_o$) más proyecciones SwiGLU del MLP ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$)— produce mejoras mucho mayores que elevar el rango $r$ únicamente en atención.
- **Servicio Multi-LoRA en Lotes:** Al atender a $K$ clientes empresariales en una misma GPU, fusionar los pesos por cliente resulta inviable. Sistemas como Punica y S-LoRA conservan una copia única de $W_0$ y ejecutan $y_i = W_0 x_i + \frac{\alpha_i}{r_i} B_{c(i)} (A_{c(i)} x_i)$ mediante kernels segmentados fusionados, alojando más de 1,000 adaptadores LoRA concurrentes en una sola A100 de 80 GB con menos del $15\%$ de pérdida de caudal.
- **Configuración del Optimizador LoRA+:** Separar grupos de parámetros en AdamW para asignar $\eta_B = 16\,\eta_A$ (p. ej., $\eta_A = 5 \times 10^{-5}$, $\eta_B = 8 \times 10^{-4}$), acelerando la convergencia entre $1.5\times$ y $2\times$ en conjuntos de código y razonamiento.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

### Comparación de Paradigmas de Ajuste Fino y PEFT (Transformer Decodificador de 70B)

| Método | Parámetros Entrenables (%) | Memoria Estática (70B, AdamW) | Sobrecosto Inferencia (Fusionado) | Olvido Catastrófico | Mejor Caso de Uso |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Full SFT (BF16 + estados FP32) | $100\%$ | $\approx 1{,}120\text{ GB}$ | $0\%$ | Alto (fuerte deriva espectral) | Cambio masivo de dominio, preentrenamiento continuo |
| LoRA (Solo Atención $Q, V$) | $\approx 0.08\%$ | $\approx 141\text{ GB}$ | $0\%$ | Muy Bajo | Formato simple, clasificación |
| LoRA (Todas Lineales, $r=32\text{--}64$) | $\approx 0.8\%\text{--}1.6\%$ | $\approx 150\text{--}158\text{ GB}$ | $0\%$ | Bajo | Ajuste por instrucciones, código, razonamiento |
| QLoRA (NF4 + DQ, Todas Lineales) | $\approx 0.8\%\text{--}1.6\%$ | $\approx 45\text{--}54\text{ GB}$ | $0\%$ (si se fusiona en BF16) | Bajo | Adaptación de 70B en una sola GPU / bajo costo |
| DoRA (Todas Lineales, $r=16\text{--}32$) | $\approx 0.85\%$ | $\approx 151\text{ GB}$ | $0\%$ | Bajo | Cerrar brecha final de precisión frente a SFT |
| Bottleneck Adapters | $\approx 1\%\text{--}3\%$ | $\approx 160\text{ GB}$ | $+5\%\text{--}15\%$ latencia | Bajo | Arquitecturas codificadoras modulares clásicas |
| Prefix-Tuning | $\approx 0.1\%$ | $\approx 142\text{ GB}$ | Reduce ventana de contexto | Muy Bajo | Direccionamiento multitarea ligero |

> **Modo de fallo:** **Inanición de Rango y Techo de Capacidad ("LoRA Aprende Menos y Olvida Menos").** Biderman et al. (2024) demostraron en benchmarks de matemáticas y programación que, si bien LoRA iguala al SFT completo en alineamiento estilístico y seguimiento de instrucciones, queda sistemáticamente por debajo al inyectar grandes volúmenes de conocimiento factual nuevo o entrenar sobre $> 10^9$ tokens de dominio. El cuello de botella de bajo rango actúa como regularizador implícito: protege las capacidades base frente al olvido, pero impone un techo informacional cuando la matriz óptima $\Delta W^*$ posee un rango estable elevado.

> **Modo de fallo:** **Desajuste entre Fusión y Cuantización en QLoRA.** Fusionar un adaptador LoRA en BF16 sobre un modelo base cuantizado a 4 bits y volver a cuantizar a 4 bits introduce doble ruido de cuantización, degradando frecuentemente la precisión en 2 a 5 puntos porcentuales. En producción debe fusionarse $\Delta W$ sobre el checkpoint maestro en BF16 antes de aplicar cuantización post-entrenamiento (AWQ/FP8), o emplear adaptadores conscientes de cuantización (QA-LoRA).

> **Modo de fallo:** **Inestabilidad por $\alpha / r$ sin Escalar y Desequilibrio de Tasas de Aprendizaje.** Variar el rango $r$ sin ajustar coherentemente $\alpha$ altera la magnitud efectiva del gradiente; combinar tasas de aprendizaje altas ($> 5 \times 10^{-4}$) con adaptadores sin regularización provoca explosión de norma en $BA$ y degeneración repetitiva del texto generado.

### Fronteras Abiertas de Investigación

1. **Entrenamiento de Rango Completo Eficiente en Memoria (GaLore):** Proyectar los gradientes sobre subespacios de bajo rango actualizados dinámicamente (Zhao et al., 2024) logra trayectorias de pesos de rango completo manteniendo el consumo de memoria de optimizador propio de LoRA.
2. **Ajuste Fino de Representaciones (ReFT):** Intervenir directamente sobre activaciones ocultas $h + R^\top (W h + b - R h)$ en subespacios lineales (Wu et al., 2024) alcanza adaptaciones competitivas con $10\times\text{--}50\times$ menos parámetros que LoRA.
3. **Enrutamiento Disperso de Adaptadores:** Combinar dinámicamente expertos LoRA específicos por token mediante redes de enrutamiento (*Mixture-of-LoRAs*) sin reentrenar la columna vertebral congelada.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Presupuesto de Memoria Estática en GPU: SFT Completo frente a QLoRA en 70B
Considere un Transformer de $P = 70 \times 10^9$ parámetros. Compare la memoria estática exacta de entrenamiento (en GB, base $10^9$ bytes/GB, excluyendo activaciones) para:
1. Ajuste fino completo en precisión mixta BF16 con AdamW (2 bytes pesos BF16, 2 bytes gradientes BF16, 4 bytes copia maestra FP32, 8 bytes momentos FP32 de AdamW).
2. QLoRA usando pesos base NF4 de 4 bits con Doble Cuantización ($B_1 = 64$, $B_2 = 256$) y adaptadores LoRA en BF16 que cubren el $1\%$ de los parámetros totales ($P_{\text{train}} = 0.01 P$), entrenados con AdamW.
3. Determine la razón de compresión de memoria y verifique si el estado estático cabe en una sola GPU H100 de 80 GB.
:::solution
1. **Memoria estática de SFT completo:**
Cada uno de los $P = 70 \times 10^9$ parámetros requiere $2 + 2 + 4 + 8 = 16$ bytes:
$$
\text{Mem}_{\text{Full}} = 16 \times 70 \times 10^9 \text{ bytes} = 1{,}120 \text{ GB}.
$$
2. **Memoria estática de QLoRA:**
- **Pesos base NF4 congelados con Doble Cuantización:** Cada peso emplea $4$ bits más sobrecosto $\frac{8}{64} + \frac{32}{64 \times 256} = 0.12695$ bits, sumando $4.12695$ bits/parám. ($0.51587$ bytes/parám.):
$$
\text{Mem}_{\text{base}} = 0.51587 \times 70 \times 10^9 \text{ bytes} \approx 36.11 \text{ GB}.
$$
- **Adaptadores LoRA entrenables en BF16 ($P_{\text{train}} = 0.7 \times 10^9$):** Cada parámetro entrenable consume $16$ bytes (pesos, gradientes, maestro FP32 y momentos AdamW):
$$
\text{Mem}_{\text{adaptadores}} = 16 \times 0.7 \times 10^9 \text{ bytes} = 11.20 \text{ GB}.
$$
- **Memoria estática total en QLoRA:**
$$
\text{Mem}_{\text{QLoRA}} = 36.11 + 11.20 = 47.31 \text{ GB}.
$$
3. **Razón de compresión y viabilidad en hardware:**
$$
\text{Razón} = \frac{1{,}120}{47.31} \approx 23.67\times.
$$
Como $47.31\text{ GB} < 80\text{ GB}$, todo el estado estático deja $\approx 32.7\text{ GB}$ libres en una única H100 de 80 GB para las activaciones del lote (especialmente al combinarse con *gradient checkpointing*).
:::

:::exercise Análisis de Varianza en LoRA Estándar frente a rsLoRA
Suponga que $A \in \mathbb{R}^{r \times d}$ tiene entradas i.i.d. con media $0$ y varianza $\sigma_A^2 = \frac{1}{d}$, $B \in \mathbb{R}^{d \times r}$ tiene entradas i.i.d. (tras pasos iniciales) con media $0$ y varianza $\sigma_B^2 = \sigma^2$, independientes de $A$, y un vector de entrada $x \in \mathbb{R}^d$ cumple $\|x\|_2^2 = d$.
1. Calcule la varianza de una coordenada de salida $\Delta h_i = \gamma_r (B A x)_i$ en función del factor de escalado $\gamma_r$ y del rango $r$.
2. Compare el comportamiento de $\operatorname{Var}(\Delta h_i)$ al crecer $r$ bajo LoRA estándar ($\gamma_r = \alpha / r$) frente a rsLoRA ($\gamma_r = \alpha / \sqrt{r}$).
:::solution
1. Sea $u = A x \in \mathbb{R}^r$. Cada coordenada $u_k = \sum_{j=1}^{d} A_{kj} x_j$ tiene media $0$ y varianza:
$$
\operatorname{Var}(u_k) = \sum_{j=1}^{d} \operatorname{Var}(A_{kj}) x_j^2 = \frac{1}{d} \|x\|_2^2 = 1.
$$
Además, para $k \neq k'$, $u_k$ y $u_{k'}$ no están correlacionadas porque las filas de $A$ son independientes. Considerando $\Delta h_i = \gamma_r \sum_{k=1}^{r} B_{ik} u_k$, por independencia y medias nulas:
$$
\operatorname{Var}(\Delta h_i) = \gamma_r^2 \sum_{k=1}^{r} \operatorname{Var}(B_{ik}) \operatorname{Var}(u_k) = \gamma_r^2 \sum_{k=1}^{r} \sigma^2 \cdot 1 = \gamma_r^2 \, r \, \sigma^2.
$$
2. Sustituyendo ambas reglas de escalado:
- **LoRA estándar ($\gamma_r = \alpha / r$):**
$$
\operatorname{Var}(\Delta h_i) = \frac{\alpha^2}{r^2} \cdot r \sigma^2 = \frac{\alpha^2 \sigma^2}{r} = \Theta\!\left(\frac{1}{r}\right).
$$
Conforme $r$ aumenta, la contribución del adaptador se encoge como $1/\sqrt{r}$ en desviación estándar, amortiguando el aprendizaje en rangos elevados.
- **rsLoRA ($\gamma_r = \alpha / \sqrt{r}$):**
$$
\operatorname{Var}(\Delta h_i) = \frac{\alpha^2}{r} \cdot r \sigma^2 = \alpha^2 \sigma^2 = \Theta(1).
$$
La varianza de salida es completamente invariante a $r$, permitiendo escalar el rango con estabilidad en tareas de alta complejidad.
:::

:::exercise Gradiente Direccional Exacto en DoRA sin Desacoplar la Norma
Considere la fila $i$-ésima de una capa DoRA: $w_i = m_i \frac{v_i}{\|v_i\|_2}$, donde $m_i \in \mathbb{R}_{>0}$ y $v_i \in \mathbb{R}^{d_{\text{in}}} \setminus \{\mathbf{0}\}$. Sea $g_i = \frac{\partial \mathcal{L}}{\partial w_i} \in \mathbb{R}^{d_{\text{in}}}$.
1. Derive los gradientes exactos $\frac{\partial \mathcal{L}}{\partial m_i}$ y $\frac{\partial \mathcal{L}}{\partial v_i}$ (diferenciando también a través de $\|v_i\|_2$).
2. Demuestre geométricamente que $\frac{\partial \mathcal{L}}{\partial v_i}$ es estrictamente ortogonal a $v_i$ y explique por qué esto estabiliza el aprendizaje direccional.
:::solution
1. Sea $\hat{v}_i = \frac{v_i}{\|v_i\|_2}$ el vector unitario de dirección, de modo que $w_i = m_i \hat{v}_i$. Diferenciando respecto al escalar $m_i$:
$$
\frac{\partial \mathcal{L}}{\partial m_i} = g_i^\top \frac{\partial w_i}{\partial m_i} = g_i^\top \hat{v}_i = \frac{g_i^\top v_i}{\|v_i\|_2}.
$$
Para $v_i$, calculamos el Jacobiano del mapa de normalización $\hat{v}_i = v_i (v_i^\top v_i)^{-1/2}$:
$$
\frac{\partial \hat{v}_i}{\partial v_i} = \frac{1}{\|v_i\|_2} I - \frac{v_i v_i^\top}{\|v_i\|_2^3} = \frac{1}{\|v_i\|_2}\!\left(I - \hat{v}_i \hat{v}_i^\top\right).
$$
Por la regla de la cadena, $\frac{\partial \mathcal{L}}{\partial v_i} = m_i \left(\frac{\partial \hat{v}_i}{\partial v_i}\right)^\top g_i$:
$$
\frac{\partial \mathcal{L}}{\partial v_i} = \frac{m_i}{\|v_i\|_2}\!\left(I - \hat{v}_i \hat{v}_i^\top\right) g_i = \frac{m_i}{\|v_i\|_2}\!\left(g_i - (g_i^\top \hat{v}_i)\hat{v}_i\right).
$$
2. Tomando el producto interno con $v_i = \|v_i\|_2 \hat{v}_i$:
$$
v_i^\top \frac{\partial \mathcal{L}}{\partial v_i} = m_i \left( \hat{v}_i^\top g_i - (g_i^\top \hat{v}_i)(\hat{v}_i^\top \hat{v}_i) \right) = m_i \left(\hat{v}_i^\top g_i - \hat{v}_i^\top g_i\right) = 0.
$$
Así, $\frac{\partial \mathcal{L}}{\partial v_i}$ yace íntegramente en el hiperplano tangente ortogonal a $v_i$. Geométricamente, cualquier componente radial del gradiente es absorbida en exclusiva por el escalar de magnitud $m_i$, dejando que los factores de bajo rango $B, A$ dediquen el 100% de su capacidad de rango a rotaciones angulares puras de los vectores de peso.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S.** (2019). Parameter-Efficient Transfer Learning for NLP. *International Conference on Machine Learning (ICML)*, PMLR 97, 2790–2799. — Introdujo módulos adaptadores de cuello de botella insertados dentro de capas Transformer congeladas, demostrando que actualizar una fracción mínima de pesos iguala al ajuste fino completo en GLUE. Estudia la topología residual del cuello de botella y por qué los adaptadores en serie añaden latencia de inferencia frente a actualizaciones fusionables.
2. **Li, X. L., & Liang, P.** (2021). Prefix-Tuning: Optimizing Continuous Prompts for Generation. *Proceedings of ACL-IJCNLP*, 4582–4597. — Mantuvo todos los pesos preentrenados congelados y optimizó vectores continuos de prefijo clave-valor antepuestos en cada capa de atención. Estudia el truco de reparametrización en entrenamiento que estabiliza los prompts continuos y su compromiso con la longitud útil de contexto.
3. **Aghajanyan, A., Gupta, S., & Zettlemoyer, L.** (2021). Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning. *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL)*, 7319–7328. — Midió la dimensión intrínseca del subespacio necesaria para resolver tareas posteriores de PLN y demostró que los modelos preentrenados más grandes exhiben una dimensionalidad intrínseca drásticamente menor. Estudia la Sección 4 como sustento teórico de la adaptación eficiente de bajo rango.
4. **Lester, B., Al-Rfou, R., & Constant, N.** (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. *Proceedings of EMNLP*, 3045–3059. — Simplificó *prefix-tuning* a tokens suaves aprendibles antepuestos únicamente en la capa de entrada y probó que la brecha frente al ajuste fino completo desaparece a partir de 10B parámetros. Estudia las curvas de escalamiento que habilitan servicio multiinquilino mediante vectores de prompt por tarea en un mismo lote.
5. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W.** (2022). LoRA: Low-Rank Adaptation of Large Language Models. *International Conference on Learning Representations (ICLR)*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685). — Parametrizó las actualizaciones de pesos como productos de rango r junto a matrices preentrenadas congeladas, recortando la VRAM de estados del optimizador y permitiendo fusión algebraica sin latencia extra en inferencia. Estudia la Sección 4 sobre la inicialización en cero de la matriz de proyección ascendente y la Sección 7 sobre alineamiento de valores singulares.

### Arquitecturas Modernas, Escalamiento y Sistemas

1. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L.** (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, 10088–10115. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314). — Combinó cuantización NormalFloat de 4 bits (NF4), doble cuantización de constantes de escala y optimizadores paginados para ajustar modelos de 65B en una sola GPU de 48 GB sin degradar la calidad de 16 bits. Estudia la Sección 2 sobre cuantiles óptimos NF4 y la evidencia empírica a favor de aplicar LoRA a todas las capas lineales.
2. **Kalajdzievski, D.** (2023). A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA. *Preprint*. — Demostró que el escalado clásico inversamente proporcional al rango provoca colapso de gradientes a rangos altos y derivó el factor inverso a la raíz cuadrada del rango (rsLoRA) que preserva una varianza bien condicionada. Estudia la derivación de varianza espectral de la Sección 3 antes de ajustar adaptadores de rango elevado.
3. **Liu, S.-Y., Wang, C.-Y., Yin, H., Molchanov, P., Wang, Y.-C. F., Cheng, K.-T., & Chen, M.-H.** (2024). DoRA: Weight-Decomposed Low-Rank Adaptation. *International Conference on Machine Learning (ICML)*, PMLR 235, 32100–32121. — Descompuso los pesos adaptados en un vector aprendible de magnitud por columna y una matriz direccional actualizada con LoRA, reproduciendo de cerca el acoplamiento magnitud-dirección del ajuste fino completo. Estudia el análisis de descomposición en la Sección 3 que explica por qué DoRA supera a LoRA en rangos muy pequeños.
4. **Hayou, S., Ghosh, N., & Yu, B.** (2024). LoRA+: Efficient Low Rank Adaptation of Large Models. *International Conference on Machine Learning (ICML)*, PMLR 235, 17783–17806. — Probó mediante análisis de aprendizaje de características en ancho infinito que asignar la misma tasa de aprendizaje a ambos factores de bajo rango es asintóticamente subóptimo, y mostró que escalar mucho más la tasa de la matriz ascendente acelera convergencia y precisión. Estudia el Teorema 1 sobre escalamiento óptimo con el ancho oculto.
5. **Biderman, D., Portes, J., Ortiz, J. J. G., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P.** (2024). LoRA Learns Less and Forgets Less. *Transactions on Machine Learning Research (TMLR)*. — Comparó a gran escala LoRA frente al ajuste fino completo en código y matemáticas, revelando que LoRA actúa como regularizador estructural que preserva capacidades fuera de dominio a costa de menor memorización bruta en conjuntos masivos. Estudia las curvas de Pareto entre ganancia en dominio objetivo y olvido catastrófico.

### Libros de Texto, Revisiones y Especificaciones

1. **Ding, N., Qin, Y., Yang, G., Wei, F., Yang, Z., Su, Y., Hu, S., Chen, Y., Chan, C.-M., Chen, W., ... & Sun, M.** (2023). Parameter-Efficient Fine-Tuning of Large-Scale Pre-Trained Language Models. *Nature Machine Intelligence*, 5, 220–235. — Sintetiza las técnicas PEFT en una taxonomía unificada —aditivas, de especificación y de reparametrización— evaluando escalamiento, composición y transferibilidad. Estudia el marco unificado de ajuste delta que conecta adaptadores, *prefix-tuning* y bajo rango.
2. **Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., & Bossan, B.** (2022–2025). *PEFT: State-of-the-Art Parameter-Efficient Fine-Tuning Methods (Biblioteca Oficial y Especificación)*. Documentación de Hugging Face. [https://huggingface.co/docs/peft](https://huggingface.co/docs/peft). — Define el formato de serialización de adaptadores estándar en producción (`adapter_config.json`, pesos delta en SafeTensors) y las APIs de intercambio dinámico multiadaptador para LoRA, QLoRA y DoRA. Estudia el esquema de configuración para módulos objetivo, escalado de rango y fusión cuantizada.
3. **Goodfellow, I., Bengio, Y., & Courville, A.** (2016). *Deep Learning*. MIT Press. — Fundamenta la adaptación de bajo rango en la factorización matricial clásica, la descomposición en valores singulares y la teoría de regularización. Estudia los Capítulos 2 y 7 sobre aproximaciones de bajo rango, decaimiento de pesos y control implícito de capacidad en redes sobreparametrizadas.
