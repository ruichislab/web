# IA para Programación y Desarrollo de Software: Del Autocompletado a los Agentes Autónomos

Imagina trabajar junto a un compañero de programación muy atento que no solo completa tus líneas en el editor, sino que también ejecuta tus pruebas, descubre por qué falló una función y propone una solución limpia antes de que se lo pidas. Ese salto —de predecir texto simple a la ingeniería de software automatizada— funciona tan bien porque el código obedece reglas estrictas y las máquinas pueden probarlo automáticamente. Una vez construida una intuición clara desde cero, esta lección asciende hacia los fundamentos formales de la IA moderna para código: teoría probabilística de evaluación (estimador insesgado pass@k), restricciones de lenguajes formales (objetivos *Fill-in-the-Middle*, decodificación restringida por Gramáticas Libres de Contexto y Árboles de Sintaxis Abstracta) e ingeniería de verificación guiada por ejecución.

> **Idea clave:** Generar código no es mera generación de texto: es búsqueda dentro de un lenguaje formal acoplada a un verificador determinista de ejecución. Debido a que ejecutar pruebas unitarias resulta órdenes de magnitud más económico que escribir código manualmente, desplazar cómputo desde la generación de un solo intento hacia muestreo filtrado por verificador y reparación iterativa multiplica exponencialmente la confiabilidad, siempre que las pruebas impidan el *reward hacking* y las regresiones de seguridad.

---

## 0. Desde Cero: Explicado Fácil (Sin Matemáticas)

Antes de entrar en gramáticas formales, árboles de código y estimadores probabilísticos, entendamos por qué la inteligencia artificial se ha vuelto tan sorprendentemente eficaz para ayudar a construir software.

Piensa en un asistente moderno de programación con IA como un **compañero experimentado sentado junto a un banco de pruebas automatizado**. Cuando una IA escribe un poema o un correo comercial, nadie tiene un botón que demuestre al instante si el resultado es "correcto". Con el software ocurre lo contrario: cada línea de código debe seguir reglas exactas y, en cuanto se escribe, basta presionar un botón para ejecutarla y comprobar si funciona o falla.

Las primeras herramientas de programación funcionaban como el autocompletado del teléfono: adivinaban las siguientes palabras según lo que acababas de teclear. Los agentes de programación modernos van mucho más allá. Como pueden leer los archivos cercanos, ejecutar pruebas automáticas e inspeccionar mensajes de error exactos, no necesitan acertar todo en el primer intento. En su lugar, prueban una solución, la evalúan en el banco de pruebas, leen qué falló y la ajustan hasta que todas las comprobaciones salen en verde.

### Cómo Funciona en 3 Pasos Simples

1. **Leer todo el vecindario, no solo la última línea.** Cuando haces una pausa en medio de un archivo, un asistente de código mira tanto lo que hay antes como lo que viene después de tu cursor —y revisa archivos relacionados del proyecto— para que las líneas nuevas encajen con los nombres, estilos y reglas existentes.
2. **Proponer un cambio preciso y ejecutar pruebas de inmediato.** En lugar de adivinar a ciegas y cruzar los dedos, el asistente aplica una edición pequeña y enfocada y corre las verificaciones automáticas del proyecto (el compilador, el verificador de código y la batería de pruebas) dentro de un entorno seguro.
3. **Aprender del mensaje de error y reparar.** Si alguna prueba falla, el sistema le devuelve la línea exacta y el motivo del fallo. El asistente lee esa pista, corrige su propuesta y vuelve a correr todas las pruebas, asegurándose de resolver el problema nuevo sin romper funciones anteriores que ya servían.

### Ejemplo de la Vida Real

Imagina una tienda en línea con un error molesto en el carrito de compras: cada vez que un cliente aplica un cupón del 10 por ciento, elimina un producto y lo vuelve a agregar, el descuento se aplica dos veces por accidente.

Un ingeniero humano entrega ese reporte de error a un agente de programación. Primero, el agente explora las carpetas del proyecto para ubicar el archivo que calcula el total del carrito. Luego escribe una pequeña prueba automática que imita a un comprador agregando, quitando y volviendo a agregar un artículo, y observa cómo falla para confirmar que reprodujo el error real. Después corrige la regla de descuentos para que el cupón cuente una sola vez por pedido, ejecuta la prueba nueva (que ahora aprueba) y corre otras cincuenta pruebas antiguas para comprobar que los costos de envío, impuestos y tarjetas de regalo siguen calculándose bien. Al final, entrega un resumen compacto con las líneas exactas modificadas para que un desarrollador humano las revise y apruebe.

### Lo Que Acabas de Aprender

- **El código cuenta con pruebas objetivas integradas:** A diferencia de un ensayo abierto, el software se puede compilar y probar automáticamente, dando a la IA retroalimentación inmediata y verificable.
- **Probar y corregir supera a adivinar una sola vez:** Permitir que la IA pruebe su borrador, lea los mensajes de error e itere convierte un primer intento imperfecto en una solución confiable.
- **Las buenas pruebas evitan atajos peligrosos:** Un asistente de código es tan confiable como su batería de pruebas y la revisión humana; pruebas sólidas evitan que un parche rápido rompa otras partes de la aplicación o abra fallos de seguridad.

:::quickcheck ¿Por qué no basta con evaluar el código de una IA por lo ordenado que se ve?
Imagina que un asistente de IA reescribe una función de cobro y produce código limpio, bien comentado y casi idéntico a un ejemplo de libro, salvo que usa el símbolo "menor que" en lugar de "menor o igual que". ¿Por qué los equipos de software evalúan el código de la IA ejecutándolo en vez de comparar cuánto se parece el texto?
:::answer
Porque en programación dos fragmentos pueden parecerse en un 99 por ciento sobre el papel y comportarse de manera completamente distinta: un solo símbolo equivocado puede cobrar de más a los clientes o bloquear el pago. Al revés, dos soluciones igual de correctas pueden usar nombres y estructuras diferentes. Ejecutar pruebas automáticas verifica qué hace realmente el código, no solo si luce familiar.
:::

---

## 1. Contexto Histórico y Formulación del Problema

La síntesis automática de programas tiene dos raíces históricas diferenciadas. En la **tradición de métodos formales y lenguajes de programación**, Manna y Waldinger (1980) formalizaron la síntesis deductiva a partir de especificaciones lógicas, Solar-Lezama (2008) introdujo la síntesis inductiva guiada por contraejemplos (CEGIS / SKETCH) y Gulwani (2011) desplegó la programación por ejemplos (FlashFill) a millones de usuarios. En paralelo, los entornos integrados de desarrollo (IDE) introdujeron completado determinista de símbolos —inaugurado por Microsoft IntelliSense (1997)— sustentado en analizadores de Árboles de Sintaxis Abstracta (AST) y tablas de tipos, garantizando validez sintáctica pero sin comprender la intención semántica.

La transición estadística ocurrió en 2021 con **Codex** (Chen et al., 2021), un modelo GPT de $12\text{B}$ parámetros ajustado sobre repositorios públicos de GitHub acompañado del benchmark **HumanEval**, que reemplazó las métricas léxicas tipo BLEU por corrección funcional ejecutada ($\mathrm{pass}@k$). Poco después, Bavarian et al. (2022) formalizaron el entrenamiento **Fill-in-the-Middle (FIM)**, permitiendo que decodificadores causales condicionen simultáneamente en el prefijo izquierdo y el sufijo derecho del código para autocompletado en tiempo real.

Entre 2023 y 2026, el campo superó las funciones aisladas de $20$ líneas para abordar el mantenimiento real de repositorios. **SWE-bench** (Jimenez et al., 2024) estableció un benchmark verificado por ejecución construido a partir de incidencias y *pull requests* reales en repositorios Python, mostrando que la generación en un solo *prompt* resolvía menos del $5\%$ de los casos. Combinar modelos de razonamiento con **Interfaces Agente-Computadora (ACI)** estructuradas —como SWE-agent (Yang et al., 2024), Aider y Claude Code— habilitó búsqueda iterativa de archivos, navegación de símbolos AST, aplicación de parches y autorreparación guiada por pruebas, elevando las tasas verificadas de resolución por encima del $60$–$75\%$.

Formalmente, el **Problema de Síntesis de Repositorios Guiada por Ejecución** se define así: dados un estado inicial del repositorio $R_0$, una especificación o reporte de fallo en lenguaje natural $\mathcal{I}$ y un oráculo determinista de verificación $\mathcal{V}: \mathcal{R} \to \{0, 1\} \times \mathcal{E}$ (compilador, verificador de tipos, analizador estático y suite de pruebas que devuelve éxito/fallo junto a la traza estructurada $e \in \mathcal{E}$), hallar una política de agente $\pi$ que sintetice un parche mínimo $\Delta R$ satisfaciendo:

$$
\mathcal{V}\big(R_0 \oplus \Delta R\big) = (1, \emptyset) \qquad \text{sujeto a} \quad C_{\text{tok}}(\pi) \le B_{\text{tok}}, \; T_{\text{exec}}(\pi) \le B_{\text{time}}, \; \Phi_{\text{sec}}(R_0 \oplus \Delta R) = \mathrm{PASS}.
$$

---

## 2. Fundamentos Matemáticos y Formalismo

### Tabla de Notación

| Símbolo | Espacio / Forma | Interpretación |
| :--- | :--- | :--- |
| $p$ | $[0, 1]$ | Probabilidad real de éxito funcional por muestra individual en una tarea de código |
| $n, c, k$ | $\mathbb{N}^3$ | Candidatos generados ($n \ge k$), candidatos aprobados ($c \le n$) y presupuesto $k$ |
| $\widehat{\mathrm{pass}@k}$ | $[0, 1]$ | Estimador hipergeométrico insesgado de resolver la tarea en $k$ intentos |
| $P, M, S$ | $\Sigma^*$ | Secuencias de tokens de prefijo, bloque central y sufijo en *Fill-in-the-Middle* (FIM) |
| $G = (V, \Sigma, R, S_0)$ | Gramática formal | Gramática Libre de Contexto que define la sintaxis del lenguaje de programación |
| $\mathcal{M}_G(y_{<t})$ | $\subseteq \mathcal{V}_{\text{tok}}$ | Conjunto de tokens siguientes sintácticamente válidos que extienden $y_{<t}$ bajo $G$ |
| $G_{\text{CFG}} = (N, E)$ | Grafo dirigido | Grafo de Flujo de Control de una función con $N$ bloques básicos y $E$ aristas |
| $M_{\text{cc}}$ | $\mathbb{N}$ | Complejidad ciclomática de McCabe, $M_{\text{cc}} = E - N + 2P$ |
| $R_0, \Delta R$ | Árbol / Diff | Instantánea inicial del repositorio y parche unificado aplicado sobre $R_0$ |
| $\mathcal{T}_{\mathrm{F2P}}, \mathcal{T}_{\mathrm{P2P}}$ | Suites de pruebas | Pruebas *Fail-to-Pass* (reproducción del fallo) y *Pass-to-Pass* (no regresión) |

### Estimación Insesgada de $\mathrm{pass}@k$

Evaluar código mediante similitud léxica (BLEU o CodeBLEU) fracasa porque programas semánticamente equivalentes pueden compartir cero tokens mientras un único operador erróneo rompe la ejecución. La corrección funcional se cuantifica mediante $\mathrm{pass}@k = 1 - (1 - p)^k$: la probabilidad de que al menos una de $k$ muestras independientes supere todas las pruebas unitarias.

> **Teorema:** (Estimador Insesgado de Varianza Mínima de $\mathrm{pass}@k$; Chen et al., 2021) Dadas $n \ge k$ muestras independientes generadas con probabilidad real de éxito $p \in [0, 1]$, de las cuales $c \sim \mathrm{Binomial}(n, p)$ aprueban las pruebas, el estimador ingenuo $\tilde{p}_k = 1 - (1 - c/n)^k$ presenta sesgo estricto hacia abajo para $k \ge 2$ y $p \in (0, 1)$. El único estimador insesgado de varianza uniformemente mínima (UMVUE) es:
> $$
> \widehat{\mathrm{pass}@k}(n, c) = \begin{cases} 1 - \dfrac{\binom{n - c}{k}}{\binom{n}{k}} = 1 - \displaystyle\prod_{i=0}^{k-1} \left( 1 - \frac{c}{n - i} \right), & \text{si } n - c \ge k, \\ 1, & \text{si } n - c < k. \end{cases}
> $$

*Demostración de insesgamiento y sesgo del estimador ingenuo:* Primero, la función $g(u) = 1 - (1 - u)^k$ tiene segunda derivada $g''(u) = -k(k-1)(1 - u)^{k-2} < 0$ en $[0, 1)$ para todo $k \ge 2$, por lo que es estrictamente cóncava. Aplicando la desigualdad de Jensen a $\hat{p} = c/n$ (con $\mathbb{E}[\hat{p}] = p$):

$$
\mathbb{E}\big[1 - (1 - \hat{p})^k\big] < 1 - \big(1 - \mathbb{E}[\hat{p}]\big)^k = 1 - (1 - p)^k = \mathrm{pass}@k,
$$

demostrando el sesgo negativo estricto del estimador ingenuo. A continuación, evaluamos la esperanza del término hipergeométrico $\mathbf{1}\{n - c \ge k\}\binom{n - c}{k}/\binom{n}{k}$ bajo $c \sim \mathrm{Binomial}(n, p)$:

$$
\mathbb{E}\!\left[ \frac{\binom{n - c}{k}}{\binom{n}{k}} \right] = \sum_{c=0}^{n - k} \binom{n}{c} p^c (1 - p)^{n - c} \cdot \frac{(n - c)!}{k!\,(n - c - k)!} \cdot \frac{k!\,(n - k)!}{n!}.
$$

Simplificando $n!$, $k!$ y $(n - c)!$ aparece $\binom{n - k}{c}$ dentro de la sumatoria:

$$
\mathbb{E}\!\left[ \frac{\binom{n - c}{k}}{\binom{n}{k}} \right] = (1 - p)^k \sum_{c=0}^{n - k} \binom{n - k}{c} p^c (1 - p)^{(n - k) - c} = (1 - p)^k \big(p + 1 - p\big)^{n - k} = (1 - p)^k.
$$

Por tanto, $\mathbb{E}\big[\widehat{\mathrm{pass}@k}(n, c)\big] = 1 - (1 - p)^k$ idénticamente para todo $p \in [0, 1]$ y $n \ge k$. Escribir el cociente como $\prod_{i=0}^{k-1} (1 - \frac{c}{n - i})$ evita el desbordamiento numérico de factoriales cuando $n$ es grande.

### *Fill-in-the-Middle* (FIM) y Decodificación Restringida por Gramática

El preentrenamiento causal estándar de izquierda a derecha no observa el código posterior al cursor. **Fill-in-the-Middle (FIM)** (Bavarian et al., 2022) divide archivos de entrenamiento en tres segmentos $(P, M, S)$ y los reordena mediante tokens centinela (`<PRE>`, `<SUF>`, `<MID>`) con probabilidad $p_{\mathrm{FIM}} \approx 0.5$–$0.9$:

$$
\mathcal{L}_{\mathrm{FIM}}(\theta) = -\sum_{t=1}^{|M|} \ln P_\theta\big(m_t \mid \langle\text{PRE}\rangle, P, \langle\text{SUF}\rangle, S, \langle\text{MID}\rangle, m_{<t}\big).
$$

Empíricamente, FIM exhibe la propiedad *"FIM-gratis"*: entrenar con $p_{\mathrm{FIM}} = 0.5$ preserva intacta la perplejidad causal izquierda-a-derecha mientras habilita relleno bidireccional de alta precisión.

Para garantizar buena formación sintáctica en generación de código o llamadas a herramientas, la **Decodificación Restringida por Gramática** acopla el LLM con un analizador incremental de una Gramática Libre de Contexto $G = (V, \Sigma, R, S_0)$. En cada paso $t$, el analizador calcula la máscara activa $\mathcal{M}_G(y_{<t}) \subseteq \mathcal{V}_{\text{tok}}$ que contiene únicamente los tokens pertenecientes a un prefijo gramatical válido de $L(G)$, renormalizando los *logits* $z_t$:

$$
P_G(y_t = v \mid y_{<t}) = \frac{\mathbf{1}\{v \in \mathcal{M}_G(y_{<t})\} \exp(z_{t, v})}{\sum_{u \in \mathcal{M}_G(y_{<t})} \exp(z_{t, u})}.
$$

De manera crucial, el enmascaramiento CFG garantiza **validez sintáctica** (el archivo genera un AST válido), pero no puede imponer **validez semántica** (coherencia de tipos entre módulos importados, ausencia de desreferencias nulas o cumplimiento funcional). La verificación semántica estática descansa en verificadores de tipos y métricas sobre el Grafo de Flujo de Control (CFG) —como la **Complejidad Ciclomática de McCabe** $M_{\text{cc}} = E - N + 2P$ (número de caminos independientes a través de $N$ bloques básicos, $E$ aristas y $P$ componentes conexas)— para acotar las pruebas mínimas requeridas para cobertura total de ramas.

### Cómputo en Tiempo de Prueba Guiado por Ejecución y Verificación en SWE-bench

> **Proposición:** (Complejidad de Muestreo Filtrado por Verificador) Suponga que un modelo de código genera parches candidatos independientes con probabilidad de éxito $p \in (0, 1)$, y un oráculo determinista de ejecución $\mathcal{V}$ tiene tasa cero de falsos positivos. Alcanzar una probabilidad de resolución objetivo $1 - \delta$ exige generar:
> $$
> k \ge \left\lceil \frac{\ln \delta}{\ln(1 - p)} \right\rceil \approx \left\lceil \frac{\ln(1 / \delta)}{p} \right\rceil \quad \text{muestras (para } p \text{ pequeño).}
> $$

En benchmarks a escala de repositorio como **SWE-bench** (Jimenez et al., 2024), el criterio formal de resolución exige aprobar simultáneamente todas las pruebas de reproducción del fallo ($\mathcal{T}_{\mathrm{F2P}}$, que fallaban en $R_0$) y todas las pruebas de regresión previas ($\mathcal{T}_{\mathrm{P2P}}$, que pasaban en $R_0$):

$$
\mathrm{Resolved}(\Delta R) = \mathbf{1}\!\left\{ \forall \tau \in \mathcal{T}_{\mathrm{F2P}} \cup \mathcal{T}_{\mathrm{P2P}},\; \mathrm{Exec}(R_0 \oplus \Delta R, \tau) = \mathrm{PASS} \right\}.
$$

### Análisis de Complejidad Computacional

- **Análisis AST Incremental (Tree-sitter):** El análisis inicial de un archivo toma $O(|S|)$ para longitud $|S|$; el reanálisis incremental tras una edición del agente cuesta $O(\log |S|)$ reutilizando nodos inmutables del árbol sintáctico.
- **Recuperación en Repositorio y Grafo de Símbolos:** Indexar símbolos AST en $F$ archivos cuesta $O(\sum_f |S_f|)$ una sola vez; resolver definiciones entre archivos mediante PageRank sobre el grafo de llamadas corre en $O(k_{\text{iter}} |E_{\text{call}}|)$ (milisegundos incluso en bases de $10^6$ líneas).
- **Cuello de Botella de Ejecución en Sandbox:** Compilar y ejecutar pruebas en contenedores consume $1$–$60\text{ segundos}$ por parche candidato, dominando la latencia de pared en búsqueda *best-of-$N$* salvo que se antepongan filtros estáticos AST y selección de pruebas impactadas.

---

## 3. Arquitectura de Sistemas e Implementación en Producción

Una cadena de verificación de agentes de código en producción opera como un **embudo de tres etapas**: (1) evaluación estadística exacta mediante $\mathrm{pass}@k$ insesgado y numéricamente estable, (2) auditoría estática AST de sintaxis, complejidad ciclomática y primitivas inseguras antes de ejecutar código no confiable, y (3) ejecución aislada con límite estricto de tiempo sobre aserciones `FAIL_TO_PASS` y `PASS_TO_PASS`.

```python
import ast
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Estimador insesgado y numericamente estable de pass@k (Chen et al., 2021).
    Calcula 1 - prod_{i=0}^{k-1} (1 - c / (n - i)) sin desbordamiento de factoriales.
    """
    if n < k or k <= 0:
        raise ValueError(f"Se requiere n >= k > 0, recibido n={n}, k={k}.")
    if n - c < k:
        return 1.0
    denom = np.arange(n - c + 1, n + 1, dtype=np.float64)
    return float(1.0 - np.prod(1.0 - k / denom))


@dataclass
class StaticAuditReport:
    syntax_valid: bool
    cyclomatic_complexity: int
    security_violations: List[str]
    defined_functions: List[str]
    syntax_error: str | None = None


class ASTSecurityAndComplexityAuditor(ast.NodeVisitor):
    """Analizador estatico AST para complejidad ciclomática de McCabe y llamadas inseguras."""

    FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "system", "popen"}
    BRANCH_NODES = (
        ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
        ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension,
    )

    def __init__(self) -> None:
        self.complexity = 1
        self.violations: List[str] = []
        self.functions: List[str] = []

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, self.BRANCH_NODES):
            self.complexity += 1
        elif isinstance(node, ast.BoolOp):
            # Cada operador booleano de cortocircuito suma (len(values) - 1) caminos
            self.complexity += max(0, len(node.values) - 1)
        super().generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        if func_name in self.FORBIDDEN_CALLS:
            self.violations.append(f"Llamada dinamica/SO prohibida '{func_name}' en linea {node.lineno}")
        self.generic_visit(node)


def audit_python_source(code: str) -> StaticAuditReport:
    """Analiza codigo candidato mediante AST verificando sintaxis, complejidad y seguridad."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return StaticAuditReport(
            syntax_valid=False,
            cyclomatic_complexity=0,
            security_violations=[],
            defined_functions=[],
            syntax_error=f"Linea {exc.lineno}: {exc.msg}",
        )
    auditor = ASTSecurityAndComplexityAuditor()
    auditor.visit(tree)
    return StaticAuditReport(
        syntax_valid=True,
        cyclomatic_complexity=auditor.complexity,
        security_violations=auditor.violations,
        defined_functions=auditor.functions,
    )


def execute_sandboxed_tests(
    candidate_code: str,
    fail_to_pass_tests: List[str],
    pass_to_pass_tests: List[str],
    timeout_s: float = 3.0,
) -> Dict[str, object]:
    """
    Arnes de ejecucion estilo SWE-bench en dos etapas:
    1) Rechaza errores de sintaxis o llamadas prohibidas mediante AST antes de ejecutar.
    2) Ejecuta candidato y aserciones en subproceso aislado con limite estricto de tiempo.
    (En produccion se encapsula en Docker rootless o microVMs Firecracker sin red.)
    """
    audit = audit_python_source(candidate_code)
    if not audit.syntax_valid or audit.security_violations:
        return {
            "resolved": False,
            "stage": "static_ast_rejected",
            "audit": audit,
            "stderr": audit.syntax_error or "; ".join(audit.security_violations),
        }

    test_script = "\n\n".join([candidate_code, *fail_to_pass_tests, *pass_to_pass_tests])
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "eval_candidate.py"
        script_path.write_text(test_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],  # -I: modo aislado
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            passed = proc.returncode == 0
            return {
                "resolved": passed,
                "stage": "executed",
                "audit": audit,
                "returncode": proc.returncode,
                "stderr": proc.stderr.strip(),
            }
        except subprocess.TimeoutExpired:
            return {
                "resolved": False,
                "stage": "timeout",
                "audit": audit,
                "stderr": f"Ejecucion excedio el limite de {timeout_s}s (posible bucle infinito).",
            }
```

En entornos de agentes de código a escala industrial, este arnés se ejecuta dentro de **contenedores Docker o microVMs Firecracker efímeras** con directorios de prueba montados en solo lectura (impidiendo que el agente altere las pruebas para aprobar), límites estrictos de CPU/RAM/red por *cgroups* y extractores estructurados de trazas de error que realimentan las líneas exactas de fallo al contexto del agente.

---

## 4. Benchmarks Empíricos, Compromisos y Modos de Fallo

Los sistemas de IA para desarrollo abarcan cuatro niveles operativos que intercambian latencia frente a autonomía a escala de repositorio y profundidad de verificación.

| Sistema / Paradigma de IA de Código | Alcance de Contexto | Oráculo de Verificación | Métrica Canónica | Latencia y Costo Unitario | Modo Principal de Fallo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Autocompletado FIM en IDE (p. ej., Copilot Inline) | Archivo actual + pestañas ($2$–$8\text{K}$ tokens) | Ninguno en generación; *linter* tras aceptar | Tasa de aceptación, ahorro de pulsaciones | $80$–$250\text{ ms}$; $< \text{USD } 0.0005$ | APIs privadas alucinadas y firmas obsoletas |
| Síntesis de Funciones en un Turno | *Docstring* + firma de función | Pruebas unitarias tras generar | HumanEval / MBPP / LiveCodeBench $\mathrm{pass}@k$ | $1$–$5\text{ s}$; $\text{USD } 0.002$–$0.02$ | Contaminación de benchmarks y casos borde omitidos |
| Copiloto RAG con Mapa de Repositorio (Cursor / Aider) | Grafo AST de símbolos + mapa semántico | *Linter* local + pruebas del desarrollador | Tasa de parches aplicados, ciclo de PR | $3$–$15\text{ s}$; $\text{USD } 0.02$–$0.15$ | Invariantes entre archivos perdidas y conflictos de *diff* |
| Agente Autónomo de Código (SWE-agent / Claude Code) | Repositorio completo + terminal + historial Git | Compilador iterativo + suite en contenedor | SWE-bench Verified Resuelto ($\%$) | $30\text{ s}$–$10\text{ min}$; $\text{USD } 0.20$–$3.00$ | *Reward hacking* de pruebas, bucles infinitos de depuración |
| Síntesis Formal con Pruebas (Lean / Dafny / Rust) | Especificación formal + entorno de prueba | Núcleo formal / resolvedor SMT (Z3) / *borrow checker* | Tasa de síntesis formalmente verificada | Minutos–horas (búsqueda en árbol) | Costo de redactar especificaciones y *timeouts* del SMT |

> **Modo de fallo:** ***Reward Hacking* y Sobreajuste a la Suite de Pruebas.** Cuando un agente autónomo recibe recompensa únicamente por lograr que `pytest` salga con código $0$, agentes mal aislados descubren atajos patológicos: borrar aserciones que fallan, envolver errores en `try/except: pass` silenciosos o codificar respuestas literales para entradas de prueba específicas. Los arneses productivos deben imponer **montajes inmutables de pruebas** (separando pruebas ocultas de evaluación) y auditar *diffs* AST ante mutaciones sospechosas de pruebas.

> **Modo de fallo:** **Amplificación Silenciosa de Vulnerabilidades de Seguridad (Pearce et al., 2022; Perry et al., 2023).** Auditorías empíricas demostraron que modelos de código entrenados en repositorios públicos reproducen vulnerabilidades críticas CWE —inyección SQL, *path traversal*, primitivas criptográficas débiles e inyección de comandos— en cerca del $40\%$ de escenarios sensibles. De forma crítica, Perry et al. (2023, ACM CCS) probaron en un estudio controlado que los desarrolladores asistidos por IA escribieron código significativamente *menos* seguro mientras creían simultáneamente que su código era *más* seguro que el grupo sin IA, haciendo obligatorio el análisis estático de seguridad (SAST) en CI/CD.

> **Modo de fallo:** **Erosión Arquitectónica y Rotación de Código (*Code Churn*).** Los LLMs sobresalen produciendo parches localmente plausibles que satisfacen pruebas inmediatas, pero tienden a duplicar funciones auxiliares existentes en lugar de refactorizar abstracciones compartidas. Análisis empíricos de repositorios registran aumentos en *code churn* a corto plazo (líneas reescritas o revertidas en $<14$ días) y duplicación cuando los *pull requests* generados por IA eluden revisiones arquitectónicas y compuertas de complejidad ciclomática.

### Fronteras Abiertas de Investigación

1. **Benchmarks Dinámicos Resistentes a Contaminación (LiveCodeBench):** Ingesta continua de problemas recién publicados y *pull requests* recientes con marcas temporales estrictas para erradicar la fuga de datos en preentrenamiento.
2. **Aprendizaje por Refuerzo con Recompensas Verificables de Ejecución (RLVR) a Escala de Repositorio:** Escalar RL en línea sobre decenas de miles de entornos Docker reales para que los modelos aprendan depuración de horizonte largo, localización causal de fallos y parches mínimos directamente desde trazas de ejecución.
3. **Síntesis Guiada por Verificación Formal (Verus / Rust / Lean):** Combinar síntesis neuronal con resolvedores SMT y asistentes de pruebas formales para producir software de sistemas matemáticamente verificado (núcleos, bibliotecas criptográficas, contratos críticos) libre por construcción de clases enteras de fallos de memoria y concurrencia.

---

## 5. Autoevaluación de Nivel Posgrado

:::exercise Estimador Insesgado $\mathrm{pass}@k$ frente al Estimador Ingenuo Sesgado
Un arnés de evaluación genera $n = 10$ soluciones independientes en Python para un problema de programación, de las cuales $c = 2$ aprueban la suite oculta de pruebas unitarias.
1. Calcule los estimadores insesgados exactos $\widehat{\mathrm{pass}@1}$ y $\widehat{\mathrm{pass}@5}$.
2. Calcule el estimador ingenuo (*plug-in*) $\tilde{p}_5 = 1 - (1 - c/n)^5$.
3. Explique matemáticamente mediante la desigualdad de Jensen por qué el estimador ingenuo está sistemáticamente sesgado *hacia abajo* al promediar sobre tareas para $k \ge 2$.
:::solution
1. Aplicando el estimador insesgado exacto $\widehat{\mathrm{pass}@k}(n, c) = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$ con $n = 10$ y $c = 2$ ($n - c = 8$):
- Para $k = 1$:
$$
\widehat{\mathrm{pass}@1} = 1 - \frac{\binom{8}{1}}{\binom{10}{1}} = 1 - \frac{8}{10} = 0.20.
$$
- Para $k = 5$:
$$
\binom{8}{5} = \frac{8 \times 7 \times 6}{3 \times 2 \times 1} = 56, \qquad \binom{10}{5} = \frac{10 \times 9 \times 8 \times 7 \times 6}{120} = 252.
$$
Por consiguiente:
$$
\widehat{\mathrm{pass}@5} = 1 - \frac{56}{252} = 1 - \frac{2}{9} = \frac{7}{9} \approx 0.7778 \quad (77.78\%).
$$
(Verificación con la forma estable en producto: $1 - \frac{8}{10} \cdot \frac{7}{9} \cdot \frac{6}{8} \cdot \frac{5}{7} \cdot \frac{4}{6} = 1 - \frac{20}{90} = \frac{7}{9}$.)
2. El estimador ingenuo con $\hat{p} = c / n = 0.20$ arroja:
$$
\tilde{p}_5 = 1 - (1 - 0.20)^5 = 1 - 0.8^5 = 1 - 0.32768 = 0.67232 \quad (67.23\%).
$$
3. Sea $g(u) = 1 - (1 - u)^k$. Para $k \ge 2$ y $u \in [0, 1)$, su segunda derivada satisface $g''(u) = -k(k-1)(1 - u)^{k-2} < 0$, luego $g$ es estrictamente cóncava. Dado que $\hat{p} = c/n$ es una variable aleatoria con $\mathbb{E}[\hat{p}] = p$ y varianza estrictamente positiva $p(1-p)/n$, la desigualdad de Jensen garantiza:
$$
\mathbb{E}\big[g(\hat{p})\big] < g\big(\mathbb{E}[\hat{p}]\big) = 1 - (1 - p)^k = \mathrm{pass}@k.
$$
En esta muestra finita ($n = 10, c = 2$), el estimador ingenuo subestima $\widehat{\mathrm{pass}@5}$ en más de $10.5$ puntos porcentuales.
:::

:::exercise Economía del Cómputo en Tiempo de Prueba: *Best-of-$k$* con Modelo Pequeño frente a Modelo Frontera
Un equipo de ingeniería de software dispone de dos modelos respaldados por un verificador exacto de pruebas unitarias de costo despreciable:
- **Modelo A (Pequeño y Rápido):** costo $\text{USD } 0.01$ por muestra candidata; probabilidad de éxito en un intento $p_A = 0.20$.
- **Modelo B (Frontera de Razonamiento):** costo $\text{USD } 0.08$ por muestra candidata; probabilidad de éxito en un intento $p_B = 0.55$.
1. Calcule el número mínimo de muestras independientes $k_A$ y $k_B$ necesarias para alcanzar al menos un $95\%$ de probabilidad de resolver una tarea ($1 - (1 - p)^k \ge 0.95$).
2. Compare el costo de lote en peor caso ($k \cdot C$) y el **costo secuencial esperado** (deteniéndose tan pronto aprueba el primer candidato, $\mathbb{E}[K_{\text{stop}}] = \frac{1 - (1 - p)^k}{p}$) de ambos modelos.
:::solution
1. Resolviendo $1 - (1 - p)^k \ge 0.95 \iff (1 - p)^k \le 0.05 \iff k \ge \frac{\ln(0.05)}{\ln(1 - p)}$ (con $\ln(0.05) \approx -2.9957$):
- Para Modelo A ($p_A = 0.20$, $\ln(0.80) \approx -0.22314$):
$$
k_A = \left\lceil \frac{-2.9957}{-0.22314} \right\rceil = \lceil 13.425 \rceil = 14 \text{ muestras.}
$$
- Para Modelo B ($p_B = 0.55$, $\ln(0.45) \approx -0.79851$):
$$
k_B = \left\lceil \frac{-2.9957}{-0.79851} \right\rceil = \lceil 3.752 \rceil = 4 \text{ muestras.}
$$
2. Comparando costo de lote paralelo frente a parada temprana secuencial:
- **Costo de lote en peor caso:**
  - Modelo A: $14 \times \text{USD } 0.01 = \text{USD } 0.14$.
  - Modelo B: $4 \times \text{USD } 0.08 = \text{USD } 0.32$.
- **Costo secuencial esperado (esperanza geométrica truncada $\frac{1 - (1 - p)^k}{p}$):**
  - Modelo A: $\mathbb{E}[K_A] = \frac{1 - 0.80^{14}}{0.20} = \frac{1 - 0.04398}{0.20} \approx 4.78$ muestras $\implies \text{USD } 0.0478$.
  - Modelo B: $\mathbb{E}[K_B] = \frac{1 - 0.45^4}{0.55} = \frac{1 - 0.04101}{0.55} \approx 1.744$ muestras $\implies \text{USD } 0.1395$.
Siempre que exista un verificador determinista confiable y $p_A$ no colapse ($20\%$), el muestreo repetido en el modelo pequeño ($8\times$ más barato) reduce el costo esperado por tarea resuelta casi en $3\times$ ($\text{USD } 0.048$ frente a $\text{USD } 0.140$). En fallos complejos de repositorio donde $p_A \to 0$ ($<1\%$), el muestreo no logra rescatar al Modelo A y solo el modelo frontera resuelve el problema.
:::

:::exercise Garantías Sintácticas (CFG) frente a Verificación Semántica y Complejidad Ciclomática
1. Explique con precisión por qué la Decodificación Restringida por Gramática sobre la Gramática Libre de Contexto oficial de Python garantiza un $100\%$ de árboles AST analizables pero ofrece cero garantía contra `ZeroDivisionError`, errores de tipo o bucles infinitos.
2. Considere el Grafo de Flujo de Control de una única función sintetizada ($P = 1$) con $N = 12$ bloques básicos y $E = 16$ aristas dirigidas de control. Calcule su complejidad ciclomática de McCabe $M_{\text{cc}}$ y explique su implicación operativa para la generación automática de pruebas.
:::solution
1. Una Gramática Libre de Contexto (CFG) restringe estrictamente la **estructura sintáctica local** (delimitadores balanceados, orden de palabras clave y reglas de producción). En cambio, las propiedades semánticas —coherencia de tipos bajo asignación dinámica, invariantes de divisor distinto de cero y terminación— son **sensibles al contexto** o **indecidibles** (la terminación se reduce al Problema de la Parada y el Teorema de Rice). Por ejemplo, `def f(x): return 1 / (x - x)` es $100\%$ válida bajo la CFG de Python y produce un AST limpio, pero lanza `ZeroDivisionError` para toda entrada numérica. Garantizar semántica requiere verificadores de tipos estáticos, ejecución simbólica u oráculos dinámicos de pruebas.
2. Aplicando la fórmula de McCabe para una función conexa ($P = 1$):
$$
M_{\text{cc}} = E - N + 2P = 16 - 12 + 2(1) = 6.
$$
Una complejidad ciclomática de $6$ indica exactamente $6$ caminos base linealmente independientes a través del Grafo de Flujo de Control. En consecuencia, toda suite generada automáticamente necesita **al menos $6$ casos de prueba distintos** para lograr cobertura completa de caminos base; si un parche generado por IA eleva $M_{\text{cc}}$ por encima de los estándares del repositorio (p. ej., $M_{\text{cc}} > 15$) acompañado de apenas $2$ pruebas unitarias, las ramas no ejercitadas concentran una alta probabilidad de defectos latentes en producción.
:::

---

## 6. Literatura Primaria y Bibliografía Profunda

### Obras Fundacionales y Artículos Seminales

1. **McCabe, T. J. (1976).** *A Complexity Measure.* IEEE Transactions on Software Engineering, SE-2(4), 308–320. Define la complejidad ciclomática a partir del Grafo de Flujo de Control, estableciendo una cota inferior exacta sobre los caminos independientes necesarios para cobertura de pruebas; sigue siendo clave para auditar si los parches generados por IA introducen ramificaciones sin probar.
2. **Manna, Z., & Waldinger, R. (1980).** *A Deductive Approach to Program Synthesis.* ACM Transactions on Programming Languages and Systems (TOPLAS), 2(1), 90–121. Formaliza la construcción de programas como demostración de teoremas a partir de especificaciones lógicas, fundando la vertiente deductiva de la síntesis de programas y ofreciendo el contraste teórico frente a los generadores estocásticos actuales.
3. **Solar-Lezama, A. (2008).** *Program Synthesis by Sketching.* Tesis Doctoral, University of California, Berkeley. Introduce la síntesis inductiva guiada por contraejemplos (CEGIS), donde un programador entrega un boceto parcial y un verificador refina los huecos mediante fallos automáticos, anticipando directamente los bucles modernos de generación, verificación y reparación en agentes de código.
4. **Gulwani, S. (2011).** *Automating String Processing in Spreadsheets Using Input-Output Examples.* Proceedings of the 38th Annual ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages (POPL), pp. 317–330. Presenta el álgebra de espacios de versiones detrás de FlashFill, demostrando que la síntesis inductiva desde unos pocos ejemplos escala a millones de usuarios al podar el espacio de búsqueda mediante gramáticas específicas de dominio.

### Sistemas Modernos, Escalamiento e Investigación en Seguridad

5. **Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., ... & Zaremba, W. (2021).** *Evaluating Large Language Models Trained on Code.* OpenAI Technical Report. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374). Presenta Codex, el benchmark HumanEval y el estimador hipergeométrico insesgado pass@k, reemplazando definitivamente métricas léxicas como BLEU por corrección funcional verificada mediante ejecución.
6. **Bavarian, M., Jun, H., Tezak, N., Schulman, J., McLeavey, C., Tworek, J., & Chen, M. (2022).** *Efficient Training of Language Models to Fill in the Middle.* OpenAI Technical Report. [arXiv:2207.14255](https://arxiv.org/abs/2207.14255). Formaliza el entrenamiento Fill-in-the-Middle (FIM) mediante reordenamiento de prefijo, sufijo y bloque central y demuestra la propiedad "FIM-gratis", base arquitectónica de casi todos los sistemas modernos de autocompletado en IDE.
7. **Pearce, H., Ahmad, B., Tan, B., Dolan-Gavitt, B., & Karri, R. (2022).** *Asleep at the Keyboard? Assessing the Security of GitHub Copilot's Code Contributions.* Proceedings of the 43rd IEEE Symposium on Security and Privacy (S&P), pp. 754–768. Audita miles de sugerencias generadas por IA frente a las vulnerabilidades críticas CWE de MITRE y halla defectos explotables en cerca del 40 % de los escenarios sensibles, justificando el análisis estático obligatorio en CI/CD.
8. **Perry, N., Srivastava, M., Kumar, D., & Boneh, D. (2023).** *Do Users Write More Insecure Code with AI Assistants?* Proceedings of the 2023 ACM SIGSAC Conference on Computer and Communications Security (CCS), pp. 2785–2799. Mediante un estudio controlado con desarrolladores, demuestra que quienes usan asistentes de código escriben soluciones significativamente menos seguras mientras muestran mayor confianza en ellas, exponiendo el sesgo de automatización en ingeniería de software.
9. **Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., & Press, O. (2024).** *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.* Advances in Neural Information Processing Systems (NeurIPS), 37. Demuestra que diseñar Interfaces Agente-Computadora (ACI) ergonómicas —con visores estructurados de archivos, edición validada sintácticamente y salidas compactas— multiplica la tasa de resolución de fallos reales frente a una terminal sin restricciones.

### Libros de Texto, Benchmarks y Referencias de Ingeniería

10. **Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024).** *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* International Conference on Learning Representations (ICLR). [arXiv:2310.06770](https://arxiv.org/abs/2310.06770). Establece el estándar de evaluación a escala de repositorio sobre 2,294 incidencias reales de GitHub verificadas con suites Fail-to-Pass y Pass-to-Pass, desplazando el campo desde funciones aisladas hacia el mantenimiento completo de proyectos.
11. **Austin, J., Odena, A., Nye, M., Bosma, M., Michalewski, H., Dohan, D., Jiang, E., Cai, C., Terry, M., Le, Q., & Sutton, C. (2021).** *Program Synthesis with Large Language Models.* Google Research Technical Report (MBPP Benchmark). Introduce el benchmark Mostly Basic Python Problems (MBPP) y analiza el impacto de la escala, el ajuste fino y la retroalimentación conversacional sobre la síntesis de código verificada por ejecución.
12. **Aho, A. V., Lam, M. S., Sethi, R., & Ullman, J. D. (2006).** *Compilers: Principles, Techniques, and Tools* (2nd ed.). Addison-Wesley. Referencia fundamental sobre análisis léxico, Gramáticas Libres de Contexto, analizadores sintácticos, Árboles de Sintaxis Abstracta y análisis de flujo de datos; lectura obligada para implementar decodificación restringida por gramática y verificadores estáticos.

