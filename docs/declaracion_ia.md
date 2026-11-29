# Declaración de uso de IA · Actividad 1

> Borrador vivo: se actualiza a medida que avanza el trabajo y se resume en
> la sección "Declaración de uso de IA" del informe. Las partes marcadas con
> **[completar]** son revisiones personales del estudiante.

## Herramienta

Claude (Anthropic), modelo Claude Opus, usado a través de Claude Code en VS Code.

## Tareas, partes afectadas y validación

| Fecha | Tarea | Partes afectadas | Validación realizada |
|---|---|---|---|
| 2026-11-28 | Revisión del estado del repositorio frente a los requisitos del enunciado | — (diagnóstico) | **[completar]** |
| 2026-11-28 | Propuesta del caso físico (anti-hielo electrotérmico) y búsqueda de referencias | `docs/actividad1_formulacion.md` | Datos bibliográficos comprobados mediante búsqueda web. Parámetros físicos pendientes de contrastar con la bibliografía. **[completar]** |
| 2026-11-28 | Redacción de la formulación y deducción de q(x) manufacturada | `docs/actividad1_formulacion.md` | **[completar: comprobación independiente de la derivada]** |
| 2026-11-28 | Derivación de la discretización, error de truncamiento y balance | `docs/actividad1_discretizacion.md` | Las predicciones se comprobaron numéricamente: p = 2,000 con media celda, p = 1 con diferencia hacia atrás, defecto de balance de 2,8·10⁻¹³ y exactitud nodal del caso físico. La comprobación reveló que la fila de Dirichlet sin escalar empeoraba κ(A) en un factor de 60 a 170, y se corrigió. **[completar: revisión personal de §5]** |
| 2026-11-29 | Diseño de los tests (45) y del caso de libro (pared compuesta de Incropera) | `tests/test_diffusion_stationary.py` | Se ejecutaron contra una implementación de referencia (45/45) y contra dos implementaciones con errores introducidos a propósito: Robin sin Q_M (fallan 7) y media aritmética (fallan 4). La solución del caso de libro (140/115/105 °C) se recalculó a mano. |
| 2026-11-29 | Implementación del modelo | `src/minipde/boundary_conditions.py`, `src/minipde/models/diffusion_stationary.py`, `l2_error` en `src/minipde/verification.py` | `pytest -q`: 62/62. **[completar: lectura y revisión personal del código]** |

| 2026-11-29 | Script reproducible de figuras y tablas, solución analítica por capas del caso físico, y sección del README | `examples/activity1_diffusion.py`, `README.md` | Se comparó con las predicciones de la discretización (p = 2,000; control p ≈ 1; balance de 10⁻¹³). La referencia del caso físico se cambió de una solución numérica (comparación circular) a la analítica por capas, con un error de 10⁻¹¹ °C. Las figuras se revisaron visualmente y se corrigieron solapamientos. **[completar]** |
| 2026-11-29 | Reorganización de scripts sueltos en `examples/`; auditoría numérica (truncamiento, redondeo, cancelación, sumas de magnitudes dispares); estudio de redondeo | `examples/lab_*.py`, `examples/compare_poisson_solvers.py`, `examples/activity1_diffusion.py`, `.gitignore` | Se ejecutaron los scripts movidos. El crecimiento del redondeo medido (unas 217 veces) se comparó con la teoría ε\|u\|/h² (256). El h óptimo predicho, ≈ 2·10⁻⁴, coincide con el mínimo medido. **[completar]** |
| 2026-11-29 | Comprobación en un clon limpio con `.venv` nuevo; limpieza con `ruff`; corrección de un error de sintaxis heredado en `quadratic_roots.py`; metadatos y licencia; búsqueda de fuentes para los parámetros físicos y estimación de $h_R$ con correlación | Todo el repositorio (estilo), `pyproject.toml`, `LICENSE`, `docs/*.md` | En el clon: 62/62 tests, script sin errores y figuras idénticas byte a byte. Todos los ejemplos se volvieron a ejecutar tras `ruff --fix`. Una atribución bibliográfica errónea se detectó y se corrigió durante la revisión. **[completar: verificar las fuentes 11–17]** |
| 2026-11-29 | Borrador del informe en LaTeX, exportación automática de las tablas a `.tex` y script de empaquetado para Overleaf | `reports/actividad1/`, `reports/build_overleaf_zip.py`, `examples/activity1_diffusion.py` | Comprobación estática del `.tex`: llaves, entornos, citas, referencias cruzadas y longitud del resumen (~188 palabras). **No se compiló en local porque no hay LaTeX instalado.** **[completar: compilación en Overleaf y revisión del texto]** |
| 2026-11-29 | Corrección de la tolerancia de uniformidad de malla y validación de Thomas | `src/minipde/mesh.py`, `src/minipde/linear_solvers.py`, tests | Tests de regresión (N = 10⁶ con L = 2 mm), de tamaños incoherentes y de pivote nulo: 87/87 |
| 2026-11-29 | Estudio de interfaces no alineadas (7 mecanismos, barrido N = 11–401, dos geometrías), método `harmonic_integral` con `breakpoints` y diagnóstico de redondeo | `src/minipde/models/diffusion_stationary.py`, `examples/interface_alignment_study.py`, `examples/activity1_diffusion.py`, `docs/actividad1_alineacion.md`, `docs/*`, informe | El diseño lo aprobó el estudiante antes de ejecutarlo. Comprobación independiente con la pared de Incropera (pendiente 1,993). Se detectó que el cambio de método alteraba el estudio de redondeo; se aisló la causa (Δx nominal frente a real) con una tabla de diagnóstico antes de documentarlo. 100/100 tests. **[completar]** |
| 2026-11-29 | Búsqueda bibliográfica sobre la condición de la cara interior; cambio de T₀ = 5 °C a T₀ = T∞; tabla de cotas (adiabática, Robin, Dirichlet) con solución analítica; tabla de error de los flujos de frontera | `examples/activity1_diffusion.py`, `docs/actividad1_formulacion.md`, informe | Datos bibliográficos de Bennani et al. (2023) y Bu et al. (2020) verificados por búsqueda. La cota adiabática, q''_min = h_R·20 = 10 kW/m², se comprobó en forma cerrada. El solver reproduce la solución analítica en las filas Dirichlet (comprobación con `assert` en el script). Se detectó que T₀ = 5 °C daba q''_min por debajo de la cota adiabática, es decir, era incoherente. 100/100 tests. **[completar]** |
| 2026-11-29 | Limpieza del código heredado: `verification.py` y `linear_solvers.py` legibles y con docstrings; Gauss-Seidel sobre CSR; validación de malla centralizada en `mesh.uniform_spacing`; residuo del ejemplo con `verification.relative_residual` | `src/minipde/{verification,linear_solvers,poisson,operators}.py`, `examples/activity1_diffusion.py` | Comparación antes/después en Poisson con N = 81: mismas iteraciones (Jacobi 20000, Gauss-Seidel 13436) y la misma solución hasta ~10⁻¹⁴; Gauss-Seidel pasa de 24,7 s a 5,7 s. 100/100 tests. El residuo de la Tabla 1 cambia solo en la última cifra (~10⁻¹⁵). |

## Cambios introducidos tras la revisión personal

- **[completar]**
