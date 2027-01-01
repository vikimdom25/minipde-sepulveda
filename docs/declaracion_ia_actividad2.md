# Declaración de uso de IA · Actividad 2

> Registro del uso de IA en la Actividad 2, resumido en el apartado 6 del informe.
> La columna de validación recoge solo comprobaciones **automáticas o hechas por la
> herramienta**. Las revisiones personales van en la última sección.

## Herramienta

Claude (Anthropic), modelo Claude Opus 5.6, a través de Claude Code.

## Tareas, partes afectadas y validación

| Fecha | Tarea | Partes afectadas | Validación realizada |
|---|---|---|---|
| 2027-01-01 | Implementación de las funciones $R(z)$, los cuatro integradores y el modelo de advección-difusión | `src/minipde/time_integration.py`, `src/minipde/models/advection_diffusion.py` | `pytest -q`: 183/183 (81 nuevas). Cada integrador se compara con su $R(z)$, su orden teórico y, en el caso implícito, con `numpy.linalg.solve`. |
| 2027-01-01 | Diseño de las pruebas | `tests/test_time_integration.py`, `tests/test_advection_diffusion.py` | Se introdujeron 11 errores a propósito (etapas de RK4 y Heun, signo de $A$, índices periódicos, condición de estabilidad, polo de Euler implícito…) y las pruebas detectaron los 11. |
| 2027-01-01 | Script de experimentos, figuras y tablas | `examples/activity2_stability.py`, `results.csv`, `figures/actividad2/`, `results/actividad2/` | Dos ejecuciones seguidas dan un `results.csv` idéntico salvo los tiempos. Las figuras se revisaron visualmente y se corrigieron solapamientos y formatos. |
| 2027-01-01 | Deducciones y borrador del informe | `reports/actividad2/`, `docs/actividad2_deducciones.md` | Fórmulas contrastadas con el cálculo: $R(z)$ frente a un paso del integrador, autovalores frente a $Av=\lambda v$, condiciones de von Neumann en un barrido de $(r,C)$ y constantes de error frente a los errores medidos. |
| 2027-01-01 | Bibliografía | Informe | Referencias [1], [2] y [4] comprobadas mediante búsqueda web; [3] procede de la Actividad 1. |

## Decisión que requiere confirmación

El enunciado disponible está cortado en el apartado 3.2, punto 3 («Añade dos
experimentos con Euler explícit…»). Se interpretó como dos pasos a ambos lados del
límite de estabilidad $\Delta t=0{,}2$ (efectivos: 0,1818 y 0,2222), y se añadió el
propio límite.

## Revisión personal del autor

**[Pendiente de completar por el autor: qué partes ha leído, qué deducciones ha
repetido a mano y qué ha corregido.]**
