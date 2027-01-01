# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

En Linux/macOS, el entorno se activa con `source .venv/bin/activate`.

## Actividad 1 · Difusión estacionaria con conductividad variable

Resuelve

$$-\frac{d}{dx}\left[k(x)\frac{du}{dx}\right] = q(x),\quad 0<x<L,\qquad u(0)=u_0,\qquad -k(L)\,u'(L) = h_R\,[u(L)-u_\infty]$$

mediante una discretización conservativa por volúmenes de control, con
Dirichlet exacta en $x=0$ y Robin en media celda en $x=L$. Se aplica a un
caso manufacturado (verificación) y a un **sistema anti-hielo electrotérmico**
del borde de ataque de un ala (caso físico).

### Reproducir todos los resultados

```powershell
python -m pytest -q
python examples/activity1_diffusion.py
```

El script genera, sin pasos manuales:

| Salida | Contenido |
|---|---|
| `figures/manufacturado_solucion.png` | Solución numérica frente a la manufacturada |
| `figures/convergencia_loglog.png` | Error L∞ y L2 frente a h, con rectas de referencia h y h² |
| `figures/anti_hielo_perfil.png` | Perfil de temperatura en el laminado, numérico frente a analítico |
| `figures/anti_hielo_potencia_minima.png` | Temperatura de superficie frente a la potencia, para varios $h_R$ |
| `figures/redondeo_truncamiento.png` | Error total frente a h hasta ~10⁶ nodos: truncamiento (h²) frente a redondeo, con dos formas de calcular k en las caras |
| `figures/alineacion_interfaces.png` y `results/alineacion_*` | Estudio de interfaces no alineadas con la malla (incluido en el comando anterior; también se puede ejecutar solo con `python examples/interface_alignment_study.py`) |
| `results/*.csv`, `results/*.md` | Tablas: convergencia, control Robin, medias de k, solvers, caso físico y redondeo |

`figures/` y `results/` están versionadas: son las salidas usadas en el
informe, y el script las regenera de forma idéntica (unos 12 s).

### Dónde está cada parte

| Parte | Ubicación |
|---|---|
| Formulación, parámetros y supuestos | [docs/actividad1_formulacion.md](docs/actividad1_formulacion.md) |
| Discretización, truncamiento y balance | [docs/actividad1_discretizacion.md](docs/actividad1_discretizacion.md) |
| Elección de k en las caras (interfaces no alineadas) | [docs/actividad1_alineacion.md](docs/actividad1_alineacion.md) |
| Guía de repaso (Robin en media celda, media armónica integral) | [docs/guia_defensa.md](docs/guia_defensa.md) |
| Condiciones de contorno | [src/minipde/boundary_conditions.py](src/minipde/boundary_conditions.py) |
| Modelo, ensamblaje y post-proceso | [src/minipde/models/diffusion_stationary.py](src/minipde/models/diffusion_stationary.py) |
| Solver propio (Thomas) | [src/minipde/linear_solvers.py](src/minipde/linear_solvers.py) |
| Normas y orden observado | [src/minipde/verification.py](src/minipde/verification.py) |
| Tests | [tests/test_diffusion_stationary.py](tests/test_diffusion_stationary.py) |
| Ejemplo reproducible | [examples/activity1_diffusion.py](examples/activity1_diffusion.py) |
| Declaración de uso de IA | [docs/declaracion_ia.md](docs/declaracion_ia.md) |

## Actividad 2 · ¿Por qué explota mi simulación?

Estabilidad, precisión y coste de cuatro integradores programados desde cero
(Euler explícito, Euler implícito, Heun y RK4), primero en $y'=\lambda y$ y
después en la ecuación de advección-difusión periódica

$$u_t + a\,u_x = \nu\,u_{xx},\qquad x\in[0,1),\quad a=1,\ \nu=0{,}05.$$

### Requisitos e instalación

Python 3.10 o superior. NumPy, SciPy, Matplotlib y pytest se instalan con el
paquete, como se indica en [Instalación](#instalación).

### Pruebas y experimentos

```powershell
python -m pytest -q
python examples/activity2_stability.py
```

El segundo comando (unos 5 s) regenera todas las salidas:

| Salida | Contenido |
|---|---|
| [`results.csv`](results.csv) | Todos los experimentos, una fila por caso (las celdas vacías no aplican) |
| `results/actividad2/*.md` | Tablas del informe |
| `figures/actividad2/regiones_estabilidad.png` | Regiones $\lvert R(z)\rvert\le 1$ de los cuatro métodos |
| `figures/actividad2/edo_soluciones.png` | EDO: casos estables, inestables y límite de Euler explícito |
| `figures/actividad2/transporte_perfiles.png` | Transporte-dispersión: perfiles frente a la solución exacta |
| `figures/actividad2/von_neumann_espectro.png` | Espectro, factor de amplificación y crecimiento de los modos |
| `figures/actividad2/convergencia_coste.png` | Convergencia espacial y temporal, y error frente a coste |

Los errores son deterministas. Los tiempos dependen del equipo, y en los casos
inestables también los valores que nacen del redondeo.

### Dónde está cada parte

| Parte | Ubicación |
|---|---|
| Informe (6 páginas) | [PDF](reports/actividad2.pdf) · [Markdown](reports/actividad2/informe.md) |
| Deducciones ampliadas y preguntas de repaso | [docs/actividad2_deducciones.md](docs/actividad2_deducciones.md) |
| Funciones de estabilidad e integradores | [src/minipde/time_integration.py](src/minipde/time_integration.py) |
| Operadores periódicos, autovalores y von Neumann | [src/minipde/models/advection_diffusion.py](src/minipde/models/advection_diffusion.py) |
| Tests | [tests/test_time_integration.py](tests/test_time_integration.py), [tests/test_advection_diffusion.py](tests/test_advection_diffusion.py) |
| Declaración de uso de IA | [docs/declaracion_ia_actividad2.md](docs/declaracion_ia_actividad2.md) |

Para actualizar el informe con tablas nuevas, ejecuta el script con
`--actualizar-informe`. El PDF se regenera aparte (requiere Node.js y Edge o
Chrome):

```powershell
npm install --prefix build/pdf markdown-it katex
node reports/build_actividad2_pdf.cjs
```

## Ejemplos de versiones anteriores

```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py
```

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`


### v0.4.1 - Ecuaciones y sistemas no lineales

Se añaden:
- `newton_scalar`: Newton escalar con amortiguación;
- `newton_system`: Newton vectorial con Jacobiano analítico o numérico y búsqueda de Armijo;
- un sistema no lineal 2x2;
- el problema `-u'' + lambda u^3 = f` con solución manufacturada;
- pruebas automáticas y monitorización de residuo, incremento y amortiguación.

Ejecute:
```powershell
python examples/nonlinear_scalar_demo.py
python examples/nonlinear_system_demo.py
python examples/nonlinear_poisson_1d.py
python -m pytest -q
```
