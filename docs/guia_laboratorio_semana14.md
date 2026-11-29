# Laboratorio síncrono · Semana 14

## Objetivo
Completar MiniPDE con un solver de Newton para sistemas y aplicarlo al problema no lineal

\[-u'' + \lambda u^3 = f,\qquad u(0)=u(1)=0.\]

La fuente se fabrica para que la solución exacta sea `u(x)=sin(pi*x)`.

## Preparación
```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Parte A · Ecuación escalar (10 min)
```powershell
python examples/nonlinear_scalar_demo.py
```
1. Compare Newton amortiguado y `scipy.optimize.root_scalar(..., method="brentq")`.
2. Explique qué información necesita cada método.
3. Observe el residuo y el efecto de partir de `x0=0`.

## Parte B · Sistema 2x2 (10 min)
```powershell
python examples/nonlinear_system_demo.py
```
Identifique `F`, el Jacobiano `J` y el sistema lineal interno `J delta = -F`.

## Parte C · MiniPDE no lineal (25 min)
```powershell
python examples/nonlinear_poisson_1d.py
```
Experimentos:
- cambie `reaction` entre 0, 1, 10 y 100;
- pruebe `u0=np.zeros_like(x)` y `u0=2*np.ones_like(x)` respetando las fronteras;
- sustituya `J` por `None` para usar Jacobiano numérico;
- registre iteraciones, residuo final, error máximo y valores de amortiguación.

## Preguntas de cierre
1. ¿Por qué cada iteración no lineal exige resolver un sistema lineal?
2. ¿Qué diferencia hay entre residuo no lineal y error de discretización?
3. ¿Cuándo aparece `alpha < 1` y qué indica?
4. ¿Qué ventaja aporta el Jacobiano disperso analítico?

## Evidencia mínima
Una tabla con configuración, iteraciones, residuo, error y conclusión. No es necesario hacer `commit` durante la clase; primero debe funcionar el código.
