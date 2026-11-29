# Actividad 1 · Interfaces no alineadas con la malla

Estudio que justifica cómo se calcula $k_{i+1/2}$ y $Q_i$ cuando una interfaz
entre materiales no coincide con un nodo.

```powershell
python examples/interface_alignment_study.py
```

Ese comando genera `figures/alineacion_interfaces.png` y
`results/alineacion_{barrido,manufacturado,coste}.{csv,md,tex}`. Las cifras de
este documento salen de esas tablas.

---

## 1. Problema detectado

La auditoría mostró que el esquema original (k en el punto medio de la cara y
Q con Gauss por semicelda) solo es exacto en el caso anti-hielo cuando $N-1$
es múltiplo de 20, es decir, cuando las interfaces a 1,5 y 1,7 mm caen en
nodos.

- Con $N = 20, 40, 80, 160$ el error era de 1,48 a 0,18 °C y el orden caía a 1.
- El código aceptaba cualquier $N$ sin avisar.

Con interfaces dentro de las celdas fallan **dos ingredientes**:

1. **$k_{i+1/2}$.** El flujo exacto entre dos nodos de una celda sin fuente
   es $\phi = -(u_{i+1}-u_i)\big/\int_{x_i}^{x_{i+1}} dx/k$, es decir, la
   **resistencia térmica en serie**. $k(x_{i+1/2})$ solo ve el material de un
   lado.
2. **$Q_i$.** Si $q$ salta dentro de una semicelda, la cuadratura de Gauss no
   integra el salto exactamente.

## 2. Mecanismos comparados

Las ecuaciones de las filas son idénticas en todos los casos
(`assemble_tridiagonal`); solo cambian los coeficientes.

| | $k_{i+1/2}$ | $Q_i$ | Necesita conocer las interfaces |
|---|---|---|---|
| M0 | Alinear la malla: elegir $N$ con interfaces en nodos | — | Sí, y limita los $N$ posibles |
| M1 | $k(x_{i+1/2})$ (esquema original) | Gauss por semicelda | No |
| M1q | $k(x_{i+1/2})$ | Integral partida en las interfaces | Sí (solo para q) |
| M2 | $(k_i+k_{i+1})/2$ | Gauss | No |
| M3 | $2k_ik_{i+1}/(k_i+k_{i+1})$ | Gauss | No |
| M4 | $\Delta x/\int dx/k$, Gauss sin partir | Gauss | No |
| M5 | $\Delta x/\int dx/k$, integral partida (exacta) | Gauss | Sí (solo para k) |
| M6 | $\Delta x/\int dx/k$, integral partida (exacta) | Integral partida | Sí |

**Diseño de la prueba.**
- **A, geometría nominal:** interfaces a 1,5 y 1,7 mm.
- **B, geometría desalineada:** interfaces a 1,537 y 1,713 mm. Ningún
  $N \le 401$ las alinea, de modo que M0 no es aplicable.
- **Barrido de todos los enteros $N = 11\dots401$**, sin elegir casos a
  conveniencia.
- **Referencia:** la solución analítica por capas.
- **Métricas:** $E_\infty$ nodal, error del flujo en la frontera Robin y
  **pendiente ajustada** por mínimos cuadrados de $\log E$ frente a $\log h$
  sobre los $N$ no alineados.

¿Por qué una pendiente ajustada y no el orden entre dos mallas? Con interfaces
dentro de celdas, la posición relativa $\theta$ de la interfaz cambia de una
malla a otra, y con ella la constante del error. El cociente entre dos mallas
oscila de forma errática: en la pared de Incropera con M6 sale $p = 1{,}77$,
$3{,}52$ y $0{,}66$ para $N = 10, 20, 40, 80$. En cambio, la pendiente
ajustada sobre muchos $N$ y la cota de $E/h^2$ sí son estables.

## 3. Resultados

### Tabla A1: barrido en el caso anti-hielo

Valores en °C; pendiente ajustada sobre los $N$ no alineados.

| Geom. | Mec. | $E_\infty$, $N=21$ | $E_\infty$, $N=161$ | máx $E_\infty$ no alineados ($N\ge41$) | mediana | pendiente | máx error $\phi(L)/q''$ |
|---|---|---|---|---|---|---|---|
| A | M1 | $3\cdot10^{-12}$ | $1\cdot10^{-11}$ | 1,08 | 0,119 | 1,00 | 1,5 % |
| A | M1q | $3\cdot10^{-12}$ | $1\cdot10^{-11}$ | 0,83 | 0,090 | 1,01 | 0,8 % |
| A | M2 | 2,46 | 0,43 | 1,49 | 0,167 | 0,96 | 2,5 % |
| A | M3 | 1,24 | 0,22 | 0,85 | 0,110 | 1,02 | 1,7 % |
| A | M4 | $3\cdot10^{-12}$ | $3\cdot10^{-11}$ | 0,63 | 0,064 | 1,05 | 1,1 % |
| A | M5 | $3\cdot10^{-12}$ | $3\cdot10^{-11}$ | 0,47 | 0,048 | 1,22 | 1,1 % |
| A | **M6** | $3\cdot10^{-12}$ | $3\cdot10^{-11}$ | **0,084** | **0,0016** | **1,99** | **0,05 %** |
| B | M1 | 2,03 | 0,19 | 1,48 | 0,133 | 1,03 | 2,5 % |
| B | M1q | 0,60 | 0,019 | 0,82 | 0,086 | 1,01 | 0,8 % |
| B | M2 | 1,86 | 0,20 | 2,09 | 0,194 | 0,97 | 3,3 % |
| B | M3 | 1,78 | 0,40 | 1,37 | 0,133 | 0,97 | 2,5 % |
| B | M4 | 1,45 | 0,19 | 1,23 | 0,090 | 1,03 | 2,2 % |
| B | M5 | 1,59 | 0,20 | 1,02 | 0,078 | 1,06 | 2,2 % |
| B | **M6** | 0,155 | $4{,}7\cdot10^{-5}$ | **0,084** | **0,0017** | **2,00** | **0,07 %** |

![Error frente a h para M1, M3, M4 y M6](../figures/alineacion_interfaces.png)

### Tabla A2: caso manufacturado ($k$ suave, sin interfaces)

| Mec. | $E_\infty$, $N=21$ | $E_\infty$, $N=161$ | $p$ ($81\to161$) |
|---|---|---|---|
| M1 | $4{,}0\cdot10^{-4}$ | $6{,}2\cdot10^{-6}$ | 2,000 |
| M2 | $3{,}0\cdot10^{-5}$ | $4{,}7\cdot10^{-7}$ | 1,999 |
| M3 | $1{,}9\cdot10^{-4}$ | $3{,}0\cdot10^{-6}$ | 2,000 |
| M4 = M5 = M6 | $3{,}3\cdot10^{-4}$ | $5{,}1\cdot10^{-6}$ | 2,000 |

### Tabla A3: coste de calcular $k_{i+1/2}$ y $Q_i$

| Mec. | $N = 161$ | $N = 100\,001$ |
|---|---|---|
| M1 | 0,11 ms | 31 ms |
| M6 | 0,36 ms | 61 ms |

La versión inicial de M6 recorría todas las celdas en Python para encontrar
las que contienen una interfaz, y tardaba 1,2 s con $N = 10^5$. Se cambió por
`np.searchsorted`, con lo que el coste adicional depende del número de
interfaces y no de $N$.

### Comprobación independiente: pared de Incropera

Se repitió con la pared de Incropera, interfaz a 50 mm, usando solo valores de
$N$ con $N-1$ no múltiplo de 7, de modo que la interfaz nunca cae en un nodo:

- **Con interfaces declaradas (M6):** pendiente 1,993 y
  $124 \le E/h^2 \le 1350$. Es orden 2 con una constante acotada para
  cualquier posición $\theta$.
- **Sin interfaces declaradas (M4):** pendiente 0,991.

Ambos resultados están cubiertos por tests.

## 4. Análisis

1. **Hacen falta los dos ingredientes.** Con solo $k$ exacta (M5), la
   pendiente es 1,06–1,22; con solo $Q$ exacta (M1q), 1,01. Solo M6, que
   corrige ambos, recupera el orden 2. El error de cada ingrediente es
   $O(\Delta x)$ en una sola celda, pero entra con peso $O(1)$ en la
   solución, como el término $Q_M$ olvidado en la frontera Robin.
2. **Las medias nodales (M2, M3) no tienen arreglo.** Usan $k$ en nodos que
   pueden estar a cualquier lado de la interfaz, así que el error es
   $O(\Delta x)$ por construcción.
3. **M6 conserva todas las ventajas del esquema original:**
   - Es exacto en los nodos cuando la malla está alineada: $3\cdot10^{-11}$ °C
     en la geometría A con $N = 161$.
   - Es de orden 2 con $k$ suave (Tabla A2).
   - Un hallazgo adicional: con $q = 0$, el flujo es constante y
     $\phi = -(u_{i+1}-u_i)/\int dx/k$ es exacto, así que M6 es **exacto en
     los nodos para cualquier $k(x)$**. En el caso $k = k_0(1+\beta x)$ el
     error baja de $O(h^2)$ con *midpoint* a $\sim10^{-14}$.
4. **Coste:** unas 2 veces el de M1 para calcular los coeficientes, y
   despreciable frente a resolver el sistema.
5. **M0, alinear la malla, no es una solución general.** Exige que todas las
   interfaces sean conmensurables con $\Delta x$; en la geometría B haría
   falta $N - 1 = 2000$.

## 5. Decisión

**Método por defecto: `harmonic_integral` (M6).** El problema declara sus
interfaces en `StationaryDiffusionProblem(..., breakpoints=(...))`.

- `DEFAULT_INTERFACE = "harmonic_integral"` en
  `src/minipde/models/diffusion_stationary.py`.
- `face_conductivity` e `integrate_source` parten sus integrales en los
  `breakpoints`.
- El caso anti-hielo declara `breakpoints=(1.5e-3, 1.7e-3)`.
- `midpoint`, `arithmetic` y `harmonic` se mantienen para comparar
  (Tabla 3 del estudio principal).

**Limitación:** si las interfaces **no se declaran** y caen dentro de
celdas, el esquema vuelve a orden 1 (M4, pendiente ≈ 1). El código no puede
detectar discontinuidades no declaradas. Está documentado y hay un test que
lo comprueba (`test_unaligned_interface_first_order_without_breakpoints`).

## 6. Efecto secundario: redondeo con mallas muy finas

Al cambiar el método por defecto también cambió el estudio de redondeo
(Tabla 7 y `figures/redondeo_truncamiento.png`). Con $N = 1{,}3\cdot10^6$ el
error baja de $1{,}3\cdot10^{-5}$ a $3{,}2\cdot10^{-8}$. El diagnóstico
(Tabla 8) aísla la causa:

| $N$ | dispersión relativa de $\Delta x$ real | *midpoint*, $w = k/\Delta x$ nominal | *midpoint*, $w = k/\Delta x$ real | `harmonic_integral` |
|---|---|---|---|---|
| 20 481 | $2{,}3\cdot10^{-12}$ | $4{,}8\cdot10^{-9}$ | $1{,}3\cdot10^{-10}$ | $8{,}9\cdot10^{-10}$ |
| 327 681 | $3{,}6\cdot10^{-11}$ | $8{,}2\cdot10^{-7}$ | $1{,}7\cdot10^{-8}$ | $1{,}1\cdot10^{-8}$ |
| 1 310 721 | $1{,}5\cdot10^{-10}$ | $1{,}3\cdot10^{-5}$ | $5{,}3\cdot10^{-8}$ | $3{,}2\cdot10^{-8}$ |

`np.linspace` produce celdas cuya longitud real difiere de la nominal
$L/(N-1)$ en $\sim\varepsilon N$ relativo. Si $w$ se calcula con la longitud
nominal, esa inconsistencia de orden $\varepsilon$ en los datos geométricos
se amplifica con $\kappa(A)\sim h^{-2}$. `harmonic_integral` integra sobre la
celda real y es consistente. El modelo $\varepsilon|u|/h^2$ de §5.5 de la
discretización describe, por tanto, el **caso pesimista**.

**Lo que no cambia:** el redondeo sigue siendo proporcional a $|u|$, porque
desplazar $u$ en +300 lo multiplica entre 100 y 175 veces, y en las mallas de
la actividad sigue siendo despreciable.
