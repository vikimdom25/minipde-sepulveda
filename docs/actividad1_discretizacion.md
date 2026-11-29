# Actividad 1 · Discretización

Discretización conservativa por volúmenes de control (diferencias finitas en
forma de flujo) del problema

$$
-\frac{d}{dx}\left[k(x)\,\frac{du}{dx}\right] = q(x), \quad 0 < x < L,
\qquad u(0) = u_0, \qquad -k(L)\,u'(L) = h_R\,[u(L) - u_\infty].
$$

La notación, los casos y las decisiones de diseño están en
[actividad1_formulacion.md](actividad1_formulacion.md).

---

## 1. Malla y numeración

### Nodos

Malla uniforme con $N$ nodos y último índice $M = N - 1$:

$$
x_i = i\,\Delta x, \qquad i = 0, 1, \dots, M, \qquad \Delta x = \frac{L}{M}.
$$

- El nodo $0$ es el de Dirichlet y el nodo $M$ es el de Robin.
- **Todos los nodos son incógnitas**, incluido el de Dirichlet, cuya ecuación
  es trivial. Así el vector solución contiene la temperatura en todo el
  dominio y la numeración coincide con la de la malla.

### Caras y volúmenes de control

Caras: $x_{i+1/2} = (i + \tfrac12)\,\Delta x$, para $i = 0, \dots, M-1$.

| Nodo | Volumen de control $V_i$ | Tamaño $\lvert V_i\rvert$ |
|---|---|---|
| $i = 0$ | $[0,\; x_{1/2}]$ | $\Delta x/2$ |
| $1 \le i \le M-1$ | $[x_{i-1/2},\; x_{i+1/2}]$ | $\Delta x$ |
| $i = M$ | $[x_{M-1/2},\; L]$ | $\Delta x/2$ |

```
 V_0        V_1         V_2               V_{M-1}        V_M
|----|----------|----------|-- ··· --|----------|----|
x_0  x_1/2  x_1   x_3/2   x_2          x_{M-1}  x_{M-1/2} x_M = L
```

Los volúmenes de control recubren $[0, L]$ sin solaparse. Esta propiedad
es la que hace que el esquema sea **conservativo** (§6).

### Flujo y conductancias

Flujo de calor en la dirección $+x$: $\;\phi(x) = -k(x)\,u'(x)$ [W/m²].

Aproximación en cada cara:

$$
\phi_{i+1/2} \approx -k_{i+1/2}\,\frac{u_{i+1} - u_i}{\Delta x}
= -w_{i+1/2}\,(u_{i+1} - u_i),
\qquad w_{i+1/2} = \frac{k_{i+1/2}}{\Delta x}\;\;[\text{W/(m}^2\text{K)}].
$$

$w_{i+1/2}$ es la **conductancia** de la cara, el inverso de la resistencia
térmica entre los nodos $i$ e $i+1$. El cálculo de $k_{i+1/2}$
(`midpoint`, `arithmetic`, `harmonic` o `harmonic_integral`, que es la opción
por defecto) se describe en la formulación, §4.2, y su elección se justifica
en [actividad1_alineacion.md](actividad1_alineacion.md). Con
`harmonic_integral`, $w_{i+1/2} = 1\big/\!\int_{x_i}^{x_{i+1}} dx/k$ es
literalmente la conductancia de la resistencia térmica en serie entre los
dos nodos.

### Fuente integrada en cada volumen

$$
Q_i = \int_{V_i} q(x)\,dx \;\;[\text{W/m}^2], \qquad
\bar q_i = \frac{Q_i}{\lvert V_i\rvert}.
$$

**Cuadratura.** Cada $V_i$ se divide en sus dos mitades,
$[x_{i-1/2}, x_i]$ y $[x_i, x_{i+1/2}]$, y en cada una se aplica
Gauss-Legendre. En el caso físico las discontinuidades de $q$ están en los
nodos, así que cada mitad queda dentro de un único material y la integral es
exacta. En el caso manufacturado, con $q$ suave, el error de cuadratura es
de orden muy superior a $\Delta x^2$.

---

## 2. Nodos interiores ($1 \le i \le M-1$)

### Balance de flujos

Se integra la ecuación en $V_i = [x_{i-1/2}, x_{i+1/2}]$:

$$
\int_{V_i} -\frac{d}{dx}\bigl(k\,u'\bigr)\,dx
= \phi(x_{i+1/2}) - \phi(x_{i-1/2})
= \int_{V_i} q\,dx = Q_i .
$$

Es exacto: el calor que sale por la derecha menos el que entra por la
izquierda es igual al generado dentro. Sustituyendo los flujos de cara:

$$
\boxed{\;-w_{i-1/2}\,u_{i-1} + \bigl(w_{i-1/2} + w_{i+1/2}\bigr)\,u_i
- w_{i+1/2}\,u_{i+1} = Q_i\;}
$$

**Unidades:** cada término está en W/m². Cada fila es el balance de energía
de su volumen de control.

### Relación con la forma clásica

Dividiendo por $\Delta x$ se obtiene la forma habitual de diferencias finitas:

$$
-\frac{1}{\Delta x^2}\Bigl[k_{i+1/2}\,(u_{i+1} - u_i) - k_{i-1/2}\,(u_i - u_{i-1})\Bigr]
= \bar q_i .
$$

Si $k$ es constante, se recupera el operador $(-1, 2, -1)/\Delta x^2$ de
`poisson.py`.

---

## 3. Nodo de Dirichlet ($i = 0$)

### Ecuación

$$
\boxed{\;w_{1/2}\,u_0 = w_{1/2}\,u_0^{\text{dato}}\;}
\qquad \text{fila } [\,w_{1/2},\; 0,\; \dots\,],\quad b_0 = w_{1/2}\,u_0^{\text{dato}} .
$$

La condición se impone **de forma exacta**: no hay error de truncamiento en
este nodo.

### Escalado de la fila

Matemáticamente equivale a $u_0 = u_0^{\text{dato}}$, pero la fila se
multiplica por $w_{1/2}$ por dos motivos:

- **Coherencia de unidades.** Con este factor la fila 0 está en W/m², igual
  que el resto. Con la fila $[1, 0, \dots]$ mezclaría K con W/m².
- **Condicionamiento.** En el caso físico, $w \sim 10^3$–$10^5$ W/(m²K). Una
  fila con un 1 en la diagonal multiplica $\kappa(A)$ de forma artificial.

Medido en el caso físico:

| $N$ | $\kappa(A)$ con fila $[1, 0, \dots]$ | $\kappa(A)$ con fila $[w_{1/2}, 0, \dots]$ |
|---|---|---|
| 21 | $6{,}8\cdot10^{5}$ | $4{,}1\cdot10^{3}$ |
| 41 | $2{,}1\cdot10^{6}$ | $1{,}8\cdot10^{4}$ |
| 81 | $6{,}1\cdot10^{6}$ | $7{,}4\cdot10^{4}$ |
| 161 | $1{,}7\cdot10^{7}$ | $3{,}0\cdot10^{5}$ |

### Alternativa: eliminar la incógnita

Se puede eliminar $u_0$ y pasar el término $w_{1/2}\,u_0^{\text{dato}}$ al
lado derecho de la fila 1. Se obtiene así una matriz $M \times M$
**simétrica y definida positiva**. Se descarta para mantener la numeración
completa, pero se menciona en el informe porque justifica el uso de métodos
para matrices SPD (gradiente conjugado, Cholesky).

### Flujo en $x = 0$ (para el balance)

El flujo de reacción en la frontera de Dirichlet se obtiene del balance en
la media celda $V_0 = [0, x_{1/2}]$:

$$
\phi(x_{1/2}) - \phi(0) = Q_0
\;\;\Rightarrow\;\;
\phi_0 = -w_{1/2}\,(u_1 - u_0) - Q_0 .
$$

Esta fórmula es de segundo orden. La diferencia hacia delante
$-k(0)\,(u_1 - u_0)/\Delta x$ sería solo de primer orden, porque ignora el
calor generado en la media celda.

---

## 4. Nodo de Robin ($i = M$)

### Balance en la media celda

Se integra la ecuación en $V_M = [x_{M-1/2}, L]$:

$$
\phi(L) - \phi(x_{M-1/2}) = Q_M .
$$

La condición Robin da el flujo en $L$ **de forma exacta**:
$\phi(L) = -k(L)\,u'(L) = h_R\,[u_M - u_\infty]$. Sustituyendo:

$$
h_R\,(u_M - u_\infty) + w_{M-1/2}\,(u_M - u_{M-1}) = Q_M
$$

$$
\boxed{\;-w_{M-1/2}\,u_{M-1} + \bigl(w_{M-1/2} + h_R\bigr)\,u_M
= h_R\,u_\infty + Q_M\;}
\qquad \text{con } Q_M \approx \tfrac{\Delta x}{2}\,q(L).
$$

### Por qué la media celda es necesaria

Una alternativa frecuente es aplicar la condición con una diferencia hacia
atrás:

$$
-k_M\,\frac{u_M - u_{M-1}}{\Delta x} = h_R\,(u_M - u_\infty).
$$

Esa ecuación **omite $Q_M$**, es decir, la fuente de la media celda. Su
error en flujo es $O(\Delta x)$ y el orden global cae a 1 (ver §5.3). Es la
primera causa a revisar si el estudio de convergencia no da $p \approx 2$.

### Interpretación como resistencias

La fila de Robin equivale a una red de dos resistencias térmicas en serie
entre $u_{M-1}$ y $u_\infty$: la conductiva, $1/w_{M-1/2}$, y la
convectiva, $1/h_R$, con una inyección de calor $Q_M$ en el nodo $M$.

---

## 5. Error de truncamiento y orden esperado

Notación: $F = k\,u'$, de modo que $\phi = -F$. Se supone $u$ y $k$
suaves (caso manufacturado).

### 5.1 Flujo en una cara

Con $k_{i+1/2} = k(x_{i+1/2})$ (`midpoint`) y desarrollando en serie de
Taylor alrededor de $x_{i+1/2}$:

$$
k_{i+1/2}\,\frac{u_{i+1} - u_i}{\Delta x}
= k\,u' + \frac{\Delta x^2}{24}\,k\,u''' + O(\Delta x^4)
\Big|_{x_{i+1/2}}
= F(x_{i+1/2}) + \frac{\Delta x^2}{24}\,G(x_{i+1/2}) + O(\Delta x^4),
$$

con $G = k\,u'''$. **El flujo de cara es de segundo orden.**

- Con media `arithmetic`: $\tfrac12(k_i + k_{i+1}) = k(x_{i+1/2}) +
  \tfrac{\Delta x^2}{8}\,k'' + O(\Delta x^4)$, lo que añade otro término
  $O(\Delta x^2)$.
- Con media `harmonic` y $k$ suave, también se añade un término
  $O(\Delta x^2)$.
- En los tres casos el orden se mantiene, pero cambia la constante del error.

### 5.2 Nodos interiores

Error de truncamiento local de la forma clásica (dividida por
$\Delta x$), aplicando el operador discreto a la solución exacta:

$$
\tau_i = -\frac{F_{i+1/2} - F_{i-1/2}}{\Delta x}
- \frac{\Delta x^2}{24}\,\frac{G_{i+1/2} - G_{i-1/2}}{\Delta x} - \bar q_i
$$

$$
\tau_i = -\frac{\Delta x^2}{24}\Bigl[(k\,u')''' + (k\,u''')'\Bigr](x_i)
\;-\; \bigl(\bar q_i - q(x_i)\bigr) + O(\Delta x^4)
= O(\Delta x^2),
$$

donde se ha usado
$\dfrac{F_{i+1/2} - F_{i-1/2}}{\Delta x} = F'(x_i) +
\dfrac{\Delta x^2}{24}\,F'''(x_i) + O(\Delta x^4)$,
$\;-F' = q$ y $\;\bar q_i - q(x_i) = \tfrac{\Delta x^2}{24}\,q''(x_i) +
O(\Delta x^4)$.

**Término principal:**
$\;\tau_i \approx -\dfrac{\Delta x^2}{24}\Bigl[(k\,u')''' + (k\,u''')' +
q''\Bigr](x_i)$.

### 5.3 Nodo de Robin

En la forma de flujo, el único error de la fila $M$ es el del flujo en la
cara $x_{M-1/2}$, porque la condición Robin es exacta y $Q_M$ se integra
con precisión:

$$
\text{error en la fila } M \;(\text{W/m}^2) = \frac{\Delta x^2}{24}\,G(x_{M-1/2})
+ O(\Delta x^4) = O(\Delta x^2).
$$

Expresado por unidad de volumen, es decir dividiendo por
$\lvert V_M\rvert = \Delta x/2$, el error local es
$\tau_M = O(\Delta x)$. Aun así, **el orden global es 2**:

- El error global es $e = A^{-1}\tau$. En la escala por unidad de volumen,
  $e_j = \sum_i \lvert V_i\rvert\,g(x_j, x_i)\,\tau_i$, donde $g$ es la
  función de Green discreta, acotada.
- Los nodos interiores contribuyen
  $\sum_i \Delta x\,g\,O(\Delta x^2) = O(\Delta x^2)$.
- El nodo de Robin contribuye
  $(\Delta x/2)\,g\,O(\Delta x) = O(\Delta x^2)$, porque su volumen de
  control es pequeño.

Con la diferencia hacia atrás sin $Q_M$ (§4), el error de la fila $M$ en
flujo sería $O(\Delta x)$, su contribución sería $O(\Delta x)$ y el
**orden global caería a 1**. Este es el análisis que pide la advertencia
del enunciado (LeVeque, 2007, cap. 2).

### 5.4 Orden esperado

| Caso | $k_{i+1/2}$ | Orden esperado ($L^\infty$ y $L^2$) |
|---|---|---|
| Manufacturado ($k$, $u$ suaves) | `midpoint`, `arithmetic`, `harmonic` | $p \to 2$ |
| Manufacturado con Robin por diferencia hacia atrás | cualquiera | $p \to 1$ (experimento de control) |
| Físico (capas, interfaces en nodos) | `midpoint` | **exacto en los nodos** (ver abajo) |
| Físico | `arithmetic` / `harmonic` nodal | Depende del $k$ asignado al nodo de interfaz; previsiblemente $p \approx 1$ |

**Predicción para el caso físico con `midpoint`.** En cada capa
$u'' = -q/k$ es constante, así que $u$ es lineal en las capas sin fuente y
cuadrática en el calefactor. Para un polinomio de grado ≤ 2, el cociente
$(u_{i+1} - u_i)/\Delta x$ es **exactamente** $u'(x_{i+1/2})$. Además $k$ es
constante en $[x_i, x_{i+1}]$, porque las interfaces están en los nodos, y
$Q_i$ es exacta. Por tanto, la solución exacta cumple exactamente todas las
ecuaciones discretas y, como $A$ es no singular,
$u_h = u(x_i)$ salvo errores de redondeo.

Esto da un **test de referencia adicional** con la solución analítica por
tramos del caso físico. Es una predicción que debe comprobarse.

### 5.5 Redondeo y error total

> **Actualización.** Las cifras de esta sección se obtuvieron con `midpoint`
> y $w = k/\Delta x_\text{nominal}$, y describen el **caso pesimista**. Gran
> parte del redondeo amplificado se debía a una inconsistencia de orden
> $\varepsilon$ entre el $\Delta x$ nominal y la longitud real de las celdas
> que produce `linspace`. Con `harmonic_integral`, que es el método por
> defecto y es consistente con la geometría, el error con
> $N = 1{,}3\cdot10^6$ baja de $1{,}3\cdot10^{-5}$ a $3{,}2\cdot10^{-8}$.
> Ver las Tablas 7 y 8 (`results/redondeo*.md`) y
> [actividad1_alineacion.md](actividad1_alineacion.md), §6.

Cada fila interior evalúa
$w\,(u_{i-1} - 2u_i + u_{i+1})$ con $w \sim k/\Delta x$. La diferencia
segunda vale $\sim u''\Delta x^2$, pero se obtiene restando números de
orden $|u|$. Es una cancelación que pierde unas
$\log_{10}(1/\Delta x^2)$ cifras. El error total se modela como

$$
E(\Delta x) \approx C\,\Delta x^2 + \varepsilon\,\frac{|u|}{\Delta x^2},
\qquad
\Delta x^* \approx \left(\frac{\varepsilon\,|u|}{C}\right)^{1/4},
$$

con $\varepsilon \approx 2{,}2\cdot10^{-16}$.

**Medido** con `examples/activity1_diffusion.py` (Tabla 7 y
`figures/redondeo_truncamiento.png`), en el caso manufacturado con N de 21 a
1 310 721:

| | $u$ en su escala ($\lvert u\rvert \le 2$) | $u + 300$ (como en kelvin) |
|---|---|---|
| Régimen $p = 2$ | hasta $N \approx 2561$ | hasta $N \approx 1281$ |
| Error mínimo | $\sim 10^{-9}$ en $N \approx 5000$–$10\,000$ | $1{,}1\cdot10^{-8}$ en $N = 2561$ |
| Error con $N = 1{,}3\cdot10^6$ | $1{,}3\cdot10^{-5}$ | $2{,}1\cdot10^{-3}$ |

- La pendiente para $\Delta x < \Delta x^*$ es $\approx -2$, como predice el
  modelo. El valor predicho $\Delta x^* \approx 2{,}3\cdot10^{-4}$ cae entre
  los mínimos medidos.
- El mínimo de $2{,}7\cdot10^{-10}$ en $N = 10\,241$ es en parte una
  cancelación fortuita entre los errores de truncamiento y de redondeo, que
  tienen signo opuesto. No es representativo.
- **Desplazar $u$ en una constante multiplica el error de redondeo** por
  $\approx \lvert u + 300\rvert / \lvert u\rvert$, es decir, entre 100 y 170
  veces. Es la justificación para trabajar en °C y no en K en el caso físico.
- **En el rango de la actividad ($N \le 161$), el redondeo es unas 6 órdenes
  de magnitud menor que el truncamiento**, así que el orden observado es
  fiable.
- En el caso físico con `midpoint`, el truncamiento es nulo (§5.4) y el error
  medido, $\sim 10^{-11}$ °C, es redondeo puro, amplificado por
  $\kappa(A) \sim 10^5$.

**Sumas de magnitudes dispares.** Ninguna pierde precisión significativa:
- $w + h_R$ en la fila de Robin: $5{,}4\cdot10^5 + 500$ en el caso físico con
  $N = 161$. Se pierden unas 3 cifras de $h_R$ y quedan 13.
- $w_\text{izq} + w_\text{der}$ en la interfaz composite/titanio: contraste
  de unas 22 veces.
- Balance global: términos de $\sim 10^4$ W/m², con un defecto de
  $10^{-13}$ relativo. `np.sum` usa suma por pares, con error
  $O(\varepsilon\log N)$.

---

## 6. Conservación y balance global discreto

Se suman las filas $1, \dots, M$ escritas en forma de flujo,
$\phi_{i+1/2} - \phi_{i-1/2} = Q_i$ en las interiores y
$h_R(u_M - u_\infty) - \phi_{M-1/2} = Q_M$ en la de Robin. Los flujos
interiores se cancelan dos a dos (suma telescópica):

$$
h_R\,(u_M - u_\infty) - \phi_{1/2} = \sum_{i=1}^{M} Q_i .
$$

Añadiendo el balance de la media celda $V_0$:

$$
\underbrace{h_R\,(u_M - u_\infty)}_{\text{sale al aire}}
- \underbrace{\phi_0}_{\text{entra por }x=0}
= \sum_{i=0}^{M} Q_i = \int_0^L q\,dx .
$$

Es la **versión discreta exacta** del balance continuo: el esquema conserva
la energía por construcción.

### Medidas de verificación

1. **Residuo algebraico:**
   $\;r = b - A\,u_h$, del que se reporta $\lVert r\rVert_2$ y
   $\lVert r\rVert_2/\lVert b\rVert_2$. Como las filas $1..M$ son balances en
   W/m², el residuo tiene significado físico: es el calor no balanceado en
   cada volumen.

2. **Defecto de balance discreto:**

   $$
   \delta_\text{bal} = \frac{\bigl\lvert h_R(u_M - u_\infty) - \phi_{1/2}
   - \sum_{i=1}^{M} Q_i \bigr\rvert}{\sum_{i=0}^{M} \lvert Q_i\rvert}
   $$

   Por la suma telescópica, $\delta_\text{bal}$ es igual a la suma de los
   residuos de las filas $1..M$ dividida por la potencia total. Con un solver
   directo debe ser del orden del redondeo ($\sim 10^{-14}$–$10^{-12}$).
   - **Un valor mayor indica un error de ensamblaje.** Por ejemplo, una fila
     de Robin incoherente rompe la cancelación.
   - También indica un solver iterativo sin converger (Jacobi o Gauss-Seidel
     con tolerancia laxa).

3. **Error en los flujos de frontera** (solo en el caso manufacturado): se
   compara $\phi_0$ y $h_R(u_M - u_\infty)$ con $-k(0)\,u'(0)$ y
   $-k(L)\,u'(L)$ exactos. Se espera $O(\Delta x^2)$. Esta medida no es
   tautológica y verifica que el calor se reparte bien entre las dos
   fronteras.

4. **Caso físico:** fracción de la potencia perdida hacia el interior,
   $\;-\phi_0 \big/ \sum_i Q_i$, que responde a la pregunta de ingeniería.

---

## 7. Sistema algebraico

### Estructura

$A\,u = b$, con $A \in \mathbb{R}^{N\times N}$ **tridiagonal**. Ejemplo con
$N = 5$ ($M = 4$):

$$
\begin{pmatrix}
w_{1/2} & 0 & & & \\
-w_{1/2} & w_{1/2} + w_{3/2} & -w_{3/2} & & \\
 & -w_{3/2} & w_{3/2} + w_{5/2} & -w_{5/2} & \\
 & & -w_{5/2} & w_{5/2} + w_{7/2} & -w_{7/2} \\
 & & & -w_{7/2} & w_{7/2} + h_R
\end{pmatrix}
\begin{pmatrix} u_0 \\ u_1 \\ u_2 \\ u_3 \\ u_4 \end{pmatrix}
=
\begin{pmatrix} w_{1/2}\,u_0^{\text{dato}} \\ Q_1 \\ Q_2 \\ Q_3 \\ h_R\,u_\infty + Q_4 \end{pmatrix}
$$

Se almacena con tres vectores (subdiagonal, diagonal y superdiagonal), que
es lo que recibe `thomas()`. Para SciPy se construye la versión dispersa con
`scipy.sparse.diags`. **No se forma nunca la matriz densa.**

### Propiedades

| Propiedad | Justificación | Consecuencia |
|---|---|---|
| Tridiagonal | Cada balance solo involucra a los vecinos inmediatos | Coste $O(N)$ con Thomas |
| Diagonal dominante | Interiores: $\lvert a_{ii}\rvert = \sum_{j\ne i}\lvert a_{ij}\rvert$; filas 0 y $M$: estricta ($h_R > 0$) | Junto con la irreducibilidad, **no singular** |
| Irreducible | Todas las $w_{i+1/2} > 0$ (porque $k > 0$) | Idem |
| M-matriz | Diagonal positiva, extradiagonal $\le 0$, no singular | Principio del máximo discreto: sin oscilaciones espurias |
| Simétrica salvo la fila 0 | $a_{i,i+1} = a_{i+1,i} = -w_{i+1/2}$ para $i \ge 1$ | Eliminando $u_0$ queda SPD (§3) |
| Thomas sin pivoteo es estable | Diagonal dominante | El solver propio es válido para este problema |

**Condicionamiento.** En la escala de flujo y con la fila de Dirichlet
escalada (§3), $\kappa(A)$ crece como $\Delta x^{-2}$, aproximadamente ×4 al
duplicar $N$, y es proporcional al contraste
$k_{\max}/k_{\min} \approx 22$ del caso físico. Valores medidos:

- caso manufacturado con $N = 161$: $\kappa \approx 3{,}6\cdot10^{4}$;
- caso físico: de $4\cdot10^{3}$ ($N = 21$) a $3\cdot10^{5}$ ($N = 161$).

Con $\varepsilon_\text{máq} \approx 10^{-16}$, la pérdida de precisión por
redondeo es despreciable frente al error de discretización.

---

## 7bis. Comprobación preliminar de las predicciones

Se hizo con un script provisional fuera del repositorio, que implementa esta
discretización con matriz densa. El script definitivo debe reproducir estos
resultados.

| Predicción | Resultado |
|---|---|
| Manufacturado, media celda en Robin: $p \to 2$ | $p = 2{,}000$ en las tres parejas; $E_\infty$: $4{,}0\cdot10^{-4}$ → $6{,}2\cdot10^{-6}$ |
| Manufacturado, Robin por diferencia hacia atrás: $p \to 1$ | $p = 0{,}997$, $0{,}999$, $1{,}000$; $E_\infty$ unas 200 veces mayor en $N = 21$ |
| Defecto de balance del orden del redondeo | $\delta_\text{bal} = 2{,}8\cdot10^{-13}$ ($N = 161$) |
| Caso físico con `midpoint` exacto en los nodos | Diferencia nodal con una malla de 1601 nodos de $1{,}7\cdot10^{-9}$ °C, con temperaturas $\sim 10$ °C, es decir, redondeo |

---

## 8. Normas de error y orden observado

Error nodal: $e_i = u_{h,i} - u(x_i)$.

| Medida | Definición |
|---|---|
| $L^\infty$ | $\lVert e\rVert_\infty = \max_i \lvert e_i\rvert$ |
| $L^2$ discreta | $\lVert e\rVert_{2,h} = \Bigl(\sum_{i=0}^{M} \omega_i\,e_i^2\Bigr)^{1/2}$, con pesos trapezoidales $\omega_0 = \omega_M = \Delta x/2$ y $\omega_i = \Delta x$ en el resto |
| Orden observado | $p = \dfrac{\log(E_{\Delta x} / E_{\Delta x/2})}{\log 2}$ entre mallas consecutivas |

Los pesos trapezoidales hacen que $\lVert e\rVert_{2,h}$ aproxime la norma
continua $\lVert e\rVert_{L^2(0,L)}$. Así se pueden comparar mallas
distintas: sin el factor $\Delta x$, la norma crecería con $N$.

---

## 9. Correspondencia con el código (propuesta)

| Paso | Función | Módulo |
|---|---|---|
| Malla | `uniform_grid(0, L, N)` (ya existe) | `mesh.py` |
| $k_{i+1/2}$ | `face_conductivity(x, k, method)` | `models/diffusion_stationary.py` |
| $Q_i$ | `integrate_source(x, q)` | `models/diffusion_stationary.py` |
| Ensamblaje | `assemble_diffusion_1d(x, k, q, u0, h_R, u_inf, method)` → `(lower, diag, upper, b)` | `models/diffusion_stationary.py` |
| Condiciones de contorno | `DirichletBC`, `RobinBC` (validación de datos) | `boundary_conditions.py` |
| Resolución | `thomas(...)` frente a `scipy.sparse.linalg.spsolve` | `linear_solvers.py` |
| Flujos y balance | `boundary_fluxes(...)`, `balance_defect(...)` | `models/diffusion_stationary.py` |
| Normas | `l2_error(...)` (nueva), `max_error`, `observed_order` | `verification.py` |

---

## Referencias

- S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*, Hemisphere,
  1980, cap. 4: discretización por volúmenes de control y conductividad
  en interfaces.
- R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial
  Differential Equations*, SIAM, 2007, cap. 2: error de truncamiento,
  estabilidad, convergencia y condiciones de contorno de flujo.
