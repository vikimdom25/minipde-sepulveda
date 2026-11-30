# Guía de repaso: Robin en media celda y media armónica integral

Hoja de estudio para defender oralmente las dos decisiones clave de la
discretización. El detalle completo está en `actividad1_discretizacion.md`
(§4 y §5.3), `actividad1_formulacion.md` (§4.2) y `actividad1_alineacion.md`.

---

## 1. Frontera Robin en media celda

### La idea en una frase

En el último nodo se hace el **mismo balance de energía** que en los
interiores, pero sobre la media celda $[x_{M-1/2}, L]$. El flujo en $x = L$
no se aproxima: lo da exactamente la condición de Robin.

### Derivación (tres líneas)

1. Integrar $-(ku')' = q$ en $[x_{M-1/2}, L]$:
   $\;\phi(L) - \phi(x_{M-1/2}) = Q_M \approx \tfrac{\Delta x}{2}\,q(L)$.
2. Robin da el flujo de salida exacto: $\;\phi(L) = h_R\,(u_M - u_\infty)$.
3. Aproximar el flujo de la cara: $\;\phi(x_{M-1/2}) \approx -w_{M-1/2}\,(u_M - u_{M-1})$.

$$
\boxed{-w_{M-1/2}\,u_{M-1} + (w_{M-1/2} + h_R)\,u_M = h_R\,u_\infty + Q_M}
$$

### Por qué es de orden 2 (aunque el error local sea O(Δx))

- **Error de la fila en flujo:** solo el de la cara, $\frac{\Delta x^2}{24}\,ku'''$,
  es decir $O(\Delta x^2)$.
- **Por unidad de volumen** hay que dividir por $|V_M| = \Delta x/2$, y queda
  $\tau_M = O(\Delta x)$.
- **Pero esa celda es pequeña.** En el error global $e = A^{-1}\tau$, cada
  nodo contribuye con un peso proporcional a su volumen:
  $(\Delta x/2)\cdot O(\Delta x) = O(\Delta x^2)$.
- **Conclusión:** un error local $O(\Delta x)$ en **un solo nodo** de volumen
  $O(\Delta x)$ no estropea el orden global.

### Qué pasa si se hace mal

La diferencia hacia atrás $-k\,(u_M - u_{M-1})/\Delta x = h_R\,(u_M - u_\infty)$
**omite $Q_M$**. Su error en flujo es $O(\Delta x)$, no $O(\Delta x^2)$, y el
orden global cae a 1.

**Evidencia (Tabla 2):** $p = 0{,}999$ y el error es unas **260 veces mayor**
con $N = 21$.

### Equivalencia con el nodo fantasma (pregunta probable)

Con $k$ constante, el método del nodo fantasma $u_{M+1}$ consiste en:
- la ecuación interior centrada en $M$:
  $-k\,(u_{M-1} - 2u_M + u_{M+1})/\Delta x^2 = q_M$;
- la condición de Robin con derivada centrada:
  $-k\,(u_{M+1} - u_{M-1})/(2\Delta x) = h_R\,(u_M - u_\infty)$.

Despejando $u_{M+1}$ de la segunda, sustituyendo en la primera y
multiplicando por $\Delta x/2$, se obtiene

$$
k\,\frac{u_M - u_{M-1}}{\Delta x} + h_R\,(u_M - u_\infty) = \frac{\Delta x}{2}\,q_M,
$$

que es **exactamente la ecuación de media celda** con
$Q_M = \frac{\Delta x}{2}\,q(L)$. El código integra $Q_M$ sobre la media
celda, y la diferencia es $O(\Delta x^2)$. Los dos enfoques son, por tanto, el
mismo esquema. La media celda tiene la ventaja de que se deriva como un
balance de energía y se generaliza sin esfuerzo a $k$ variable.

---

## 2. Media armónica integral

### La idea en una frase

La conductancia entre dos nodos es la inversa de la **resistencia térmica en
serie** del tramo que los separa:

$$
w_{i+1/2} = \Big(\int_{x_i}^{x_{i+1}} \frac{dx}{k(x)}\Big)^{-1},
\qquad k_{i+1/2} = \Delta x \cdot w_{i+1/2}.
$$

### Derivación

En un tramo sin fuente, el flujo $\phi = -k\,u'$ es **constante**:

1. $u' = -\phi/k$.
2. Integrando entre los nodos: $u_{i+1} - u_i = -\phi \int dx/k$.
3. Por tanto $\phi = -(u_{i+1} - u_i)\big/\!\int dx/k$, de forma **exacta**.

Es la ley de las resistencias en serie de una pared compuesta (Incropera,
cap. 3).

### Relación con la media armónica clásica

Si la interfaz está **justo en la cara** $x_{i+1/2}$, entonces
$\int dx/k = \frac{\Delta x}{2}\left(\frac{1}{k_i} + \frac{1}{k_{i+1}}\right)$
y queda $k_{i+1/2} = \dfrac{2k_ik_{i+1}}{k_i + k_{i+1}}$. Es la media armónica
de Patankar (1980). La armónica integral es su **generalización a una
interfaz en cualquier posición**.

### Por qué hay que declarar las interfaces (`breakpoints`)

- Gauss-Legendre es exacto para funciones polinómicas, pero no para una
  función con un salto dentro del intervalo.
- Partiendo la integral en las interfaces, cada tramo es suave y la integral
  es exacta.
- **También hay que partir la integral de $q$.** Corregir solo $k$ (M5) o
  solo $Q$ (M1q) deja el orden en 1. Solo corrigiendo los dos (M6) se
  recupera el orden 2.

### Propiedades que conviene recordar

| Situación | Resultado |
|---|---|
| Interfaces en nodos (malla alineada) | Exacto en los nodos ($\sim10^{-11}$ °C) |
| Interfaces dentro de celdas, declaradas | Orden 2 (pendiente ajustada 1,99–2,00) |
| Interfaces dentro de celdas, **no** declaradas | Orden 1. Es la limitación |
| $k$ suave | Orden 2 |
| $q = 0$ en el dominio, cualquier $k(x)$ | **Exacto** en los nodos (caso $k = k_0(1+\beta x)$: error $10^{-14}$) |

### Por qué no las medias nodales

Usan $k$ en los nodos. Si un nodo está sobre la interfaz, su valor depende de
cómo se escribió $k(x)$ y del último bit de `linspace`. Si la interfaz está
dentro de una celda, mezclan materiales sin tener en cuenta las proporciones.
En ambos casos el resultado es de orden 1 (Tabla 3 y Tabla A1).

---

## 3. Preguntas previsibles y respuesta corta

**¿Por qué orden 2 si el error local en Robin es O(Δx)?**
Porque es un solo nodo con volumen $\Delta x/2$: su contribución al error
global es $(\Delta x/2)\cdot O(\Delta x) = O(\Delta x^2)$.

**¿Qué pasa si se olvida $Q_M$?**
El orden cae a 1. Lo demuestra el experimento de control: $p = 0{,}999$ y un
error unas 260 veces mayor.

**¿Por qué el orden entre dos mallas oscila con interfaces no alineadas?**
Porque la posición relativa de la interfaz dentro de su celda cambia de una
malla a otra, y con ella la constante del error. Por eso se usa la pendiente
ajustada sobre muchas mallas y la cota de $E/h^2$.

**¿Por qué Thomas sin pivoteo es estable?**
Porque $A$ tiene diagonal dominante, estricta en las filas 0 y $M$, y es
irreducible (todas las $w > 0$). Es una M-matriz.

**¿Por qué se escala la fila de Dirichlet por $w_{1/2}$?**
Para que todas las filas estén en W/m² y por condicionamiento: $\kappa(A)$
baja entre 60 y 170 veces en el caso físico.

**¿El defecto de balance demuestra algo?**
Demuestra conservación, pero por la suma telescópica es la suma de los
residuos de las filas $1..M$. La prueba independiente son los flujos de
frontera frente a los exactos: $p = 2$, y sus errores coinciden porque
$\phi_L - \phi_0 = \int q$ se cumple exactamente.

**¿Por qué $u_0 = T_\infty$?**
La literatura usa una cara interior adiabática, que es la cota inferior de
las pérdidas. La Dirichlet a la temperatura de la cavidad es el límite
$h_\text{int}\to\infty$, la cota superior. Con $u_0 = 5$ °C la potencia
mínima quedaba por debajo de la cota adiabática, lo que es incoherente.

**¿Por qué trabajar en °C?**
Porque el error de redondeo es proporcional a $|u|$: desplazar $u$ en +300
lo multiplica entre 100 y 175 veces.

---

## 4. Cifras para recordar

| Qué | Valor |
|---|---|
| Orden observado (manufacturado, $N = 21$–$161$) | $p$ entre 1,997 y 2,000 en $L^\infty$ y $L^2$ (1,997 solo en la primera pareja, $L^\infty$); $p \approx 2{,}00$ en los flujos de frontera |
| Control sin $Q_M$ | $p = 0{,}999$, error unas 260 veces mayor |
| Residuo / defecto de balance | $\sim10^{-15}$ / $\le 1{,}5\cdot10^{-13}$ |
| Medias nodales en el caso físico ($N = 21$) | 1,7 °C (aritmética), 0,86 °C (armónica), orden 1 |
| Estudio de alineación, M6 frente a los demás | pendiente 2,0 frente a ~1,0; error máximo 0,08 °C frente a ~1 °C |
| Anti-hielo, $q''_\text{min}$ con $h_R = 500$ | 10,0 (adiabática) a 15,1 kW/m² (Dirichlet) |
| Pérdida hacia el interior (caso base) | 34 % (estimación con resistencias: unos 32 %) |
