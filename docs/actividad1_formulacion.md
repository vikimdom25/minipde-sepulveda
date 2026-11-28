# Actividad 1 · Formulación del problema

Difusión estacionaria con conductividad variable aplicada a un sistema
anti-hielo electrotérmico en el borde de ataque de un ala.

> Documento de trabajo. Base de las secciones de formulación (3.1) y de
> decisiones de discretización (3.2) del informe.

---

## 1. Problema general

Se busca la temperatura estacionaria $u(x)$ en un dominio unidimensional
$0 < x < L$:

$$
-\frac{d}{dx}\left[k(x)\,\frac{du}{dx}\right] = q(x), \qquad 0 < x < L
$$

$$
u(0) = u_0, \qquad -k(L)\,\frac{du}{dx}(L) = h_R\,\bigl[u(L) - u_\infty\bigr]
$$

### Notación

El enunciado usa $h$ tanto para el coeficiente de convección como para el
paso de malla. Para evitar ambigüedades, en todo el trabajo se emplea:

- $h_R$: coeficiente de transferencia de calor por convección (condición Robin);
- $\Delta x$: paso de la malla uniforme.

### Variables, parámetros y unidades

| Símbolo | Significado | Unidades SI |
|---|---|---|
| $x$ | Coordenada a través del espesor (0 = cara interior) | m |
| $u(x)$ | Temperatura | K (o °C; el problema es lineal en diferencias de temperatura) |
| $L$ | Espesor total del laminado | m |
| $k(x)$ | Conductividad térmica, $k(x) > 0$ | W/(m·K) |
| $q(x)$ | Fuente volumétrica de calor (efecto Joule) | W/m³ |
| $u_0$ | Temperatura impuesta en la cara interior | K |
| $h_R$ | Coeficiente de convección exterior, $h_R > 0$ | W/(m²·K) |
| $u_\infty$ | Temperatura del aire exterior | K |
| $\phi(x) = -k\,u'$ | Flujo de calor (positivo en $+x$) | W/m² |

### Coherencia dimensional

- Ecuación: $\left[\dfrac{d}{dx}\left(k\dfrac{du}{dx}\right)\right] =
  \dfrac{1}{\text{m}}\cdot\dfrac{\text{W}}{\text{m·K}}\cdot\dfrac{\text{K}}{\text{m}}
  = \dfrac{\text{W}}{\text{m}^3} = [q]$ ✓
- Condición Robin: $[k\,u'] = \dfrac{\text{W}}{\text{m·K}}\cdot\dfrac{\text{K}}{\text{m}}
  = \dfrac{\text{W}}{\text{m}^2}$ y $[h_R(u - u_\infty)] =
  \dfrac{\text{W}}{\text{m}^2\text{K}}\cdot\text{K} = \dfrac{\text{W}}{\text{m}^2}$ ✓

### Balance global (continuo)

Integrando la ecuación en $[0, L]$:

$$
\underbrace{h_R\,[u(L) - u_\infty]}_{\text{sale al aire}}
\;-\;
\underbrace{\bigl(-k(0)\,u'(0)\bigr)}_{\text{entra por } x=0}
\;=\;
\underbrace{\int_0^L q(x)\,dx}_{\text{potencia generada}}
$$

Este balance se usará como verificación adicional, a través del *defecto de
balance* discreto.

---

## 2. Caso físico: anti-hielo electrotérmico

### Descripción del fenómeno

En condiciones de engelamiento, las gotas de agua subenfriadas impactan en el
borde de ataque y se congelan, lo que degrada la sustentación y aumenta la
resistencia. Un sistema **anti-hielo electrotérmico** mantiene la superficie
por encima de 0 °C mediante una resistencia calefactora embebida en el
laminado del borde de ataque. Se modela la conducción **a través del
espesor** del laminado.

**Pregunta de ingeniería:** ¿qué potencia mínima por unidad de área $q''$
debe aportar el calefactor para que la superficie exterior se mantenga por
encima de 0 °C? ¿Qué fracción de esa potencia se pierde hacia el interior?

### Geometría y materiales (de la cara interior a la exterior)

| Capa | Intervalo $x$ [mm] | Espesor [mm] | $k$ [W/(m·K)] | $q$ [W/m³] |
|---|---|---|---|---|
| Laminado de fibra de vidrio/epoxi (GFRP), a través del espesor | 0 – 1,5 | 1,5 | 0,35 | 0 |
| Calefactor (elemento resistivo en dieléctrico) | 1,5 – 1,7 | 0,2 | 0,30 | $1{,}0\cdot10^{8}$ |
| Escudo antierosión de Ti-6Al-4V | 1,7 – 2,0 | 0,3 | 6,7 | 0 |

### Condiciones de contorno y datos

| Parámetro | Valor | Comentario |
|---|---|---|
| $L$ | 2,0 mm | Espesor total |
| $u_0$ | 5 °C | Cara interior (Dirichlet); idealización, ver supuestos |
| $h_R$ | 500 W/(m²·K) | Convección forzada en el borde de ataque |
| $u_\infty$ | −20 °C | Aire en condiciones de engelamiento (14 CFR 25, Apéndice C) |
| $q'' = q\cdot e_\text{cal}$ | 20 kW/m² | Potencia del calefactor por unidad de área |

> **Pendiente:** todos los valores de $k$, $h_R$ y $q''$ son órdenes de
> magnitud razonables, no datos citados. Deben contrastarse con Bergman et
> al. (tablas del Apéndice A) y con Bennani et al. o Thomas et al. antes de
> la versión final del informe.

**Variante a comentar:** con escudo de aluminio ($k \approx 160$ W/(m·K)), el
escudo es prácticamente isotermo. Se eligió titanio para que el gradiente en
esa capa sea visible.

### Comprobación preliminar

Una resolución rápida con malla fina (4001 nodos), hecha fuera del
repositorio y solo para comprobar que los parámetros son sensatos, da:

| Magnitud | Valor aproximado |
|---|---|
| Temperatura de la superficie exterior | 13,6 °C |
| Temperatura máxima (dentro del calefactor) | 19,1 °C |
| Fracción de $q''$ perdida hacia el interior | ≈ 16 % |
| $q''$ mínima para superficie a 0 °C | ≈ 9,7 kW/m² |

Estos valores deberán reproducirse con el solver definitivo.

### Supuestos

1. **Régimen estacionario.** Corresponde a un sistema *anti-hielo*, que
   funciona con potencia constante, y no a un sistema *des-hielo*, que
   funciona en ciclos y requeriría un modelo transitorio.
2. **Conducción unidimensional** a través del espesor. El radio de curvatura
   del borde de ataque (cm) es mucho mayor que el espesor (mm), y se
   desprecia la conducción a lo largo de la cuerda y la envergadura.
3. **Propiedades constantes por capa**, independientes de la temperatura, de
   modo que el problema es lineal.
4. **Contacto térmico perfecto** entre capas: temperatura y flujo continuos
   en las interfaces, sin resistencia de contacto.
5. **Generación uniforme** dentro de la capa calefactora.
6. **Convección exterior** con un $h_R$ y una $u_\infty$ constantes.

### Limitaciones

- No se modela el cambio de fase del agua, ni el agua que escurre por la
  superficie (*runback*), ni el calor latente o sensible del agua que impacta.
- $h_R$ varía a lo largo de la cuerda (es máximo cerca del punto de
  remanso); aquí se toma un valor representativo.
- $u_0$ constante en la cara interior es una idealización: en realidad esa
  cara intercambia calor con el aire de la cavidad interior, lo que se
  describiría mejor con una segunda condición Robin.
- No se considera radiación.

---

## 3. Caso manufacturado (verificación del código)

Caso adimensional, con coeficientes suaves, para verificar la
implementación y medir el orden de convergencia.

| Elemento | Definición |
|---|---|
| Dominio | $L = 1$ |
| Conductividad | $k(x) = 1 + x^2$ |
| Solución manufacturada | $u(x) = 1 + \sin(ax)$, con $a = 3\pi/4$ |
| Fuente | $q(x) = (1 + x^2)\,a^2\sin(ax) - 2ax\cos(ax)$ |
| Dirichlet | $u_0 = u(0) = 1$ |
| Robin | $h_R = 2$, $\;u_\infty = u(1) + \dfrac{k(1)\,u'(1)}{h_R} = 1 + \dfrac{\sqrt2}{2} - \dfrac{a\sqrt2}{2} \approx 0{,}0410$ |

### Deducción de $q(x)$

$$
u' = a\cos(ax), \qquad k\,u' = (1 + x^2)\,a\cos(ax)
$$

$$
(k\,u')' = 2ax\cos(ax) - (1 + x^2)\,a^2\sin(ax)
\;\;\Rightarrow\;\;
q = -(k\,u')' = (1 + x^2)\,a^2\sin(ax) - 2ax\cos(ax)
$$

> **Pendiente:** comprobar la derivada de forma independiente, a mano o con
> SymPy, y añadir un test que la verifique numéricamente.

### Justificación de la elección

- **$u$ no es un polinomio de grado ≤ 2**, así que el esquema no la
  reproduce exactamente y el error de truncamiento es visible.
- **$k$ no es constante**, de modo que se prueba el tratamiento de $k$ en las
  interfaces.
- **$u'(L) \neq 0$**, de modo que la condición Robin intercambia flujo y se
  prueba de verdad. Con, por ejemplo, $u = \sin(\pi x/2)$ se tendría
  $u'(1) = 0$ y la condición degeneraría en $u(1) = u_\infty$.
- La solución es suave ($C^\infty$), requisito para observar orden 2 en el
  régimen asintótico.

---

## 4. Decisiones de diseño para la discretización

### 4.1 Mallas y posición de las interfaces

Malla uniforme de nodos $x_i = i\,\Delta x$, $i = 0, \dots, N-1$, con
$\Delta x = L/(N-1)$ y $N \in \{21, 41, 81, 161\}$.

En el caso físico, la malla más gruesa ($N = 21$) tiene $\Delta x = 0{,}1$ mm,
así que las interfaces $x = 1{,}5$ y $1{,}7$ mm son los nodos 15 y 17. Al
duplicar la resolución, siguen siendo nodos en todas las mallas, y
**ninguna cara $x_{i+1/2}$ cae sobre una interfaz**.

Alinear las interfaces con las caras no es posible con mallas que se
duplican, porque una cara de la malla gruesa pasa a ser un nodo de la fina.

### 4.2 Conductividad en las caras $k_{i+1/2}$

Se implementarán tres estrategias:

| Estrategia | Definición |
|---|---|
| `midpoint` | $k_{i+1/2} = k(x_{i+1/2})$ |
| `arithmetic` | $k_{i+1/2} = \tfrac12\,(k_i + k_{i+1})$ |
| `harmonic` | $k_{i+1/2} = \dfrac{2\,k_i\,k_{i+1}}{k_i + k_{i+1}}$ |

- Con $k$ suave (caso manufacturado), las tres son $O(\Delta x^2)$.
- Con $k$ constante a trozos e interfaces en los nodos (caso físico),
  `midpoint` es exacta, porque cada cara queda dentro de un único material.
  Las medias nodales dependen del valor que se asigne a $k$ en el nodo de la
  interfaz, que es ambiguo.
- La media armónica es la correcta cuando la interfaz cae *dentro* de una
  celda, porque reproduce exactamente las resistencias térmicas en serie
  (Patankar, 1980, cap. 4).

**Decisión:** `midpoint` por defecto, porque $k(x)$ se conoce como función.
La elección se justificará con un experimento que compare las tres
estrategias en el caso físico.

### 4.3 Fuente como media sobre la celda

Como $q$ es discontinua en el caso físico, se usa la media sobre el volumen
de control de cada nodo en lugar del valor nodal:

$$
q_i = \frac{1}{|V_i|}\int_{V_i} q(x)\,dx
$$

Si se evaluara en los nodos, con $N = 21$ se asignaría potencia a tres nodos
(15, 16 y 17), equivalentes a 0,3 mm, cuando el calefactor solo mide 0,2 mm:
un **50 % más de potencia** de la real, y el balance global no cerraría
nunca. Con la media sobre la celda, los nodos de interfaz reciben $q/2$ y la
potencia total discreta es exacta.

Para el caso manufacturado ($q$ suave), la diferencia entre el valor nodal y
la media sobre la celda es $O(\Delta x^2)$ y no altera el orden.

### 4.4 Frontera Robin en media celda

En el nodo $x_{N-1} = L$ se plantea el balance en la media celda
$[x_{N-3/2},\, L]$ en lugar de usar una diferencia hacia atrás. Así se
conserva el orden global 2. La derivación completa irá en
`docs/actividad1_discretizacion.md`.

---

## 5. Referencias

1. R. W. Gent, N. P. Dart, J. T. Cansdale, "Aircraft icing", *Phil. Trans. R.
   Soc. A*, 358(1776), 2873–2911, 2000. doi:10.1098/rsta.2000.0689
2. S. K. Thomas, R. P. Cassoni, C. D. MacArthur, "Aircraft anti-icing and
   deicing techniques and modeling", *Journal of Aircraft*, 33(5), 841–854,
   1996. (Versión de congreso: AIAA Paper 96-0390, doi:10.2514/6.1996-390.)
3. L. Bennani, P. Villedieu, M. Salaün, modelo de sistemas electrotérmicos de
   protección contra hielo en estructuras multicapa, ONERA/Airbus, AIAA, 2013.
   <https://hal.archives-ouvertes.fr/hal-01853226> *(completar el título
   exacto a partir del PDF)*
4. 14 CFR Part 25, Appendix C — *Icing conditions*.
5. T. L. Bergman, A. S. Lavine, F. P. Incropera, D. P. DeWitt, *Fundamentals of
   Heat and Mass Transfer*, 7.ª ed., Wiley, 2011.
6. S. V. Patankar, *Numerical Heat Transfer and Fluid Flow*, Hemisphere, 1980.
7. R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial
   Differential Equations*, SIAM, 2007.
8. P. J. Roache, "Code verification by the method of manufactured solutions",
   *J. Fluids Eng.*, 124(1), 4–10, 2002. doi:10.1115/1.1436090
9. K. Salari, P. Knupp, *Code Verification by the Method of Manufactured
   Solutions*, Sandia Report SAND2000-1444, 2000.
10. W. L. Oberkampf, C. J. Roy, *Verification and Validation in Scientific
    Computing*, Cambridge University Press, 2010.

---

## 6. Pendientes

- [ ] Contrastar $k$, $h_R$ y $q''$ con las referencias 2, 3 y 5.
- [ ] Verificar de forma independiente la $q(x)$ del caso manufacturado.
- [ ] Completar la referencia 3.
- [ ] Derivar la discretización completa: nodo interior, nodo Dirichlet,
      nodo Robin, error de truncamiento y estructura tridiagonal.
