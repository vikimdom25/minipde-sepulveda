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

> **Nota para el informe: el extremo de Dirichlet no es una "fuente".**
> El enunciado no exige ninguna fuente de calor en $x = 0$. Allí se impone
> una **temperatura**, no un flujo. El extremo actúa como un **depósito** a
> temperatura $u_0$: aporta o absorbe el calor necesario para mantenerla.
> Ese calor es el flujo de reacción $\phi(0)$, y su signo sale de la
> solución:
>
> - $\phi(0) > 0$: entra calor por $x = 0$ y el extremo hace de **fuente**.
>   Es el montaje clásico de barra o aleta con base caliente, con
>   $u_0 > u_\infty$ y $q = 0$.
> - $\phi(0) < 0$: sale calor por $x = 0$ y el extremo hace de
>   **sumidero**. Es lo que ocurre en nuestros dos casos:
>   - en el manufacturado, $\phi(0) = -a$;
>   - en el anti-hielo, $\phi(0) \approx -6800$ W/m², es decir, el 34 % de
>     la potencia del calefactor se pierde hacia la cavidad.
>
> La fuente física del caso anti-hielo es $q(x)$ en la capa calefactora. Que
> el extremo actúe como fuente o como sumidero depende del escenario. En un
> borde de ataque la cavidad no tiene calefacción y solo puede ser un
> sumidero, y por eso se descartó $u_0 = 5$ °C (ver "Condición en la cara
> interior", §2). Conviene explicarlo en el informe para que quien lo lea no
> espere una fuente en $x = 0$.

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
| $u_0$ | −20 °C ($= u_\infty$) | Cara interior a la temperatura de la cavidad no calefactada (Dirichlet). Es una cota conservadora; ver "Condición en la cara interior" |
| $h_R$ | 500 W/(m²·K) | Convección forzada en el borde de ataque |
| $u_\infty$ | −20 °C | Aire en condiciones de engelamiento (14 CFR 25, Apéndice C) |
| $q'' = q\cdot e_\text{cal}$ | 20 kW/m² | Potencia del calefactor por unidad de área |

### Justificación de los parámetros

| Parámetro | Valor | Rango en la literatura | Fuente |
|---|---|---|---|
| $k$ del GFRP (a través del espesor) | 0,35 | 0,3–0,5 W/(m·K); la resina epoxi sola está en 0,2–0,3 | Compuesto epoxi con fibra de vidrio: 0,43 W/(m·K) a 25 °C [11]; prepreg de tejido de vidrio y epoxi: 0,45 W/(m·K) [12] |
| $k$ de la capa calefactora | 0,30 | Como el GFRP: las capas dieléctricas de las mantas calefactoras son de prepreg de vidrio y epoxi o de termoplástico | Estructura de la manta: [13]. Se toma el extremo inferior del rango del vidrio/epoxi porque la capa es rica en resina |
| $k$ del Ti-6Al-4V | 6,7 | 6,6–7,5 W/(m·K) a temperatura ambiente | 6,6 W/(m·K) a 20 °C (ficha técnica UNS R56400 / AMS 4930) [14] |
| $h_R$ (punto de remanso) | 500 | 270–590 W/(m²·K) según la estimación de abajo; 150–200 W/(m²·K) lejos del remanso [15] | Correlación del cilindro en flujo cruzado [5, cap. 7] |
| $q''$ | 20 kW/m² | 6,5–30 kW/m² en ensayos de laboratorio de un borde de ataque de composite en *running wet* [17]; 31 kW/m² como valor de diseño de *parting strips* electrotérmicos y 4,7–8,7 kW/m² como media de un sistema de des-hielo cíclico [16] | [16], [17] |

**Estimación de $h_R$.** El borde de ataque se aproxima por un cilindro de
diámetro $D = 2\,r_\text{LE}$, como hacen los códigos de engelamiento, y se
usa la correlación de punto de remanso
$\mathrm{Nu}_D = 1{,}15\,\mathrm{Re}_D^{1/2}\,\mathrm{Pr}^{1/3}$ [5]. Con aire a
−20 °C (viscosidad por Sutherland, Pr = 0,715):

| Altitud | $V$ | $r_\text{LE}$ | $\mathrm{Re}_D$ | $h_R$ [W/(m²·K)] |
|---|---|---|---|---|
| 0 m | 90 m/s | 1 cm | $1{,}6\cdot10^5$ | 459 |
| 0 m | 150 m/s | 1 cm | $2{,}6\cdot10^5$ | 593 |
| 3000 m | 90 m/s | 2 cm | $2{,}2\cdot10^5$ | 270 |
| 3000 m | 150 m/s | 1 cm | $1{,}8\cdot10^5$ | 493 |

- La capa límite en el punto de remanso es laminar incluso con estos
  Reynolds, por eso se usa esta correlación.
- La turbulencia del flujo libre y la rugosidad del hielo aumentan $h$.
- El valor base de 500 W/(m²·K) está en la parte alta del rango, lo que es
  **conservador**: exige más potencia.
- El barrido de $h_R$ entre 250 y 1000 W/(m²·K) de la Figura 4 cubre desde un
  remanso limpio a baja velocidad hasta un caso con turbulencia y rugosidad.

### Condición en la cara interior

**Qué hace la literatura.** En los modelos de protección electrotérmica, la
cara interior del laminado se trata habitualmente como **adiabática**:

- Bennani, Trontin y Radenac (2023) indican que la frontera interior "se
  supone normalmente adiabática en el caso de los sistemas electrotérmicos",
  y que una condición de Fourier–Robin se reserva para los sistemas de aire
  sangrado [19].
- Bu et al. (2020) justifican la condición adiabática porque el calefactor
  se coloca cerca de la piel exterior para minimizar la fuga de calor hacia
  el interior [20].

**Por qué aquí es Dirichlet.** El enunciado de la actividad fija una
condición de Dirichlet en $x = 0$. Por tanto, hay que elegir $u_0$ de forma
que tenga un significado físico claro.

**Valor elegido: $u_0 = u_\infty = -20$ °C.** La cara interior está en
contacto con la cavidad del borde de ataque, que no tiene calefacción y está,
aproximadamente, a la temperatura ambiente. Una condición de Dirichlet a esa
temperatura es el **límite $h_\text{int}\to\infty$** de la condición realista,
una Robin interior $-\phi(0) = h_\text{int}\,[u(0) - T_\text{cav}]$:

- La condición adiabática ($h_\text{int} = 0$) da la **cota inferior** de las
  pérdidas hacia el interior.
- La Dirichlet ($h_\text{int}\to\infty$) da la **cota superior**.
- El caso real, con convección natural en la cavidad
  ($h_\text{int} \sim 2$–$10$ W/(m²·K) [5]), está entre ambas.

**Resultado** (Tabla 9, `results/anti_hielo_condicion_interior.md`; solución
analítica por capas con $q'' = 20$ kW/m² y $h_R = 500$ W/(m²·K)):

| Condición en la cara interior | $T_\text{sup}$ [°C] | Pérdida interior | $q''_\text{min}$ [kW/m²] |
|---|---|---|---|
| Adiabática (literatura) | 20,0 | 0 % | 10,00 |
| Robin, $h_\text{int} = 5$, $T_\text{cav} = T_\infty$ | 19,5 | 1,1 % | 10,12 |
| Robin, $h_\text{int} = 50$, $T_\text{cav} = T_\infty$ | 16,5 | 8,8 % | 10,97 |
| **Dirichlet $T_0 = T_\infty$ (caso base)** | **6,4** | **34 %** | **15,15** |
| Dirichlet $T_0 = 5$ °C (versión anterior) | 13,6 | 16 % | 9,74 |

- **La cota adiabática tiene solución cerrada.** Todo el calor sale por la
  superficie, así que $q''_\text{min} = h_R\,(0 - T_\infty) = 10$ kW/m²
  exactamente. El valor calculado lo reproduce.
- **Por qué se descarta $T_0 = 5$ °C.** Daba $q''_\text{min} = 9{,}74$ kW/m²,
  **por debajo de la cota adiabática**. Eso solo es posible si la cara
  interior *aporta* calor a la pared, cuando una cavidad sin calefacción no
  puede hacerlo. Era una condición no conservadora y físicamente
  incoherente.
- **Interpretación de ingeniería.** La potencia mínima está entre 10,0
  (adiabática) y 15,1 kW/m² (Dirichlet). Con convección natural realista en
  la cavidad, unos 10,1 kW/m². La Dirichlet del modelo da la **cota
  superior conservadora**: una manta calefactora dimensionada con ella
  funciona sea cual sea el acoplamiento con la cavidad.

**Contraste del resultado.** El rango obtenido, 10–15 kW/m², es del mismo
orden que el valor de laboratorio para *running wet* en un borde de ataque de
composite: unos 6,5 kW/m², ya con formación de hielo de *runback* aguas abajo
[17]. El modelo no incluye el calor necesario para calentar y evaporar el
agua que impacta. Esa carga aumenta la potencia necesaria, así que en ese
aspecto el modelo subestima la potencia real (ver Limitaciones).

**Variante a comentar:** con escudo de aluminio ($k \approx 160$ W/(m·K)), el
escudo es prácticamente isotermo. Se eligió titanio para que el gradiente en
esa capa sea visible.

### Comprobación preliminar

Una resolución rápida con malla fina (4001 nodos), hecha fuera del
repositorio y solo para comprobar que los parámetros son sensatos, dio lo
siguiente. Se hizo con la condición interior anterior, $T_0 = 5$ °C, que
después se descartó; los valores con el caso base actual están en la
Tabla 5.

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
- La Dirichlet interior ($u_0 = T_\infty$) es el caso extremo de
  acoplamiento con la cavidad. La condición realista sería una Robin con
  convección natural, que da pérdidas mucho menores (Tabla 9). Además, la
  cavidad estará algo por encima de $T_\infty$ por el calentamiento de
  recuperación y por las propias pérdidas del calefactor.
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

Se implementaron cuatro estrategias:

| Estrategia | Definición |
|---|---|
| `midpoint` | $k_{i+1/2} = k(x_{i+1/2})$ |
| `arithmetic` | $k_{i+1/2} = \tfrac12\,(k_i + k_{i+1})$ |
| `harmonic` | $k_{i+1/2} = \dfrac{2\,k_i\,k_{i+1}}{k_i + k_{i+1}}$ |
| `harmonic_integral` (**por defecto**) | $k_{i+1/2} = \Delta x \Big/ \displaystyle\int_{x_i}^{x_{i+1}} \frac{dx}{k}$, con la integral partida en las interfaces declaradas (`breakpoints`) |

- Con $k$ suave (caso manufacturado), las tres son $O(\Delta x^2)$.
- Con $k$ constante a trozos e interfaces en los nodos (caso físico),
  `midpoint` es exacta, porque cada cara queda dentro de un único material.
  Las medias nodales dependen del valor que se asigne a $k$ en el nodo de la
  interfaz, que es ambiguo.
- La media armónica es la correcta cuando la interfaz cae *dentro* de una
  celda, porque reproduce exactamente las resistencias térmicas en serie
  (Patankar, 1980, cap. 4).

**Decisión inicial:** `midpoint`, porque $k(x)$ se conoce como función.

**Resultado del primer experimento** (Tabla 3 de `results/medias_interfaz.md`):

- En el caso manufacturado, todas las estrategias dan $p = 2$.
- En el caso físico, con interfaces en los nodos, `midpoint` es exacta:
  error de $10^{-11}$ °C frente a la solución analítica por capas.
- `arithmetic` y `harmonic` caen a orden 1, con errores de 1,7 y 0,86 °C en
  $N = 21$.

**Decisión definitiva: `harmonic_integral` con `breakpoints`.** La
auditoría mostró que `midpoint` pierde un orden (y el error sube a ~1 °C)
cuando la malla no está alineada con las interfaces. Se diseñó un estudio
específico con siete mecanismos, un barrido de $N = 11\dots401$ y dos
geometrías ([actividad1_alineacion.md](actividad1_alineacion.md)).

- El único mecanismo con orden 2 en mallas no alineadas es la media armónica
  integral (resistencia en serie) junto con la integral de $q$ partida en
  las interfaces. Su pendiente ajustada es 1,99–2,00.
- Es exacto cuando las interfaces caen en nodos y de orden 2 con $k$ suave.
- Con $q = 0$, es exacto para cualquier $k(x)$.

**Ambigüedad en el nodo de interfaz.** Con medias nodales, el valor de
$k(x_i)$ en un nodo situado sobre la interfaz depende de cómo esté escrita
$k(x)$ (por ejemplo, `x < 1.5e-3`) y del último bit de la coordenada
generada por `linspace`. En la práctica, `linspace` produce exactamente
$0{,}0015$ y $0{,}0017000000000000001$, así que ambos nodos toman la $k$ del
material de la derecha. Si el redondeo hubiera caído por debajo, el
resultado sería otro. `midpoint` y `harmonic_integral` no evalúan $k$ en los
nodos y no tienen esta ambigüedad.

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
2. S. K. Thomas, R. P. Cassoni, "Aircraft anti-icing and de-icing techniques
   and modeling", *Journal of Aircraft*, 33(5), 841–854, 1996. (Versión de
   congreso, con C. D. MacArthur como coautor: AIAA Paper 96-0390,
   doi:10.2514/6.1996-390.)
3. L. Bennani, P. Villedieu, M. Salaün, "Two Dimensional Model of an
   Electro-Thermal Ice Protection System", *5th AIAA Atmospheric and Space
   Environments Conference*, San Diego, AIAA 2013-2936, 2013.
   doi:10.2514/6.2013-2936. <https://hal.archives-ouvertes.fr/hal-01853226>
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
11. H. Deng, J. Ramos, P. Yang, "Thermal Properties of a Glass Fiber Filled
    Epoxy (Sumitomo E264H)", póster, Sandia National Laboratories,
    SAND2015-8409C, 2015 (OSTI 1328167).
    <https://www.osti.gov/biblio/1328167>
12. Y. Takizawa, D. D. L. Chung, "Through-thickness thermal conduction in
    glass fiber polymer–matrix composites and its enhancement by composite
    modification", *Journal of Materials Science*, 51(7), 3463–3480, 2016.
    doi:10.1007/s10853-015-9665-x
13. S. M. Lewis et al. (GKN Aerospace Services Ltd), *Electrothermal heater
    mat*, patente US 8 807 483 B2, 2014 (estructura de capas dieléctricas y
    elemento calefactor).
14. Ficha técnica Ti-6Al-4V ELI (AMS 4930/6932), Ulbrich/UPMET:
    $k = 6{,}6$ W/(m·K) a 20 °C.
    <https://www.upmet.com/sites/default/files/products/datasheet/ti-6al-4v-eli-datasheet.pdf>
15. J. E. Dillingh, H. W. M. Hoeijmakers, "Numerical Simulation of Airfoil
    Ice Accretion and Thermal Anti-Icing Systems", *24th ICAS Congress*,
    Yokohama, ICAS 2004-7.5.2, 2004.
    <https://icas.org/icas_archive/ICAS2004/PAPERS/393.PDF>
16. P. Krammer, D. Scholz, *Estimation of Electrical Power Required for
    Deicing Systems*, Technical Note Aero_TN_Deicing, HAW Hamburg, 2009.
    <https://www.fzt.haw-hamburg.de/pers/Scholz/Aero/Aero_TN_Deicing_09-07-14.pdf>
17. F. De Rosa, A. Esposito, "Electrically Heated Composite Leading Edges for
    Aircraft Anti-Icing Applications", *Fluid Dynamics & Materials
    Processing*, 8(1), 107–128, 2012. doi:10.3970/fdmp.2011.008.107
19. L. Bennani, P. Trontin, E. Radenac, "Numerical Simulation of an
    Electrothermal Ice Protection System in Anti-Icing and Deicing Mode",
    *Aerospace*, 10(1), 75, 2023. <https://www.mdpi.com/2226-4310/10/1/75>
20. X. Bu, G. Lin, X. Shen, Z. Hu, D. Wen, "Numerical simulation of aircraft
    thermal anti-icing system based on a tight-coupling method",
    *International Journal of Heat and Mass Transfer*, 148, 119061, 2020.
    doi:10.1016/j.ijheatmasstransfer.2019.119061

---

## 6. Pendientes

- [x] Contrastar $k$, $h_R$ y $q''$ con la literatura (ver "Justificación de
      los parámetros"). Todos los valores están dentro de los rangos
      publicados.
- [x] Completar los datos bibliográficos de las referencias 3, 11, 12, 13,
      15, 16 y 17 (verificados por búsqueda el 2026-11-29).
- [x] Verificar de forma independiente la $q(x)$ del caso manufacturado
      (SymPy y test con diferencias de 6.º orden).
- [x] Derivar la discretización completa: nodo interior, nodo Dirichlet,
      nodo Robin, error de truncamiento y estructura tridiagonal
      (ver `actividad1_discretizacion.md`).
- [x] Reproducir con el solver definitivo los valores de la comprobación
      preliminar: 13,6 °C en la superficie, 16 % perdido hacia el interior y
      9,7 kW/m² de potencia mínima, con $T_0 = 5$ °C (Tabla 9).
- [x] Justificar la condición de la cara interior con bibliografía: se
      cambió $T_0$ de 5 °C a $T_\infty$ (ver "Condición en la cara
      interior").
