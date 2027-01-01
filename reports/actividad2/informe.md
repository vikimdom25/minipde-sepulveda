# Actividad 2 · ¿Por qué explota mi simulación?

**Santiago Sepúlveda-Otero** · Métodos Numéricos en Ecuaciones Diferenciales · Curso 2026–2027<br>
Repositorio: <https://github.com/vikimdom25/minipde-sepulveda>, rama `actividad/estabilidad-temporal`

**Resumen.** Una simulación explota cuando $\Delta t\,\lambda$ cae fuera de la región de estabilidad del método para algún autovalor $\lambda$ del problema, aunque ese modo no se vea en los datos iniciales. Con $\lambda=-10$ y $\Delta t_\mathrm{nom}=0{,}30$ explotan Euler explícito (EE), Heun y también RK4; solo Euler implícito (EI) decae. En advección-difusión, EE exige $r\le 1/2$ y $C^2\le 2r$. Con $r=0{,}593$ la condición inicial suave parece correcta en $T=0{,}2$, pero el redondeo ya está creciendo y la solución explota en $t\approx0{,}93$. Los órdenes medidos son 2 en espacio y 1 en tiempo. Las demostraciones ampliadas están en `docs/actividad2_deducciones.md`.

## 1. Regiones de estabilidad

### 1.1. Deducción de $R(z)$

Se aplica cada método a $y'=\lambda y$, con $z=\lambda\Delta t$, y se agrupa el factor que multiplica a $y_n$.

- **Euler explícito.** $y_{n+1}=y_n+\Delta t\,\lambda y_n$, luego $R(z)=1+z$.
- **Euler implícito.** La incógnita aparece en los dos miembros: $y_{n+1}=y_n+z\,y_{n+1}$. Se despeja de $(1-z)\,y_{n+1}=y_n$, y queda $R(z)=\dfrac{1}{1-z}$.
- **Heun.** $k_1=\lambda y_n$ y $k_2=\lambda(y_n+\Delta t\,k_1)=\lambda(1+z)y_n$. Con $y_{n+1}=y_n+\frac{\Delta t}{2}(k_1+k_2)$ resulta $R(z)=1+z+\dfrac{z^2}{2}$.
- **RK4.** $k_1=\lambda y_n$, $k_2=\lambda\left(1+\frac z2\right)y_n$, $k_3=\lambda\left(1+\frac z2+\frac{z^2}{4}\right)y_n$ y $k_4=\lambda\left(1+z+\frac{z^2}{2}+\frac{z^3}{4}\right)y_n$. Al sumar $\frac{\Delta t}{6}(k_1+2k_2+2k_3+k_4)$:

$$R(z)=1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}.$$

Las tres funciones explícitas son la serie de $e^z$ truncada en el orden $p$ del método, así que $R(z)-e^z=O(z^{p+1})$. La de EI cumple lo mismo con $p=1$, pero es racional, y de ahí vienen sus diferencias.

**Singularidad en $z=1$.** La ecuación del paso es $0\cdot y_{n+1}=y_n$: no tiene solución si $y_n\ne0$, y $R$ tiene un polo simple. Con $\lambda<0$ y $\Delta t>0$ se tiene $1-z>1$ y el polo nunca se alcanza. Solo aparece en problemas con crecimiento ($\lambda>0$, $\Delta t=1/\lambda$). El código devuelve $|R|=\infty$ en ese punto y el integrador lanza un error en lugar de propagar `nan`.

### 1.2. Regiones y estabilidad absoluta

![Regiones de estabilidad](../../figures/actividad2/regiones_estabilidad.png)

*Figura 1. Región $|R(z)|\le1$ (sombreada) en una malla de 601 × 601 puntos, con los dos valores de $z$ del apartado 2.*

Como $y_n=R(z)^n y_0$, la sucesión está acotada para todo $n$ si y solo si $|R(z)|\le1$, y tiende a 0 si $|R(z)|<1$. Una perturbación (por ejemplo, el redondeo) se multiplica por el mismo factor. Por eso $|R|\le1$ define la estabilidad absoluta. Las diferencias entre métodos son:

- **EE:** disco de centro $-1$ y radio 1. En el eje real, $-2\le z\le0$. Para $-2<z<-1$ la solución decae, pero cambia de signo en cada paso.
- **Heun:** región mayor en la dirección imaginaria, pero con el **mismo límite real**, $z=-2$. Más orden no implica más estabilidad para un problema disipativo.
- **RK4:** llega a $z\approx-2{,}785$ e incluye el tramo $|\mathrm{Im}\,z|\le2\sqrt2$ del eje imaginario. EE y Heun no contienen ningún punto de ese eje salvo el origen.
- **EI:** el exterior del disco de centro $1$ y radio 1. Contiene todo el semiplano $\mathrm{Re}\,z\le0$ (es A-estable), y además $R\to0$ cuando $z\to-\infty$ (L-estable) [1]. Ningún método explícito puede ser A-estable, porque su $R$ es un polinomio y no está acotada.

**Estabilidad no es convergencia.** La estabilidad absoluta se refiere a un $\Delta t$ fijo con $n\to\infty$: que la solución numérica no crezca. La convergencia se refiere a un $T$ fijo con $\Delta t\to0$: que el error tienda a 0. EE es convergente (orden 1) y, aun así, explota con $\Delta t=0{,}286$. EI es estable con cualquier $\Delta t$, y con pasos grandes da un resultado acotado pero erróneo.

## 2. Error y coste en una EDO

Se resuelve $y'=-10y$, $y(0)=1$, hasta $T=2$, con $N=\lceil T/\Delta t_\mathrm{nom}\rceil$ y $\Delta t=T/N$. El enunciado disponible está cortado en el apartado 3 («Añade dos experimentos con Euler explícit…»). Se ha interpretado como dos pasos a ambos lados del límite $\Delta t=2/|\lambda|=0{,}2$, y se añade el propio límite como referencia.

*Tabla 1. EDO. Cada tiempo es la mediana de 15 mediciones.*

<!-- tabla:edo -->

| Método | Δt nom. | N | Δt | \|R(λΔt)\| | Error en T | Error máx. en [0,T] | máx \|yₙ\| | Tiempo [µs] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euler explícito | 0,05 | 40 | 0,05 | 0,500 | 2,06·10⁻⁹ | 0,118 | 1,00 | 24,9 |
| Euler implícito | 0,05 | 40 | 0,05 | 0,667 | 8,84·10⁻⁸ | 0,0766 | 1,00 | 22,4 |
| Heun (RK2) | 0,05 | 40 | 0,05 | 0,625 | 4,78·10⁻⁹ | 0,0227 | 1,00 | 37,1 |
| RK4 | 0,05 | 40 | 0,05 | 0,607 | 3,29·10⁻¹¹ | 2,91·10⁻⁴ | 1,00 | 59,1 |
| Euler explícito | 0,3 | 7 | 0,2857 | 1,86 | 76,2 | 76,2 | 76,2 | 10,4 |
| Euler implícito | 0,3 | 7 | 0,2857 | 0,259 | 7,87·10⁻⁵ | 0,202 | 1,00 | 9,74 |
| Heun (RK2) | 0,3 | 7 | 0,2857 | 2,22 | 270 | 270 | 270 | 12,2 |
| RK4 | 0,3 | 7 | 0,2857 | 1,11 | 2,13 | 2,13 | 2,13 | 16,2 |
| Euler explícito | 0,19 | 11 | 0,1818 | 0,818 | 0,110 | 0,981 | 1,00 | 12,3 |
| Euler explícito | 0,2 | 10 | 0,2 | 1,00 | 1,000 | 1,14 | 1,00 | 11,8 |
| Euler explícito | 0,23 | 9 | 0,2222 | 1,22 | 6,09 | 6,09 | 6,09 | 11,4 |

<!-- /tabla:edo -->

![Soluciones de la EDO](../../figures/actividad2/edo_soluciones.png)

*Figura 2. Casos estables (izquierda), casos con $\Delta t_\mathrm{nom}=0{,}30$ (centro) y EE alrededor de su límite (derecha).*

**¿Qué métodos son estables?** Con $z=-0{,}5$, los cuatro. Con $z=-2{,}857$, solo EI. RK4 también falla, aunque por poco: su límite es $-2{,}785$ y $|R|=1{,}11$, así que crece despacio (2,13 tras siete pasos) y sin oscilar, lo que lo hace más difícil de detectar que EE. En el límite exacto $z=-2$, EE oscila entre $+1$ y $-1$ indefinidamente: es estable, pero no decae.

**¿Cuáles son más precisos?** Con $\Delta t=0{,}05$, el error máximo en $[0,T]$ sigue el orden de los métodos: 0,118 y 0,077 en los Euler, 0,023 en Heun y 0,0003 en RK4. El error en $T$ engaña: $y(2)=2{,}06\cdot10^{-9}$, de modo que el $2{,}06\cdot10^{-9}$ de EE es un error relativo del 100 % y, sin embargo, es menor que el de Heun. Por eso se añadió la columna del error máximo. En régimen asintótico ($N=160$ a $640$), los órdenes medidos son 1,02 (EE), 0,98 (EI), 2,03 (Heun) y 4,04 (RK4).

**Estable no significa preciso.** EI con $\Delta t=0{,}286$ es estable, pero en el primer paso da $1/3{,}857=0{,}259$ cuando el valor exacto es $e^{-2{,}857}=0{,}057$: es 4,5 veces mayor. También EE con $\Delta t=0{,}182$ es estable ($|R|=0{,}82$), y su error máximo es 0,98 porque alterna de signo.

**¿Qué coste tienen?** El coste por paso crece con las evaluaciones de $f$ (1, 2 y 4 en EE, Heun y RK4). Con $N=40$, RK4 cuesta entre dos y tres veces más que EE y reduce el error máximo unas 400 veces. EI cuesta aquí lo mismo que EE solo porque su ecuación es escalar y se resuelve con una división; en un sistema no es así (apartado 3). Los tiempos son de microsegundos y los domina el intérprete de Python, así que valen como orden de magnitud.

## 3. Transporte y dispersión de un contaminante

### 3.1. Discretización y resultados

Con $M$ nodos periódicos, $U'=AU$ y $A=-aD_1+\nu D_2$, donde los índices se toman módulo $M$. EE calcula $U^{n+1}=U^n+\Delta t\,AU^n$. EI resuelve $(I-\Delta t\,A)U^{n+1}=U^n$ **sin formar la inversa**: se hace una factorización LU dispersa al principio y dos sustituciones triangulares por paso.

*Tabla 2. Transporte-dispersión con $M=40$, $T=0{,}2$, $a=1$, $\nu=0{,}05$. En $\max_k|G_k|$ se excluye $k=0$, que siempre vale 1.*

<!-- tabla:transporte -->

| CI | Método | r nom. | N | Δt | r | C | C²−2r | máxₖ \|Gₖ\| | Error ∞ en T | Tiempo [ms] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| suave | Euler explícito | 0,4 | 40 | 5,00·10⁻³ | 0,4 | 0,2 | −0,76 | 0,991 | 0,0136 | 0,223 |
| suave | Euler implícito | 0,4 | 40 | 5,00·10⁻³ | 0,4 | 0,2 | −0,76 | 0,990 | 0,0162 | 0,606 |
| suave | Euler explícito | 0,6 | 27 | 7,41·10⁻³ | 0,5926 | 0,2963 | −1,097 | 1,37 | 0,0208 | 0,156 |
| suave | Euler implícito | 0,6 | 27 | 7,41·10⁻³ | 0,5926 | 0,2963 | −1,097 | 0,985 | 0,0228 | 0,500 |
| compuesta | Euler explícito | 0,4 | 40 | 5,00·10⁻³ | 0,4 | 0,2 | −0,76 | 0,991 | 0,0136 | 0,230 |
| compuesta | Euler implícito | 0,4 | 40 | 5,00·10⁻³ | 0,4 | 0,2 | −0,76 | 0,990 | 0,0162 | 0,581 |
| compuesta | Euler explícito | 0,6 | 27 | 7,41·10⁻³ | 0,5926 | 0,2963 | −1,097 | 1,37 | 0,344 | 0,155 |
| compuesta | Euler implícito | 0,6 | 27 | 7,41·10⁻³ | 0,5926 | 0,2963 | −1,097 | 0,985 | 0,0228 | 0,503 |

<!-- /tabla:transporte -->

![Perfiles](../../figures/actividad2/transporte_perfiles.png)

*Figura 3. Perfiles en $T=0{,}2$ para las dos condiciones iniciales (CI) y los dos valores de $r$.*

### 3.2. Análisis de von Neumann

Sea $U_j^n=G^n e^{ij\theta}$, con $\theta=2\pi kh$. Como $e^{i\theta}-e^{-i\theta}=2i\sin\theta$ y $e^{i\theta}-2+e^{-i\theta}=-4\sin^2(\theta/2)$, al sustituir en EE se obtiene

$$G(\theta)=1-4r\sin^2\frac{\theta}{2}-iC\sin\theta .$$

Los modos de Fourier son los vectores propios de $A$, que es circulante, con autovalores $\lambda_k=-\frac{4\nu}{h^2}\sin^2\frac{\theta_k}{2}-i\frac ah\sin\theta_k$. Por tanto $G(\theta_k)=1+\Delta t\lambda_k=R_\mathrm{EE}(\Delta t\lambda_k)$: **von Neumann es el criterio del apartado 1 aplicado a cada autovalor de $A$**. Además $A$ es normal, así que $|G_k|\le1$ para todo $k$ equivale a que la norma 2 no crezca.

**Condiciones.** Con $s=\sin^2(\theta/2)\in[0,1]$ se tiene $\sin^2\theta=4s(1-s)$, y

$$|G|^2-1=(1-4rs)^2+4C^2s(1-s)-1=4s\,\big[\,(C^2-2r)+(4r^2-C^2)\,s\,\big].$$

El corchete es lineal en $s$, así que es $\le0$ en todo $[0,1]$ si y solo si lo es en los extremos. En $s=0$ da $C^2\le2r$. En $s=1$ da $4r^2\le2r$, es decir, $0\le r\le\frac12$. Las condiciones son, pues, necesarias y suficientes [2, 3]. La primera controla los modos largos y equivale a $\Delta t\le2\nu/a^2$. La segunda controla el modo de malla $\theta=\pi$, donde $G=1-4r$.

**Comprobación con los valores efectivos.** Para $r_\mathrm{nom}=0{,}40$: $r=0{,}4\le0{,}5$ y $C^2=0{,}04\le0{,}8$, estable. Para $r_\mathrm{nom}=0{,}60$: $N=27$, $r=0{,}593>0{,}5$ y $C^2=0{,}088\le1{,}185$. Falla solo la condición difusiva, y $G(\pi)=-1{,}37$. Para EI, $\mathrm{Re}\,\lambda_k\le0$ implica $|1/(1-\Delta t\lambda_k)|\le1$ con cualquier $\Delta t$.

![Espectro](../../figures/actividad2/von_neumann_espectro.png)

*Figura 4. Izquierda: espectro $\Delta t\lambda_k$ y región de EE. Centro: $|G(\theta)|$; los puntos son los modos de la malla. Derecha: crecimiento de las altas frecuencias al prolongar el caso $r=0{,}593$.*

### 3.3. Qué le ocurre a cada modo

*Tabla 3. Amplitud y velocidad de cada modo en $T=0{,}2$, a partir de $G_k$. Las amplitudes iniciales son 1 ($k=1$) y 0,1 ($k=15$).*

<!-- tabla:modos -->

| k | Solución | \|Gₖ\| | Amplitud en T | Velocidad |
|---:|---|---:|---:|---:|
| 1 | Exacta (EDP) | — | 0,674 | 1,000 |
| 1 | Semidiscreta | — | 0,674 | 0,9959 |
| 1 | EE, r = 0,4 | 0,991 | 0,687 | 1,005 |
| 1 | EI, r = 0,4 | 0,990 | 0,663 | 0,9859 |
| 1 | EE, r = 0,5926 | 0,986 | 0,693 | 1,010 |
| 1 | EI, r = 0,5926 | 0,985 | 0,658 | 0,9809 |
| 15 | Exacta (EDP) | — | 2,65·10⁻⁴⁰ | 1,000 |
| 15 | Semidiscreta | — | 1,89·10⁻²⁵ | 0,3001 |
| 15 | EE, r = 0,4 | 0,392 | 5,43·10⁻¹⁸ | 5,884 |
| 15 | EI, r = 0,4 | 0,422 | 1,03·10⁻¹⁶ | 0,1267 |
| 15 | EE, r = 0,5926 | 1,04 | 0,324 | 4,211 |
| 15 | EI, r = 0,5926 | 0,330 | 9,98·10⁻¹⁵ | 0,09911 |

<!-- /tabla:modos -->

**Física.** La advección traslada el perfil $aT=0{,}2$ sin deformarlo. La difusión amortigua cada modo con una tasa $\nu(2\pi k)^2$: el modo $k=1$ conserva el 67 % de su amplitud, mientras que el $k=15$ se divide entre $e$ cada 0,002 unidades de tiempo, menos que un solo $\Delta t$. Las dos CI tienen, por tanto, la misma solución exacta en $T$ a efectos prácticos.

**Errores de la discretización en $k=1$.** El error temporal de EE equivale, a primer orden, a una difusión $\nu-a^2\Delta t/2$ (0,0475 en lugar de 0,05 con $r=0{,}4$), y el de EI a $\nu+a^2\Delta t/2$. Por eso EE amortigua de menos (0,687) y EI de más (0,663), frente al valor exacto 0,674. La condición $C^2\le2r$ dice precisamente que la difusión efectiva de EE no sea negativa. En fase, las diferencias centradas retrasan la onda (velocidad 0,996), EE la adelanta y EI la retrasa aún más.

**Modo $k=15$.** Tiene 2,7 nodos por longitud de onda y la malla lo transporta mal: su velocidad semidiscreta es 0,30 en lugar de 1. Con $r=0{,}4$ esto no importa, porque también desaparece en la solución numérica. Con $r=0{,}593$, EE lo amplifica ($|G|=1{,}045$): en lugar de anularse, pasa de 0,1 a 0,324, y es la oscilación de la Figura 3. Como $G\approx-1{,}02-0{,}21i$, casi cambia de signo en cada paso, y la «velocidad» 4,2 no tiene significado físico.

**La inestabilidad puede estar oculta.** Con la CI suave y $r=0{,}593$, EE da un error de 0,021, similar al de EI, y el perfil parece correcto. Sin embargo, hay autovalores fuera de la región. El modo $\theta=\pi$ parte del redondeo ($\sim10^{-16}$) y se multiplica por 1,37 en cada paso. Tras 27 pasos sigue siendo invisible, pero al prolongar el cálculo el error supera 1 en $n=125$ ($t\approx0{,}93$); con la CI compuesta, en $n=54$. Con $M=80$ y $N=100$ ($r=0{,}64$) no hace falta prolongarlo: la CI suave termina en $T=0{,}2$ con un error de unos 800. Que una gráfica parezca buena no demuestra que el cálculo sea estable; hay que comprobar $r$ y $C$.

**Coste.** Con el mismo $N$, EI tarda en torno a 2,5–3 veces lo que EE ($M=40$), por la factorización y las sustituciones.

## 4. Convergencia y coste

### 4.1. Error espacial

La referencia $U(T)=e^{TA}U(0)$ (`scipy.linalg.expm` [4]) no tiene error de integración temporal, así que su diferencia con la solución exacta es solo espacial. Por Taylor, $D_1u=u_x+\frac{h^2}{6}u_{xxx}+O(h^4)$ y $D_2u=u_{xx}+\frac{h^2}{12}u_{xxxx}+O(h^4)$: los términos impares se cancelan por simetría, y se espera **orden 2**.

*Tabla 4. Convergencia espacial (CI suave, $T=0{,}2$). La predicción es $|e^{T\lambda_1}-e^{T\mu_1}|$, con $\mu_1$ el exponente exacto del modo $k=1$.*

<!-- tabla:convergencia_espacial -->

| M | h | Error espacial ∞ | Predicción modal | Orden p |
|---:|---:|---:|---:|---:|
| 20 | 0,05 | 0,0139 | 0,0141 | — |
| 40 | 0,025 | 3,52·10⁻³ | 3,52·10⁻³ | 1,981 |
| 80 | 0,0125 | 8,81·10⁻⁴ | 8,81·10⁻⁴ | 1,999 |

<!-- /tabla:convergencia_espacial -->

### 4.2. Error temporal

Con $M=80$ se compara con $e^{TA}U(0)$, calculado en la misma malla, y el error espacial no interviene. Antes de añadir EE se comprueba su estabilidad: $N=100$ da $r=0{,}64$ y se descarta; el mínimo admisible es $N=128$.

*Tabla 5. Convergencia temporal (CI suave, $M=80$). El error total se mide frente a la solución exacta de la EDP.*

<!-- tabla:convergencia_temporal -->

| Método | N | Δt | r | Error temporal ∞ | Orden p | Error total ∞ | Residuo rel. máx. | Tiempo [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euler implícito | 100 | 2,00·10⁻³ | 0,64 | 5,80·10⁻³ | — | 6,24·10⁻³ | 3,51·10⁻¹⁶ | 0,957 |
| Euler implícito | 200 | 1,00·10⁻³ | 0,32 | 2,91·10⁻³ | 0,9956 | 3,39·10⁻³ | 2,35·10⁻¹⁶ | 1,61 |
| Euler implícito | 400 | 5,00·10⁻⁴ | 0,16 | 1,46·10⁻³ | 0,9978 | 2,01·10⁻³ | 1,76·10⁻¹⁶ | 2,96 |
| Euler implícito | 800 | 2,50·10⁻⁴ | 0,08 | 7,29·10⁻⁴ | 0,9989 | 1,37·10⁻³ | 1,67·10⁻¹⁶ | 5,24 |
| Euler explícito | 100 | 2,00·10⁻³ | 0,64 | inestable | — | — | — | — |
| Euler explícito | 200 | 1,00·10⁻³ | 0,32 | 2,93·10⁻³ | — | 2,66·10⁻³ | — | 1,04 |
| Euler explícito | 400 | 5,00·10⁻⁴ | 0,16 | 1,46·10⁻³ | 1,002 | 1,34·10⁻³ | — | 2,15 |
| Euler explícito | 800 | 2,50·10⁻⁴ | 0,08 | 7,30·10⁻⁴ | 1,001 | 8,65·10⁻⁴ | — | 4,38 |

<!-- /tabla:convergencia_temporal -->

![Convergencia](../../figures/actividad2/convergencia_coste.png)

*Figura 5. Convergencia espacial, convergencia temporal y error total frente a tiempo de cálculo.*

El orden temporal es 1 en los dos métodos, como predice $R(z)-e^z\approx\mp z^2/2$ acumulado en $N$ pasos. Los errores temporales de EE y EI son casi iguales en tamaño y opuestos en signo. Por eso el error total de EI es mayor que su error temporal (retrasa la onda, igual que $D_1$) y el de EE es menor (la adelanta y compensa en parte). El total de EE con $N=800$ queda incluso por debajo del error espacial: es una cancelación, no una mayor precisión.

### 4.3. Residuo algebraico

Para hacer visible la tercera contribución, se repite EI con $N=400$ sustituyendo la LU por el solver de Jacobi de MiniPDE con distintas tolerancias.

*Tabla 6. Efecto del residuo algebraico (EI, $M=80$, $N=400$).*

<!-- tabla:residuo_algebraico -->

| Solver lineal | Residuo rel. máx. | Iter./paso | Error algebraico ∞ | Error frente a exp(TA)U(0) |
|---|---:|---:|---:|---:|
| Jacobi, tol = 1·10⁻³ | 7,95·10⁻⁴ | 1,00 | 0,224 | 0,225 |
| Jacobi, tol = 1·10⁻⁴ | 4,64·10⁻⁵ | 3,00 | 0,0125 | 0,0130 |
| Jacobi, tol = 1·10⁻⁶ | 6,56·10⁻⁷ | 6,00 | 1,76·10⁻⁴ | 1,51·10⁻³ |
| Jacobi, tol = 1·10⁻⁸ | 9,26·10⁻⁹ | 9,00 | 2,49·10⁻⁶ | 1,46·10⁻³ |
| Jacobi, tol = 1·10⁻¹⁰ | 3,16·10⁻¹¹ | 13,0 | 8,49·10⁻⁹ | 1,46·10⁻³ |
| LU dispersa | 1,76·10⁻¹⁶ | — | referencia | 1,46·10⁻³ |

<!-- /tabla:residuo_algebraico -->

Cada paso añade un error del tamaño del residuo que los siguientes no amplifican, porque EI es estable. El total está acotado por $N\cdot\mathrm{tol}$, en norma 2 y relativo a $\lVert U(0)\rVert$. Con una tolerancia de $10^{-4}$, que parece razonable, el error algebraico (0,013) es casi diez veces el temporal; con $10^{-8}$ ya es despreciable. Con LU, el residuo es de $10^{-16}$.

## 5. Conclusiones

1. **Por qué explota.** Basta un autovalor con $|R(\Delta t\lambda_k)|>1$. El redondeo excita todos los modos, así que el peor acaba dominando aunque no esté en la CI. Subir el orden no lo arregla: Heun tiene el mismo límite real que EE, y RK4 también explota con $z=-2{,}857$.
2. **Tres errores distintos.** El *espacial* ($8{,}8\cdot10^{-4}$ con $M=80$) es $O(h^2)$ y solo baja al refinar la malla. El *temporal* ($7{,}3\cdot10^{-4}$ con EI y $N=800$) es $O(\Delta t)$ y solo baja al reducir el paso. El *algebraico* es del orden de $N$ por el residuo: despreciable con LU, dominante con un solver iterativo de tolerancia laxa.
3. **Compromiso entre error y coste.** Con $M=80$, los errores espacial y temporal de EI se igualan en $N\approx660$. Más allá domina el espacial: duplicar $N$ duplica el tiempo y reduce el error total cada vez menos. Dentro de su zona estable, EE es más barato que EI para el mismo error. EI compensa si se aceptan pasos mayores que $h^2/(2\nu)$, es decir, con mallas finas y tolerancias altas.
4. **Limitación y mejora.** La estabilidad incondicional de EI no se aprovecha del todo: al ser de orden 1, igualar su error al espacial exige $\Delta t\propto h^2$, la misma escala que impone la estabilidad de EE. El siguiente paso sería un método implícito de orden 2, como Crank–Nicolson. El estudio se limita a coeficientes constantes y contorno periódico, donde von Neumann es exacto.

## 6. Reproducción, autoría, uso de IA y referencias

**Reproducción** (Python ≥ 3.10): `python -m pip install -e ".[dev]"`, `python -m pytest -q` y `python examples/activity2_stability.py`. El último comando regenera las figuras, las tablas y `results.csv`. Los errores son deterministas. Los tiempos dependen del equipo (Windows 11, Python 3.12, NumPy 2.5, SciPy 1.18), y los valores que nacen del redondeo (el error de ~800) pueden variar entre máquinas.

**Autoría y uso de IA.** Entrega individual de Santiago Sepúlveda-Otero. Se utilizó Claude (Opus 5.6, a través de Claude Code) para implementar los módulos, las pruebas y el script, para desarrollar las deducciones y para redactar el borrador de este informe. Las comprobaciones automáticas realizadas son las pruebas de `tests/` y el contraste de las fórmulas con los resultados numéricos. El detalle está en `docs/declaracion_ia_actividad2.md`. **[Pendiente: validación personal del autor.]**

**Referencias.** [1] E. Hairer y G. Wanner, *Solving Ordinary Differential Equations II*, 2.ª ed., Springer, 1996. [2] A. C. Hindmarsh, P. M. Gresho y D. F. Griffiths, «The stability of explicit Euler time-integration for certain finite difference approximations of the multi-dimensional advection–diffusion equation», *Int. J. Numer. Methods Fluids* 4(9), 1984, doi:10.1002/fld.1650040905. [3] R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*, SIAM, 2007. [4] A. H. Al-Mohy y N. J. Higham, «A new scaling and squaring algorithm for the matrix exponential», *SIAM J. Matrix Anal. Appl.* 31(3), 970–989, 2009, doi:10.1137/09074721X.
