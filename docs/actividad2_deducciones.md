# Actividad 2 · Deducciones ampliadas

Complemento del [informe](../reports/actividad2/informe.md): los pasos que allí
se resumen y, al final, preguntas de repaso. Cada resultado indica el test que lo comprueba.

## 1. Funciones de estabilidad

### 1.1. RK4, etapa a etapa

Con $f(t,y)=\lambda y$ y $z=\lambda\Delta t$, se multiplica cada pendiente por $\Delta t$:

- $\Delta t\,k_1 = z\,y_n$
- $\Delta t\,k_2 = z\left(y_n+\tfrac12\Delta t\,k_1\right) = \left(z+\tfrac{z^2}{2}\right)y_n$
- $\Delta t\,k_3 = z\left(y_n+\tfrac12\Delta t\,k_2\right) = \left(z+\tfrac{z^2}{2}+\tfrac{z^3}{4}\right)y_n$
- $\Delta t\,k_4 = z\left(y_n+\Delta t\,k_3\right) = \left(z+z^2+\tfrac{z^3}{2}+\tfrac{z^4}{4}\right)y_n$

En $\tfrac16(k_1+2k_2+2k_3+k_4)$ los coeficientes son:

| Potencia | Suma | Resultado |
|---|---|---|
| $z$ | $(1+2+2+1)/6$ | $1$ |
| $z^2$ | $(1+1+1)/6$ | $1/2$ |
| $z^3$ | $(\tfrac12+\tfrac12)/6$ | $1/6$ |
| $z^4$ | $\tfrac14/6$ | $1/24$ |

`test_one_step_multiplies_by_stability_function` compara, para los cuatro
métodos y varios $z$ complejos, un paso del integrador con la $R(z)$ deducida.

### 1.2. Forma de las regiones

Con $z=x+iy$:

- **Euler explícito:** $|1+z|\le1 \iff (x+1)^2+y^2\le1$.
- **Euler implícito:** $\dfrac{1}{|1-z|}\le1 \iff (x-1)^2+y^2\ge1$. Si $x\le0$,
  entonces $(x-1)^2\ge1$ y la condición se cumple siempre: A-estabilidad.
- **Heun en el eje real:** $R=\tfrac12\left[(1+x)^2+1\right]>0$, luego
  $R\le1 \iff |1+x|\le1 \iff -2\le x\le0$. Como $R>0$, cuando Heun explota lo
  hace sin oscilar.
- **Heun en el eje imaginario:** $|R(iy)|^2=(1-\tfrac{y^2}{2})^2+y^2=1+\tfrac{y^4}{4}>1$.
- **RK4 en el eje imaginario:** $|R(iy)|^2=1-\tfrac{y^6}{72}+\tfrac{y^8}{576}$,
  que es $\le1 \iff y^2\le8$.
- **RK4 en el eje real:** la raíz de $1+\tfrac x2+\tfrac{x^2}{6}+\tfrac{x^3}{24}=0$, $x\approx-2{,}7853$.

`test_real_stability_limits`, `test_imaginary_axis`.

### 1.3. El polo de Euler implícito

La ecuación de cada paso es $(1-z)\,y_{n+1}=y_n$. En un sistema, es
$(I-\Delta t\,A)U^{n+1}=U^n$, singular si $\Delta t\,\lambda_k=1$ para algún
autovalor. En difusión o advección-difusión $\mathrm{Re}\,\lambda_k\le0$, así
que $|1-\Delta t\,\lambda_k|\ge1$ y la matriz siempre es invertible.

Cerca del polo el método falla aunque el problema sea sencillo: con
$\lambda>0$ y $z>2$ se tiene $|R|<1$, y la solución numérica **decae** cuando
la exacta **crece**. Es otro ejemplo de estabilidad sin precisión.

`test_implicit_euler_pole`.

### 1.4. Estabilidad, consistencia y convergencia

El error global cumple $e_{n+1}=R(z)\,e_n+\left(R(z)-e^z\right)y(t_n)$.

- El segundo término es el error local, $O(\Delta t^{p+1})$ (consistencia).
- El primero dice cómo se propagan los errores anteriores (estabilidad).

Con $T$ fijo y $\Delta t\to0$ se cumple $|R(z)|^N\le e^{|\lambda|T}$: los errores
locales se acumulan como $N\cdot O(\Delta t^{p+1})=O(\Delta t^p)$. El método
converge con orden $p$ aunque para algún $\Delta t$ grande sea $|R|>1$.

`test_convergence_order`, `test_order_on_a_nonautonomous_nonlinear_problem`.

## 2. Advección-difusión

### 2.1. Autovalores

Sea $v_j=e^{ij\theta}$ con $\theta=2\pi k/M$. Como $v_{j\pm1}=e^{\pm i\theta}v_j$
(también en los extremos, porque $e^{iM\theta}=1$):

$$D_1v=\frac{i\sin\theta}{h}\,v,\qquad D_2v=\frac{2\cos\theta-2}{h^2}\,v=-\frac{4}{h^2}\sin^2\frac\theta2\,v .$$

De $A=-aD_1+\nu D_2$ resulta
$\lambda_k=-\frac{4\nu}{h^2}\sin^2\frac{\theta_k}{2}-i\frac ah\sin\theta_k$.
Multiplicando por $\Delta t$ aparecen $r$ y $C$:
$\Delta t\,\lambda_k=-4r\sin^2\frac{\theta_k}2-iC\sin\theta_k$. Estos puntos
están sobre una elipse de centro $-2r$ y semiejes $2r$ y $C$.

`test_eigenvalues_match_fourier_modes`, `test_amplification_factor_is_r_of_dt_lambda`.

### 2.2. Las dos condiciones son necesarias y suficientes

Con $s=\sin^2(\theta/2)$ y $\sin^2\theta=4s(1-s)$:

$$|G|^2=(1-4rs)^2+4C^2s(1-s)=1-8rs+16r^2s^2+4C^2s-4C^2s^2,$$

$$|G|^2-1=4s\left[(C^2-2r)+(4r^2-C^2)s\right].$$

Una función lineal en $s$ es $\le0$ en $[0,1]$ si y solo si lo es en $s=0$ y en $s=1$:

- $s\to0$ (ondas largas): $C^2\le2r$.
- $s=1$ (modo de malla $\theta=\pi$): $4r^2\le2r$, es decir, $0\le r\le\tfrac12$.

Geométricamente, la primera compara la curvatura de la elipse con la del disco
en el origen, y la segunda impide que la elipse sobrepase $z=-2$.

*Matiz:* en una malla concreta solo existen $\theta_k=2\pi k/M$. El modo
$\theta=\pi$ está si $M$ es par (el caso de la actividad). La condición
$C^2\le2r$ es la necesaria si se exige para toda malla.

`test_stability_conditions_are_necessary_and_sufficient` barre 783 pares $(r,C)$.

### 2.3. Ecuación modificada: difusión numérica

Con $L=-a\partial_x+\nu\partial_{xx}$, Euler explícito resuelve a primer orden
$u_t+\tfrac{\Delta t}{2}u_{tt}=Lu$. Como $u_{tt}\approx L^2u$,

$$u_t=Lu-\frac{\Delta t}{2}\left(a^2u_{xx}-2a\nu\,u_{xxx}+\nu^2u_{xxxx}\right).$$

El término $a^2u_{xx}$ cambia la difusión a $\nu_\mathrm{ef}=\nu-\tfrac{a^2\Delta t}{2}$.
Euler implícito tiene el signo contrario: $\nu+\tfrac{a^2\Delta t}{2}$. Además,

$$\nu_\mathrm{ef}\ge0 \iff \Delta t\le\frac{2\nu}{a^2} \iff C^2\le2r .$$

Sin difusión física ($\nu=0$), Euler explícito con diferencias centradas es
inestable con cualquier $\Delta t$: la elipse degenera en un segmento del eje imaginario.

**Comprobación para $k=1$, $M=40$, $r=0{,}4$.** Sea $\mu=-\alpha-i\omega$, con
$\alpha=\nu(2\pi)^2=1{,}974$ y $\omega=2\pi$. De
$\log(1+\mu\Delta t)/\Delta t\approx\mu-\tfrac{\Delta t}{2}\mu^2$ se obtiene una
amplitud $0{,}674\cdot e^{T\Delta t(\omega^2-\alpha^2)/2}=0{,}687$ y una velocidad
$1+\alpha\Delta t-\theta^2/6=1{,}006$. La Tabla 3 del informe da 0,687 y 1,005.

## 3. Separación de errores

Sea $u(T)$ la solución de la EDP en los nodos, $U(T)=e^{TA}U(0)$ la semidiscreta,
$U^N$ la de Euler implícito con álgebra exacta y $\tilde U^N$ la calculada:

$$\tilde U^N-u(T)=\underbrace{\tilde U^N-U^N}_{\text{algebraico}}+\underbrace{U^N-U(T)}_{\text{temporal}}+\underbrace{U(T)-u(T)}_{\text{espacial}} .$$

Los tres términos pueden compensarse: la norma del total no es la suma de las normas.

- **Espacial.** Para el modo $k=1$, el autovalor se aparta del exacto en
  $\omega\theta^2/6$ (fase) y $\alpha\theta^2/12$ (amortiguación), con
  $\theta=2\pi h$: orden 2. Domina el error de fase.
- **Temporal.** $|R(z)^N-e^{Nz}|\approx\tfrac{T\Delta t}{2}|\mu|^2e^{-\alpha T}$. Con
  $N=800$ se predice $7{,}3\cdot10^{-4}$ y se mide $7{,}29\cdot10^{-4}$.
- **Equilibrio.** El error temporal es $\approx0{,}583/N$. Igualado al espacial con
  $M=80$ ($8{,}81\cdot10^{-4}$), da $N\approx660$.
- **Algebraico.** Si cada paso deja un residuo $\rho^n$, el error cumple
  $\delta^{n+1}=(I-\Delta tA)^{-1}(\delta^n-\rho^n)$. Como $A$ es normal y
  $\mathrm{Re}\,\lambda_k\le0$, $\lVert(I-\Delta tA)^{-1}\rVert_2\le1$ y
  $\lVert\delta^N\rVert_2\le\sum_n\lVert\rho^n\rVert_2\le N\,\mathrm{tol}\,\max_n\lVert\tilde U^n\rVert_2$.

`test_spatial_order_is_two`, `test_implicit_euler_temporal_order_is_one`,
`test_semidiscrete_solution_matches_fourier_diagonalization`.

## 4. Preguntas de repaso

1. **¿Por qué RK4 explota con $\Delta t_\mathrm{nom}=0{,}30$ si es de orden 4?**
   El orden describe $\Delta t\to0$. Con $z=-2{,}857$ se sale de su región
   ($z\ge-2{,}785$) y $|R|=1{,}11$.
2. **¿Por qué $\Delta t_\mathrm{nom}=0{,}30$ se convierte en 0,2857?** $2/0{,}3=6{,}67$;
   se redondea hacia arriba a 7 pasos para llegar exactamente a $T$. Por lo mismo,
   $r_\mathrm{nom}=0{,}60$ pasa a $r=0{,}593$: hay que comprobar los valores efectivos.
3. **¿Por qué la CI suave no explota en $T=0{,}2$ con $r=0{,}593$?** Su modo ($k=1$)
   tiene $|G|<1$. Los modos inestables parten del redondeo y 27 pasos no bastan
   para que se vean: $10^{-16}\cdot1{,}37^{27}\lesssim5\cdot10^{-13}$.
4. **¿Por qué no invertir $I-\Delta tA$?** La inversa es densa: cuesta $O(M^3)$ y
   $O(M^2)$ por paso, y redondea peor. La LU dispersa se hace una vez, y cada
   paso cuesta $O(M)$.
5. **¿Por qué comparar con $e^{TA}U(0)$ y no con la solución exacta?** Porque
   comparte malla con la solución numérica y el error espacial se cancela. Frente a la
   exacta, el orden temporal aparente cae al acercarse al error espacial.
6. **¿Qué pasa con $\nu\to0$?** $C^2\le2r$ obliga a $\Delta t\le2\nu/a^2\to0$. Con
   advección dominante conviene otro esquema (descentrado, o RK4, cuya región
   incluye parte del eje imaginario).
