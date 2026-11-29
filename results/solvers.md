**Tabla 4. Thomas (MiniPDE) frente a scipy.sparse.linalg.spsolve (tiempo total: ensamblaje + resolución)**

| Caso | N | ‖u_T − u_S‖∞/‖u_S‖∞ | Residuo Thomas | Residuo SciPy | κ₂(A) | t Thomas [ms] | t SciPy [ms] |
|---|---|---|---|---|---|---|---|
| Manufacturado | 21 | 1.666e-15 | 1.247e-15 | 2.038e-15 | 492.5463 | 0.2021 | 0.3565 |
| Manufacturado | 41 | 4.441e-15 | 2.108e-15 | 2.218e-15 | 2064.3078 | 0.1907 | 0.3186 |
| Manufacturado | 81 | 3.719e-14 | 3.912e-15 | 3.763e-15 | 8537.2916 | 0.2461 | 0.3417 |
| Manufacturado | 161 | 4.818e-14 | 5.329e-15 | 4.494e-15 | 3.494e+04 | 0.3449 | 0.3607 |
| Anti-hielo | 21 | 4.720e-16 | 9.097e-15 | 9.061e-15 | 4084.9247 | 0.1597 | 0.3305 |
| Anti-hielo | 41 | 3.386e-14 | 1.776e-14 | 1.291e-14 | 1.793e+04 | 0.1975 | 0.3385 |
| Anti-hielo | 81 | 1.048e-14 | 2.052e-14 | 2.702e-14 | 7.388e+04 | 0.2741 | 0.3642 |
| Anti-hielo | 161 | 3.766e-13 | 3.416e-14 | 3.355e-14 | 2.977e+05 | 0.3513 | 0.3720 |
