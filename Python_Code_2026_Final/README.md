# Código final CSE–Qiwen 2026

Esta carpeta reúne las versiones finales y reproducibles del flujo CSE–Qiwen. El directorio original `Python_Code_2026_New` permanece intacto.

**Estado metodológico (2 de diciembre de 2026):** los notebooks históricos con `regime_reference='nature'` usan el signo del estado verdadero para escoger una trayectoria segura y no representan una política sin acceso a esa información. `member0` y `ensemble_consensus` son comparaciones históricas. El notebook 19 introdujo el piloto `sign_invariant`; el notebook 23 ya completa la malla z-only de 40 eventos por casilla, y el notebook 24 compara control en `x`, `y` y `z` en los 21 eventos con análisis inicial en el lóbulo espejo. Para esta comparación, con `T=4T₀`, `D=0.05` y 1000 ciclos, los éxitos son **0/21, 0/21 y 16/21**, respectivamente; una ejecución en `z` termina por divergencia numérica. Estos resultados corresponden a este conjunto de eventos y parámetros. Véanse [el protocolo y los resultados actuales](Z_ONLY_OBSERVATION_VARIABLE_CONTROL.md).

Todos los datos, tablas y gráficos científicos se escriben dentro de `outputs/`, separados por etapa y experimento. Algunos notebooks conservan además salidas incrustadas como registro de una ejecución validada.

## Orden de ejecución desde cero

Ejecutar Jupyter desde esta carpeta y correr:

1. `1_gen_nature_run.ipynb`
2. `2_gen_obs.ipynb`
3. `3_ana_ini.ipynb`
4. Opcional, para el exponente de Lyapunov de referencia: `4_CLE_NATURE.ipynb`
5. `5_run_osse.ipynb`
6. Uno de los experimentos individuales finales:
   - `6_run_cse_qiwen_xyz_control_nature_qiwenevents.ipynb`
   - `6_run_cse_qiwen_z_control_nature_qiwenevents.ipynb`
7. Para las 40 realizaciones y las rejillas T×D:
   - `7_run_cse_qiwen_xyz_control_nature_qiwenevents_batch.ipynb`
   - `7_run_cse_qiwen_z_control_nature_qiwenevents_batch.ipynb`
8. Después de ejecutar el correspondiente evento individual y exportar su TARGET:
   - `8_cse_qiwen_xyz_target.ipynb`
   - `8_cse_qiwen_z_target.ipynb`
9. Para calcular el exponente de Lyapunov controlado:
   - `9_CLE_xyz_TARGET.ipynb`
10. Para investigar el mecanismo del control aplicado solo en `z`, ejecutar en este orden:
    - `11_cse_qiwen_z_only_ensemble_counterfactuals.ipynb`
    - `10_cse_qiwen_z_only_control_mechanism.ipynb`
11. Para el experimento de información con observaciones solo de `z` y control solo en `z`, ejecutar:
    - `12_gen_obs_z_only.ipynb`
    - `13_ana_ini_z_only_obs.ipynb`
    - `14_run_osse_z_only_obs.ipynb`
    - `15_run_cse_qiwen_z_control_z_obs_nature_qiwenevents.ipynb`
12. Para probar la definición del régimen propuesta por Takemasa con observación y control completos:
    - `17_run_cse_qiwen_xyz_control_ensemble_consensus_qiwenevents.ipynb`
13. Para combinar observación solo de `z`, control solo en `z` y referencia de régimen por consenso:
    - ejecutar primero los notebooks 12–14;
    - ejecutar después `18_run_cse_qiwen_z_control_z_obs_ensemble_consensus_qiwenevents.ipynb`.
14. Para el piloto actual sin referencia de lóbulo:
    - ejecutar los notebooks 12 y 13;
    - ejecutar `14_run_osse_z_only_obs_extended_1012.ipynb`, que guarda **1012 ciclos** en `outputs/04_osse/z_only_obs_extended_1012/` sin sobrescribir el OSSE z-only anterior;
    - ejecutar `19_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents.ipynb`. Las figuras retrospectivas se obtienen de las intervenciones ya guardadas; no requieren repetir el CSE.

15. Para la referencia de 40 eventos con observaciones y control solo de `z`:
    - ejecutar los notebooks 1, 12 y 13;
    - ejecutar `14_run_osse_z_only_obs_qiwen40_4T0.ipynb` y después `14_run_osse_z_only_obs_qiwen40_grid.ipynb`;
    - ejecutar `23_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents_batch.ipynb`.
16. Para comparar la variable de intervención con análisis inicial en el lóbulo espejo:
    - usar los mismos datos z-only y ejecutar `24_run_cse_qiwen_z_obs_xyz_control_mirror_test.ipynb`;
    - el notebook selecciona 21 de los primeros 40 eventos y ejecuta tres controles por evento;
    - las celdas gráficas verifican la posición inicial del análisis y comparan las trayectorias verdaderas controladas con la naturaleza libre.

La numeración 10/11 se conserva por motivos históricos, pero el notebook 11 debe ejecutarse primero cuando se quiera reproducir de principio a fin la sección contrafactual del notebook 10. El notebook 11 genera el archivo de diagnósticos que utilizan las Figuras 5 y 6 del notebook 10; las Figuras 1–4 y 7–10 parten directamente del resultado individual z-only.

Los notebooks 12–15 forman una rama experimental aislada y no sobrescriben las observaciones, la inicialización DA, el OSSE ni los resultados CSE ya validados. La referencia batch z-only posterior utiliza la política `sign_invariant` en el notebook 23; no constituye un batch de la política histórica `nature` del notebook 15.

El OSSE completo recorre prácticamente toda la nature run y puede generar varios GB. Tanto el OSSE como las rejillas T×D guardan checkpoints y resultados reanudables.

## Versiones CSE conservadas

| Notebook | Control | Referencia de régimen | Comparación |
|---|---|---|---|
| `6_run_cse_qiwen_xyz_control_nature_qiwenevents.ipynb` | `x, y, z` | `nature` | Evento individual y diagnósticos 2D/3D |
| `6_run_cse_qiwen_z_control_nature_qiwenevents.ipynb` | solo `z` | `nature` | Evento individual y diagnósticos 2D/3D |
| `7_run_cse_qiwen_xyz_control_nature_qiwenevents_batch.ipynb` | `x, y, z` | `nature` | 40 eventos y Figura 3(a), rejilla T×D |
| `7_run_cse_qiwen_z_control_nature_qiwenevents_batch.ipynb` | solo `z` | `nature` | 40 eventos y Figura 3(g), rejilla T×D |
| `8_cse_qiwen_xyz_target.ipynb` | TARGET `x, y, z` | Intervenciones discretas prescritas | Validación y diagnóstico visual de entradas |
| `8_cse_qiwen_z_target.ipynb` | TARGET con control solo en `z` | Intervenciones discretas prescritas | Validación, comprobación z-only y diagnóstico visual |
| `9_CLE_xyz_TARGET.ipynb` | TARGET `x, y, z` | Intervenciones discretas prescritas | LLE controlado con y sin renormalización |
| `10_cse_qiwen_z_only_control_mechanism.ipynb` | solo `z` | Nature run libre y controlada + diagnósticos contrafactuales | Mecanismo `z → y → x`, transición evitada y Figuras 1–10 |
| `11_cse_qiwen_z_only_ensemble_counterfactuals.ipynb` | solo `z` | Ciclos seleccionados por el ensemble CSE | Ramas sin control, CSE y signo opuesto; guarda diagnósticos reutilizables |
| `15_run_cse_qiwen_z_control_z_obs_nature_qiwenevents.ipynb` | solo `z` | OSSE y análisis con observaciones solo de `z` | Evento individual para probar directamente el papel de la información observada |
| `17_run_cse_qiwen_xyz_control_ensemble_consensus_qiwenevents.ipynb` | `x, y, z` | consenso unánime del ensemble de análisis | Prueba aislada de la referencia de régimen propuesta por Takemasa |
| `18_run_cse_qiwen_z_control_z_obs_ensemble_consensus_qiwenevents.ipynb` | solo `z` | observación `z` y consenso unánime del ensemble | Piloto end-to-end con historia OSSE z-only, control z-only y parada ante ambigüedad |
| `19_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents.ipynb` | solo `z` | búsqueda segura independiente del signo del lóbulo | Piloto z-only con ensembles ambiguos permitidos y diagnósticos de fase de las intervenciones |
| `23_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents_batch.ipynb` | solo `z` | `sign_invariant`, observaciones solo de `z` | Malla completa: 5 horizontes × 9 amplitudes × 40 eventos |
| `24_run_cse_qiwen_z_obs_xyz_control_mirror_test.ipynb` | `x`, `y` o `z`, por separado | `sign_invariant`, observaciones solo de `z` | 21 eventos con análisis inicial en el lóbulo espejo; 63 ejecuciones y figuras comparativas |

La versión final xyz-control procede del original validado `run_cse_qiwen_xyz_control_github.ipynb`. En las variantes xyz-control y z-control, el experimento individual y el cálculo estadístico se separan en los notebooks 6 y 7. Todos llaman a la misma implementación central de `run_single_cse` en `class_cse_qiwen.py` y comparten las mismas rutas de resultados reanudables para cada experimento.

## Estructura de salidas

```text
outputs/
├── 01_nature_run/
│   ├── data/
│   └── figures/
├── 02_observations/
│   ├── data/
│   ├── figures/
│   └── z_only_obs/
│       ├── data/
│       └── figures/
├── 03_analysis_initialization/
│   ├── data/
│   ├── figures/
│   └── z_only_obs/
│       ├── data/
│       └── figures/
├── 04_osse/
│   ├── data/
│   ├── results/
│   ├── figures/
│   └── z_only_obs/
│       ├── data/
│       ├── results/
│       └── figures/
├── 05_cse_qiwen/
│   ├── xyz_control_nature_qiwenevents/
│   │   ├── results/
│   │   └── figures/
│   ├── z_control_nature_qiwenevents/
│       ├── results/
│       ├── diagnostics/
│       └── figures/
│   ├── z_control_z_obs_nature_qiwenevents/
│       ├── results/
│       └── figures/
│   ├── xyz_control_ensemble_consensus_qiwenevents/
│   │   ├── results/
│   │   └── figures/
│   └── z_control_z_obs_ensemble_consensus_qiwenevents/
│       ├── results/
│       └── figures/
└── 06_cle/
    ├── nature/
    │   ├── data/
    │   └── figures/
    └── target/
        ├── xyz_control_nature_qiwenevents/
        │   ├── data/
        │   ├── results/
        │   └── figures/
        └── z_control_nature_qiwenevents/
            ├── data/
            ├── results/
            └── figures/
```

Las rutas se definen en `project_paths.py`. No deben volver a introducirse rutas absolutas personales dentro de los notebooks.

## Entradas y salidas entre etapas

| Etapa | Entrada principal | Salida principal |
|---|---|---|
| Nature run | parámetros Lorenz-63 | `outputs/01_nature_run/data/lorenz63_run.pkl` |
| Observaciones | `lorenz63_run.pkl` | `outputs/02_observations/data/y_obs.pkl` |
| Inicialización DA | nature run + observaciones | `outputs/03_analysis_initialization/data/x_analysis_init.pkl` |
| CLE NATURE | `x_analysis_init.pkl` | cachés en `outputs/06_cle/nature/data/` y figuras en `outputs/06_cle/nature/figures/` |
| OSSE | `x_analysis_init.pkl` | `outputs/04_osse/data/osse_Xa_history.pkl` y `osse_summary.pkl` |
| CSE–Qiwen | análisis inicial + OSSE | resultados y figuras dentro del subdirectorio del experimento |
| Contrafactuales z-only | resultado individual z-only + reproducción exacta de CSE | `outputs/05_cse_qiwen/z_control_nature_qiwenevents/diagnostics/cse_z_only_ensemble_counterfactuals_event_1_D0p05.pkl` |
| Mecanismo z-only | resultado individual z-only + diagnóstico contrafactual anterior | Figuras 1–10 en `outputs/05_cse_qiwen/z_control_nature_qiwenevents/figures/` |
| Observaciones z-only | `y_obs.pkl` validado | `outputs/02_observations/z_only_obs/data/y_obs_z_only.pkl` |
| Inicialización DA z-only | nature run + observaciones z-only | `outputs/03_analysis_initialization/z_only_obs/data/x_analysis_init_z_only_obs.pkl` |
| OSSE z-only | inicialización DA z-only | historias en `outputs/04_osse/z_only_obs/data/` |
| CSE z-observado/z-controlado | análisis e historia OSSE z-only | resultado individual en `outputs/05_cse_qiwen/z_control_z_obs_nature_qiwenevents/` |
| CSE xyz con consenso | OSSE completo + consenso del ensemble | resultado individual en `outputs/05_cse_qiwen/xyz_control_ensemble_consensus_qiwenevents/` |
| CSE z-observado/z-controlado con consenso | OSSE z-only + consenso del ensemble | resultado individual en `outputs/05_cse_qiwen/z_control_z_obs_ensemble_consensus_qiwenevents/` |

## Entorno

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

## Nota sobre CLE/TARGET

`4_CLE_NATURE.ipynb` sí está incluido como referencia libre de Lorenz-63. Calcula el exponente de Lyapunov dominante mediante evolución de perturbaciones, tanto sin renormalización como con renormalización paso a paso. Aunque el título histórico dice “Conditional Lyapunov Exponents”, no calcula el espectro completo ni los vectores covariantes de Lyapunov.

`8_cse_qiwen_xyz_target.ipynb` carga los archivos `cse_target.pkl`, `cse_interventions.pkl` y `cse_summary.pkl` exportados por el experimento individual xyz-control bajo `outputs/06_cle/target/xyz_control_nature_qiwenevents/data/`. Comprueba sus dimensiones y la reconstrucción exacta del mapa controlado, y genera el diagnóstico visual del TARGET y de las intervenciones.

`8_cse_qiwen_z_target.ipynb` realiza las mismas comprobaciones para `outputs/06_cle/target/z_control_nature_qiwenevents/data/` y verifica además que todas las intervenciones directas en `x` e `y` sean exactamente cero.

`9_CLE_xyz_TARGET.ipynb` vuelve a cargar y validar esas entradas mediante `class_cle_target.py`, por lo que puede ejecutarse sin abrir primero el notebook 8. Las intervenciones se reproducen como incrementos discretos del estado después de cada paso RK4 y se aplican por igual a la referencia y a las trayectorias perturbadas. No se introducen como una fuerza continua dentro del RHS.

El resultado es un LLE efectivo bajo la secuencia de intervenciones prescrita. No representa la linealización completa del algoritmo realimentado de selección CSE y asimilación de datos. El notebook conserva un diagnóstico sin renormalización y utiliza la renormalización paso a paso como estimación principal.

## Diagnóstico del mecanismo de control solo en `z`

`11_cse_qiwen_z_only_ensemble_counterfactuals.ipynb` reproduce primero el experimento individual z-only mediante la implementación autoritativa `run_single_cse` de `class_cse_qiwen.py`. La trayectoria controlada, las intervenciones y el historial de ramas deben coincidir con el archivo de referencia antes de aceptar el diagnóstico. A continuación, únicamente en los 690 ciclos que el ensemble original ya había seleccionado para controlar, propaga tres ramas desde el mismo ensemble de análisis:

- sin intervención;
- con el paquete `u_z` elegido por CSE;
- con el mismo paquete y signo opuesto, `-u_z`.

Estas ramas son diagnósticos posteriores a la decisión y nunca retroalimentan el CSE operativo. La trayectoria nature libre futura no se usa para elegir ciclos, signos ni instantes de intervención. El archivo resultante se guarda de forma atómica y se valida mediante `class_cse_counterfactual_diagnostics.py`.

Para el evento 1 con `D=0.05`, la ejecución validada reproduce exactamente la trayectoria libre de los pronósticos y confirma que todas las intervenciones son z-only. Las fracciones medias de miembros que cambian de régimen son 0.804 sin intervención, 0.752 con la acción seleccionada por CSE y 0.836 con el signo opuesto. El margen firmado mínimo mejora frente a la rama sin intervención en el 55.7 % de los ciclos controlados.

`10_cse_qiwen_z_only_control_mechanism.ipynb` integra estos contrafactuales con la comparación entre las nature runs libre y controlada. Sus Figuras 1–4 documentan el resultado y la propagación temprana `u_z → z → y → x`; las Figuras 5–6 muestran los contrafactuales del ensemble; y las Figuras 7–10 sitúan las intervenciones y su respuesta sobre la geometría tridimensional del atractor. En la ejecución validada, la trayectoria libre cruza `x=0` en el paso 306, mientras que la controlada permanece en el régimen positivo.

Las intervenciones se interpretan siempre como incrementos discretos aplicados después del correspondiente paso RK4, no como un forzamiento continuo dentro del lado derecho de las ecuaciones. Las comparaciones con la nature run libre en el notebook 10 son verificaciones retrospectivas del resultado y no forman parte de la política de decisión de CSE.

La lógica de cálculo y visualización está centralizada en `class_cse_control_mechanism.py` y `class_cse_counterfactual_diagnostics.py`. El script `tools/build_counterfactual_notebooks.py` reconstruye el notebook 11 y actualiza la sección de diagnósticos avanzados del notebook 10; la opción `--mechanism-only` actualiza únicamente el notebook 10.

## Experimento de información: observación z-only y control z-only

Los notebooks 12–15 implementan el primer experimento sugerido por Takemasa sin modificar el flujo validado. El notebook 12 extrae exactamente el canal `z` del archivo de observaciones completo, por lo que conserva la misma realización de ruido. El notebook 13 define `H = [[0, 0, 1]]` y `R = [[2]]`. El notebook 14 vuelve a calcular toda la historia OSSE en un directorio separado. El notebook 15 mantiene `CONTROL_INDICES = [2]` y ejecuta el mismo núcleo CSE con la nueva historia de análisis.

`class_cse_observation_experiment.py` actúa como un adaptador no invasivo alrededor de `class_cse_qiwen.run_single_cse`. El núcleo sigue generando las tres componentes ruidosas con la misma secuencia aleatoria que en el experimento original, pero únicamente `z` llega a `compute_analysis`. Se conserva además `regime_reference='nature'`: la rama de fallback conoce el signo actual del `x` controlado, pero nunca el futuro de la trayectoria libre. Por tanto, este primer piloto prueba asimilación z-only manteniendo la información binaria del objetivo identificada por Takemasa. El resultado guarda por separado la observación completa generada y la observación realmente asimilada. `tools/build_z_only_observation_experiment_notebooks.py` reconstruye los cuatro notebooks. El notebook batch 16 queda aplazado hasta validar el piloto individual.

## Experimento de referencia de régimen por consenso del ensemble

`17_run_cse_qiwen_xyz_control_ensemble_consensus_qiwenevents.ipynb` replica el experimento individual xyz-control del notebook 6, pero usa `regime_reference='ensemble_consensus'`. El signo del régimen es positivo o negativo únicamente cuando todos los miembros del ensemble de análisis coinciden en el signo actual de `x`. Si existen signos mixtos o algún miembro está exactamente en `x=0`, el régimen se registra como ambiguo y la realización se detiene sin usar `nature` ni seleccionar un miembro arbitrario. El notebook conserva `candidate_pool='full'` para aislar este único cambio metodológico, guarda un diagnóstico específico del consenso y escribe los resultados en un subdirectorio independiente. `tools/build_xyz_ensemble_consensus_notebook.py` reconstruye el notebook.

## Experimento z-only con referencia de régimen por consenso

`18_run_cse_qiwen_z_control_z_obs_ensemble_consensus_qiwenevents.ipynb` combina la historia OSSE z-only de los notebooks 12–14 con `CONTROL_INDICES=[2]` y `regime_reference='ensemble_consensus'`. El estado físico controlado se inicializa con el truth del propio OSSE en `t0`, mientras que el ensemble inicial se toma de `outputs/04_osse/z_only_obs/data/osse_Xa_history.pkl` en el mismo tiempo absoluto. No se importa un ensemble del experimento de observación completa.

Para el evento 1, `t0=7040` y `osse_start_index=880`. El truth comienza con `x=+10.275`, pero los tres miembros del análisis z-only tienen `x=[-10.862, -11.628, -10.847]`. El ensemble representa por tanto el estado simétrico `(-x,-y,z)` y produce un consenso negativo aunque el sistema físico se encuentre en el lóbulo positivo. La unanimidad del ensemble debe interpretarse como **régimen estimado**, no como garantía de que se haya identificado el régimen físico.

En el primer ciclo, los tres pronósticos del ensemble cruzan `x=0`, de modo que el código entra en `past_safe_control`. Con el signo de consenso negativo, la primera trayectoria alineada segura se encuentra 27 ciclos DA atrás en la historia OSSE z-only. El primer paquete contiene siete incrementos discretos en `z`, todos de magnitud `-0.05`. La ejecución guardada completa los 1.000 ciclos y mantiene el truth en el lóbulo positivo, pero no debe interpretarse como identificación correcta del signo: la simetría de Lorenz deja `z` invariante y puede producir acciones z-only útiles desde la representación reflejada.

Este notebook es un experimento **end-to-end z-only**. No constituye todavía una comparación en la que únicamente cambie el operador de observación durante el periodo controlado, porque el ensemble inicial y el archivo histórico de `past_safe_control` también proceden del OSSE z-only. Una comparación causal con observación x-only deberá fijar explícitamente un ensemble inicial y un archivo histórico comunes, o documentar por separado la diferencia de spin-up.

### Separación entre controlador y evaluador

Con `ensemble_consensus`, la activación del control, la clasificación de miembros, la selección de trayectorias seguras y la construcción de `u_z` se basan en el ensemble y en historias de análisis z-only. Solo `z` llega a `compute_analysis`. El truth sigue siendo necesario en el OSSE para representar el sistema físico, aplicar las intervenciones, generar observaciones sintéticas y calcular métricas retrospectivas.

La implementación conserva, no obstante, una parada anticipada cuando la trayectoria física controlada ya ha cambiado de régimen (`failure_reason='controlled_state_changed_regime'`). Esta comprobación usa el truth y modifica la duración de la ejecución, aunque no determina el valor de ninguna intervención. Hasta decidir con Takemasa si esta parada se considera únicamente lógica del evaluador, no debe afirmarse que el programa completo está totalmente libre de consultas al truth. La selección de eventos mediante cruces de la nature run, el RMSE, la clasificación retrospectiva de falsas alarmas y el pronóstico libre oculto se consideran diagnósticos offline y no entradas de la política de control.

`tools/build_z_obs_ensemble_consensus_notebook.py` reconstruye el notebook 18. Las figuras y resultados se escriben exclusivamente bajo `outputs/05_cse_qiwen/z_control_z_obs_ensemble_consensus_qiwenevents/`.

## Piloto actual: búsqueda segura invariante y diagnóstico de fase

`19_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents.ipynb` asimila únicamente `z` y aplica únicamente `u_z`. En `past_safe_control`, una trayectoria histórica es segura si su `x` permanece estrictamente en **cualquiera** de los dos lados de cero durante la ventana alineada. No se consulta el signo de `x` verdadero, no se elige el signo de un miembro arbitrario y un ensemble con signos mixtos no detiene la ejecución. Las otras dos ramas (`free` y `current_safe_control`) conservan la clasificación por cruces pronosticados. La selección del evento mediante la nature run y los estados verdaderos de los gráficos son diagnósticos retrospectivos, no información entregada a la política de control.

El OSSE z-only ampliado se publica como notebook separado (`14_run_osse_z_only_obs_extended_1012.ipynb`) para no cambiar el notebook 14 original del que depende el experimento 18. Sus 1012 ciclos incluyen el análisis en `t0=8088` que requiere el evento con inicio negativo del notebook 19. El experimento permite `INITIAL_NATURE_LOBE='positive'`, `'negative'` o `'any'`; esa opción selecciona la ventana de evaluación, no cambia el objetivo del controlador. Los resultados y figuras se separan en subdirectorios `initial_nature_positive` e `initial_nature_negative`. **La métrica `success` de este piloto significa que el estado controlado conserva el signo inicial de `x`**, no que una trayectoria inicialmente negativa se haya trasladado al lóbulo positivo.

`cse_intervention_state_plot.py` reconstruye el estado controlado inmediatamente anterior a cada empuje restando la perturbación registrada al estado posterior guardado. La tabla de esos eventos alimenta dos figuras independientes: *Sign of $u_z$ versus the pre-intervention state* y *Sign of $u_z$ versus pre-intervention $\dot x$*. La segunda, de **dos paneles**, usa $\dot x=10(y_{\rm before}-x_{\rm before})$: muestra los puntos en el plano $x$–$y$ separados por $y=x$ y las proporciones de empujes positivos/negativos para $\dot x>0$ y $\dot x<0$. El recuento completo, incluidos los casos $\dot x=0$, también se imprime en la salida de la celda.

Como instantánea verificable del evento positivo 0, con `D=0.05`, la ejecución completó 1000 ciclos y registró 4123 empujes. Cuando $\dot x>0$, 1903/2269 empujes (83.9 %) fueron positivos; cuando $\dot x<0$, 1327/1854 (71.6 %) fueron negativos. Los signos de $u_z$ y $\dot x$ coincidieron en 3230/4123 (78.3 %) intervenciones. No hubo casos con $\dot x=0$. Se incluyen la figura de dos paneles (`docs/figures/uz_sign_vs_dxdt_phase_diagnostic_positive_event_0_D0p05.png`) y su tabla de eventos (`docs/data/pre_intervention_pushes_positive_event_0_D0p05.csv`) para revisar ese resultado sin repetir la simulación. Es una asociación descriptiva de **un evento**, no una prueba causal ni una tasa de éxito de 40 eventos.

`21_analyze_uz_phase_lead_sign_invariant.ipynb` contrasta la regla invariante $\operatorname{sign}(u_z)\approx\operatorname{sign}(x\dot x)$ con los tres eventos que ya tienen tablas de intervenciones guardadas. `cse_phase_lead_diagnostic.py` integra únicamente pronósticos cortos **sin empujes** desde cada estado verdadero preintervención; no repite el OSSE, DA ni CSE. Para adelantos de 0 a 8 pasos, la concordancia global es máxima en el paso 0 en los eventos positivo 0 (78.34 %) y negativo 0 (80.03 %); el evento positivo 1 tiene un máximo pequeño en el paso 2 (77.03 % frente a 76.57 % en el paso 0). La rama `current_safe_control` presenta mejoras exploratorias de 1.2–2.8 puntos porcentuales a adelantos de 3–5 pasos, mientras `past_safe_control` alcanza su máximo en el paso 0 en los tres eventos. Estos máximos escogidos dentro de cada evento no son validación fuera de muestra. La figura comparativa (`outputs/05_cse_qiwen/z_control_z_obs_sign_invariant_qiwenevents/figures/uz_sign_vs_unforced_future_phase_D0p05_three_events.png`) se regenera desde el notebook 21.

## Referencia de 40 eventos: observación z-only y control z-only

Los notebooks `14_run_osse_z_only_obs_qiwen40_4T0.ipynb` y
`23_run_cse_qiwen_z_control_z_obs_sign_invariant_qiwenevents_batch.ipynb`
preparan la referencia sin cambiar el controlador de Qiwen adaptado a la
búsqueda segura `sign_invariant`. El primero guarda un OSSE independiente de
12 578 ciclos en `outputs/04_osse/z_only_obs_qiwen40_4T0/`; el segundo usa
los eventos originales 0–39, sin filtrar por lóbulo, y guarda un pickle por
evento en `outputs/05_cse_qiwen/z_control_z_obs_sign_invariant_qiwen40_batch/`.
Solo se asimila y controla `z`. No se usan resultados del notebook 7, que
asimila `x,y,z`, ni la regla `same_lobe_pair`, reservada para la corrección
de las intervenciones en `x,y,z`.

El nuevo OSSE reproduce exactamente los primeros 1000 análisis del OSSE
z-only original. El archivo separado de 1012 ciclos ya difería de aquel
original en aproximadamente `1.8e-15` en el primer ciclo; su divergencia
posterior no se usa como referencia de igualdad bit a bit. Ambos controladores
de la futura comparación —referencia por ensemble y regla invariante— deberán
usar **este mismo OSSE de 12 578 ciclos**, las mismas 40 ventanas y las mismas
semillas `1000 + event_index`. La definición actual de éxito es conservar el
lóbulo inicial del estado controlado. Véase
el protocolo y las verificaciones (`docs/z_obs_z_control_qiwen40_baseline.md`).

El notebook 23 añade ahora una malla `T`–`D` y una tabla al estilo de la
figura 3(g), reutilizando la estructura y el diseño del batch 7. Para los
horizontes cortos, el notebook `14_run_osse_z_only_obs_qiwen40_grid.ipynb`
continúa el OSSE z-only anterior **23 ciclos**, hasta 12 601, sin alterar
los 12 578 ensembles ya guardados. La malla compara la referencia Qiwen
(`xyz` observado, `z` controlado) con el nuevo experimento (`z` observado y
controlado), etiqueta las casillas incompletas y conserva cada evento por
separado para reanudar. La malla está completa: las 45 casillas contienen 40 eventos, para un total de
1800 ejecuciones CSE. En `T=4T₀`, las tasas de éxito z-only son 24/40
para `D=0.05`, 35/40 para `D=0.1` y 31/40 para `D=0.2`. La comparación
con Qiwen también cambia la información observada y la política de control;
no aísla únicamente el efecto de reducir las observaciones.
Los batches z-only registran una divergencia numérica como fracaso del
evento y conservan el ciclo y motivo del paro; así pueden reanudarse sin
eliminar los eventos ya terminados.

## Control por variable con análisis inicial en el lóbulo espejo

El notebook 24, titulado **Variable-specific control with z-only observations**,
reutiliza `class_cse_qiwen.py` y el adaptador de observaciones sin modificar la
política. Solo varía `control_indices`: `[0]`, `[1]` o `[2]`. Se mantienen los
análisis y la naturaleza originales, los eventos y las semillas `1000 + event_index`.
Los 21 eventos se seleccionan porque **todos** los miembros del análisis inicial
tienen un signo de `x` opuesto al verdadero; no basta con el signo de la media.
La selección usa la verdad fuera del controlador y no implica que el ensemble
permanezca en el lóbulo espejo durante toda la ejecución.

| Variable controlada | Eventos | Éxitos | Fracasos sin parada numérica | Paradas numéricas |
|---|---:|---:|---:|---:|
| `x` | 21 | 0 | 21 | 0 |
| `y` | 21 | 0 | 21 | 0 |
| `z` | 21 | 16 (76,2 %) | 4 | 1 |

Éxito exige completar los 1000 ciclos y conservar el signo inicial de `x` en
cada paso del estado verdadero controlado, incluido el intervalo final. En el
evento 0, las tres trayectorias verdaderas comienzan con `x > 0`, mientras el
análisis comienza con `x < 0`. El control en `z` mantiene el lóbulo verdadero
inicial; los controles en `x` e `y` lo pierden. El notebook incluye las figuras
de verificación del lóbulo espejo, resumen de éxitos y trayectorias comparadas.
Los resultados completos, la reproducción y las limitaciones se describen en
[la documentación del experimento](Z_ONLY_OBSERVATION_VARIABLE_CONTROL.md).
Los datos y las figuras generadas permanecen en `outputs/` y no se suben a GitHub.

## Punto de reanudación tras el descanso

Los experimentos de los notebooks 23 y 24 están terminados. El siguiente paso
es el experimento de **control z-only mediante una regla invariante**, solicitado
en el intercambio relativo al mensaje del 29 de octubre. La dirección del
empuje se obtendrá del signo de la **media de los productos por miembro**
`x_f * (y_f - x_f)`, calculados con los pronósticos en cada paso de intervención.
Se conservará el algoritmo de activación del control, dejando que los nuevos
empujes cambien libremente los tiempos posteriores. Hay que informar tanto del
éxito como del número de intervenciones. No es el experimento del lóbulo espejo
ya terminado, ni requiere repetir la hipótesis de adelanto de fase, que no
quedó apoyada por la prueba anterior.

El protocolo pendiente, las decisiones que faltan y la primera comparación
propuesta están anotados en [la documentación del experimento](Z_ONLY_OBSERVATION_VARIABLE_CONTROL.md#continuation-point-forecast-based-invariant-z-control-rule).
Este experimento de regla aún no se ha implementado ni ejecutado.

## Procedencia

La selección se hizo a partir de `Python_Code_2026_New`. Los notebooks CSE corresponden a las variantes marcadas como sólidas en `docs/CSE_QIWEN_VERSIONES_SOLIDAS.md`. El script `tools/build_final_workspace.py` documenta y reproduce la copia y adaptación.
