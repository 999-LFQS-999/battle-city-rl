# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Especialista Agresivo — Modelo, Recompensas y Métricas de Rendimiento

Este documento describe en profundidad el diseño, arquitectura, sistema de recompensas y evaluación de rendimiento del **Especialista Agresivo**. Este agente tiene como único fin la búsqueda y destrucción sistemática de los tanques enemigos, ignorando cualquier amenaza directa sobre el águila (base).

---

## 1. Espacio de Observaciones (44 Dimensiones)

El especialista agresivo percibe el entorno a través de un vector de características normalizadas de 44 elementos, el cual se compone de la siguiente forma:

| Índice | Rango | Descripción |
| :--- | :--- | :--- |
| `[0-1]` | `[-1.0, 1.0]` | Posición normalizada $(X, Y)$ del tanque del jugador |
| `[2]` | `[-1.0, 1.0]` | Dirección del jugador (normalizada: Norte, Este, Sur, Oeste) |
| `[3-14]` | `[-1.0, 1.0]` | Posición $(X, Y)$ y dirección de hasta 4 enemigos en pantalla (3 valores c/u) |
| `[15-23]` | `[-1.0, 1.0]` | Posición $(X, Y)$ y dirección de hasta 3 balas en pantalla (3 valores c/u) |
| `[24]` | `[-1.0, 1.0]` | Distancia Manhattan normalizada al enemigo más cercano |
| `[25]` | `[-1.0, 1.0]` | Indicador binario de enemigo alineado en la línea de fuego (`1.0` o `-1.0`) |
| `[26]` | `[-1.0, 1.0]` | Vidas restantes del jugador |
| `[27]` | `[-1.0, 1.0]` | Nivel de poder del tanque del jugador |
| `[28-35]` | `[0.0, 1.0]` | Terreno adyacente (8 celdas vecinas: `1.0` si es intransitable, `0.0` si es libre) |
| `[36-37]` | `[-1.0, 1.0]` | Distancia y dirección angular normalizada al águila de la base |
| `[38-41]` | `[-1.0, 1.0]` | Dirección vectorial normalizada y signos $(dx, dy)$ hacia el enemigo más cercano |
| `[42-43]` | `[-1.0, 1.0]` | Distancia y estado activo de la bala enemiga más cercana |

---

## 2. Sistema de Recompensas (Reward Shaping)

El sistema de recompensa del agente agresivo (`modo_reward="agresivo"`) está altamente sintonizado para fomentar el combate activo e ignorar la base. Se calcula en cada frame mediante la función `_calcular_reward_shaping`:

```mermaid
graph TD
    Accion[Acción del Agente] --> R_Kill[1. Kills de Enemigos]
    Accion --> R_Pot[2. Potencial de Acercamiento]
    Accion --> R_Shoot[3. Control de Disparo]
    Accion --> R_Death[4. Penalización de Muerte]
    Accion --> R_Stuck[5. Penalización por Atascamiento]

    R_Kill -->|Puntuación Sube| R1[+10.0 + Puntos / 50.0]
    R_Pot -->|Fórmula Manhattan| R2[0.99 * phi_act - phi_ant]
    R_Shoot -->|Enemigo Alineado| R3_1[+1.5]
    R_Shoot -->|Enemigo muy Cerca < 3 celdas| R3_2[+0.3]
    R_Shoot -->|Disparar Quieto s/Objetivo| R3_3[-0.3]
    R_Shoot -->|Sin Enemigos en Mapa| R3_4[-0.2]
    R_Death -->|Vidas Disminuyen| R4[-2.0]
    R_Stuck -->|Mismo Sitio > 15 frames| R5_1[-0.15]
    R_Stuck -->|Mismo Sitio > 45 frames| R5_2[-0.40]
    R_Stuck -->|Movimiento Efectivo| R5_3[+0.03]
```

### Detalle de las Funciones Matemáticas

1. **Recompensa de Potencial de Distancia**:
   $$R_{\text{dist}} = 0.99 \times \phi(\text{Estado}_{\text{actual}}) - \phi(\text{Estado}_{\text{anterior}})$$
   Donde $\phi(s) = -\frac{\text{Distancia Manhattan al enemigo más cercano}}{\text{Dimensiones máximas del mapa}}$. Esto garantiza una recompensa densa que guía al agente en la navegación.
   
2. **Recompensa por Eliminación**:
   La recompensa escala según el tipo de tanque destruido:
   *   *Básico* ($100$ pts): $+12.0$
   *   *Rápido* ($200$ pts): $+14.0$
   *   *Poderoso* ($300$ pts): $+16.0$
   *   *Armadura* ($400$ pts): $+18.0$

---

## 3. Configuración del Entrenamiento (Hyperparameters)

El modelo agresivo se entrena utilizando la arquitectura MLP del PPO en el script [especialista_agresivo.py](file:///d:/Projects/BattleCityRL/training/especialista_agresivo.py):

*   **Política**: `MlpPolicy`
*   **Arquitectura de Red**: `net_arch=[256, 256]` (Capas densas independientes para el actor y el crítico)
*   **Tasa de Aprendizaje (Learning Rate)**: Decaimiento lineal desde `3e-4` a `1e-5` a lo largo de un millón de pasos:
    $$\alpha(p) = 3\times 10^{-4} \times (1 - p) + 10^{-5}$$
    Donde $p$ es la fracción del entrenamiento completada.
*   **Parámetros de Optimización**:
    *   `n_steps = 512` (Pasos recolectados por entorno antes de actualizar)
    *   `batch_size = 256` (Tamaño de minibatch para descenso de gradiente)
    *   `n_epochs = 10` (Épocas de optimización por actualización)
    *   `gamma = 0.99` (Factor de descuento)
    *   `gae_lambda = 0.95` (Parámetro de Generalized Advantage Estimator)
    *   `clip_range = 0.2` (Rango de recorte de PPO)
    *   `ent_coef = 0.03` (Coeficiente de entropía para fomentar la exploración de ataque)

---

## 4. Diagnóstico de Rendimiento del Modelo CPU

Durante las evaluaciones de diagnóstico del modelo CPU, el Especialista Agresivo obtuvo las siguientes métricas clave:

> [!NOTE]
> **Métricas de Combate (Agresivo CPU):**
> *   **Precisión de Alineación de Disparo**: $93.7\%$ (Excelente puntería al tener al enemigo enfrente).
> *   **Porcentaje de Colisión contra Muros**: $45.4\%$ (Elevado choque).
> *   **Tasa de Disparos Fallidos / Vacío**: $22.4\%$.
> *   **Destrucción Promedio por Episodio**: $3.8$ tanques enemigos.

### Análisis del Comportamiento
*   **Puntos Fuertes**: Su capacidad de persecución y disparo alineado es sumamente letal. Limpia oleadas rápidamente si los pasillos son rectos.
*   **Debilidades (El porqué de las colisiones)**: El agente sufre del problema de "visión de túnel". Al carecer de una red convolucional (CNN) y procesar solo un vector MLP con las 8 celdas adyacentes, frecuentemente se queda atorado intentando avanzar en diagonal hacia un enemigo a través de una pared indestructible o ladrillos densos.
