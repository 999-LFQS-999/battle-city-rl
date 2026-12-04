# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Especialista Defensivo — Modelo, Recompensas y Métricas de Rendimiento

Este documento detalla el diseño técnico, la lógica de recompensa y las métricas de desempeño del **Especialista Defensivo**, el cual tiene el rol crucial de proteger el águila (base principal) y actuar como guardián estratégico del cuadrante inferior del mapa.

---

## 1. Espacio de Observaciones (44 Dimensiones)

El especialista defensivo comparte el mismo tamaño de vector de entrada (44 elementos) que el agresivo, pero el contenido de los sensores de distancia y alineación cambia para reflejar su rol defensivo:

*   **Sensores de Base y Águila**: Priorizan la distancia Manhattan del jugador al águila y la distancia de los enemigos al águila.
*   **Sensores de Balas**: Identifican la trayectoria y cercanía de proyectiles hostiles que se dirigen hacia la base o hacia el propio tanque.

---

## 2. Sistema de Recompensas (Reward Shaping)

El sistema de recompensa del agente defensivo (`modo_reward="defensivo"`) está diseñado bajo el concepto de **defensa de zona** y **evitación del daño**. Su función matemática `_calcular_reward_shaping` se divide en:

```mermaid
graph TD
    Accion[Acción del Agente] --> R_Surv[1. Recompensa por Sobrevivir]
    Accion --> R_Kill[2. Kills cerca de la Base]
    Accion --> R_Pos[3. Posicionamiento Estratégico]
    Accion --> R_Dodge[4. Esquivar Balas]
    Accion --> R_Death[5. Castigo por Muerte]
    Accion --> R_Stuck[6. Penalización por Atascamiento]

    R_Surv --> R1[+0.005 por frame]
    R_Kill --> R2[+8.0 base por destruir enemigo]
    R_Pos -->|Amenazas activas en zona inferior| R3_1[+0.10 * peligro si hace de escudo]
    R_Pos -->|Cerca del enemigo amenazante| R3_2[+0.15 * peligro]
    R_Pos -->|Amenaza activa y agente lejos de base| R3_3[-0.10 por frame]
    R_Dodge -->|Bala enemiga a < 2 celdas| R4[-0.30 por frame]
    R_Death -->|Vidas Disminuyen| R5[-5.00]
    R_Stuck -->|Estático > 45 frames| R6_1[-0.08]
    R_Stuck -->|En movimiento libre| R6_2[+0.01]
```

### Justificación de las Fórmulas Clave

1. **Escudo Protector (Posición entre Enemigo y Águila)**:
   Si un enemigo se encuentra a una distancia menor a 8 celdas de la base ($d_{e, \text{base}} < 8 \times \text{TAM\_CELDA}$), se define el peligro como:
   $$\text{Peligro} = 1.0 - \frac{d_{e, \text{base}}}{8 \times \text{TAM\_CELDA}}$$
   Si el jugador está posicionado más cerca de la base que el enemigo ($d_{j, \text{base}} < d_{e, \text{base}}$), recibe:
   $$R_{\text{escudo}} = +0.10 \times \text{Peligro}$$
   Esto incentiva al agente a colocarse físicamente en la línea de paso del enemigo, bloqueando sus proyectiles e interceptándolo.

2. **Esquivar Balas**:
   Para cada bala enemiga activa en un radio de 2 celdas del jugador:
   $$R_{\text{esquivar}} = -0.30$$
   Esto obliga a la red a desarrollar una política de movimiento lateral evasivo cuando detecta proyectiles dirigidos hacia él.

---

## 3. Configuración del Entrenamiento (Hyperparameters)

El modelo defensivo comparte la mayoría de los hiperparámetros con el agresivo, con una ligera sintonización para promover un comportamiento estable y conservador:

*   **Política**: `MlpPolicy`
*   **Arquitectura de Red**: `net_arch=[256, 256]`
*   **Tasa de Aprendizaje (Learning Rate)**: Lineal entre `3e-4` y `1e-5` a lo largo de 1M de pasos.
*   **Coeficiente de Entropía (`ent_coef`)**: `0.02` (Menor que el agresivo, que tiene `0.03`).
    *   *Razón*: Una entropía más baja obliga al modelo a explotar rápidamente las zonas seguras y las posiciones de bloqueo aprendidas, evitando movimientos aleatorios erráticos en la base que puedan dejar vulnerable el águila.

---

## 4. Diagnóstico de Rendimiento del Modelo CPU

Durante las evaluaciones de diagnóstico del modelo CPU, el Especialista Defensivo obtuvo las siguientes métricas clave:

> [!NOTE]
> **Métricas de Supervivencia y Control (Defensivo CPU):**
> *   **Tiempo Medio de Supervivencia de la Base**: Un $48\%$ superior al del modelo general y agresivo.
> *   **Porcentaje de Colisión contra Muros**: $22.9\%$ (Significativamente bajo debido a que patrulla áreas abiertas alrededor del águila).
> *   **Tasa de Disparos Fallidos / Vacío**: $14.1\%$ (Dispara de forma conservadora).
> *   **Destrucción Promedio por Episodio**: $1.9$ tanques enemigos.

### Análisis del Comportamiento
*   **Puntos Fuertes**: Excelente patrullaje y posicionamiento estático. Actúa como un escudo de última línea muy confiable, destruyendo eficientemente a los enemigos rápidos que logran filtrarse por los flancos.
*   **Debilidades**: Sufre de pasividad extrema si no hay enemigos en su cuadrante. No avanza a destruir los spawners superiores, permitiendo que se acumulen hasta 4 enemigos simultáneamente, lo cual termina saturando su capacidad defensiva en etapas avanzadas del episodio.
