# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Modelo General de PPO y Estrategia de Curriculum Learning

Este documento describe en detalle el funcionamiento del **Modelo General** del agente en el entorno de Battle City. Explica la estructura de su red neuronal y justifica la adopción de la estrategia de **Curriculum Learning** para resolver el problema de recompensas dispersas (Sparse Rewards).

---

## 1. Estructura de la Red Neuronal (MLP)

El modelo general utiliza un algoritmo PPO (*Proximal Policy Optimization*) con una política de tipo `MlpPolicy` (Perceptrón Multicapa).
*   **Capa de Entrada**: Recibe un vector normalizado de 44 elementos que representa el estado del juego.
*   **Capas Ocultas**: Dos capas densas consecutivas de **256 neuronas** cada una (`net_arch=[256, 256]`). Esta capacidad es ideal para aprender relaciones espaciales vectoriales sencillas sin sobrecargar el cálculo en la CPU/GPU.
*   **Capa de Salida**: Mapea la distribución de probabilidad sobre las **6 acciones discretas** del agente.

---

## 2. La Estrategia de Curriculum Learning

El principal problema al entrenar un agente en un entorno complejo desde cero es la **recompensa dispersa**. Si colocamos al tanque jugador en un laberinto lleno de ladrillos y enemigos que le disparan, la probabilidad de que realice una secuencia aleatoria perfecta de *"moverse, girar, disparar, romper el ladrillo, alinearse y destruir al enemigo"* es extremadamente baja (cercana al 0%). El agente morirá constantemente sin recibir una sola señal de recompensa positiva, lo que impedirá cualquier aprendizaje.

Para solucionar esto, implementamos una estrategia de **Curriculum Learning** en dos fases a través del script [curriculum.py](file:///d:/Projects/BattleCityRL/training/curriculum.py):

```mermaid
graph TD
    subgraph "Fase A: Escuela Primaria (200k pasos)"
        A[Mapa Vacío / Sin Obstáculos] --> B[Recompensa de 'Movimiento' pura]
        B --> C[Aprender a orientarse y avanzar hacia el enemigo]
    end

    subgraph "Fase B: Escuela Secundaria (1M pasos)"
        C -->|Transferencia de Pesos Neurales| D[Mapa Completo Nivel 1]
        D --> E[Recompensa 'Completa' balanceada]
        E --> F[Aprender a disparar, romper ladrillos y defender base]
    end
```

---

## 3. Desglose de las Fases del Currículo

### Fase A: Aprendizaje de Movimiento (200,000 pasos)
*   **El Entorno**: Un mapa completamente vacío (26x26 celdas sin obstáculos de ladrillo o acero), donde solo existe el tanque jugador, el águila en la base, y un enemigo activo.
*   **La Recompensa (`modo_reward="movimiento"`)**:
    *   **Incentivo de Distancia**: Se calcula la distancia Manhattan al enemigo más cercano. El agente recibe una recompensa proporcional a cuánto logró reducir esta distancia en el último frame:
        $$R_{\text{dist}} = 0.99 \times (-\text{Dist}_{\text{actual}}) - (-\text{Dist}_{\text{anterior}})$$
    *   **Penalización por Estática**: Si el agente permanece en la misma coordenada por más de 20 frames, recibe un castigo progresivo (`-0.1` por frame) para obligarlo a explorar.
    *   **Resultado**: Al final de la Fase A, el agente domina la navegación básica y sabe perseguir activamente los objetivos.

### Fase B: El Juego Completo (1,000,000 pasos)
*   **El Entorno**: El mapa real `NIVEL_01` con toda la distribución clásica de ladrillos, pasillos de acero, lagunas de agua y oleadas continuas del Spawner.
*   **La Recompensa (`modo_reward="completo"`)**:
    *   Se heredan los conocimientos de movimiento y se incorporan las señales de combate:
        *   `+8.0` por destruir un tanque enemigo.
        *   `-3.0` por ser golpeado y perder una vida.
        *   `-0.2` por disparar de forma inútil mientras está quieto.
*   **Resultado**: Gracias a que ya sabe cómo moverse hacia el enemigo (Fase A), al iniciar la Fase B el agente logra disparar y destruir enemigos por casualidad casi de inmediato, convirtiendo la recompensa dispersa en una señal constante de aprendizaje que le permite perfeccionar su puntería y estrategia de cobertura.
