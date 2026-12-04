# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# El Impacto de los Power-ups en la Estabilidad de las Políticas PPO

Este documento describe la influencia de los Power-ups del juego clásico de Battle City (pala, casco, estrella, bomba, reloj, vida) sobre el aprendizaje del agente PPO, analizando las implicaciones de omitir estas variables en los sensores y sugiriendo cómo integrarlas para mejorar las políticas.

---

## 1. Los Power-ups Clásicos y su Lógica de Juego

Los Power-ups se generan de manera aleatoria cuando el jugador destruye un tanque enemigo parpadeante (rojo/blanco). Estos modifican profundamente las reglas físicas del juego:

1.  **Casco (Invulnerabilidad)**: El jugador no recibe daño de balas enemigas por un tiempo.
2.  **Pala (Defensa de Acero)**: Convierte la barrera de ladrillos de la base en acero temporalmente.
3.  **Reloj (Congelación)**: Detiene el movimiento y disparo de todos los enemigos en pantalla.
4.  **Estrella (Nivel de Poder)**: Aumenta la velocidad y el daño de los disparos del jugador.
5.  **Granada (Destrucción Masiva)**: Elimina de inmediato a todos los enemigos activos en el mapa.
6.  **Tanque (Vida Extra)**: Añade 1 vida al contador del jugador.

---

## 2. El Problema del Entorno Parcialmente Observable (POMDP)

En el vector de observación actual de 44 dimensiones, **el agente no tiene ningún sensor para detectar la presencia de Power-ups en el suelo**, ni para saber si se encuentra en estado de invulnerabilidad (Casco) o si los enemigos están congelados (Reloj). Solo el nivel de poder del tanque está mapeado en la posición `obs[27]`.

Esto convierte la simulación en un **Proceso de Decisión de Markov Parcialmente Observable (POMDP)**. Las consecuencias teóricas sobre el algoritmo PPO son las siguientes:

```mermaid
graph TD
    A[Power-up se genera en el Mapa] -->|Omitido en Observaciones| B[Es Invisible para el Agente]
    B --> C[Agente recoge Power-up accidentalmente]
    C -->|Bomba destruye 3 enemigos| D[Recompensa masiva de +30.0 ganada]
    D --> E[PPO asocia el premio a la última acción de movimiento]
    E --> F[Inestabilidad y Ruido en el Gradiente de Política]
```

### El Impacto del Ruido en el Gradiente:
Debido a que el agente no puede ver el detonante (la granada en el suelo) pero recibe un premio gigantesco al pasar sobre él, la actualización del gradiente de PPO intentará reforzar la acción física de avanzar sobre esa baldosa en particular, aunque el power-up no vuelva a aparecer allí en el futuro. Esto genera **ruido estocástico en la cabeza del crítico**, dificultando el cálculo correcto de la ventaja general de las trayectorias.

---

## 3. Propuesta de Integración en el Espacio de Observaciones

Para resolver este problema y permitir que el agente persiga los Power-ups de forma estratégica o juegue de forma temeraria cuando es invulnerable, se proponen las siguientes modificaciones:

1.  **Añadir Estado de Buffs del Jugador** (2 Variables):
    *   `obs[44]`: Invulnerabilidad del jugador (`1.0` si está activo el escudo del Casco, `-1.0` si no).
    *   `obs[45]`: Estado de congelación enemigo (`1.0` si el Reloj está activo, `-1.0` si no).
2.  **Añadir Posición y Tipo de Power-up en el Suelo** (3 Variables):
    *   `obs[46]`, `obs[47]`: Coordenadas relativas $(X, Y)$ del Power-up activo más cercano.
    *   `obs[48]`: Tipo de Power-up (codificado en un rango normalizado de `-1.0` a `1.0` según el beneficio).

Con estas variables adicionales, la cabeza del actor de la red neuronal podrá aprender a desviar su trayectoria para recoger un Casco o una Granada si están cerca, y el crítico sabrá que los picos de recompensa se deben a la recolección del objeto, estabilizando la pérdida de valor y acelerando la convergencia del entrenamiento en GPU.
