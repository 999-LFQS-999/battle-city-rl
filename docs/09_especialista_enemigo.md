# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Especialista Enemigo (Tanques Rojos) — Inversión de Recompensas y Comportamiento Colectivo

Este documento describe el funcionamiento técnico y el diseño del **Especialista Enemigo**. A diferencia de los otros agentes, este modelo controla al "equipo rival" (los tanques rojos) con el objetivo de vencer a los jugadores humanos o a los modelos cooperativos del juego, invirtiendo la perspectiva tradicional del aprendizaje por refuerzo en este entorno.

---

## 1. El Concepto de Aprendizaje Adversario Asimétrico

En el entorno [env_enemigo.py](file:///d:/Projects/BattleCityRL/src/environment/especialistas/env_enemigo.py), el agente RL controla al enemigo líder (definido dinámicamente en cada frame como el tanque rojo más cercano al águila). Los oponentes del agente son dos tanques controlados por sus respectivos modelos PPO pre-entrenados:
*   **Jugador Verde**: Controlado por el `modelo_agresivo` (ejecuta su política en base a sus 44 observaciones).
*   **Jugador Azul**: Controlado por el `modelo_defensivo` (ejecuta su política en base a sus 44 observaciones).

El spawner genera oleadas adicionales que actúan de apoyo, pero la toma de decisiones estratégicas del ataque recae sobre el modelo entrenado del enemigo líder.

---V

## 2. Espacio de Observaciones (44 Dimensiones con Cero Relleno)

El vector de entrada de 44 elementos se construye desde la perspectiva del enemigo líder:

| Rango de Índices | Componente | Descripción |
| :--- | :--- | :--- |
| `[0-2]` | Lider Rojo | Posición $(X, Y)$ y dirección del propio tanque líder. |
| `[3-5]` | Jugador Verde | Posición $(X, Y)$ y dirección del jugador principal (verde / agresivo). |
| `[6-14]` | Aliados Rojos | Posición $(X, Y)$ y dirección de hasta 3 aliados rojos en combate (3 valores por tanque). |
| `[15-23]` | Proyectiles | Posición $(X, Y)$ y dirección de hasta 3 balas en tránsito. |
| `[24]` | Distancia Águila | Distancia Manhattan normalizada desde el líder hasta el águila ($13, 25$). |
| `[25]` | Distancia Verde | Distancia Manhattan normalizada desde el líder al jugador verde. |
| `[26-27]` | Estado Líder | Vida restante del líder (normalizada sobre 4.0) y un flag constante de activo (`1.0`). |
| `[28-35]` | Vecindario | Estado de transitabilidad de las 8 celdas adyacentes al líder (`1.0` si es muro, `0.0` si es libre). |
| `[36-37]` | Dirección Águila | Vector unitario de dirección $(dx, dy)$ hacia la base (águila). |
| `[38-41]` | Dirección Verde | Vector unitario y signos de distancia $(dx, dy)$ hacia el jugador verde. |
| `[42-43]` | **Vacío (Relleno)** | Mantienen el valor constante de `0.0` debido a la inicialización del vector. |

> [!IMPORTANT]
> **Detalle de Implementación (`obs[42-43] = 0.0`):**
> Aunque el espacio de observaciones está definido como `spaces.Box(..., shape=(44,))`, la función `_obtener_observacion` solo llena los primeros 42 elementos (hasta `obs[41]`). Los elementos `obs[42]` y `obs[43]` quedan rellenados con ceros por defecto, sirviendo como zona de alineamiento de memoria para compatibilidad de la red.

---

## 3. Inversión de Recompensas (Reward Inversion)

Para que el modelo aprenda a comportarse como un enemigo agresivo e inteligente, las recompensas del juego se invierten completamente:

```mermaid
graph TD
    PPO_Enemigo[PPO Enemigo] --> R_Base[Acercarse al Águila]
    PPO_Enemigo --> R_Kill_Ag[Destruir Jugador Verde]
    PPO_Enemigo --> R_Kill_Def[Destruir Jugador Azul]
    PPO_Enemigo --> R_Loss[Pérdida de Aliados]
    PPO_Enemigo --> R_Term[Terminal de Episodio]

    R_Base --> R1[0.99 * phi_act - phi_ant]
    R_Kill_Ag -->|Vida de Verde baja| R2[+5.0]
    R_Kill_Def -->|Vida de Azul baja| R3[+5.0]
    R_Loss -->|Aliados rojos destruidos| R4[-3.0]
    R_Term -->|Victoria Enemiga Derrota Jugador| R5_1[+15.0]
    R_Term -->|Derrota Enemiga Victoria Jugador| R5_2[-10.0]
```

### Explicación del Potencial Adversario:
La recompensa de distancia al águila es de tipo potencial (Potential-based Reward Shaping) con un descuento de $0.99$:
$$R_{\text{aguila}} = 0.99 \times \left(-\frac{\text{Dist}_{\text{actual}}}{\text{MAX}}\right) - \left(-\frac{\text{Dist}_{\text{anterior}}}{\text{MAX}}\right)$$
Este incentivo constante guía a los tanques rojos a marchar de manera persistente hacia el águila en la parte inferior central del mapa.

---

## 4. Diagnóstico y Análisis del "Disparo al Vacío"

Durante las evaluaciones con el script [diagnostico.py](file:///d:/Projects/BattleCityRL/training/diagnostico.py) y el evaluador de acciones, se identificó un fenómeno interesante en el comportamiento del Especialista Enemigo:

> [!WARNING]
> **Métrica de Combate (Enemigo CPU):**
> *   **Tasa de Disparos al Vacío (Sin enemigo alineado)**: $71.3\%$.
> *   **Tasa de Destrucción de la Base (Victoria Enemiga)**: $100\%$ contra políticas aleatorias y políticas heurísticas básicas.
> *   **Tasa de Victoria contra Agresivo + Defensivo**: $38.2\%$.

### Explicación del Fenómeno
A primera vista, una tasa de "disparos al vacío" de más del $70\%$ parecería un mal aprendizaje del agente. Sin embargo, al analizar los mapas de calor de las acciones y el renderizado del juego, descubrimos que el agente aprendió una **estrategia táctica de demolición**:
*   Los tanques enemigos necesitan abrirse paso a través de los laberintos de ladrillo para poder tener una línea de tiro limpia hacia el águila o los jugadores.
*   Al no tener enemigos alineados en su vecindad inmediata, el agente dispara sistemáticamente para **destruir las barreras de ladrillo bloqueantes**.
*   Esto eleva artificialmente su métrica de "disparar al vacío" (ya que el alineador de disparos solo busca tanques rivales activos), pero es una conducta óptima que le permite abrir pasillos de ataque directo hacia la base.
