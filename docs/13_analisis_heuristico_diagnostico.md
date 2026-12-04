# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Análisis Heurístico y Métricas del Evaluador de Comportamiento

Este documento detalla la fundamentación lógica y matemática del evaluador de comportamiento implementado en [evaluador_acciones.py](file:///d:/Projects/BattleCityRL/training/evaluador_acciones.py), explicando cómo se miden cuantitativamente las conductas de los agentes entrenados más allá del simple retorno numérico acumulado.

---

## 1. Por qué la Recompensa no es Suficiente: El Rol del Diagnóstico

En el aprendizaje por refuerzo, un agente puede alcanzar un "retorno promedio alto" explotando óptimos locales en las recompensas estructuradas (por ejemplo, dando vueltas en círculos para acumular pequeños bonos de movimiento sin morir). Para evaluar si un modelo realmente está dominando el videojuego Battle City, creamos una suite de diagnóstico que extrae métricas basadas en las físicas del juego.

---

## 2. Definición y Fórmulas Matemáticas de las Métricas

El evaluador de acciones procesa la trayectoria del juego frame a frame durante múltiples episodios deterministas y calcula las siguientes métricas críticas:

```mermaid
graph TD
    Trayectoria[Paso de Simulación] --> M_Mov[Acción de Movimiento: 1, 2, 3, 4]
    Trayectoria --> M_Dis[Acción de Disparo: 5]

    M_Mov -->|Comprobar Posición| Colision{¿Posición Anterior == Posición Actual?}
    Colision -->|Sí| C_Incr[Incrementar Colisiones]
    
    M_Dis -->|Comprobar Alineamiento| Alineado{¿Enemigo en Eje de Cañón?}
    Alineado -->|No| V_Incr[Incrementar Disparos al Vacío]
```

### 2.1. Tasa de Colisión ($T_{\text{col}}$)
Mide el porcentaje de veces que el agente intenta moverse en una dirección (Arriba, Derecha, Abajo, Izquierda) pero su movimiento es bloqueado por un obstáculo físico (paredes de ladrillo, bloques de acero, agua o límites del mapa).

$$T_{\text{col}} = \frac{C_{\text{col}}}{\sum_{a \in \{1, 2, 3, 4\}} N(a)} \times 100\%$$

Donde:
*   $C_{\text{col}}$ es el número de veces que $(X_{\text{anterior}}, Y_{\text{anterior}}) == (X_{\text{actual}}, Y_{\text{actual}})$ al realizar una acción de movimiento.
*   $N(a)$ es el conteo total de ejecuciones de la acción $a$.
*   *Interpretación*: Una tasa alta ($>40\%$) indica problemas de navegación vectorial (el agente no "ve" las esquinas o paredes con la red MLP).

### 2.2. Tasa de Disparo al Vacío ($T_{\text{vacío}}$)
Mide la eficiencia del uso de proyectiles. Registra la proporción de disparos realizados sin que exista un objetivo alineado en la línea de fuego directa del cañón del tanque.

$$T_{\text{vacío}} = \frac{S_{\text{vacío}}}{N(5)} \times 100\%$$

Donde:
*   $N(5)$ es la cantidad total de veces que se ejecutó la acción de disparo.
*   $S_{\text{vacío}}$ es el conteo de disparos fallidos donde no había ningún enemigo posicionado dentro de la línea de cañón de ancho $3 \times \text{TAM\_CELDA}$ extendida hacia la dirección actual de orientación del tanque.
*   *Interpretación*:
    *   Para el **Agresivo/Defensivo**: Una tasa alta indica comportamiento de pánico (disparar constantemente).
    *   Para el **Enemigo (Rojos)**: Una tasa alta ($71.3\%$) es en realidad una estrategia de demolición de obstáculos de ladrillo, ya que el evaluador solo cuenta tanques enemigos como objetivos de alineamiento.

---

## 3. Distribución de Acciones y Entropía Empírica

El evaluador genera una distribución porcentual de acciones. El histograma nos permite identificar el "comportamiento inercial".
Por ejemplo, si un agente tiene:
*   `Arriba (1)`: $98.0\%$
*   `Disparar (5)`: $2.0\%$
*   *Diagnóstico*: La política del agente colapsó. La red aprendió que avanzar indefinidamente hacia arriba minimiza el castigo inmediato pero no es una estrategia de juego interactiva.

El menú interactivo de [evaluador_acciones.py](file:///d:/Projects/BattleCityRL/training/evaluador_acciones.py) te permite comparar de forma directa las métricas antes descritas entre los modelos de la **CPU** y de la **GPU** seleccionando la opción correspondiente al iniciar, dándote un panorama exacto de la mejora en la calidad de las políticas obtenidas tras el entrenamiento por CUDA.
