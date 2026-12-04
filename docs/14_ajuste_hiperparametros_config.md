# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Guía de Parámetros de Juego e Impacto en el Aprendizaje por Refuerzo

Este documento detalla la configuración global de físicas y renderizado definida en la clase [Config](file:///d:/Projects/BattleCityRL/src/game/config.py) y analiza cómo los cambios en estos parámetros impactan directamente en la estabilidad de las observaciones y en la convergencia del entrenamiento PPO.

---

## 1. Parámetros Críticos y su Relación con el Aprendizaje

La clase `Config` actúa como un **Singleton** que unifica la simulación física y visual del juego. Modificar sus valores por motivos estéticos o de jugabilidad humana tiene repercusiones drásticas en el entrenamiento de los agentes.

| Parámetro | Valor por Defecto | Impacto en Reinforcement Learning (RL) |
| :--- | :--- | :--- |
| `self.USAR_GPU_MODELOS` | `False` | Define dinámicamente si los entornos PvP o de Enemigo cargan los modelos de oponentes desde la carpeta GPU (`training/modelos_gpu/`) o de la CPU (`training/modelos/`). Evita fallos de "archivo no encontrado" durante simulaciones híbridas. |
| `self.CELDAS_X`, `self.CELDAS_Y` | `26` celdas | Controla el tamaño de la matriz del mapa. Las coordenadas en el vector de observaciones de 44 elementos se normalizan dividiendo por `MAX = CELDAS * TAM_CELDA`. **Cualquier cambio aquí descalibrará las observaciones normalizadas de la red neuronal.** |
| `self.TAM_CELDA` | `32` píxeles | Determina la resolución espacial de cada bloque. La colisión física se basa en esquinas de `32x32` píxeles. Si se reduce, el agente se moverá más rápido en proporción a las celdas, haciendo los movimientos más imprecisos. |
| `self.VELOCIDAD_JUGADOR` | `2` píxeles/frame | El paso de desplazamiento del tanque. Un valor mayor aumenta la inercia del movimiento. Si es muy alto, el agente no podrá corregir su dirección para alinearse en pasillos estrechos de 1 celda. |
| `self.VELOCIDAD_BALA` | `6` píxeles/frame | Velocidad de los proyectiles. Afecta el sensor de esquivado de balas. Si la bala es muy rápida, el agente defensivo no tendrá suficientes pasos físicos de simulación para calcular y ejecutar una acción evasiva lateral antes de ser impactado. |
| `self.FPS_SPAWN` | `120` frames | Intervalo de tiempo (aprox. 2 segundos a 60 FPS) entre apariciones de tanques enemigos. **Reducir este valor aumenta la densidad de enemigos.** Esto satura la observación del agente agresivo que solo procesa hasta 4 tanques a la vez. |

---

## 2. El Riesgo de Modificar Parámetros Físicos Post-Entrenamiento

En el aprendizaje por refuerzo, las políticas aprendidas están fuertemente acopladas a la **frecuencia de muestreo** y a las **físicas constantes del entorno**:

```mermaid
graph TD
    A[Modificar VELOCIDAD_BALA de 6 a 12] --> B[Balas se mueven el doble de rápido]
    B --> C[Sensor de Balas a 2 celdas de distancia es insuficiente]
    C --> D[El agente defensivo muere constantemente]
    D --> E[Colapso en la recompensa de supervivencia]
```

### Recomendaciones para Experimentación:
1.  **Mantener Fijos los Valores del Sensor**: Si deseas crear una variante de juego más rápida (por ejemplo, `VELOCIDAD_JUGADOR = 4`), debes entrenar un **nuevo modelo** desde cero con esa configuración. No intentes evaluar un modelo entrenado a velocidad `2` en un entorno de velocidad `4`.
2.  **Ajuste del Spawner (`FPS_SPAWN`)**: Si deseas entrenar agentes robustos a ataques continuos, puedes aplicar una estrategia de "Curriculum del Spawner", iniciando el entrenamiento con `FPS_SPAWN = 200` (enemigos lentos y espaciados) y reduciéndolo de forma dinámica a `120` en fases avanzadas del entrenamiento.
3.  **FPS de Simulación**: El valor `FPS = 60` limita la velocidad en el modo humano. Durante el entrenamiento en GPU, los gráficos se omiten (`render_mode=None`) y las físicas corren de forma asíncrona a la velocidad máxima de cálculo de la GPU Legion 5, ignorando el temporizador de reloj de Pygame.
