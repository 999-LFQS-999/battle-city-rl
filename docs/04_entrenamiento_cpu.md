# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Secuencia de Entrenamiento del Modelo en CPU

Este documento detalla la secuencia temporal y el flujo lógico del proceso de entrenamiento de un agente inteligente utilizando la unidad central de procesamiento (CPU) del ordenador.

---

## 1. El Ciclo de Entrenamiento PPO en CPU

El entrenamiento mediante el algoritmo PPO (*Proximal Policy Optimization*) en CPU sigue un ciclo cerrado dividido en dos fases secuenciales: **Recolección de Experiencia** e **Optimización del Modelo**.

```mermaid
graph TD
    subgraph "Fase 1: Recolección (Rollout) en CPU"
        A[Inicializar n_envs=8 en CPU] --> B[Agente predice acciones en lote]
        B --> C[Avanzar 1 frame en los 8 entornos]
        C --> D[Guardar observaciones, acciones y rewards en RAM]
        D --> E{¿Completó 512 pasos?}
        E -- No --> B
    end

    subgraph "Fase 2: Optimización (Update) en CPU"
        E -- Sí --> F[Calcular ventajas y retornos esperados]
        F --> G[Dividir datos en lotes de batch_size=256]
        G --> H[Calcular gradientes de pérdida en CPU]
        H --> I[Actualizar pesos de la red en RAM]
        I --> J{¿Llegó al límite de pasos?}
    end

    J -- No --> A
    J -- Sí --> K[Guardar modelo final en disco]
```

---

## 2. Flujo Secuencial Detallado

El script [entrenar.py](file:///d:/Projects/BattleCityRL/training/entrenar.py) ejecuta la siguiente secuencia de forma rígida:

### Paso 1: Configuración de Entornos y Paralelización
Se utiliza la función `make_vec_env` de Stable-Baselines3 para instanciar $N$ entornos paralelos (por defecto, $N = 8$).
*   Dado que se configura `device="cpu"`, el intérprete de Python lanza 8 hilos del proceso de simulación.
*   PyTorch limita el número de hilos de cómputo matemático a 4 mediante `torch.set_num_threads(4)` para evitar que el sistema operativo se congele por hiper-hilo (Hyper-Threading).

### Paso 2: Recolección del Buffer de Rollout (Fase de Muestreo)
Por cada uno de los 8 entornos, el agente debe recolectar exactamente 512 transiciones (*timesteps*).
1.  El modelo recibe la observación actual de 44 valores de cada entorno.
2.  La CPU ejecuta la propagación hacia adelante (*forward pass*) sobre la red neuronal del actor-crítico para obtener la acción con mayor probabilidad.
3.  El motor ejecuta `step(accion)` sobre cada una de las 8 simulaciones en paralelo.
4.  Se almacenan en la memoria RAM del sistema: la observación, la acción tomada, la recompensa recibida, la probabilidad logarítmica de la acción y el valor estimado del estado.
5.  Este paso se repite $8 \times 512 = 4,096$ veces en total antes de pasar a la fase de entrenamiento.

### Paso 3: Cálculo de Ventajas y Retornos
Una vez que el buffer de 4,096 pasos está lleno, la CPU calcula:
*   Las ventajas estimadas mediante GAE (*Generalized Advantage Estimation*), que evalúan si la acción tomada fue mejor o peor de lo esperado.
*   Los retornos acumulados descontados por el factor $\gamma = 0.99$.

### Paso 4: Optimización del Modelo (Actualización)
Los 4,096 datos se dividen aleatoriamente en sub-lotes de `batch_size=256`. Por un total de `n_epochs=10` épocas:
1.  La CPU calcula la pérdida del actor (la diferencia de probabilidad de la acción ponderada por su ventaja) y la pérdida del crítico (el error cuadrático medio de su predicción de recompensa).
2.  La CPU calcula los gradientes de retropropagación mediante operaciones aritméticas tradicionales de punto flotante.
3.  Se actualizan los pesos de las dos capas densas de 256 neuronas.

---

## 3. Limitaciones del Entrenamiento en CPU

El entrenamiento en CPU presenta dos cuellos de botella fundamentales:
1.  **Cómputo Secuencial**: Aunque se utilicen 8 hilos, la CPU actualiza los pesos de la red secuencialmente, lo que ralentiza el paso por las capas de tensores de PyTorch.
2.  **Límite de Escalabilidad**: Aumentar la complejidad de la red (por ejemplo, usar una red neuronal convolucional para visión) provocaría que el tiempo de actualización de cada epoch pasara de unos milisegundos a varios segundos, haciendo inviable el entrenamiento a gran escala.
