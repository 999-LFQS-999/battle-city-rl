# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Visualización en TensorBoard e Interpretación de Métricas de Entrenamiento

Este documento detalla cómo utilizar TensorBoard para monitorear el entrenamiento de los agentes de BattleCityRL, explicando las métricas clave generadas por Stable-Baselines3 y cómo interpretar sus curvas para diagnosticar el progreso del aprendizaje.

---

## 1. Lanzamiento de TensorBoard

TensorBoard escribe archivos de eventos binarios en el directorio `logs/tensorboard/`. Para iniciar la interfaz gráfica de visualización, ejecuta el siguiente comando en tu terminal (con el entorno virtual activo):

```bash
tensorboard --logdir logs/tensorboard/
```

Por defecto, TensorBoard se iniciará en el puerto local `6006`. Abre tu navegador web e ingresa a:
[http://localhost:6006/](http://localhost:6006/)

---

## 2. Interpretación de Métricas Clave

Las métricas reportadas por PPO en TensorBoard se dividen principalmente en dos secciones: `rollout/` (interacción con el entorno) y `train/` (optimización de la red neuronal).

```mermaid
graph TD
    TensorBoard[Métricas de TensorBoard] --> Rollout[rollout/]
    TensorBoard --> Train[train/]

    Rollout --> R_Rew[ep_rew_mean: Recompensa Media]
    Rollout --> R_Len[ep_len_mean: Duración de Episodios]

    Train --> T_Ent[entropy_loss: Pérdida de Entropía]
    Train --> T_Val[value_loss: Pérdida del Crítico]
    Train --> T_Var[explained_variance: Varianza Explicada]
```

### 2.1. Sección `rollout/` (Métricas del Entorno)
*   **`rollout/ep_rew_mean` (Recompensa Acumulada Promedio)**:
    *   *Significado*: La suma total de recompensas que obtiene el agente en un episodio, promediada sobre los últimos 100 episodios.
    *   *Comportamiento Ideal*: Debe mostrar una curva ascendente de tipo logarítmica. Si la curva se aplana por completo muy temprano, el agente se ha estancado en un óptimo local.
*   **`rollout/ep_len_mean` (Duración Promedio del Episodio)**:
    *   *Significado*: La cantidad de frames/steps que dura el agente con vida (o hasta destruir todos los enemigos/base).
    *   *Comportamiento*: Para el *Especialista Defensivo*, esta curva debe subir (indica que sobrevive más tiempo). Para el *Especialista Agresivo*, al principio sube (aprende a no morir) pero luego puede bajar ligeramente a medida que aprende a limpiar el mapa de forma más rápida y eficiente.

### 2.2. Sección `train/` (Métricas de la Red)
*   **`train/entropy_loss` (Pérdida de Entropía)**:
    *   *Significado*: Mide cuán aleatorias (impredecibles) son las acciones del agente. A mayor entropía, más explora.
    *   *Comportamiento Ideal*: Debe disminuir de forma suave y progresiva a lo largo de los millones de pasos. Una caída abrupta a cero indica que el agente ha dejado de explorar prematuramente. Un valor plano y alto indica que el agente no está aprendiendo nada y solo toma decisiones al azar.
*   **`train/value_loss` (Pérdida de la Función de Valor)**:
    *   *Significado*: El error cuadrático medio entre la recompensa real futura recibida y la predicción que hizo la cabeza crítica de la red neuronal.
    *   *Comportamiento*: Al inicio del entrenamiento o al cambiar de fase en el Curriculum Learning, esta pérdida sufrirá picos altos. Con el tiempo, debe estabilizarse en valores bajos, lo que indica que el crítico predice con precisión el retorno futuro.
*   **`train/explained_variance` (Varianza Explicada)**:
    *   *Significado*: Mide la calidad de la predicción del valor.
        $$\text{Explained Variance} = 1 - \frac{\text{Var}(y - \hat{y})}{\text{Var}(y)}$$
    *   *Comportamiento Ideal*: Debe ser lo más cercana a `1.0` posible (valores mayores a `0.8` son excelentes). Si es negativa o muy cercana a `0.0`, significa que la cabeza del crítico no es mejor prediciendo el futuro que lanzar una moneda al aire, sugiriendo que las recompensas son demasiado caóticas o contradictorias.

---

## 3. Diagnóstico de Problemas Comunes mediante Gráficos

| Comportamiento de la Curva | Diagnóstico | Solución Recomendada |
| :--- | :--- | :--- |
| Caída repentina de `ep_rew_mean` y `entropy_loss` a cero. | **Colapso de la Política** (Policy Collapse). La red se volvió determinista en una mala acción. | Reducir la tasa de aprendizaje (`learning_rate`) y aumentar el coeficiente de entropía (`ent_coef`). |
| `ep_rew_mean` sube mucho en entrenamiento, pero en evaluación (`render`) el tanque se queda chocando o da vueltas. | **Sobreajuste** (Overfitting). El agente memorizó el mapa específico pero no generalizó. | Introducir variación de mapas en el entrenamiento o aumentar la tasa de exploración. |
| `value_loss` crece indefinidamente y no se estabiliza. | **Explosión de Recompensa / Inestabilidad**. El valor de las recompensas otorgadas es demasiado grande. | Reducir la escala de las recompensas en `_calcular_reward_shaping` (normalizarlas entre `-1.0` y `+1.0`). |
