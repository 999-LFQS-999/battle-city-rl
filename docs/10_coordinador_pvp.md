# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Coordinador PvP — Lógica del Meta-Agente y Espacio Combinado de 88 Entradas

Este documento detalla el diseño, la lógica de anulación de acciones, la estructura del espacio de observación combinado y el sistema de recompensa del **Coordinador PvP**, un meta-agente diseñado para coordinar tácticamente a los dos tanques del equipo de los jugadores.

---

## 1. El Rol del Coordinador como Meta-Agente (Acciones Jerárquicas)

En el entorno [env_pvp.py](file:///d:/Projects/BattleCityRL/src/environment/especialistas/env_pvp.py), no se entrena a los tanques verde y azul a nivel individual. Sus comportamientos basamento ya están dictados por sus respectivas redes neuronales PPO (`modelo_agresivo` y `modelo_defensivo`).

El agente que aprende en este entorno es un **Coordinador Centralizado**. En cada paso de tiempo, el coordinador evalúa la situación táctica completa de ambos tanques y emite una de las siguientes **3 acciones discretas**:

```mermaid
graph TD
    Coordinador[Acción del Coordinador] -->|Acción 0: Normal| A[Los especialistas siguen sus propias políticas]
    Coordinador -->|Acción 1: Forzar Fuego Agresivo| B[Se sobreescribe la acción del tanque verde a Disparar]
    Coordinador -->|Acción 2: Forzar Avance Defensivo| C[Se sobreescribe la acción del tanque azul a Avanzar hacia la Base/Amenaza]
```

### Detalle de las Modificaciones:
*   **Acción 0 (`normal`)**: El juego continúa de forma asíncrona; el verde usa la predicción de su red de ataque y el azul de su red de defensa.
*   **Acción 1 (`agresivo_ataca`)**: Útil en situaciones de emboscada. Si el verde tiene un enemigo en la mira pero decide moverse por exploración, el coordinador lo anula y lo obliga a disparar (`accion_ag = 5`).
*   **Acción 2 (`defensivo_avanza`)**: Se invoca la función heurística `_accion_hacia_amenaza()`. Esta calcula el camino más directo para interceptar al enemigo que se encuentre más cerca de la base, anulando la política evasiva del tanque azul.

---

## 2. Espacio de Observaciones de 88 Dimensiones

Para tomar la decisión de coordinación correcta, el meta-agente necesita conocer los estados de ambos jugadores simultáneamente. Su espacio de observación está definido como:

$$\text{Espacio de Observación} = \mathbf{obs}_{\text{agresivo}} \mathbin{\Vert} \mathbf{obs}_{\text{defensivo}} \in \mathbb{R}^{88}$$

Donde:
*   $\mathbf{obs}_{\text{agresivo}}$ es el vector de 44 características normalizadas centrado en el Tanque Verde (Jugador 1).
*   $\mathbf{obs}_{\text{defensivo}}$ es el vector de 44 características normalizadas centrado en el Tanque Azul (Jugador 2).

La concatenación se realiza dinámicamente en `_obtener_observacion()`:
```python
def _obtener_observacion(self) -> np.ndarray:
    obs_ag  = self._obs_para_agresivo()
    obs_def = self._obs_para_defensivo()
    return np.concatenate([obs_ag, obs_def])
```

---

## 3. Sistema de Recompensas Combinado

El coordinador recibe una recompensa global que mide el éxito de la **cooperación del equipo** y la **protección del águila**:

| Componente | Valor | Condición / Frecuencia | Razón de Diseño |
| :--- | :--- | :--- | :--- |
| **Kills del Equipo** | $+5.0$ | Instantáneo por baja enemiga | Fomenta la agresión colectiva. |
| **Daño al Agresivo** | $-3.0$ | Cuando el Verde pierde una vida | Castiga la falta de apoyo al frente. |
| **Daño al Defensivo** | $-4.0$ | Cuando el Azul pierde una vida | Castigo más severo por ser el guardián de la base. |
| **Cohesión de Equipo** | $+0.05$ | Frame a frame si $\text{Dist}(J_1, J_2) < 4\text{ celdas}$ | Fomenta tácticas de cobertura mutua. |
| **Peligro en Base** | $-0.30$ | Por cada frame y por cada enemigo a $< 4\text{ celdas}$ de base | Penalización de urgencia para forzar anulación defensiva. |
| **Victoria (Terminal)** | $+10.0$ | Fin del episodio (derrota del Spawner) | Recompensa de éxito global. |
| **Derrota (Terminal)** | $-5.0$ | Fin del episodio (águila rota) | Penalización por fallo de misión. |

---

## 4. Desafíos de Ejecución y Sincronización de Hilos

Debido a que el Coordinador requiere evaluar **tres políticas PPO en paralelo** en cada frame (Predicción Verde + Predicción Azul + Predicción Coordinador), el consumo de procesamiento en la CPU se triplica.

Esto resalta la importancia de la **migración al entrenamiento y ejecución por GPU**:
*   En la CPU, el cuello de botella del paso de tensores de PyTorch para tres predicciones continuas limita el rendimiento a unos **180-250 FPS** en modo evaluación.
*   Al migrar las políticas al dispositivo GPU (`cuda`), la paralelización de los batches de predicción reduce el tiempo de inferencia de 8.5ms a **0.8ms por step**, habilitando entrenamientos rápidos en entornos multihilo con 16 a 32 sub-entornos vectorizados (`make_vec_env`).
*   Los modelos cargados en el coordinador son cargados con `device="cpu"` por defecto para prevenir overhead de transferencia en PCIe si no se configuran adecuadamente, pero en la suite de GPU se re-direccionan a `cuda`.
