# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Entrenamiento de Modelos en GPU y Diferencias Clave

Este documento analiza en profundidad el salto tecnológico del entrenamiento en CPU hacia la aceleración por hardware en GPU. Describe las diferencias de cómputo, el manejo de memoria (RAM vs VRAM) y cómo se optimiza el sistema para la arquitectura de tu laptop Lenovo Legion 5.

---

## 1. El Pipeline de Datos Híbrido (CPU + GPU)

El entrenamiento de Reinforcement Learning en GPU no traslada todo el juego a la tarjeta de video. El proceso es un pipeline híbrido:
1.  La **CPU** (i7-14700HX) se encarga de la simulación del juego (física, movimiento de tanques, colisiones y eventos).
2.  La **GPU** (RTX 5050) se encarga del cálculo de tensores, inferencia rápida de la política neuronal de los agentes y retropropagación de gradientes.

```mermaid
graph TD
    subgraph "Host (CPU i7-14700HX)"
        A[n_envs=16 ejecutando Juego en paralelo] --> B[Recolectar 16 * 512 observaciones en RAM]
        B -->|Copiar Tensores a VRAM mediante PCIe| C[Memoria de la GPU]
    end

    subgraph "Device (GPU RTX 5050 8GB)"
        C --> D[Calcular predicciones en paralelo sobre CUDA Cores]
        D --> E[Calcular pérdida del Actor/Crítico]
        E --> F[Backpropagation / Actualización de pesos en VRAM]
        F -->|Copiar Pesos actualizados a RAM| G[Actualizar política del agente]
    end

    G --> A
```

---

## 2. Diferencias Técnicas Clave: CPU vs. GPU

| Parámetro / Característica | Entrenamiento en CPU | Entrenamiento en GPU |
| :--- | :--- | :--- |
| **Dispositivo de Cómputo** | Procesador central (Intel i7-14700HX) | Tarjeta dedicada (NVIDIA RTX 5050) |
| **Ancho de Banda de Memoria** | RAM del sistema (DDR5 ~40-60 GB/s) | VRAM dedicada (GDDR6 ~192-288 GB/s) |
| **Unidades de Cómputo** | 28 hilos de ejecución | 2,560 núcleos CUDA |
| **Optimización de Tensores** | Secuencial o en pequeños lotes | Paralelismo masivo de álgebra matricial |
| **Límite de Red Neuronal** | Limitado a modelos MLP pequeños | Permite modelos CNN visuales gigantes |

---

## 3. Optimización para tu Hardware: Legion 5

Tu configuración de hardware es ideal para este tipo de cargas de trabajo:
*   **Procesador Intel Core i7-14700HX**: Tiene 20 núcleos físicos (8 de alto rendimiento y 12 eficientes) capaces de procesar 28 hilos en paralelo. Esto nos permite configurar de forma segura **`n_envs = 16`**. Con esto, la CPU simula 16 niveles de Battle City al mismo tiempo, recolectando experiencias a un ritmo superior a los 4,000 pasos por segundo (SPS).
*   **GPU NVIDIA GeForce RTX 5050 (8 GB VRAM)**: Al tener 8 GB de memoria de video GDDR6 dedicada, la transferencia de los lotes de 16x512 observaciones a través del bus PCIe es casi instantánea. El cálculo de la retropropagación en la GPU toma menos de una décima de segundo por lote.

---

## 4. Por qué el evaluador es clave para comparar

Al ejecutar el evaluador de acciones interactivo ([evaluador_acciones.py](file:///d:/Projects/BattleCityRL/training/evaluador_acciones.py)), notarás de inmediato las diferencias cuantitativas:
1.  **Convergencia Rápida**: Los modelos entrenados en GPU alcanzan menores tasas de colisión en menos tiempo real de cómputo debido a que han procesado millones de cuadros adicionales en el mismo lapso de tiempo.
2.  **Eficiencia**: Un modelo GPU de 2 millones de pasos exhibirá un comportamiento de navegación mucho más fluido, evitando atascos en esquinas metálicas que el modelo de CPU aún no ha aprendido a resolver por falta de experiencias de colisión acumuladas en su memoria.
3.  **Comportamiento de Disparo**: Las neuronas encargadas de evaluar la alineación del cañón se afinarán con mayor velocidad, disminuyendo la tasa de disparos inútiles al vacío.
