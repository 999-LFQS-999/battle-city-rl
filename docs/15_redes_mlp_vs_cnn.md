# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Comparación Técnica de Arquitecturas: MLP vs. Redes Convolucionales (CNN)

Este documento realiza un análisis comparativo y teórico entre el modelo de red neuronal actualmente implementado (Perceptrón Multicapa - MLP) y una alternativa basada en Redes Neuronales Convolucionales (CNN) para resolver las tareas de navegación y combate en Battle City.

---

## 1. La Arquitectura Actual: Perceptrón Multicapa (MLP)

El modelo actual utiliza una red MLP de dos capas densas consecutivas con 256 neuronas cada una (`net_arch=[256, 256]`), alimentada por el vector normalizado de 44 elementos.

```mermaid
graph LR
    Input[Vector de 44 Entradas] --> Dense1[Capa Densa 256 ReLu]
    Dense1 --> Dense2[Capa Densa 256 ReLu]
    Dense2 --> Output[Actor / Crítico (6 Acciones)]
```

### Ventajas de MLP:
*   **Velocidad de Muestreo (CPU Rollout)**: El cálculo del paso de tensores es sumamente liviano. Esto permite entrenar a velocidades de **3.5k - 5k pasos por segundo (SPS)** en CPUs de varios núcleos (i7-14700HX) sin necesidad obligatoria de transferencias a la GPU.
*   **Consumo de VRAM**: Despreciable (menos de 50MB en GPU).

### Desventajas de MLP:
*   **Ingeniería de Características Manual (Feature Engineering)**: Requiere que un programador defina exactamente qué buscar (ej. la bala más cercana, los 8 vecinos). Si un enemigo está fuera de la lista de "los 4 enemigos más cercanos", el agente es completamente ciego a él.
*   **Pobre Percepción Espacial**: La red no comprende la estructura del laberinto. Por esta razón, el especialista agresivo sufre un **$45.4\%$ de tasa de colisión**, ya que intenta moverse en línea recta hacia el enemigo atravesando paredes.

---

## 2. La Alternativa: Redes Convolucionales (CNN)

Una arquitectura convolucional (ej. `CnnPolicy`) no procesa vectores manuales, sino una representación en forma de imagen o matriz tridimensional del mapa completo.

```mermaid
graph TD
    Map[Estado del Juego 26x26] --> Chan[Canales de Características]
    Chan --> C1[Canal 1: Jugadores]
    Chan --> C2[Canal 2: Ladrillos / Acero]
    Chan --> C3[Canal 3: Enemigos]
    Chan --> C4[Canal 4: Balas]
    Chan --> C5[Canal 5: Águila]
    
    C1 & C2 & C3 & C4 & C5 --> Conv[Capas Convolucionales 2D]
    Conv --> Flatten[Aplanado / Capas Densas]
    Flatten --> Out[Actor / Crítico]
```

El espacio de observaciones para una CNN en BattleCityRL se definiría como un tensor de dimensiones $(C, 26, 26)$, donde:
*   $C = 5$ (canales binarios de tipo de entidad).
*   $26 \times 26$ es la matriz del juego.

### Ventajas de CNN:
*   **Visión Espacial Completa**: La red convolucional puede extraer patrones geométricos y espaciales. "Aprende" de forma autónoma el concepto de pasillos, coberturas y líneas de tiro.
*   **Navegación Fluida**: Se reducirían las colisiones a menos del $5\%$, ya que la red puede planificar desvíos alrededor de obstáculos al ver el mapa de transitabilidad de forma global.

### Desventajas de CNN:
*   **Cuello de Botella en CPU (Inferencia Lenta)**: Ejecutar convoluciones 2D de forma paralela en CPU destruye el rendimiento del entrenamiento, reduciendo los FPS a valores imprácticos.
*   **Overhead de PCIe**: Exige copiar matrices de imágenes de la RAM a la VRAM en cada step de entrenamiento de los 16 entornos, lo que puede saturar el bus PCIe si la GPU Legion 5 no se satura con lotes de datos grandes (`batch_size` de 1024 o superior).

---

## 3. Cuadro Comparativo de Decisión Técnica

| Métrica de Comparación | Perceptrón Multicapa (MLP) | Red Convolucional (CNN) |
| :--- | :--- | :--- |
| **Entrada** | Vector de 44 floats | Tensor $(C, 26, 26)$ |
| **Velocidad CPU** | Sobresaliente ($>4000$ SPS) | Pobre ($<300$ SPS) |
| **Entrenamiento en GPU** | Opcional (Mejora con batches grandes) | **Obligatorio** |
| **Evasión de Obstáculos** | Pobre (Requiere mucho reward shaping) | Excelente (Nativa por visión espacial) |
| **Complejidad del Código** | Baja (Sensores vectoriales sencillos) | Alta (Procesamiento de matrices y canales) |

En resumen, la arquitectura MLP actual es óptima para desarrollar prototipos rápidos y validar la lógica del juego con recursos limitados. Sin embargo, para lograr un agente con nivel de campeonato que esquive obstáculos de manera fluida en mapas dinámicos, la transición a una política de tipo **CNN en GPU** es el paso natural a seguir.
