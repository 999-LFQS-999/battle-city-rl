# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Guía de Resolución de Problemas y Diagnóstico de Errores

Este documento sirve como manual de referencia técnica para resolver los errores y fallos más comunes que ocurren durante el desarrollo, ejecución y entrenamiento (tanto en CPU como en GPU) de los agentes de BattleCityRL.

---

## 1. Errores de Memoria GPU (CUDA Out of Memory - OOM)

### Síntoma:
`RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB. GPU 0 has Y.YY GiB total capacity...`

### Causas Comunes:
1.  **Vectorización Excesiva (`n_envs` demasiado alto)**: Configurar `n_envs = 64` o `128` en el script [entrenar.py](file:///d:/Projects/BattleCityRL/training/entrenar.py) crea múltiples instancias del juego en memoria RAM que luego copian buffers masivos a la VRAM en paralelo.
2.  **Procesos Huérfanos**: Ejecuciones anteriores bloqueadas que no liberaron los contextos de CUDA en la GPU RTX 5050.

### Soluciones:
*   **Ajustar los Entornos Vectoriales**: Reducir `n_envs` a un valor óptimo y seguro de **16** o **8** entornos simultáneos.
*   **Limpiar Contextos de CUDA**: Ejecutar el siguiente fragmento al inicio de los scripts de entrenamiento para liberar memoria residual:
    ```python
    import torch
    torch.cuda.empty_cache()
    ```
*   **Monitoreo Activo**: Abre una terminal PowerShell y monitorea la VRAM de tu laptop Legion 5 con:
    ```powershell
    nvidia-smi -l 2
    ```

---

## 2. Errores de Renderizado en Servidores o Consolas (Headless Pygame Display Errors)

### Síntoma:
`pygame.error: No available video device` o fallos al inicializar `pygame.display.init()` durante el entrenamiento en segundo plano.

### Causas Comunes:
El script intenta inicializar una ventana de visualización en un hilo de ejecución de fondo o terminal donde no hay una pantalla física activa (o en un servidor sin servidor gráfico X11/Wayland).

### Soluciones:
*   **Desactivar Render Mode**: Asegúrate de que el parámetro `render_mode` de los entornos vectorizados de entrenamiento sea `None` (y no `"human"`).
*   **Forzar Driver Ficticio (Dummy Video Driver)**: Introduce estas variables de entorno en tus scripts antes de importar Pygame:
    ```python
    import os
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    ```
    Esto le indica a Pygame que dibuje en un búfer de memoria invisible en lugar de intentar crear una ventana en el sistema operativo.

---

## 3. Desajuste en el Espacio de Observaciones (Observation Space Desynchronization)

### Síntoma:
`ValueError: Cannot feed value of shape (X,) for Tensor of shape (Y,)` o fallos en las capas densas de la red MLP al llamar a `predict()`.

### Causas Comunes:
Se modificó el método `_obtener_observacion()` en el archivo base [battle_city_env.py](file:///d:/Projects/BattleCityRL/src/environment/battle_city_env.py) (por ejemplo, agregando un nuevo sensor para detectar balas o ladrillos), pero **no se actualizó la declaración del tamaño del espacio** en los constructores de los especialistas (`env_agresivo.py`, `env_defensivo.py`, `env_enemigo.py`, etc.).

### Soluciones:
*   **Alinear Dimensiones**: Si el vector devuelto por la lógica del juego cambia de tamaño, debes cambiar el tamaño declarado en `spaces.Box`:
    ```python
    # Si ahora el vector tiene 46 elementos en lugar de 44:
    self.observation_space = spaces.Box(
        low=-1.0, high=1.0, shape=(46,), dtype=np.float32
    )
    ```
*   **Asegurar Relleno (Padding)**: Si no deseas cambiar las dimensiones de la red neuronal ya entrenada (lo cual invalidaría los archivos `.zip` existentes), rellena el vector con ceros al final utilizando `np.pad` o rellenando índices inactivos hasta completar exactamente la longitud requerida de 44 u 88 elementos.

---

## 4. Desincronización de FPS y Saltos de Físicas (Speed Hacks en Entrenamiento)

### Síntoma:
El agente en modo evaluación se mueve de manera errática, "atraviesa" esquinas de bloques o falla disparos que parecían alineados.

### Causas Comunes:
Durante el entrenamiento, SB3 ejecuta los steps del juego tan rápido como el procesador lo permite sin pausar para limitar los cuadros por segundo (FPS). Si la lógica física del juego está acoplada al delta de tiempo real del reloj de la pantalla (`clock.tick`), las colisiones fallarán debido a que los pasos de tiempo serán gigantescos o minúsculos.

### Soluciones:
*   **Físicas de Paso Fijo (Fixed Timestep)**: Asegúrate de que la actualización de posiciones en la clase `Juego` use un valor constante de paso temporal basado en los FPS teóricos (ej. `1/60` segundos por frame) y nunca en el tiempo real transcurrido entre ejecuciones. Esto garantiza que el comportamiento físico sea idéntico a 60 FPS o a 5000 pasos por segundo durante el entrenamiento por GPU.
