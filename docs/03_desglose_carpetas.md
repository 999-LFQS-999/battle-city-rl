# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Estructura del Directorio y Desglose de Archivos

Este documento contiene un desglose completo de la estructura de carpetas y archivos del proyecto **BattleCityRL**. Describe la importancia, el objetivo y el contenido resumido de cada componente del sistema.

---

## 1. Raíz del Proyecto

*   **`main.py`** ([main.py](file:///d:/Projects/BattleCityRL/main.py)):
    *   *Objetivo*: Punto de entrada para jugar de forma manual (humano).
    *   *Importancia*: Sirve como entorno de prueba interactivo para validar la física del juego con los controles clásicos (W, A, S, D, Espacio).
*   **`requirements.txt`** ([requirements.txt](file:///d:/Projects/BattleCityRL/requirements.txt)):
    *   *Objetivo*: Declarar todas las dependencias del proyecto (PyTorch, Pygame, Gymnasium, Stable-Baselines3).
    *   *Importancia*: Garantiza la reproducibilidad del entorno de desarrollo e instalación.

---

## 2. Carpeta de Código Fuente (`src/`)

Contiene la implementación modular del motor del juego y los entornos de aprendizaje.

### Subcarpeta `src/game/` (Lógica del Juego)
*   **`config.py`** ([config.py](file:///d:/Projects/BattleCityRL/src/game/config.py)):
    *   *Objetivo*: Centralizar constantes globales, dimensiones de celdas, colores del HUD y velocidad.
    *   *Importancia*: Implementado como un Singleton. Cualquier cambio en la configuración se propaga a todo el motor de juego al instante.
*   **`juego.py`** ([juego.py](file:///d:/Projects/BattleCityRL/src/game/juego.py)):
    *   *Objetivo*: Orquestar el motor principal y procesar el frame rate en la función `step()`.
    *   *Importancia*: Es el núcleo lógico del juego, aislado de interfaces gráficas.
*   **`entities.py`** ([entities.py](file:///d:/Projects/BattleCityRL/src/game/entities.py)):
    *   *Objetivo*: Modelar la jerarquía de los tanques del jugador y los enemigos.
    *   *Importancia*: Define atributos de vida, velocidad y estados especiales (invencibilidad, niveles de poder).
*   **`mapa.py`** ([mapa.py](file:///d:/Projects/BattleCityRL/src/game/mapa.py)):
    *   *Objetivo*: Representar la rejilla de 26x26 celdas que forman el terreno del juego.
    *   *Importancia*: Gestiona la transitabilidad del terreno y procesa el daño que reciben los muros de ladrillo o acero.
*   **`bala.py`** ([bala.py](file:///d:/Projects/BattleCityRL/src/game/bala.py)):
    *   *Objetivo*: Modelar los proyectiles del juego.
    *   *Importancia*: Actualiza la trayectoria recta y gestiona las notificaciones de colisión con tanques o terreno.
*   **`spawner.py`** ([spawner.py](file:///d:/Projects/BattleCityRL/src/game/spawner.py)):
    *   *Objetivo*: Gestionar las coordenadas de aparición y tipos de tanques enemigos.
    *   *Importancia*: Soporta una IA de enemigos aleatoria o la inyección de modelos PPO inteligentes.
*   **`powerups.py`** ([powerups.py](file:///d:/Projects/BattleCityRL/src/game/powerups.py)):
    *   *Objetivo*: Modelar los potenciadores clásicos de Battle City (Estrella, Reloj, Casco, Granada, Pala, Tanque).
    *   *Importancia*: Administra la aparición de powerups y la duración temporal de sus efectos.
*   **`factory.py`** ([factory.py](file:///d:/Projects/BattleCityRL/src/game/factory.py)):
    *   *Objetivo*: Implementar el patrón Factory para la creación de tanques, proyectiles y powerups.
    *   *Importancia*: Encapsula los constructores complejos y garantiza que los objetos nazcan en posiciones físicas correctas y válidas.
*   **`eventos.py`** ([eventos.py](file:///d:/Projects/BattleCityRL/src/game/eventos.py)):
    *   *Objetivo*: Centralizar la publicación e inscripción a eventos del juego (Observer Pattern).
    *   *Importancia*: Desacopla la lógica física de las respuestas secundarias (HUD, recompensa, regeneraciones).
*   **`renderer.py`** ([renderer.py](file:///d:/Projects/BattleCityRL/src/game/renderer.py)):
    *   *Objetivo*: Dibujar el estado en una pantalla gráfica de Pygame.
    *   *Importancia*: Desacoplado de la física para permitir ejecuciones veloces en modo headless.

### Subcarpeta `src/environment/` (Puente con Gymnasium)
*   **`battle_city_env.py`** ([battle_city_env.py](file:///d:/Projects/BattleCityRL/src/environment/battle_city_env.py)):
    *   *Objetivo*: Wrapper de Gymnasium. Mapea la lógica del juego a observaciones (vector de 44 elementos) y acciones.
    *   *Importancia*: Es el puente directo que conecta al agente RL con el motor del juego.
*   **`especialistas/`**:
    *   *`env_agresivo.py`*: Entorno modificado para priorizar la cacería de enemigos.
    *   *`env_defensivo.py`*: Entorno modificado para priorizar la defensa del águila.
    *   *`env_enemigo.py`*: Entorno invertido donde el agente controla a los enemigos rojos.
    *   *`env_pvp.py`*: Entorno asimétrico de coordinación táctica para dos jugadores.
    *   *`env_diagnostico.py`*: Entorno para medir habilidades puntuales en mapas de prueba.

---

## 3. Carpeta de Entrenamiento (`training/`)

Contiene los scripts de optimización del agente y almacenamiento de checkpoints.

*   **`entrenar.py`** ([entrenar.py](file:///d:/Projects/BattleCityRL/training/entrenar.py)):
    *   *Objetivo*: Entrenar el modelo general en CPU usando SB3 PPO.
*   **`curriculum.py`** ([curriculum.py](file:///d:/Projects/BattleCityRL/training/curriculum.py)):
    *   *Objetivo*: Pipeline de Curriculum Learning (Fase A de movimiento libre y Fase B de juego completo).
*   **`diagnostico.py`** ([diagnostico.py](file:///d:/Projects/BattleCityRL/training/diagnostico.py)):
    *   *Objetivo*: Evaluar cuantitativamente los modelos en 5 mapas diagnósticos controlados.
*   **`menu.py`** ([menu.py](file:///d:/Projects/BattleCityRL/training/menu.py)):
    *   *Objetivo*: Interfaz visual interactiva en consola para ver partidas simuladas gráficamente.
*   **`evaluador_acciones.py`** ([evaluador_acciones.py](file:///d:/Projects/BattleCityRL/training/evaluador_acciones.py)):
    *   *Objetivo*: Medir la distribución de acciones y tasas de choques y disparos erróneos de los modelos de CPU y GPU.
*   **`gpu/`** (Scripts GPU):
    *   *Objetivo*: Carpeta con scripts de entrenamiento configurados para correr en GPU (`cuda`) con alto paralelismo (`n_envs=16`).
*   **`modelos/`**:
    *   *Objetivo*: Guardar los pesos entrenados en CPU.
*   **`modelos_gpu/`**:
    *   *Objetivo*: Guardar los pesos entrenados mediante GPU.

---

## 4. Carpeta de Recursos (`assets/`)

*   **`assets/maps/`**:
    *   *`nivel_01.py`* a *`niveles.py`*: Contiene matrices 26x26 que describen los obstáculos de cada uno de los 5 niveles clásicos del juego.
    *   *`diagnostico/mapas.py`*: Contiene los micro-entornos de prueba para el evaluador automático.
*   **`assets/sprites/`**:
    *   *Objetivo*: Almacenar archivos de imagen en formato PNG.
    *   *Importancia*: Actualmente vacía, destinada para la migración estética del motor a texturas clásicas de NES.
