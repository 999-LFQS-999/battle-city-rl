# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Historial de Creación del Proyecto de 0 a 100

Este documento reconstruye la historia y el proceso de desarrollo del proyecto **BattleCityRL** desde sus inicios absolutos, detallando la instalación del software base, dependencias clave, el diseño del motor de juego y la adopción de patrones de diseño.

---

## 1. Etapa de Instalación y Dependencias

El proyecto se concibió bajo la necesidad de crear un entorno de simulación ligero y rápido para entrenar agentes inteligentes en un escenario clásico del NES. El primer paso fue configurar el entorno virtual e instalar las librerías necesarias.

### Configuración del Entorno de Python
Se seleccionó Python 3.10 / 3.11 para garantizar máxima compatibilidad con las librerías de Reinforcement Learning. La secuencia de comandos ejecutada en consola fue:
```bash
# Crear entorno virtual de aislamiento
python -m venv venv

# Activar el entorno virtual en Windows
venv\Scripts\activate
```

### Justificación e Instalación de Dependencias
Se estructuró el archivo `requirements.txt` con las siguientes librerías core:

1.  **`pygame==2.6.1`**:
    *   *Propósito*: Renderizar la interfaz visual 2D del juego.
    *   *Justificación*: Permite dibujar sprites, manejar entradas de teclado en tiempo real y controlar el reloj de cuadros por segundo (FPS). Es liviana y fácil de desacoplar de la lógica del juego.
2.  **`gymnasium==1.2.3`** (anteriormente OpenAI Gym):
    *   *Propósito*: Definir la envoltura estandarizada (Wrapper) para el entrenamiento de RL.
    *   *Justificación*: Estandariza los métodos `reset()` y `step()`, y define formalmente el espacio de observaciones (`Box`) y acciones (`Discrete`).
3.  **`stable_baselines3==2.8.0`**:
    *   *Propósito*: Proveer implementaciones robustas de algoritmos de RL, específicamente PPO (Proximal Policy Optimization).
    *   *Justificación*: SB3 es el estándar de la industria para RL estable y libre de bugs de implementación algorítmica.
4.  **`torch==2.12.0.dev...` (PyTorch con CUDA)**:
    *   *Propósito*: Motor de cálculo de tensores y redes neuronales para SB3.
    *   *Justificación*: Permite ejecutar la propagación hacia adelante y hacia atrás tanto en CPU como de manera acelerada en GPUs de arquitectura NVIDIA CUDA.

---

## 2. Cronología de Desarrollo de Lógica

El desarrollo se llevó a cabo en fases modulares incrementales para asegurar la estabilidad:

### Fase 1: Creación del Motor de Juego Puro (`src/game/`)
*   Se construyó la cuadrícula de 26x26 celdas (`mapa.py`) abstrayendo los tipos de bloques tradicionales: Ladrillo destructible, Acero indestructible, Agua intransitable por tanques pero atravesada por balas, Bosques que ocultan unidades y Hielo que provoca deslizamientos.
*   Se modelaron las entidades dinámicas (`entities.py` y `bala.py`) con detección de colisiones AABB (Axis-Aligned Bounding Box) en base a coordenadas de píxeles reales (832x832 de resolución interna).
*   Se programó el `Spawner` (`spawner.py`) para liberar oleadas continuas en base a la cola clásica de 20 tanques enemigos (Basic, Fast, Power, Armor).

### Fase 2: Implementación de Patrones de Diseño
Para estructurar el código y evitar el código espagueti típico en desarrollos de videojuegos se implementaron cuatro patrones:

1.  **Singleton (`Config`)**:
    *   *Problema*: Múltiples clases de física, IA y dibujo necesitaban leer la resolución de celda (32x32), los colores o las velocidades en cada cuadro.
    *   *Solución*: Implementar la clase `Config` con un constructor `__new__` que garantiza que solo exista una instancia del objeto configuración global en toda la memoria del programa.
2.  **Factory Method (`TanqueFactory`, `BalaFactory`, `PowerUpFactory`)**:
    *   *Problema*: La instanciación directa de balas y tanques de diferentes equipos y niveles en distintas partes del código ensuciaba la lógica de juego.
    *   *Solución*: Unificar su creación en métodos estáticos parametrizados. Por ejemplo, `BalaFactory.crear(tanque)` calcula automáticamente las coordenadas de origen basándose en la posición del cañón de la unidad disparadora.
3.  **Observer (`GestorEventos`)**:
    *   *Problema*: El motor principal requería alertar a sistemas independientes cuando ocurría un suceso (ej. el águila muere, un enemigo es destruido o un jugador es golpeado).
    *   *Solución*: Registro de callbacks por eventos. El bucle de juego simplemente emite `'enemigo_muerto'` y los sistemas suscritos (Spawner, HUD, acumuladores de reward) reaccionan de forma asíncrona.
4.  **Strategy (`Renderer`)**:
    *   *Problema*: Si el renderizado gráfico de Pygame estaba embebido en la lógica del juego, entrenar el agente sin pantalla (*headless*) se volvía imposible.
    *   *Solución*: Aislar el dibujo en la clase `Renderer`. El motor de juego procesa la física pura de números y el renderizador solo dibuja el estado en pantalla si se le llama explícitamente en el modo visual.

---

## 3. Integración de Gymnasium y Reinforcement Learning

Una vez que el motor de juego fue jugable por humanos (`main.py`), se construyó el puente hacia el RL:
*   Se definió `BattleCityEnv` mapeando el estado de la cuadrícula a un vector plano de 44 elementos que representa las distancias relativas más críticas y el terreno alrededor del tanque.
*   Se formularon las funciones de recompensa especializadas para el Agresivo y Defensivo, permitiendo entrenar sub-comportamientos específicos en lugar de intentar aprender todo el juego completo en una sola red.
