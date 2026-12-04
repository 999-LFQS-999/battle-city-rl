# avances_secuencia_documentacion_general/17_secuencia_entrenamiento_completo.py
"""
DOCUMENTO DE SECUENCIA DE CÓDIGO COMPLETO (BATTLE CITY RL)
-----------------------------------------------------------
Este archivo contiene la recreación en secuencia de toda la lógica del entorno,
los especialistas, el curriculum learning y el pipeline de entrenamiento del proyecto.
Sirve como guía de referencia del flujo de ejecución de los modelos de Aprendizaje por Refuerzo (RL).
"""

import os
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch

# stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

# =====================================================================
# 1. CONFIGURACIÓN DEL SISTEMA (d:/Projects/BattleCityRL/src/game/config.py)
# =====================================================================
class Config:
    """Clase Singleton que centraliza los parámetros del juego y entrenamiento."""
    def __init__(self):
        self.ANCHO_MAPA = 26
        self.ALTO_MAPA = 26
        self.TAM_CELDA = 32
        self.FPS = 30
        
        # Rutas de almacenamiento de modelos
        self.RUTA_CPU_AGRESIVO = "training/modelos/agresivo/best_model"
        self.RUTA_CPU_DEFENSIVO = "training/modelos/defensivo/best_model"
        self.RUTA_GPU_AGRESIVO = "training/modelos_gpu/agresivo/best_model"
        self.RUTA_GPU_DEFENSIVO = "training/modelos_gpu/defensivo/best_model"
        self.USAR_GPU_MODELOS = False


# =====================================================================
# 2. ENTORNO BASE (d:/Projects/BattleCityRL/src/environment/battle_city_env.py)
# =====================================================================
class BattleCityEnv(gym.Env):
    """
    Entorno base Gymnasium para Battle City. Mapea la lógica interna del
    motor de simulación (Juego) en observaciones, acciones y recompensas de RL.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None, datos_mapa=None, modo_reward="completo", 
                 multimap=False, umbral_precision=False, obs_size=44, random_spawns=False):
        super().__init__()
        self.render_mode = render_mode
        self.datos_mapa = datos_mapa
        self.modo_reward = modo_reward
        self.multimap = multimap
        self.umbral_precision = umbral_precision
        self.obs_size = obs_size
        self.random_spawns = random_spawns
        
        # Espacio de acciones discretas de longitud 6:
        # 0: Quieto, 1: Arriba, 2: Derecha, 3: Abajo, 4: Izquierda, 5: Disparar
        self.action_space = spaces.Discrete(6)
        
        # Espacio de observaciones continuo normalizado entre -1.0 y 1.0
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_size,), dtype=np.float32
        )
        
        self.juego = None
        self._frames_quieto = 0
        self._puntos_anterior = 0
        self._vidas_anterior = 3

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Inicializa una nueva instancia del motor lógico en cada reset
        # self.juego = Juego(self.datos_mapa, random_spawns=self.random_spawns)
        self._frames_quieto = 0
        self._puntos_anterior = 0
        self._vidas_anterior = 3
        
        obs = self._obtener_observacion()
        info = self._obtener_info()
        return obs, info

    def step(self, accion: int):
        # 1. Ejecutar acción en el motor lógico
        # self.juego.jugador.cambiar_direccion_o_mover(accion)
        # self.juego.step() # Avanza 1 frame de simulación física y colisiones
        
        # 2. Obtener nuevo estado
        obs = self._obtener_observacion()
        
        # 3. Calcular Recompensa (Reward Shaping)
        reward = self._calcular_recompensa(accion)
        
        # 4. Determinar si el episodio ha terminado
        done = False # done = self.juego.game_over o self.juego.victoria
        truncated = False
        
        info = self._obtener_info()
        return obs, reward, done, truncated, info

    def _obtener_observacion(self):
        """Construye el vector de observación de 44 variables normalizadas."""
        obs = np.zeros(self.obs_size, dtype=np.float32)
        # [0-2]: Jugador X, Jugador Y, Dirección
        # [3-14]: Hasta 4 tanques enemigos (X, Y, Dir)
        # [15-23]: Hasta 3 proyectiles activos (X, Y, Dir)
        # [24-27]: Alineación de disparo, vidas, nivel de poder
        # [28-35]: Obstáculos en las 8 celdas adyacentes
        # [36-37]: Dirección y distancia al Águila
        # [38-41]: Dirección al enemigo más cercano
        # [42-43]: Peligro de proyectil enemigo
        return np.clip(obs, -1.0, 1.0)

    def _calcular_recompensa(self, accion):
        """Calcula el refuerzo según la fase de entrenamiento."""
        reward = 0.0
        
        # Modo de movimiento básico (Fase A del Curriculum)
        if self.modo_reward == "movimiento":
            if accion != 0:
                reward += 0.02  # Premiar el movimiento activo
            # Distancia al enemigo
            # reward += 0.99 * (distancia_anterior - distancia_actual)
            return reward

        # Modo completo de combate (Fase B)
        # - Premiar destrucción de enemigos
        # - Penalizar pérdida de vidas
        # - Penalizar inactividad (quedarse quieto)
        if accion == 0:
            self._frames_quieto += 1
        else:
            self._frames_quieto = 0
            
        if self._frames_quieto > 20:
            reward -= 0.05
        if self._frames_quieto > 60:
            reward -= 0.25
            
        return reward

    def _obtener_info(self):
        return {
            "puntuacion": self._puntos_anterior,
            "vidas": self._vidas_anterior,
            "enemigos_eliminados": 0
        }


# =====================================================================
# 3. ESPECIALISTAS (Inherited from BattleCityEnv)
# =====================================================================

# --- A. AGRESIVO (d:/Projects/BattleCityRL/src/environment/especialistas/env_agresivo.py) ---
class EnvAgresivo(BattleCityEnv):
    """Especialista en ataque y caza activa de tanques enemigos."""
    def __init__(self, **kwargs):
        # Asegurar parámetros propios
        kwargs.setdefault("modo_reward", "completo")
        super().__init__(**kwargs)

    def _calcular_recompensa(self, accion):
        reward = super()._calcular_recompensa(accion)
        
        # 1. Bono de daño continuo (+0.3 por impacto de bala sin muerte)
        # 2. Multiplicadores de bajas según el tipo de tanque:
        #    Básico: +5.0, Rápido: +6.0, Poderoso: +7.0, Blindado: +8.0
        # 3. Penalizaciones por evasión tardía de proyectiles
        return reward


# --- B. DEFENSIVO (d:/Projects/BattleCityRL/src/environment/especialistas/env_defensivo.py) ---
class EnvDefensivo(BattleCityEnv):
    """Especialista en protección del águila y la base en la zona inferior."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _calcular_recompensa(self, accion):
        reward = super()._calcular_recompensa(accion)
        
        # 1. Incentivo por posición estratégica (Semicírculo protector):
        #    Si el agente está posicionado enfrente/lados de la base (filas 21-23, col 11-15):
        #    reward += 0.05 por frame
        # 2. Penalización si se aleja del águila sin combatir:
        #    reward -= 0.05
        # 3. Pérdida Crítica: Si la base es destruida:
        #    reward -= 10.0 (Derrota instantánea)
        return reward


# --- C. ENEMIGO (d:/Projects/BattleCityRL/src/environment/especialistas/env_enemigo.py) ---
class EnvEnemigo(gym.Env):
    """
    Agente que controla las oleadas enemigas (Tanques Rojos).
    Objetivo: Destruir el Águila y eliminar a los defensores (P1 y P2).
    """
    def __init__(self, render_mode=None, datos_mapa=None, umbral_precision=False, 
                 obs_size=44, random_spawns=False):
        super().__init__()
        self.render_mode = render_mode
        self.datos_mapa = datos_mapa
        self.obs_size = obs_size
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.obs_size,), dtype=np.float32)

    def step(self, accion):
        # Ejecutar acción sobre el spawner enemigo
        # Retorna recompensa por:
        # - Aproximarse a la base aliada (+0.2)
        # - Destruir el águila (+20.0)
        # - Matar jugadores aliados (+10.0)
        # - Penalización por morir (-5.0)
        return np.zeros(self.obs_size), 0.0, False, False, {}


# --- D. PVP COORDINADOR (d:/Projects/BattleCityRL/src/environment/especialistas/env_pvp.py) ---
class EnvPvP(gym.Env):
    """
    Entorno PvP Asimétrico multijugador. El agente evaluado es el COORDINADOR.
    Modula en tiempo real la acción del Agresivo (P1) y Defensivo (P2) cargando
    sus políticas PPO pre-entrenadas.
    """
    def __init__(self, render_mode=None, datos_mapa=None, umbral_precision=False, 
                 obs_size=48, random_spawns=False):
        super().__init__()
        self.render_mode = render_mode
        self.datos_mapa = datos_mapa
        self.obs_size = obs_size
        
        # Cargar los especialistas entrenados de forma interna
        # self.modelo_agresivo = PPO.load("training/modelos/agresivo/best_model", device="cpu")
        # self.modelo_defensivo = PPO.load("training/modelos/defensivo/best_model", device="cpu")
        
        # El coordinador decide la estrategia general:
        # 0: Modo Normal, 1: Agresivo Ataca, 2: Defensivo Repliega
        self.action_space = spaces.Discrete(3)
        
        # Espacio de observaciones: Estado del agresivo + Estado del defensivo (44 + 44 = 88)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(88,), dtype=np.float32)

    def step(self, accion_coordinador):
        # 1. El coordinador decide el modo de comportamiento de P1 y P2
        # 2. Se consultan las predicciones de los modelos cargados en función del modo forzado:
        #    acc_ag, _ = self.modelo_agresivo.predict(obs_agresivo)
        #    acc_def, _ = self.modelo_defensivo.predict(obs_defensivo)
        # 3. Se inyectan las acciones físicas en el juego
        # 4. Recompensa conjunta orientada al trabajo en equipo
        return np.zeros(88), 0.0, False, False, {}


# =====================================================================
# 4. PIPELINE DE ENTRENAMIENTO Y CURRICULUM LEARNING (training/curriculum.py)
# =====================================================================
MAPA_VACIO = [[0]*26 for _ in range(26)]
MAPA_VACIO[25][13] = 9  # Base en la posición inferior clásica

def inicializar_modelo_ppo(env):
    """
    Configura e inicializa el modelo PPO con la Red Neuronal (Actor-Critic).
    
    DETALLES DE LA RED NEURONAL (MlpPolicy):
    - ENTRADA: 44 o 48 neuronas de entrada de acuerdo al espacio de observación del entorno (env.observation_space).
    - CAPAS OCULTAS: net_arch=[256, 256] -> Red con dos capas densas consecutivas de 256 neuronas cada una.
      * Una rama de 2 capas de 256 neuronas procesa la política del Actor.
      * Otra rama idéntica de 2 capas de 256 neuronas procesa la estimación de valor del Crítico.
    - SALIDAS:
      * Actor: 6 neuronas de salida con activación Softmax (representan las 6 acciones posibles de movimiento y disparo).
      * Crítico: 1 neurona de salida lineal (representa el valor esperado de recompensa acumulada, V(s)).
    """
    return PPO(
        "MlpPolicy",            # Tipo de política: Perceptrón Multicapa (MLP)
        env,
        learning_rate=lambda p: 3e-4 * (1.0 - p) + 1e-5,  # Tasa de aprendizaje decreciente lineal
        n_steps=2048,           # Pasos antes de actualizar la red
        batch_size=64,          # Tamaño de minibatch para el optimizador
        n_epochs=10,            # Épocas de entrenamiento por actualización
        gamma=0.99,             # Factor de descuento
        gae_lambda=0.95,        # GAE para estimar ventaja
        clip_range=0.2,         # Rango de clipping surrogate objetivo
        ent_coef=0.01,          # Coeficiente de entropía (exploración)
        verbose=1,
        device="cpu",           # 'cpu' o 'cuda' según disponibilidad
        policy_kwargs=dict(net_arch=[256, 256]) # Red MLP: Actor (Input -> 256 -> 256 -> 6) | Crítico (Input -> 256 -> 256 -> 1)
    )

def entrenar_secuencia_curriculum():
    """Ejecuta de forma secuencial la FASE A y FASE B del Curriculum Learning."""
    print("\n" + "="*50)
    print(" INICIANDO PIPELINE DE CURRICULUM LEARNING ")
    print("="*50)
    
    # -------------------------------------------------------------
    # FASE A: Aprendizaje de movimiento básico en mapa vacío
    # -------------------------------------------------------------
    print("\n>>> FASE A: Entrenando navegación hacia objetivos (200,000 pasos)")
    env_fase_a = make_vec_env(
        "BattleCity-v0",
        n_envs=8,
        monitor_dir="logs/monitorA",
        env_kwargs={"datos_mapa": MAPA_VACIO, "modo_reward": "movimiento"}
    )
    
    eval_fase_a = Monitor(
        gym.make("BattleCity-v0", datos_mapa=MAPA_VACIO, modo_reward="movimiento"),
        filename="logs/evalA/eval"
    )
    
    modelo = inicializar_modelo_ppo(env_fase_a)
    
    # Callbacks de entrenamiento
    eval_cb_a = EvalCallback(
        eval_fase_a,
        best_model_save_path="training/modelos/faseA",
        log_path="training/modelos/faseA",
        eval_freq=20000,
        n_eval_episodes=5,
        deterministic=True,
        verbose=1
    )
    
    # Ejecuta el aprendizaje en la Fase A
    modelo.learn(total_timesteps=200000, callback=[eval_cb_a])
    modelo.save("training/modelos/faseA/final")
    env_fase_a.close()
    eval_fase_a.close()
    print(">>> FASE A COMPLETADA. Modelo guardado.")

    # -------------------------------------------------------------
    # FASE B: Transferencia de aprendizaje a mapa real de juego
    # -------------------------------------------------------------
    print("\n>>> FASE B: Entrenando combate en mapa real (1,000,000 pasos)")
    # Cargar el mapa real (Nivel 1 por defecto)
    mapa_real = [[0]*26 for _ in range(26)] # Se cargaría NIVEL_01
    
    env_fase_b = make_vec_env(
        "BattleCity-v0",
        n_envs=8,
        monitor_dir="logs/monitorB",
        env_kwargs={"datos_mapa": mapa_real, "modo_reward": "completo"}
    )
    
    eval_fase_b = Monitor(
        gym.make("BattleCity-v0", datos_mapa=mapa_real, modo_reward="completo"),
        filename="logs/evalB/eval"
    )
    
    # Carga los pesos entrenados en la Fase A para no empezar desde cero
    modelo_transferido = PPO.load("training/modelos/faseA/best_model", env=env_fase_b, device="cpu")
    
    # Callbacks para la Fase B (con checkpoints periódicos de seguridad)
    eval_cb_b = EvalCallback(
        eval_fase_b,
        best_model_save_path="training/modelos/faseB",
        log_path="training/modelos/faseB",
        eval_freq=25000,
        n_eval_episodes=5,
        deterministic=True,
        verbose=1
    )
    
    checkpoint_cb = CheckpointCallback(
        save_freq=100000,  # Guarda un zip cada 100k pasos de simulación
        save_path="training/modelos/faseB/checkpoints",
        name_prefix="check_curriculum",
        verbose=1
    )
    
    # Ejecuta el aprendizaje extendido
    modelo_transferido.learn(
        total_timesteps=1000000, 
        callback=[eval_cb_b, checkpoint_cb],
        reset_num_timesteps=False # Mantiene el conteo global de pasos
    )
    
    modelo_transferido.save("training/modelos/faseB/final")
    env_fase_b.close()
    eval_fase_b.close()
    print(">>> FASE B COMPLETADA. Modelo final de juego listo.")


if __name__ == "__main__":
    # Simulación conceptual del pipeline
    # Para ejecutar el entrenamiento real: entrenar_secuencia_curriculum()
    print("Estructura de la secuencia de entrenamiento cargada con éxito.")
    print("Puedes ejecutar esta secuencia llamando a la función: 'entrenar_secuencia_curriculum()'.")
