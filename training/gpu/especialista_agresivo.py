# training/gpu/especialista_agresivo.py
# Script de entrenamiento en GPU para el Especialista Agresivo (Cazador)
# Optimizado para procesadores multinúcleo (i7-14700HX) y GPU RTX 5050

import sys
import os
# Añade el directorio principal al PATH para importar los módulos de 'src' correctamente
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
# Configuramos la paralelización de CPU para la recolección de datos
torch.set_num_threads(4)
os.environ["OMP_NUM_THREADS"] = "4" # Limita OpenMP a 4 hilos para evitar saturar la CPU durante el entrenamiento
os.environ["MKL_NUM_THREADS"] = "4" # que es mkl y openmp? son librerías de paralelización que pueden usar múltiples núcleos de CPU. Al limitar el número de hilos, evitamos que el entrenamiento monopolice toda la capacidad de la CPU, permitiendo que el sistema siga siendo responsivo y evitando cuellos de botella por exceso de paralelización.

import gymnasium as gym
import src.environment

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env # 
from stable_baselines3.common.monitor import Monitor #
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback # 

# RUTAS DE ENTRADA (Baselines del entrenamiento en CPU)
RUTA_CPU_AGRESIVO = "training/modelos/agresivo/best_model.zip"
RUTA_CPU_GENERAL  = "training/modelos/general/best_model.zip"

# RUTAS DE SALIDA Y CHECKPOINT (Entrenamiento en GPU)
RUTA_GPU_AGRESIVO = "training/modelos_gpu/agresivo/best_model.zip"


def entrenar(total_pasos: int = 1_500_000, n_envs: int = 16, desde_cero: bool = False):
    # Asegura la existencia de las carpetas de salida específicas de la GPU
    os.makedirs("training/modelos_gpu/agresivo", exist_ok=True)
    os.makedirs("logs/gpu/agresivo", exist_ok=True)

    print("=" * 60)
    print("  Especialista AGRESIVO — Entrenamiento en GPU (RTX 5050)")
    print("=" * 60)
    print(f"  Entornos en paralelo : {n_envs}")
    print(f"  Pasos de entrenamiento: {total_pasos:,}")
    print("=" * 60)

    # 1. Entorno de entrenamiento vectorizado usando la envoltura Agresiva
    # (El reward de este entorno prioriza las bajas y penaliza quedarse quieto)
    env = make_vec_env("BattleCityAgresivoGPU-v0", n_envs=n_envs,
                            monitor_dir="logs/gpu/agresivo/monitor")
    
    # 2. Entorno de evaluación individual de control
    eval_env = Monitor(gym.make("BattleCityAgresivoGPU-v0"),
                       filename="logs/gpu/agresivo/eval")

    # 3. Callback de evaluación periódica para guardar el mejor modelo agresivo
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="training/modelos_gpu/agresivo/",
        log_path="logs/gpu/agresivo/",
        eval_freq=20_000,
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )

    # 4. Callback de checkpoints periódicos
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path="training/modelos_gpu/agresivo/checkpoints/",
        name_prefix="agresivo_gpu",
        verbose=1,
    )

    # Tasa de aprendizaje decreciente linealmente
    lr = lambda p: 3e-4 * (1 - p) + 1e-5

    # 5. ESTRATEGIA DE CARGA (Transfer Learning o Desde Cero)
    # Buscamos en el siguiente orden para continuar el entrenamiento:
    #   1. Iniciar desde cero si se solicita explicitamente.
    #   2. El modelo GPU agresivo ya existente (si el entrenamiento fue pausado).
    #   3. El modelo CPU agresivo previo (para dar el salto a GPU).
    #   4. El modelo CPU general básico (si nunca se entrenó agresivo antes).
    #   5. Creación de una red nueva desde cero.
    if desde_cero:
        print("\n  [-] Iniciando entrenamiento DESDE CERO (exploración completa)...")
        modelo = PPO(
            "MlpPolicy", 
            env,
            learning_rate=lr,
            n_steps=512, 
            batch_size=256, 
            n_epochs=10,
            gamma=0.99, 
            gae_lambda=0.95, 
            clip_range=0.2,
            ent_coef=0.03, 
            verbose=0, 
            device="cuda",  # <--- SE ACTIVA TU GPU RTX 5050
            tensorboard_log="logs/gpu/tensorboard/",
            policy_kwargs=dict(net_arch=[256, 256])
        )
    elif os.path.exists(RUTA_GPU_AGRESIVO):
        print("\n  [+] Cargando modelo agresivo de GPU existente para continuar...")
        modelo = PPO.load(
            RUTA_GPU_AGRESIVO, 
            env=env, 
            device="cuda",  # <--- SE ACTIVA TU GPU RTX 5050
            custom_objects={"learning_rate": lr, "clip_range": 0.2}
        )
    elif os.path.exists(RUTA_CPU_AGRESIVO):
        print("\n  [+] Cargando modelo agresivo base de CPU para continuar en GPU...")
        modelo = PPO.load(
            RUTA_CPU_AGRESIVO, 
            env=env, 
            device="cuda",  # <--- SE ACTIVA TU GPU RTX 5050
            custom_objects={"learning_rate": lr, "clip_range": 0.2}
        )
    elif os.path.exists(RUTA_CPU_GENERAL):
        print("\n  [+] Cargando modelo general base de CPU para iniciar entrenamiento agresivo en GPU...")
        modelo = PPO.load(
            RUTA_CPU_GENERAL, 
            env=env, 
            device="cuda",  # <--- SE ACTIVA TU GPU RTX 5050
            custom_objects={"learning_rate": lr, "clip_range": 0.2}
        )
    else:
        print("\n  [-] No se detectaron modelos pre-entrenados. Creando red nueva...")
        modelo = PPO(
            "MlpPolicy", 
            env,
            learning_rate=lr,
            n_steps=512, 
            batch_size=256, 
            n_epochs=10,
            gamma=0.99, 
            gae_lambda=0.95, 
            clip_range=0.2,
            ent_coef=0.03, 
            verbose=0, 
            device="cuda",  # <--- SE ACTIVA TU GPU RTX 5050
            tensorboard_log="logs/gpu/tensorboard/",
            policy_kwargs=dict(net_arch=[256, 256])
        )

    print(f"  Dispositivo de Red Neuronal: {modelo.device}")
    print("\n  Iniciando entrenamiento agresivo en GPU...\n")

    # 6. INICIA APRENDIZAJE
    modelo.learn(
        total_timesteps=total_pasos,
        callback=[eval_cb, checkpoint_cb],
        progress_bar=True,
        reset_num_timesteps=False,
    )

    # Guarda el modelo de salida
    modelo.save("training/modelos_gpu/agresivo/final")
    print("\n  [OK] Modelo agresivo de GPU guardado exitosamente.")
    
    env.close()
    eval_env.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Entrenamiento del Especialista Agresivo en GPU")
    parser.add_argument("--scratch", action="store_true", help="Iniciar entrenamiento desde cero (sin cargar modelos previos)")
    parser.add_argument("--steps", type=int, default=1500000, help="Número total de pasos de entrenamiento")
    args = parser.parse_args()
    
    entrenar(total_pasos=args.steps, desde_cero=args.scratch)
