# training/gpu/entrenar.py
# Script de entrenamiento en GPU para el Modelo General de Battle City RL
# Optimizado para procesadores multinúcleo (i7-14700HX) y GPU RTX 5050

import sys
import os
# Añade el directorio principal al PATH de Python para poder importar 'src' correctamente
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
# Configuramos PyTorch para usar múltiples hilos al recolectar datos en CPU.
# Tu i7-14700HX tiene 28 hilos; asignamos 4 hilos por entorno de simulación para optimizar.
torch.set_num_threads(4)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gymnasium as gym
import src.environment

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback,
)
from stable_baselines3.common.monitor import Monitor
from src.game.config import Config

cfg = Config()

# ==============================================================================
# LOG CALLBACK: Monitorea el progreso del entrenamiento imprimiendo estadísticas
# ==============================================================================
class LogCallback(BaseCallback):
    """
    Callback personalizado que intercepta el flujo de entrenamiento para llevar
    un registro claro de cuántos episodios y pasos se han completado.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episodios = 0

    def _on_step(self) -> bool:
        # Recorre la información devuelta por todos los entornos paralelos
        for info in self.locals.get("infos", []):
            # Si un entorno finalizó con victoria o derrota, sumamos un episodio completado
            if info.get("estado") in ("victoria", "derrota"):
                self.episodios += 1
        
        # Imprime el progreso acumulado cada 10,000 pasos de entrenamiento
        if self.num_timesteps % 10000 == 0:
            print(f"  [GPU] Pasos: {self.num_timesteps:>8} | Episodios: {self.episodios:>5}")
        return True


# ==============================================================================
# FUNCIÓN PRINCIPAL DE ENTRENAMIENTO
# ==============================================================================
def entrenar(
    # n_entornos: Número de simulaciones simultáneas del juego.
    # Dado que tienes el i7-14700HX con 28 hilos, subimos a 16 entornos en paralelo
    # para acelerar masivamente la recolección de experiencias (rollouts).
    n_entornos:  int = 16,
    total_pasos: int = 1_500_000,
    # Ruta de guardado en la nueva carpeta destinada exclusivamente a modelos GPU
    ruta_modelo: str = "training/modelos_gpu/general/best_model",
    desde_cero: bool = False,
):
    # Garantiza que existan los directorios de salida para evitar errores de escritura
    os.makedirs("training/modelos_gpu/general", exist_ok=True)
    os.makedirs("training/modelos_gpu/checkpoints", exist_ok=True)
    os.makedirs("logs/gpu/monitor", exist_ok=True)

    print("=" * 60)
    print("  Battle City RL — Entrenamiento en GPU (RTX 5050)")
    print("=" * 60)
    print(f"  Entornos paralelos (CPU Cores): {n_entornos}")
    print(f"  Pasos totales programados     : {total_pasos:,}")
    print(f"  Dispositivo CUDA Disponible    : {torch.cuda.is_available()}")
    print("=" * 60)

    # 1. Creamos entornos vectorizados paralelos.
    # Se ejecutan de forma independiente en CPU para juntar experiencias en lotes.
    env = make_vec_env("BattleCityGPU-v0", n_envs=n_entornos, monitor_dir="logs/gpu/monitor")

    # 2. Entorno individual para evaluar periódicamente la calidad del agente.
    eval_env = Monitor(gym.make("BattleCityGPU-v0"), filename="logs/gpu/eval")

    # 3. Guardado periódico de seguridad (checkpoints) cada 50,000 pasos.
    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,
        save_path="training/modelos_gpu/checkpoints/",
        name_prefix="ppo_bc_gpu",
        verbose=1,
    )

    # 4. Callback de evaluación: Prueba el agente de forma determinista cada 20,000 pasos
    # y guarda el mejor modelo obtenido hasta el momento.
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="training/modelos_gpu/general/",
        log_path="logs/gpu/eval/",
        eval_freq=20_000,
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )

    log_cb = LogCallback()

    # 5. Definición del Learning Rate (Tasa de Aprendizaje Dinámica)
    # Comienza en 3e-4 (rápido) y decae linealmente a 1e-5 (lento/fino) a medida que progresa.
    lr = lambda progress: 3e-4 * (1 - progress) + 1e-5

    # 6. DEFINICIÓN DE RUTAS BASE
    # Cargamos el modelo base entrenado en CPU para continuar el aprendizaje en GPU.
    # Esto asegura que NO perdamos el progreso previo.
    ruta_base_cpu = "training/modelos/general/best_model.zip"
    ruta_base_gpu = "training/modelos_gpu/general/best_model.zip"

    # Verificamos si ya existe un entrenamiento en GPU previo para continuar desde allí.
    # Si no, cargamos el baseline de la CPU. Si tampoco existe, creamos un modelo de cero.
    if desde_cero:
        print(f"\n  [-] Iniciando entrenamiento DESDE CERO (exploración completa)...")
        modelo = PPO(
            policy="MlpPolicy",    # Red Neuronal de Perceptrón Multicapa (MLP)
            env=env,
            learning_rate=lr,
            n_steps=512,            # Pasos que recopila cada entorno antes de actualizar la red (16 envs * 512 = 8192 pasos por lote)
            batch_size=256,         # Tamaño de sub-lotes para el gradiente
            n_epochs=10,            # Épocas de optimización por lote
            gamma=0.99,             # Factor de descuento (importancia de recompensas futuras)
            gae_lambda=0.95,        # Parámetro para la estimación de ventajas
            clip_range=0.2,         # Límite de actualización de PPO para estabilidad
            ent_coef=0.02,          # Coeficiente de entropía (fomenta la exploración inicial)
            verbose=0,
            tensorboard_log="logs/gpu/tensorboard/",
            device="cuda",          # Habilita tu GPU RTX 5050 para procesar tensores en paralelo
            # DETALLES DE LA RED NEURONAL:
            # - ENTRADA: 48 neuronas del vector de observaciones (estado del juego en GPU)
            # - CAPAS OCULTAS: net_arch=[256, 256] -> Red con dos capas densas consecutivas de 256 neuronas.
            #   * Rama Actor (Política): Input -> Capa Densa 256 (ReLU) -> Capa Densa 256 (ReLU) -> Capa de Salida (6 acciones con Softmax)
            #   * Rama Crítico (Valor): Input -> Capa Densa 256 (ReLU) -> Capa Densa 256 (ReLU) -> Salida (1 valor continuo V(s))
            policy_kwargs=dict(net_arch=[256, 256])
        )
    elif os.path.exists(ruta_base_gpu):
        print(f"\n  [+] Continuando entrenamiento desde checkpoint GPU existente...")
        modelo = PPO.load(
            ruta_base_gpu,
            env=env,
            device="cuda",  # <--- HABILITA TU RTX 5050 GPU PARA EL APRENDIZAJE
            custom_objects={"learning_rate": lr, "clip_range": 0.2}
        )
    elif os.path.exists(ruta_base_cpu):
        print(f"\n  [+] Cargando modelo base de CPU para iniciar entrenamiento en GPU...")
        modelo = PPO.load(
            ruta_base_cpu,
            env=env,
            device="cuda",  # <--- HABILITA TU RTX 5050 GPU PARA EL APRENDIZAJE
            custom_objects={"learning_rate": lr, "clip_range": 0.2}
        )
    else:
        print(f"\n  [-] No se encontraron modelos previos. Creando red neuronal nueva...")
        modelo = PPO(
            policy="MlpPolicy",    # Red Neuronal de Perceptrón Multicapa (MLP)
            env=env,
            learning_rate=lr,
            n_steps=512,            # Pasos que recopila cada entorno antes de actualizar la red (16 envs * 512 = 8192 pasos por lote)
            batch_size=256,         # Tamaño de sub-lotes para el gradiente
            n_epochs=10,            # Épocas de optimización por lote
            gamma=0.99,             # Factor de descuento (importancia de recompensas futuras)
            gae_lambda=0.95,        # Parámetro para la estimación de ventajas
            clip_range=0.2,         # Límite de actualización de PPO para estabilidad
            ent_coef=0.02,          # Coeficiente de entropía (fomenta la exploración inicial)
            verbose=0,
            tensorboard_log="logs/gpu/tensorboard/",
            device="cuda",          # Habilita tu GPU RTX 5050 para procesar tensores en paralelo
            # DETALLES DE LA RED NEURONAL:
            # - ENTRADA: 48 neuronas del vector de observaciones (estado del juego en GPU)
            # - CAPAS OCULTAS: net_arch=[256, 256] -> Red con dos capas densas consecutivas de 256 neuronas.
            #   * Rama Actor (Política): Input -> Capa Densa 256 (ReLU) -> Capa Densa 256 (ReLU) -> Capa de Salida (6 acciones con Softmax)
            #   * Rama Crítico (Valor): Input -> Capa Densa 256 (ReLU) -> Capa Densa 256 (ReLU) -> Salida (1 valor continuo V(s))
            policy_kwargs=dict(net_arch=[256, 256])
        )

    print(f"  Dispositivo de Red Neuronal: {modelo.device}")
    print("\n  Iniciando proceso en GPU...\n")

    # 7. INICIAR APRENDIZAJE
    modelo.learn(
        total_timesteps=total_pasos,
        callback=[checkpoint_cb, eval_cb, log_cb],
        progress_bar=True,
        reset_num_timesteps=False,  # Mantiene el contador global acumulado
    )

    # Guarda el archivo final en la carpeta GPU
    modelo.save(ruta_modelo)
    print(f"\n  [OK] Modelo final guardado en: {ruta_modelo}.zip")

    env.close()
    eval_env.close()
    return modelo


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Entrenamiento del Modelo General en GPU")
    parser.add_argument("--scratch", action="store_true", help="Iniciar entrenamiento desde cero (sin cargar modelos previos)")
    parser.add_argument("--steps", type=int, default=1500000, help="Número total de pasos de entrenamiento")
    args = parser.parse_args()
    
    entrenar(total_pasos=args.steps, desde_cero=args.scratch)
