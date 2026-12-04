# training/entrenar.py
# Script de entrenamiento con PPO — Stable-Baselines3

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
torch.set_num_threads(4)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gymnasium as gym
import src.environment

from stable_baselines3 import PPO
from stable_baselines3.common.env_util   import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback,
)
from stable_baselines3.common.monitor import Monitor
from src.game.config import Config

cfg = Config()


class LogCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episodios = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("estado") in ("victoria", "derrota"):
                self.episodios += 1
        if self.num_timesteps % 10000 == 0:
            print(f"  Pasos: {self.num_timesteps:>8} | "
                  f"Episodios: {self.episodios:>5}")
        return True


def entrenar(
    n_entornos:  int = 8,
    total_pasos: int = 1_000_000,
    ruta_modelo: str = "training/modelos/ppo_battlecity",
):
    os.makedirs("training/modelos", exist_ok=True)
    os.makedirs("logs",             exist_ok=True)

    print("=" * 50)
    print("  Battle City RL — Entrenamiento PPO")
    print("=" * 50)
    print(f"  Entornos paralelos : {n_entornos}")
    print(f"  Pasos totales      : {total_pasos:,}")
    print("=" * 50)

    env = make_vec_env("BattleCity-v0", n_envs=n_entornos,
                       monitor_dir="logs/monitor")

    eval_env = Monitor(gym.make("BattleCity-v0"), filename="logs/eval")

    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,
        save_path="training/modelos/checkpoints/",
        name_prefix="ppo_bc",
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="training/modelos/mejor/",
        log_path="logs/eval/",
        eval_freq=20_000,
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )

    log_cb = LogCallback()

    # --- Carga modelo existente o crea uno nuevo ---
    ruta_mejor = "training/modelos/mejor/best_model.zip"
    lr = lambda progress: 3e-4 * (1 - progress) + 1e-5

    if os.path.exists(ruta_mejor):
        print(f"\n  Cargando modelo existente...")
        modelo = PPO.load(
            ruta_mejor,
            env=env,
            device="cpu",
            custom_objects={"learning_rate": lr, "clip_range": 0.2}
        )
        print(f"  Continuando desde checkpoint\n")
    else:
        print(f"\n  Creando modelo nuevo\n")
        modelo = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=lr,
            n_steps=512,
            
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.02,
            verbose=0,
            tensorboard_log="logs/tensorboard/",
            device="cpu",
            policy_kwargs=dict(net_arch=[256, 256])
        )

    print(f"  Dispositivo:  {modelo.device}")
    print(f"  n_steps:      {modelo.n_steps}")
    print(f"  batch_size:   {modelo.batch_size}")
    print("\n  Iniciando entrenamiento...\n")

    modelo.learn(
        total_timesteps=total_pasos,
        callback=[checkpoint_cb, eval_cb, log_cb],
        progress_bar=True,
        reset_num_timesteps=False,  # continúa el contador
    )

    modelo.save(ruta_modelo)
    print(f"\n  Modelo guardado en: {ruta_modelo}.zip")

    env.close()
    eval_env.close()
    return modelo


if __name__ == "__main__":
    entrenar()