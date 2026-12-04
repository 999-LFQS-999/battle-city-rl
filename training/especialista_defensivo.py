# training/especialista_defensivo.py

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
torch.set_num_threads(4)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import gymnasium as gym
import src.environment

from stable_baselines3 import PPO
from stable_baselines3.common.env_util   import make_vec_env
from stable_baselines3.common.monitor    import Monitor
from stable_baselines3.common.callbacks  import EvalCallback, CheckpointCallback

RUTA_MEJOR   = "training/modelos/defensivo/best_model.zip"
RUTA_GENERAL = "training/modelos/general/best_model.zip"


def entrenar(total_pasos: int = 1_000_000, n_envs: int = 8):
    os.makedirs("training/modelos/defensivo", exist_ok=True)
    os.makedirs("logs/defensivo", exist_ok=True)

    print("=" * 50)
    print("  Especialista DEFENSIVO — Entrenamiento PPO")
    print("=" * 50)

    env      = make_vec_env("BattleCityDefensivo-v0", n_envs=n_envs,
                            monitor_dir="logs/defensivo/monitor")
    eval_env = Monitor(gym.make("BattleCityDefensivo-v0"),
                       filename="logs/defensivo/eval")

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="training/modelos/defensivo/",
        log_path="logs/defensivo/",
        eval_freq=20_000,
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path="training/modelos/defensivo/checkpoints/",
        name_prefix="defensivo",
        verbose=1,
    )

    lr = lambda p: 3e-4 * (1 - p) + 1e-5

    if os.path.exists(RUTA_MEJOR):
        print("\n  Cargando modelo defensivo existente...")
        modelo = PPO.load(RUTA_MEJOR, env=env, device="cpu",
                          custom_objects={"learning_rate": lr, "clip_range": 0.2})
    elif os.path.exists(RUTA_GENERAL):
        print("\n  Cargando modelo general como base...")
        modelo = PPO.load(RUTA_GENERAL, env=env, device="cpu",
                          custom_objects={"learning_rate": lr, "clip_range": 0.2})
    else:
        print("\n  Creando modelo nuevo...")
        modelo = PPO(
            "MlpPolicy", env,
            learning_rate=lr,
            n_steps=512, batch_size=256, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.02, verbose=0, device="cpu",
            tensorboard_log="logs/tensorboard/",
            policy_kwargs=dict(net_arch=[256, 256])
        )

    print("  Dispositivo: " + str(modelo.device))
    print("\n  Iniciando entrenamiento defensivo...\n")

    modelo.learn(
        total_timesteps=total_pasos,
        callback=[eval_cb, checkpoint_cb],
        progress_bar=True,
        reset_num_timesteps=False,
    )

    modelo.save("training/modelos/defensivo/final")
    print("\n  Modelo defensivo guardado.")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    entrenar()