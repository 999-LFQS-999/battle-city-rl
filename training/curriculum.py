# training/curriculum.py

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
from assets.maps.nivel_01 import NIVEL_01

MAPA_VACIO = [[0]*26 for _ in range(26)]
MAPA_VACIO[25][13] = 9


def hacer_env(datos_mapa, modo_reward, n_envs, monitor_dir):
    return make_vec_env(
        "BattleCity-v0",
        n_envs=n_envs,
        monitor_dir=monitor_dir,
        env_kwargs={"datos_mapa": datos_mapa, "modo_reward": modo_reward}
    )


def hacer_eval(datos_mapa, modo_reward, log_path):
    os.makedirs(log_path, exist_ok=True)
    return Monitor(
        gym.make("BattleCity-v0",
                 datos_mapa=datos_mapa,
                 modo_reward=modo_reward),
        filename=os.path.join(log_path, "eval")
    )


def entrenar(modelo, env, eval_env, save_path, pasos):
    os.makedirs(save_path, exist_ok=True)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=save_path,
        eval_freq=20_000,
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )
    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,
        save_path=os.path.join(save_path, "checkpoints"),
        name_prefix="curriculum",
        verbose=1,
    )
    modelo.set_env(env)
    modelo.learn(
        total_timesteps=pasos,
        callback=[eval_cb, checkpoint_cb],
        progress_bar=True,
        reset_num_timesteps=False,
    )
    modelo.save(os.path.join(save_path, "final"))
    env.close()
    eval_env.close()
    return modelo


if __name__ == "__main__":
    print("=" * 50)
    print("  Curriculum Learning v2")
    print("=" * 50)

    # --- FASE A: movimiento en mapa vacío ---
    print("\n  FASE A — movimiento (200k pasos)")
    env_a     = hacer_env(MAPA_VACIO, "movimiento", 8, "logs/monitorA")
    eval_a    = hacer_eval(MAPA_VACIO, "movimiento", "logs/evalA")
    modelo    = PPO(
        "MlpPolicy", env_a,
        learning_rate=lambda p: 3e-4*(1-p)+1e-5,
        n_steps=512, batch_size=256, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.05, verbose=0, device="cpu",
        tensorboard_log="logs/tensorboard/",
        policy_kwargs=dict(net_arch=[256, 256])
    )
    modelo = entrenar(modelo, env_a, eval_a,
                      "training/modelos/faseA", 200_000)
    print("  FASE A completada")

    # --- FASE B: completo en mapa real ---
    print("\n  FASE B — completo (1M pasos)")
    env_b  = hacer_env(NIVEL_01, "completo", 8, "logs/monitorB")
    eval_b = hacer_eval(NIVEL_01, "completo", "logs/evalB")
    modelo = entrenar(modelo, env_b, eval_b,
                      "training/modelos/faseB", 1_000_000)
    print("  FASE B completada")

    print("\n  Modelo final: training/modelos/faseB/final.zip")