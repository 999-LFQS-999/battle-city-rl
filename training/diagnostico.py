# training/diagnostico.py
# Evalúa el modelo actual en cada micro-entorno de diagnóstico

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
torch.set_num_threads(4)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
import gymnasium as gym
import src.environment
import numpy as np
from stable_baselines3 import PPO


def evaluar_en_mapa(modelo, nombre_mapa, n_episodios=10):
    model_obs_size = modelo.observation_space.shape[0] if hasattr(modelo, "observation_space") else 44
    env = gym.make("BattleCityDx-" + nombre_mapa + "-v0", obs_size=model_obs_size)

    kills_total          = 0
    ladrillos_total      = 0
    frames_quieto_total  = 0
    balas_total          = 0
    rewards_ep           = []
    pasos_ep             = []
    acciones             = {0:0,1:0,2:0,3:0,4:0,5:0}

    for ep in range(n_episodios):
        obs, info = env.reset()
        done = False
        reward_ep = 0
        pasos = 0

        while not done:
            accion, _ = modelo.predict(obs, deterministic=True)
            acciones[int(accion)] += 1
            obs, r, done, _, info = env.step(accion)
            reward_ep += r
            pasos += 1

        diag = info.get("diagnostico", {})
        kills_total         += diag.get("kills", 0)
        ladrillos_total     += diag.get("ladrillos_destruidos", 0)
        frames_quieto_total += diag.get("frames_quieto_total", 0)
        balas_total         += diag.get("balas_disparadas", 0)
        rewards_ep.append(reward_ep)
        pasos_ep.append(pasos)

    env.close()

    total_acc = sum(acciones.values()) or 1
    nombres   = {0:"quieto",1:"arriba",2:"derecha",3:"abajo",4:"izquierda",5:"disparar"}

    print("  " + "─"*48)
    print("  MAPA: " + nombre_mapa.upper())
    print("  " + "─"*48)
    print("  Kills/ep:          " + str(round(kills_total/n_episodios, 2)))
    print("  Ladrillos/ep:      " + str(round(ladrillos_total/n_episodios, 2)))
    print("  Reward promedio:   " + str(round(np.mean(rewards_ep), 2)))
    print("  Pasos promedio:    " + str(round(np.mean(pasos_ep), 0)))
    print("  Balas/ep:          " + str(round(balas_total/n_episodios, 1)))
    print("  Frames quieto/ep:  " + str(round(frames_quieto_total/n_episodios, 1)))
    print()

    # Distribución de acciones
    for a, n in acciones.items():
        barra = "█" * int(n/total_acc*30)
        pct   = round(n/total_acc*100, 1)
        print("    " + nombres[a].ljust(10) + str(pct).rjust(5) + "% " + barra)
    print()

    return {
        "kills":     kills_total/n_episodios,
        "ladrillos": ladrillos_total/n_episodios,
        "reward":    float(np.mean(rewards_ep)),
        "disparar":  acciones[5]/total_acc*100,
    }


def main(ruta_modelo="training/modelos/general/best_model"):
    print()
    print("=" * 52)
    print("  DIAGNÓSTICO DE AGENTE — BATTLE CITY RL")
    print("=" * 52)
    print("  Modelo: " + ruta_modelo)
    print()

    modelo = PPO.load(ruta_modelo, device="cpu")

    mapas = [
        "muro_frontal",
        "corredor_vertical",
        "defensa_aguila",
        "campo_abierto",
        "laberinto",
    ]

    resultados = {}
    for mapa in mapas:
        resultados[mapa] = evaluar_en_mapa(modelo, mapa, n_episodios=5)

    # Resumen comparativo
    print("=" * 52)
    print("  RESUMEN COMPARATIVO")
    print("=" * 52)
    print("  " + "MAPA".ljust(22) + "KILLS  LADRILLOS  DISPARAR%")
    print("  " + "─"*48)
    for mapa, r in resultados.items():
        print("  " + mapa[:20].ljust(22) +
              str(round(r["kills"],1)).rjust(5) +
              str(round(r["ladrillos"],1)).rjust(11) +
              str(round(r["disparar"],1)).rjust(10) + "%")
    print()

    # Diagnóstico automático
    print("=" * 52)
    print("  DIAGNÓSTICO AUTOMÁTICO")
    print("=" * 52)

    r_muro = resultados["muro_frontal"]
    r_corr = resultados["corredor_vertical"]
    r_def  = resultados["defensa_aguila"]
    r_lab  = resultados["laberinto"]

    if r_muro["ladrillos"] < 1:
        print("  [!] No destruye ladrillos para alcanzar enemigos")
    else:
        print("  [OK] Destruye ladrillos para alcanzar enemigos")

    if r_corr["kills"] < 1:
        print("  [!] No dispara con línea de visión clara")
    else:
        print("  [OK] Dispara con línea de visión clara")

    if r_def["kills"] < 2:
        print("  [!] Defensa del águila insuficiente")
    else:
        print("  [OK] Defiende el águila activamente")

    if r_lab["kills"] < 1:
        print("  [!] Se atasca en el laberinto")
    else:
        print("  [OK] Navega el laberinto correctamente")

    print()


if __name__ == "__main__":
    main()