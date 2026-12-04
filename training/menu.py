# training/menu.py
# Menú unificado — visualiza todos los modos y entornos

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

from assets.maps.nivel_01               import NIVEL_01
from assets.maps.niveles                import NIVELES, DESCRIPCIONES
from assets.maps.diagnostico.mapas      import (
    MAPAS_AGRESIVO, MAPAS_DEFENSIVO, MAPAS_ENEMIGO
)

from src.game.config import Config
cfg = Config()

MODELOS_CPU = {
    "general":   "training/modelos/general/best_model",
    "agresivo":  "training/modelos/agresivo/best_model",
    "defensivo": "training/modelos/defensivo/best_model",
    "enemigo":   "training/modelos/enemigo/best_model",
}

MODELOS_GPU = {
    "general":   "training/modelos_gpu/general/best_model",
    "agresivo":  "training/modelos_gpu/agresivo/best_model",
    "defensivo": "training/modelos_gpu/defensivo/best_model",
    "enemigo":   "training/modelos_gpu/enemigo/best_model",
}

NIVELES["nivel_01"] = NIVEL_01


def cargar_modelo(nombre):
    diccionario = MODELOS_GPU if cfg.USAR_GPU_MODELOS else MODELOS_CPU
    ruta = diccionario[nombre]
    if not os.path.exists(ruta + ".zip"):
        ruta_gpu = MODELOS_GPU[nombre]
        if os.path.exists(ruta_gpu + ".zip"):
            ruta = ruta_gpu
        else:
            print("  [!] Modelo no encontrado: " + ruta)
            return None
    return PPO.load(ruta, device="cpu")


def ver_episodios(env_id, modelo_key=None, datos_mapa=None,
                  n_episodios=3, titulo=""):
    print()
    print("=" * 55)
    print("  " + titulo)
    print("=" * 55)

    if cfg.USAR_GPU_MODELOS:
        mapeo_gpu = {
            "BattleCity-v0": "BattleCityGPU-v0",
            "BattleCityAgresivo-v0": "BattleCityAgresivoGPU-v0",
            "BattleCityDefensivo-v0": "BattleCityDefensivoGPU-v0",
            "BattleCityEnemigo-v0": "BattleCityEnemigoGPU-v0",
            "BattleCityPvP-v0": "BattleCityPvPGPU-v0",
        }
        if env_id in mapeo_gpu:
            env_id = mapeo_gpu[env_id]

    kwargs = {"render_mode": "human"}
    if datos_mapa is not None:
        kwargs["datos_mapa"] = datos_mapa
        # Solo agregar multimap si el entorno lo soporta (Agresivo, Defensivo y Base)
        if any(x in env_id for x in ["Agresivo", "Defensivo"]) or env_id in ["BattleCity-v0", "BattleCityGPU-v0"]:
            kwargs["multimap"] = False
        kwargs["random_spawns"] = False

    modelo = cargar_modelo(modelo_key) if modelo_key else None

    # Detectar dinámicamente si el modelo cargado espera 48 variables y pasarlo al entorno
    if modelo is not None and hasattr(modelo, "observation_space"):
        model_obs_size = modelo.observation_space.shape[0]
        kwargs["obs_size"] = model_obs_size

    env    = gym.make(env_id, **kwargs)

    for ep in range(1, n_episodios + 1):
        obs, info = env.reset()
        done=False; r_ep=0; pasos=0

        print("  Episodio " + str(ep) + "...")
        while not done:
            if modelo:
                a, _ = modelo.predict(obs, deterministic=True)
            else:
                a = env.action_space.sample()
            obs, r, done, _, info = env.step(a)
            r_ep += r; pasos += 1

        print("  -> " + str(info.get("estado","?")) +
              " | kills: "  + str(info.get("enemigos_eliminados",0)) +
              " | puntos: " + str(info.get("puntuacion",0)) +
              " | reward: " + str(round(r_ep,1)) +
              " | pasos: "  + str(pasos))

    env.close()


def seleccionar_nivel():
    print()
    print("  Selecciona el nivel:")
    claves_niveles = list(DESCRIPCIONES.keys())
    for idx, k in enumerate(claves_niveles, start=1):
        print(f"  {idx}. {k.replace('_', ' ').upper()} — {DESCRIPCIONES[k]}")
    
    op = input(f"  Nivel (1-{len(claves_niveles)}): ").strip()
    try:
        op_idx = int(op) - 1
        if 0 <= op_idx < len(claves_niveles):
            nivel_key = claves_niveles[op_idx]
            return NIVELES.get(nivel_key, NIVEL_01)
    except ValueError:
        pass
    
    print("  [!] Selección no válida. Usando Nivel 1 por defecto.")
    return NIVELES.get("nivel_01", NIVEL_01)


def menu():
    # Preguntar al usuario si desea visualizar la versión CPU o GPU
    print()
    print("╔══════════════════════════════════════════╗")
    print("║   SELECCIONAR FUENTE DE MODELOS          ║")
    print("╠══════════════════════════════════════════╣")
    print("║  1. Modelos entrenados en CPU (Original) ║")
    print("║  2. Modelos entrenados en GPU (Nuevos)   ║")
    print("╚══════════════════════════════════════════╝")
    op_tipo = input("  Opción (default 1): ").strip()
    cfg.USAR_GPU_MODELOS = (op_tipo == "2")
    tipo_str = "GPU" if cfg.USAR_GPU_MODELOS else "CPU"
    print(f"  [+] Visualizando y simulando con modelos de: {tipo_str}\n")

    while True:
        print()
        print("╔══════════════════════════════════════════╗")
        print("║       BATTLE CITY RL — MENÚ PRINCIPAL    ║")
        print("╠══════════════════════════════════════════╣")
        print("║  COMBATES                                ║")
        print("║   1. General vs Enemigos                 ║")
        print("║   2. Agresivo vs Enemigos                ║")
        print("║   3. Defensivo vs Enemigos               ║")
        print("║   4. Agresivo + Defensivo vs Enemigos    ║")
        print("║   5. Enemigos PPO vs Agresivo+Defensivo  ║")
        print("╠══════════════════════════════════════════╣")
        print("║  DIAGNÓSTICO AGRESIVO                    ║")
        print("║   6. Corredor de fuego directo           ║")
        print("║   7. Caza en campo abierto               ║")
        print("║   8. Emboscada con ladrillos             ║")
        print("╠══════════════════════════════════════════╣")
        print("║  DIAGNÓSTICO DEFENSIVO                   ║")
        print("║   9. Base bajo asedio                    ║")
        print("║  10. Múltiples flancos                   ║")
        print("║  11. Corredor de defensa                 ║")
        print("╠══════════════════════════════════════════╣")
        print("║  DIAGNÓSTICO ENEMIGO                     ║")
        print("║  12. Asalto frontal al águila            ║")
        print("║  13. Flanqueo con obstáculos             ║")
        print("║  14. Destrucción de base                 ║")
        print("╠══════════════════════════════════════════╣")
        print("║   G. Lanzar Menú Gráfico (Pygame)        ║")
        print("║   0. Salir                               ║")
        print("╚══════════════════════════════════════════╝")

        op = input("  Opción: ").strip()

        if op == "0":
            print("  Saliendo...")
            break

        elif op.lower() == "g":
            print("  [+] Lanzando Menú Gráfico en Pygame...")
            import training.menu_grafico
            training.menu_grafico.main()
            continue

        elif op == "1":
            datos = seleccionar_nivel()
            ver_episodios("BattleCity-v0", "general", datos,
                          titulo="General vs Enemigos")

        elif op == "2":
            datos = seleccionar_nivel()
            ver_episodios("BattleCityAgresivo-v0", "agresivo", datos,
                          titulo="Agresivo vs Enemigos")

        elif op == "3":
            datos = seleccionar_nivel()
            ver_episodios("BattleCityDefensivo-v0", "defensivo", datos,
                          titulo="Defensivo vs Enemigos")

        elif op == "4":
            datos = seleccionar_nivel()
            ver_episodios("BattleCityPvP-v0", None, datos,
                          titulo="Agresivo + Defensivo vs Enemigos PPO")

        elif op == "5":
            datos = seleccionar_nivel()
            ver_episodios("BattleCityEnemigo-v0", "enemigo", datos,
                          titulo="Enemigos PPO vs Agresivo+Defensivo")

        elif op == "6":
            ver_episodios("BattleCityAgresivo-v0", "agresivo",
                          MAPAS_AGRESIVO["corredor"][0],
                          titulo="Agresivo — Corredor de fuego")

        elif op == "7":
            ver_episodios("BattleCityAgresivo-v0", "agresivo",
                          MAPAS_AGRESIVO["caza"][0],
                          titulo="Agresivo — Caza en campo abierto")

        elif op == "8":
            ver_episodios("BattleCityAgresivo-v0", "agresivo",
                          MAPAS_AGRESIVO["emboscada"][0],
                          titulo="Agresivo — Emboscada con ladrillos")

        elif op == "9":
            ver_episodios("BattleCityDefensivo-v0", "defensivo",
                          MAPAS_DEFENSIVO["asedio"][0],
                          titulo="Defensivo — Base bajo asedio")

        elif op == "10":
            ver_episodios("BattleCityDefensivo-v0", "defensivo",
                          MAPAS_DEFENSIVO["flancos"][0],
                          titulo="Defensivo — Múltiples flancos")

        elif op == "11":
            ver_episodios("BattleCityDefensivo-v0", "defensivo",
                          MAPAS_DEFENSIVO["corredor"][0],
                          titulo="Defensivo — Corredor de defensa")

        elif op == "12":
            ver_episodios("BattleCityEnemigo-v0", "enemigo",
                          MAPAS_ENEMIGO["asalto"][0],
                          titulo="Enemigo — Asalto frontal")

        elif op == "13":
            ver_episodios("BattleCityEnemigo-v0", "enemigo",
                          MAPAS_ENEMIGO["flanqueo"][0],
                          titulo="Enemigo — Flanqueo")

        elif op == "14":
            ver_episodios("BattleCityEnemigo-v0", "enemigo",
                          MAPAS_ENEMIGO["base"][0],
                          titulo="Enemigo — Destrucción de base")

        else:
            print("  Opción inválida")


if __name__ == "__main__":
    menu()