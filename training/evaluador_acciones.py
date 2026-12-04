# training/evaluador_acciones.py
# Analiza la distribución de decisiones y comportamientos del modelo en detalle

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gymnasium as gym
import src.environment
import numpy as np
from stable_baselines3 import PPO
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

ENV_IDS = {
    "general":   "BattleCity-v0",
    "agresivo":  "BattleCityAgresivo-v0",
    "defensivo": "BattleCityDefensivo-v0",
    "enemigo":   "BattleCityEnemigo-v0",
}


def evaluar_comportamiento(modelo_key, n_episodios=5, usar_gpu_model=False):
    diccionario = MODELOS_GPU if usar_gpu_model else MODELOS_CPU
    ruta = diccionario[modelo_key]
    if not os.path.exists(ruta + ".zip"):
        print(f"[!] Modelo no encontrado en {ruta}.zip")
        return

    print("=" * 60)
    print(f"  EVALUANDO MODELO: {modelo_key.upper()} en {ENV_IDS[modelo_key]}")
    print("=" * 60)

    modelo = PPO.load(ruta, device="cpu")
    model_obs_size = modelo.observation_space.shape[0] if hasattr(modelo, "observation_space") else 44

    env = gym.make(ENV_IDS[modelo_key], obs_size=model_obs_size)

    # Contadores
    conteo_acciones = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    total_pasos = 0
    colisiones = 0
    disparos_al_vacio = 0
    victorias = 0
    derrotas = 0
    rewards = []

    for ep in range(1, n_episodios + 1):
        obs, info = env.reset()
        done = False
        reward_ep = 0
        pasos_ep = 0

        # Para detectar colisiones
        if "vidas_agresivo" in info:  # En env_pvp/enemigo
            pass

        # Obtener referencia al jugador del juego
        # (varía según el entorno)
        juego = env.unwrapped.juego

        while not done:
            accion, _ = modelo.predict(obs, deterministic=True)
            accion = int(accion)
            conteo_acciones[accion] += 1
            total_pasos += 1
            pasos_ep += 1

            # Guardar posición antes de la acción
            # (Si es EnvEnemigo, el agente controla el líder rojo)
            es_enemigo_env = (modelo_key == "enemigo")
            if es_enemigo_env:
                lider = env.unwrapped._obtener_lider()
                pos_ant = (lider.x, lider.y) if lider else None
            else:
                pos_ant = (juego.jugador.x, juego.jugador.y)

            # Verificar si disparó al vacío
            if accion == 5:
                # Comprobar si había enemigos alineados antes del disparo
                if es_enemigo_env:
                    # Enemigo líder dispara al vacío si no tiene jugadores alineados
                    lider = env.unwrapped._obtener_lider()
                    if lider:
                        alineado = False
                        dx, dy = lider.obtener_vector_direccion()
                        umbral = 3 * cfg.TAM_CELDA
                        for jugador in [juego.jugador, env.unwrapped._jugador_defensivo]:
                            if jugador and jugador.activo:
                                ex = jugador.x - lider.x
                                ey = jugador.y - lider.y
                                if dx == 0:
                                    if abs(ex) < umbral and ey * dy > 0:
                                        alineado = True
                                else:
                                    if abs(ey) < umbral and ex * dx > 0:
                                        alineado = True
                        if not alineado:
                            disparos_al_vacio += 1
                else:
                    # Jugador dispara al vacío si no tiene enemigos alineados
                    if not env.unwrapped._enemigo_alineado():
                        disparos_al_vacio += 1

            # Dar el step en el entorno
            obs, r, done, _, info = env.step(accion)
            reward_ep += r

            # Verificar si chocó contra pared/obstáculo
            if accion in (1, 2, 3, 4):
                if es_enemigo_env:
                    lider = env.unwrapped._obtener_lider()
                    pos_act = (lider.x, lider.y) if lider else None
                else:
                    pos_act = (juego.jugador.x, juego.jugador.y)

                if pos_ant and pos_act and pos_ant == pos_act:
                    colisiones += 1

        rewards.append(reward_ep)
        estado_final = info.get("estado", "desconocido")
        if estado_final == "victoria" or (es_enemigo_env and estado_final == "derrota"):
            victorias += 1
        else:
            derrotas += 1

        print(f"  Episodio {ep:02d} | Reward: {reward_ep:7.2f} | Pasos: {pasos_ep:4d} | Estado: {estado_final}")

    env.close()

    # Cálculos finales
    pct_acciones = {a: (n / total_pasos) * 100 for a, n in conteo_acciones.items()}
    nombres_acc = {
        0: "Quieto (0)",
        1: "Arriba (1)",
        2: "Derecha (2)",
        3: "Abajo (3)",
        4: "Izquierda (4)",
        5: "Disparar (5)",
    }

    pct_colisiones = (colisiones / max(1, sum(conteo_acciones[a] for a in (1, 2, 3, 4)))) * 100
    pct_disparos_vacio = (disparos_al_vacio / max(1, conteo_acciones[5])) * 100

    print("\n" + "-" * 50)
    print("  RESULTADOS DE LA EVALUACIÓN DE COMPORTAMIENTO")
    print("-" * 50)
    print(f"  Total Pasos Analizados   : {total_pasos}")
    print(f"  Tasa de Éxito (Victorias) : {(victorias/n_episodios)*100:.1f}%")
    print(f"  Recompensa Promedio      : {np.mean(rewards):.2f}")
    print(f"  Colisiones / Movimientos : {colisiones} ({pct_colisiones:.1f}% de colisiones)")
    print(f"  Disparos al Vacío / Total: {disparos_al_vacio} ({pct_disparos_vacio:.1f}% de fallos)")
    print("\n  DISTRIBUCIÓN DE ACCIONES:")
    for a in range(6):
        barra = "█" * int(pct_acciones[a] / 3)
        print(f"    {nombres_acc[a].ljust(15)}: {pct_acciones[a]:5.1f}% {barra}")
    print("-" * 50 + "\n")


def mostrar_menu():
    while True:
        print()
        print("╔══════════════════════════════════════════╗")
        print("║      EVALUADOR DE COMPORTAMIENTO RL      ║")
        print("╠══════════════════════════════════════════╣")
        print("║  Selecciona el tipo de entrenamiento:    ║")
        print("║   1. Modelos entrenados en CPU (Original)║")
        print("║   2. Modelos entrenados en GPU (Nuevos)  ║")
        print("║                                          ║")
        print("║   0. Salir                               ║")
        print("╚══════════════════════════════════════════╝")

        op_tipo = input("  Opción: ").strip()
        if op_tipo == "0":
            print("  Saliendo...")
            break
        if op_tipo not in ("1", "2"):
            print("  Opción inválida.")
            continue

        usar_gpu = (op_tipo == "2")
        tipo_str = "GPU" if usar_gpu else "CPU"

        print(f"\n  --- MODELOS {tipo_str} ---")
        print("  1. Modelo General (Base)")
        print("  2. Especialista Agresivo")
        print("  3. Especialista Defensivo")
        print("  4. Especialista Enemigo (Rojos)")
        print("  0. Volver")

        op_mod = input("  Selecciona el modelo: ").strip()
        if op_mod == "0":
            continue

        claves = {
            "1": "general",
            "2": "agresivo",
            "3": "defensivo",
            "4": "enemigo"
        }

        if op_mod in claves:
            modelo = claves[op_mod]
            try:
                ep_input = input("  Número de episodios a evaluar (default 5): ").strip()
                n_ep = int(ep_input) if ep_input else 5
            except ValueError:
                n_ep = 5
                print("  [!] Valor no válido. Usando 5 episodios por defecto.")

            evaluar_comportamiento(modelo, n_ep, usar_gpu_model=usar_gpu)
        else:
            print("  Opción inválida.")


if __name__ == "__main__":
    import sys
    # Si se pasan argumentos de terminal, los procesamos. Si no, mostramos el menú interactivo.
    if len(sys.argv) > 1:
        import argparse
        parser = argparse.ArgumentParser(description="Evalúa la distribución de acciones de un modelo")
        parser.add_argument("modelo", type=str, choices=["general", "agresivo", "defensivo", "enemigo"],
                            default="general", nargs="?", help="Modelo a evaluar")
        parser.add_argument("--ep", type=int, default=5, help="Número de episodios")
        parser.add_argument("--gpu", action="store_true", help="Evaluar modelo entrenado en GPU")
        args = parser.parse_args()

        evaluar_comportamiento(args.modelo, args.ep, usar_gpu_model=args.gpu)
    else:
        mostrar_menu()
