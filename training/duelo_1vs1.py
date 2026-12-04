# training/duelo_1vs1.py
# Lanzador y visualizador del Duelo 1vs1 entre dos políticas agresivas

import sys
import os
# Añade el directorio principal al PATH para poder importar los módulos
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gymnasium as gym
import src.environment
from stable_baselines3 import PPO

RUTA_CPU_AGRESIVO = "training/modelos/agresivo/best_model"
RUTA_GPU_AGRESIVO = "training/modelos_gpu/agresivo/best_model"


def iniciar_duelo():
    print("╔═══════════════════════════════════════════════╗")
    print("║          BATTLE CITY RL: DUELO 1VS1           ║")
    print("╠═══════════════════════════════════════════════╣")
    print("║  Selecciona el origen de los modelos:         ║")
    print("║   1. Modelos entrenados en CPU (Original)     ║")
    print("║   2. Modelos entrenados en GPU (Nuevos)       ║")
    print("║                                               ║")
    print("║   0. Salir                                    ║")
    print("╚═══════════════════════════════════════════════╝")

    opcion = input("  Opción: ").strip()
    if opcion == "0":
        print("  Saliendo...")
        return
    if opcion not in ("1", "2"):
        print("  [!] Opción inválida. Saliendo.")
        return

    usar_gpu_model = (opcion == "2")
    tipo_str = "GPU" if usar_gpu_model else "CPU"
    ruta_modelo = RUTA_GPU_AGRESIVO if usar_gpu_model else RUTA_CPU_AGRESIVO

    if not os.path.exists(ruta_modelo + ".zip"):
        print(f"\n  [!] ERROR: No se encontró el modelo agresivo en {ruta_modelo}.zip")
        print("  Por favor, entrena el modelo de especialista correspondiente primero.")
        return

    print(f"\n  [+] Inicializando entorno de combate 1vs1 con modelos de {tipo_str}...")
    
    # Crea el entorno con renderizado activado
    env = gym.make("BattleCity1vs1-v0", render_mode="human", usar_gpu_model=usar_gpu_model)
    
    # Carga el modelo en el script principal para controlar a P1 (Green)
    # P2 (Blue) se controla internamente dentro del entorno usando la misma ruta de modelo
    modelo = PPO.load(ruta_modelo, device="cpu")

    print("\n  [OK] ¡Duelo inicializado!")
    print("  -> Verde (P1) y Azul (P2) están peleando usando la misma red agresiva.")
    print("  -> Presiona cerrar en la ventana o Ctrl+C en la consola para salir.")

    try:
        obs, info = env.reset()
        done = False
        episodio = 1

        while True:
            # P1 predice su acción
            accion_p1, _ = modelo.predict(obs, deterministic=True)
            
            # Step del entorno (P2 predice y se mueve internamente)
            obs, recompensa, done, truncated, info = env.step(accion_p1)

            if done:
                print("-" * 50)
                print(f"  FIN DEL COMBATE (Episodio {episodio})")
                print(f"  Resultado : {info.get('estado', 'empate').upper()}")
                print(f"  Vidas Verde (P1): {info.get('vidas_p1')}")
                print(f"  Vidas Azul  (P2): {info.get('vidas_p2')}")
                print("-" * 50)
                
                # Reiniciar combate
                obs, info = env.reset()
                done = False
                episodio += 1

    except KeyboardInterrupt:
        print("\n  [+] Combate interrumpido por el usuario.")
    finally:
        env.close()
        print("  [+] Entorno cerrado correctamente.")


if __name__ == "__main__":
    iniciar_duelo()
