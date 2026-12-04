# training/menu_grafico.py
# Menú gráfico unificado en Pygame — visualiza y lanza modos interactivamente

import sys
import os
# Añade el directorio principal al PATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pygame
from src.game.config import Config
from training.menu import ver_episodios, NIVELES, MODELOS_CPU, MODELOS_GPU
from assets.maps.diagnostico.mapas import MAPAS_AGRESIVO, MAPAS_DEFENSIVO, MAPAS_ENEMIGO
from training.duelo_1vs1 import RUTA_CPU_AGRESIVO, RUTA_GPU_AGRESIVO

cfg = Config()


class Boton:
    def __init__(self, x, y, w, h, texto, accion=None, color_bg=(50, 50, 50), color_hover=(80, 80, 80), color_activo=(100, 200, 100)):
        self.rect = pygame.Rect(x, y, w, h)
        self.texto = texto
        self.accion = accion
        self.color_bg = color_bg
        self.color_hover = color_hover
        self.color_activo = color_activo
        self.activo = False

    def dibujar(self, pantalla, fuente, mouse_pos):
        # Determinar color
        if self.activo:
            color = self.color_activo
            color_borde = (255, 255, 255)
        elif self.rect.collidepoint(mouse_pos):
            color = self.color_hover
            color_borde = (200, 200, 200)
        else:
            color = self.color_bg
            color_borde = (100, 100, 100)

        pygame.draw.rect(pantalla, color, self.rect, border_radius=6)
        pygame.draw.rect(pantalla, color_borde, self.rect, 2, border_radius=6)

        # Centrar texto
        surf = fuente.render(self.texto, True, (255, 255, 255))
        tx = self.rect.x + (self.rect.width - surf.get_width()) // 2
        ty = self.rect.y + (self.rect.height - surf.get_height()) // 2
        pantalla.blit(surf, (tx, ty))

    def verificar_click(self, mouse_pos):
        return self.rect.collidepoint(mouse_pos)


def ejecutar_lanzador(tipo_lanzador, *args):
    """Cierra la ventana actual de menú, ejecuta el visualizador y luego reabre el menú."""
    pygame.quit()  # Cierra la ventana del menú gráfico para evitar conflictos

    if tipo_lanzador == "1vs1":
        # Ejecuta el duelo 1vs1 de duelo_1vs1.py
        import gymnasium as gym
        import src.environment
        from stable_baselines3 import PPO

        usar_gpu = args[0]
        ruta_modelo = RUTA_GPU_AGRESIVO if usar_gpu else RUTA_CPU_AGRESIVO
        if os.path.exists(ruta_modelo + ".zip"):
            try:
                env = gym.make("BattleCity1vs1-v0", render_mode="human", usar_gpu_model=usar_gpu)
                modelo = PPO.load(ruta_modelo, device="cpu")
                obs, info = env.reset()
                done = False
                while not done:
                    # Salir si cierran la ventana (controlado por pygame events adentro de env.step)
                    accion, _ = modelo.predict(obs, deterministic=True)
                    obs, r, done, trunc, info = env.step(accion)
                env.close()
            except Exception as e:
                print(f"[!] Error al ejecutar 1vs1: {e}")
        else:
            print(f"[!] No se encontró el modelo 1vs1 en {ruta_modelo}.zip")
    else:
        # Ejecuta ver_episodios
        try:
            ver_episodios(*args)
        except Exception as e:
            print(f"[!] Error al ejecutar episodios: {e}")


def main():
    pygame.init()
    ancho, alto = 1050, 720
    pantalla = pygame.display.set_mode((ancho, alto))
    pygame.display.set_caption("Battle City RL — Panel de Control Visual")
    reloj = pygame.time.Clock()

    # Fuentes
    fuente_t = None
    fuente_sub = None
    fuente_btn = None
    fuente_status = None

    def cargar_fuentes():
        nonlocal fuente_t, fuente_sub, fuente_btn, fuente_status
        fuente_t = pygame.font.SysFont("monospace", 28, bold=True)
        fuente_sub = pygame.font.SysFont("monospace", 18, bold=True)
        fuente_btn = pygame.font.SysFont("monospace", 13, bold=True)
        fuente_status = pygame.font.SysFont("monospace", 14, bold=False)

    cargar_fuentes()

    def restaurar_menu():
        nonlocal pantalla, reloj
        pygame.init()
        pantalla = pygame.display.set_mode((ancho, alto))
        pygame.display.set_caption("Battle City RL — Panel de Control Visual")
        cargar_fuentes()
        reloj = pygame.time.Clock()

    botones = []

    # Estado seleccionado
    usar_gpu = False
    nivel_seleccionado = "nivel_01"

    # --- COLUMNA 1: CONFIGURACIONES (x: 50 a 300) ---
    y_cfg = 120
    btn_cpu = Boton(50, y_cfg, 115, 35, "CPU (Original)", color_activo=(60, 120, 220))
    btn_cpu.activo = True
    btn_gpu = Boton(175, y_cfg, 115, 35, "GPU (Nuevo)", color_activo=(60, 120, 220))

    def set_cpu():
        nonlocal usar_gpu
        usar_gpu = False
        btn_cpu.activo = True
        btn_gpu.activo = False
        cfg.USAR_GPU_MODELOS = False

    def set_gpu():
        nonlocal usar_gpu
        usar_gpu = True
        btn_cpu.activo = False
        btn_gpu.activo = True
        cfg.USAR_GPU_MODELOS = True

    btn_cpu.accion = set_cpu
    btn_gpu.accion = set_gpu
    botones.extend([btn_cpu, btn_gpu])

    # Botones de nivel
    y_niveles = 210
    botones_niveles = {}
    for idx, k in enumerate(NIVELES.keys()):
        def make_select_nivel(nivel_key=k):
            def select_nivel():
                nonlocal nivel_seleccionado
                nivel_seleccionado = nivel_key
                for nk, btn in botones_niveles.items():
                    btn.activo = (nk == nivel_key)
            return select_nivel

        btn_n = Boton(50, y_niveles + idx * 45, 240, 35, f"Nivel {idx+1}", color_activo=(200, 150, 40))
        if k == nivel_seleccionado:
            btn_n.activo = True
        btn_n.accion = make_select_nivel()
        botones_niveles[k] = btn_n
        botones.append(btn_n)

    # --- COLUMNA 2: COMBATES (x: 350 a 670) ---
    y_cbt = 120
    ancho_cbt = 300

    def lanzar_combate(env_id, modelo_key, usar_nivel=True):
        datos = NIVELES[nivel_seleccionado] if usar_nivel else None
        titulo = f"Combate: {env_id} en {nivel_seleccionado.upper()}"
        ejecutar_lanzador("ver_episodios", env_id, modelo_key, datos, 3, titulo)
        restaurar_menu()

    combates_def = [
        ("1. General vs Enemigos", "BattleCity-v0", "general", True),
        ("2. Agresivo vs Enemigos", "BattleCityAgresivo-v0", "agresivo", True),
        ("3. Defensivo vs Enemigos", "BattleCityDefensivo-v0", "defensivo", True),
        ("4. Agresivo + Defensivo vs PPO", "BattleCityPvP-v0", None, True),
        ("5. Enemigos PPO vs Jugadores", "BattleCityEnemigo-v0", "enemigo", True),
    ]

    for idx, (lbl, env_id, key, usar_n) in enumerate(combates_def):
        def make_lanzador(eid=env_id, k=key, un=usar_n):
            return lambda: lanzar_combate(eid, k, un)

        btn_c = Boton(350, y_cbt + idx * 50, ancho_cbt, 40, lbl, color_activo=(100, 200, 100))
        btn_c.accion = make_lanzador()
        botones.append(btn_c)

    # Duelo 1vs1 adicional
    btn_1vs1 = Boton(350, y_cbt + len(combates_def) * 50, ancho_cbt, 40, "6. Duelo 1vs1 (Agresivo vs Agresivo)", color_bg=(160, 50, 50))
    def lanzar_1vs1():
        ejecutar_lanzador("1vs1", usar_gpu)
        restaurar_menu()
    btn_1vs1.accion = lanzar_1vs1
    botones.append(btn_1vs1)

    # --- COLUMNA 3: DIAGNÓSTICOS (x: 700 a 1000) ---
    y_diag = 120
    ancho_diag = 300

    def lanzar_dx(env_id, modelo_key, datos_mapa, t_str):
        ejecutar_lanzador("ver_episodios", env_id, modelo_key, datos_mapa, 1, t_str)
        restaurar_menu()

    diagnosticos_def = [
        # Agresivo
        ("Agresivo - Corredor de fuego", "BattleCityAgresivo-v0", "agresivo", MAPAS_AGRESIVO["corredor"][0]),
        ("Agresivo - Caza campo abierto", "BattleCityAgresivo-v0", "agresivo", MAPAS_AGRESIVO["caza"][0]),
        ("Agresivo - Emboscada ladrillos", "BattleCityAgresivo-v0", "agresivo", MAPAS_AGRESIVO["emboscada"][0]),
        # Defensivo
        ("Defensivo - Base bajo asedio", "BattleCityDefensivo-v0", "defensivo", MAPAS_DEFENSIVO["asedio"][0]),
        ("Defensivo - Múltiples flancos", "BattleCityDefensivo-v0", "defensivo", MAPAS_DEFENSIVO["flancos"][0]),
        ("Defensivo - Corredor defensa", "BattleCityDefensivo-v0", "defensivo", MAPAS_DEFENSIVO["corredor"][0]),
        # Enemigo
        ("Enemigo - Asalto al águila", "BattleCityEnemigo-v0", "enemigo", MAPAS_ENEMIGO["asalto"][0]),
        ("Enemigo - Flanqueo obstáculos", "BattleCityEnemigo-v0", "enemigo", MAPAS_ENEMIGO["flanqueo"][0]),
        ("Enemigo - Destrucción de base", "BattleCityEnemigo-v0", "enemigo", MAPAS_ENEMIGO["base"][0]),
    ]

    for idx, (lbl, env_id, key, mapa) in enumerate(diagnosticos_def):
        def make_lanzador_dx(eid=env_id, k=key, m=mapa, l=lbl):
            return lambda: lanzar_dx(eid, k, m, l)

        btn_d = Boton(700, y_diag + idx * 50, ancho_diag, 40, lbl, color_activo=(150, 100, 200))
        btn_d.accion = make_lanzador_dx()
        botones.append(btn_d)

    # Bucle principal del menú
    while True:
        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # click izquierdo
                    for btn in botones:
                        if btn.verificar_click(mouse_pos) and btn.accion:
                            btn.accion()

        # Dibujar fondo
        pantalla.fill((20, 20, 20))

        # Título principal
        title_surf = fuente_t.render("BATTLE CITY RL - PANEL CONTROL VISUAL", True, (255, 215, 0))
        pantalla.blit(title_surf, ((ancho - title_surf.get_width()) // 2, 25))

        # Dibujar separadores/títulos de columnas
        sub_cfg = fuente_sub.render("OPCIONES", True, (150, 150, 150))
        pantalla.blit(sub_cfg, (50, 85))

        sub_cbt = fuente_sub.render("COMBATES PRINCIPALES", True, (150, 150, 150))
        pantalla.blit(sub_cbt, (350, 85))

        sub_diag = fuente_sub.render("MICRO-DIAGNÓSTICOS", True, (150, 150, 150))
        pantalla.blit(sub_diag, (700, 85))

        # Dibujar todos los botones
        for btn in botones:
            btn.dibujar(pantalla, fuente_btn, mouse_pos)

        # Barra de estado inferior
        pygame.draw.rect(pantalla, (10, 10, 10), (0, alto - 50, ancho, 50))
        status_txt = f"Modelos: {'GPU (RTX 5050)' if usar_gpu else 'CPU'} | Nivel Seleccionado: {nivel_seleccionado.replace('_', ' ').upper()}"
        status_surf = fuente_status.render(status_txt, True, (200, 200, 200))
        pantalla.blit(status_surf, (20, alto - 33))

        pygame.display.flip()
        reloj.tick(30)


if __name__ == "__main__":
    main()
