# main.py
# Punto de entrada del juego — modo jugador humano

import pygame
import sys

from src.game.juego    import Juego
from src.game.renderer import Renderer
from src.game.config   import Config
from assets.maps.nivel_01 import NIVEL_01

cfg = Config()


def main():
    juego    = Juego(datos_mapa=NIVEL_01)
    renderer = Renderer()

    # Observer — log de eventos en consola
    juego.eventos.suscribir(
        'enemigo_muerto',
        lambda e: print(f"[+] Enemigo {e.tipo} destruido — +{e.puntos} pts")
    )

    print("Battle City RL — iniciando")
    print(f"Pantalla: {cfg.ANCHO_TOTAL}x{cfg.ALTO_TOTAL} @ {cfg.FPS}fps")

    corriendo = True

    while corriendo:
        # --- Eventos de teclado ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                corriendo = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    corriendo = False
                if event.key == pygame.K_r and juego.estado != juego.JUGANDO:
                    juego.reset(NIVEL_01)

        # --- Mapeo de teclas a acciones ---
        teclas = pygame.key.get_pressed()
        accion = 0  # quieto por defecto

        if   teclas[pygame.K_w] or teclas[pygame.K_UP]:
            accion = 1
        elif teclas[pygame.K_d] or teclas[pygame.K_RIGHT]:
            accion = 2
        elif teclas[pygame.K_s] or teclas[pygame.K_DOWN]:
            accion = 3
        elif teclas[pygame.K_a] or teclas[pygame.K_LEFT]:
            accion = 4
        elif teclas[pygame.K_SPACE]:
            accion = 5

        # --- Step del juego ---
        recompensa, terminado, info = juego.step(accion)

        # --- Renderizado ---
        renderer.renderizar(juego)

    renderer.cerrar()
    sys.exit()


if __name__ == "__main__":
    main()