# src/game/renderer.py
# Patrón Strategy — renderizado desacoplado de la lógica del juego

import pygame
from src.game.config  import Config
from src.game.mapa    import VACIO, LADRILLO, ACERO, AGUA, ARBOL, HIELO, AGUILA
from src.game.entities import TanqueJugador, TanqueEnemigo
from src.game.sprites import SpriteManager

cfg = Config()


class Renderer:
    """
    Responsable exclusivo de dibujar el estado del juego en pantalla.
    Recibe el objeto Juego y lo renderiza — nunca modifica lógica.

    Patrón Strategy: se puede intercambiar por otro renderer
    (headless, OpenGL, etc.) sin tocar la clase Juego.
    """

    # Colores de terreno
    COLORES_CELDA = {
        VACIO:    cfg.COLOR_FONDO,
        LADRILLO: cfg.COLOR_LADRILLO,
        ACERO:    cfg.COLOR_ACERO,
        AGUA:     cfg.COLOR_AGUA,
        ARBOL:    cfg.COLOR_ARBOL,
        HIELO:    cfg.COLOR_HIELO,
        AGUILA:   cfg.COLOR_AGUILA,
    }

    def __init__(self):
        pygame.init()
        self.pantalla = pygame.display.set_mode(
            (cfg.ANCHO_TOTAL, cfg.ALTO_TOTAL)
        )
        pygame.display.set_caption(cfg.TITULO)
        self.clock    = pygame.time.Clock()
        self.fuente   = pygame.font.SysFont("monospace", 16, bold=True)
        self.fuente_g = pygame.font.SysFont("monospace", 22, bold=True)
        self.sprites  = SpriteManager()

    # ------------------------------------------------------------------
    # FRAME COMPLETO
    # ------------------------------------------------------------------

    def renderizar(self, juego):
        """Dibuja un frame completo del juego."""
        self.pantalla.fill(cfg.COLOR_FONDO)

        self._dibujar_mapa(juego.mapa)
        self._dibujar_balas(juego.balas)
        self._dibujar_powerups(juego.powerups)
        self._dibujar_enemigos(juego.spawner.activos)
        self._dibujar_jugador(juego.jugador)
        self._dibujar_hud(juego)

        if juego.estado != juego.JUGANDO:
            self._dibujar_pantalla_fin(juego.estado)

        pygame.display.flip()
        self.clock.tick(cfg.FPS)

    # ------------------------------------------------------------------
    # MAPA
    # ------------------------------------------------------------------

    def _dibujar_mapa(self, mapa):
        t = cfg.TAM_CELDA
        for fila in mapa.grilla:
            for celda in fila:
                color = self.COLORES_CELDA.get(celda.tipo, cfg.COLOR_FONDO)
                rect  = pygame.Rect(celda.x, celda.y, t, t)
                
                if cfg.USAR_SPRITES:
                    is_destroyed = False
                    if celda.tipo == AGUILA:
                        is_destroyed = mapa.aguila_destruida
                    sprite = self.sprites.get_tile_sprite(celda.tipo, is_destroyed=is_destroyed)
                    if sprite:
                        self.pantalla.blit(sprite, (celda.x, celda.y))
                    else:
                        pygame.draw.rect(self.pantalla, color, rect)
                else:
                    pygame.draw.rect(self.pantalla, color, rect)
                    # Borde sutil para ladrillos
                    if celda.tipo == LADRILLO:
                        pygame.draw.rect(self.pantalla, (120, 60, 20), rect, 1)
                    # Líneas de agua animadas
                    elif celda.tipo == AGUA:
                        pygame.draw.rect(self.pantalla, (40, 80, 160), rect, 2)
                    # Borde del árbol
                    elif celda.tipo == ARBOL:
                        pygame.draw.rect(self.pantalla, (20, 100, 20), rect, 1)

    # ------------------------------------------------------------------
    # JUGADOR
    # ------------------------------------------------------------------

    def _dibujar_jugador(self, jugador):
        if not jugador.activo:
            return

        # Parpadeo si es invencible
        if jugador.invencible and (jugador.timer_inv // 5) % 2 == 0:
            return

        color_plano = (60, 100, 220) if jugador.equipo == 2 else cfg.COLOR_JUGADOR

        if cfg.USAR_SPRITES:
            color_str = "green" if jugador.equipo == 1 else "blue"
            level = min(max(jugador.nivel_poder - 1, 0), 3)
            # Oruga animada
            frame = (pygame.time.get_ticks() // 150) % 2
            sprite = self.sprites.get_tank_sprite(color_str, level, jugador.direccion, frame)
            if sprite:
                self.pantalla.blit(sprite, (jugador.x, jugador.y))
                # Dibujar escudo si es invencible
                if jugador.invencible:
                    shield_frame = (pygame.time.get_ticks() // 50) % 2
                    shield_sprite = self.sprites.get_shield_sprite(shield_frame)
                    if shield_sprite:
                        self.pantalla.blit(shield_sprite, (jugador.x, jugador.y))
            else:
                rect = pygame.Rect(jugador.x, jugador.y, cfg.TAM_CELDA, cfg.TAM_CELDA)
                pygame.draw.rect(self.pantalla, color_plano, rect)
                self._dibujar_canon(jugador, color_plano)
        else:
            t = cfg.TAM_CELDA
            rect = pygame.Rect(jugador.x, jugador.y, t, t)
            pygame.draw.rect(self.pantalla, color_plano, rect)
            self._dibujar_canon(jugador, color_plano)

    # ------------------------------------------------------------------
    # ENEMIGOS
    # ------------------------------------------------------------------

    def _dibujar_enemigos(self, enemigos):
        for e in enemigos:
            if not e.activo:
                continue

            if cfg.USAR_SPRITES:
                mapping = {"basic": 0, "fast": 1, "power": 2, "armor": 3}
                level = mapping.get(e.tipo, 0)
                
                # Enemigo especial parpadea
                if getattr(e, "es_especial", False) and (pygame.time.get_ticks() // 200) % 2 == 0:
                    color_str = "red"
                elif e.tipo == "armor" and e.vida == 1:
                    color_str = "red"
                else:
                    color_str = "silver"

                frame = (pygame.time.get_ticks() // 150) % 2
                sprite = self.sprites.get_tank_sprite(color_str, level, e.direccion, frame)
                if sprite:
                    self.pantalla.blit(sprite, (e.x, e.y))
                else:
                    color = (255, 50, 50) if (e.tipo == "armor" and e.vida == 1) else cfg.COLOR_ENEMIGO
                    rect = pygame.Rect(e.x, e.y, cfg.TAM_CELDA, cfg.TAM_CELDA)
                    pygame.draw.rect(self.pantalla, color, rect)
                    self._dibujar_canon(e, color)
            else:
                color = (255, 50, 50) if (e.tipo == "armor" and e.vida == 1) else cfg.COLOR_ENEMIGO
                rect = pygame.Rect(e.x, e.y, cfg.TAM_CELDA, cfg.TAM_CELDA)
                pygame.draw.rect(self.pantalla, color, rect)
                self._dibujar_canon(e, color)

    # ------------------------------------------------------------------
    # CAÑÓN (compartido jugador/enemigo)
    # ------------------------------------------------------------------

    def _dibujar_canon(self, tanque, color):
        """Dibuja una línea indicando la dirección del cañón."""
        cx = tanque.x + 16
        cy = tanque.y + 16
        dx, dy = tanque.obtener_vector_direccion()

        ex = cx + dx * 18
        ey = cy + dy * 18

        pygame.draw.line(self.pantalla, (255, 255, 200), (cx, cy), (ex, ey), 4)

    # ------------------------------------------------------------------
    # BALAS
    # ------------------------------------------------------------------

    def _dibujar_balas(self, balas):
        for b in balas:
            if not b.activo:
                continue
            rect = pygame.Rect(b.x, b.y, b.ancho, b.alto)
            if cfg.USAR_SPRITES:
                sprite = self.sprites.get_bullet_sprite(b.direccion)
                if sprite:
                    self.pantalla.blit(sprite, (b.x, b.y))
                else:
                    pygame.draw.rect(self.pantalla, cfg.COLOR_BALA, rect)
            else:
                pygame.draw.rect(self.pantalla, cfg.COLOR_BALA, rect)

    # ------------------------------------------------------------------
    # POWERUPS
    # ------------------------------------------------------------------

    def _dibujar_powerups(self, gestor):
        for pu in gestor.activos:
            if not pu.activo or not pu.visible:
                continue

            rect = pygame.Rect(pu.x, pu.y, cfg.TAM_CELDA, cfg.TAM_CELDA)
            if cfg.USAR_SPRITES:
                sprite = self.sprites.get_powerup_sprite(pu.tipo)
                if sprite:
                    self.pantalla.blit(sprite, (pu.x, pu.y))
                else:
                    pygame.draw.rect(self.pantalla, (255, 200, 0), rect)
                    pygame.draw.rect(self.pantalla, (255, 255, 255), rect, 2)
                    letra = self.fuente.render(pu.tipo[0].upper(), True, (0, 0, 0))
                    self.pantalla.blit(letra, (pu.x + 10, pu.y + 8))
            else:
                pygame.draw.rect(self.pantalla, (255, 200, 0), rect)
                pygame.draw.rect(self.pantalla, (255, 255, 255), rect, 2)
                letra = self.fuente.render(pu.tipo[0].upper(), True, (0, 0, 0))
                self.pantalla.blit(letra, (pu.x + 10, pu.y + 8))

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------

    def _dibujar_hud(self, juego):
        # Fondo del HUD
        hud_rect = pygame.Rect(cfg.ANCHO_JUEGO, 0, cfg.ANCHO_HUD, cfg.ALTO_TOTAL)
        pygame.draw.rect(self.pantalla, cfg.COLOR_HUD, hud_rect)

        j = juego.jugador
        s = juego.spawner
        lineas = [
            "=== BATTLE CITY ===",
            "",
            f"VIDAS:    {j.vidas}",
            f"NIVEL:    {j.nivel_poder}",
            f"PUNTOS:   {juego.puntuacion}",
            "",
            f"FRAME:    {juego.frame}",
            "",
            "--- ENEMIGOS ---",
            f"EN COLA:  {len(s.cola)}",
            f"ACTIVOS:  {len(s.activos)}",
            f"ELIMINAD: {s.eliminados}",
            "",
            "--- ACCIONES ---",
            "W A S D — mover",
            "SPACE   — disparar",
            "ESC     — salir",
        ]

        y = 20
        for linea in lineas:
            surf = self.fuente.render(linea, True, cfg.COLOR_TEXTO)
            self.pantalla.blit(surf, (cfg.ANCHO_JUEGO + 10, y))
            y += 22

    # ------------------------------------------------------------------
    # PANTALLA DE FIN
    # ------------------------------------------------------------------

    def _dibujar_pantalla_fin(self, estado):
        overlay = pygame.Surface((cfg.ANCHO_JUEGO, cfg.ALTO_JUEGO), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.pantalla.blit(overlay, (0, 0))

        color  = (100, 255, 100) if estado == "victoria" else (255, 80, 80)
        texto  = "¡VICTORIA!" if estado == "victoria" else "¡GAME OVER!"
        surf   = self.fuente_g.render(texto, True, color)
        x = cfg.ANCHO_JUEGO // 2 - surf.get_width()  // 2
        y = cfg.ALTO_JUEGO  // 2 - surf.get_height() // 2
        self.pantalla.blit(surf, (x, y))

    # ------------------------------------------------------------------
    # LIMPIEZA
    # ------------------------------------------------------------------

    def cerrar(self):
        pygame.quit()