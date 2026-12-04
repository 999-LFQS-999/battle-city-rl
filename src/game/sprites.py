# src/game/sprites.py
# Gestor de Sprites — carga y rebana sprites de alta resolución

import os
import pygame
from src.game.config import Config

cfg = Config()


class SpriteManager:
    """
    Clase Singleton encargada de cargar la hoja de sprites y
    entregar recortes individuales de alta resolución de forma optimizada
    mediante un caché interno.
    """

    _instancia = None

    def __new__(cls):
        if cls._instancia is None:
            cls._instancia = super().__new__(cls)
            cls._instancia._inicializar()
        return cls._instancia

    def _inicializar(self):
        self.hoja = None
        self.cache = {}
        ruta_hoja = "assets/tank_res_high.png"

        # Cargar la hoja si existe y si Pygame está inicializado
        if pygame.display.get_init():
            if os.path.exists(ruta_hoja):
                try:
                    self.hoja = pygame.image.load(ruta_hoja).convert_alpha()
                    print("  [OK] Hoja de sprites cargada correctamente.")
                except Exception as e:
                    print(f"  [!] Error al cargar hoja de sprites: {e}")
            else:
                print("  [!] Advertencia: No se encontró la hoja de sprites en assets/tank_res_high.png")

    def obtener_sub_sprite(self, fila: int, col: int, ancho: int = 128, alto: int = 128, target_w: int = 32, target_h: int = 32):
        if self.hoja is None:
            # Intentar cargar en caliente por si Pygame se inicializó tarde
            self._inicializar()
            if self.hoja is None:
                return None

        clave = (fila, col, ancho, alto, target_w, target_h)
        if clave in self.cache:
            return self.cache[clave]

        # Recortar de la hoja
        rect = pygame.Rect(col * 128, fila * 128, ancho, alto)
        sub_surface = pygame.Surface((ancho, alto), pygame.SRCALPHA)
        sub_surface.blit(self.hoja, (0, 0), rect)

        # Usar fondo negro (0, 0, 0) como transparente
        sub_surface.set_colorkey((0, 0, 0))

        # Redimensionar al tamaño final en el canvas de juego
        scaled = pygame.transform.scale(sub_surface, (target_w, target_h))

        self.cache[clave] = scaled
        return scaled

    def get_tank_sprite(self, color: str, level: int, direction: int, frame: int = 0):
        color = color.lower()
        if color in ("blue", "cyan"):
            fila_base = 0
            col_offset = 0
        elif color in ("red", "pink"):
            fila_base = 0
            col_offset = 8
        elif color == "green":
            fila_base = 8
            col_offset = 0
        elif color in ("silver", "white", "gray"):
            fila_base = 8
            col_offset = 8
        else:
            fila_base = 0
            col_offset = 0

        fila = fila_base + min(max(level, 0), 3)

        # Mapeo de columnas:
        # ARRIBA = 0, DERECHA = 1, ABAJO = 2, IZQUIERDA = 3
        # Hoja: UP=0/1, IZQ=2/3, ABJ=4/5, DER=6/7
        dir_to_col = {
            0: 0,  # ARRIBA
            3: 2,  # IZQUIERDA
            2: 4,  # ABAJO
            1: 6,  # DERECHA
        }

        col = col_offset + dir_to_col.get(direction, 0) + (frame % 2)
        return self.obtener_sub_sprite(fila, col)

    def get_tile_sprite(self, tile_type: int, is_destroyed: bool = False):
        from src.game.mapa import LADRILLO, ACERO, ARBOL, AGUA, HIELO, AGUILA
        if tile_type == LADRILLO:
            return self.obtener_sub_sprite(0, 16)
        elif tile_type == ACERO:
            return self.obtener_sub_sprite(1, 16)
        elif tile_type == ARBOL:
            return self.obtener_sub_sprite(2, 17)
        elif tile_type == HIELO:
            return self.obtener_sub_sprite(2, 18)
        elif tile_type == AGUA:
            return self.obtener_sub_sprite(3, 17)
        elif tile_type == AGUILA:
            if is_destroyed:
                return self.obtener_sub_sprite(2, 20)
            else:
                return self.obtener_sub_sprite(2, 19)
        return None

    def get_bullet_sprite(self, direction: int):
        # Balas: Fila 5.
        dir_to_col = {
            0: 20,  # ARRIBA
            3: 21,  # IZQUIERDA
            2: 22,  # ABAJO
            1: 23,  # DERECHA
        }
        col = dir_to_col.get(direction, 20)
        return self.obtener_sub_sprite(5, col, target_w=8, target_h=8)

    def get_powerup_sprite(self, tipo: str):
        tipo = tipo.lower()
        mapping = {
            "casco":    16,
            "reloj":    17,
            "pala":     18,
            "estrella": 19,
            "granada":  20,
            "tanque":   21
        }
        col = mapping.get(tipo, 19)
        return self.obtener_sub_sprite(6, col)

    def get_explosion_sprite(self, frame: int):
        col = 16 + min(frame, 4)
        return self.obtener_sub_sprite(7, col)

    def get_spawn_sprite(self, frame: int):
        col = 16 + min(frame, 3)
        return self.obtener_sub_sprite(5, col)

    def get_shield_sprite(self, frame: int):
        col = 16 + (frame % 2)
        return self.obtener_sub_sprite(8, col)
