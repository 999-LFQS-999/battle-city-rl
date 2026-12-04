# src/game/factory.py
# Patrón Factory Method — creación centralizada de entidades

import random
from src.game.entities  import TanqueJugador, TanqueEnemigo
from src.game.bala      import Bala
from src.game.powerups  import PowerUp, TODOS as TODOS_POWERUPS
from src.game.config    import Config

cfg = Config()


class TanqueFactory:
    """Crea tanques con configuración correcta sin exponer el constructor."""

    @staticmethod #que es staticmethod? Es un método que pertenece a la clase pero no a una instancia específica. No necesita acceso a self ni cls. Se puede llamar directamente desde la clase sin crear un objeto.
    def crear_jugador(equipo: int = 1) -> TanqueJugador:
        # Posición estándar Battle City
        posiciones = {
            1: (8  * cfg.TAM_CELDA, 24 * cfg.TAM_CELDA),
            2: (16 * cfg.TAM_CELDA, 24 * cfg.TAM_CELDA),
        }
        x, y = posiciones.get(equipo, (8 * cfg.TAM_CELDA, 24 * cfg.TAM_CELDA))
        return TanqueJugador(x, y, equipo)

    @staticmethod
    def crear_enemigo(tipo: str, punto_spawn: int) -> TanqueEnemigo:
        """
        punto_spawn: 0=izquierda, 1=centro, 2=derecha
        """
        spawns = [
            (0  * cfg.TAM_CELDA, 0),
            (12 * cfg.TAM_CELDA, 0),
            (24 * cfg.TAM_CELDA, 0),
        ]
        x, y = spawns[punto_spawn % 3]
        return TanqueEnemigo(x, y, tipo)


class BalaFactory:
    """Crea balas correctamente posicionadas según el tanque que dispara."""

    @staticmethod
    def crear(tanque) -> Bala:
        dx, dy = tanque.obtener_vector_direccion()

        # Centra la bala en el cañón del tanque
        bx = tanque.x + 16 + dx * 16 - 2
        by = tanque.y + 16 + dy * 16 - 2

        puede_destruir_acero = (
            isinstance(tanque, TanqueJugador) and
            tanque.puede_destruir_acero
        )

        return Bala(
            x=bx, y=by,
            direccion=tanque.direccion,
            velocidad=tanque.vel_bala,
            danio=tanque.danio_bala,
            duenio=tanque,
            puede_destruir_acero=puede_destruir_acero
        )


class PowerUpFactory:
    """Crea PowerUps en posición aleatoria válida del mapa."""

    @staticmethod
    def crear(tipo: str = None, x: int = None, y: int = None) -> PowerUp:
        if tipo is None:
            tipo = random.choice(TODOS_POWERUPS)

        if x is None:
            x = random.randint(0, cfg.CELDAS_X - 1) * cfg.TAM_CELDA
        if y is None:
            y = random.randint(0, cfg.CELDAS_Y - 1) * cfg.TAM_CELDA

        return PowerUp(x, y, tipo)