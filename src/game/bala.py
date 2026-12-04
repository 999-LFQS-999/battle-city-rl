# src/game/bala.py

from src.game.entities import Entidad

class Bala(Entidad):
    """
    Proyectil disparado por tanques (jugador o enemigo).
    Se mueve en línea recta hasta colisionar con algo o salir del mapa.
    """

    def __init__(self, x: int, y: int, direccion: int, velocidad: int,
                 danio: int, duenio, puede_destruir_acero: bool = False):
        # La bala mide 4x4 píxeles centrada en el cañón del tanque
        super().__init__(x, y, ancho=4, alto=4)

        self.direccion           = direccion
        self.velocidad           = velocidad
        self.danio               = danio
        self.duenio              = duenio   # referencia al tanque que disparó
        self.puede_destruir_acero = puede_destruir_acero

        # Vector de movimiento según dirección
        vectores = {
            0: ( 0, -1),   # ARRIBA
            1: ( 1,  0),   # DERECHA
            2: ( 0,  1),   # ABAJO
            3: (-1,  0),   # IZQUIERDA
        }
        self.dx, self.dy = vectores[self.direccion]

    def actualizar(self):
        """Mueve la bala en línea recta cada frame."""
        if not self.activo:
            return

        self.x += self.dx * self.velocidad
        self.y += self.dy * self.velocidad

    def destruir(self):
        """
        Marca la bala como inactiva y notifica al dueño
        para que pueda disparar de nuevo.
        """
        self.activo = False
        self.duenio.balas_activas -= 1

    def __repr__(self):
        return (
            f"Bala(x={self.x}, y={self.y}, "
            f"dir={self.direccion}, "
            f"activo={self.activo})"
        )