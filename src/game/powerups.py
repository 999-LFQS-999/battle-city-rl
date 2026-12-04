# src/game/powerups.py

from src.game.entities import Entidad

# Tipos de PowerUp
ESTRELLA  = "estrella"   # Sube nivel al jugador
CASCO     = "casco"      # Invencibilidad temporal
RELOJ     = "reloj"      # Congela enemigos
PALA      = "pala"       # Protege el águila con acero
GRANADA   = "granada"    # Destruye todos los enemigos activos
TANQUE    = "tanque"     # Vida extra (+1 vida)

TODOS     = [ESTRELLA, CASCO, RELOJ, PALA, GRANADA, TANQUE]

# Duración en frames (60 fps) de efectos temporales
DURACION = {
    CASCO:  600,   # 10 segundos
    RELOJ:  600,   # 10 segundos
    PALA:   1200,  # 20 segundos
}


class PowerUp(Entidad):
    """
    PowerUp que aparece en el mapa al destruir un enemigo especial.
    Parpadea y desaparece tras un tiempo si no es recogido.
    """

    TIMER_VISIBLE = 600   # frames antes de desaparecer (10 segundos)

    def __init__(self, x: int, y: int, tipo: str):
        super().__init__(x, y, ancho=32, alto=32)

        self.tipo          = tipo
        self.timer         = self.TIMER_VISIBLE
        self.visible       = True   # para efecto de parpadeo

    def actualizar(self):
        """Cuenta regresiva. Desaparece al llegar a 0."""
        if not self.activo:
            return

        self.timer -= 1

        # Parpadeo en los últimos 3 segundos (180 frames)
        if self.timer <= 180:
            self.visible = (self.timer % 10) < 5
        else:
            self.visible = True

        if self.timer <= 0:
            self.activo = False

    def recoger(self):
        """Marca el PowerUp como recogido."""
        self.activo  = False
        self.visible = False

    def __repr__(self):
        return (
            f"PowerUp(tipo={self.tipo}, "
            f"timer={self.timer}, "
            f"activo={self.activo})"
        )


class GestorPowerUps:
    """
    Administra todos los PowerUps activos en el mapa.
    Solo puede haber 1 PowerUp visible a la vez (regla original).
    """

    def __init__(self):
        self.activos = []   # lista de PowerUp en el mapa

    def spawnear(self, x: int, y: int, tipo: str) -> PowerUp:
        """
        Crea un nuevo PowerUp. Si ya hay uno activo, lo reemplaza.
        """
        # Elimina cualquier PowerUp existente
        self.activos.clear()

        p = PowerUp(x, y, tipo)
        self.activos.append(p)
        return p

    def actualizar(self):
        """Actualiza todos los PowerUps y limpia los inactivos."""
        for p in self.activos:
            p.actualizar()

        self.activos = [p for p in self.activos if p.activo]

    def verificar_colision(self, tanque) -> PowerUp | None:
        """
        Verifica si el tanque tocó algún PowerUp.
        Retorna el PowerUp recogido o None.
        """
        for p in self.activos:
            if p.activo and p.colisiona_con(tanque):
                p.recoger()
                self.activos.remove(p)
                return p
        return None

    def hay_activo(self) -> bool:
        return len(self.activos) > 0

    def __repr__(self):
        return f"GestorPowerUps(activos={len(self.activos)})"