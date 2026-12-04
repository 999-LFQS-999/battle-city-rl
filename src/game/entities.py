# src/game/entities.py
# Clase base para todas las entidades del juego

class Entidad:
    """
    Clase base de la que heredan todos los objetos del juego.
    Define los atributos y comportamientos comunes a cualquier entidad.
    """

    def __init__(self, x: int, y: int, ancho: int, alto: int):
        # Posición en el mapa (en píxeles)
        self.x = x
        self.y = y

        # Dimensiones del sprite/hitbox
        self.ancho = ancho
        self.alto = alto

        # Estado general
        self.activo = True  # False = entidad eliminada del juego

    def actualizar(self):
        """
        Lógica de actualización por frame.
        Cada subclase sobreescribe este método con su propia lógica.
        """
        pass

    def renderizar(self, superficie):
        """
        Dibuja la entidad en la superficie de Pygame.
        Cada subclase sobreescribe este método con su propio sprite.
        """
        pass

    def obtener_rect(self):
        """
        Retorna un diccionario con los límites de la entidad.
        Útil para detección de colisiones básica.
        """
        return {
            "izquierda": self.x,
            "derecha":   self.x + self.ancho,
            "arriba":    self.y,
            "abajo":     self.y + self.alto
        }

    def colisiona_con(self, otra: "Entidad") -> bool:
        """
        Detecta si esta entidad colisiona con otra.
        Usa AABB (Axis-Aligned Bounding Box) — el método más simple y eficiente.
        """
        a = self.obtener_rect()
        b = otra.obtener_rect()

        return (
            a["izquierda"] < b["derecha"]  and
            a["derecha"]   > b["izquierda"] and
            a["arriba"]    < b["abajo"]    and
            a["abajo"]     > b["arriba"]
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"x={self.x}, y={self.y}, "
            f"activo={self.activo})"
        )

# --- CLASE TANQUE ---

class Tanque(Entidad):
    """
    Clase base para todos los tanques (jugador y enemigos).
    Define atributos y comportamientos comunes a cualquier tanque.
    """

    # Constantes de dirección
    ARRIBA    = 0
    DERECHA   = 1
    ABAJO     = 2
    IZQUIERDA = 3

    def __init__(self, x: int, y: int):
        # Todos los tanques miden 32x32 píxeles (1 celda del mapa)
        super().__init__(x, y, ancho=32, alto=32)

        # Atributos de movimiento
        self.velocidad     = 2       # píxeles por frame
        self.direccion     = self.ARRIBA

        # Atributos de combate
        self.vida          = 1
        self.vel_bala      = 4       # píxeles por frame de la bala
        self.danio_bala    = 1
        self.balas_max     = 1       # máximo de balas activas simultáneas
        self.balas_activas = 0       # contador actual

        # Estado
        self.invencible    = False
        self.timer_inv     = 0       # frames restantes de invencibilidad

    def puede_disparar(self) -> bool:
        """Retorna True si el tanque puede disparar en este frame."""
        return self.balas_activas < self.balas_max

    def recibir_danio(self, cantidad: int = 1):
        """
        Aplica daño al tanque si no es invencible.
        Marca como inactivo si la vida llega a 0.
        """
        if self.invencible:
            return

        self.vida -= cantidad

        if self.vida <= 0:
            self.activo = False

    def actualizar(self):
        """Actualiza timers de estado."""
        if self.invencible:
            self.timer_inv -= 1
            if self.timer_inv <= 0:
                self.invencible = False
                self.timer_inv  = 0

    def obtener_vector_direccion(self) -> tuple:
        """
        Retorna (dx, dy) según la dirección actual.
        Útil para calcular movimiento y spawn de balas.
        """
        vectores = {
            self.ARRIBA:    ( 0, -1),
            self.DERECHA:   ( 1,  0),
            self.ABAJO:     ( 0,  1),
            self.IZQUIERDA: (-1,  0),
        }
        return vectores[self.direccion]


# --- TANQUE JUGADOR ---

class TanqueJugador(Tanque):
    """
    Tanque controlado por el jugador (o por el agente RL).
    Tiene sistema de niveles de poder (1-4) y equipo (J1/J2).
    """

    def __init__(self, x: int, y: int, equipo: int = 1):
        super().__init__(x, y)

        self.equipo        = equipo  # 1 = Jugador 1, 2 = Jugador 2
        self.nivel_poder   = 1       # Sube con PowerUp estrella (máx 4)
        self.vidas         = 3       # Vidas restantes (no confundir con self.vida)

        # Nivel 1: defaults del Tanque base
        # Nivel 2: velocidad bala aumenta
        # Nivel 3: balas_max = 2
        # Nivel 4: bala destruye acero

        self.puede_destruir_acero = False

    def subir_nivel(self):
        """Sube el nivel de poder del tanque (máximo 4)."""
        if self.nivel_poder >= 4:
            return

        self.nivel_poder += 1

        if self.nivel_poder == 2:
            self.vel_bala = 6

        elif self.nivel_poder == 3:
            self.vel_bala  = 6
            self.balas_max = 2

        elif self.nivel_poder == 4:
            self.vel_bala             = 6
            self.balas_max            = 2
            self.puede_destruir_acero = True

    def perder_vida(self):
        """
        Pierde una vida. Si quedan vidas, respawnea con nivel 1.
        Si no quedan vidas, el tanque queda inactivo definitivamente.
        """
        self.vidas -= 1

        if self.vidas > 0:
            # Resetea al nivel 1
            self.nivel_poder          = 1
            self.vel_bala             = 4
            self.balas_max            = 2
            self.puede_destruir_acero = False
            self.vida                 = 1
            self.activo               = True
        else:
            self.activo = False

    def __repr__(self):
        return (
            f"TanqueJugador(equipo=J{self.equipo}, "
            f"nivel={self.nivel_poder}, "
            f"vidas={self.vidas}, "
            f"activo={self.activo})"
        )


# --- TANQUE ENEMIGO ---

class TanqueEnemigo(Tanque):
    """
    Tanque controlado por la IA del juego (no por el agente RL).
    Existen 4 tipos con distintas estadísticas.
    """

    # Tipos de enemigo
    BASIC  = "basic"
    FAST   = "fast"
    POWER  = "power"
    ARMOR  = "armor"

    # Estadísticas base por tipo
    # { tipo: (vida, velocidad, vel_bala, puntos) }
    STATS = {
        BASIC: (1, 2, 4, 100),
        FAST:  (1, 4, 4, 200),
        POWER: (1, 2, 6, 300),
        ARMOR: (4, 2, 4, 400),
    }

    def __init__(self, x: int, y: int, tipo: str = "basic"):
        super().__init__(x, y)

        self.tipo = tipo

        # Aplica estadísticas según tipo
        vida, velocidad, vel_bala, puntos = self.STATS[tipo]
        self.vida      = vida
        self.velocidad = velocidad
        self.vel_bala  = vel_bala
        self.puntos    = puntos

        # Los Armor plateados se vuelven rojos al quedar con 1 vida
        self.es_especial = False  # True = tiene PowerUp al morir

    def __repr__(self):
        return (
            f"TanqueEnemigo(tipo={self.tipo}, "
            f"vida={self.vida}, "
            f"puntos={self.puntos}, "
            f"activo={self.activo})"
        )