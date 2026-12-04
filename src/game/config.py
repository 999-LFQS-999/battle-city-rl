# src/game/config.py
# Patrón Singleton — configuración global del juego

class Config:
    """
    Configuración global accesible desde cualquier módulo.
    Singleton: solo existe una instancia durante toda la ejecución.
    """

    _instancia = None

    def __new__(cls):
        if cls._instancia is None:
            cls._instancia = super().__new__(cls)
            cls._instancia._inicializar()
        return cls._instancia

    def _inicializar(self):
        # Modelos
        self.USAR_GPU_MODELOS = False
        self.USAR_SPRITES = True

        # Pantalla
        self.CELDAS_X      = 26
        self.CELDAS_Y      = 26
        self.TAM_CELDA     = 32
        self.ANCHO_JUEGO   = self.CELDAS_X * self.TAM_CELDA   # 832
        self.ALTO_JUEGO    = self.CELDAS_Y * self.TAM_CELDA   # 832
        self.ANCHO_HUD     = 200
        self.ANCHO_TOTAL   = self.ANCHO_JUEGO + self.ANCHO_HUD
        self.ALTO_TOTAL    = self.ALTO_JUEGO
        self.FPS           = 60
        self.TITULO        = "Battle City RL"

        # Colores (R, G, B)
        self.COLOR_FONDO       = (40,  40,  40)
        self.COLOR_LADRILLO    = (200, 100,  40)
        self.COLOR_ACERO       = (180, 180, 180)
        self.COLOR_AGUA        = ( 60, 120, 200)
        self.COLOR_ARBOL       = ( 30, 140,  30)
        self.COLOR_HIELO       = (180, 220, 240)
        self.COLOR_AGUILA      = (255, 215,   0)
        self.COLOR_JUGADOR     = ( 80, 200,  80)
        self.COLOR_ENEMIGO     = (200,  80,  80)
        self.COLOR_BALA        = (255, 255, 100)
        self.COLOR_HUD         = ( 20,  20,  20)
        self.COLOR_TEXTO       = (255, 255, 255)

        # Juego
        self.VELOCIDAD_JUGADOR = 2
        self.VELOCIDAD_BALA    = 6
        self.FPS_SPAWN         = 120   # frames entre spawns

    def __repr__(self):
        return (f"Config(pantalla={self.ANCHO_TOTAL}x{self.ALTO_TOTAL}, "
                f"fps={self.FPS})")