# src/game/mapa.py
# Sistema de mapa como matriz 2D (Tilemap)

import numpy as np

# --- CONSTANTES DE TERRENO ---
VACIO   = 0
LADRILLO = 1
ACERO   = 2
AGUA    = 3
ARBOL   = 4
HIELO   = 5
AGUILA  = 9

# Propiedades por tipo de celda
# { tipo: (transitable, destruible, oculta_tanque) }
PROPIEDADES = {
    VACIO:    (True,  False, False),
    LADRILLO: (False, True,  False),
    ACERO:    (False, False, False),
    AGUA:     (False, False, False),
    ARBOL:    (True,  False, True ),
    HIELO:    (True,  False, False),
    AGUILA:   (False, True,  False),
}


class Celda:
    """
    Representa una celda individual del mapa.
    El mapa es una grilla de 26x26 celdas de 32x32 píxeles cada una.
    """

    def __init__(self, tipo: int, fila: int, columna: int):
        self.tipo    = tipo
        self.fila    = fila
        self.columna = columna

        # Posición en píxeles
        self.x = columna * 32
        self.y = fila    * 32

        # Vida según tipo
        self.vida = 2 if tipo == LADRILLO else 1

        props = PROPIEDADES.get(tipo, (True, False, False))
        self.transitable     = props[0]
        self.destruible      = props[1]
        self.oculta_tanque   = props[2]

    def recibir_danio(self, cantidad: int = 1, es_acero: bool = False) -> bool:
        """
        Aplica daño a la celda.
        Retorna True si la celda fue destruida.
        El acero solo se destruye si es_acero=True (bala nivel 4).
        """
        if not self.destruible:
            return False

        if self.tipo == ACERO and not es_acero:
            return False

        self.vida -= cantidad

        if self.vida <= 0:
            self.tipo        = VACIO
            self.transitable = True
            self.destruible  = False
            return True

        return False

    def __repr__(self):
        nombres = {0:"Vacio", 1:"Ladrillo", 2:"Acero",
                   3:"Agua",  4:"Arbol",    5:"Hielo", 9:"Aguila"}
        return (f"Celda({nombres.get(self.tipo,'?')}, "
                f"f={self.fila}, c={self.columna})")


class Mapa:
    """
    Mapa del juego representado como matriz 2D de Celdas.
    Tamaño estándar Battle City: 26x26 celdas.
    """

    FILAS    = 26
    COLUMNAS = 26

    def __init__(self, datos: list = None):
        """
        datos: lista de listas con enteros (matriz 26x26).
        Si no se pasa, crea un mapa vacío.
        """
        if datos is None:
            datos = [[VACIO] * self.COLUMNAS for _ in range(self.FILAS)]

        self.grilla = [
            [Celda(datos[f][c], f, c)
             for c in range(self.COLUMNAS)]
            for f in range(self.FILAS)
        ]

        # Posición fija del Águila (fila 25, columna 12)
        self.aguila_destruida = False

    def obtener_celda(self, fila: int, columna: int) -> Celda:
        """Retorna la celda en (fila, columna). None si está fuera del mapa."""
        if 0 <= fila < self.FILAS and 0 <= columna < self.COLUMNAS:
            return self.grilla[fila][columna]
        return None

    def pixel_a_celda(self, px: int, py: int) -> tuple:
        """Convierte coordenadas en píxeles a (fila, columna)."""
        return (py // 32, px // 32)

    def es_transitable(self, fila: int, columna: int) -> bool:
        """Retorna True si un tanque puede moverse a esa celda."""
        celda = self.obtener_celda(fila, columna)
        if celda is None:
            return False
        return celda.transitable

    def es_hielo(self, fila: int, columna: int) -> bool:
        celda = self.obtener_celda(fila, columna)
        return celda is not None and celda.tipo == HIELO

    def a_numpy(self) -> np.ndarray:
        """
        Convierte la grilla a matriz numpy de enteros.
        Útil para el espacio de observación del agente RL.
        """
        return np.array([
            [self.grilla[f][c].tipo for c in range(self.COLUMNAS)]
            for f in range(self.FILAS)
        ], dtype=np.int32)

    def __repr__(self):
        return f"Mapa({self.FILAS}x{self.COLUMNAS})"