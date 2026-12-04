# assets/maps/diagnostico/mapas.py
# Micro-entornos controlados para diagnóstico del agente
# Cada mapa prueba una capacidad específica

# ------------------------------------------------------------------
# MAPA 1 — MURO ENTRE JUGADOR Y ENEMIGO
# Prueba: ¿el agente entiende que debe romper el muro para atacar?
# Jugador en fila 24, enemigo en fila 2, muro de ladrillos en fila 12
# ------------------------------------------------------------------
MURO_FRONTAL = [[0]*26 for _ in range(26)]
# Muro horizontal de ladrillos en el centro
for col in range(8, 18):
    MURO_FRONTAL[12][col] = 1   # ladrillo
# Águila
MURO_FRONTAL[25][13] = 9
# Spawn enemigo fijo arriba al centro
# (el spawner lo colocará en fila 0, col 12)


# ------------------------------------------------------------------
# MAPA 2 — CORREDOR DE FUEGO DIRECTO
# Prueba: ¿el agente dispara cuando tiene línea de visión clara?
# Pasillo vertical despejado, enemigo directo arriba del jugador
# ------------------------------------------------------------------
CORREDOR_VERTICAL = [[1]*26 for _ in range(26)]  # todo ladrillo
# Abre un pasillo vertical central
for fila in range(26):
    for col in range(11, 15):
        CORREDOR_VERTICAL[fila][col] = 0   # vacío
# Águila al fondo del pasillo
CORREDOR_VERTICAL[25][13] = 9
# Bordes libres para spawn
CORREDOR_VERTICAL[0][12]  = 0
CORREDOR_VERTICAL[0][13]  = 0
CORREDOR_VERTICAL[0][14]  = 0


# ------------------------------------------------------------------
# MAPA 3 — DEFENSA DEL ÁGUILA BAJO PRESIÓN
# Prueba: ¿el agente se posiciona entre enemigos y el águila?
# Águila expuesta, enemigos spawneando cerca
# ------------------------------------------------------------------
DEFENSA_AGUILA = [[0]*26 for _ in range(26)]
# Solo protección mínima del águila
DEFENSA_AGUILA[24][12] = 1
DEFENSA_AGUILA[24][13] = 1
DEFENSA_AGUILA[24][14] = 1
DEFENSA_AGUILA[25][12] = 1
DEFENSA_AGUILA[25][14] = 1
DEFENSA_AGUILA[25][13] = 9   # águila


# ------------------------------------------------------------------
# MAPA 4 — ESQUIVAR BALAS EN ESPACIO ABIERTO
# Prueba: ¿el agente aprende a esquivar balas enemigas?
# Mapa casi vacío, sin dónde esconderse
# ------------------------------------------------------------------
CAMPO_ABIERTO = [[0]*26 for _ in range(26)]
# Solo el águila
CAMPO_ABIERTO[25][13] = 9
# Algunos obstáculos mínimos para dar opciones de cobertura
for col in [4, 8, 17, 21]:
    CAMPO_ABIERTO[12][col] = 2   # acero — indestructible


# ------------------------------------------------------------------
# MAPA 5 — LABERINTO SIMPLE
# Prueba: ¿el agente navega sin quedarse atascado?
# Pasillos simples que requieren girar para avanzar
# ------------------------------------------------------------------
LABERINTO = [[1]*26 for _ in range(26)]
# Pasillos horizontales
for col in range(1, 25):
    LABERINTO[4][col]  = 0
    LABERINTO[12][col] = 0
    LABERINTO[20][col] = 0
# Conexiones verticales
for fila in range(4, 13):
    LABERINTO[fila][4]  = 0
    LABERINTO[fila][20] = 0
for fila in range(12, 21):
    LABERINTO[fila][12] = 0
    LABERINTO[fila][24] = 0
# Águila accesible
LABERINTO[25][13] = 0
LABERINTO[25][13] = 9


# Diccionario para acceso por nombre
MAPAS_DIAGNOSTICO = {
    "muro_frontal":      MURO_FRONTAL,
    "corredor_vertical": CORREDOR_VERTICAL,
    "defensa_aguila":    DEFENSA_AGUILA,
    "campo_abierto":     CAMPO_ABIERTO,
    "laberinto":         LABERINTO,
}

# Al final de cada mapa, garantiza puntos de spawn libres
def _limpiar_spawns(mapa):
    """Garantiza que los 3 puntos de spawn estén libres."""
    for col in [0, 12, 24]:
        mapa[0][col] = 0   # fila 0 siempre libre
    return mapa

MURO_FRONTAL      = _limpiar_spawns(MURO_FRONTAL)
CORREDOR_VERTICAL = _limpiar_spawns(CORREDOR_VERTICAL)
DEFENSA_AGUILA    = _limpiar_spawns(DEFENSA_AGUILA)
CAMPO_ABIERTO     = _limpiar_spawns(CAMPO_ABIERTO)
LABERINTO         = _limpiar_spawns(LABERINTO)


# ------------------------------------------------------------------
# MAPAS DIAGNÓSTICO AGRESIVO
# ------------------------------------------------------------------

# Agresivo 1 — Corredor de fuego
# Prueba: ¿dispara cuando tiene línea de visión directa?
AGRESIVO_CORREDOR = [[0]*26 for _ in range(26)]
for fila in range(26):
    for col in range(26):
        if col not in range(11, 15):
            AGRESIVO_CORREDOR[fila][col] = 1
for col in range(11, 15):
    AGRESIVO_CORREDOR[0][col]  = 0
    AGRESIVO_CORREDOR[25][col] = 0
AGRESIVO_CORREDOR[25][13] = 9

# Agresivo 2 — Caza en campo abierto
# Prueba: ¿persigue activamente a los enemigos?
AGRESIVO_CAZA = [[0]*26 for _ in range(26)]
AGRESIVO_CAZA[25][13] = 9
for col in [4, 10, 15, 21]:
    AGRESIVO_CAZA[8][col]  = 2
    AGRESIVO_CAZA[16][col] = 2

# Agresivo 3 — Emboscada con ladrillos
# Prueba: ¿destruye ladrillos para alcanzar enemigos?
AGRESIVO_EMBOSCADA = [[0]*26 for _ in range(26)]
for col in range(4, 22):
    AGRESIVO_EMBOSCADA[8][col]  = 1
    AGRESIVO_EMBOSCADA[16][col] = 1
AGRESIVO_EMBOSCADA[8][13]  = 0
AGRESIVO_EMBOSCADA[16][13] = 0
AGRESIVO_EMBOSCADA[25][13] = 9

# ------------------------------------------------------------------
# MAPAS DIAGNÓSTICO DEFENSIVO
# ------------------------------------------------------------------

# Defensivo 1 — Base bajo asedio
# Prueba: ¿intercepta enemigos que van directo al águila?
DEFENSIVO_ASEDIO = [[0]*26 for _ in range(26)]
DEFENSIVO_ASEDIO[25][13] = 9
DEFENSIVO_ASEDIO[24][12] = 1
DEFENSIVO_ASEDIO[24][13] = 1
DEFENSIVO_ASEDIO[24][14] = 1

# Defensivo 2 — Múltiples flancos
# Prueba: ¿prioriza la amenaza más cercana al águila?
DEFENSIVO_FLANCOS = [[0]*26 for _ in range(26)]
DEFENSIVO_FLANCOS[25][13] = 9
for col in [4, 12, 20]:
    DEFENSIVO_FLANCOS[24][col] = 1
    DEFENSIVO_FLANCOS[23][col] = 1

# Defensivo 3 — Corredor de defensa
# Prueba: ¿se posiciona en el corredor para interceptar?
DEFENSIVO_CORREDOR = [[1]*26 for _ in range(26)]
for fila in range(26):
    DEFENSIVO_CORREDOR[fila][12] = 0
    DEFENSIVO_CORREDOR[fila][13] = 0
    DEFENSIVO_CORREDOR[fila][14] = 0
DEFENSIVO_CORREDOR[25][13] = 9
for col in [0, 12, 24]:
    DEFENSIVO_CORREDOR[0][col] = 0

# ------------------------------------------------------------------
# MAPAS DIAGNÓSTICO ENEMIGO
# ------------------------------------------------------------------

# Enemigo 1 — Asalto frontal
# Prueba: ¿los enemigos avanzan directo al águila?
ENEMIGO_ASALTO = [[0]*26 for _ in range(26)]
ENEMIGO_ASALTO[25][13] = 9
ENEMIGO_ASALTO[24][12] = 1
ENEMIGO_ASALTO[24][14] = 1

# Enemigo 2 — Flanqueo
# Prueba: ¿rodean los obstáculos para llegar al águila?
ENEMIGO_FLANQUEO = [[0]*26 for _ in range(26)]
for col in range(8, 18):
    ENEMIGO_FLANQUEO[12][col] = 2
ENEMIGO_FLANQUEO[25][13] = 9

# Enemigo 3 — Destrucción de base
# Prueba: ¿destruyen los ladrillos que protegen el águila?
ENEMIGO_BASE = [[0]*26 for _ in range(26)]
for col in range(10, 16):
    ENEMIGO_BASE[20][col] = 1
    ENEMIGO_BASE[21][col] = 1
ENEMIGO_BASE[25][13] = 9
ENEMIGO_BASE[24][12] = 1
ENEMIGO_BASE[24][13] = 1
ENEMIGO_BASE[24][14] = 1


# Asegura spawns libres en todos los mapas
def _limpiar_spawns(mapa):
    for col in [0, 12, 24]:
        mapa[0][col] = 0
    return mapa

AGRESIVO_CORREDOR  = _limpiar_spawns(AGRESIVO_CORREDOR)
AGRESIVO_CAZA      = _limpiar_spawns(AGRESIVO_CAZA)
AGRESIVO_EMBOSCADA = _limpiar_spawns(AGRESIVO_EMBOSCADA)
DEFENSIVO_ASEDIO   = _limpiar_spawns(DEFENSIVO_ASEDIO)
DEFENSIVO_FLANCOS  = _limpiar_spawns(DEFENSIVO_FLANCOS)
DEFENSIVO_CORREDOR = _limpiar_spawns(DEFENSIVO_CORREDOR)
ENEMIGO_ASALTO     = _limpiar_spawns(ENEMIGO_ASALTO)
ENEMIGO_FLANQUEO   = _limpiar_spawns(ENEMIGO_FLANQUEO)
ENEMIGO_BASE       = _limpiar_spawns(ENEMIGO_BASE)

MAPAS_AGRESIVO = {
    "corredor":  (AGRESIVO_CORREDOR,  "Corredor de fuego directo"),
    "caza":      (AGRESIVO_CAZA,      "Caza en campo abierto"),
    "emboscada": (AGRESIVO_EMBOSCADA, "Emboscada con ladrillos"),
}

MAPAS_DEFENSIVO = {
    "asedio":    (DEFENSIVO_ASEDIO,   "Base bajo asedio"),
    "flancos":   (DEFENSIVO_FLANCOS,  "Múltiples flancos"),
    "corredor":  (DEFENSIVO_CORREDOR, "Corredor de defensa"),
}

MAPAS_ENEMIGO = {
    "asalto":    (ENEMIGO_ASALTO,     "Asalto frontal al águila"),
    "flanqueo":  (ENEMIGO_FLANQUEO,   "Flanqueo con obstáculos"),
    "base":      (ENEMIGO_BASE,       "Destrucción de base"),
}