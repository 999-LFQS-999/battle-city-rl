# src/game/utils.py
# Funciones de utilidad para simetría y procesamiento de observaciones

import numpy as np

def espejar_observacion(obs) -> np.ndarray:
    """
    Invierte verticalmente una observación de 44 valores para simular
    que un tanque en el sector superior está jugando en el sector inferior.
    """
    if isinstance(obs, list):
        obs_mirrored = np.array(obs, dtype=np.float32)
    else:
        obs_mirrored = obs.copy()

    # 1. Invertir posiciones 'y' (eje vertical y en [-1, 1], se multiplica por -1)
    # obs[1]: jugador y
    obs_mirrored[1] = -obs_mirrored[1]

    # [4, 7, 10, 13]: enemigos y
    for i in range(4):
        base = 3 + i * 3
        obs_mirrored[base + 1] = -obs_mirrored[base + 1]

    # [16, 19, 22]: balas y
    for i in range(3):
        base = 15 + i * 3
        obs_mirrored[base + 1] = -obs_mirrored[base + 1]

    # 2. Invertir direcciones de los tanques
    # dir = direccion / 3.0 * 2 - 1
    # ARRIBA (-1.0) <-> ABAJO (0.33)
    # DERECHA (-0.33) y IZQUIERDA (1.0) quedan intactas.
    def mirror_dir_val(val):
        if abs(val - (-1.0)) < 0.05:
            return 0.33
        elif abs(val - 0.33) < 0.05:
            return -1.0
        return val

    obs_mirrored[2] = mirror_dir_val(obs_mirrored[2])
    for i in range(4):
        base = 3 + i * 3
        obs_mirrored[base + 2] = mirror_dir_val(obs_mirrored[base + 2])
    for i in range(3):
        base = 15 + i * 3
        obs_mirrored[base + 2] = mirror_dir_val(obs_mirrored[base + 2])

    # 3. Terreno adyacente (8 sensores alrededor)
    # Sensores: 0: arriba, 1: derecha, 2: abajo, 3: izquierda
    #           4: arriba-der, 5: abajo-der, 6: abajo-izq, 7: arriba-izq
    # En espejo vertical:
    # Sensor 0 (arriba) <-> Sensor 2 (abajo)
    # Sensor 4 (arriba-der) <-> Sensor 5 (abajo-der)
    # Sensor 7 (arriba-izq) <-> Sensor 6 (abajo-izq)
    arriba = obs_mirrored[28]
    abajo = obs_mirrored[30]
    obs_mirrored[28] = abajo
    obs_mirrored[30] = arriba

    arriba_der = obs_mirrored[32]
    abajo_der = obs_mirrored[33]
    obs_mirrored[32] = abajo_der
    obs_mirrored[33] = arriba_der

    abajo_izq = obs_mirrored[34]
    arriba_izq = obs_mirrored[35]
    obs_mirrored[34] = arriba_izq
    obs_mirrored[35] = abajo_izq

    # 4. Dirección al enemigo más cercano (sensores 38-41)
    # obs[38] = dx_e / mag_e (horizontal, queda igual)
    # obs[39] = dy_e / mag_e (vertical, se multiplica por -1)
    obs_mirrored[39] = -obs_mirrored[39]
    # obs[40] = dx_e > 0 (horizontal, queda igual)
    # obs[41] = dy_e > 0 (vertical, se multiplica por -1)
    obs_mirrored[41] = -obs_mirrored[41]

    # 5. Radar de balas en 48 variables (obs[44-47])
    if len(obs_mirrored) >= 48:
        # obs[44]: dx_b / mag_b (horizontal, queda igual)
        # obs[45]: dy_b / mag_b (vertical, se multiplica por -1)
        obs_mirrored[45] = -obs_mirrored[45]
        # obs[46]: b_cerca.dx (horizontal, queda igual)
        # obs[47]: b_cerca.dy (vertical, se multiplica por -1)
        obs_mirrored[47] = -obs_mirrored[47]

    return obs_mirrored

def espejar_accion(accion: int) -> int:
    """
    Invierte las acciones de movimiento vertical.
    Acción 1 (Arriba) <-> Acción 3 (Abajo)
    """
    if accion == 1:
        return 3
    if accion == 3:
        return 1
    return accion
