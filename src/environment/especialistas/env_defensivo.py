# src/environment/especialistas/env_defensivo.py
# Especialista Defensivo — protege el águila a toda costa

import numpy as np
from src.environment.battle_city_env import BattleCityEnv
from src.game.config import Config

cfg = Config()

AGUILA_X = 13 * cfg.TAM_CELDA
AGUILA_Y = 25 * cfg.TAM_CELDA


class EnvDefensivo(BattleCityEnv):
    """
    Especialista Defensivo.
    Objetivo único: que ningún enemigo llegue al águila.
    Intercepta amenazas, destruye balas enemigas, protege la base.

    Recompensas diseñadas para:
    - Posicionarse entre enemigos y el águila
    - Destruir enemigos que se acercan a la base
    - Esquivar balas enemigas
    - Mantener el águila viva el máximo tiempo posible
    """

    def __init__(self, render_mode=None, datos_mapa=None, multimap=False, umbral_precision=False, obs_size=44, random_spawns=False):
        super().__init__(
            render_mode=render_mode,
            datos_mapa=datos_mapa,
            modo_reward="defensivo",
            multimap=multimap,
            umbral_precision=umbral_precision,
            obs_size=obs_size,
            random_spawns=random_spawns
        )
        self._frames_vivo   = 0
        self._amenazas_ant  = 0

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._frames_vivo  = 0
        self._amenazas_ant = 0
        return obs, info

    def step(self, accion: int):
        obs, recompensa, terminado, truncated, info = super().step(accion)
        if terminado and self.juego.estado == "derrota":
            recompensa -= 10.0   # Penalización extrema por dejar destruir el águila
        return obs, recompensa, terminado, truncated, info

    def _calcular_reward_shaping(self, accion: int) -> float:
        reward = 0.0
        j      = self.juego.jugador
        MAX    = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # ----------------------------------------------------------
        # 1. SOBREVIVIR — recompensa por frame
        # El defensivo gana mientras el águila esté viva
        # ----------------------------------------------------------
        self._frames_vivo += 1
        reward += 0.005   # pequeño reward constante por sobrevivir

        # ----------------------------------------------------------
        # 2. MATAR ENEMIGOS CERCANOS AL ÁGUILA — prioridad máxima
        # Recompensa escalada por qué tan cerca estaba el enemigo
        # ----------------------------------------------------------
        puntos_actual = self.juego.puntuacion
        if puntos_actual > self._puntos_anterior:
            reward += 8.0   # kill base
            self._puntos_anterior = puntos_actual

        # ----------------------------------------------------------
        # 3. POSICIONARSE ENTRE ENEMIGOS Y ÁGUILA
        # El defensivo debe ser un escudo — estar en medio
        # ----------------------------------------------------------
        # Bonus de posición estratégica (Semicírculo protector en el frente)
        dist_x_base = abs(j.x - AGUILA_X)
        dist_y_base = abs(j.y - AGUILA_Y)
        # Semicírculo ideal: col 11 a 15, fila 21 a 23 (2 a 4 celdas arriba del águila)
        if dist_x_base <= 2 * cfg.TAM_CELDA and 2 * cfg.TAM_CELDA <= dist_y_base <= 4 * cfg.TAM_CELDA:
            reward += 0.05  # Fomenta patrullar justo enfrente de la base
        elif dist_x_base > 5 * cfg.TAM_CELDA or dist_y_base > 6 * cfg.TAM_CELDA:
            reward -= 0.05  # Penaliza alejarse demasiado si no hay tareas de combate

        amenazas_activas = 0
        for e in self.juego.spawner.activos:
            dist_e_aguila = abs(e.x - AGUILA_X) + abs(e.y - AGUILA_Y)
            dist_j_aguila = abs(j.x - AGUILA_X) + abs(j.y - AGUILA_Y)
            dist_j_e      = abs(j.x - e.x) + abs(j.y - e.y)

            if dist_e_aguila < 8 * cfg.TAM_CELDA:
                amenazas_activas += 1
                peligro = 1.0 - (dist_e_aguila / (8 * cfg.TAM_CELDA))

                # Bonus si el jugador está entre el enemigo y el águila
                if dist_j_aguila < dist_e_aguila:
                    reward += 0.1 * peligro   # bien posicionado

                # Bonus adicional si también está cerca del enemigo
                if dist_j_e < 4 * cfg.TAM_CELDA:
                    reward += 0.15 * peligro  # en posición de ataque

        # Penalización si hay amenazas y el defensivo no está cerca
        if amenazas_activas > 0:
            dist_j_aguila = abs(j.x - AGUILA_X) + abs(j.y - AGUILA_Y)
            if dist_j_aguila > 6 * cfg.TAM_CELDA:
                reward -= 0.1   # demasiado lejos de la base

        # ----------------------------------------------------------
        # 4. ESQUIVAR BALAS ENEMIGAS
        # Si hay bala enemiga cerca — alejarse vale la pena
        # ----------------------------------------------------------
        balas_enemigas = [
            b for b in self.juego.balas
            if b.activo and not isinstance(
                b.duenio,
                __import__('src.game.entities',
                           fromlist=['TanqueJugador']).TanqueJugador
            )
        ]
        for bala in balas_enemigas:
            dist_b = abs(bala.x - j.x) + abs(bala.y - j.y)
            if dist_b < 2 * cfg.TAM_CELDA:
                reward -= 0.3   # bala peligrosamente cerca

        # ----------------------------------------------------------
        # 5. PERDER VIDA — penalización fuerte
        # El defensivo no puede permitirse morir
        # ----------------------------------------------------------
        vidas_actual = j.vidas
        if vidas_actual < self._vidas_anterior:
            reward -= 5.0   # más severo que el agresivo
            self._vidas_anterior = vidas_actual

        # ----------------------------------------------------------
        # 6. DISPARO — solo cuando hay amenaza real
        # ----------------------------------------------------------
        if accion == 5:
            if self._enemigo_alineado():
                reward += 1.0
            elif self._frames_quieto > 10:
                reward -= 0.2

        # ----------------------------------------------------------
        # 7. ATASCADO — penalización moderada
        # El defensivo puede quedarse en posición estratégica
        # pero no pegado a una pared
        # ----------------------------------------------------------
        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 45:   # más tolerante que el agresivo
                reward -= 0.08
        else:
            self._frames_quieto = 0
            reward += 0.01
        self._pos_anterior = pos_actual

        return reward