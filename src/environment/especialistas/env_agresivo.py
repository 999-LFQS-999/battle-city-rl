# src/environment/especialistas/env_agresivo.py
# Especialista Agresivo — caza y destruye enemigos sin importar la base

import numpy as np
from src.environment.battle_city_env import BattleCityEnv
from src.game.config import Config
from src.game.entities import TanqueEnemigo

cfg = Config()


class EnvAgresivo(BattleCityEnv):
    """
    Especialista Agresivo.
    Objetivo único: cazar y destruir todos los enemigos.
    No le importa el águila — solo el combate.

    Recompensas diseñadas para:
    - Maximizar kills
    - Mantener movimiento activo hacia enemigos
    - Disparar solo cuando hay objetivo
    """

    def __init__(self, render_mode=None, datos_mapa=None, multimap=False, umbral_precision=False, esquivar_balas_agresivo=False, obs_size=44, random_spawns=False):
        super().__init__(
            render_mode=render_mode,
            datos_mapa=datos_mapa,
            modo_reward="agresivo",
            multimap=multimap,
            umbral_precision=umbral_precision,
            obs_size=obs_size,
            random_spawns=random_spawns
        )
        self._kills_anterior = 0
        self.esquivar_balas_agresivo = esquivar_balas_agresivo

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._kills_anterior = 0
        return obs, info

    def _calcular_reward_shaping(self, accion: int) -> float:
        reward = 0.0
        j      = self.juego.jugador
        MAX    = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # ----------------------------------------------------------
        # 1. MATAR ENEMIGOS — recompensa escalada por tipo
        # Basic=100pts, Fast=200, Power=300, Armor=400
        # ----------------------------------------------------------
        puntos_actual = self.juego.puntuacion
        if puntos_actual > self._puntos_anterior:
            ganados = puntos_actual - self._puntos_anterior
            # Escala: basic=+10, fast=+12, power=+14, armor=+16
            reward += 10.0 + (ganados / 50.0)
            self._puntos_anterior = puntos_actual

        # ----------------------------------------------------------
        # 2. ACERCARSE AL ENEMIGO — potential-based puro
        # El agresivo SIEMPRE debe moverse hacia el enemigo
        # ----------------------------------------------------------
        dist_actual = self._distancia_enemigo_cercano()
        if dist_actual is not None and self._dist_anterior is not None:
            phi_ant = -self._dist_anterior / MAX
            phi_act = -dist_actual / MAX
            reward += 0.99 * phi_act - phi_ant
        self._dist_anterior = dist_actual

        # ----------------------------------------------------------
        # 3. DISPARAR — solo recompensa con enemigo alineado
        # Sin bonus general — evita el óptimo local de disparar siempre
        # ----------------------------------------------------------
        if accion == 5:
            if self._enemigo_alineado():
                reward += 1.5    # disparo con objetivo — muy bueno
            elif self._distancia_enemigo_cercano() is not None:
                dist = self._distancia_enemigo_cercano()
                if dist < 3 * cfg.TAM_CELDA:
                    reward += 0.3   # enemigo muy cerca
                elif self._frames_quieto > 5:
                    reward -= 0.3   # disparar quieto sin objetivo
            else:
                reward -= 0.2    # sin enemigos — inútil

        # ----------------------------------------------------------
        # 4. PERDER VIDA — penalización moderada
        # El agresivo acepta riesgo pero no debe morir por descuido
        # ----------------------------------------------------------
        vidas_actual = j.vidas
        if vidas_actual < self._vidas_anterior:
            reward -= 2.0   # menor que el general — el agresivo es más arriesgado
            self._vidas_anterior = vidas_actual

        # ----------------------------------------------------------
        # 4.5 ESQUIVAR BALAS ENEMIGAS — penalización leve
        # Evita muertes tontas pero no lo hace cobarde
        # ----------------------------------------------------------
        if self.esquivar_balas_agresivo:
            balas_enemigas = [
                b for b in self.juego.balas
                if b.activo and not isinstance(
                    b.duenio,
                    __import__('src.game.entities', fromlist=['TanqueJugador']).TanqueJugador
                )
            ]
            for b in balas_enemigas:
                dist_b = abs(b.x - j.x) + abs(b.y - j.y)
                if dist_b < 2 * cfg.TAM_CELDA:
                    reward -= 0.30


        # ----------------------------------------------------------
        # 5. ATASCADO — penalización fuerte
        # El agresivo NUNCA debe quedarse quieto
        # ----------------------------------------------------------
        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 15:
                reward -= 0.15   # más agresivo que el general
            if self._frames_quieto > 45:
                reward -= 0.4
        else:
            self._frames_quieto = 0
            reward += 0.03
        self._pos_anterior = pos_actual

        return reward