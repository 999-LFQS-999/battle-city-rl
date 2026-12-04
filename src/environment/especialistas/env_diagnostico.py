# src/environment/especialistas/env_diagnostico.py
# Entorno de diagnóstico — prueba capacidades específicas del agente
# NO modifica battle_city_env.py — hereda y extiende

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.environment.battle_city_env import BattleCityEnv
from src.game.config import Config
from assets.maps.diagnostico.mapas import MAPAS_DIAGNOSTICO

cfg = Config()


class EnvDiagnostico(BattleCityEnv):
    """
    Entorno de diagnóstico que hereda de BattleCityEnv.
    Agrega métricas específicas por escenario para medir
    exactamente qué capacidad está probando el agente.

    No modifica la lógica base — solo agrega observación
    y registro de métricas diagnósticas.
    """

    def __init__(self, nombre_mapa: str = "muro_frontal",
                 render_mode=None, modo_reward="diagnostico", obs_size=44):

        assert nombre_mapa in MAPAS_DIAGNOSTICO, \
            f"Mapa '{nombre_mapa}' no existe. Opciones: {list(MAPAS_DIAGNOSTICO.keys())}"

        self.nombre_mapa = nombre_mapa
        datos_mapa = MAPAS_DIAGNOSTICO[nombre_mapa]

        super().__init__(
            render_mode=render_mode,
            datos_mapa=datos_mapa,
            modo_reward=modo_reward,
            obs_size=obs_size
        )

        # Métricas de diagnóstico por episodio
        self._metricas = {
            "ladrillos_destruidos": 0,
            "balas_disparadas":     0,
            "frames_quieto_total":  0,
            "min_dist_aguila":      float('inf'),
            "kills":                0,
        }

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        # Resetea métricas
        self._metricas = {
            "ladrillos_destruidos": 0,
            "balas_disparadas":     0,
            "frames_quieto_total":  0,
            "min_dist_aguila":      float('inf'),
            "kills":                0,
        }
        self._ladrillos_ini = self._contar_ladrillos()

        return obs, info

    def step(self, accion):
        obs, reward, done, truncated, info = super().step(accion)

        # Actualiza métricas
        if int(accion) == 5:
            self._metricas["balas_disparadas"] += 1

        ladrillos_actual = self._contar_ladrillos()
        self._metricas["ladrillos_destruidos"] = (
            self._ladrillos_ini - ladrillos_actual
        )

        if self.juego and self.juego.spawner.activos:
            AGUILA_X = 13 * cfg.TAM_CELDA
            AGUILA_Y = 25 * cfg.TAM_CELDA
            for e in self.juego.spawner.activos:
                dist = abs(e.x - AGUILA_X) + abs(e.y - AGUILA_Y)
                if dist < self._metricas["min_dist_aguila"]:
                    self._metricas["min_dist_aguila"] = dist

        self._metricas["kills"] = info.get("enemigos_eliminados", 0)

        if self._frames_quieto > 0:
            self._metricas["frames_quieto_total"] += 1

        # Agrega métricas al info
        info["diagnostico"] = dict(self._metricas)
        info["mapa"]        = self.nombre_mapa

        return obs, reward, done, truncated, info

    def _contar_ladrillos(self) -> int:
        if self.juego is None:
            return 0
        return sum(
            1 for fila in self.juego.mapa.grilla
            for celda in fila
            if celda.tipo == 1   # LADRILLO
        )

    def _calcular_reward_shaping(self, accion: int) -> float:
        """
        Reward de diagnóstico — minimalista.
        Solo señales claras para medir comportamiento puro.
        """
        reward = 0.0
        j = self.juego.jugador

        # Matar enemigos — señal principal
        puntos_actual = self.juego.puntuacion
        if puntos_actual > self._puntos_anterior:
            reward += 10.0
            self._puntos_anterior = puntos_actual

        # Perder vida
        vidas_actual = j.vidas
        if vidas_actual < self._vidas_anterior:
            reward -= 5.0
            self._vidas_anterior = vidas_actual

        # Destruir ladrillo — recompensa en mapa muro_frontal
        ladrillos_actual = self._contar_ladrillos()
        if hasattr(self, '_ladrillos_ini'):
            destruidos = self._ladrillos_ini - ladrillos_actual
            if destruidos > self._metricas["ladrillos_destruidos"]:
                reward += 0.5   # nuevo ladrillo destruido

        # Atascado
        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 30:
                reward -= 0.1
        else:
            self._frames_quieto = 0
            reward += 0.01
        self._pos_anterior = pos_actual

        return reward