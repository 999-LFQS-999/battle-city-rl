# src/environment/battle_city_env.py
# Entorno Gymnasium — puente entre el Juego y el agente RL

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import random
from src.game.juego   import Juego
from src.game.config  import Config
from assets.maps.nivel_01 import NIVEL_01
from assets.maps.niveles import NIVEL_02, NIVEL_03, NIVEL_04, NIVEL_05

from src.game.entities import TanqueEnemigo

cfg = Config()


class BattleCityEnv(gym.Env):
    """
    Entorno Gymnasium para Battle City.

    Espacio de observación:
        Box(-1.0, 1.0, shape=(44,), dtype=float32) — vector normalizado de 44 features
        (distancias relativas a enemigos/balas/águila, orientación y terreno local).

    Espacio de acciones:
        Discrete(6) — 0=quieto 1=arriba 2=derecha 3=abajo 4=izquierda 5=disparar

    Recompensas con forma (reward shaping):
        Fase A — solo movimiento:
            +0.02 por moverse (no quedarse quieto)
            +0.99 * (distancia anterior - distancia actual) al enemigo más cercano
            -0.15 por quedarse quieto > 20 frames
        Fase B — reward completo balanceado:
            +5.0 por matar enemigo (puntuación aumenta)
            -3.0 por perder vida
            -0.2 por disparar quieto > 10 frames
            +0.99 * (distancia anterior - distancia actual) al enemigo más cercano
            -0.05 * peligro de que un enemigo alcance el águila (basado en distancia al águila)
            -0.1 por quedarse quieto > 20 frames, -0.3 por quedarse quieto > 60 frames
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": cfg.FPS} # Opciones de renderizado

    def __init__(self, render_mode=None, datos_mapa=None, modo_reward="completo", multimap=False, umbral_precision=False, obs_size=44, random_spawns=False):
        super().__init__()
        self.render_mode  = render_mode
        self.datos_mapa   = datos_mapa or NIVEL_01
        self.modo_reward  = modo_reward
        self.multimap     = multimap
        self.umbral_precision = umbral_precision
        self.obs_size     = obs_size
        self.random_spawns = random_spawns
        self.window_closed = False

        if self.multimap:
            self.lista_mapas = [NIVEL_01, NIVEL_02, NIVEL_03, NIVEL_04, NIVEL_05]

        self.juego        = None
        self.renderer     = None
        self._puntos_anterior  = 0
        self._vidas_anterior   = 3
        self._dist_anterior    = None
        self._pos_anterior     = None
        self._frames_quieto    = 0

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_size,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)

    # ------------------------------------------------------------------
    # GYMNASIUM API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.multimap:
            self.datos_mapa = random.choice(self.lista_mapas)

        self.juego = Juego(self.datos_mapa, random_spawns=self.random_spawns)

        self._puntos_anterior = 0
        self._vidas_anterior  = self.juego.jugador.vidas
        self._dist_anterior   = None
        self._pos_anterior    = (self.juego.jugador.x, self.juego.jugador.y)
        self._frames_quieto   = 0
        self.window_closed    = False

        obs  = self._obtener_observacion()
        info = self._obtener_info()

        if self.render_mode == "human":
            self._init_renderer()

        return obs, info

    def step(self, accion: int):
        assert self.juego is not None, "Llama reset() antes de step()"

        accion = int(accion)

        if self.window_closed:
            return self._obtener_observacion(), 0.0, True, True, self._obtener_info()

        recompensa, terminado, _ = self.juego.step(int(accion))

        # Reward shaping
        recompensa += self._calcular_reward_shaping(accion)

        # Bonus victoria/derrota
        if terminado:
            if self.juego.estado == "victoria":
                recompensa += 5.0
            elif self.juego.estado == "derrota":
                recompensa -= 5.0

        obs       = self._obtener_observacion()
        truncated = False
        info      = self._obtener_info()

        if self.render_mode == "human":
            self._renderizar()
            if self.window_closed:
                terminado = True
                truncated = True

        return obs, recompensa, terminado, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._obtener_rgb()

    def close(self):
        if self.renderer is not None:
            self.renderer.cerrar()
            self.renderer = None

    # ------------------------------------------------------------------
    # REWARD SHAPING
    # ------------------------------------------------------------------

    def _calcular_reward_shaping(self, accion: int) -> float:
        if self.modo_reward == "movimiento":
            return self._reward_movimiento(accion)
        if self.modo_reward == "agresivo":
            return self._reward_agresivo(accion)
        if self.modo_reward == "defensivo":
            return self._reward_defensivo(accion)
        return self._reward_completo(accion)

    def _reward_movimiento(self, accion: int) -> float:
        reward = 0.0
        j   = self.juego.jugador
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        dist_actual = self._distancia_enemigo_cercano()
        if dist_actual is not None and self._dist_anterior is not None:
            reward += 0.99 * (-dist_actual/MAX) - (-self._dist_anterior/MAX)
        self._dist_anterior = dist_actual

        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 20:
                reward -= 0.1
        else:
            self._frames_quieto = 0
            reward += 0.02
        self._pos_anterior = pos_actual
        return reward

    def _reward_agresivo(self, accion: int) -> float:
        """
        Especialista agresivo — maximiza kills moviéndose activamente.
        Sin bonus de disparo — emerge naturalmente al acercarse.
        """
        reward = 0.0
        j   = self.juego.jugador
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # Kills — señal principal fuerte
        puntos_actual = self.juego.puntuacion
        if puntos_actual > self._puntos_anterior:
            ganados = puntos_actual - self._puntos_anterior
            reward += 8.0 + ganados / 50.0
            self._puntos_anterior = puntos_actual

        # Perder vida — penalización moderada (agresivo acepta riesgo)
        vidas_actual = j.vidas
        if vidas_actual < self._vidas_anterior:
            reward -= 2.0
            self._vidas_anterior = vidas_actual

        # Acercarse al enemigo — potential-based
        dist_actual = self._distancia_enemigo_cercano()
        if dist_actual is not None and self._dist_anterior is not None:
            reward += 0.99 * (-dist_actual/MAX) - (-self._dist_anterior/MAX)
        self._dist_anterior = dist_actual

        # Atascado — penalización fuerte, el agresivo SIEMPRE se mueve
        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 15:
                reward -= 0.2
            if self._frames_quieto > 45:
                reward -= 0.5
        else:
            self._frames_quieto = 0
            reward += 0.03
        self._pos_anterior = pos_actual

        # Disparo — solo penaliza si dispara quieto
        if accion == 5 and self._frames_quieto > 10:
            reward -= 0.25

        return reward

    def _reward_defensivo(self, accion: int) -> float:
        """
        Especialista defensivo — protege el águila interceptando amenazas.
        """
        reward = 0.0
        j        = self.juego.jugador
        MAX      = float(cfg.CELDAS_X * cfg.TAM_CELDA)
        AGUILA_X = 13 * cfg.TAM_CELDA
        AGUILA_Y = 25 * cfg.TAM_CELDA

        # Sobrevivir — pequeño reward constante
        reward += 0.003

        # Kills — especialmente valiosos si el enemigo estaba cerca
        puntos_actual = self.juego.puntuacion
        if puntos_actual > self._puntos_anterior:
            reward += 8.0
            self._puntos_anterior = puntos_actual

        # Perder vida — penalización fuerte
        vidas_actual = j.vidas
        if vidas_actual < self._vidas_anterior:
            reward -= 5.0
            self._vidas_anterior = vidas_actual

        # Posicionarse entre enemigos y águila
        for e in self.juego.spawner.activos:
            dist_e_ag = abs(e.x - AGUILA_X) + abs(e.y - AGUILA_Y)
            dist_j_ag = abs(j.x - AGUILA_X) + abs(j.y - AGUILA_Y)
            if dist_e_ag < 8 * cfg.TAM_CELDA:
                peligro = 1.0 - dist_e_ag / (8 * cfg.TAM_CELDA)
                if dist_j_ag < dist_e_ag:
                    reward += 0.08 * peligro
                if abs(j.x - e.x) + abs(j.y - e.y) < 4 * cfg.TAM_CELDA:
                    reward += 0.12 * peligro

        # Atascado — tolerante, puede mantener posición estratégica
        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 60:
                reward -= 0.06
        else:
            self._frames_quieto = 0
            reward += 0.01
        self._pos_anterior = pos_actual

        # Disparo — solo cuando hay objetivo
        if accion == 5:
            if self._enemigo_alineado():
                reward += 0.8
            elif self._frames_quieto > 15:
                reward -= 0.15

        return reward

    def _reward_completo(self, accion: int) -> float:
        """Reward general balanceado."""
        reward = 0.0
        j   = self.juego.jugador
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        puntos_actual = self.juego.puntuacion
        if puntos_actual > self._puntos_anterior:
            reward += 8.0
            self._puntos_anterior = puntos_actual

        vidas_actual = j.vidas
        if vidas_actual < self._vidas_anterior:
            reward -= 3.0
            self._vidas_anterior = vidas_actual

        dist_actual = self._distancia_enemigo_cercano()
        if dist_actual is not None and self._dist_anterior is not None:
            reward += 0.99 * (-dist_actual/MAX) - (-self._dist_anterior/MAX)
        self._dist_anterior = dist_actual

        # --- Penalización por estar atascado ---
        pos_actual = (j.x, j.y)
        if pos_actual == self._pos_anterior:
            self._frames_quieto += 1
            if self._frames_quieto > 30:
                reward -= 0.08
            if self._frames_quieto > 60:
                reward -= 0.25   # Penalización reforzada por atascarse contra paredes de acero
        else:
            self._frames_quieto = 0
            reward += 0.02
        self._pos_anterior = pos_actual

        # --- Esquivar balas hostiles ---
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
                reward -= 0.20   # Evasión de balas para el modelo general

        if accion == 5 and self._frames_quieto > 10:
            reward -= 0.2

        return reward

    def _distancia_enemigo_cercano(self) -> float | None:
        """Distancia en píxeles al enemigo más cercano. None si no hay."""
        j       = self.juego.jugador
        activos = self.juego.spawner.activos

        if not activos:
            return None

        distancias = [
            abs(e.x - j.x) + abs(e.y - j.y)   # distancia Manhattan
            for e in activos
        ]
        return min(distancias)

    def _enemigo_alineado(self) -> bool:
        """
        True si hay un enemigo en la misma fila o columna
        que el jugador, en la dirección que apunta el cañón.
        Umbral: 3 celdas de tolerancia lateral.
        """
        j       = self.juego.jugador
        activos = self.juego.spawner.activos

        if not activos:
            return False

        dx, dy = j.obtener_vector_direccion()
        factor = 1.0 if self.umbral_precision else 3.0
        umbral  = factor * cfg.TAM_CELDA

        for e in activos:
            ex = e.x - j.x
            ey = e.y - j.y

            if dx == 0:   # movimiento vertical
                if abs(ex) < umbral and ey * dy > 0:
                    return True
            else:         # movimiento horizontal
                if abs(ey) < umbral and ex * dx > 0:
                    return True

        return False

    # ------------------------------------------------------------------
    # OBSERVACIÓN — 6 canales
    # ------------------------------------------------------------------

    def _obtener_observacion(self) -> np.ndarray:
        """
        Observación vectorial normalizada — 44 o 48 valores.

        [0-2]   jugador: x, y, dirección
        [3-14]  4 enemigos: x, y, dirección (0 si no existe)
        [15-23] 3 balas: x, y, dirección (0 si no existe)
        [24-27] estado: dist_enemigo, alineado, vidas, nivel
        [28-35] terreno en las 8 celdas adyacentes al jugador
        [36-37] distancia y dirección al águila
        [38-41] dirección al enemigo más cercano (dx, dy normalizados)
        [42-43] distancia a bala enemiga más cercana, hay_bala_peligrosa
        [44-47] posición relativa y vector de dirección de la bala hostil más cercana (si obs_size=48)
        """
        obs = np.zeros(self.obs_size, dtype=np.float32)
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)
        j   = self.juego.jugador

        # --- Jugador (0-2) ---
        obs[0] = (j.x / MAX) * 2 - 1
        obs[1] = (j.y / MAX) * 2 - 1
        obs[2] = j.direccion / 3.0 * 2 - 1

        # --- Enemigos máx 4 (3-14) ---
        enemigos = self.juego.spawner.activos[:4]
        for i, e in enumerate(enemigos):
            base = 3 + i * 3
            obs[base]     = (e.x / MAX) * 2 - 1
            obs[base + 1] = (e.y / MAX) * 2 - 1
            obs[base + 2] = e.direccion / 3.0 * 2 - 1

        # --- Balas activas máx 3 (15-23) ---
        balas = [b for b in self.juego.balas if b.activo][:3]
        for i, b in enumerate(balas):
            base = 15 + i * 3
            obs[base]     = (b.x / MAX) * 2 - 1
            obs[base + 1] = (b.y / MAX) * 2 - 1
            obs[base + 2] = b.direccion / 3.0 * 2 - 1

        # --- Estado general (24-27) ---
        dist = self._distancia_enemigo_cercano()
        obs[24] = (dist / MAX) * 2 - 1 if dist is not None else 0.0
        obs[25] = 1.0 if self._enemigo_alineado() else -1.0
        obs[26] = (j.vidas / 3.0) * 2 - 1
        obs[27] = (j.nivel_poder / 4.0) * 2 - 1

        # --- Terreno adyacente — 8 celdas alrededor (28-35) ---
        # 0=transitable, 1=bloqueado
        # orden: arriba, derecha, abajo, izquierda,
        #        arriba-der, abajo-der, abajo-izq, arriba-izq
        fila_j = j.y // cfg.TAM_CELDA
        col_j  = j.x // cfg.TAM_CELDA
        vecinos = [
            (-1,  0), ( 0,  1), ( 1,  0), ( 0, -1),
            (-1,  1), ( 1,  1), ( 1, -1), (-1, -1),
        ]
        for i, (df, dc) in enumerate(vecinos):
            celda = self.juego.mapa.obtener_celda(fila_j + df, col_j + dc)
            if celda is None:
                obs[28 + i] = 1.0   # borde del mapa = bloqueado
            else:
                obs[28 + i] = 0.0 if celda.transitable else 1.0

        # --- Dirección y distancia al águila (36-37) ---
        aguila_fila, aguila_col = 25, 13
        aguila_x = aguila_col * cfg.TAM_CELDA
        aguila_y = aguila_fila * cfg.TAM_CELDA
        dist_aguila = abs(j.x - aguila_x) + abs(j.y - aguila_y)
        obs[36] = (dist_aguila / MAX) * 2 - 1

        # Dirección normalizada hacia el águila
        dx_ag = aguila_x - j.x
        dy_ag = aguila_y - j.y
        mag   = max(abs(dx_ag) + abs(dy_ag), 1)
        obs[37] = dx_ag / mag   # componente x hacia águila

        # --- Dirección al enemigo más cercano (38-41) ---
        if enemigos:
            e_cerca = min(enemigos, key=lambda e: abs(e.x-j.x)+abs(e.y-j.y))
            dx_e = e_cerca.x - j.x
            dy_e = e_cerca.y - j.y
            mag_e = max(abs(dx_e) + abs(dy_e), 1)
            obs[38] = dx_e / mag_e
            obs[39] = dy_e / mag_e
            obs[40] = 1.0 if dx_e > 0 else -1.0   # enemigo a la derecha/izquierda
            obs[41] = 1.0 if dy_e > 0 else -1.0   # enemigo abajo/arriba

        # --- Bala enemiga más cercana (42-43) ---
        balas_enemigas = [
            b for b in self.juego.balas
            if b.activo and not isinstance(b.duenio, __import__(
                'src.game.entities', fromlist=['TanqueJugador']
            ).TanqueJugador)
        ]
        if balas_enemigas:
            b_cerca = min(
                balas_enemigas,
                key=lambda b: abs(b.x - j.x) + abs(b.y - j.y)
            )
            dist_b = abs(b_cerca.x - j.x) + abs(b_cerca.y - j.y)
            obs[42] = (dist_b / MAX) * 2 - 1
            obs[43] = 1.0   # hay bala enemiga peligrosa
            
            if self.obs_size >= 48:
                dx_b = b_cerca.x - j.x
                dy_b = b_cerca.y - j.y
                mag_b = max(abs(dx_b) + abs(dy_b), 1)
                obs[44] = dx_b / mag_b
                obs[45] = dy_b / mag_b
                obs[46] = b_cerca.dx
                obs[47] = b_cerca.dy
        else:
            obs[42] = 0.0
            obs[43] = -1.0  # no hay bala enemiga
            if self.obs_size >= 48:
                obs[44] = 0.0
                obs[45] = 0.0
                obs[46] = 0.0
                obs[47] = 0.0

        return np.clip(obs, -1.0, 1.0)

    # ------------------------------------------------------------------
    # INFO
    # ------------------------------------------------------------------

    def _obtener_info(self) -> dict:
        return {
            **self.juego.obtener_estado(),
            "frame":               self.juego.frame,
            "enemigos_eliminados": self.juego.spawner.eliminados,
        }

    # ------------------------------------------------------------------
    # RENDERER
    # ------------------------------------------------------------------

    def _init_renderer(self):
        if self.renderer is None:
            from src.game.renderer import Renderer
            self.renderer = Renderer()

    def _renderizar(self):
        if self.window_closed:
            return
        if self.renderer is None:
            self._init_renderer()
        import pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                self.window_closed = True
                return
        if self.renderer is not None:
            self.renderer.renderizar(self.juego)

    def _obtener_rgb(self) -> np.ndarray:
        import pygame
        if self.renderer is None:
            self._init_renderer()
            self.renderer.renderizar(self.juego)
        return pygame.surfarray.array3d(
            self.renderer.pantalla
        ).transpose(1, 0, 2)

    def __repr__(self):
        return (f"BattleCityEnv("
                f"obs={self.observation_space.shape}, "
                f"acciones={self.action_space.n})")