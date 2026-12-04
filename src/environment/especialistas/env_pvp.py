# src/environment/especialistas/env_pvp.py
# Entorno PvP — Agresivo + Defensivo vs Enemigos con modelo PPO

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

from src.game.juego   import Juego
from src.game.config  import Config
from src.game.factory import TanqueFactory
from assets.maps.nivel_01 import NIVEL_01

cfg = Config()

RUTA_AGRESIVO  = "training/modelos/agresivo/best_model"
RUTA_DEFENSIVO = "training/modelos/defensivo/best_model"


class EnvPvP(gym.Env):
    """
    Entorno PvP asimétrico.

    EQUIPO JUGADOR:
      - Agresivo  → controlado por modelo PPO agresivo
      - Defensivo → controlado por modelo PPO defensivo

    EQUIPO ENEMIGO:
      - 4 tanques controlados por modelo PPO agresivo
        con epsilon=0.3 y delay_disparo=30
        objetivo: destruir águila y matar jugadores

    El agente que aprende en este entorno es el COORDINADOR
    que decide cuándo el agresivo ataca y cuándo el defensivo
    cubre la base.

    Observación: estado combinado de ambos jugadores (88 valores)
    Acción:      0=modo_normal, 1=agresivo_ataca, 2=defensivo_avanza
    """

    metadata = {"render_modes": ["human"], "render_fps": cfg.FPS}

    def __init__(self, render_mode=None, datos_mapa=None, umbral_precision=False, obs_size=44, random_spawns=False):
        super().__init__()

        self.render_mode = render_mode
        self.datos_mapa = datos_mapa or NIVEL_01
        self.juego       = None
        self.renderer    = None
        self.umbral_precision = umbral_precision
        self.obs_size = obs_size
        self.random_spawns = random_spawns

        # Carga modelos especialistas dinámicamente
        ruta_ag = "training/modelos_gpu/agresivo/best_model" if cfg.USAR_GPU_MODELOS else RUTA_AGRESIVO
        ruta_def = "training/modelos_gpu/defensivo/best_model" if cfg.USAR_GPU_MODELOS else RUTA_DEFENSIVO
        ruta_enem = "training/modelos_gpu/agresivo/best_model" if cfg.USAR_GPU_MODELOS else RUTA_AGRESIVO # El enemigo usa el agresivo como base

        # Fallbacks de seguridad si se activa GPU pero no existen los archivos aún
        if cfg.USAR_GPU_MODELOS and not os.path.exists(ruta_ag + ".zip"):
            ruta_ag = RUTA_AGRESIVO
        if cfg.USAR_GPU_MODELOS and not os.path.exists(ruta_def + ".zip"):
            ruta_def = RUTA_DEFENSIVO
        if cfg.USAR_GPU_MODELOS and not os.path.exists(ruta_enem + ".zip"):
            ruta_enem = RUTA_AGRESIVO

        self.modelo_agresivo  = PPO.load(ruta_ag,  device="cpu")
        self.modelo_defensivo = PPO.load(ruta_def, device="cpu")
        self.modelo_enemigo   = PPO.load(ruta_enem,  device="cpu")

        # Determinar el tamaño de observación para especialistas de forma individual
        self.obs_size_agresivo = self.modelo_agresivo.observation_space.shape[0] if self.modelo_agresivo else 44
        self.obs_size_defensivo = self.modelo_defensivo.observation_space.shape[0] if self.modelo_defensivo else 44
        self.obs_size_oponentes = self.obs_size_agresivo

        print("  Modelos PvP cargados OK")

        # Observación: obs_size agresivo + obs_size defensivo
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.obs_size_agresivo + self.obs_size_defensivo,),
            dtype=np.float32
        )

        # Acción del coordinador
        self.action_space = spaces.Discrete(3)
        self.window_closed = False

        # Jugadores secundarios
        self._jugador_agresivo  = None
        self._jugador_defensivo = None
        self._puntos_anterior   = 0
        self._vidas_ag_ant      = 3
        self._vidas_def_ant     = 3

    # ------------------------------------------------------------------
    # GYMNASIUM API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Crea juego con enemigos inteligentes
        self.juego = Juego(
            datos_mapa=self.datos_mapa,
            modelo_enemigo=self.modelo_enemigo,
            epsilon_enemigo=0.3,
            delay_disparo=30,
            random_spawns=self.random_spawns
        )

        # Agrega segundo jugador defensivo
        self._jugador_defensivo = TanqueFactory.crear_jugador(equipo=2)
        self._jugador_agresivo  = self.juego.jugador

        self._puntos_anterior = 0
        self._vidas_ag_ant    = 3
        self._vidas_def_ant   = 3
        self.window_closed    = False

        if self.render_mode == "human":
            self._init_renderer()

        obs  = self._obtener_observacion()
        info = self._obtener_info()
        return obs, info

    def step(self, accion_coordinador: int):
        accion_coordinador = int(accion_coordinador)
        if self.window_closed:
            return self._obtener_observacion(), 0.0, True, True, self._obtener_info()

        # --- Agente agresivo decide su acción ---
        obs_ag = self._obs_para_agresivo()
        accion_ag, _ = self.modelo_agresivo.predict(
            obs_ag, deterministic=True
        )

        # --- Agente defensivo decide su acción ---
        obs_def = self._obs_para_defensivo()
        accion_def, _ = self.modelo_defensivo.predict(
            obs_def, deterministic=True
        )

        # --- Coordinador modifica comportamiento ---
        if accion_coordinador == 1:
            # Fuerza al agresivo a disparar
            accion_ag = 5
        elif accion_coordinador == 2:
            # Fuerza al defensivo a avanzar hacia amenaza
            accion_def = self._accion_hacia_amenaza()

        # --- Ejecuta step del juego (mueve el jugador principal = agresivo) ---
        _, terminado, info_juego = self.juego.step(int(accion_ag))

        # --- Mueve el defensivo manualmente ---
        self._mover_defensivo(int(accion_def))

        # --- Calcula recompensa combinada ---
        recompensa = self._calcular_reward()

        if terminado:
            recompensa += 10.0 if self.juego.estado == "victoria" else -5.0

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
        pass

    def close(self):
        if self.renderer:
            self.renderer.cerrar()
            self.renderer = None

    # ------------------------------------------------------------------
    # OBSERVACIONES
    # ------------------------------------------------------------------

    def _obs_para_agresivo(self) -> np.ndarray:
        """Observación centrada en el agresivo con su tamaño correspondiente."""
        return self._construir_obs(self._jugador_agresivo, obs_size=self.obs_size_agresivo)

    def _obs_para_defensivo(self) -> np.ndarray:
        """Observación centrada en el defensivo con su tamaño correspondiente."""
        return self._construir_obs(self._jugador_defensivo, obs_size=self.obs_size_defensivo)

    def _construir_obs(self, jugador, obs_size: int) -> np.ndarray:
        obs = np.zeros(obs_size, dtype=np.float32)
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # [0-2] Jugador
        obs[0] = (jugador.x / MAX) * 2 - 1
        obs[1] = (jugador.y / MAX) * 2 - 1
        obs[2] = jugador.direccion / 3.0 * 2 - 1

        # [3-14] Enemigos
        enemigos = self.juego.spawner.activos[:4]
        for i, e in enumerate(enemigos):
            base = 3 + i * 3
            obs[base]     = (e.x / MAX) * 2 - 1
            obs[base + 1] = (e.y / MAX) * 2 - 1
            obs[base + 2] = e.direccion / 3.0 * 2 - 1

        # [15-23] Balas
        balas = [b for b in self.juego.balas if b.activo][:3]
        for i, b in enumerate(balas):
            base = 15 + i * 3
            obs[base]     = (b.x / MAX) * 2 - 1
            obs[base + 1] = (b.y / MAX) * 2 - 1
            obs[base + 2] = b.direccion / 3.0 * 2 - 1

        # [24] Distancia al enemigo más cercano
        distancias = [abs(e.x - jugador.x) + abs(e.y - jugador.y) for e in enemigos]
        dist_cerca = min(distancias) if distancias else None
        obs[24] = (dist_cerca / MAX) * 2 - 1 if dist_cerca is not None else 0.0

        # [25] Alineado
        alineado = -1.0
        dx, dy = jugador.obtener_vector_direccion()
        umbral = 1.0 * cfg.TAM_CELDA if self.umbral_precision else 3.0 * cfg.TAM_CELDA
        for e in enemigos:
            ex = e.x - jugador.x
            ey = e.y - jugador.y
            if dx == 0:
                if abs(ex) < umbral and ey * dy > 0:
                    alineado = 1.0
                    break
            else:
                if abs(ey) < umbral and ex * dx > 0:
                    alineado = 1.0
                    break
        obs[25] = alineado

        # [26-27] Vidas y nivel
        obs[26] = (jugador.vidas / 3.0) * 2 - 1
        obs[27] = (jugador.nivel_poder / 4.0) * 2 - 1

        # [28-35] Terreno adyacente
        fila_j = jugador.y // cfg.TAM_CELDA
        col_j  = jugador.x // cfg.TAM_CELDA
        vecinos = [
            (-1,  0), ( 0,  1), ( 1,  0), ( 0, -1),
            (-1,  1), ( 1,  1), ( 1, -1), (-1, -1),
        ]
        for i, (df, dc) in enumerate(vecinos):
            celda = self.juego.mapa.obtener_celda(fila_j + df, col_j + dc)
            obs[28 + i] = 1.0 if (celda is None or not celda.transitable) else 0.0

        # [36-37] Distancia y dirección al águila
        aguila_fila, aguila_col = 25, 13
        aguila_x = aguila_col * cfg.TAM_CELDA
        aguila_y = aguila_fila * cfg.TAM_CELDA
        dist_aguila = abs(jugador.x - aguila_x) + abs(jugador.y - aguila_y)
        obs[36] = (dist_aguila / MAX) * 2 - 1
        dx_ag = aguila_x - jugador.x
        dy_ag = aguila_y - jugador.y
        mag   = max(abs(dx_ag) + abs(dy_ag), 1)
        obs[37] = dx_ag / mag

        # [38-41] Dirección al enemigo más cercano
        if enemigos and dist_cerca is not None:
            e_cerca = min(enemigos, key=lambda e: abs(e.x - jugador.x) + abs(e.y - jugador.y))
            dx_e = e_cerca.x - jugador.x
            dy_e = e_cerca.y - jugador.y
            mag_e = max(abs(dx_e) + abs(dy_e), 1)
            obs[38] = dx_e / mag_e
            obs[39] = dy_e / mag_e
            obs[40] = 1.0 if dx_e > 0 else -1.0
            obs[41] = 1.0 if dy_e > 0 else -1.0

        # --- Bala enemiga más cercana (42-43) ---
        from src.game.entities import TanqueJugador
        balas_enemigas = [
            b for b in self.juego.balas
            if b.activo and not isinstance(b.duenio, TanqueJugador)
        ]
        if balas_enemigas:
            b_cerca = min(
                balas_enemigas,
                key=lambda b: abs(b.x - jugador.x) + abs(b.y - jugador.y)
            )
            dist_b = abs(b_cerca.x - jugador.x) + abs(b_cerca.y - jugador.y)
            obs[42] = (dist_b / MAX) * 2 - 1
            obs[43] = 1.0
            
            if obs_size >= 48:
                obs[44] = (b_cerca.x - jugador.x) / max(dist_b, 1)
                obs[45] = (b_cerca.y - jugador.y) / max(dist_b, 1)
                obs[46] = b_cerca.dx
                obs[47] = b_cerca.dy
        else:
            obs[42] = 0.0
            obs[43] = -1.0
            if obs_size >= 48:
                obs[44] = 0.0
                obs[45] = 0.0
                obs[46] = 0.0
                obs[47] = 0.0

        return np.clip(obs, -1.0, 1.0)

        return np.clip(obs, -1.0, 1.0)

    def _obtener_observacion(self) -> np.ndarray:
        """Observación combinada: agresivo(44) + defensivo(44) = 88."""
        obs_ag  = self._obs_para_agresivo()
        obs_def = self._obs_para_defensivo()
        return np.concatenate([obs_ag, obs_def])

    # ------------------------------------------------------------------
    # MOVIMIENTO DEFENSIVO
    # ------------------------------------------------------------------

    def _mover_defensivo(self, accion: int):
        """Mueve el tanque defensivo aplicando la acción."""
        j = self._jugador_defensivo
        if not j.activo:
            return

        if accion in (1, 2, 3, 4):
            dirs = {1: 0, 2: 1, 3: 2, 4: 3}
            j.direccion = dirs[accion]
            dx, dy = j.obtener_vector_direccion()
            nuevo_x = j.x + dx * j.velocidad
            nuevo_y = j.y + dy * j.velocidad

            limite = (cfg.CELDAS_X - 1) * cfg.TAM_CELDA
            if 0 <= nuevo_x <= limite and 0 <= nuevo_y <= limite:
                esquinas = [
                    (nuevo_x, nuevo_y),
                    (nuevo_x + cfg.TAM_CELDA-1, nuevo_y),
                    (nuevo_x, nuevo_y + cfg.TAM_CELDA-1),
                    (nuevo_x + cfg.TAM_CELDA-1, nuevo_y + cfg.TAM_CELDA-1),
                ]
                transitable = True
                for px, py in esquinas:
                    f, c = self.juego.mapa.pixel_a_celda(px, py)
                    if not self.juego.mapa.es_transitable(f, c):
                        transitable = False
                        break
                if transitable:
                    j.x = nuevo_x
                    j.y = nuevo_y

        elif accion == 5 and j.puede_disparar():
            from src.game.factory import BalaFactory
            bala = BalaFactory.crear(j)
            j.balas_activas += 1
            self.juego.balas.append(bala)

    def _accion_hacia_amenaza(self) -> int:
        """Calcula dirección para mover defensivo hacia amenaza más cercana."""
        j   = self._jugador_defensivo
        ags = 13 * cfg.TAM_CELDA
        agy = 25 * cfg.TAM_CELDA

        amenaza = None
        min_dist = float('inf')
        for e in self.juego.spawner.activos:
            dist = abs(e.x - ags) + abs(e.y - agy)
            if dist < min_dist:
                min_dist = dist
                amenaza  = e

        if amenaza is None:
            return 0

        dx = amenaza.x - j.x
        dy = amenaza.y - j.y

        if abs(dx) > abs(dy):
            return 1 if dx > 0 else 3
        else:
            return 2 if dy > 0 else 0

    # ------------------------------------------------------------------
    # REWARD
    # ------------------------------------------------------------------

    def _calcular_reward(self) -> float:
        reward = 0.0
        AGUILA_X = 13 * cfg.TAM_CELDA
        AGUILA_Y = 25 * cfg.TAM_CELDA

        # Kills del equipo
        puntos = self.juego.puntuacion
        if puntos > self._puntos_anterior:
            reward += 5.0
            self._puntos_anterior = puntos

        # Agresivo pierde vida
        if self._jugador_agresivo.vidas < self._vidas_ag_ant:
            reward -= 3.0
            self._vidas_ag_ant = self._jugador_agresivo.vidas

        # Defensivo pierde vida
        if self._jugador_defensivo.vidas < self._vidas_def_ant:
            reward -= 4.0
            self._vidas_def_ant = self._jugador_defensivo.vidas

        # Defensivo debe estar cerca del agresivo — lo cubre
        dist_entre_jugadores = (
            abs(self._jugador_agresivo.x - self._jugador_defensivo.x) +
            abs(self._jugador_agresivo.y - self._jugador_defensivo.y)
        )
        if dist_entre_jugadores < 4 * cfg.TAM_CELDA:
            reward += 0.05   # juntos — buena táctica

        # Enemigo cerca del águila — urgencia
        for e in self.juego.spawner.activos:
            dist = abs(e.x - AGUILA_X) + abs(e.y - AGUILA_Y)
            if dist < 4 * cfg.TAM_CELDA:
                reward -= 0.3

        return reward

    # ------------------------------------------------------------------
    # UTILIDADES
    # ------------------------------------------------------------------

    def _dist_enemigo_cercano(self, jugador) -> float | None:
        activos = self.juego.spawner.activos
        if not activos:
            return None
        return min(abs(e.x-jugador.x)+abs(e.y-jugador.y) for e in activos)

    def _alineado(self, jugador) -> bool:
        dx, dy = jugador.obtener_vector_direccion()
        umbral = 1.0 * cfg.TAM_CELDA if self.umbral_precision else 3.0 * cfg.TAM_CELDA
        for e in self.juego.spawner.activos:
            ex = e.x - jugador.x
            ey = e.y - jugador.y
            if dx == 0:
                if abs(ex) < umbral and ey * dy > 0:
                    return True
            else:
                if abs(ey) < umbral and ex * dx > 0:
                    return True
        return False

    def _obtener_info(self) -> dict:
        return {
            "estado":              self.juego.estado,
            "puntuacion":          self.juego.puntuacion,
            "frame":               self.juego.frame,
            "enemigos_eliminados": self.juego.spawner.eliminados,
            "vidas_agresivo":      self._jugador_agresivo.vidas,
            "vidas_defensivo":     self._jugador_defensivo.vidas,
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
            return
        import pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                self.window_closed = True
                return

        # Dibuja todo sin flip intermedio
        self.renderer.pantalla.fill(self.renderer.cfg.COLOR_FONDO
                                    if hasattr(self.renderer,'cfg')
                                    else (40,40,40))
        self.renderer._dibujar_mapa(self.juego.mapa)
        self.renderer._dibujar_balas(self.juego.balas)
        self.renderer._dibujar_powerups(self.juego.powerups)
        self.renderer._dibujar_enemigos(self.juego.spawner.activos)
        self.renderer._dibujar_jugador(self.juego.jugador)
        self._dibujar_defensivo()
        self.renderer._dibujar_hud(self.juego)
        pygame.display.flip()
        self.renderer.clock.tick(self.renderer.cfg.FPS
                                  if hasattr(self.renderer,'cfg')
                                  else 60)

    def _dibujar_defensivo(self):
        j = self._jugador_defensivo
        if not j or not j.activo:
            return
        self.renderer._dibujar_jugador(j)