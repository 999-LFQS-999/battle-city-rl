# src/environment/especialistas/env_enemigo.py
# El agente controla los tanques ROJOS (enemigos)
# Verde = modelo agresivo, Azul = modelo defensivo (oponentes)

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

from src.game.juego   import Juego
from src.game.config  import Config
from assets.maps.nivel_01 import NIVEL_01

cfg = Config()

AGUILA_X = 13 * cfg.TAM_CELDA
AGUILA_Y = 25 * cfg.TAM_CELDA
RUTA_AGRESIVO  = "training/modelos/agresivo/best_model"
RUTA_DEFENSIVO = "training/modelos/defensivo/best_model"


class EnvEnemigo(gym.Env):
    """
    El agente aprende a controlar los tanques ROJOS.
    Se enfrenta a DOS oponentes simultáneos:
      - Tanque verde → modelo agresivo
      - Tanque azul  → modelo defensivo
    Objetivo: destruir el águila y matar a ambos jugadores.
    """

    metadata = {"render_modes": ["human"], "render_fps": cfg.FPS}

    def __init__(self, render_mode=None, datos_mapa=None, umbral_precision=False, obs_size=44, random_spawns=False):
        super().__init__()

        self.render_mode = render_mode
        self.datos_mapa  = datos_mapa or NIVEL_01
        self.juego       = None
        self.renderer    = None
        self.umbral_precision = umbral_precision
        self.obs_size = obs_size
        self.random_spawns = random_spawns

        # Carga los dos oponentes que enfrentarán a los enemigos rojos
        ruta_ag = "training/modelos_gpu/agresivo/best_model" if cfg.USAR_GPU_MODELOS else RUTA_AGRESIVO
        ruta_def = "training/modelos_gpu/defensivo/best_model" if cfg.USAR_GPU_MODELOS else RUTA_DEFENSIVO
        
        # Fallback de seguridad si se activa GPU pero no existen los archivos aún
        if cfg.USAR_GPU_MODELOS and not os.path.exists(ruta_ag + ".zip"):
            ruta_ag = RUTA_AGRESIVO
        if cfg.USAR_GPU_MODELOS and not os.path.exists(ruta_def + ".zip"):
            ruta_def = RUTA_DEFENSIVO

        self.modelo_agresivo  = PPO.load(ruta_ag,  device="cpu")
        self.modelo_defensivo = PPO.load(ruta_def, device="cpu")

        # Determinar el tamaño de observación para oponentes de forma individual
        self.obs_size_agresivo = self.modelo_agresivo.observation_space.shape[0] if self.modelo_agresivo else 44
        self.obs_size_defensivo = self.modelo_defensivo.observation_space.shape[0] if self.modelo_defensivo else 44
        self.obs_size_oponentes = self.obs_size_agresivo

        # Referencia al jugador azul (defensivo)
        self._jugador_defensivo = None

        # Espacio de observación
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_size,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(6)
        self.window_closed = False

        # Variables de estado para el reward
        self._dist_aguila_ant = None
        self._vidas_ag_ant    = 3
        self._vidas_def_ant   = 3
        self._kills_ant       = 0

    # ------------------------------------------------------------------
    # GYMNASIUM API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Crea el juego sin modelo enemigo — los rojos los controlamos aquí
        self.juego = Juego(self.datos_mapa, random_spawns=self.random_spawns)

        # Spawn inmediato de 3 enemigos rojos al inicio
        self.juego.frame = 119
        for _ in range(3):
            self.juego.spawner.spawnear()

        # Crea el jugador azul (defensivo) como segundo oponente
        from src.game.factory import TanqueFactory
        self._jugador_defensivo = TanqueFactory.crear_jugador(equipo=2)

        # Inicializa variables de estado
        self._dist_aguila_ant = self._dist_enemigo_aguila()
        self._vidas_ag_ant    = self.juego.jugador.vidas
        self._vidas_def_ant   = 3
        self._kills_ant       = 0
        self.window_closed    = False

        if self.render_mode == "human":
            self._init_renderer()

        return self._obtener_observacion(), self._obtener_info()

    def step(self, accion: int):
        accion = int(accion)
        if self.window_closed:
            return self._obtener_observacion(), 0.0, True, True, self._obtener_info()

        # 1. El enemigo líder (más cercano al águila) ejecuta la acción del agente
        lider = self._obtener_lider()
        if lider:
            self._aplicar_accion_enemigo(lider, accion)

        # 2. El jugador verde (agresivo) decide su acción con su modelo
        obs_ag = self._obs_jugador(self.juego.jugador, obs_size=self.obs_size_agresivo)
        accion_ag, _ = self.modelo_agresivo.predict(obs_ag, deterministic=True)

        # 3. El jugador azul (defensivo) decide su acción con su modelo
        if self._jugador_defensivo and self._jugador_defensivo.activo:
            obs_def = self._obs_jugador(self._jugador_defensivo, obs_size=self.obs_size_defensivo)
            accion_def, _ = self.modelo_defensivo.predict(
                obs_def, deterministic=True)
            self._mover_jugador(self._jugador_defensivo, int(accion_def))

        # 4. Ejecuta el step del juego con la acción del agresivo (jugador principal)
        _, terminado, _ = self.juego.step(int(accion_ag))

        # 5. Calcula recompensa desde perspectiva enemiga
        recompensa = self._calcular_reward()

        # Bonus/penalización por fin de episodio
        if terminado:
            if self.juego.estado == "derrota":
                recompensa += 15.0   # águila destruida — victoria enemiga
            elif self.juego.estado == "victoria":
                recompensa -= 10.0   # todos los enemigos destruidos

        if self.render_mode == "human":
            self._renderizar()
            if self.window_closed:
                terminado = True

        return self._obtener_observacion(), recompensa, terminado, self.window_closed, self._obtener_info()

    def render(self):
        pass

    def close(self):
        if self.renderer:
            self.renderer.cerrar()
            self.renderer = None

    # ------------------------------------------------------------------
    # CONTROL DEL ENEMIGO LÍDER
    # ------------------------------------------------------------------

    def _obtener_lider(self):
        """El enemigo más cercano al águila toma las decisiones del agente."""
        activos = self.juego.spawner.activos
        if not activos:
            return None
        return min(activos,
                   key=lambda e: abs(e.x - AGUILA_X) + abs(e.y - AGUILA_Y))

    def _aplicar_accion_enemigo(self, enemigo, accion: int):
        """Aplica la acción del agente RL al enemigo líder."""
        if accion in (0, 1, 2, 3):
            enemigo.direccion = accion
            dx, dy = enemigo.obtener_vector_direccion()
            nx = enemigo.x + dx * enemigo.velocidad
            ny = enemigo.y + dy * enemigo.velocidad
            limite = (cfg.CELDAS_X - 1) * cfg.TAM_CELDA
            if not (0 <= nx <= limite and 0 <= ny <= limite):
                return
            for px, py in [(nx,ny),(nx+31,ny),(nx,ny+31),(nx+31,ny+31)]:
                f, c = self.juego.mapa.pixel_a_celda(px, py)
                if not self.juego.mapa.es_transitable(f, c):
                    return
            enemigo.x = nx
            enemigo.y = ny

        elif accion == 5:
            # Disparo con control de delay
            if self.juego.spawner.puede_disparar_enemigo(enemigo):
                self.juego._disparar(enemigo)

    # ------------------------------------------------------------------
    # MOVIMIENTO DEL JUGADOR ADICIONAL (AZUL)
    # ------------------------------------------------------------------

    def _mover_jugador(self, jugador, accion: int):
        """Mueve el jugador azul con la acción de su modelo."""
        if accion in (1, 2, 3, 4):
            dirs = {1: 0, 2: 1, 3: 2, 4: 3}
            jugador.direccion = dirs[accion]
            dx, dy = jugador.obtener_vector_direccion()
            nx = jugador.x + dx * jugador.velocidad
            ny = jugador.y + dy * jugador.velocidad
            limite = (cfg.CELDAS_X - 1) * cfg.TAM_CELDA
            if not (0 <= nx <= limite and 0 <= ny <= limite):
                return
            for px, py in [(nx,ny),(nx+31,ny),(nx,ny+31),(nx+31,ny+31)]:
                f, c = self.juego.mapa.pixel_a_celda(px, py)
                if not self.juego.mapa.es_transitable(f, c):
                    return
            jugador.x = nx
            jugador.y = ny

        elif accion == 5 and jugador.puede_disparar():
            from src.game.factory import BalaFactory
            bala = BalaFactory.crear(jugador)
            jugador.balas_activas += 1
            self.juego.balas.append(bala)

    # ------------------------------------------------------------------
    # REWARD DESDE PERSPECTIVA ENEMIGA
    # ------------------------------------------------------------------

    def _calcular_reward(self) -> float:
        """
        Recompensas invertidas — el enemigo gana cuando:
        - Se acerca al águila
        - Mata al jugador verde o azul
        Penalización cuando sus propios tanques son destruidos.
        """
        reward = 0.0
        MAX    = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # Acercarse al águila — objetivo principal (potential-based)
        dist_actual = self._dist_enemigo_aguila()
        if dist_actual is not None and self._dist_aguila_ant is not None:
            phi_ant = -self._dist_aguila_ant / MAX
            phi_act = -dist_actual / MAX
            reward += 0.99 * phi_act - phi_ant
        self._dist_aguila_ant = dist_actual

        # Matar al jugador verde (agresivo)
        vidas_ag = self.juego.jugador.vidas
        if vidas_ag < self._vidas_ag_ant:
            reward += 5.0
            self._vidas_ag_ant = vidas_ag

        # Matar al jugador azul (defensivo)
        if self._jugador_defensivo:
            vidas_def = self._jugador_defensivo.vidas
            if vidas_def < self._vidas_def_ant:
                reward += 5.0
                self._vidas_def_ant = vidas_def

        # Penalización por enemigos rojos destruidos
        kills = self.juego.spawner.eliminados
        if kills > self._kills_ant:
            reward -= 3.0
            self._kills_ant = kills

        return reward

    # ------------------------------------------------------------------
    # OBSERVACIÓN DESDE PERSPECTIVA DEL LÍDER ROJO
    # ------------------------------------------------------------------

    def _obtener_observacion(self) -> np.ndarray:
        """
        Vector de 44 o 48 valores desde perspectiva del enemigo líder.
        El líder es el 'yo', los jugadores son los 'objetivos'.
        """
        obs = np.zeros(self.obs_size, dtype=np.float32)
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        lider = self._obtener_lider()
        if lider is None:
            return obs

        # [0-2] Posición y dirección del líder rojo
        obs[0] = (lider.x / MAX) * 2 - 1
        obs[1] = (lider.y / MAX) * 2 - 1
        obs[2] = lider.direccion / 3.0 * 2 - 1

        # [3-5] Jugador verde (agresivo) como objetivo
        j = self.juego.jugador
        obs[3] = (j.x / MAX) * 2 - 1
        obs[4] = (j.y / MAX) * 2 - 1
        obs[5] = j.direccion / 3.0 * 2 - 1

        # [6-14] Otros enemigos rojos aliados (hasta 3)
        otros = [e for e in self.juego.spawner.activos if e is not lider][:3]
        for i, e in enumerate(otros):
            base = 6 + i * 3
            obs[base]     = (e.x / MAX) * 2 - 1
            obs[base + 1] = (e.y / MAX) * 2 - 1
            obs[base + 2] = e.direccion / 3.0 * 2 - 1

        # [15-23] Balas activas en el mapa (hasta 3)
        balas = [b for b in self.juego.balas if b.activo][:3]
        for i, b in enumerate(balas):
            base = 15 + i * 3
            obs[base]     = (b.x / MAX) * 2 - 1
            obs[base + 1] = (b.y / MAX) * 2 - 1
            obs[base + 2] = b.direccion / 3.0 * 2 - 1

        # --- Bala enemiga más cercana (42-43) ---
        from src.game.entities import TanqueJugador
        balas_enemigas = [
            b for b in self.juego.balas
            if b.activo and isinstance(b.duenio, TanqueJugador)
        ]
        if balas_enemigas:
            b_cerca = min(
                balas_enemigas,
                key=lambda b: abs(b.x - lider.x) + abs(b.y - lider.y)
            )
            dist_b = abs(b_cerca.x - lider.x) + abs(b_cerca.y - lider.y)
            obs[42] = (dist_b / MAX) * 2 - 1
            obs[43] = 1.0
            
            if self.obs_size >= 48:
                dx_b = b_cerca.x - lider.x
                dy_b = b_cerca.y - lider.y
                mag_b = max(abs(dx_b) + abs(dy_b), 1)
                obs[44] = dx_b / mag_b
                obs[45] = dy_b / mag_b
                obs[46] = b_cerca.dx
                obs[47] = b_cerca.dy
        else:
            obs[42] = 0.0
            obs[43] = -1.0
            if self.obs_size >= 48:
                obs[44] = 0.0
                obs[45] = 0.0
                obs[46] = 0.0
                obs[47] = 0.0

        return np.clip(obs, -1.0, 1.0)

    def _obs_jugador(self, jugador, obs_size: int) -> np.ndarray:
        """
        Construye observación de 44 o 48 valores completa para cualquier jugador.
        Usada por los modelos agresivo y defensivo para decidir su acción.
        """
        obs = np.zeros(obs_size, dtype=np.float32)
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # [0-2] Posición y dirección del jugador
        obs[0] = (jugador.x / MAX) * 2 - 1
        obs[1] = (jugador.y / MAX) * 2 - 1
        obs[2] = jugador.direccion / 3.0 * 2 - 1

        # [3-14] Enemigos rojos activos (máx 4)
        enemigos = self.juego.spawner.activos[:4]
        for i, e in enumerate(enemigos):
            base = 3 + i * 3
            obs[base]     = (e.x / MAX) * 2 - 1
            obs[base + 1] = (e.y / MAX) * 2 - 1
            obs[base + 2] = e.direccion / 3.0 * 2 - 1

        # [15-23] Balas activas (máx 3)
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

        # [25] Enemigo alineado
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

        # [28-35] Terreno adyacente — 8 celdas alrededor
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
                dx_b = b_cerca.x - jugador.x
                dy_b = b_cerca.y - jugador.y
                mag_b = max(abs(dx_b) + abs(dy_b), 1)
                obs[44] = dx_b / mag_b
                obs[45] = dy_b / mag_b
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

    # ------------------------------------------------------------------
    # UTILIDADES
    # ------------------------------------------------------------------

    def _dist_enemigo_aguila(self):
        """Distancia del enemigo más cercano al águila."""
        activos = self.juego.spawner.activos
        if not activos:
            return None
        return min(abs(e.x - AGUILA_X) + abs(e.y - AGUILA_Y) for e in activos)

    def _obtener_info(self) -> dict:
        return {
            "estado":              self.juego.estado,
            "puntuacion":          self.juego.puntuacion,
            "frame":               self.juego.frame,
            "enemigos_eliminados": self.juego.spawner.eliminados,
            "jugador_vidas":       self.juego.jugador.vidas,
        }

    # ------------------------------------------------------------------
    # RENDERER — dibuja verde + azul + rojos sin parpadeo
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

        # Dibuja todo en orden sin flip intermedio para evitar parpadeo
        self.renderer.pantalla.fill(cfg.COLOR_FONDO)
        self.renderer._dibujar_mapa(self.juego.mapa)
        self.renderer._dibujar_balas(self.juego.balas)
        self.renderer._dibujar_powerups(self.juego.powerups)
        self.renderer._dibujar_enemigos(self.juego.spawner.activos)
        self.renderer._dibujar_jugador(self.juego.jugador)   # verde

        # Dibuja el jugador azul (defensivo)
        if self._jugador_defensivo and self._jugador_defensivo.activo:
            self.renderer._dibujar_jugador(self._jugador_defensivo)

        self.renderer._dibujar_hud(self.juego)
        pygame.display.flip()
        self.renderer.clock.tick(cfg.FPS)