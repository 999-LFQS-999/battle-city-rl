# src/environment/especialistas/env_1vs1.py
# Entorno 1vs1 — Duelo entre dos tanques controlados por el mismo modelo agresivo

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

from src.game.juego   import Juego
from src.game.config  import Config
from src.game.factory import TanqueFactory
from assets.maps.arena_1vs1 import ARENA_1VS1

cfg = Config()

RUTA_AGRESIVO = "training/modelos/agresivo/best_model"


class Env1vs1(gym.Env):
    """
    Entorno de duelo 1vs1.
    P1 (Verde) vs P2 (Azul).
    Ambos tanques son controlados por la misma red neuronal de Especialista Agresivo.
    El paso del entorno recibe la acción de P1, y calcula e introduce internamente la de P2.
    """

    metadata = {"render_modes": ["human"], "render_fps": cfg.FPS}

    def __init__(self, render_mode=None, usar_gpu_model=False, obs_size=None, random_spawns=False):
        super().__init__()

        self.render_mode = render_mode
        self.usar_gpu_model = usar_gpu_model
        self.random_spawns = random_spawns
        self.juego       = None
        self.renderer    = None

        # Determina la ruta del modelo agresivo según la preferencia de carga
        ruta_ag = "training/modelos_gpu/agresivo/best_model" if usar_gpu_model else RUTA_AGRESIVO
        if not os.path.exists(ruta_ag + ".zip"):
            ruta_ag = RUTA_AGRESIVO

        # Cargar el modelo agresivo (siempre en CPU para inferencia local rápida de rollout)
        if os.path.exists(ruta_ag + ".zip"):
            self.modelo_agresivo = PPO.load(ruta_ag, device="cpu")
            print(f"  [1vs1] Modelo agresivo cargado desde {ruta_ag}")
        else:
            self.modelo_agresivo = None
            print("  [1vs1] ALERTA: No se encontró modelo agresivo. Se usará política aleatoria para P2.")

        # Determinar el tamaño de la observación
        if obs_size is not None:
            self.obs_size = obs_size
        else:
            self.obs_size = self.modelo_agresivo.observation_space.shape[0] if self.modelo_agresivo else 44

        # Espacio de observación dinámico (44 o 48 valores)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_size,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(6)
        self.window_closed = False

        self._oponente = None
        self._vidas_p1_ant = 3
        self._vidas_p2_ant = 3

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Inicializa un juego limpio con la arena de combate
        self.juego = Juego(datos_mapa=ARENA_1VS1)
        self.juego.spawner.nivel_completado = lambda: False
        
        # Desactiva spawneo de enemigos normales vaciando la cola
        self.juego.spawner.cola = []
        self.juego.spawner.activos = []

        # Crea al oponente (Blue, Equipo 2)
        self._oponente = TanqueFactory.crear_jugador(equipo=2)

        # Reposicionamiento de los jugadores (aleatorio o fijo)
        if self.random_spawns:
            import random
            # P1 (Verde) -> Celda libre al azar en la zona inferior (cercana a la base, filas 18-25)
            celdas_p1 = []
            for f in range(18, self.juego.mapa.FILAS):
                for c in range(self.juego.mapa.COLUMNAS):
                    if f >= 23 and 11 <= c <= 15:
                        continue
                    if self.juego.mapa.es_transitable(f, c):
                        celdas_p1.append((f, c))
            
            # P2 (Azul) -> Celda libre al azar en la zona superior (filas 0-8)
            celdas_p2 = []
            for f in range(0, 8):
                for c in range(self.juego.mapa.COLUMNAS):
                    if self.juego.mapa.es_transitable(f, c):
                        celdas_p2.append((f, c))

            if celdas_p1:
                f1, c1 = random.choice(celdas_p1)
                self.juego.jugador.x = c1 * cfg.TAM_CELDA
                self.juego.jugador.y = f1 * cfg.TAM_CELDA
                self.juego.jugador.direccion = random.randint(0, 3)
            else:
                self.juego.jugador.x = 8 * cfg.TAM_CELDA
                self.juego.jugador.y = 24 * cfg.TAM_CELDA
                self.juego.jugador.direccion = 0

            if celdas_p2:
                f2, c2 = random.choice(celdas_p2)
                self._oponente.x = c2 * cfg.TAM_CELDA
                self._oponente.y = f2 * cfg.TAM_CELDA
                self._oponente.direccion = random.randint(0, 3)
            else:
                self._oponente.x = 12 * cfg.TAM_CELDA
                self._oponente.y = 0 * cfg.TAM_CELDA
                self._oponente.direccion = 2
        else:
            # P1 (Verde) -> Posición estándar de spawn del jugador (abajo al centro)
            self.juego.jugador.x = 8 * cfg.TAM_CELDA
            self.juego.jugador.y = 24 * cfg.TAM_CELDA
            self.juego.jugador.direccion = 0  # Apuntando arriba

            # P2 (Azul) -> Posición estándar de spawn de enemigo (arriba al centro)
            self._oponente.x = 12 * cfg.TAM_CELDA
            self._oponente.y = 0 * cfg.TAM_CELDA
            self._oponente.direccion = 2  # Apuntando abajo

        self._vidas_p1_ant = self.juego.jugador.vidas
        self._vidas_p2_ant = self._oponente.vidas
        self.window_closed = False

        if self.render_mode == "human":
            self._init_renderer()

        return self._obtener_observacion(), self._obtener_info()

    def step(self, accion_p1: int):
        accion_p1 = int(accion_p1)
        if self.window_closed:
            return self._obtener_observacion(), 0.0, True, True, self._obtener_info()

        # 1. Obtener observación para P2 (Azul) y predecir su acción
        obs_p2 = self._construir_obs(self._oponente, self.juego.jugador)
        if self.modelo_agresivo is not None:
            from src.game.utils import espejar_observacion, espejar_accion
            obs_p2_mirrored = espejar_observacion(obs_p2)
            accion_p2_mirrored, _ = self.modelo_agresivo.predict(obs_p2_mirrored, deterministic=True)
            accion_p2 = espejar_accion(int(accion_p2_mirrored))
        else:
            accion_p2 = self.action_space.sample()  # política aleatoria de fallback

        # 2. Ejecutar la acción del oponente P2 manualmente
        self._mover_oponente(accion_p2)

        # 3. Ejecutar step del juego con la acción de P1 (Verde)
        # Esto actualiza a P1, el movimiento y colisión de balas generales, timers, etc.
        _, terminado, info_juego = self.juego.step(accion_p1)

        # 4. Procesar colisiones de balas de forma asimétrica (PvP)
        self._procesar_colisiones_balas_pvp()

        # 5. Comprobar si alguno ha muerto definitivamente
        if not self.juego.jugador.activo and self.juego.jugador.vidas <= 0:
            self.juego.estado = "derrota"  # Victoria P2
            terminado = True
        elif not self._oponente.activo and self._oponente.vidas <= 0:
            self.juego.estado = "victoria"  # Victoria P1
            terminado = True

        # Recompensa para P1
        recompensa = 0.0
        # Recompensa por impactar o quitar vidas
        if self.juego.jugador.vidas < self._vidas_p1_ant:
            recompensa -= 5.0
            self._vidas_p1_ant = self.juego.jugador.vidas
        if self._oponente.vidas < self._vidas_p2_ant:
            recompensa += 5.0
            self._vidas_p2_ant = self._oponente.vidas

        if terminado:
            if self.juego.estado == "victoria":
                recompensa += 10.0
            elif self.juego.estado == "derrota":
                recompensa -= 10.0

        if self.render_mode == "human":
            self._renderizar()
            if self.window_closed:
                terminado = True

        obs_p1 = self._obtener_observacion()
        return obs_p1, recompensa, terminado, self.window_closed, self._obtener_info()

    def _mover_oponente(self, accion: int):
        j = self._oponente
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
                # Comprobamos colisión contra mapa
                esquinas = [
                    (nuevo_x, nuevo_y),
                    (nuevo_x + cfg.TAM_CELDA - 1, nuevo_y),
                    (nuevo_x, nuevo_y + cfg.TAM_CELDA - 1),
                    (nuevo_x + cfg.TAM_CELDA - 1, nuevo_y + cfg.TAM_CELDA - 1),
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

    def _procesar_colisiones_balas_pvp(self):
        """Calcula de forma manual la colisión de balas de P1 contra P2 y viceversa."""
        p1 = self.juego.jugador
        p2 = self._oponente

        for b in self.juego.balas[:]:
            if not b.activo:
                continue

            # Bala de P1 impacta a P2
            if b.duenio == p1 and p2.activo:
                if b.colisiona_con(p2):
                    p2.recibir_danio(b.danio)
                    b.destruir()
                    if not p2.activo:
                        p2.perder_vida()
                    continue

            # Bala de P2 impacta a P1
            if b.duenio == p2 and p1.activo:
                if b.colisiona_con(p1):
                    if not p1.invencible:
                        p1.recibir_danio(b.danio)
                        if not p1.activo:
                            p1.perder_vida()
                    b.destruir()
                    continue

        self.juego.balas = [b for b in self.juego.balas if b.activo]

    def _obtener_observacion(self) -> np.ndarray:
        return self._construir_obs(self.juego.jugador, self._oponente)

    def _construir_obs(self, jugador, oponente) -> np.ndarray:
        obs = np.zeros(self.obs_size, dtype=np.float32)
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)

        # [0-2] Jugador
        obs[0] = (jugador.x / MAX) * 2 - 1
        obs[1] = (jugador.y / MAX) * 2 - 1
        obs[2] = jugador.direccion / 3.0 * 2 - 1

        # [3-5] Oponente como el único enemigo
        if oponente.activo:
            obs[3] = (oponente.x / MAX) * 2 - 1
            obs[4] = (oponente.y / MAX) * 2 - 1
            obs[5] = oponente.direccion / 3.0 * 2 - 1

        # [6-14] Aliados (all 0.0)

        # [15-23] Balas (máx 3)
        balas = [b for b in self.juego.balas if b.activo][:3]
        for i, b in enumerate(balas):
            base = 15 + i * 3
            obs[base]     = (b.x / MAX) * 2 - 1
            obs[base + 1] = (b.y / MAX) * 2 - 1
            obs[base + 2] = b.direccion / 3.0 * 2 - 1

        # [24] Distancia al oponente
        dist = abs(jugador.x - oponente.x) + abs(jugador.y - oponente.y) if oponente.activo else 0.0
        obs[24] = (dist / MAX) * 2 - 1

        # [25] Oponente alineado
        obs[25] = 1.0 if self._oponente_alineado(jugador, oponente) else -1.0

        # [26-27] Estado
        obs[26] = (jugador.vidas / 3.0) * 2 - 1
        obs[27] = (jugador.nivel_poder / 4.0) * 2 - 1

        # [28-35] Terreno adyacente — 8 celdas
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
        aguila_x = 13 * cfg.TAM_CELDA
        aguila_y = 25 * cfg.TAM_CELDA
        dist_ag = abs(jugador.x - aguila_x) + abs(jugador.y - aguila_y)
        obs[36] = (dist_ag / MAX) * 2 - 1
        dx_ag = aguila_x - jugador.x
        dy_ag = aguila_y - jugador.y
        mag = max(abs(dx_ag) + abs(dy_ag), 1)
        obs[37] = dx_ag / mag

        # [38-41] Dirección al oponente
        if oponente.activo:
            dx_o = oponente.x - jugador.x
            dy_o = oponente.y - jugador.y
            mag_o = max(abs(dx_o) + abs(dy_o), 1)
            obs[38] = dx_o / mag_o
            obs[39] = dy_o / mag_o
            obs[40] = 1.0 if dx_o > 0 else -1.0
            obs[41] = 1.0 if dy_o > 0 else -1.0

        # [42-43] Bala hostil más cercana
        balas_hostiles = [b for b in self.juego.balas if b.activo and b.duenio == oponente]
        if balas_hostiles:
            b_cerca = min(balas_hostiles, key=lambda b: abs(b.x - jugador.x) + abs(b.y - jugador.y))
            dist_b = abs(b_cerca.x - jugador.x) + abs(b_cerca.y - jugador.y)
            obs[42] = (dist_b / MAX) * 2 - 1
            obs[43] = 1.0
            
            if self.obs_size >= 48:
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
            if self.obs_size >= 48:
                obs[44] = 0.0
                obs[45] = 0.0
                obs[46] = 0.0
                obs[47] = 0.0

        return np.clip(obs, -1.0, 1.0)

    def _oponente_alineado(self, jugador, oponente) -> bool:
        if not oponente.activo:
            return False
        dx, dy = jugador.obtener_vector_direccion()
        umbral = 1.0 * cfg.TAM_CELDA if self.usar_gpu_model else 3.0 * cfg.TAM_CELDA
        ex = oponente.x - jugador.x
        ey = oponente.y - jugador.y
        if dx == 0:
            return abs(ex) < umbral and ey * dy > 0
        else:
            return abs(ey) < umbral and ex * dx > 0

    def _obtener_info(self) -> dict:
        return {
            "estado":         self.juego.estado,
            "vidas_p1":       self.juego.jugador.vidas,
            "vidas_p2":       self._oponente.vidas,
            "frame":          self.juego.frame,
        }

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

        self.renderer.pantalla.fill(cfg.COLOR_FONDO)
        self.renderer._dibujar_mapa(self.juego.mapa)
        self.renderer._dibujar_balas(self.juego.balas)
        self.renderer._dibujar_jugador(self.juego.jugador)  # Green

        # Dibuja el oponente Azul
        if self._oponente.activo:
            self.renderer._dibujar_jugador(self._oponente)

        self.renderer._dibujar_hud(self.juego)
        pygame.display.flip()
        self.renderer.clock.tick(cfg.FPS)

    def close(self):
        if self.renderer:
            self.renderer.cerrar()
            self.renderer = None
