# src/game/juego.py
# Núcleo del juego — usa Factory, Observer y Config

import random
from src.game.entities  import TanqueJugador, TanqueEnemigo
from src.game.bala      import Bala
from src.game.mapa      import Mapa, VACIO, LADRILLO, ACERO, AGUA, HIELO, AGUILA
from src.game.spawner   import Spawner
from src.game.powerups  import GestorPowerUps, ESTRELLA, CASCO, RELOJ, PALA, GRANADA, TANQUE
from src.game.config    import Config
from src.game.factory   import TanqueFactory, BalaFactory, PowerUpFactory
from src.game.eventos   import GestorEventos
from src.game.mapa import Mapa, VACIO, LADRILLO, ACERO, AGUA, HIELO, ARBOL, AGUILA
cfg = Config()


class Juego:
    """
    Orquesta todos los sistemas del juego.
    Lógica pura sin Pygame — envoltura Gymnasium en Semana 3.

    Patrones aplicados:
        Singleton  → Config (configuración global)
        Factory    → TanqueFactory, BalaFactory, PowerUpFactory
        Observer   → GestorEventos (comunicación entre sistemas)
    """

    JUGANDO  = "jugando"
    VICTORIA = "victoria"
    DERROTA  = "derrota"

    def __init__(self, datos_mapa: list = None, modelo_enemigo=None,
                 epsilon_enemigo: float = 0.3, delay_disparo: int = 30,
                 random_spawns: bool = False):
        self.cfg     = cfg
        self.mapa    = Mapa(datos_mapa)
        self.eventos = GestorEventos()
        self.random_spawns = random_spawns

        self.jugador  = TanqueFactory.crear_jugador(equipo=1)
        
        if self.random_spawns:
            import random
            celdas_libres = []
            # Buscar celdas transitables solo en el sector inferior (filas 18 a 25) cerca de la base
            for f in range(18, self.mapa.FILAS):
                for c in range(self.mapa.COLUMNAS):
                    if f >= 23 and 11 <= c <= 15:
                        continue
                    if self.mapa.es_transitable(f, c):
                        celdas_libres.append((f, c))
            if celdas_libres:
                f_j, c_j = random.choice(celdas_libres)
                self.jugador.x = c_j * 32
                self.jugador.y = f_j * 32
                self.jugador.direccion = random.randint(0, 3)

        self.obs_size_enemigo = modelo_enemigo.observation_space.shape[0] if (modelo_enemigo and hasattr(modelo_enemigo, "observation_space")) else 44
        self.spawner  = Spawner(
            modelo_enemigo=modelo_enemigo,
            epsilon=epsilon_enemigo,
            delay_disparo=delay_disparo
        )
        self.powerups = GestorPowerUps()
        self.balas    = []

        self.estado     = self.JUGANDO
        self.puntuacion = 0
        self.frame      = 0

        self.enemigos_congelados     = False
        self.timer_congelado         = 0
        self.aguila_protegida        = False
        self.timer_aguila_protegida  = 0

        self._registrar_eventos()

    # ------------------------------------------------------------------
    # OBSERVER — registro de suscripciones
    # ------------------------------------------------------------------

    def _registrar_eventos(self):
        self.eventos.suscribir('enemigo_muerto',   self._on_enemigo_muerto)
        self.eventos.suscribir('jugador_hit',      self._on_jugador_hit)
        self.eventos.suscribir('aguila_destruida', self._on_aguila_destruida)
        self.eventos.suscribir('powerup_recogido', self._on_powerup_recogido)

    def _on_enemigo_muerto(self, enemigo):
        self.puntuacion += enemigo.puntos
        self.spawner.notificar_eliminado(enemigo)

        if enemigo.es_especial:
            pu = PowerUpFactory.crear()
            self.powerups.activos.append(pu)

    def _on_jugador_hit(self, jugador):
        jugador.recibir_danio(1)
        if not jugador.activo:
            jugador.perder_vida()
            self.eventos.emitir('jugador_muerto', jugador)

    def _on_aguila_destruida(self, _):
        self.estado = self.DERROTA

    def _on_powerup_recogido(self, pu):
        if pu.tipo == ESTRELLA:
            self.jugador.subir_nivel()

        elif pu.tipo == CASCO:
            self.jugador.invencible = True
            self.jugador.timer_inv  = 600

        elif pu.tipo == RELOJ:
            self.enemigos_congelados = True
            self.timer_congelado     = 600

        elif pu.tipo == TANQUE:
            self.jugador.vidas += 1

        elif pu.tipo == GRANADA:
            for e in self.spawner.activos[:]:
                e.activo = False
                self.puntuacion += e.puntos
                self.spawner.notificar_eliminado(e)

        elif pu.tipo == PALA:
            self.aguila_protegida        = True
            self.timer_aguila_protegida  = 1200

    # ------------------------------------------------------------------
    # LOOP PRINCIPAL
    # ------------------------------------------------------------------

    def step(self, accion: int) -> tuple:
        """
        Avanza un frame.
        accion: 0=quieto 1=arriba 2=derecha 3=abajo 4=izquierda 5=disparar
        Retorna (recompensa, terminado, info)
        """
        if self.estado != self.JUGANDO:
            return 0, True, {"estado": self.estado}

        self.frame    += 1
        recompensa     = 0

        recompensa    += self._procesar_accion_jugador(accion)

        if not self.enemigos_congelados:
            self._actualizar_enemigos()

        recompensa    += self._actualizar_balas()
        self._actualizar_spawner()
        self._actualizar_powerups()
        self._actualizar_timers()
        self._verificar_estado()

        terminado = self.estado != self.JUGANDO
        info = {
            "estado":             self.estado,
            "puntuacion":         self.puntuacion,
            "frame":              self.frame,
            "enemigos_eliminados": self.spawner.eliminados,
        }

        return recompensa, terminado, info

    # ------------------------------------------------------------------
    # ACCIÓN DEL JUGADOR
    # ------------------------------------------------------------------

    def _procesar_accion_jugador(self, accion: int) -> float:
        if not self.jugador.activo:
            return 0

        recompensa = 0

        if accion == 0:
            recompensa -= 0.01

        elif accion in (1, 2, 3, 4):
            dirs = {1: 0, 2: 1, 3: 2, 4: 3}
            self.jugador.direccion = dirs[accion]
            movido = self._mover_tanque(self.jugador)
            recompensa += 0.01 if movido else 0

        elif accion == 5:
            self._disparar(self.jugador)

        return recompensa

    # ------------------------------------------------------------------
    # MOVIMIENTO
    # ------------------------------------------------------------------

    def _mover_tanque(self, tanque) -> bool:
        dx, dy   = tanque.obtener_vector_direccion()
        nuevo_x  = tanque.x + dx * tanque.velocidad
        nuevo_y  = tanque.y + dy * tanque.velocidad

        limite_x = (cfg.CELDAS_X - 1) * cfg.TAM_CELDA
        limite_y = (cfg.CELDAS_Y - 1) * cfg.TAM_CELDA

        if not (0 <= nuevo_x <= limite_x and 0 <= nuevo_y <= limite_y):
            return False

        esquinas = [
            (nuevo_x,               nuevo_y),
            (nuevo_x + cfg.TAM_CELDA - 1, nuevo_y),
            (nuevo_x,               nuevo_y + cfg.TAM_CELDA - 1),
            (nuevo_x + cfg.TAM_CELDA - 1, nuevo_y + cfg.TAM_CELDA - 1),
        ]

        for px, py in esquinas:
            fila, col = self.mapa.pixel_a_celda(px, py)
            if not self.mapa.es_transitable(fila, col):
                return False

        tanque.x = nuevo_x
        tanque.y = nuevo_y

        fila, col = self.mapa.pixel_a_celda(nuevo_x + 16, nuevo_y + 16)
        if self.mapa.es_hielo(fila, col):
            tanque.x += dx * tanque.velocidad
            tanque.y += dy * tanque.velocidad

        return True

    # ------------------------------------------------------------------
    # DISPARO — usa BalaFactory
    # ------------------------------------------------------------------

    def _disparar(self, tanque):
        if not tanque.puede_disparar():
            return

        bala = BalaFactory.crear(tanque)
        tanque.balas_activas += 1
        self.balas.append(bala)

    # ------------------------------------------------------------------
    # BALAS
    # ------------------------------------------------------------------

    def _actualizar_balas(self) -> float:
        recompensa = 0

        for bala in self.balas[:]:
            if not bala.activo:
                continue

            bala.actualizar()

            limite = cfg.CELDAS_X * cfg.TAM_CELDA

            if not (0 <= bala.x <= limite and 0 <= bala.y <= limite):
                bala.destruir()
                continue

            # Colisión con terreno
            fila, col = self.mapa.pixel_a_celda(bala.x, bala.y)
            celda     = self.mapa.obtener_celda(fila, col)

            # Las balas atraviesan agua y árboles — solo colisionan
            # con ladrillo, acero y águila
            if celda and not celda.transitable and celda.tipo not in (AGUA, ARBOL, HIELO):
                if celda.tipo == AGUILA:
                    self.eventos.emitir('aguila_destruida', None)

                celda.recibir_danio(bala.danio,
                                    es_acero=bala.puede_destruir_acero)
                self.eventos.emitir('bala_impacto', {'bala': bala, 'celda': celda})
                bala.destruir()
                continue

            # Bala jugador → enemigos
            if isinstance(bala.duenio, TanqueJugador):
                for enemigo in self.spawner.activos[:]:
                    if bala.activo and bala.colisiona_con(enemigo):
                        enemigo.recibir_danio(bala.danio)
                        bala.destruir()
                        if not enemigo.activo:
                            recompensa += 1.0
                            self.eventos.emitir('enemigo_muerto', enemigo)
                        else:
                            recompensa += 0.3  # Recompensa intermedia por impacto (clave para tanques blindados)
                        break

            # Bala enemigo → jugador
            elif isinstance(bala.duenio, TanqueEnemigo):
                if bala.activo and bala.colisiona_con(self.jugador):
                    if not self.jugador.invencible:
                        recompensa -= 1.0
                        self.eventos.emitir('jugador_hit', self.jugador)
                        bala.destruir()

        self.balas = [b for b in self.balas if b.activo]
        return recompensa

    # ------------------------------------------------------------------
    # ENEMIGOS
    # ------------------------------------------------------------------

    def _actualizar_enemigos(self):
        # Actualiza timers UNA vez por frame
        self.spawner.actualizar_timers()

        for enemigo in self.spawner.activos:
            enemigo.actualizar()
            obs    = self._observacion_enemigo(enemigo)
            accion = self.spawner.obtener_accion(enemigo, obs)

            if accion in (0, 1, 2, 3):
                enemigo.direccion = accion
                self._mover_tanque(enemigo)
            elif accion == 4:
                pass
            elif accion == 5:
                if self.spawner.puede_disparar_enemigo(enemigo):
                    self._disparar(enemigo)

    def _observacion_enemigo(self, enemigo) -> list:
        """
        Construye observación de 44 valores desde perspectiva del enemigo.
        Invierte roles: el enemigo es el 'jugador' y el jugador es el 'enemigo'.
        Objetivo del enemigo: destruir al jugador y al águila.
        """
        MAX = float(cfg.CELDAS_X * cfg.TAM_CELDA)
        obs = [0.0] * self.obs_size_enemigo

        # [0-2] Posición del enemigo (él mismo como "jugador")
        obs[0] = (enemigo.x / MAX) * 2 - 1
        obs[1] = (enemigo.y / MAX) * 2 - 1
        obs[2] = enemigo.direccion / 3.0 * 2 - 1

        # [3-5] El jugador real como "enemigo a destruir"
        j = self.jugador
        if j.activo:
            obs[3] = (j.x / MAX) * 2 - 1
            obs[4] = (j.y / MAX) * 2 - 1
            obs[5] = j.direccion / 3.0 * 2 - 1

        # [6-14] Otros enemigos activos como "aliados" (posición)
        otros = [e for e in self.spawner.activos if e is not enemigo][:3]
        for i, otro in enumerate(otros):
            base = 6 + i * 3
            obs[base]     = (otro.x / MAX) * 2 - 1
            obs[base + 1] = (otro.y / MAX) * 2 - 1
            obs[base + 2] = otro.direccion / 3.0 * 2 - 1

        # [15-23] Balas activas
        balas = [b for b in self.balas if b.activo][:3]
        for i, b in enumerate(balas):
            base = 15 + i * 3
            obs[base]     = (b.x / MAX) * 2 - 1
            obs[base + 1] = (b.y / MAX) * 2 - 1
            obs[base + 2] = b.direccion / 3.0 * 2 - 1

        # [24] Distancia al jugador (objetivo principal)
        dist_jugador = abs(enemigo.x - j.x) + abs(enemigo.y - j.y)
        obs[24] = (dist_jugador / MAX) * 2 - 1

        # [25] Distancia al águila (objetivo secundario)
        aguila_x = 13 * cfg.TAM_CELDA
        aguila_y = 25 * cfg.TAM_CELDA
        dist_aguila = abs(enemigo.x - aguila_x) + abs(enemigo.y - aguila_y)
        obs[25] = (dist_aguila / MAX) * 2 - 1

        # [26-27] Estado
        obs[26] = enemigo.vida / 4.0 * 2 - 1
        obs[27] = 1.0   # siempre activo

        # [28-35] Terreno adyacente
        fila_e = enemigo.y // cfg.TAM_CELDA
        col_e  = enemigo.x // cfg.TAM_CELDA
        vecinos = [(-1,0),(0,1),(1,0),(0,-1),(-1,1),(1,1),(1,-1),(-1,-1)]
        for i, (df, dc) in enumerate(vecinos):
            celda = self.mapa.obtener_celda(fila_e + df, col_e + dc)
            if celda is None:
                obs[28 + i] = 1.0
            else:
                obs[28 + i] = 0.0 if celda.transitable else 1.0

        return obs

    # ------------------------------------------------------------------
    # SPAWNER
    # ------------------------------------------------------------------

    def _actualizar_spawner(self):
        if self.frame % cfg.FPS_SPAWN == 0:
            self.spawner.spawnear(mapa=self.mapa, random_spawns=self.random_spawns)

    # ------------------------------------------------------------------
    # POWERUPS
    # ------------------------------------------------------------------

    def _actualizar_powerups(self):
        self.powerups.actualizar()
        pu = self.powerups.verificar_colision(self.jugador)
        if pu:
            self.eventos.emitir('powerup_recogido', pu)

    # ------------------------------------------------------------------
    # TIMERS
    # ------------------------------------------------------------------

    def _actualizar_timers(self):
        if self.enemigos_congelados:
            self.timer_congelado -= 1
            if self.timer_congelado <= 0:
                self.enemigos_congelados = False

        if self.aguila_protegida:
            self.timer_aguila_protegida -= 1
            if self.timer_aguila_protegida <= 0:
                self.aguila_protegida = False

        self.jugador.actualizar()

    # ------------------------------------------------------------------
    # CONDICIÓN DE FIN
    # ------------------------------------------------------------------

    def _verificar_estado(self):
        if self.spawner.nivel_completado():
            self.estado = self.VICTORIA

        if not self.jugador.activo and self.jugador.vidas <= 0:
            self.estado = self.DERROTA

    # ------------------------------------------------------------------
    # UTILIDADES
    # ------------------------------------------------------------------

    def reset(self, datos_mapa: list = None):
        self.eventos.limpiar()
        self.__init__(datos_mapa, random_spawns=self.random_spawns)

    def obtener_estado(self) -> dict:
        return {
            "jugador_x":          self.jugador.x,
            "jugador_y":          self.jugador.y,
            "jugador_vidas":      self.jugador.vidas,
            "jugador_nivel":      self.jugador.nivel_poder,
            "enemigos":           len(self.spawner.activos),
            "puntuacion":         self.puntuacion,
            "estado":             self.estado,
        }

    def __repr__(self):
        return (f"Juego(frame={self.frame}, "
                f"estado={self.estado}, "
                f"puntos={self.puntuacion})")