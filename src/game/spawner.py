# src/game/spawner.py
# Spawner con soporte para IA aleatoria o modelo PPO

import random
import numpy as np
from src.game.entities import TanqueEnemigo

PUNTOS_SPAWN = [
    (0,  0),
    (0, 12),
    (0, 22),   # Movido de (0,24) para evitar obstrucciones por ladrillos en NIVEL_01
]

SECUENCIA_DEFAULT = (
    ["basic"] * 4 +
    ["fast"]  * 4 +
    ["basic"] * 4 +
    ["power"] * 4 +
    ["armor"] * 4
)


class Spawner:
    """
    Gestiona la cola de enemigos.
    Soporta dos modos:
      - IA aleatoria (modo clásico)
      - Modelo PPO cargado (enemigos inteligentes)

    Sistema de disparo:
      - Un solo timer por enemigo
      - Se decrementa en actualizar_timers() una vez por frame
      - puede_disparar_enemigo() verifica y resetea el timer
    """

    MAX_ACTIVOS = 4
    MAX_TOTAL   = 20

    def __init__(self, secuencia: list = None,
                 modelo_enemigo=None, epsilon: float = 0.3,
                 delay_disparo: int = 30):
        self.cola            = list(secuencia or SECUENCIA_DEFAULT)
        self.activos         = []
        self.eliminados      = 0
        self._spawn_idx      = 0
        self.modelo_enemigo  = modelo_enemigo
        self.epsilon         = epsilon
        self.delay_disparo   = delay_disparo
        self._timers_disparo = {}   # {id(enemigo): frames_restantes}

    # ------------------------------------------------------------------
    # SPAWN
    # ------------------------------------------------------------------

    def puede_spawnear(self) -> bool:
        return (
            len(self.cola) > 0 and
            len(self.activos) < self.MAX_ACTIVOS
        )

    def spawnear(self, mapa=None, random_spawns=False) -> TanqueEnemigo | None:
        if not self.puede_spawnear():
            return None

        tipo = self.cola.pop(0)
        
        if random_spawns and mapa is not None:
            # Buscar una celda transitable al azar
            celdas_libres = []
            for f in range(mapa.FILAS):
                for c in range(mapa.COLUMNAS):
                    # Evitar la base del águila
                    if f >= 23 and 11 <= c <= 15:
                        continue
                    if mapa.es_transitable(f, c):
                        celdas_libres.append((f, c))
            if celdas_libres:
                import random
                fila, col = random.choice(celdas_libres)
            else:
                fila, col = PUNTOS_SPAWN[self._spawn_idx % len(PUNTOS_SPAWN)]
                self._spawn_idx += 1
        else:
            fila, col = PUNTOS_SPAWN[self._spawn_idx % len(PUNTOS_SPAWN)]
            self._spawn_idx += 1

        enemigo = TanqueEnemigo(col * 32, fila * 32, tipo)
        self.activos.append(enemigo)
        self._timers_disparo[id(enemigo)] = 0   # listo para disparar
        return enemigo

    # ------------------------------------------------------------------
    # TIMER DE DISPARO — se llama UNA vez por frame desde juego.py
    # ------------------------------------------------------------------

    def actualizar_timers(self):
        """
        Decrementa timers de disparo de todos los enemigos activos.
        Debe llamarse UNA sola vez por frame en juego._actualizar_enemigos().
        """
        for enemigo in self.activos:
            eid = id(enemigo)
            if eid in self._timers_disparo and self._timers_disparo[eid] > 0:
                self._timers_disparo[eid] -= 1

    def puede_disparar_enemigo(self, enemigo) -> bool:
        """
        Verifica si el enemigo puede disparar.
        Si puede → resetea el timer al delay configurado.
        """
        eid = id(enemigo)
        if self._timers_disparo.get(eid, 0) <= 0:
            self._timers_disparo[eid] = self.delay_disparo
            return True
        return False

    # ------------------------------------------------------------------
    # ACCIÓN
    # ------------------------------------------------------------------

    def obtener_accion(self, enemigo, observacion=None) -> int:
        """
        Decide la acción del enemigo sin tocar timers.
        Epsilon-greedy si hay modelo PPO, aleatorio si no.
        """
        if self.modelo_enemigo is None or observacion is None:
            return self._accion_aleatoria(enemigo)

        if random.random() < self.epsilon:
            return self._accion_aleatoria(enemigo)

        from src.game.utils import espejar_observacion, espejar_accion
        obs_espejada = espejar_observacion(observacion)
        obs_array = np.array(obs_espejada, dtype=np.float32).reshape(1, -1)
        accion, _ = self.modelo_enemigo.predict(obs_array, deterministic=True)
        return espejar_accion(int(accion))

    def _accion_aleatoria(self, enemigo) -> int:
        """
        IA aleatoria con posibilidad de disparo.
        2%  → cambia dirección
        4%  → dispara (acción 5)
        94% → continúa en la misma dirección
        """
        r = random.random()
        if r < 0.02:
            return random.randint(0, 3)
        elif r < 0.06:
            return 5
        return enemigo.direccion

    # ------------------------------------------------------------------
    # NOTIFICACIONES
    # ------------------------------------------------------------------

    def notificar_eliminado(self, enemigo):
        if enemigo in self.activos:
            self.activos.remove(enemigo)
            self._timers_disparo.pop(id(enemigo), None)
            self.eliminados += 1

    def nivel_completado(self) -> bool:
        return self.eliminados >= self.MAX_TOTAL

    def estado(self) -> dict:
        return {
            "en_cola":    len(self.cola),
            "activos":    len(self.activos),
            "eliminados": self.eliminados,
            "completado": self.nivel_completado(),
            "modo":       "inteligente" if self.modelo_enemigo else "aleatorio",
        }

    def __repr__(self):
        return (
            f"Spawner(cola={len(self.cola)}, "
            f"activos={len(self.activos)}, "
            f"modo={'PPO' if self.modelo_enemigo else 'random'})"
        )