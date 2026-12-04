# src/game/eventos.py
# Patrón Observer — sistema de eventos desacoplado

from typing import Callable


class GestorEventos:
    """
    Permite que cualquier sistema se suscriba a eventos del juego
    sin que el Juego conozca a sus suscriptores directamente.

    Eventos disponibles:
        'enemigo_muerto'    → payload: TanqueEnemigo
        'jugador_hit'       → payload: TanqueJugador
        'jugador_muerto'    → payload: TanqueJugador
        'powerup_recogido'  → payload: PowerUp
        'aguila_destruida'  → payload: None
        'nivel_completado'  → payload: None
        'bala_impacto'      → payload: dict(bala, celda)
    """

    def __init__(self):
        self._suscriptores: dict[str, list[Callable]] = {}

    def suscribir(self, evento: str, callback: Callable):
        """Registra un callback para un tipo de evento."""
        if evento not in self._suscriptores:
            self._suscriptores[evento] = []
        self._suscriptores[evento].append(callback)

    def desuscribir(self, evento: str, callback: Callable):
        if evento in self._suscriptores:
            self._suscriptores[evento].remove(callback)

    def emitir(self, evento: str, payload=None):
        """Notifica a todos los suscriptores de un evento."""
        for callback in self._suscriptores.get(evento, []):
            callback(payload)

    def limpiar(self):
        """Elimina todas las suscripciones."""
        self._suscriptores.clear()

    def __repr__(self):
        total = sum(len(v) for v in self._suscriptores.values())
        return f"GestorEventos(eventos={len(self._suscriptores)}, callbacks={total})"