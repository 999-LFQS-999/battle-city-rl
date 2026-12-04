# Proyecto BattleCityRL
# autor:luis fernando quispe sullca
# carrera ing en ciencias de la computacion
# Arquitectura de Comunicación e Interacción de Módulos

Este documento describe la arquitectura detallada de intercomunicación de módulos del proyecto **BattleCityRL**. Explica la secuencia temporal de un frame de simulación (`step`), cómo interactúan las entidades físicas con el mapa y el flujo de propagación de eventos asíncronos.

---

## 1. El Bucle del Frame: Flujo de Ejecución de `step(accion)`

Toda la simulación está orquestada por la clase `Juego` ([juego.py](file:///d:/Projects/BattleCityRL/src/game/juego.py)). La secuencia de eventos de un cuadro (ejecutada 60 veces por segundo en tiempo real) se detalla en el siguiente diagrama de flujo:

```mermaid
sequenceDiagram
    participant E as Entorno (Gym/Usuario)
    participant J as Juego (juego.py)
    participant P as TanqueJugador (entities.py)
    participant M as Mapa (mapa.py)
    participant S as Spawner (spawner.py)
    participant B as Bala (bala.py)
    participant O as GestorEventos (eventos.py)

    E->>J: step(accion)
    Note over J: Incrementar frame counter
    
    J->>P: _procesar_accion_jugador(accion)
    alt Acción es Movimiento (1-4)
        P->>M: _mover_tanque() / es_transitable()
        M-->>P: Retorna si colisiona o no
    else Acción es Disparar (5)
        P->>J: puede_disparar()
        J->>O: crear bala y añadir a lista
    end

    J->>S: actualizar_timers()
    J->>S: obtener_acciones_enemigos()
    Note over S: Decide movimiento/disparo (PPO o Random)

    J->>B: _actualizar_balas()
    loop Por cada bala activa
        B->>B: mover()
        B->>M: verificar colisión terreno
        alt Impacto Ladrillo/Acero/Águila
            B->>M: recibir_danio()
            J->>O: emitir('bala_impacto')
            alt Águila Destruida
                J->>O: emitir('aguila_destruida')
            end
        end
        B->>P: verificar colisión tanques
        alt Impacto en Enemigo
            J->>O: emitir('enemigo_muerto')
        end
    end

    J->>J: _verificar_condicion_fin()
    J-->>E: Retorna (recompensa, terminado, info)
```

---

## 2. Protocolo de Movimiento y Colisiones

El movimiento de cualquier tanque (jugador o enemigo) está desacoplado del terreno. El proceso se ejecuta de la siguiente manera:
1.  El tanque propone una nueva coordenada virtual $(x + dx, y + dy)$ multiplicando su velocidad por su dirección.
2.  El método `_mover_tanque` de `Juego` consulta al `Mapa` mediante la función `pixel_a_celda()` para obtener las esquinas físicas que ocupará el tanque en el siguiente frame (un área de 32x32 píxeles).
3.  El `Mapa` verifica las propiedades de las celdas resultantes en la matriz 2D. Si alguna celda tiene la propiedad `transitable = False` (Ladrillo, Acero, Agua o límites del mapa), el movimiento es cancelado y la posición del tanque permanece inmóvil.
4.  Si la celda sobre la que se mueve el tanque es de tipo `HIELO`, se ejecuta una traslación adicional de deslizamiento inercial de la misma magnitud.

---

## 3. Desacoplamiento de Eventos (Observer Pattern)

La comunicación entre sistemas distantes no se hace por llamadas directas, sino mediante eventos usando `GestorEventos` ([eventos.py](file:///d:/Projects/BattleCityRL/src/game/eventos.py)).

Por ejemplo, cuando una bala del jugador destruye un tanque enemigo:
1.  `Juego` llama al método `destruir()` de la bala e invalida el enemigo.
2.  `Juego` emite el evento `'enemigo_muerto'` enviando como argumento (*payload*) la instancia del enemigo destruido.
3.  El `Spawner` recibe la notificación (porque se suscribió al evento en el `__init__` del juego) y remueve el ID del enemigo de su lista de activos, decrementa el contador global y evalúa si el nivel se ha completado.
4.  La puntuación del jugador se actualiza en base a los puntos asociados al tipo de tanque enemigo destruido.
5.  Si el enemigo era de tipo "especial" (plateado), el sistema de eventos dispara de forma paralela el spawn de un `PowerUp` aleatorio en el mapa a través de `PowerUpFactory`.

---

## 4. Renderizado Desacoplado (Strategy Pattern)

El renderizador (`Renderer`) se comporta de forma puramente pasiva. No puede modificar ninguna variable de estado del juego (posición, vida, balas, etc.).
*   Cuando la interfaz gráfica está activa (`render_mode="human"`), el `Renderer` toma una instantánea del estado actual de `Juego` (copia sus variables miembro).
*   Dibuja secuencialmente en su superficie de Pygame:
    1.  La rejilla de fondo del mapa.
    2.  Las balas y efectos activos.
    3.  Los tanques del jugador y de los enemigos con sus respectivos cañones orientados.
    4.  El panel HUD lateral con las vidas, puntuación y cola restante.
*   Finalmente, ejecuta `pygame.display.flip()` para refrescar la pantalla y sincroniza el tiempo usando `clock.tick(60)`.
