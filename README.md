# 🎮 Battle City RL — Motor 2D desde Cero + Agentes PPO Especialistas

Implementación completa desde cero del clásico **Battle City (NES)** en **Python + Pygame** desacoplado como entorno estándar de **Gymnasium** para entrenar, evaluar y enfrentar agentes autónomos mediante **Deep Reinforcement Learning (PPO · Stable-Baselines3 + PyTorch)**.

- **Autor:** Luis Fernando Quispe Sullca
- **Stack:** `Python 3.10+`, `Pygame 2.6+`, `Gymnasium`, `Stable-Baselines3 (PPO)`, `PyTorch`, `NumPy`
- **Licencia:** [LICENSE](LICENSE)

---

## 🧠 Arquitectura y Diseño de Software

```text
battle-city-rl/
├── main.py                         # Modo jugador humano (teclado WASD/Flechas + Espacio)
├── requirements.txt                # Dependencias portables (CPU/CUDA)
├── assets/
│   ├── maps/                       # 5 niveles + arena 1vs1 + mapas de diagnóstico
│   ├── sounds/                     # Efectos WAV del juego
│   └── sprites/                    # Sprites originales de tanques, muros y águila
├── src/
│   ├── game/                       # Motor puro desacoplado (sin dependencias de RL)
│   │   ├── config.py               # Singleton de configuración global
│   │   ├── factory.py              # Factory Method (TanqueFactory, BalaFactory, PowerUpFactory)
│   │   ├── eventos.py              # Observer (bus de eventos de combate y puntuación)
│   │   ├── renderer.py             # Renderizador Pygame aislable (permite entrenamiento headless)
│   │   ├── juego.py, entities.py, mapa.py, bala.py, spawner.py, powerups.py
│   └── environment/                # Puentes Gymnasium y especialistas
│       ├── battle_city_env.py      # Entorno base Box(44,) / Discrete(6) + reward shaping
│       └── especialistas/          # env_agresivo, env_defensivo, env_enemigo, env_diagnostico, env_pvp, env_1vs1
├── training/
│   ├── menu_grafico.py             # ⭐ Lanzador visual unificado en Pygame
│   ├── duelo_1vs1.py               # ⭐ Combate autónomo IA vs IA (Verde vs Azul)
│   ├── curriculum.py               # Entrenamiento progresivo (Fase A movimiento -> Fase B mapa real)
│   ├── evaluar_acciones.py         # Diagnóstico heurístico de decisiones de la política
│   ├── gpu/                        # Scripts de entrenamiento acelerado CUDA (hasta 5M+ steps)
│   └── modelos_gpu/                # 4 modelos finales listos para inferencia (best_model.zip)
└── docs/                           # 17 documentos de arquitectura, entrenamiento y análisis técnico
```

### Patrones de Diseño Aplicados
- **Singleton (`Config`):** Fuente única de parámetros de física, FPS y grilla `26×26` (`832×832 px`).
- **Factory Method (`TanqueFactory`, `BalaFactory`, `PowerUpFactory`):** Creación parametrizada de entidades y cálculo automático de origen de disparo.
- **Observer (`GestorEventos`):** Desacopla eventos de destrucción/daño entre motor, spawner, HUD y cálculo de recompensas.
- **Separación Lógica/Vista (`Renderer`):** Permite ejecutar miles de pasos por segundo en modo *headless* durante entrenamiento y activar Pygame al evaluar.

---

## 🤖 Estrategia de Entrenamiento RL (PPO)

1. **Vector de Observación Compacto (`44` features normalizadas en `[-1, 1]`):** Distancias relativas a enemigos, balas, base (águila), orientación y percepción local de obstáculos (evitando CNN pesadas sobre píxeles crudos).
2. **Espacio de Acciones (`Discrete(6)`):** `0=Quieto`, `1=Arriba`, `2=Derecha`, `3=Abajo`, `4=Izquierda`, `5=Disparar`.
3. **Curriculum Learning + Especialistas:**
   - **Agente General (`modelos_gpu/general/best_model.zip`):** Entrenado por fases (movimiento base en mapa vacío → combate completo en mapa real).
   - **Agente Agresivo (`modelos_gpu/agresivo/best_model.zip`):** Reward shaping orientado a cazar tanques enemigos y mantener duelos **1vs1 IA vs IA**.
   - **Agente Defensivo (`modelos_gpu/defensivo/best_model.zip`):** Prioriza protección de la base (águila) e intercepción cercana.
   - **Agente Enemigo (`modelos_gpu/enemigo/best_model.zip`):** Política especializada para tanques rivales en escenarios de prueba.

---

## 🚀 Instalación y Uso

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Abrir el Menú Gráfico Unificado (recomendado: probar agentes, mapas y duelos)
python training/menu_grafico.py

# 4. O jugar manualmente en modo humano
python main.py

# 5. O lanzar combate autónomo IA vs IA por consola
python training/duelo_1vs1.py
```
*(Documentación extendida de cada etapa y análisis de hiperparámetros disponible en [`docs/`](docs/)).*
