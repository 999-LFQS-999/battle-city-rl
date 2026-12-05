<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1E1B4B,50:7C3AED,100:EC4899&height=200&section=header&text=Battle%20City%20RL&fontSize=46&fontColor=F8FAFC&desc=Motor%202D%20en%20Pygame%20%28GoF%29%20%2B%20Agentes%20Aut%C3%B3nomos%20PPO%20%28Stable-Baselines3%29&descSize=16&descColor=F3E8FF" width="100%" />

# 🎮 Battle City RL — Motor 2D desde Cero + Agentes PPO Especialistas

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/Deep%20RL-PyTorch%20CUDA-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge)](https://pytorch.org/) [![Stable-Baselines3](https://img.shields.io/badge/Algoritmo-PPO%20%28SB3%29-8B5CF6?style=for-the-badge)](https://stable-baselines3.readthedocs.io/) [![Gymnasium](https://img.shields.io/badge/Entorno-Gymnasium-10B981?style=for-the-badge)](https://gymnasium.farama.org/) [![Pygame](https://img.shields.io/badge/Motor%202D-Pygame%202.6%2B-F59E0B?style=for-the-badge)](https://www.pygame.org/) [![License](https://img.shields.io/badge/Licencia-MIT-4CAF50?style=for-the-badge)](LICENSE)

</div>

---

### 🌟 Resumen Ejecutivo & Diseño del Sistema

**Battle City RL** combina dos desafíos de ingeniería en un solo repositorio: la **reconstrucción completa desde cero de un videojuego clásico 2D** aplicando patrones de diseño clásicos (**Singleton**, **Factory Method**, **Observer** y desacoplamiento total lógica/render), y su integración como entorno continuo de **Gymnasium (`Box(44,)`, `Discrete(6)`)** para entrenar **4 políticas autónomas especializadas con PPO en GPU (`5M+` steps)** capaces de jugar, cooperar, defender la base o combatir entre sí en duelos **IA vs IA (`1vs1`)**.

---

## 🏛️ Arquitectura: Motor de Juego Desacoplado + Bucle RL

```mermaid
flowchart TD
    subgraph Motor["MOTOR 2D PURO - src/game/ (HEADLESS COMPATIBLE)"]
        A["Config (Singleton: Grilla 26x26 / 832x832 px)"]
        B["Factories (Tanque / Bala / PowerUp)"]
        C["Juego Core (Física, Colisiones, Muros, Águila)"]
        D["GestorEventos (Observer Bus)"]
        E["Renderer Pygame (Activado solo en evaluación/juego)"]
    end

    subgraph RL["ECOSISTEMA GYMNASIUM + PPO - src/environment/"]
        F["BattleCityEnv (Obs 44D normalizada / 6 Acciones)"]
        G["6 Entornos Especialistas (Agresivo, Defensivo, PvP, 1vs1)"]
        H["Stable-Baselines3 PPO (PyTorch GPU CUDA)"]
    end

    A --> C
    B --> C
    C -->|Notifica eventos| D
    D -->|Calcula Reward Shaping| F
    C <-->|Step / State| F
    C -.->|Render Opcional| E
    F <--> G
    G <--> H

    classDef motor fill:#1E293B,stroke:#38BDF8,stroke-width:2px,color:#F1F5F9;
    classDef rl fill:#311042,stroke:#EC4899,stroke-width:2px,color:#F1F5F9;

    class A,B,C,D,E motor;
    class F,G,H rl;
```

---

## 🔀 Ciclo de Entrenamiento Curricular y Duelo Autónomo `1vs1`

```mermaid
sequenceDiagram
    autonumber
    participant Curr as Curriculum (Fase A -> Fase B)
    participant Env as BattleCityEnv (Headless)
    participant PPO as Agente PPO (CUDA GPU)
    participant Duelo as Arena Duelo 1vs1 (Pygame UI)

    Curr->>Env: Fase A (Navegación en mapa libre sin enemigos)
    PPO->>Env: Observa vector 44D [-1, 1] -> Elige Discrete(6)
    Env-->>PPO: Reward Shaping por progreso, puntería y protección de base
    Curr->>Env: Fase B (Escenarios completos con muros y tanques rivales)
    PPO->>Duelo: Exporta 4 políticas finales best_model.zip
    Duelo-->>Duelo: Enfrenta Agente Verde vs Agente Azul en tiempo real
```

---

## 🤖 Políticas Entrenadas Disponibles (`training/modelos_gpu/`)

| Agente (`best_model.zip`) | Especialidad Conductual | Uso Principal |
| :--- | :--- | :--- |
| **`general/`** | Política equilibrada multi-escenario | Supervivencia, limpieza de oleadas y control de mapa |
| **`agresivo/`** | Reward shaping orientado a caza activa y disparo | Duelos `1vs1` y presión ofensiva constante |
| **`defensivo/`** | Prioriza cobertura de la base (Águila) e intercepción | Protección de objetivo ante múltiples atacantes |
| **`enemigo/`** | Comportamiento adversarial especializado | Entrenamiento y validación cruzada de rivales |

* **Vector de Estado (`44` features):** Posición propia, orientación, coordenadas relativas al Águila, distancias/ángulos a enemigos y proyectiles, y sensores locales de obstáculos (sin CNN pesadas sobre píxeles).
* **Espacio de Acciones (`Discrete(6)`):** `0=Quieto`, `1=Arriba`, `2=Derecha`, `3=Abajo`, `4=Izquierda`, `5=Disparar`.

---

## 📂 Estructura del Repositorio

```text
battle-city-rl/
├── main.py                         # Modo jugador humano (WASD / Flechas + Espacio)
├── requirements.txt                # Dependencias portables (CPU / CUDA)
├── assets/                         # Mapas (5 niveles + arena 1vs1), sprites y audio WAV
├── src/
│   ├── game/                       # Motor puro (Singleton, Factory, Observer, Renderer)
│   └── environment/                # Puentes Gymnasium + 6 especialistas
├── training/
│   ├── menu_grafico.py             # ⭐ Lanzador visual unificado (jugar, evaluar y enfrentar IAs)
│   ├── duelo_1vs1.py               # ⭐ Combate autónomo IA vs IA (Verde vs Azul)
│   ├── curriculum.py               # Entrenamiento por fases progresivas
│   ├── evaluar_acciones.py         # Diagnóstico de distribución de acciones
│   ├── gpu/                        # Scripts acelerados CUDA (hasta 5M+ steps)
│   └── modelos_gpu/                # 4 modelos finales best_model.zip listos para inferencia
└── docs/                           # 17 documentos técnicos de arquitectura y entrenamiento
```

---

## 🚀 Instalación y Ejecución Rápida

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Lanzador visual unificado (Recomendado)
python training/menu_grafico.py

# Jugar manualmente (Humano)
python main.py

# Combate autónomo IA vs IA en arena 1vs1
python training/duelo_1vs1.py
```

*Documentación técnica detallada en [`docs/`](docs/).*
