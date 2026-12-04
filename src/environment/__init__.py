# src/environment/__init__.py
# Registro del entorno en Gymnasium

from gymnasium.envs.registration import register

register(
    id="BattleCity-v0",
    entry_point="src.environment.battle_city_env:BattleCityEnv",
    max_episode_steps=10000,
)

# Este código registra un nuevo entorno de juego llamado "BattleCity-v0" en la biblioteca Gymnasium.

from gymnasium.envs.registration import register

# Entorno base
register(
    id="BattleCity-v0",
    entry_point="src.environment.battle_city_env:BattleCityEnv",
    max_episode_steps=10000,
)

# Entornos de diagnóstico
for _mapa in ["muro_frontal", "corredor_vertical",
              "defensa_aguila", "campo_abierto", "laberinto"]:
    register(
        id=f"BattleCityDx-{_mapa}-v0",
        entry_point="src.environment.especialistas.env_diagnostico:EnvDiagnostico",
        max_episode_steps=5000,
        kwargs={"nombre_mapa": _mapa}
    )



    # Especialista Agresivo
register(
    id="BattleCityAgresivo-v0",
    entry_point="src.environment.especialistas.env_agresivo:EnvAgresivo",
    max_episode_steps=10000,
)

# Especialista Defensivo
register(
    id="BattleCityDefensivo-v0",
    entry_point="src.environment.especialistas.env_defensivo:EnvDefensivo",
    max_episode_steps=10000,
)

# Entorno PvP
register(
    id="BattleCityPvP-v0",
    entry_point="src.environment.especialistas.env_pvp:EnvPvP",
    max_episode_steps=15000,
)

# Entorno Enemigo
register(
    id="BattleCityEnemigo-v0",
    entry_point="src.environment.especialistas.env_enemigo:EnvEnemigo",
    max_episode_steps=10000,
)

# Entorno 1vs1 (Duelo Agresivo vs Agresivo)
register(
    id="BattleCity1vs1-v0",
    entry_point="src.environment.especialistas.env_1vs1:Env1vs1",
    max_episode_steps=5000,
)

# Entornos GPU independientes
register(
    id="BattleCityGPU-v0",
    entry_point="src.environment.battle_city_env:BattleCityEnv",
    max_episode_steps=10000,
    kwargs={"multimap": True, "umbral_precision": True, "obs_size": 48, "random_spawns": True}
)

register(
    id="BattleCityAgresivoGPU-v0",
    entry_point="src.environment.especialistas.env_agresivo:EnvAgresivo",
    max_episode_steps=10000,
    kwargs={"multimap": True, "umbral_precision": True, "esquivar_balas_agresivo": True, "obs_size": 48, "random_spawns": True}
)

register(
    id="BattleCityDefensivoGPU-v0",
    entry_point="src.environment.especialistas.env_defensivo:EnvDefensivo",
    max_episode_steps=10000,
    kwargs={"multimap": True, "umbral_precision": True, "obs_size": 48, "random_spawns": True}
)

register(
    id="BattleCityEnemigoGPU-v0",
    entry_point="src.environment.especialistas.env_enemigo:EnvEnemigo",
    max_episode_steps=10000,
    kwargs={"umbral_precision": True, "obs_size": 48, "random_spawns": True}
)

register(
    id="BattleCityPvPGPU-v0",
    entry_point="src.environment.especialistas.env_pvp:EnvPvP",
    max_episode_steps=15000,
    kwargs={"umbral_precision": True, "obs_size": 48, "random_spawns": True}
)