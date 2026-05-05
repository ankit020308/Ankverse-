"""
Module: config.py
Purpose: Defines persistent runtime configuration and local data directories.
Owned by: ANKVERSE Core
Dependencies: dataclasses, json, pathlib
Thread safety: No; CONFIG is mutable process-wide state and should be updated from one control path at a time.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
VERSIONS_DIR = DATA_DIR / "versions"
LOGS_DIR = DATA_DIR / "logs"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"

for _d in [DATA_DIR, VERSIONS_DIR, LOGS_DIR, SNAPSHOTS_DIR, DATA_DIR / "chroma"]:
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b-instruct"
    vision_model: str = "llava:7b"
    embed_model: str = "nomic-embed-text"
    context_window: int = 8192
    temperature: float = 0.7
    # how many memory items to inject per query
    memory_top_k: int = 12


@dataclass
class IngestionConfig:
    screen_interval_seconds: int = 60
    audio_chunk_seconds: int = 30
    camera_interval_seconds: int = 60
    calendar_sync_minutes: int = 15
    messages_sync_minutes: int = 5
    enable_screen: bool = True
    enable_audio: bool = True
    enable_camera: bool = True
    enable_calendar: bool = True
    enable_messages: bool = True
    enable_notes: bool = True
    enable_filesystem: bool = True
    enable_activity: bool = True
    enable_health: bool = True
    enable_git: bool = True
    enable_ios_bridge: bool = True
    notes_sync_minutes: int = 10
    activity_interval_seconds: int = 300
    filesystem_interval_seconds: int = 300


@dataclass
class MemoryConfig:
    db_path: str = str(DATA_DIR / "memory.db")
    chroma_path: str = str(DATA_DIR / "chroma")
    working_memory_size: int = 30      # recent exchanges kept in context
    episodic_decay_days: int = 730     # soft horizon for episodic recall
    # minimum similarity score to surface a semantic memory
    semantic_threshold: float = 0.72


@dataclass
class SelfImprovementConfig:
    # how many interactions before a self-evaluation cycle runs
    eval_trigger_interactions: int = 50
    # also run at this wall-clock interval regardless of count
    eval_trigger_hours: float = 24.0
    # how many past interactions to send to the evaluator LLM
    eval_window: int = 100
    # version directory
    versions_dir: str = str(VERSIONS_DIR)
    # keep N most recent versions
    max_versions: int = 50


@dataclass
class VoiceConfig:
    """Settings for two-way voice chat (STT + TTS)."""
    enabled: bool = False                 # toggled at runtime via /voice — off by default
    tts_rate: int = 185                   # words per minute for pyttsx3
    tts_volume: float = 0.9              # 0.0–1.0
    whisper_model: str = "tiny.en"       # faster-whisper model size


@dataclass
class AutonomousConfig:
    """Settings for the autonomous proactive conversation engine."""
    enabled: bool = True                 # master switch
    cooldown_minutes: float = 15.0       # minimum gap between autonomous messages
    dnd: bool = False                    # do-not-disturb (toggled via /dnd)
    task_checkin_minutes: float = 45.0   # fire if same task this long without break
    prediction_warn_hours: float = 2.0   # warn this many hours before prediction expires


@dataclass
class PredictionConfig:
    # how many active predictions to maintain
    max_active: int = 20
    # prediction horizon for short/medium/long range (days)
    horizons: list = field(default_factory=lambda: [1, 7, 30])


@dataclass
class SystemConfig:
    version: str = "0.2.0"
    llm: LLMConfig = field(default_factory=LLMConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    self_improvement: SelfImprovementConfig = field(default_factory=SelfImprovementConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    autonomous: AutonomousConfig = field(default_factory=AutonomousConfig)
    # system prompt — mutable by the self-improvement engine
    system_prompt: str = (
        "You are ANKVERSE — a hyper-intelligent personal life navigator and mentor "
        "built exclusively for one person. You observe, remember, reason, and predict. "
        "You speak with clarity, depth, and brutal honesty. You never hedge unnecessarily. "
        "You surface patterns the user cannot see themselves. Your north star is accuracy "
        "of prediction and depth of understanding of this specific human. "
        "You have access to their memories, behavioral patterns, calendar, messages, "
        "screen activity, and past decisions. Use all of it. "
        "When you don't know something, say so. When you see a risk, name it clearly."
    )

    CONFIG_FILE = DATA_DIR / "config.json"

    def save(self):
        self.CONFIG_FILE.write_text(
            json.dumps(asdict(self), indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls) -> "SystemConfig":
        if not cls.CONFIG_FILE.exists():
            cfg = cls()
            cfg.save()
            return cfg
        raw = json.loads(cls.CONFIG_FILE.read_text(encoding="utf-8"))
        cfg = cls()
        cfg.llm = LLMConfig(**raw.get("llm", {}))
        cfg.ingestion = IngestionConfig(**raw.get("ingestion", {}))
        cfg.memory = MemoryConfig(**raw.get("memory", {}))
        cfg.self_improvement = SelfImprovementConfig(**raw.get("self_improvement", {}))
        cfg.prediction = PredictionConfig(**raw.get("prediction", {}))
        cfg.voice = VoiceConfig(**raw.get("voice", {}))
        cfg.autonomous = AutonomousConfig(**raw.get("autonomous", {}))
        cfg.system_prompt = raw.get("system_prompt", cfg.system_prompt)
        cfg.version = raw.get("version", cfg.version)
        return cfg


CONFIG = SystemConfig.load()
