"""
AudioSource — stub. Microphone is owned by VoiceChat's always-on VAD loop.
All ambient speech is ingested via interface/voice.py → brain.ingest().
This source returns no episodes to avoid fighting VoiceChat for the device.
"""
from ingestion.pipeline import BaseSource
from memory.schema import Episode


class AudioSource(BaseSource):
    name = "audio"

    def collect(self) -> list[Episode]:
        return []
