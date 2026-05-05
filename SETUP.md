# ANKVERSE v0.3.0 — Setup Guide

## One-time install

```bash
cd /path/to/ANKVERSE
pip install -r requirements.txt
```

---

## Ollama (local LLM runtime)

```bash
brew install ollama
brew services start ollama

ollama pull qwen2.5:3b-instruct   # reasoning
ollama pull llava:7b               # camera vision
ollama pull nomic-embed-text       # embeddings
```

---

## System permissions (macOS)

Open **System Settings → Privacy & Security** and grant all four:

| Permission | Why |
|---|---|
| **Screen Recording** | OCR of active screen |
| **Camera** | Emotion / attention analysis |
| **Microphone** | Always-on voice input (VAD) |
| **Full Disk Access** | Apple Messages + Notes databases |

> Restart your terminal after granting Screen Recording.

---

## Tesseract (screen OCR)

```bash
brew install tesseract
```

---

## Launch

```bash
python main.py
```

On launch:
1. Boot checklist runs in terminal (Ollama, models, permissions)
2. Menu-bar tray icon appears (green pulsing dot)
3. HUD slides in from bottom-right
4. TTS says **"ANKVERSE online. Observing."**
5. All background threads start silently

You do not need to type anything after this. ANKVERSE will speak when it has something worth saying.

---

## Modes

| Flag | Behaviour |
|---|---|
| *(none)* | Default: Qt tray + HUD + always-on voice |
| `--cli` | Legacy terminal REPL (keyboard input) |
| `--daemon` | Headless, no UI, voice only |
| `--debug` | Verbose logging to `data/logs/ankverse.log` |

---

## Voice interaction

- **Speaking to ANKVERSE**: just talk — the always-on VAD picks up your voice automatically
- **Wake word**: say *"Hey Verse"* or *"Hey ANKVERSE"* to start a session at any time
- **After ANKVERSE speaks**: a 10-second reply window opens automatically; up to 5 exchanges per conversation
- **Mute mic**: click the 🎤 button in the HUD or use the tray menu → *Mute Mic*

TTS uses macOS `say` (built-in, zero config). `pyttsx3` is a fallback for non-macOS.

---

## HUD controls

| Element | Action |
|---|---|
| Tray icon click | Show / hide HUD |
| Tray right-click | Full menu (DND, mute, quit) |
| HUD 🎤 Mute | Toggle mic on/off |
| HUD 🔕 DND | Silence autonomous messages |

---

## Health data (optional)

1. iPhone → Health app → profile photo → **Export All Health Data**
2. Unzip, copy `export.xml` into `ANKVERSE/data/`

---

## Apple Health / iOS bridge

Skip for laptop-only use. The sources degrade gracefully when their data files are absent.

---

## Training ANKVERSE

The system trains itself. Your only job:

1. **Let it observe** for 30+ minutes before talking to it
2. **Resolve predictions** when they expire — say *"Hey Verse, that prediction about X came true"* or use `/resolve <id> y/n` in `--cli` mode
3. **Talk to it** — every voice exchange is stored and improves context quality
4. The self-improvement cycle runs automatically every 50 interactions or 24 hours
