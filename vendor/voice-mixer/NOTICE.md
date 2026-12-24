# Third-Party Notices (`vendor/voice-mixer`)

This directory contains a minimal headless core subset of the collaborator's
`voice-mixer` library (`backend="melo"` only, no FastAPI/Gradio/Qwen3-TTS/static
web UI), invoked directly **in-process** by OpenVTS-Live's unified single-Python
low-tier TTS engine (`OpenVoiceMixerTTSEngine`).

## Upstream Components & Commits

1. **`hromi/voice-mixer`** (`voicelab/` only)
   - Commit: `44b40e34ebdd56f9dfc5f70d5e4eadf604fb1ee5`
   - Local modifications:
     - Kept only the headless core modules (`__init__`, `audio`, `chorus`, `config`, `embeddings`, `engine`, `mixspec`, `postprocess`, `storage`).
     - Removed `voicelab/cli.py`, FastAPI/Gradio servers, and static web UI. Unused upstream helper class `_QwenWorkerProcess` remains in `voicelab/engine.py` but is never instantiated or invoked by OpenVTS-Live.
     - Includes the collaborator's 5-stage `voicelab/postprocess.py` integration in `voicelab/engine.py`.

2. **`myshell-ai/OpenVoice`** (downloaded at runtime by `scripts/bootstrap_voicelab.ps1`, NOT bundled here)
   - Commit: `74a1d147b17a8c3092dd5430504bd83ef6c7eb23`
   - Code license: **MIT License**
   - **OpenVoice V2 Model Weights (`myshell-ai/OpenVoiceV2`)**:
     - Downloaded at runtime into `<data_dir>/tts_runtime/checkpoints/`.
     - **License notice**: OpenVoice V2 pretrained weights may carry **non-commercial** / upstream model-card restrictions. Verify the upstream `myshell-ai/OpenVoice` and `myshell-ai/OpenVoiceV2` model card terms before any commercial use or redistribution. Do NOT redistribute downloaded weights inside OpenVTS-Live Git commits or release archives.

3. **`myshell-ai/MeloTTS`** (downloaded at runtime by `scripts/bootstrap_voicelab.ps1`, NOT bundled here)
   - Commit: `209145371cff8fc3bd60d7be902ea69cbdb7965a`
   - Code license: **MIT License**
   - Models (`MeloTTS` checkpoints, BERT tokenizers, `unidic`, `nltk_data`, `WavMark`) are downloaded at runtime into `<data_dir>/tts_runtime/`.

## Ethical Voice Design

- No neural model weights, HF/NLTK caches, `.venv`, or voice recordings are bundled in this repository.
- Only use voice recordings you own or have explicit permission to use.
