# DubForge

**Toolkit 100% parametrizado, *offline-first* e otimizado para baixo consumo de tokens para dublagem automatizada de vídeos — acompanhado de 9 Skills nativas para o Antigravity.**

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Offline-First](https://img.shields.io/badge/Mode-Offline--First-2EA043)
![Antigravity Skills](https://img.shields.io/badge/Antigravity-9%20Skills-7B61FF)
![Engines](https://img.shields.io/badge/Audio-Demucs%20%7C%20Whisper%20%7C%20Kokoro%20%7C%20Piper%20%7C%20Argos-F59E0B)

## Por que o DubForge?

Dublar um vídeo manualmente ou via agentes de IA costuma falhar em três pontos: scripts cheios de parâmetros fixos de um único filme, dependência constante de APIs externas e desperdício extremo de tokens (enviando áudio/vídeo inteiros ou reescrevendo JSONs gigantes).

O **DubForge** resolve esses três pontos com quatro pilares:

1. **100% parametrizado** — zero caminhos, idiomas, timestamps, personagens ou IDs fixos no código. Tudo vive em um arquivo `project.json` declarativo e em flags CLI com override.
2. **Máximo offline** — após baixar os caches uma única vez (`./dub_pipeline cache-models --all`), todo o fluxo roda **sem internet** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`): análise com Silero VAD, OCR de legendas queimadas com Tesseract, separação vocal com Demucs, transcrição/alinhamento com `faster-whisper`, tradução neural com Argos Translate, síntese de voz com Kokoro ONNX / Piper e auditoria final.
3. **Baixo consumo de tokens** — modos `--compact` (resumo JSON em 1 linha), edição de roteiro em **TSV enxuto** (`export-tsv` / `import-tsv`), cache em disco SHA-256 para falas já sintetizadas e regeneração cirúrgica (`--only-ids`, `--only-roles`).
4. **Skills nativas do Antigravity** — 9 skills prontas em `.agents/skills/` com descoberta automática ao abrir o repositório, permitindo que agentes operem cada etapa ou o pipeline inteiro com precisão e mínimo contexto.

---

## Arquitetura do Pipeline

```mermaid
flowchart LR
    A["Vídeo Original"] --> B["00_analyze_video.py\n(ffprobe + Silero VAD + OCR)"]
    B --> C["01_separate_vocals.py\n(Demucs htdemucs)"]
    C --> D["02_align_timestamps.py\n(faster-whisper + Praat tagging)"]
    D --> E["02b_translate_script.py\n(Argos Translate / TSV)"]
    E --> F["03_synthesize_voices.py\n(Kokoro / Piper / Edge + EQ + Cache)"]
    F --> G["04_mix_and_mux.py\n(Envelope + Ducking + Limiter + SRT + Remux)"]
    G --> H["05_verify.py\n(ffprobe + volumedetect + Whisper QC)"]
    H --> I["06_gdrive_sync.py\n(Opcional: Drive com backoff)"]
```

---

## Matriz Offline vs Online (Opcional)

| Etapa | Script | Ferramenta / Modelo | Modo Offline | Observações |
| :--- | :--- | :--- | :---: | :--- |
| Análise & VAD | `00_analyze_video.py` | `ffprobe`, `ffmpeg`, Silero VAD (`silero_vad_v6.onnx`) | **100% offline** | Asset embutido no `faster-whisper` (zero download). |
| Legendas embutidas / OCR | `00_analyze_video.py` | `ffmpeg` + `Pillow` + `tesseract-ocr` | **100% offline** | Opcional com `--ocr-subtitles`. |
| Separação vocal / M&E | `01_separate_vocals.py` | Demucs (`htdemucs`) + `soundfile` | **100% offline** | Roda apenas nas janelas de fala (ou `--full-track`). |
| Transcrição & alinhamento | `02_align_timestamps.py` | `faster-whisper` (`small`, `int8` CPU) | **100% offline** | Auto-detecta idioma (`auto`) e palavras. |
| Tagging acústico de falantes | `02_align_timestamps.py` | Praat (`parselmouth`) + FFT | **100% offline** | Sugere preset (`male_adult`, `radio_*`, etc.) e emoção. |
| Tradução neural | `02b_translate_script.py` | Argos Translate (`en->pt` / pivô `en`) | **100% offline** | Também exporta/importa TSV enxuto. |
| Síntese de voz (padrão) | `03_synthesize_voices.py` | **Kokoro ONNX v1.0 int8** (`pf_dora`, `pm_alex`, `pm_santa`) | **100% offline** | 54 vozes em cache local (~114 MB). |
| Síntese de voz (alternativa) | `03_synthesize_voices.py` | **Piper TTS** (`pt_BR-faber-medium`, `pt_BR-cadu-medium`) | **100% offline** | Ultraleve em CPU. |
| Síntese de voz (opcional) | `03_synthesize_voices.py` | `edge-tts` (`AntonioNeural`, `FranciscaNeural`) | Requer internet | Bloqueado automaticamente quando `--offline` está ativo. |
| Mixagem, SRT & remux | `04_mix_and_mux.py` | NumPy/SciPy + `ffmpeg -c:v copy` | **100% offline** | Remux sem re-encodar vídeo. |
| Verificação / QC | `05_verify.py` | `ffprobe`, `volumedetect`, `faster-whisper` | **100% offline** | Gera `verify_report.json` (`PASS`/`WARN`) + reel MP3. |
| Sincronia Google Drive | `06_gdrive_sync.py` | CLI `gdrive` com retry/backoff | Requer internet | Apenas para download/upload opcional. |

---

## Pré-requisitos e Instalação

### 1. Dependências de sistema (Ubuntu/Debian)

```bash
sudo apt-get update
sudo apt-get install -y \
  ffmpeg rubberband-cli sox libsndfile1 espeak-ng \
  tesseract-ocr tesseract-ocr-eng tesseract-ocr-por
```

### 2. Clonar o repositório e configurar o ambiente Python

```bash
git clone https://github.com/passella/dubforge.git
cd dubforge

python3 -m venv .venv
source .venv/bin/activate

# Quando não houver GPU, instale PyTorch CPU primeiro para evitar downloads de CUDA:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 3. Pré-cache único dos modelos offline

```bash
./dub_pipeline cache-models --all --argos-pairs en-pt
```

Por padrão, os modelos do Kokoro e Piper ficam em `~/.cache/dub_toolkit` (configurável via variável de ambiente `DUB_MODELS_DIR`), enquanto `htdemucs` e `faster-whisper` ficam no cache padrão `~/.cache/huggingface/hub`.

Para conferir presets e caches disponíveis a qualquer momento:

```bash
./dub_pipeline list-presets
```

---

## Quickstart (100% Offline)

### 1. Inicializar projeto e analisar o vídeo (VAD + áudio + legendas)

```bash
./dub_pipeline init \
  --video /caminho/para/video.mp4 \
  --workdir ./meu_projeto \
  --source-lang auto \
  --target-lang pt-BR \
  --engine kokoro \
  --offline \
  --ocr-subtitles \
  --compact
```

Isso cria `./meu_projeto/project.json` já preenchido com `dialogue_windows` detectadas pelo Silero VAD.

### 2. Executar o pipeline completo offline

```bash
./dub_pipeline run \
  --config ./meu_projeto/project.json \
  --steps separate,align,translate,synth,mix,verify \
  --offline \
  --compact
```

> **Dica:** adicione `--keep-original-audio` para gerar um MP4 com duas faixas de áudio (faixa principal dublada + faixa secundária original preservada).

### 3. Ajuste cirúrgico de uma fala ou personagem (sem refazer tudo)

```bash
# Regenera apenas as falas 12 e 45 (reaproveitando cache SHA-256 para o restante)
python 03_synthesize_voices.py \
  --config ./meu_projeto/project.json \
  --only-ids 12,45 \
  --offline --compact

# Ou apenas um personagem inteiro
python 03_synthesize_voices.py \
  --config ./meu_projeto/project.json \
  --only-roles speaker_1 \
  --offline --compact

# Re-mixa e verifica
./dub_pipeline run \
  --config ./meu_projeto/project.json \
  --steps mix,verify \
  --offline --compact
```

---

## Fluxo de Baixo Consumo de Tokens (TSV + Cache)

Ao revisar falas com um agente ou editor humano, evite reescrever `script.json` inteiro:

```bash
# 1. Exporta roteiro enxuto em TSV
python 02b_translate_script.py \
  --config ./meu_projeto/project.json \
  --mode export-tsv \
  --tsv ./meu_projeto/script.tsv \
  --compact

# 2. Edite apenas role, emotion ou a coluna text no TSV

# 3. Reimporta preservando hard_end, fade_out_s, max_db, preserve_spans e clip metadata
python 02b_translate_script.py \
  --config ./meu_projeto/project.json \
  --mode import-tsv \
  --tsv ./meu_projeto/script.tsv \
  --compact
```

O cache SHA-256 em `<workdir>/tts_cache/` evita resintetizar qualquer combinação idêntica de `(engine, voice, lang, text, rate, pitch, sample_rate)`.

---

## Presets de Voz, EQ Acústico e Boas Práticas

Os presets integrados em [`dub_config.py`](./dub_config.py) já incorporam lições práticas de naturalidade vocal:

- **Sem Praat PSOLA em vozes adultas** (`skip_praat: true` em `male_adult`, `female_adult`, `narrator`), evitando artefato robotizado em graves.
- **Sem *comb-filter delay* curto em falas de cena/cabine** — EQ `cabin` usa apenas filtros Butterworth limpos (`80 Hz` HP + `9500 Hz` LP).
- **Prioridade para velocidade nativa do TTS** (`prefer_native_speed: true`) antes de recorrer a `rubberband -t --formant`.
- **Pan estéreo normalizado com ganho unitário no centro** (`sqrt(2)`).

| Preset | Kokoro (offline) | Piper (offline) | Edge (online) | EQ | Faixa RMS (dBFS) | Ducking | Prefixo SRT |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `male_adult` | `pm_alex` | `pt_BR-faber-medium` | `pt-BR-AntonioNeural` | `cabin` (80–9500 Hz) | `[-22, -12]` | Sim | `""` |
| `female_adult` | `pf_dora` | `pt_BR-cadu-medium` | `pt-BR-FranciscaNeural` | `cabin` (80–9500 Hz) | `[-22, -12]` | Sim | `""` |
| `child_girl` | `pf_dora` | `pt_BR-cadu-medium` | `pt-BR-FranciscaNeural` | `cabin` (80–9500 Hz) | `[-22, -12]` | Sim | `""` |
| `teen_boy` | `pm_alex` | `pt_BR-cadu-medium` | `pt-BR-AntonioNeural` | `cabin` (80–9500 Hz) | `[-22, -12]` | Sim | `""` |
| `radio_male` | `pm_santa` | `pt_BR-faber-medium` | `pt-BR-AntonioNeural` | `bandpass_comp` (340–3500 Hz) | `[-28, -21]` | Não | `"[Rádio] "` |
| `radio_female` | `pf_dora` | `pt_BR-cadu-medium` | `pt-BR-FranciscaNeural` | `bandpass_comp` (340–3500 Hz) | `[-23, -17]` | Não | `"[Rádio] "` |
| `intercom_female` | `pf_dora` | `pt_BR-cadu-medium` | `pt-BR-FranciscaNeural` | `bandpass_delay` (280–5200 Hz) | `[-20, -15]` | Não | `"[Sistema] "` |
| `narrator` | `pm_alex` | `pt_BR-faber-medium` | `pt-BR-AntonioNeural` | `clean` (70–12000 Hz) | `[-20, -13]` | Sim | `""` |

### Campos declarativos por fala (`script.json`)

| Campo | Uso |
| :--- | :--- |
| `suppress_original` | `false` para preservar o áudio original durante a fala (padrão: `true`). |
| `hard_end` | Corte rígido de duração máxima permitida na síntese (em segundos). |
| `mask_hard_end` | Limite rígido da máscara de supressão vocal na mixagem (em segundos). |
| `fade_in_s` / `fade_out_s` | Duração de fade-in / fade-out suave aplicado ao clipe na mixagem. |
| `min_db` / `max_db` | Sobrescreve os limites de loudness RMS alvo apenas para aquela fala. |
| `gain_offset_db` | Ajuste fino relativo (ex.: `-2.5` ou `+1.5` dB). |
| `rate_hint` | Velocidade inicial sugerida (ex.: `"+10%"`, `"-5%"`). |

Para partir de um projeto pronto, copie [`configs/template_project.json`](./configs/template_project.json).

---

## Antigravity Skills Inclusas (`.agents/skills/`)

Ao clonar e abrir este repositório no Antigravity, todas as 9 skills abaixo são descobertas automaticamente via divulgação progressiva (`.agents/skills/<nome>/SKILL.md`), sem poluir a janela de contexto:

| Skill | Ferramenta | Finalidade |
| :--- | :--- | :--- |
| [`dub-pipeline`](./.agents/skills/dub-pipeline/SKILL.md) | `dub_pipeline.py` | Orquestração ponta a ponta (`cache-models`, `init`, `run`, `list-presets`). |
| [`dub-analyze`](./.agents/skills/dub-analyze/SKILL.md) | `00_analyze_video.py` | Inspeção `ffprobe`, extração WAV, Silero VAD, legendas embutidas e OCR Tesseract. |
| [`dub-separate`](./.agents/skills/dub-separate/SKILL.md) | `01_separate_vocals.py` | Separação vocal / M&E seletiva com Demucs offline. |
| [`dub-align`](./.agents/skills/dub-align/SKILL.md) | `02_align_timestamps.py` | Transcrição/alinhamento `faster-whisper` + tagging acústico de falante e emoção. |
| [`dub-translate`](./.agents/skills/dub-translate/SKILL.md) | `02b_translate_script.py` | Tradução offline Argos Translate (direta ou pivô `en`) e round-trip TSV enxuto. |
| [`dub-synthesize`](./.agents/skills/dub-synthesize/SKILL.md) | `03_synthesize_voices.py` | Síntese multi-engine (Kokoro, Piper, Edge), cache SHA-256, EQ e `--only-ids`. |
| [`dub-mix`](./.agents/skills/dub-mix/SKILL.md) | `04_mix_and_mux.py` | Envelope de supressão, ducking, pan estéreo, limiter, SRT e remux lossless. |
| [`dub-verify`](./.agents/skills/dub-verify/SKILL.md) | `05_verify.py` | QC offline (`ffprobe`, `volumedetect`, audit de slots, Whisper back-transcription, reel MP3). |
| [`dub-gdrive`](./.agents/skills/dub-gdrive/SKILL.md) | `06_gdrive_sync.py` | Download/upload/update no Google Drive com retry/backoff para rate limits HTTP 403. |

---

## Estrutura do Repositório

```text
.
├── .agents/skills/            # 9 Skills Antigravity prontas para compartilhamento
│   ├── dub-pipeline/SKILL.md
│   ├── dub-analyze/SKILL.md
│   ├── dub-separate/SKILL.md
│   ├── dub-align/SKILL.md
│   ├── dub-translate/SKILL.md
│   ├── dub-synthesize/SKILL.md
│   ├── dub-mix/SKILL.md
│   ├── dub-verify/SKILL.md
│   └── dub-gdrive/SKILL.md
├── configs/
│   └── template_project.json  # Template inicial 100% genérico e offline-first
├── dub_config.py              # Presets, schema, ambiente offline e utilitários
├── dub_pipeline               # Wrapper CLI executável (usa .venv automaticamente)
├── dub_pipeline.py            # Orquestrador unificado (CLI)
├── 00_analyze_video.py        # Análise, Silero VAD, legendas e OCR offline
├── 01_separate_vocals.py      # Separação vocal/M&E com Demucs
├── 02_align_timestamps.py     # Whisper word-level + tagging acústico
├── 02b_translate_script.py    # Argos Translate offline + TSV export/import
├── 03_synthesize_voices.py    # Kokoro/Piper/Edge + cache SHA-256 + Praat + EQ
├── 04_mix_and_mux.py          # Mixagem, ducking, limiter, SRT e remux MP4
├── 05_verify.py               # Verificação automatizada offline e highlight reel
├── 06_gdrive_sync.py          # Wrapper Google Drive com backoff exponencial
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Licença e Contribuições

Distribuído sob licença [MIT](./LICENSE) (verifique também as licenças dos modelos de terceiros baixados localmente no cache: Demucs, Whisper, Kokoro, Piper e Argos Translate).
Contribuições com novos presets de idioma, vozes locais e melhorias de EQ são bem-vindas via Pull Request.
