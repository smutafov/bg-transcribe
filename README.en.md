# Bulgarian Transcription and Summarization (fully local)

A web page and a command-line script that:

1. **turn a Bulgarian audio recording into text** with the model [`monydochev/bgmasr`](https://huggingface.co/monydochev/bgmasr);
2. **optionally summarize it** with the Bulgarian language model **BgGPT 3.0** (Gemma 3), run through [Ollama](https://ollama.com).

Everything runs on your own computer. After the initial installation no internet connection is needed, and your recordings never leave your machine.

## Contents

1. [What you need](#1-what-you-need)
2. [Folder structure](#2-folder-structure)
3. [Step-by-step installation](#3-step-by-step-installation)
4. [Running the app](#4-running-the-app)
5. [Using the web page](#5-using-the-web-page)
6. [Command line](#6-command-line)
7. [Choosing a BgGPT size](#7-choosing-a-bggpt-size)
8. [Troubleshooting](#8-troubleshooting)
9. [Licenses and privacy](#9-licenses-and-privacy)
10. [All commands in one place](#10-all-commands-in-one-place)

---

## 1. What you need

### Software

| What | Version | What for |
|---|---|---|
| Operating system | macOS | The instructions are written for macOS. |
| **Git** | any recent version | Downloads the project (`git clone`). On macOS it comes with the Xcode Command Line Tools. |
| **Python** | **3.12** (minimum 3.10) | bgmasr cannot be installed on Python 3.9 or older. macOS ships with 3.9, so you need to install a newer one. |
| **ffmpeg** (with `ffprobe`) | any recent version | Reads audio and video files (mp3, m4a, mp4 and others). |
| **Ollama** | latest | Runs the language model used for the summary. |
| Compiler | Xcode Command Line Tools | The `kenlm` package is usually compiled during installation. |
| Internet | only during installation | Downloading models and packages. |

### Hardware (approximate values)

The numbers are rough estimates and have not been measured on every configuration.

| Resource | Minimum | Recommended |
|---|---|---|
| Free disk space | about 12 GB | about 20 GB |
| RAM (or video memory) | 8 GB with the BgGPT 4B model | 16 GB or more with BgGPT 12B |
| GPU | not required | speeds up transcription; on Apple Silicon, Ollama uses the built-in GPU |

Where the space goes: bgmasr is about 3.2 GB (about 1.2 GB without the KenLM language model), a base encoder of about 1.5 GB is also downloaded on first run, and BgGPT 12B in 4-bit quantization is about 8 GB.

---

## 2. Folder structure

Everything lives in one folder, the project folder (created by `git clone` in step 3.1):

```
bg-transcribe/
├── bgmasr/            # the bgmasr model (downloaded in step 3.4)
├── venv/              # the virtual environment (created in step 3.2)
├── bg_agent.py        # command-line script and shared logic
├── bg_web.py          # the web page (Gradio)
├── start.command      # launcher for macOS (double-click)
└── README.md
```

---

## 3. Step-by-step installation

### 3.1 Download the project

```bash
git clone https://github.com/smutafov/bg-transcribe
cd bg-transcribe
```

From here on, run all commands in this folder.

### 3.2 Install Python 3.12 and create a virtual environment

**macOS** (with [Homebrew](https://brew.sh)):

```bash
brew install python@3.12
python3.12 --version
```

Create and activate the virtual environment in the project folder:

```bash
python3.12 -m venv venv
source venv/bin/activate
python --version        # should show Python 3.12.x
pip install --upgrade pip
```

> Every time you open a new terminal for manual work, you need to run `source venv/bin/activate`. The `start.command` file does this for you.

If `python --version` shows 3.9 or another old version, the environment was created with the wrong Python. Delete it (`deactivate; rm -rf venv`) and create it again with `python3.12`.

### 3.3 Install ffmpeg

```bash
brew install ffmpeg
```

Check:

```bash
ffmpeg -version | head -1
ffprobe -version | head -1
```

**A note on `soxr`:** bgmasr requires the `soxr` resampler from ffmpeg. Some builds (including the Homebrew version on some machines) do not have it, and then you get the error `Requested resampling engine is unavailable`. The scripts `bg_agent.py` and `bg_web.py` detect this on their own and switch to the standard resampler, so you don't need to do anything. If you also want to use the `bgmasr` command itself, see [troubleshooting](#8-troubleshooting).

### 3.4 Download and install bgmasr

Run the commands from the project folder, with the virtual environment activated:

```bash
pip install huggingface_hub
hf download monydochev/bgmasr --local-dir bgmasr
pip install "./bgmasr[speakers,lm]"
pip install --no-deps pyctcdecode==0.5.0
```

- `[speakers]` adds splitting by speaker (up to 4).
- `[lm]` adds the KenLM language model, which reduces spelling errors.
- The last command uses `--no-deps` on purpose; otherwise the `numpy` version breaks.
- The quotes around `"./bgmasr[speakers,lm]"` matter in `zsh` (the macOS terminal).
- If the installation fails at `kenlm`, on macOS run `xcode-select --install` and repeat the command.

The first time the model runs, it downloads an additional ~1.5 GB (a base encoder). If the download is refused, log in with `hf auth login` and try again.

A quick test to make sure bgmasr works:

```bash
bgmasr --model ./bgmasr recording.mp3
```

### 3.5 Install Ollama

Download the installer from [ollama.com/download](https://ollama.com/download) or:

```bash
brew install ollama           # macOS (optional)
```

Check:

```bash
ollama --version
```

Ollama must be running in the background. The macOS app starts the server by itself. If you only use the command line, run this in a separate terminal:

```bash
ollama serve
```

(`start.command` starts Ollama automatically if it isn't running.)

### 3.6 Download BgGPT

BgGPT 3.0 is INSAIT's Bulgarian language model, based on Gemma 3, available in sizes 4B, 12B and 27B. The recommended size to start with is 12B:

```bash
ollama pull hf.co/INSAIT-Institute/BgGPT-Gemma-3-12B-IT-GGUF:Q4_K_M
```

A quick test (the prompt is in Bulgarian and means "Briefly explain what transcription is."):

```bash
ollama run hf.co/INSAIT-Institute/BgGPT-Gemma-3-12B-IT-GGUF:Q4_K_M "Обясни накратко какво е транскрипция."
```

(You leave the chat with `/bye`.) If the `Q4_K_M` tag doesn't exist for the size you chose, check the available quantizations on the page of the corresponding GGUF repository on Hugging Face. For other sizes, see [section 7](#7-choosing-a-bggpt-size).

### 3.7 Install Gradio

```bash
pip install gradio
```

---

## 4. Running the app

### The web page

**With a double click (macOS):** open `start.command`. The first time, make the file executable:

```bash
chmod +x start.command
```

**From the terminal:**

```bash
cd /path/to/bg-transcribe     # the project folder
source venv/bin/activate
python bg_web.py
```

The page opens in your browser at `http://127.0.0.1:7860`. It listens only on your own computer.

If the virtual environment is somewhere else, start with `VENV=/path/to/venv ./start.command`. If port 7860 is taken, set another one: `GRADIO_SERVER_PORT=7861 python bg_web.py`.

### Stopping

Press `Ctrl+C` in the terminal where the page is running.

---

## 5. Using the web page

The interface is in Bulgarian. Below, each label is given in English with the original Bulgarian text in parentheses.

1. Upload an audio file or record from the microphone.
2. Choose the options:
   - **Split by speakers** (*"Раздели по говорители"*): useful for interviews and meetings. Shows turns in the form `Говорител 1: ...` (that is, "Speaker 1: ...").
   - **KenLM language model** (*"Езиков модел KenLM"*): more accurate spelling, slower, and with a longer loading time.
   - **Also save subtitles (.srt)** (*"Запиши и субтитри (.srt)"*).
   - **Create a summary** (*"Направи обобщение"*) and the style: key points or short (3-5 sentences).
3. Press **Start** (*"Старт"*). The transcription appears first, the summary comes after it.
4. Download the results (`.txt`, `.srt`, `_summary.md`) from the "Download files" field (*"Свали файловете"*).

The first run is slower because the model is being loaded. After that it stays in memory for as long as the page is running.

Under "Advanced" (*"Разширени"*) you can change the Ollama model and the context size.

**Long recordings:** text longer than about 12,000 characters (about 2,000 words) is summarized in parts, and then the partial summaries are combined. This way no text is lost because of Ollama's limited context.

---

## 6. Command line

You can do the same without the web page:

```bash
cd /path/to/bg-transcribe     # the project folder
source venv/bin/activate

python bg_agent.py recording.mp3                              # transcription only
python bg_agent.py recording.mp3 --speakers --srt             # with speakers and subtitles
python bg_agent.py recording.mp3 --speakers --lm --summary    # best quality + summary
python bg_agent.py recording.mp3 --summary --style short      # short summary
```

The results are saved next to the audio file: `recording.txt`, `recording.srt`, `recording_summary.md`.

| Option | What it does |
|---|---|
| `--model FOLDER` | folder with bgmasr (default `./bgmasr`) |
| `--speakers` | splits by speaker |
| `--lm` | turns on the KenLM language model |
| `--srt` | also saves subtitles |
| `--summary` | creates a summary via Ollama |
| `--style bullets\|short` | key points or a short summary |
| `--llm NAME` | a different model in Ollama |
| `--num-ctx N` | context of the language model in tokens (default 8192) |

---

## 7. Choosing a BgGPT size

The memory figures are rough estimates for 4-bit quantization.

| Model | Memory | When |
|---|---|---|
| BgGPT-Gemma-3-4B | about 3 GB | a weaker computer |
| **BgGPT-Gemma-3-12B** | about 8 GB | a good balance, **recommended** |
| BgGPT-Gemma-3-27B | about 17 GB | best quality, powerful computer |

Switching the size:

```bash
ollama pull hf.co/INSAIT-Institute/BgGPT-Gemma-3-4B-IT-GGUF:Q4_K_M
python bg_agent.py recording.mp3 --summary --llm hf.co/INSAIT-Institute/BgGPT-Gemma-3-4B-IT-GGUF:Q4_K_M
```

In the web page, change the name under "Advanced → Ollama model" (*"Разширени → Модел в Ollama"*).

---

## 8. Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `Package 'bgmasr' requires a different Python: 3.9.6 not in '>=3.10'` | The virtual environment uses an old Python. Delete it and create it again with `python3.12 -m venv venv` (step 3.2), then repeat step 3.4. |
| `cannot read audio from ...` together with `Requested resampling engine is unavailable` | ffmpeg has no `soxr`. `bg_agent.py` and `bg_web.py` work around it on their own. For the `bgmasr` command itself, see below. |
| Error while installing `kenlm` | A compiler is missing. Run `xcode-select --install`. |
| `⚠️ Не мога да се свържа с Ollama` ("Cannot connect to Ollama") | Ollama isn't running. Start the app or run `ollama serve`. |
| `⚠️ Ollama не намери модела ... (HTTP 404)` ("Ollama could not find the model ...") | The model isn't downloaded or the name is different. Run `ollama pull` with the exact name (check with `ollama list`). |
| Very slow, or the computer bogs down | The model is too big for your memory. Use BgGPT 4B. Close other heavy programs. |
| The summary looks cut off or incomplete | Increase `--num-ctx` (or the slider under "Advanced"). A larger context needs more memory. |
| Port 7860 is taken | `GRADIO_SERVER_PORT=7861 python bg_web.py` |
| `start.command` won't start | `chmod +x start.command`. The first time you open it, macOS may ask for confirmation in "Privacy & Security". |
| There are errors in names and terms in the text | Turn on the "KenLM language model" option and check rare words manually. The summary is only as good as the transcription. |

### Fix for the `bgmasr` command when soxr is missing

This is only needed if you want to use `bgmasr --model ./bgmasr file.mp3` directly. First look at the line in the package:

```bash
grep -n "RESAMPLE" venv/lib/python3.12/site-packages/bgmasr/audio.py
```

If it is `RESAMPLE = "aresample=resampler=soxr:precision=28"`, change it:

```bash
sed -i '' 's/^RESAMPLE = .*/RESAMPLE = "aresample"/' venv/lib/python3.12/site-packages/bgmasr/audio.py
```

The change is lost when bgmasr is reinstalled. As an alternative, install ffmpeg with `libsoxr`, for example through the `homebrew-ffmpeg/ffmpeg` tap (`brew options homebrew-ffmpeg/ffmpeg/ffmpeg` shows the options).

---

## 9. Licenses and privacy

- **Privacy:** transcription and summarization run locally. The page listens only on `127.0.0.1`, and Gradio's telemetry is turned off. The internet is used only for downloading models and packages.
- **bgmasr:** read the terms on the [model page](https://huggingface.co/monydochev/bgmasr).
- **BgGPT 3.0:** it is based on Gemma 3 and is provided under the Gemma terms of use. Read them if you plan to use it commercially.
- Summaries are generated by a language model and may contain inaccuracies. Check important facts, names and numbers against the original text.

---

## 10. All commands in one place

For macOS, from scratch:

```bash
# 1. The project and virtual environment
git clone https://github.com/smutafov/bg-transcribe
cd bg-transcribe
brew install python@3.12 ffmpeg
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip

# 2. bgmasr
pip install huggingface_hub
hf download monydochev/bgmasr --local-dir bgmasr
pip install "./bgmasr[speakers,lm]"
pip install --no-deps pyctcdecode==0.5.0

# 3. Ollama and BgGPT
brew install ollama            # or the installer from ollama.com
ollama pull hf.co/INSAIT-Institute/BgGPT-Gemma-3-12B-IT-GGUF:Q4_K_M

# 4. Web interface
pip install gradio

# 5. Start (the files are already in the folder from the clone):
chmod +x start.command
./start.command                # or: python bg_web.py
```
