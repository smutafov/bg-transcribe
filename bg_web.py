#!/usr/bin/env python3
"""
Локален уеб интерфейс: български аудио -> текст (bgmasr) -> обобщение (BgGPT през Ollama).
Всичко върви на твоя компютър. Стартиране:  python bg_web.py
"""
import gc
import os
import tempfile
import urllib.error
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # без телеметрия

import gradio as gr

import bg_agent as core

BASE = Path(__file__).resolve().parent
MODEL_DIR = str(BASE / "bgmasr")
_asr_cache = {}  # моделът се зарежда веднъж и се пази между заявките


def get_asr(lm: bool):
    if lm not in _asr_cache:
        from bgmasr import BgASR

        _asr_cache.clear()
        gc.collect()
        _asr_cache[lm] = BgASR.from_pretrained(MODEL_DIR, lm=lm)
    return _asr_cache[lm]


def run(audio, speakers, lm, want_srt, want_summary, style, llm, num_ctx,
        progress=gr.Progress()):
    if not audio:
        raise gr.Error("Качи или запиши аудио.")

    core.ensure_resampler()
    progress(0.05, desc="Зареждам bgmasr (първият път отнема малко) ...")
    asr = get_asr(lm)
    progress(0.2, desc="Транскрибирам ...")
    result = asr.transcribe(audio, speakers=speakers, lm=lm)
    text = core.format_text(result, speakers)

    out = Path(tempfile.mkdtemp(prefix="bgagent_"))
    stem = Path(audio).stem
    files = []
    (out / f"{stem}.txt").write_text(text, encoding="utf-8")
    files.append(str(out / f"{stem}.txt"))
    if want_srt:
        (out / f"{stem}.srt").write_text(asr.srt(result["words"]), encoding="utf-8")
        files.append(str(out / f"{stem}.srt"))

    # Транскрипцията се показва веднага, обобщението идва после
    yield text, "", files

    if not want_summary:
        return

    progress(0.6, desc="Обобщавам с BgGPT ...")
    try:
        summary = core.summarize(
            text, style, llm, int(num_ctx),
            log=lambda m: progress(0.7, desc=m),
        )
    except urllib.error.HTTPError as e:
        summary = (
            f"⚠️ Ollama не намери модела `{llm}` (HTTP {e.code}). "
            f"Свали го с:\n\n`ollama pull {llm}`"
        )
    except urllib.error.URLError:
        summary = (
            "⚠️ Не мога да се свържа с Ollama. Стартирай приложението Ollama "
            "(или `ollama serve`) и опитай пак."
        )
    else:
        (out / f"{stem}_summary.md").write_text(summary, encoding="utf-8")
        files.append(str(out / f"{stem}_summary.md"))
    yield text, summary, files


with gr.Blocks(title="Български транскрипция и обобщение", analytics_enabled=False) as demo:
    gr.Markdown(
        "# 🎙️ Транскрипция и обобщение на български\n"
        "bgmasr превръща речта в текст, BgGPT прави обобщението. "
        "Всичко се изпълнява локално на този компютър."
    )
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(
                sources=["upload", "microphone"], type="filepath", label="Аудио запис"
            )
            speakers = gr.Checkbox(False, label="Раздели по говорители")
            lm = gr.Checkbox(False, label="Езиков модел KenLM (по-точен правопис, по-бавно)")
            want_srt = gr.Checkbox(False, label="Запиши и субтитри (.srt)")
            want_summary = gr.Checkbox(True, label="Направи обобщение")
            style = gr.Radio(
                [("Кратко (3-5 изречения)", "short"), ("Ключови точки", "bullets"), ("Експерт в анализа", "master")],
                value="bullets", label="Стил на обобщението",
            )
            with gr.Accordion("Разширени", open=False):
                llm = gr.Textbox(core.DEFAULT_LLM, label="Модел в Ollama")
                num_ctx = gr.Slider(2048, 32768, value=8192, step=1024,
                                    label="Контекст на LLM (токени)")
            go = gr.Button("Старт", variant="primary")
        with gr.Column():
            transcript = gr.Textbox(label="Транскрипция", lines=14)
            summary = gr.Markdown(label="Обобщение")
            files = gr.File(label="Свали файловете", file_count="multiple")

    go.click(
        run,
        [audio, speakers, lm, want_srt, want_summary, style, llm, num_ctx],
        [transcript, summary, files],
    )

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True)
