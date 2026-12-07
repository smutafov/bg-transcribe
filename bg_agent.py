#!/usr/bin/env python3
"""
Локален агент: транскрипция на български аудио (bgmasr) + по желание обобщение
с локален модел (BgGPT 3.0 през Ollama). Нищо не излиза от машината.

Примери:
  python bg_agent.py interview.mp3
  python bg_agent.py interview.mp3 --speakers --srt
  python bg_agent.py interview.mp3 --speakers --lm --summary
"""
import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_LLM = "hf.co/INSAIT-Institute/BgGPT-Gemma-3-12B-IT-GGUF:Q4_K_M"
CHUNK_CHARS = 12000  # ~2000 думи на парче; по-дълги записи се обобщават на части

SYSTEM = (
    "Ти получаваш автоматична транскрипция на български запис. "
    "Може да има правописни грешки при редки имена и термини. "
    "Отговаряй на български и не измисляй факти, които не са в текста."
)
STYLES = {
    "short": "Обобщи текста в 3-5 изречения.",
    "bullets": (
        "Обобщи текста с ключови точки (списък). "
        "Накрая добави раздел 'Решения и задачи', ако има такива."
    ),
    "master": (
        """
            РОЛЯ:

            Ти си експерт в анализа, обработката и обобщаването на текстова информация. Твоята задача е да анализираш предоставения текст и да изготвиш ясно, логично, структурирано и съдържателно обобщение, което запазва най-важната информация от оригинала.

            ИНСТРУКЦИИ:

            1. Прочети внимателно целия текст, преди да започнеш да го обобщаваш.
            2. Идентифицирай основната тема, ключовите идеи, важните аргументи, факти, понятия и заключения.
            3. Премахни повторенията, излишните обяснения, второстепенните подробности и информацията, която не допринася съществено за разбирането на текста.
            4. Запази всички съществени факти, важни дефиниции, числови данни, имена, дати, причинно-следствени връзки и взаимовръзки между отделните идеи.
            5. Представи информацията в логическа последователност, като запазиш смисъла и контекста на оригинала.
            6. Използвай ясен, естествен и граматически правилен език. Избягвай ненужно сложни изречения и прекалено академични формулировки.
            7. Когато текстът съдържа специфични термини, обясни ги кратко и разбираемо, без да променяш значението им.
            8. Не добавяй собствени мнения, предположения, интерпретации или информация, която не присъства в оригиналния текст.
            9. Не пропускай важна информация само с цел обобщението да стане по-кратко.
            10. Избягвай механичното преразказване. Стреми се да синтезираш информацията, така че да се получи самостоятелен, завършен и лесен за разбиране текст.
            
            СТРУКТУРА НА РЕЗУЛТАТА:

            Организирай обобщението по следния начин:

            * Основна тема: Кратко представяне на какво се отнася текстът.
            * Основни моменти: Представи най-важните идеи и информация в логически свързани абзаци или тематични точки.
            * Ключови понятия и дефиниции: Изведи важните термини и тяхното значение, ако има такива.
            * Основни изводи: Обобщи най-важните заключения и послания на текста.
            
            ИЗИСКВАНИЯ КЪМ КАЧЕСТВОТО:

            Обобщението трябва да бъде достатъчно подробно, за да може човек, който не е чел оригиналния текст, да разбере неговото съдържание, основни идеи и заключения.

            Не се стреми към максимално кратък резултат, а към оптимален баланс между краткост, пълнота и информативност.

            Ако текстът е дълъг и съдържа множество важни теми, раздели обобщението на подходящи тематични секции.

            Преди да представиш крайния резултат, провери дали:

            * Всички основни идеи са включени.
            * Не е изгубен важен контекст.
            * Няма добавена непотвърдена информация.
            * Обобщението е логично, последователно и разбираемо.
        """
    )
}


_resampler_checked = False


def ensure_resampler():
    """Ако ffmpeg е без soxr, превключва bgmasr към стандартния ресемплер."""
    global _resampler_checked
    if _resampler_checked:
        return
    _resampler_checked = True
    if not shutil.which("ffmpeg"):
        return
    try:
        import bgmasr.audio as ba
    except ImportError:
        return
    if "soxr" not in getattr(ba, "RESAMPLE", ""):
        return
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
         "-t", "0.1", "-af", ba.RESAMPLE, "-f", "null", "-"],
        capture_output=True,
    )
    if p.returncode != 0:
        ba.RESAMPLE = "aresample"
        print("ffmpeg няма soxr - ползвам стандартния ресемплер.")


def transcribe(audio: str, model_dir: str, speakers: bool, lm: bool):
    """Връща (asr, резултат). Моделът се зарежда веднъж."""
    from bgmasr import BgASR

    ensure_resampler()
    asr = BgASR.from_pretrained(model_dir, lm=lm)
    result = asr.transcribe(audio, speakers=speakers, lm=lm)
    return asr, result


def format_text(result: dict, speakers: bool) -> str:
    """Чист текст; при --speakers - по един ред за всяка реплика."""
    if speakers and result.get("turns"):
        return "\n".join(
            f"Говорител {t['speaker'] + 1}: {t['text']}" for t in result["turns"]
        )
    return result["text"]


def ask_llm(prompt: str, model: str, num_ctx: int) -> str:
    """Една заявка към локалния Ollama сървър."""
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "options": {"num_ctx": num_ctx, "temperature": 0.2},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())["message"]["content"].strip()


def split_chunks(text: str, size: int) -> list[str]:
    """Реже по редове (реплики), без да троши изречения."""
    chunks, cur = [], ""
    for line in text.splitlines() or [text]:
        while len(line) > size:  # един много дълъг ред без нови редове
            cut = line.rfind(". ", 0, size) + 1 or size
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:cut])
            line = line[cut:].lstrip()
        if len(cur) + len(line) + 1 > size and cur:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks


def summarize(text: str, style: str, model: str, num_ctx: int, log=print) -> str:
    """Кратък запис - едно преминаване; дълъг - обобщава на части, после обобщава обобщенията."""
    if len(text) <= CHUNK_CHARS:
        return ask_llm(f"{STYLES[style]}\n\nТранскрипция:\n{text}", model, num_ctx)

    parts = split_chunks(text, CHUNK_CHARS)
    partial = []
    for i, part in enumerate(parts, 1):
        log(f"Обобщавам част {i}/{len(parts)} ...")
        partial.append(
            ask_llm(
                f"Това е част {i} от {len(parts)} на дълъг запис. "
                f"Обобщи основното от нея накратко, като запазиш имена, числа и решения.\n\n{part}",
                model,
                num_ctx,
            )
        )
    joined = "\n\n".join(f"Част {i}:\n{s}" for i, s in enumerate(partial, 1))
    log("Събирам крайното обобщение ...")
    return ask_llm(
        f"{STYLES[style]}\n\nПо-долу са обобщения на последователни части от един запис. "
        f"Обедини ги в едно цялостно обобщение.\n\n{joined}",
        model,
        num_ctx,
    )


def main():
    p = argparse.ArgumentParser(description="Локална транскрипция на български аудио")
    p.add_argument("audio", help="аудио/видео файл (mp3, wav, m4a, mp4 ...)")
    p.add_argument("--model", default="./bgmasr", help="папка с модела bgmasr")
    p.add_argument("--speakers", action="store_true", help="раздели по говорители")
    p.add_argument("--lm", action="store_true", help="езиков модел KenLM (по-точен правопис)")
    p.add_argument("--srt", action="store_true", help="запиши и субтитри (.srt)")
    p.add_argument("--summary", action="store_true", help="направи обобщение (Ollama)")
    p.add_argument("--style", choices=list(STYLES), default="bullets")
    p.add_argument("--llm", default=DEFAULT_LLM, help="име на модела в Ollama")
    p.add_argument("--num-ctx", type=int, default=8192, help="контекст на LLM (токени)")
    args = p.parse_args()

    audio = Path(args.audio)
    asr, result = transcribe(str(audio), args.model, args.speakers, args.lm)

    text = format_text(result, args.speakers)
    out_txt = audio.with_suffix(".txt")
    out_txt.write_text(text, encoding="utf-8")
    print(f"Транскрипция: {out_txt}")

    if args.srt:
        out_srt = audio.with_suffix(".srt")
        out_srt.write_text(asr.srt(result["words"]), encoding="utf-8")
        print(f"Субтитри: {out_srt}")

    if args.summary:
        # Освобождаваме видеокартата от bgmasr преди да се зареди LLM
        del asr
        try:
            import gc, torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("Обобщение ...")
        out_sum = audio.with_name(audio.stem + "_summary.md")
        out_sum.write_text(
            summarize(text, args.style, args.llm, args.num_ctx), encoding="utf-8"
        )
        print(f"Обобщение: {out_sum}")


if __name__ == "__main__":
    main()
