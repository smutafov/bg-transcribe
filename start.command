#!/bin/bash
# Двоен клик (macOS) или ./start.command от терминала.
cd "$(dirname "$0")"
if [ -z "$VENV" ]; then
  if [ -d "./venv" ]; then VENV="./venv"; else VENV="$HOME/venv"; fi
fi

source "$VENV/bin/activate" || { echo "Не намирам виртуалната среда в $VENV"; read -r; exit 1; }

# Стартира Ollama, ако още не върви
if command -v ollama >/dev/null && ! curl -s http://localhost:11434 >/dev/null 2>&1; then
  echo "Стартирам Ollama ..."
  (ollama serve >/dev/null 2>&1 &)
  sleep 3
fi

python bg_web.py
