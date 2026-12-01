#!/bin/bash
# Установка «Чистого голоса»: окружение Python, библиотеки, ярлык программы.
# Двойной щелчок в Finder — и всё. Повторный запуск безопасен.
set -e
cd "$(dirname "$0")"

echo "→ Проверяю ffmpeg…"
if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/ffmpeg ] && [ ! -x /usr/local/bin/ffmpeg ]; then
  if command -v brew >/dev/null 2>&1; then
    brew install ffmpeg
  else
    echo "Нужен ffmpeg. Установите Homebrew (https://brew.sh), затем: brew install ffmpeg"
    exit 1
  fi
fi

echo "→ Готовлю окружение Python…"
if [ ! -x .venv/bin/python ]; then
  # --copies: на дисках exFAT нет символических ссылок
  python3 -m venv --copies .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

echo "→ Собираю ярлык программы…"
.venv/bin/python make_app.py

echo ""
echo "Готово. Запускайте «Чистый голос» двойным щелчком."
