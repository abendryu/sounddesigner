#!/usr/bin/python
"""Запуск программы «Чистый голос».

Файл нарочно маленький: процессы обработки (spawn) импортируют его заново,
и им не нужно тянуть за собой Qt.
"""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
    from gui import main

    sys.exit(main())
