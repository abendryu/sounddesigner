"""Собирает «Чистый голос.app» рядом с этим файлом: иконка, Info.plist, запуск через .venv.

Запуск: .venv/bin/python make_app.py
"""
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QGuiApplication  # noqa: E402

import gui  # noqa: E402

APP = os.path.join(HERE, f"{gui.APP_NAME}.app")

# Запускатель — крошечная программа на C, а не скрипт: у неё есть подпись (ad-hoc),
# поэтому macOS может спросить доступ к внешнему диску и запомнить ответ.
LAUNCHER_C = r"""
#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    char exe[PATH_MAX], dir[PATH_MAX];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0 || !realpath(exe, dir)) return 1;
    /* <папка>/Чистый голос.app/Contents/MacOS/launcher → <папка> */
    for (int i = 0; i < 4; i++) {
        char *slash = strrchr(dir, '/');
        if (!slash) return 1;
        *slash = 0;
    }
    const char *home = getenv("HOME");
    if (home) {
        char log[PATH_MAX];
        snprintf(log, sizeof log, "%s/Library/Logs/CleanVoice.log", home);
        freopen(log, "a", stderr);
        setvbuf(stderr, NULL, _IONBF, 0);
    }
    char py[PATH_MAX], script[PATH_MAX], cfg[PATH_MAX];
    snprintf(py, sizeof py, "%s/.venv/bin/python", dir);
    snprintf(script, sizeof script, "%s/app.py", dir);
    snprintf(cfg, sizeof cfg, "%s/.venv/pyvenv.cfg", dir);

    /* Первое чтение с внешнего диска: здесь macOS показывает запрос доступа.
       Если доступ запрещён — объясняем, где его включить. */
    FILE *probe = fopen(cfg, "r");
    if (probe) {
        fclose(probe);
    } else if (errno == EPERM || errno == EACCES) {
        fprintf(stderr, "нет доступа к %s (запрещено в настройках конфиденциальности)\n", cfg);
        system("osascript -e 'display alert \"Чистый голос: нужен доступ к диску\" message "
               "\"macOS не разрешила программе читать диск, на котором она лежит.\n\n"
               "В открывшихся настройках найдите «Чистый голос» и включите «Съёмные тома» "
               "(или «Полный доступ к диску»). Затем запустите программу снова.\"'");
        system("open 'x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders'");
        return 1;
    }
    char **args = calloc(argc + 2, sizeof(char *));
    int n = 0;
    args[n++] = py;
    args[n++] = script;
    for (int i = 1; i < argc; i++)
        if (strncmp(argv[i], "-psn_", 5) != 0) args[n++] = argv[i];
    args[n] = NULL;
    execv(py, args);
    fprintf(stderr, "Не удалось запустить %s\n", py);
    perror("execv");
    system("osascript -e 'display alert \"Чистый голос\" message \"Не удалось запустить программу. "
           "Запустите install.command в папке программы.\"'");
    return 1;
}
"""

LAUNCHER_SH = """#!/bin/bash
DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
exec "$DIR/.venv/bin/python" "$DIR/app.py" "$@" 2>> "$HOME/Library/Logs/CleanVoice.log"
"""


def build_launcher(dest: str) -> None:
    clang = shutil.which("clang")
    if clang:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "launcher.c")
            with open(src, "w", encoding="utf-8") as f:
                f.write(LAUNCHER_C)
            out = os.path.join(tmp, "launcher")
            if subprocess.run([clang, "-O2", "-o", out, src]).returncode == 0:
                subprocess.run(["codesign", "--force", "--sign", "-",
                                "--identifier", "local.sounddesigner.cleanvoice", out],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                # копируем без расширенных атрибутов — на exFAT они превращаются в файлы ._*
                subprocess.run(["ditto", "--norsrc", "--noextattr", out, dest], check=True)
                return
    print("clang не найден — запускатель будет скриптом (macOS может не дать доступ к внешнему диску)")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(LAUNCHER_SH)
    os.chmod(dest, 0o755)


def build_icns(dest: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        iconset = os.path.join(tmp, "icon.iconset")
        os.makedirs(iconset)
        for size in (16, 32, 128, 256, 512):
            gui.make_icon_pixmap(size).save(os.path.join(iconset, f"icon_{size}x{size}.png"))
            gui.make_icon_pixmap(size * 2).save(os.path.join(iconset, f"icon_{size}x{size}@2x.png"))
        subprocess.run(["iconutil", "-c", "icns", iconset, "-o", dest], check=True)


def main() -> None:
    QGuiApplication(sys.argv)
    if os.path.exists(APP):
        shutil.rmtree(APP)
    macos = os.path.join(APP, "Contents", "MacOS")
    resources = os.path.join(APP, "Contents", "Resources")
    os.makedirs(macos)
    os.makedirs(resources)

    build_launcher(os.path.join(macos, "launcher"))
    build_icns(os.path.join(resources, "icon.icns"))

    info = {
        "CFBundleName": gui.APP_NAME,
        "CFBundleDisplayName": gui.APP_NAME,
        "CFBundleIdentifier": "local.sounddesigner.cleanvoice",
        "CFBundleExecutable": "launcher",
        "CFBundleIconFile": "icon",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "1.0",
        "CFBundleVersion": "1",
        "LSMinimumSystemVersion": "11.0",
        "NSHighResolutionCapable": True,
        "CFBundleDocumentTypes": [{
            "CFBundleTypeName": "Аудио и видео",
            "CFBundleTypeRole": "Viewer",
            "LSHandlerRank": "Alternate",
            "LSItemContentTypes": ["public.audio", "public.movie", "public.audiovisual-content"],
        }],
    }
    with open(os.path.join(APP, "Contents", "Info.plist"), "wb") as f:
        plistlib.dump(info, f)

    # чтобы Finder сразу подхватил иконку
    subprocess.run(["touch", APP])
    lsregister = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/"
                  "LaunchServices.framework/Support/lsregister")
    if os.path.exists(lsregister):
        subprocess.run([lsregister, "-f", APP], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Готово: {APP}")


if __name__ == "__main__":
    main()
