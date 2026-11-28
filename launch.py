import subprocess
import sys
from pathlib import Path
import runtime

ROOT=Path(__file__).resolve().parent
TARGETS={'gui':'chessk.py','producer':'model_producer.py'}


def interpreter(target):
    path=runtime.pypy()
    if not path:
        return sys.executable
    if target=='gui':
        windowed=Path(path).with_name('pypyw.exe')
        if windowed.is_file():
            return str(windowed)
    return path


def main():
    if len(sys.argv)<2 or sys.argv[1] not in TARGETS:
        print('usage: python launch.py gui|producer [arguments]')
        return 2
    target=sys.argv[1]
    command=[interpreter(target),str(ROOT/TARGETS[target])]+sys.argv[2:]
    if target=='gui':
        subprocess.Popen(command,cwd=str(ROOT))
        return 0
    return subprocess.call(command,cwd=str(ROOT))


if __name__=='__main__':
    sys.exit(main())
