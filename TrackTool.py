"""PyInstaller용 진입점. 인자 없이 실행하면 화면을 연다."""
import multiprocessing
import sys

from tracktool.cli import run

if __name__ == "__main__":
    multiprocessing.freeze_support()  # exe로 묶었을 때 VST3 악기 프로세스(tracktool/pb.py)가 앱을 다시 띄우지 않게
    sys.exit(run(sys.argv[1:] or ["app"]))
