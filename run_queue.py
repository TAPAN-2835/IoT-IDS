"""
run_queue.py

Runs several pipeline commands one after another while keeping Windows awake
for the WHOLE sequence. (Each runner keeps the PC awake while it runs, but in
the gap between two runs the laptop could drop into Modern Standby and freeze
the next one, which is what happened on 2026-10-02.)

The lid must stay open: closing it forces standby regardless.

Usage:
    python run_queue.py "run_final_studies.py" "run_ciciot.py --stage train"
    python run_queue.py --keep-going "a.py" "b.py"   # run the rest even if one step fails
"""
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from src.utils import setup_logger  # light import: this process only waits, so it must not load torch

BASE_DIR = Path(__file__).resolve().parent
logger = setup_logger("run_queue")


def keep_awake():
    """Same as run_clean_baselines.keep_awake, without importing torch (~0.6 GB of RAM)."""
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    commands = sys.argv[1:]
    keep_going = "--keep-going" in commands
    commands = [c for c in commands if c != "--keep-going"]
    if not commands:
        raise SystemExit(__doc__)
    keep_awake()
    failed = []
    for i, command in enumerate(commands, 1):
        logger.info(f"[queue {i}/{len(commands)}] starting: python {command}")
        t0 = time.time()
        result = subprocess.run([sys.executable, *shlex.split(command)], cwd=BASE_DIR)
        logger.info(f"[queue {i}/{len(commands)}] exit code {result.returncode} after {(time.time() - t0) / 60:.1f} min")
        if result.returncode != 0:
            failed.append(command)
            if not keep_going:
                logger.error("Stopping the queue because a step failed.")
                raise SystemExit(result.returncode)
    if failed:
        logger.error(f"Queue finished with {len(failed)} failed step(s): {failed}")
        raise SystemExit(1)
    logger.info("Queue finished.")


if __name__ == "__main__":
    main()
