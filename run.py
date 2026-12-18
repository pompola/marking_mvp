"""Запуск без установки пакета:  python run.py <команда> ...  (то же, что marking-ocr <команда>)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from marking_ocr.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
