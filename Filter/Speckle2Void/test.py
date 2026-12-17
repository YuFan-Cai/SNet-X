"""Run Speckle2Void on released scenes. Use --help for cases, devices and formats."""
from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from neural_baselines import main
    main(only="Speckle2Void")
