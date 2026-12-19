"""Score full Virtual-SAR rasters using the IGARSS 2023 Table 2 convention.

python Judgement-Virtual.py --variant A SNet-X=outputs/Test-A-snet-x.tif
Use --window ul256 --cv 1 --extra to audit the legacy evaluation convention.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "Filter/SNet-X"))
from virtual_metrics import main, score, enl as ENL

# Public metric names retained for existing callers.
__all__ = ["ENL", "PSNR", "SSIM", "Judgement", "score", "main"]


def Judgement(pro, ref, Range=255, cv=.5227):
    result = score(pro, ref, Range, cv)
    print(result)
    return result


def SSIM(processed, original, L):
    return score(processed, original, L)["ssim"]


def PSNR(processed, original, Range):
    return float(score(processed, original, Range)["psnr"])


if __name__ == "__main__":
    main()
