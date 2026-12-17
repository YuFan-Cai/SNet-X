"""Score one unscaled band with the published TeacherNet.

From the repository root, reproduce the paper tables with
  python reproduce.py --output outputs/published
Then evaluate one prediction with
  python Judgement-Real/TeacherNet/test.py --input outputs/published/predictions/SNet-X_CP.npy

For multiple predictions, use Judgement-Real/replicate_real.py --help.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Single-band TIFF or 2-D NPY")
    parser.add_argument("--variant", choices=["A", "B"], default="B",
                        help="TeacherNet weight variant. Table 3 uses B for CP-SAR and ERS-1.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=4, type=int)
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    if not args.input.is_file() or args.threads < 1:
        parser.error("Provide an existing input and a positive thread count.")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from replicate_real import classify, load_teacher, read
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(args.threads)
    image = read(args.input)
    if any(n < 16 or n % 16 for n in image.shape):
        parser.error("TeacherNet requires height and width divisible by 16.")
    try:
        model, digest = load_teacher(args.variant, args.device)
    except (BadZipFile, KeyError) as exc:
        parser.error(f"Check TeacherNet/Weight/model_{args.variant}.zip.001 and .002 ({exc})")
    fractions = classify(model, image)
    print(json.dumps({"input": str(args.input), "variant": args.variant,
                      "weights_sha256": digest, "fractions": fractions,
                      "TN": fractions["Clean"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
