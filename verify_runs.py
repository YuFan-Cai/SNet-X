"""Audit an entire DataPort A/B single/joint experiment without loading PyTorch.

Use after reproduce.py --runs. Checks all 200 epoch records, eight saved
checkpoints, the evaluated predictions, and both real-scene teacher outputs.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


ARCHIVE = "d43990ced99d703ef9472e849a81d0b5dc57d0424cac200e1e1969e5a6b7046d"
METRICS = ("delta_enl", "psnr", "ssim")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit_run(folder, manifest, variant, objective):
    cfg, result = (read(folder / name) for name in ("config.json", "results.json"))
    args = cfg["args"]
    epochs = [json.loads(s) for s in (folder/"epochs.jsonl").read_text(encoding="utf-8").splitlines()]
    check(cfg["training"] == "dataport" and cfg["sha256"] == manifest["sha256"][variant+".npy"],
          f"Unexpected training data in {folder}")
    check(args["variant"] == variant and args["objective"] == objective, f"Run name mismatch in {folder}")
    check(cfg["n"] == 31500 and cfg["patch"] == 32 and args["batch_size"] == 16 and
          args["epochs"] == len(epochs) == 50 and not args["limit"], f"Partial experiment in {folder}")
    best, best_epoch = cfg["initial_psnr"], 0
    plans = []
    for i, row in enumerate(epochs, 1):
        where = f"{folder.name} epoch {i}"
        check(row["epoch"] == i and row["steps"] == i*1969, f"Step discrepancy at {where}")
        check(math.isclose(row["lr"], 0.001 * 0.5**((i-1)//10), rel_tol=1e-6), f"LR at {where}")
        check(all(math.isfinite(row[k]) for k in ("loss","regression","agreement","val_psnr")),
              f"Non-finite values at {where}")
        check(math.isclose(row["loss"], row["regression"]+row["agreement"], rel_tol=3e-5),
              f"Loss terms at {where}")
        a, b = row["first_gradients"]
        joint = objective == "joint"
        check(math.isfinite(a+b) and a > 0 and (b > 0 if joint else b == 0), f"Branch gradient at {where}")
        check(row["agreement"] > 0 if joint else row["agreement"] == 0, f"Agreement at {where}")
        if row["val_psnr"] >= best:
            best, best_epoch = row["val_psnr"], i
        check((best, best_epoch) == (row["best_psnr"], row["best_epoch"]), f"Selection at {where}")
        plans.append(row["plan_sha256"])
    check(len(set(plans)) == 50 and all(len(h) == 64 for h in plans), f"Epoch plans in {folder}")
    check((best, best_epoch) == (result["best_psnr"], result["best_epoch"]), f"Best PSNR in {folder}")
    for key in ("best", "last"):
        check(digest(folder / (key+".pth")) == result[key]["sha256"], f"{folder}/{key} digest")
        for region in ("full","lower_half"):
            check(all(math.isfinite(result[key][region][k]) for k in METRICS), f"{folder}/{key} scores")
    return cfg, result, plans


def audit(runs, evaluated, manifest):
    check(manifest["mode"] == "dataport" and manifest["source_zip_sha256"] == ARCHIVE and
          manifest["shape"] == [31500,2,256,256] and manifest["fixture_verified"], "Wrong training manifest")
    records = read(evaluated/"run.json")
    real = read(evaluated/"real.json")
    check("B" in real["weights_sha256"] and real["trials"] == 10, "Incomplete real-scene evaluation")
    summary = {"archive": ARCHIVE, "arrays": manifest["sha256"], "checkpoints": records["checkpoints"],
               "runs": {}, "real": {}, "published": {}, "joint_minus_single": {}}
    expected = None
    for v in "AB":
        virtual = read(evaluated/f"virtual_{v}.json")
        check(virtual["window"] == "full" and virtual["cv"] == .5227 and virtual["shape"] == [1024,1024],
              f"Evaluation setting for {v}")
        scores = virtual["scores"]
        summary["published"][v] = scores["SNet-X"]
        if v == "A":
            check(all(scores["SNet-X"]["table2_match_4dp"]), "Published A does not match Table 2")
        for method in ("SNet-X", "retrained-single", "retrained-joint"):
            check(digest(evaluated/"predictions"/f"{method}_{v}.npy") == scores[method]["sha256"],
                  f"Virtual prediction mismatch for {v} {method}")
        for obj in ("single", "joint"):
            name = f"{v}-{obj}"
            cfg, result, plans = audit_run(runs/name, manifest, v, obj)
            settings = {k: cfg["args"][k] for k in ("seed", "amp", "graph", "tile")}
            settings["requested_device"] = cfg["args"]["device"]
            settings.update({k: cfg[k] for k in ("device", "torch", "numpy", "code", "optimizer", "selection")})
            if expected is None:
                expected = (settings, plans)
                summary["settings"] = settings
                summary["plans_sha256"] = sha256("".join(plans).encode()).hexdigest()
            check(expected == (settings, plans), f"Unpaired run {name}")
            method = "retrained-"+obj
            check(records["checkpoints"][method+"_"+v] == result["best"]["sha256"],
                  f"Evaluated checkpoint mismatch for {name}")
            for k in METRICS:
                check(math.isclose(scores[method][k], result["best"]["full"][k], abs_tol=2e-5),
                      f"Re-evaluation discrepancy {name} {k}")
            result.update(initial_psnr=cfg["initial_psnr"], steps=98450)
            summary["runs"][name] = result
        single, joint = (summary["runs"][f"{v}-{obj}"] for obj in ("single","joint"))
        check(math.isclose(single["initial_psnr"], joint["initial_psnr"], abs_tol=1e-6),
              f"Initial scores differ for {v}")
        summary["joint_minus_single"][v] = {
            ck: {reg: {k: joint[ck][reg][k] - single[ck][reg][k] for k in METRICS}
                 for reg in ("full", "lower_half")} for ck in ("best","last")}
    for scene in ("CP", "ERS"):
        out = summary["real"][scene] = {}
        for method in ("Raw", "SNet-X", "retrained-single", "retrained-joint"):
            row, = [r for r in real["results"] if r["scene"] == scene and r["method"] == method]
            teacher = row["teacher_B"]
            check(all(0 <= s <= 1 for s in teacher.values()) and math.isclose(sum(teacher.values()), 1),
                  f"Invalid teacher fractions on {scene} {method}")
            if method != "Raw":
                check(digest(evaluated/"predictions"/f"{method}_{scene}.npy") == row["sha256"],
                      f"Real prediction mismatch for {scene} {method}")
                check(all(math.isfinite(row["metrics"][k]) for k in ("M","M_at_expected_H")),
                      f"Invalid M for {scene} {method}")
            if method in ("Raw","SNet-X"):
                check(round(teacher["Clean"],4) == row["TN_paper"], f"Published TN differs on {scene}")
            out[method] = dict(TN=teacher["Clean"], M=row["metrics"]["M"],
                               M_at_expected_H=row["metrics"].get("M_at_expected_H"))
    summary["verified"] = dict(epochs=200, adam_steps=393800, checkpoints=8, paired_epoch_plans=50,
                               predictions=12, teacher_rows=8)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "evaluated", "manifest", "output"):
        p.add_argument("--"+arg, required=True, type=Path)
    args = p.parse_args()
    summary = audit(args.runs, args.evaluated, read(args.manifest))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(summary["verified"])


if __name__ == "__main__":
    main()
