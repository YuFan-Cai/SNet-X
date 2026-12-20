"""Paired ablation on packed training data. The last partial batch is retained."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import Net
from train import ROOT, read_pair, objective, validate
from inference import load_model, predict
from virtual_metrics import score
from build_pairs import digest, report_args


def plan(n, seed, epoch, device):
    rng = np.random.Generator(np.random.PCG64([seed, epoch]))
    order = np.stack([rng.permutation(n), rng.integers(0, 225, n), rng.integers(0, 225, n),
                      rng.choice([0, 1, 2, 3, 0, 0], n)], axis=1)
    return torch.as_tensor(order, device=device), hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()


def crops(bank, params):
    """Inverse-map 32x32 crops of OpenCV quarter turns about pixel (128,128)."""
    idx, y, x, a = params[:, :, None, None].unbind(1)
    v = torch.arange(32, device=bank.device)
    y, x = y + v[:, None] - 128, x + v - 128
    i = torch.where(a == 0, y, torch.where(a == 1, x, torch.where(a == 2, -y, -x))) + 128
    j = torch.where(a == 0, x, torch.where(a == 1, -y, torch.where(a == 2, -x, y))) + 128
    valid = (i < 256) & (j < 256)
    patches = bank[idx, :, i.clamp_max(255), j.clamp_max(255)]
    return (patches.float() * valid[..., None]).permute(0, 3, 1, 2).contiguous()


def step(model, optimizer, batch, joint, amp):
    optimizer.zero_grad(set_to_none=True)
    img, label = batch.unbind(1)
    # Positive homogeneity: keep activations in a safe range. Undo both the
    # input scale and the loss scale in FP32 before Adam consumes the gradients.
    scale = 256. if amp else 1.
    loss, reg, agree = objective(model, img / scale, label / scale, joint, amp)
    (loss * scale).backward()
    if amp:
        torch._foreach_mul_([p.grad for p in optimizer.param_groups[0]["params"]], scale)
    optimizer.step()
    return torch.stack([loss, reg, agree]).detach() * scale**2


def norm_grads(model):
    def norm(net):
        values = [p.grad.square().sum() for p in net.parameters() if p.grad is not None]
        return torch.stack(values).sum().sqrt().item() if values else 0.
    return [norm(model.model_A), norm(model.model_B)]


def run(args):
    out, variant = args.output, args.variant
    joint = args.objective == "joint"
    src, folder = args.pairs / f"{variant}.npy", args.data / "Test/Virtual-SAR"
    meta = json.loads((args.pairs / "manifest.json").read_text(encoding="utf-8"))
    if digest(src) != meta["sha256"][src.name]:
        raise ValueError("Training data SHA-256 mismatch")
    bank = np.load(src, mmap_mode="c", allow_pickle=False)
    if bank.dtype != np.uint8 or bank.shape[1:] != (2, 256, 256) or list(bank.shape) != meta["shape"]:
        raise ValueError("Invalid packed training pairs")
    n = min(len(bank), args.limit or len(bank))
    dev = torch.device(args.device)
    if dev.type != "cuda" and (args.graph or args.amp):
        raise ValueError("CUDA is required for graph and mixed precision")
    bank = torch.from_numpy(bank[:n]).to(dev)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Net.Mixer().to(dev)
    if args.amp:
        # Channel layout is set on the convolution inputs via PyTorch autocast.
        model.to(memory_format=torch.channels_last)
    lr = torch.tensor(.001, device=dev)
    optimizer = torch.optim.Adam((model if joint else model.model_A).parameters(),
                                 lr=lr, capturable=args.graph, fused=dev.type == "cuda")
    x, y = read_pair(folder / f"Test-{variant}.tiff", folder / f"Refer-{variant}.tiff", 256)
    valid_x = torch.tensor(x[None, :256, :256], dtype=torch.float32, device=dev)
    valid_y = torch.tensor(y[None, :256, :256], dtype=torch.float64, device=dev)
    out.mkdir(parents=True, exist_ok=False)
    best, best_epoch = validate(model, valid_x, valid_y), 0
    conf = dict(args=report_args(args), training=meta["mode"], n=n, sha256=meta["sha256"][src.name],
                device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                torch=str(torch.__version__), numpy=np.__version__, initial_psnr=best,
                optimizer="Adam, betas=(0.9,0.999), eps=1e-8", lr="0.001 * 0.5**((epoch-1)//10)",
                selection="PSNR on the top-left 256x256 of the test image, >=, before clamp",
                patch=32, test_overlap=True, torch_cuda=torch.version.cuda,
                code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})
    (out / "config.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out / "best.pth")
    print(out.name, conf["device"], "start", best, "n", n, flush=True)
    graph = None
    steps = 0
    t0 = perf_counter()
    for epoch in range(1, args.epochs+1):
        start = perf_counter()
        model.train()
        lr.fill_(.001 * .5**((epoch-1)//10))
        params, key = plan(n, args.seed, epoch, dev)
        total = torch.zeros(3, device=dev)
        for indices in params.split(args.batch_size):
            count = len(indices)
            if not args.graph or count != args.batch_size or steps < 4:
                values = step(model, optimizer, crops(bank, indices), joint, args.amp)
            else:
                if graph is None:
                    fixed = indices.clone()
                    graph = torch.cuda.CUDAGraph()
                    # Capture does not execute this batch. Replay executes it once.
                    with torch.cuda.graph(graph):
                        stats = step(model, optimizer, crops(bank, fixed), joint, args.amp)
                fixed.copy_(indices)
                graph.replay()
                values = stats
            total.add_(values, alpha=count)
            steps += 1
            if steps == 1:
                ga, gb = norm_grads(model)
                if not (math.isfinite(ga+gb) and ga > 0 and (gb > 0) == joint):
                    raise FloatingPointError(f"Invalid branch gradients {ga}, {gb}")
                print("First gradient norms", ga, gb, flush=True)
        train_loss, reg, agree = (total/n).tolist()
        seconds = perf_counter()-start
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        actual_steps = int(next(iter(optimizer.state.values()))["step"].item())
        if actual_steps != steps:
            raise RuntimeError(f"Adam step mismatch: {actual_steps} vs {steps}")
        psnr = validate(model, valid_x, valid_y)
        if psnr >= best:
            best, best_epoch = psnr, epoch
            torch.save(model.state_dict(), out / "best.pth")
        row = dict(epoch=epoch, steps=steps, lr=lr.item(), loss=train_loss, regression=reg, agreement=agree,
                   val_psnr=psnr, best_epoch=best_epoch, best_psnr=best, train_seconds=seconds,
                   pairs_per_second=n/seconds, plan_sha256=key, first_gradients=[ga, gb])
        with (out / "epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False)+"\n")
        print(f"{out.name} {epoch}/{args.epochs} step={steps} loss={train_loss:.4f} "
              f"val={psnr:.4f} best={best:.4f}@{best_epoch} train_s={seconds:.3f}", flush=True)
    torch.save(model.state_dict(), out / "last.pth")
    results = dict(best_epoch=best_epoch, best_psnr=best, seconds=perf_counter()-t0,
                   peak_MiB=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=="cuda" else None)
    for name in ("best", "last"):
        ckpt = out / (name+".pth")
        estimate = predict(load_model(ckpt, dev), torch.tensor(x, dtype=torch.float32), args.tile).numpy()
        results[name] = dict(sha256=digest(ckpt), full=score(estimate, y),
                             lower_half=score(estimate[len(y)//2:], y[len(y)//2:]))
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(results), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT/"Data")
    p.add_argument("--variant", choices=["A", "B"], required=True)
    p.add_argument("--objective", choices=["single", "joint"], required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, help="Use only a prefix for debugging")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.epochs, args.batch_size) <= 0 or (args.limit is not None and args.limit <= 0):
        p.error("Need positive epochs, batch size and limit")
    if args.graph:
        with torch.cuda.stream(torch.cuda.Stream(device=args.device)):
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
