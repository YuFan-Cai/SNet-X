# External MATLAB filters

[SNet-X inference and evaluation](README.md#evaluate-the-released-weights) run in Python. MATLAB is optional. The SNet-X repository provides scripts for comparing the methods below. The original developers distribute their own software and specify its terms of use.

| Method | Official software and citation | SNet-X comparison script |
| --- | --- | --- |
| FANS | [GRIP, FANS v1.0](https://www.grip.unina.it/download/prog/FANS/) · Cozzolino et al., GRSL 2014 | [FAN.m](Filter/FANS/FAN.m) |
| SAR-BM3D | [GRIP, SAR-BM3D v1.0](https://www.grip.unina.it/download/prog/SAR-BM3D/version_1.0/) · Parrilli et al., TGRS 2012 | [SARBM3D.m](Filter/SAR-BM3D/SARBM3D.m) |
| PPB | [PPB for Nakagami–Rayleigh noise](https://www.charles-deledalle.fr/pages/ppb.php) · Deledalle et al., TIP 2009 | [PPB.m](Filter/PPB/PPB.m) |
| MuLoG | [MATLAB MuLoG 2017, v1.1](https://www.charles-deledalle.fr/pages/mulog.php) · Deledalle et al., TIP 2017 | [MuLog.m](Filter/MuLoG/MuLog.m) and [paper_mulog.m](Filter/MuLoG/paper_mulog.m) |
| RABASAR | [MATLAB RABASAR 2019](https://www.charles-deledalle.fr/pages/rabasar.php) · Zhao et al., TGRS 2019 | [Rabasar.m](Filter/RABASAR/Rabasar.m) |
| BM3D | [Tampere University, legacy MATLAB release](https://webpages.tuni.fi/foi/GCF-BM3D/) · Dabov et al., TIP 2007 | Gaussian denoiser used by the MATLAB filters |

Keep downloaded packages outside this repository. Follow each package's instructions and license, including the [GRIP terms](https://www.grip.unina.it/download/license_closed.txt) and [Tampere notice](https://webpages.tuni.fi/foi/GCF-BM3D/legal_notice.html). The MuLoG and RABASAR authors specify CeCILL for their software. The SNet-X MIT license covers the authors' original project code only.

## MuLoG-BM3D

Of these optional MATLAB filters, only MuLoG-BM3D is used by the four-method comparison in [paper_baselines.py](Filter/paper_baselines.py). For the other three methods alone, use `--methods Lee POAC deSpeckNet`.

1. Obtain the 2017 MATLAB version of MuLoG from the authors. Locate the directory containing `mulog/`, `denoisers/` and `tools/`.
2. Check for the legacy BM3D MATLAB function and its compiled extensions. If needed, obtain them separately from Tampere University. Use binaries compatible with your MATLAB release and platform. The MATLAB command `mexext` prints the required extension.
3. Pass the external directory to `--mulog-root`. The expected layout is shown below. The lower-case MuLoG adapter and the upper-case BM3D implementation live in **different directories**.

```text
<mulog-root>/
  mulog/mulog.m
  tools/getoptions.m
  denoisers/bm3d.m
  denoisers/bm3d/BM3D.m
  denoisers/bm3d/bm3d_thr.<mexext>
  denoisers/bm3d/bm3d_wiener.<mexext>
```

Keep the rest of the upstream package intact. To evaluate just Virtual-SAR A, run this command from the SNet-X root with your local path.

```bash
python Filter/paper_baselines.py --methods MuLoG-BM3D --cases A --mulog-root "/path/to/mulog" --output outputs/mulog-a
```

The script uses the full linear-amplitude image, one look, six ADMM iterations, ten Newton iterations and serial execution. It clips negative values to zero. The example writes `MuLoG-BM3D_A.npy` and a JSON record containing the MATLAB version, settings and hashes of the input and output. For all four methods and scenes, follow the [comparison instructions](README.md#evaluate-the-released-weights).

## Standalone examples

In a fresh MATLAB session, use `addpath(genpath('/path/to/one/package'))` for the required package only. Follow the upstream instructions for any additional libraries. Run the comparison script from its own directory so its relative data paths resolve. Use `which` to check which functions MATLAB will call, particularly when multiple packages provide a function with the same name.

| Script | External functions | Settings in the example |
| --- | --- | --- |
| FAN.m | `FANS` | One look |
| SARBM3D.m | `SARBM3D_v10` | One look |
| PPB.m | `ppb_nakagami` | One look, hW = 10, hD = 3, α = 0.92, T = 0.2, 25 iterations |
| MuLog.m | `mulog`, `bm3d`, `BM3D` | One look, upstream default options |
| Rabasar.m | `rabasar`, `bw_thresholds` | One look, last frame of the input stack |

For a reproducible comparison, record the upstream release, archive checksum, MATLAB release, platform, scene and settings. Current downloads may differ from historical builds. Report scores from a new run separately from the published reference values.
