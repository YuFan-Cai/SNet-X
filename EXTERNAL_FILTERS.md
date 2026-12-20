# External MATLAB filters and evaluation tools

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

## MATLAB M estimator

The default [Python evaluation](README.md#evaluate-the-released-weights) computes M without MATLAB. To cross-check the scores with the original MATLAB estimator, use [run_M.m](Judgement-Real/M-index/run_M.m). Please cite Luis Gomez, Raydonal Ospina and Alejandro C. Frery, [Unassisted Quantitative Evaluation of Despeckling Filters](https://doi.org/10.3390/rs9040389), *Remote Sensing* 9(4), 389 (2017).

1. Get the software from [Raydonal/UNASSISTED](https://github.com/Raydonal/UNASSISTED). Follow the [authors' installation instructions](https://github.com/Raydonal/UNASSISTED/blob/master/Installation_Use_Test_README.txt) to extract `Detect_Structure_Matlab.7z` outside SNet-X. The authors provide the [Matlab_files directory](https://github.com/Raydonal/UNASSISTED/tree/95918330adca5b3a5704ee71f4715963d20be111/Matlab_files) separately. Put it next to `ENL_Mean_Estimator.m`. Keep all upstream notices with the package.
2. Check the layout below. The fourth argument to `run_M` is the directory containing `ENL_Mean_Estimator.m`. The adapter calls the original calculation callback. No FANS binaries or example data are needed for this step.

```text
<m-estimator>/
  ENL_Mean_Estimator.m
  ENL_Mean_Estimator.fig
  Matlab_files/
    GLCMFeatures.m
    Mean_image.m
    estimator_ENL_amplitude.m
    estimator_ENL_intensity.m
```

From the SNet-X root, export the noisy and filtered image pairs into a new output directory.

```bash
python reproduce.py --export-mat --output outputs/m-check
```

In a fresh MATLAB session with the Image Processing and Statistics and Machine Learning toolboxes, replace the last argument with the local package directory.

```matlab
addpath('Judgement-Real/M-index')
T = run_M('outputs/m-check/mats', 42, 10, '/path/to/m-estimator')
```

The adapter writes a CSV next to the MAT pairs. The example uses linear amplitude, one look, MATLAB's Twister generator with seed 42 and 10 permutations per image. Record the seed and permutation count when sharing scores. MATLAB and NumPy generate different permutations even with the same seed.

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
