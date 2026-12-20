# SNet-X
Using Convolution-X (LMMSE-Conv & Diffusion-Conv) and joint-training allows the model to remove speckle noise of SAR image more efficiently.

SNet-X is applicable to any polarization mode and can denoise each polarimetric channel of the SAR image one by one.

The paper has been published in IEEE IGARSS-2023:
https://ieeexplore.ieee.org/search/searchresult.jsp?newsearch=true&queryText=POLSAR%20DESPECKLING%20NEURAL%20NETWORK%20BASED%20ON%20LOCAL%20TEXTURE%20FILTERS
For more details, please refer to the paper.

[Read the paper on IEEE Xplore](https://doi.org/10.1109/IGARSS52108.2023.10282109) · [Pretrained weights](Filter/SNet-X/Weight/) · [Test images](Data/Test/) · [Training data](https://doi.org/10.21227/asth-ra98) · [External filters](EXTERNAL_FILTERS.md)

## Quick start

Run the commands from the repository root in a Python 3.10+ virtual environment. For an NVIDIA GPU, install a CUDA build of PyTorch compatible with your hardware before installing the [core dependencies](requirements.txt). The scripts select CUDA when available and otherwise use the CPU. To force CPU inference, add `--device cpu`.

```bash
python -m pip install -r requirements.txt
python Filter/SNet-X/test.py --example cp-sar --output outputs/cp-sar.tif
```

Open `outputs/cp-sar.tif` to view the filtered image. The bundled examples automatically select their weights. You can use the original checkpoints directly with the optimized Conv-X implementation.

| Example names for `--example` | Weight file in `Filter/SNet-X/Weight/` | Dataset variant |
| --- | --- | --- |
| `virtual-a`, `sentinel-1a` | `model_A.pth` | A |
| `virtual-b`, `cp-sar`, `ers-1` | `model_B.pth` | B |

## Filter your own image

Use a single real-valued band in linear amplitude units comparable to the examples. Convert dB or complex data to linear amplitude before inference. Process each polarization separately. Choose a dataset variant or supply a compatible checkpoint with `--checkpoint`.

```bash
python Filter/SNet-X/test.py --input scene.tif --variant B --tile-size 512 --output outputs/filtered.tif
```

The script writes a float32 GeoTIFF with the input coordinate system and transform. It preserves invalid pixels as nodata. Reduce the tile size to use less GPU memory, or set `--tile-size 0` for a whole-image pass. Use a new filename for each result unless you intend to pass `--overwrite`.

## Evaluate the released weights

[reproduce.py](reproduce.py) runs SNet-X on the bundled test scenes. It reads the existing checkpoints and saves predictions and scores locally. It does not train a network, upload files or run the comparison filters. Choose a new output directory for each run.

```bash
python reproduce.py --output outputs/snetx-eval
```

| File under `outputs/snetx-eval/` | Contents |
| --- | --- |
| `virtual_A.json`, `virtual_B.json` | Full-image ΔENL, PSNR and SSIM. Table 2 uses Virtual-SAR A. |
| `real.json` | M and the fraction of pixels classified as clean by TeacherNet B on CP-SAR and ERS-1. |
| `predictions/` | Filtered arrays in NumPy format. |
| `run.json` | Software versions, device, tile size and checkpoint hashes. |

Keep both parts of the [TeacherNet B archive](Judgement-Real/TeacherNet/Weight/) together. The evaluator reads them directly. Use `--skip-teacher` to omit classification. M uses random permutations. Python and MATLAB use different random number generators, so record the implementation, seed and number of permutations when comparing runs.

<details>
<summary>Run comparison filters and export MATLAB inputs</summary>

The [Lee filter](Filter/Lee/Lee.py) uses a separate noise coefficient of variation. The default `--noise-cv 0.5227` assumes single-look amplitude. The comparison script uses a 5 × 5 window for Virtual-SAR A and a 9 × 9 window for B, CP-SAR and ERS-1. To evaluate Lee on Virtual-SAR A, run

```bash
python Filter/paper_baselines.py --methods Lee --cases A --output outputs/lee
python Judgement-Virtual.py --variant A Lee=outputs/lee/Lee_A.npy
```

For the four comparison methods, POAC needs the extra Python packages below. For MuLoG-BM3D, follow the [MATLAB setup instructions](EXTERNAL_FILTERS.md#mulog-bm3d) and replace `/path/to/mulog` with your external installation directory. Set `--matlab` if MATLAB is outside your PATH. SNet-X inference, training and the evaluation above run without these optional filters.

```bash
python -m pip install PyWavelets pytorch-wavelets "setuptools<81"
python Filter/paper_baselines.py --methods Lee POAC deSpeckNet MuLoG-BM3D --mulog-root "/path/to/mulog" --output outputs/baselines
python reproduce.py --baselines outputs/baselines --output outputs/comparison --export-mat
```

The `--baselines` folder must contain predictions from all four methods for A, B, CP and ERS. To evaluate the exported noisy and filtered pairs with the MATLAB M estimator, run the following from the repository root in MATLAB with the Image Processing and Statistics and Machine Learning toolboxes.

```matlab
addpath('Judgement-Real/M-index')
T = run_M('outputs/comparison/mats', 42, 10)
```

</details>

## Train SNet-X

The repository includes one sample pair per variant. To check loading, optimization and checkpoint saving, run

```bash
python Filter/SNet-X/train.py --variant A --objective joint --epochs 1
```

For full training, download `virtual_sar_training_set.zip` from [IEEE DataPort](https://doi.org/10.21227/asth-ra98). Adjust the archive path below to its location. The preparation step pairs the source JPEGs by name and builds both dataset variants. Allow about 8.3 GB for the packed arrays.

```bash
python Filter/SNet-X/build_pairs.py --dataport virtual_sar_training_set.zip --output runs/packed
python Filter/SNet-X/experiment.py --pairs runs/packed --variant A --objective joint --epochs 50 --batch-size 16 --seed 42 --device cuda --graph --amp --output runs/official/A-joint
```

The CUDA example uses mixed precision and CUDA graphs. The training script loads one packed variant onto the selected device. For CPU execution, use `--device cpu` and omit `--graph` and `--amp`.

- `single` minimizes the main branch's mean squared error against the clean target.
- `joint` implements Eq. (6) using two equally weighted mean squared errors. The second compares the main and auxiliary outputs, with gradients through both branches. Inference uses the main branch only.

Each run saves `best.pth`, `last.pth`, configuration and epoch logs. The validation crop is the upper-left 256 × 256 area of the test image, so the full-image score overlaps the area used to select the best checkpoint. The final checkpoint provides a fixed-epoch comparison.

To evaluate all four training runs together, repeat the full training command with the corresponding `--variant`, `--objective` and output folder for `A-single`, `B-joint` and `B-single`. Keep the same seed for paired comparisons. Once all four directories exist, run

```bash
python reproduce.py --runs runs/official --output outputs/retrained
```

## Implementation updates

The optimized Conv-X layers combine the local filter coefficients into convolution kernels while retaining the released parameter layout. Tiled inference includes a 29-pixel context margin. The [equivalence tests](Filter/SNet-X/test_equivalence.py) check the forward pass, gradients and tile boundaries.

## Test images and comparison methods

This code base provides the following test images：

|      SAR      | Frequency / GHz |     Mode    | Resolution / m (Slant range) |  Platform  | Height / km |
| ------------- | --------------- | ----------- | ---------------------------- | ---------- | ----------- |
|     CP-SAR    |   5.3 (C-band)  | Circular RR |            0.375             |  Airborne  |      1      |
|     ERS-1     |   5.3 (C-band)  |  Linear VV  |            9.677             | Spaceborne |     775     |
|  Sentinel-1A  |   5.4 (C-band)  |  Linear VH  |            20.50             | Spaceborne |     693     |
| Virtual-SAR-A |     Optical     |     RGB     |            30-0.2            |  Airborne  |      3*     |
| Virtual-SAR-B |     Optical     |     RGB     |            30-0.2            |  Airborne  |      3*     |

The resolution and shooting height are not fixed in the Virtual-SAR dataset, so the data of it shown in the table are for reference only.

The systematic parameters of SAR (resolution and shooting height / scale of the scene) affect the denoising effect of the model.

The SNet-X-A model is trained using the Virtual-SAR dataset, and the results are applicable to the denoising of Sentinel-1A data.

The SNet-X-B model is trained with the adjusted Virtul-SAR dataset (Adjustment.py), and the results are applicable to the denoising of CP-SAR, ERS-1 and GAOFEN-3 data.

Evaluation is divided into Virtual Evaluation (Judgement-Virtual.py) and Real Evaluation (M-index & TeacherNet).

The Level-set method can be used to compare with the denoising evaluation of TeacherNet.

The comparison scripts cover the following speckle filters. For optional MATLAB packages, see [official downloads, citations and setup](EXTERNAL_FILTERS.md).

Local filter：

Median (?), Lee (Lee et al. 1981), Frost (Frost et al. 1982), Kuan (Kuan et al. 1985), GAMMA-MAP (Lopes et al. 1990).

Non-Local filter：

NLM (Buades et al. 2005). The other non-local filters use external software from the original developers. Obtain [PPB](https://www.charles-deledalle.fr/pages/ppb.php), [SAR-BM3D](https://www.grip.unina.it/download/prog/SAR-BM3D/version_1.0/), [FANS](https://www.grip.unina.it/download/prog/FANS/), [MuLoG](https://www.charles-deledalle.fr/pages/mulog.php), [BM3D](https://webpages.tuni.fi/foi/GCF-BM3D/) and [RABASAR](https://www.charles-deledalle.fr/pages/rabasar.php) directly from their authors.

Wavelet filter：

POAC (Mastriani et al. 2016).

Supervised learning:

SAR-CNN (Chierchia et al. 2017), ID-CNN (Wang et al. 2017), SAR-DRN (Zhang et al. 2018), DoPAMINE (Joo et al. 2019), MONet (Vitale et al. 2021), SD-Net (Cai et al. 2021), deSpeckNet (Mullissa et al. 2022), SNet-X (Cai et al. 2023).

Semi-supervised learning:

Noise2Noise (Lehtinen et al. 2018), SAR2SAR (Dalsasso et al. 2021), Speckle2Void (Molini et al. 2022).

Please refer to the relevant literature for the details of the algorithm.

## Citation

If you use SNet-X in your research, please cite the [IGARSS 2023 paper](https://doi.org/10.1109/IGARSS52108.2023.10282109).

```bibtex
@inproceedings{cai2023snetx,
  author    = {YuFan Cai and Josaphat Tetuko Sri Sumantyo},
  title     = {{PolSAR} Despeckling Neural Network Based on Local Texture Filters},
  booktitle = {IGARSS 2023 - 2023 IEEE International Geoscience and Remote Sensing Symposium},
  year      = {2023},
  pages     = {8018--8021},
  doi       = {10.1109/IGARSS52108.2023.10282109}
}
```

## License

The [MIT License](LICENSE) covers the authors' original code. [External filter packages](EXTERNAL_FILTERS.md) and datasets retain their respective licenses. Please cite each method and dataset used in your experiments.
