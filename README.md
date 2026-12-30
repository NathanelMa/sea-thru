# Underwater Image Enhancement: Removing water from underwater images using Sea-Thru method (unofficial)

Course project, Tel-Hai University. NathanEl Mark, December 2026.

A Python implementation of Sea-thru (Akkaynak & Treibitz, CVPR 2019), tested in two parts:

1. **Part 1:** the Sea-thru RGBD dataset, scored by the color-chart error ψ.
2. **Part 2:** drone images of sharks seen through the sea surface, scored by an open-vocabulary detector (YOLOE).

## Report and presentation

[`docs/`](docs/) folder holds the full report, *report.pdf*, and the presentation slides (PPTX).


<p align="center">
  <img src="https://github.com/user-attachments/assets/2e77563a-8b60-4774-b24f-857bf4659517" width="100%"
       alt="Underwater coral scene before (left) and after (right) Sea-thru" />
  <br>
  <em>Scene T_S04910. Left: the linear input image, shown without brightening. Right: the Sea-thru result.<br>
  Original image: Sea-thru dataset, D. Akkaynak and T. Treibitz, CC BY-NC-SA 4.0. Resized and placed side by side.</em>
</p>

## Project layout

```
project/
├── docs/                   project report (PDF) and presentation slides (PPTX)
├── seathru.py              Sea-thru method: SeaThru(rgb_image, range_image, config) -> 16-bit sRGB image
├── detection.py            YOLOE detector (ObjectDetection)
├── main.py                 Part 1: Sea-thru on the Sea-thru dataset; show, export and evaluate ψ
├── research.py             Part 2: Sea-thru on the drone sets, scored by YOLOE detection
├── yoloe-11m-seg.pt        YOLOE weights (Part 2)
├── yoloe-11s-seg.pt        YOLOE weights, not used by the current code
├── mobileclip_blt.ts       YOLOE text encoder (for text prompts such as "shark")
├── dataset_sea_thru/
│   ├── linearPNG/          linear 16-bit images, <name>.png
│   ├── depth/              range maps [m], depth<name>.tif
│   ├── results/            recovered images (main.py --export)
│   ├── charts.json         colour-chart corners and grey-patch centres of every image
│   ├── eval.py             ψ of every chart, from charts.json
│   └── README.txt          Sea-thru dataset description
└── dataset_research/
    ├── sharks1/            linearPNG/, depth/, sharks1.csv (shark boxes)
    ├── sharks2/            linearPNG/, depth/, sharks2.csv (shark boxes)
    ├── results/            sharks1/, sharks2/: scores, plots and recovered images of research.py
    └── make_range_maps.py  makes the synthetic range maps of the drone sets
```

## Installation

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy scipy pandas matplotlib opencv-python ultralytics
```

The code was tested with Python 3.13, numpy 2.5, scipy 1.18, OpenCV 5.0, matplotlib 3.11 and ultralytics 8.4.

## Part 1: the Sea-thru dataset

Run these commands from the `project/` folder.

```bash
python main.py --help                                     # every argument and its default
python main.py --names T_S04910 --scale .25               # one scene, resized by ~25, show output and eval
python main.py --scale .5                                 # all dataset images, half size, show output and eval
python main.py                                            # all dataset images, default size (0.2), show output and eval
python main.py --no-show --export                         # every scene, save the results to dataset_sea_thru/results/
```

- `--scale S` resizes each image and its range map to `S` of the range map's grid before Sea-thru. The default is 0.2. Use 1 for full size, which is slower. The resize uses area interpolation (`cv2.INTER_AREA`): each output pixel is the average of the input pixels it covers. In the range map, an output pixel that covers an invalid range is invalid.
- `--no-evaluate` skips ψ. `--verbose` prints the fitted coefficients. `--diagnostics` plots the fits.

For each image, the console prints ψ̄ (Eq. 18 of the paper) for the raw and the recovered image, one row per chart. ψ of a gray patch is the angle, in degrees, between its RGB (the median of a 5 × 5 window at its centre) and pure grey (1, 1, 1); ψ̄ is the mean over the chart's six grey patches. Lower is better, and 0 is perfect. The charts' positions are read from `charts.json`. A chart whose patches are too small for the 5 × 5 window at the chosen scale gives NaN.

## Part 2: drone images (above water)

```bash
python research.py --help
python research.py                                   # both sets, with plots
python research.py --datasets sharks1                # one set
python research.py --datasets sharks2 --no-plot --export
```

For each image, YOLOE looks for "shark" in the input and in the Sea-thru result. Before that, the image is reduced to every N-th pixel, with N the smallest step that brings its long side to 1280 px or below (`--step`, `--max-side`). A detection counts when its confidence is at least 0.10 (`--min-conf`), and it finds a boxed shark when the two boxes overlap by IoU ≥ 0.5 (`--iou`).

The scores, per image and then the mean over a set:

| score | meaning |
|---|---|
| detections | number of detections, right or wrong |
| recall | share of the boxed sharks that were found |
| precision | share of the detections that found a shark |
| conf | mean confidence of the detections that found a shark |
| score | for each boxed shark, the highest confidence of a detection that overlaps it (0 if none), mean over the sharks; does not depend on `--min-conf` |
| cnr | shark-to-water contrast-to-noise ratio on luminance: shark pixels inside the box against a ring of water around it |

`improved` counts the images where the score after Sea-thru is higher than before, out of the images where both are defined.

The scores are written to `dataset_research/results/<dataset>/<dataset>_detection.csv`. With `--export`, the recovered images are saved there too. The plots show the input and the recovered image side by side: white dashed boxes are the hand-drawn sharks, green detections found a shark, red detections found none; the number on a detection is its confidence.

### The drone sets

- **sharks1:** 20 drone images from the Kaggle Drone Shark Detection Dataset, linear 16-bit, with shark boxes in `sharks1.csv`.
- **sharks2:** 100 frames from a Roboflow shark dataset (1920 × 1080 JPEG). Each frame has a whole shark that YOLOE finds, and is cropped, in its own pixels and 16:9 shape, so that the shark spans at least 30 % of the crop's width or height. The crops are linear 16-bit, with shark boxes in `sharks2.csv`.

```bash
python dataset_research/make_range_maps.py --csv dataset_research/sharks1/range_properties.csv \
       --out dataset_research/sharks1/depth --preview preview.png
```

## Credits

- D. Akkaynak, T. Treibitz. Sea-thru: A Method for Removing Water From Underwater Images. CVPR 2019. This is the method, and the source of the RGBD dataset D1-D5.
- M. Ebner, J. Hansen. Depth map color constancy. Bio-Algorithms and Med-Systems 9(4), 2013. Local space average colour, used in `seathru.py`.
- D. Berman, D. Levy, S. Avidan, T. Treibitz. Underwater Single Image Color Restoration Using Haze-Lines and a New Quantitative Dataset. IEEE TPAMI 2021. Its evaluation code is how `eval.py` measures ψ.
- A. Wang et al. YOLOE: Real-Time Seeing Anything. ICCV 2025. The open-vocabulary detector (Ultralytics).
- K. Perlin. Improving noise. SIGGRAPH 2002. Used for the synthetic sea floor in `make_range_maps.py`.
- sharks1: "Drone Shark Detection Dataset", Kaggle (erick88santos), https://www.kaggle.com/datasets/erick88santos/drone-shark-detection-dataset
- sharks2: "UAV Shark Detection" v1, Princeton University, Roboflow Universe, https://universe.roboflow.com/princeton-university/uav-shark-detection. The export used here states the licence CC BY 4.0.

## Disclaimer
This is an unofficial implementation of Sea-thru, written for a course project. It is not affiliated with
or endorsed by the paper's authors.

## Licence

The `LICENSE` file covers only the source code in this repository. It does not cover the datasets, the images
or the model weights, which belong to their authors and keep their own licences.

Part 2 uses [Ultralytics](https://github.com/ultralytics/ultralytics) YOLOE, which is licensed under AGPL-3.0.

## Data and weights

I do not own the images or the Sea-thru range maps in this repository. They are included only so that the course
project can be graded, and will be removed after grading. Please download them from the original sources, and do
not reuse them from here. The same applies to the recovered images made from them.

- **Sea-thru dataset (D1-D5):** images and range maps by D. Akkaynak and T. Treibitz, licence CC BY-NC-SA 4.0.
  Source: https://viseaon.haifa.ac.il/datasets. Place it in `dataset_sea_thru/`.
- **sharks1:** Kaggle Drone Shark Detection Dataset. All rights remain with its authors. Changes made here:
  converted to linear 16-bit.
- **sharks2:** Roboflow Universe, UAV Shark Detection v1, licence CC BY 4.0. Changes made here: cropped and
  converted to linear 16-bit.
- **Weights:** the YOLOE weights and the MobileCLIP text encoder download automatically on first use.

Links to both shark datasets are in the Credits.
