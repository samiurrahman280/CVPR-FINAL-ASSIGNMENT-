# Beyond Random Splits: Day-Held-Out Evaluation and Background Reliance of CNNs and DINOv2 for Weed Species Classification

CVPR course project on the DeepWeeds dataset. **[Read the project report (PDF, 6 pages)](report/DeepWeeds_project_report.pdf)** or the [longer version (16 pages)](report/DeepWeeds_final_report.pdf).

Weed classifiers often report about 95% accuracy on the DeepWeeds photos, but many test photos were taken within seconds of a training photo. This project tests four image models on photo **days they have never seen**, and checks how much they rely on the background.

**Main result:** macro-F1 falls from 89–97% on a random split to 51–63% on new days, a drop of 34–38 points in every model.

![Drop on new days, by model and by class](results/E1_E2_where_the_drop_comes_from.png)

## Questions and answers

The decision rules were fixed before the results were seen.

| | Hypothesis | Verdict |
|---|---|---|
| H1 | Scores drop by at least 5 points on new days | **Supported.** Every model drops 34–38 points |
| H2 | DINOv2 drops least | **Not confirmed.** It drops less than ResNet-50 and EfficientNet-B0, but there is no clear difference from ConvNeXt-Tiny |
| H3 | With the weed covered, at least one model still scores 10 or more points above chance | **Supported by the rule, but uncertain.** The intervals reach down to about chance |
| H4 | Stronger light and colour changes in training raise the new-day score by at least 3 points | **Not supported.** The average gain is 0.7 points [−0.9, 2.5] |

Square brackets are 95% intervals, made by resampling whole photo days.

## Results

### E1 and E2: random split against new days

Macro-F1 (%), average of three repeats.

| Model | Random split | New days | Drop |
|---|---|---|---|
| DINOv2 ViT-S/14 | 96.6 | 62.6 | 34.0 [8.3, 50.8] |
| ConvNeXt-Tiny | 97.1 | 62.2 | 34.9 [10.4, 52.1] |
| ResNet-50 | 94.8 | 56.7 | 38.1 [13.4, 53.8] |
| EfficientNet-B0 | 89.3 | 51.0 | 38.3 [14.4, 53.4] |

The drop is uneven. On new days DINOv2 names 95% of Snake weed photos correctly, but only 11% of Parthenium.

### E3: covering the weed

Balanced accuracy (%) of the random-split models on 104 photos where the weed fills at most half of the picture. Guessing gives 11.1%.

| Model | Original | Background covered (control) | Weed covered | Weed covered, above chance |
|---|---|---|---|---|
| DINOv2 ViT-S/14 | 91.4 | 89.2 | 31.6 | 20.5 [0.2, 32.7] |
| ConvNeXt-Tiny | 91.1 | 87.6 | 30.4 | 19.3 [−0.8, 35.9] |
| ResNet-50 | 88.8 | 79.1 | 29.7 | 18.6 [−1.4, 32.5] |
| EfficientNet-B0 | 76.7 | 24.1 | 16.3 | 5.2 [−2.5, 11.0] |

The models use mostly the weed itself, and the background is a smaller clue. EfficientNet-B0 also fails when only background is covered, so its result here can't be interpreted. The new-day models score below chance with the weed covered.

![Background test](results/E3_background_test_intervals.png)

### E4: where the models look (Grad-CAM)

Focus is the share of heat inside the weed boxes minus the share inside the same boxes mirrored. Above 0 means more than luck.

| Model | Random split | New-day split |
|---|---|---|
| DINOv2 ViT-S/14 | 5.2 [2.3, 8.1] | 8.5 [1.0, 13.7] |
| ConvNeXt-Tiny | 18.8 [15.9, 26.3] | 21.6 [18.6, 29.7] |
| ResNet-50 | 12.1 [9.0, 16.0] | 17.3 [14.4, 19.2] |
| EfficientNet-B0 | 10.9 [8.0, 17.1] | 11.4 [9.8, 15.2] |

The new-day models still look at the weed, so looking away from it does not explain the drop. Grad-CAM is patchier for transformers, so DINOv2's lower focus does not show that it uses the background more.

![Grad-CAM focus and wider boxes](results/E4_focus_and_wider_boxes.png)

Example heatmaps: [random split](results/E4_examples_random.jpg), [new-day split](results/E4_examples_newday.jpg).

### E5: training with stronger light and colour changes

Macro-F1 (%) on 21 photo days that E2 never tested.

| Model | Usual training | Stronger changes | Gain |
|---|---|---|---|
| DINOv2 ViT-S/14 | 66.6 | 67.9 | 1.3 [0.2, 2.8] |
| ConvNeXt-Tiny | 65.9 | 64.2 | −1.7 [−3.4, 0.1] |
| ResNet-50 | 53.3 | 57.0 | 3.8 [−0.5, 7.1] |
| EfficientNet-B0 | 48.5 | 48.0 | −0.4 [−2.0, 1.6] |
| Average | 58.5 | 59.3 | 0.7 [−0.9, 2.5] |

A simple check that sees only brightness, colour and contrast reaches 42–44% balanced accuracy on random splits, but only 22–27% on new days ([table](results/E5_colour_only_check.csv)). So colour is a clue that stops working on new days.

![Gain from the light recipe](results/E5_light_recipe.png)

### E6: course methods and weed detection

Small teaching experiments on 100 training photos per class, from a single neuron to an object detector. Accuracy (%), guessing gives 11.1%.

| Model | Known days | New days |
|---|---|---|
| Small CNN from scratch | 54.0 | 23.1 |
| VGG16, frozen | 71.1 | 43.0 |
| ResNet-50, frozen | 77.0 | 44.7 |
| ResNet-50, last stage fine-tuned (one seed) | 80.4 | 47.6 |

Tools against overfitting raised the small CNN's known-day score from 37.3% to 52.1%, but its new-day score stayed at 22–26%.

Two detectors were trained on 133 photos with weed boxes and tested on 57. Both are weak: on held-out days, AP at IoU 0.5 is 20% for Faster R-CNN and 35% for YOLO11n. YOLO11n started from detection weights and Faster R-CNN did not, so this does not compare the two designs.

![Detections on held-out days](results/e6/e6_detection_examples.jpg)

## Limits

- The dataset has only 60 photo days. In E2, Parkinsonia and Parthenium have one test day each, the same day in all three repeats, so the intervals are wide.
- The E3 and E4 results rest on 104 photos from 6 days and 7 species. Snake weed has none.
- In E3, leaves left outside the boxes could also help the models. With wider covers the scores fall but stay above chance on average for three models, and the intervals still reach below chance.
- E6 is small: 100 training photos per class, and detectors trained once on 133 photos.
- All photos come from one dataset, so this does not show how the models do in other places or with other cameras.

## What is in this repository

| Folder | Contents |
|---|---|
| [`report/`](report) | The project report and a longer version |
| [`notebooks/`](notebooks) | The experiments, and a demo that names the weed in a photo you upload |
| [`results/`](results) | Tables, figures, and every model's saved predictions |
| [`source/`](source) | Scripts that compute the intervals and figures, and scripts that build the notebooks |
| [`data/`](data) | The day splits, the 240 photos chosen for boxes, and the first box drafts |
| [`tools/`](tools) | The page used to check the boxes. Download it and open it in a browser |

The final, checked boxes are in [`results/boxes_checked.csv`](results/boxes_checked.csv). The trained models and the full dataset are not here because they are too large.

## How to run it

### Recompute the numbers (no GPU, no photos needed)

```
pip install -r requirements.txt
python source/e1_e2_intervals.py
python source/e3_intervals.py
python source/e4_intervals.py
python source/e5_intervals.py
```

The tables and figures go to `results/recomputed/`. The E6 tables come from its two notebooks, which are saved here with their outputs. `e1_e2_intervals.py` downloads the dataset's small label file, so it needs internet.

### Train the models again (Google Colab)

1. In [Colab](https://colab.research.google.com), choose **File > Open notebook > GitHub** and paste this repository's address.
2. Open a notebook and choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells from top to bottom. The notebook downloads the photos and saves everything to a `deepweeds_results` folder in your Google Drive.

| Order | Notebook | Needs |
|---|---|---|
| 1 | `DeepWeeds_E1_E2.ipynb` | Nothing. Trains 24 models |
| 2 | `DeepWeeds_E3_background.ipynb` | The 24 models, and `results/boxes_checked.csv` renamed to `boxes.csv` |
| 3 | `DeepWeeds_E4_gradcam.ipynb` | The same as E3 |
| 4 | `DeepWeeds_E5_light.ipynb` | Nothing. Trains 24 more models |
| 5 | `DeepWeeds_E6a_networks.ipynb` | Nothing. A GPU is optional |
| 6 | `DeepWeeds_E6b_detection.ipynb` | `results/boxes_checked.csv`, copied to your `deepweeds_results` folder. A GPU is optional |
| Any time after 1 | `DeepWeeds_demo.ipynb` | The models from E1 and E2. Its text is in Bangla. No GPU needed |

The first notebook prints a quick H2 verdict from plain averages. Use the table above instead, which takes the uncertainty into account.

## Dataset and credit

The photos are from **DeepWeeds**: 17,509 photos of 8 weed species, plus photos with no target weed. It is at [github.com/AlexOlsen/DeepWeeds](https://github.com/AlexOlsen/DeepWeeds) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Olsen, A. et al. (2019). DeepWeeds: A Multiclass Weed Species Image Dataset for Deep Learning. *Scientific Reports* 9, 2058. https://doi.org/10.1038/s41598-018-38343-3

The box tool contains 240 of these photos. The example figures show some of them with boxes, heatmaps or colour changes added.

