# AutoInspect
**Vehicle damage segmentation with a ResNet34 U-Net**  
Gultaj Seyid · Deep Learning for Computer Vision · Columbia University

How much do higher resolution and explicit boundary supervision help a model outline vehicle damage? I trained six configurations on CarDD and built a [Streamlit demo](app.py) that overlays the predicted mask on a vehicle photo.

**Higher resolution produced the clearest gain.** Increasing the input from 256 to 512 pixels improved mean test IoU by 3.00 percentage points under matched training settings. For the 46 images where annotated damage covered less than 5% of the frame, the observed gain was 8.08 points. Adding boundary supervision at 512 pixels produced a smaller, uncertain change.

[Training notebook](notebooks/AutoInspect.ipynb) · [Network](src/model.py) · [Run the demo](#run-the-demo) · [Test results](results/metrics/test_summary.csv)

![Mean test IoU by annotated damage coverage for configurations D, E and F](results/figures/area_analysis.png)

## What the model learns

The network predicts one binary mask per photo by combining the six CarDD damage categories. All encoder layers are fine-tuned. Each decoder block upsamples its input and concatenates the matching encoder features.

```mermaid
flowchart TD
    A[RGB image] --> B[ResNet34 encoder]
    B --> C[U-Net decoder with skip connections]
    C --> D[Damage logits]
    C --> E[Auxiliary boundary logits in C and F]
    D --> F[Damage loss]
    E --> G[Boundary loss]
    F --> H[Training objective]
    G --> H
    D --> I[Thresholded damage mask]
```

For C and F, a 1×1 convolution adds 17 trainable parameters. Its target is the difference between a 3×3 dilation and erosion of the ground-truth mask. The auxiliary loss is 0.3 times the sum of binary cross-entropy and soft Dice loss on this boundary. At inference, only the damage logits determine the mask.

## Test results

Scores are mean per-image percentages on 374 test images. The checkpoint for each run maximized validation IoU. All predictions use a 256×256 evaluation grid and a probability threshold of 0.50. For 512-pixel inputs, logits are resized before thresholding.

| Run | Input | Objective | IoU | Dice | Precision | Recall | Boundary F1 |
|---|---|---|---:|---:|---:|---:|---:|
| A | 256 | BCE | 60.22 | 71.28 | 71.44 | 76.96 | 40.46 |
| B | 256 | BCE + Dice | 62.83 | 73.54 | 73.49 | 80.28 | 45.55 |
| C | 256 | B + boundary | 60.83 | 71.98 | 68.82 | 83.56 | 44.60 |
| D | 256 | BCE + Dice | 68.40 | 78.55 | 78.36 | 83.20 | 55.20 |
| E | 512 | BCE + Dice | 71.41 | 81.22 | **81.10** | 84.94 | 59.73 |
| F | 512 | E + boundary | **71.73** | **81.34** | 80.98 | **85.82** | **60.23** |

A–C ran for eight epochs. D–F ran for twenty with stronger augmentation, differential learning rates, gradient clipping and cosine scheduling. Compare D with E to study resolution and E with F to study the auxiliary head. Several settings changed between B and D.

| Comparison | Mean IoU difference | Paired 95% bootstrap interval |
|---|---:|---:|
| E minus D | +3.00 pp | +1.65 to +4.32 pp |
| F minus E | +0.32 pp | −0.56 to +1.22 pp |

The [bootstrap intervals](results/metrics/paired_bootstrap.csv) describe variation across images for one training seed. The interval for F minus E includes zero. E is the demo default because it had the highest [validation IoU](results/metrics/advanced_summary.csv). The initial test results informed the follow-up experiments, so the D–F comparisons are exploratory.

## Run the demo

Use Python 3.12 or 3.13. The demo runs locally on CPU.

**1. Download the weights.** Download [AutoInspect_Advanced.zip](https://github.com/jubicat/AutoInspect/releases/download/v1.0/AutoInspect_Advanced.zip) (about 254 MB) from the [Releases page](https://github.com/jubicat/AutoInspect/releases/tag/v1.0). It contains the D, E and F checkpoints. Place it beside app.py **without extracting it**. Alternatively, put D_best.pth, E_best.pth and F_best.pth directly beside app.py. Weights are excluded from Git. To regenerate them yourself, follow [Reproduce training](#reproduce-training).

**2. Install and run.**

```bash
git clone https://github.com/jubicat/AutoInspect.git
cd AutoInspect
# download AutoInspect_Advanced.zip into this folder (see step 1), for example:
curl -L -O https://github.com/jubicat/AutoInspect/releases/download/v1.0/AutoInspect_Advanced.zip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

Upload a JPG, PNG or WebP photo. Leave the threshold at 0.50 for comparison with the reported protocol. Switch between E and F to inspect the overlay, or compare the three binary masks. The slider affects only the current preview. Download the overlay or the mask from the inspection tab.

## Reproduce training

1. Import [AutoInspect.ipynb](notebooks/AutoInspect.ipynb) into a fresh Kaggle session. Attach [CarDD](https://www.kaggle.com/datasets/issamjebnouni/cardd) and review the [original dataset terms](https://cardd-ustc.github.io/).
2. Enable Internet for pretrained weights and a CUDA GPU. Allow at least 5 GiB of temporary space for the 512-pixel cache plus room for checkpoints.
3. Run the cells in order. The notebook checks 2,816 training, 810 validation and 374 test images. Keep image previews private.
4. Download AutoInspect_results.zip for A–C, AutoInspect_Advanced.zip for the D–F demo weights, and AutoInspect_Final.zip for the D–F weights and per-image test scores.

The notebook uses the Kaggle environment. The local requirements file covers the demo. D–F test tables in this repository preserve the displayed notebook precision.

## Limitations

[Coverage groups](results/metrics/coverage.csv) measure the fraction of the image inside the annotated mask. Camera framing affects this fraction. It does not measure physical damage severity. The dataset contains annotated damage in every image, so the evaluation does not establish the false-positive rate on undamaged cars. The demo cannot estimate repair costs or determine vehicle safety.
