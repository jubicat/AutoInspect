# AutoInspect
Gultaj Seyid · Columbia University · Deep Learning for Computer Vision

How do input resolution and auxiliary boundary supervision affect binary vehicle damage segmentation? The model learns the union of six CarDD damage labels. It does not distinguish car parts, diagnose severity or estimate repair costs.

## Local demonstration
Use Python 3.12. Put the Kaggle output AutoInspect_Advanced.zip next to app.py without extracting it, or put D_best.pth, E_best.pth and F_best.pth there instead. The notebook below generates these files. Keep the model.py supplied here. Open a terminal in this directory.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m streamlit run app.py --server.address localhost

Select a permitted vehicle image. Compare all three models at threshold 0.50 and switch between E and F to see the overlays. The slider only affects the preview. E is the default because it has the highest validation IoU. The app uses CPU and loads the three trained state dictionaries locally. Inputs are resized to 256 for D or 512 for E/F. The latter logits are bilinearly resized to 256 before thresholding, matching evaluation. The overlay is resized to the uploaded image for display.

## Reproduction
Run AutoInspect.ipynb in a clean Kaggle GPU session with Internet enabled and [CarDD](https://www.kaggle.com/datasets/issamjebnouni/cardd) attached. Respect the [original data terms](https://cardd-ustc.github.io/). The notebook uses Kaggle packages and installs pycocotools if missing. Local requirements are for the demo. The initial eight-epoch setting controls A–C only. Keep all cells in order and allow at least 5 GiB of temporary disk for the 512 cache plus space for weights. Save all exported ZIPs before ending the session. The public notebook omits execution outputs and private images. Do not commit weights, archives or dataset files.

A uses BCE, B adds soft Dice, and C adds auxiliary boundary supervision. The second study uses twenty epochs, additional augmentation, separate learning rates, gradient clipping and cosine scheduling. D and E compare 256 and 512 inputs under this recipe. F adds a 17-parameter boundary head to E. Comparing B to D cannot isolate the effect of training duration.

## Results
The fixed split contains 2,816 training, 810 validation and 374 test images. Validation mean IoU selects the epoch. All scores are per-image means at 256 pixels with threshold 0.5. Boundary F1 measures the final mask with a two-pixel square tolerance. D–F reached their best validation IoU at epoch 19. E improved test IoU over D by 3.00 percentage points (paired bootstrap 95% interval 1.65 to 4.32). F exceeded E by 0.32 points (−0.56 to 1.22). Single-seed intervals describe image sampling only. Initial test results informed the follow-up design, so D–F are exploratory.

The D–F test aggregates, coverage groups and paired intervals were transcribed programmatically from notebook output at displayed precision. Image-level validation scores and histories come from the training exports. Grouping uses ground-truth union area relative to the entire image. The groups do not measure physical damage size. The original notebook regenerates per-image test CSVs in AutoInspect_Final.zip.
