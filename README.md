# Modest-fashion human parsing

Pipeline: raw images -> pseudo-masks -> manual fixes -> train -> inference.

## Setup
    pip install -r requirements.txt     # on Windows install torch with CUDA from pytorch.org

## 1) Pseudo-masks (automatic)
    python make_pseudo_masks.py --input raw_images --data data
Creates data/images, data/masks (ids), data/color_masks.

## 2) Manual correction (the real work)
Open images + color_masks in CVAT or Label Studio, fix hijab / abaya / hands / shoes / bag.
Use the exact colors from config.py. Export colored PNGs, then:
    python colors_to_ids.py --input fixed_color_masks --output data/masks
(Only fix images you actually review; the rest keep the pseudo-mask.)

## 3) Train
    python train.py --data data --epochs 40 --bs 4 --out runs/exp1
Aim for 300+ corrected images. bs 4 at 512px fits an RTX A3000 (6GB) with AMP.

## 4) Inference
    python infer.py --model runs/exp1/best --input test_images --output results
Output: original | mask | overlay.
