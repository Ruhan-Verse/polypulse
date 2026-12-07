# How the polyp segmentation model works

This guide explains the training [notebook](../notebook/polyp_unet_hyperkvasir_colab.ipynb), the saved [model](../models/polyp_unet_final.pt), and what the PolypVision app shows. It uses simple terms so the training and results are easy to present.

## What the model does

The model looks at an endoscopy image and marks the pixels it thinks belong to a polyp. This is called **segmentation**. A detection box says roughly *where* something is; a segmentation mask traces its shape. PolypVision draws a green overlay and outline from that mask, then shows a box around each connected suspected region.

A doctor only uploads a photo or supplies a video feed. The app makes the mask automatically. The labeled masks used in the notebook are training and evaluation data; doctors do not need to provide them to use the app.

![PolypVision showing a green segmentation overlay on an uploaded endoscopy photo](images/polyp-analysis-example.png)

*Example of the app's output. The green area is the model's predicted polyp region. The “96%” shown in this example is a model score for that region, not proof that the diagnosis is 96% correct.*

## Why U-Net?

U-Net is designed to label each pixel of an image. Its first half gradually compresses the image to learn broader patterns, such as the appearance of surrounding tissue. Its second half expands that information back to the image size to locate the polyp. Connections between matching levels pass fine details across, helping the output follow edges rather than producing only a rough location.

The notebook uses a compact, four-level U-Net with 32 starting channels. That is a practical choice for Colab training and for later frame-by-frame inference. It is a sensible starting architecture, not a claim that no other model could perform better.

## Data and training, step by step

1. The notebook reads the **HyperKvasir segmented-images** dataset. It pairs each endoscopy image with its hand-labeled polyp mask by filename. The official collection has 1,000 image and mask pairs; the notebook prints the count it actually found and warns if it differs.
2. It randomly splits the paired data into **80% training, 10% validation, and 10% test** using seed 42. If all 1,000 official pairs are present, that means 800, 100, and 100 images. The training images teach the model; validation images help choose settings; test images are held back for final evaluation.
3. Images and masks are resized to **320 × 320 pixels**. RGB image values are divided by 255. Training images receive random flips, rotations, and small brightness and contrast changes so the model sees more variation. The corresponding mask is moved with the image.
4. The model produces one score per pixel. During training, it compares those scores with the labeled mask. The loss combines **binary cross-entropy**, which checks pixel decisions, and **soft Dice loss**, which rewards overlap with the complete polyp shape.
5. The notebook allows **up to 60 epochs** (passes through the training set), using batches of 8. It uses AdamW, a learning rate that can reduce when validation progress stalls, mixed precision on CUDA, and early stopping after 12 epochs without meaningful improvement. Therefore, setting 60 does not necessarily mean every run completes all 60.
6. After each epoch, it checks the validation images. It saves a new `best_unet.pt` only when validation Dice improves. The final checkpoint here records **epoch 56** as the best epoch. The complete epoch history is not included in this repository, so the exact stopping epoch cannot be confirmed from the saved files.
7. After selecting the best weights, the notebook tests several mask cutoffs from **0.30 to 0.70** on the validation set. The selected cutoff in the final checkpoint is **0.70**. It then evaluates once on the held-out test set and writes the final checkpoint, `polyp_unet_final.pt`.

## Results we can verify

| Item | Verified value | Meaning |
| --- | ---: | --- |
| Best saved epoch | 56 | The epoch whose weights had the best validation Dice. |
| Best validation Dice | 0.8700 (87.0%) | Average overlap on validation images at the notebook's 0.50 selection cutoff. |
| Final segmentation cutoff | 0.70 | A pixel is included in the displayed mask when its model score reaches this cutoff. |
| Test Dice and IoU | Not available in this repository | The notebook calculates and prints them, but its cell outputs and generated `metrics.json` were not saved here. |

**Dice** and **IoU** compare a predicted mask with a labeled mask. Higher is better; 1.0 means perfect overlap. The 87.0% figure is *validation Dice*, not general “accuracy,” not the held-out test score, and not a guarantee for a new patient. The app's region “confidence” is the average model score inside that predicted region. For example, 96% in the screenshot does **not** mean 96% clinical accuracy.

The random split can contain related images or frames. It is useful for development, but it does not prove performance on entirely new patients, hospitals, cameras, or video sequences. Those need separate evaluation before clinical use.

## What the notebook produces when run

The notebook writes these files under `/content/polyp_unet/` in Colab:

| Output | What it contains |
| --- | --- |
| `split_manifest.json` | The image and mask paths assigned to training, validation, and test. |
| `best_unet.pt` | The best saved model weights and training metadata. |
| `training_history.csv` | Per-epoch training and validation loss, Dice, validation IoU, and learning rate. |
| `metrics.json` | Chosen cutoff, held-out test Dice and IoU, test count, best epoch, and best validation Dice. |
| `polyp_unet_final.pt` | The best weights plus input size, channel count, epoch, validation Dice, and final cutoff. This is the file used by the app. |

It also displays a preview of image and mask pairs; prints dataset counts and epoch-by-epoch progress; plots training/validation loss and Dice; prints threshold comparisons and held-out test results; and shows three example test images alongside their ground-truth masks, probability maps, and predicted masks. These plots are displayed in Colab rather than saved as image files by the notebook. Only `polyp_unet_final.pt` was copied into this repository, so the other generated files are not available here.

## How the saved model powers the app

For each uploaded photo or video frame, the service converts the image to RGB, resizes it to 320 × 320, scales pixel values to 0–1, and runs the saved U-Net. It converts output scores to a mask using the saved 0.70 cutoff, scales the mask back to the original image size, removes tiny isolated regions, and draws the green overlay and region outlines with OpenCV. The interface shows the annotated image, suspected region count, region score, and inference time. FPS is shown for video, where repeated frames are processed.

The overlay helps a clinician inspect what the model noticed. It is an aid to review, not an independent diagnosis.
