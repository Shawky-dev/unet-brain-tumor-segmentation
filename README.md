# UNet for brain tumor segmentation

The UNet from the week 11 lab, trained on the Kaggle [brain tumor segmentation](https://www.kaggle.com/datasets/nikhilroxtomar/brain-tumor-segmentation) dataset. Everything is in `brain_tumor_unet.ipynb`. The step by step log of decisions is in `DECISIONS.md`.

**Result on the test set (307 images, never used for training or picking the epoch): IoU 0.588, Dice 0.688.**

The lab was keras. I rebuilt the same UNet in pytorch because the assignment asks for a Dataset and DataLoader, and so i could write the training loop by hand. "Fine-tune" here means training the lab's UNet on this dataset. There were no saved lab weights, and weights from color pet photos wouldn't help much on grayscale MRI.

## 1. Loading the dataset from kaggle

`kagglehub.dataset_download("nikhilroxtomar/brain-tumor-segmentation")` downloads it (312 MB). No API key is needed, so it runs on colab with no setup.

What's in it:
- 3064 images and 3064 masks with the same file names, so every image has a mask
- 3049 are 512x512, 15 are 256x256
- all grayscale
- masks only use 0 and 255, so this is binary segmentation
- the tumor is only **1.69%** of the pixels on average (min 0.10%, max 9.7%). no image is empty

![samples](figures/samples.png)
![tumor size](figures/tumor_size_hist.png)

## 2. Preprocessing

- resize to 256x256. that's half of 512 and 4x cheaper, and the smallest tumor is still ~65 px (it would be ~16 px at the lab's 128)
- bilinear resize for images, nearest for masks so the mask stays 0/1
- image / 255 → 0-1, mask > 127 → 0/1
- 1 input channel (grayscale), not 3 like the lab
- the whole dataset is loaded into memory once (~800 MB), so epochs don't read files again
- split with seed 42: **2451 train / 306 val / 307 test** (80/10/10). val picks the best epoch, test is used once at the end

## 3. Dataset and DataLoader

- `BrainTumorDataset` returns one `(image, mask)` pair as tensors of shape `(1, 256, 256)`
- on train it flips image and mask left-right together half the time, the same augmentation as the lab
- `DataLoader` with batch 8, only train is shuffled. 307 batches per epoch

## 4. IoU, and why not accuracy

IoU (intersection over union, also called Jaccard):

$$IoU = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}$$

It's the overlap between the predicted tumor and the real tumor, divided by everything either of them covers. 1 means perfect and 0 means no overlap.

Accuracy counts every correct pixel, and 98% of the pixels are background. I checked it on the val set: predicting **"no tumor anywhere" gets 98.35% accuracy and 0.00 IoU**. My trained model gets 99.0% accuracy, so accuracy barely separates a useless model from a working one. IoU leaves out the true negatives (the easy background), so it only goes up when the model actually finds the tumor.

I report Dice too ($\frac{2|P \cap G|}{|P| + |G|}$). It's close to IoU, but always a bit higher.

## 5. Training parameters and results

| setting | value | why |
|---|---|---|
| model | lab UNet, 64→1024 filters, dropout 0.3, 31.0M params | same as the lab, only 1 in / 1 out channel |
| image size | 256x256 | see preprocessing |
| batch size | 8 | fits my 4 GB laptop GPU too |
| epochs | 20 | same as the lab |
| optimizer | Adam, lr 1e-4 | sanity check: 0.93 IoU vs 0.91 for 1e-3 |
| loss | BCE + Dice | tested: plain BCE was much worse (below) |
| threshold | 0.5 | standard |
| augmentation | random left-right flip | same as the lab |

**Sanity check first:** I overfit 8 images. IoU was 0.00 at step 100 and 0.89 at step 300, so the model and loss can learn. At first I only ran 100 steps and it looked broken. It just needed more steps.

**Loss choice:** I ran a 3 epoch test with each loss (local GPU). Plain BCE reached val IoU 0.000 → 0.076 → 0.145; at epoch 1 it predicted no tumor at all. BCE + Dice reached 0.221 → 0.216 → 0.356, so I kept BCE + Dice.

**Full run (colab T4, ~2.8 min per epoch):**

![curves](figures/training_curves.png)

| epoch | train loss | val loss | val IoU | val Dice |
|---|---|---|---|---|
| 1 | 1.047 | 0.856 | 0.199 | 0.273 |
| 5 | 0.613 | 0.612 | 0.381 | 0.479 |
| 10 | 0.463 | 0.443 | 0.517 | 0.621 |
| 15 | 0.387 | 0.387 | 0.569 | 0.670 |
| 20 | 0.332 | 0.337 | **0.610** | **0.709** |

- best val IoU **0.6095** at epoch 20
- **test: IoU 0.588, Dice 0.688**, median IoU 0.672
- no overfitting: train and val loss drop together the whole way
- it's undertrained, though. val IoU was still climbing at epoch 20, so more epochs would probably help

## 6. The model on samples

Each row shows the input, the model's output and the expected output (ground truth).

Random test images:
![random](figures/predictions_random.png)

Best ones:
![best](figures/predictions_best.png)

Worst ones:
![worst](figures/predictions_worst.png)

96 of 307 test images are under IoU 0.5, and 25 have no overlap at all. Why the worst ones fail:
- row 1: blobs right next to the real tumor, but not on it
- row 2: it picks a small bright spot and misses the bigger, darker real tumor. It seems to treat "bright blob" as "tumor"
- row 3: a side-view scan with a tiny tumor (85 px). The model draws two big blobs elsewhere. With a tumor that small, one wrong blob already makes IoU 0

## Still not perfect

- 20 epochs isn't enough. val IoU was still going up
- the only augmentation is a flip. rotation or brightness changes might help the "bright blob" mistakes
- tiny tumors are the weak spot. a higher resolution might help, but it costs 4x the compute
- the BCE vs BCE + Dice test was only 3 epochs. plain BCE might catch up with much longer training
- one run with one seed, no error bars
- the 1-epoch smoke test, sanity tests and loss test ran on my local GTX 1650. the notebook outputs and every result above come from the colab T4 run

## How to run

1. open `brain_tumor_unet.ipynb` in colab
2. Runtime → Change runtime type → T4 GPU
3. Runtime → Run all (~1 hour on a T4). it installs `kagglehub` and downloads the data itself

Locally: `pip install -r requirements.txt`, then run the notebook (it needs a CUDA GPU to finish in a sane time).

## Files

```
README.md               this file
brain_tumor_unet.ipynb  the assignment notebook, with outputs from the colab run
unet_Week_11.ipynb      the lab notebook it's based on
DECISIONS.md            timeline of every decision and test
DEFENSE.md              likely questions + walkthrough of the code
figures/                plots saved by the notebook
requirements.txt
```
