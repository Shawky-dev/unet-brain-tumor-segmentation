# DEFENSE

#### Likely questions

1. **Why IoU and not accuracy?**
the tumor is ~1.7% of the pixels. predicting "no tumor" everywhere gets 98.35% accuracy on val but IoU 0. IoU ignores the easy background, so it only goes up when the model actually finds the tumor.

2. **Why pytorch when the lab is keras?**
the assignment asks for a dataset and dataloader, which is pytorch. i rebuilt the lab's exact UNet (64 to 1024 filters, dropout 0.3, maxpool, transposed conv), only changed input to 1 channel and output to 1 channel + sigmoid.

3. **What does "fine-tune" mean here?**
i took the lab's UNet and trained it on the brain tumor data. there were no saved lab weights, and pets weights (color photos, 3 classes) wouldn't help much on grayscale MRI.

4. **Why BCE + Dice loss?**
i tested it. after 3 epochs plain BCE had val IoU 0.145 (and 0.000 after epoch 1, it predicted nothing), BCE + Dice had 0.356. dice only looks at the tumor overlap so the tiny foreground can't be ignored.

5. **Why 256x256?**
originals are 512. 256 is 4x cheaper and the smallest tumor (0.1% of the image) is still ~65 pixels. at the lab's 128 it would be ~16 pixels.

6. **What did you get, and does it overfit?**
test IoU 0.588, Dice 0.688 (best val IoU 0.610 at epoch 20). no overfitting, train and val loss go down together, it's actually undertrained since val IoU was still climbing at epoch 20. split was 80/10/10 with seed 42, test used once at the end.

7. **What was the sanity check for?**
overfit 8 images. if the model can't memorize 8 images, the model or loss is broken. at 100 steps it stayed at IoU 0, at 300 steps it got to 0.89 (0.93 locally), so 100 was just too short.

8. **What are the skip connections for?**
the encoder shrinks the image to find *what* is there, but loses *where*. the skips glue the high-res encoder features onto the decoder so it can draw sharp tumor borders.

#### How the code works, cell by cell

- **setup:** install kagglehub, imports, one settings cell (seed, size, batch, epochs, lr, threshold), fix seeds
- **load:** `kagglehub.dataset_download` gets images/ and masks/, check every image has a mask with the same name
- **look at data:** count sizes, color modes, mask values, how much of each mask is tumor. histogram + a few samples
- **preprocessing:** `load_image_and_mask` resizes to 256 (nearest for masks), scales image to 0-1, mask to 0/1. load everything into two numpy arrays once
- **split:** shuffle indexes, cut 80/10/10
- **dataset:** `BrainTumorDataset` returns one (image, mask) as tensors `(1, 256, 256)`, flips both left-right half the time on train
- **dataloader:** batches of 8, only train shuffles
- **IoU cell:** `iou_score`, `dice_score`, `pixel_accuracy`, then the "predict all background" demo showing high accuracy and 0 IoU
- **model:** `double_conv` = conv relu conv relu. `UNet` = 4 down blocks + bottleneck + 4 up blocks with skip connections, 1x1 conv to 1 channel
- **loss:** BCE (on logits) + (1 - soft dice)
- **train / eval:** `train_one_epoch` does forward, loss, backward, step per batch. `evaluate` thresholds at 0.5 and averages IoU and Dice per image
- **sanity check:** 300 steps on 8 images, IoU should go near 1
- **training:** 20 epochs, keep the weights with the best val IoU
- **curves:** train/val loss + val IoU/Dice per epoch
- **test:** load the best weights, score the test set once
- **predictions:** input / model output / expected output for random, best and worst test images
