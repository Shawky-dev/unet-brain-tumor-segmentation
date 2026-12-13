# DECISIONS

#### 1. What the assignment wants
- **Deliverables:** load from kaggle, preprocessing, dataset + dataloader, IoU definition + why not accuracy, training params + IoU results, predictions (input / output / expected)
- **Lab notebook:** `unet_Week_11.ipynb`, keras UNet on oxford pets, 128x128, adam, 20 epochs, random flip, 3 class softmax

#### 2. Keras vs pytorch
- **Problem:** the lab is keras, but the assignment asks for "dataset and dataloader", which is pytorch wording
- **Decision:** rebuild the lab's exact UNet in pytorch (same filters 64 to 1024, same dropout 0.3, same maxpool + transposed conv)
- **Why:** i get a real `Dataset` and `DataLoader`, and i write the training loop by hand so every step is visible
- **Assumed:** "fine-tune" here means train the lab's UNet on the new dataset. there are no saved lab weights to start from, and pets weights wouldn't help on grayscale MRI anyway

#### 3. Downloading the data
- **Options:** kaggle CLI (needs an API key in `kaggle.json`) or `kagglehub`
- **Decision:** `kagglehub.dataset_download(...)`
- **Why:** it worked here with no key at all, so the notebook runs on colab with zero setup. 312 MB download

#### 4. Looking at the data first
- **Count:** 3064 images, 3064 masks, same file names, so every image has its mask
- **Sizes:** 3049 are 512x512, 15 are 256x256 → have to resize anyway
- **Mode:** all grayscale (`L`), so 1 input channel, not 3 like the lab
- **Mask values:** only 0 and 255 → binary, 1 output channel + sigmoid instead of 3 class softmax
- **Class balance:** tumor is 1.69% of pixels on average (min 0.10%, max 9.7%), no empty masks
- **What this means:** predicting "no tumor" everywhere already gets 98.35% pixel accuracy on val with IoU 0. accuracy is useless here

#### 5. Preprocessing
- **Image size:** 256x256. half of 512, 4x fewer pixels, tumors still visible (avg tumor ~1100 px at 256). lab used 128 but tumors that are 0.1% of the image would be ~16 px at 128
- **Resize:** bilinear for images, nearest for masks so the mask stays 0/1
- **Scale:** image / 255 → 0-1, mask > 127 → 0/1
- **Memory:** whole dataset at 256 is ~800 MB float32, so i load it all once instead of reading files every epoch
- **Checked:** tumor fraction after resize is still 0.0169, same as before

#### 6. Split
- **Decision:** shuffle with seed 42, 80/10/10 → 2451 train, 306 val, 307 test
- **Why:** val picks the best epoch, test is only touched once at the end so its number is honest
- **Augmentation:** random left-right flip on train only, same as the lab

#### 7. First smoke test (1 epoch, local GTX 1650)
- **Why:** check the whole notebook runs before spending an hour on training
- **Result:** runs top to bottom, 31.0M params, output shape matches mask shape. after 1 epoch val IoU 0.185, test IoU 0.172, but test pixel accuracy is already 0.983 → again shows accuracy lies
- **Problem:** the sanity check (overfit 8 images) stayed at IoU 0.000 for all 100 steps

#### 8. Fixing the sanity check
- **Predicted:** it should reach high IoU on 8 images, if not something is broken
- **Checked first:** maybe the lr (1e-4) is too low, the lab used adam's default 1e-3
- **Tried:** 300 steps at both lrs
- **Result:** lr 1e-4 → IoU 0.00 at step 100, 0.50 at 150, 0.93 at 300. lr 1e-3 → 0.00 at 100, 0.59 at 150, 0.91 at 300
- **What was wrong:** nothing in the model, 100 steps was just too short. both lrs need ~120 steps to get past "predict all background"
- **Decision:** keep lr 1e-4 (ended a bit higher and smoother), sanity check now runs 300 steps

#### 9. Loss: plain BCE vs BCE + Dice
- **Why test it:** tumor is only 1.7% of pixels, so plain BCE can get a low loss by predicting background everywhere. wanted numbers before picking the fancier loss
- **Setup:** same model, lr 1e-4, seed 42, 3 epochs each, local GTX 1650 (~273s per epoch)
- **BCE only:** val IoU 0.000 → 0.076 → 0.145
- **BCE + Dice:** val IoU 0.221 → 0.216 → 0.356
- **Result:** after 3 epochs BCE + Dice is ~2.5x better on IoU. epoch 1 of plain BCE literally predicted nothing (IoU 0, Dice 0)
- **Decision:** BCE + Dice for the real run
- **Still not perfect:** only 3 epochs, plain BCE might catch up with a lot more training, didn't have the GPU time to check

#### 10. Moving the full run to colab
- **Problem:** full run on my GTX 1650 was ~4.6 min per epoch, ~1h45 total
- **Decision:** stopped it after ~5 epochs and ran the same notebook top to bottom on a colab T4
- **Result:** T4 was ~2.8 min per epoch, ~1h for everything. all numbers below are from that colab run, the notebook outputs are the colab ones
- **Checked:** colab gave the exact same data numbers (3064 pairs, 0.0169 tumor, 98.35% "all background" accuracy), so the pipeline behaves the same there

#### 11. Full training run (colab T4, 20 epochs)
- **Predicted:** val IoU around 0.5-0.6, since after 3 epochs it was already 0.36 and still climbing fast
- **Sanity check:** IoU 0.00 at step 100, 0.89 at step 300 → model can learn
- **Result:** val IoU 0.199 at epoch 1 → 0.517 at epoch 10 → 0.6095 at epoch 20 (best, val Dice 0.709)
- **Test set (best epoch, used once):** IoU 0.588, Dice 0.688, median IoU 0.672
- **Accuracy on the same test set:** 0.990. compare with 0.983 for predicting nothing. accuracy moves 0.7 points, IoU moves from 0 to 0.59
- **Overfit or underfit:** no overfitting, train and val loss go down together the whole time (0.332 vs 0.337 at the end). val IoU was still going up at epoch 20, so it's undertrained, more epochs would probably help
- **Bumps:** epoch 11-12 and 18 dipped (0.596 → 0.551 at 18), then recovered. normal noise with batch 8 and dropout

#### 12. Bad predictions
- **How many:** 96 of 307 test images under IoU 0.5, 25 at IoU 0 (no overlap at all)
- **Worst 1:** model draws blobs right next to the real tumor but not on it → right area, wrong spot
- **Worst 2:** model picks a small bright spot at the top and misses the bigger, darker real tumor → it seems to have learned "bright blob = tumor"
- **Worst 3:** side view scan with a tiny tumor (85 px), model predicts two big blobs somewhere else → tiny tumors are the hardest, one wrong blob makes IoU 0
- **What might fix it:** more epochs (still improving), more augmentation (rotation, brightness), maybe higher resolution for the tiny ones. didn't try, no time on the GPU
