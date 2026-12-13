# Partial Cross-Entropy Loss for Point-Supervised Segmentation of Remote Sensing Images

Can you train a land-cover segmentation model when only a handful of pixels in each image are labelled?

This is a self-directed practice project. I implemented a **partial (focal) cross-entropy loss** that learns only from labelled pixels, and tested how close point supervision gets to full-mask training on the [LoveDA](#dataset) aerial imagery dataset.

**In short:** with only **10 labelled points per image** the model reached **89%** of the mIoU of a model trained on full masks, and with **50 points** it reached **97%**. Focal loss (γ = 2) didn't improve the overall mIoU, but it did change which classes were predicted well.

All the code is in [`partial_ce_point_segmentation.ipynb`](partial_ce_point_segmentation.ipynb). The rest of this README is the write-up.

## Contents

- [Introduction](#introduction)
- [Dataset](#dataset)
- [Method](#method)
- [Experiment 1: Number of points per image](#experiment-1-number-of-points-per-image)
- [Experiment 2: Focal loss parameter γ](#experiment-2-focal-loss-parameter-γ)
- [Other observations](#other-observations)
- [Conclusion](#conclusion)
- [Limitations and future work](#limitations-and-future-work)
- [Running the code](#running-the-code)
- [References](#references)
- [Appendix: per-class IoU for all runs](#appendix-iou--of-each-class-for-all-runs)

## Introduction

The goal of this project is to train a segmentation model for remote sensing images when only a few pixels in each image are labelled (point labels) instead of a full mask. Drawing full masks takes a long time, while clicking a few points is fast. The problem is that most pixels then have no label, so the normal pixel-wise loss can't be used directly.

I implemented a partial cross-entropy loss that only uses the labelled pixels, tested it on the LoveDA dataset with simulated point labels, and ran two experiments: one on the number of points per image and one on the focal loss parameter γ.

## Dataset

I used **LoveDA** (Wang et al., 2021), a public land-cover segmentation dataset.

- **Download:** [Zenodo (record 5706578)](https://zenodo.org/records/5706578). The notebook downloads `Train.zip` and `Val.zip` from here automatically.
- **Official repository:** [github.com/Junjue-Wang/LoveDA](https://github.com/Junjue-Wang/LoveDA)
- **Paper:** [LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation](https://arxiv.org/abs/2110.08733) (NeurIPS 2021 Datasets and Benchmarks Track)
- **License:** CC BY-NC-SA 4.0 (non-commercial use). The dataset isn't included in this repo.

It contains 0.3 m resolution aerial images of 1024×1024 pixels from three cities in China, with 7 classes: background, building, road, water, barren, forest and agriculture. Pixels with value 0 are "no data" and are ignored in training and evaluation.

The test set labels aren't public, so I used the validation set as my test set and didn't use it to choose any settings. Because I trained on a free Colab GPU (T4), I took a random subset of 1000 training images and 500 validation images and resized them to 512×512. The classes aren't balanced: background is 35.3% of the training pixels, agriculture 20.4%, forest 16.1%, building 11.1%, water 6.4%, road 5.6% and barren 5.0%.

## Method

### Partial cross-entropy loss

The loss averages a focal cross-entropy term over the labelled pixels only:

$$\text{pfCE}=\frac{\sum_i \text{FL}(p_i, y_i)\,M_i}{\sum_i M_i},\qquad \text{FL}=-(1-p)^{\gamma}\log p$$

where $M_i$ is 1 if pixel *i* has a point label and 0 otherwise, and *p* is the predicted probability of the true class. When γ = 0 the focal loss is just normal cross-entropy, so the same code covers both the plain partial CE and the focal version.

Some notes on the implementation:

- Pixels without a label are multiplied by 0, so they don't affect the loss or the gradients.
- I divide by the number of labelled pixels and not by the total number of pixels. This keeps the loss at a similar scale whether there are 10 points or a full mask, so the same learning rate can be used in all runs.
- If a batch has no labelled pixels, the loss is 0 instead of dividing by zero.

To check the loss, I compared it with PyTorch's `F.cross_entropy`. With all pixels labelled and γ = 0 the values are the same, with sparse labels it matches `F.cross_entropy` with `ignore_index`, and unlabelled pixels get exactly zero gradient.

```python
class PartialFocalCE(nn.Module):
    def forward(self, logits, target):
        labeled = target != self.ignore_index                    # M_labeled
        logp = F.log_softmax(logits.float(), dim=1)
        logp_y = logp.gather(1, target.masked_fill(~labeled, 0).unsqueeze(1)).squeeze(1)
        loss = -logp_y                                           # cross-entropy per pixel
        if self.gamma:                                           # focal weight (1 - p)^gamma
            loss = loss * (1 - logp_y.exp()).clamp(min=1e-6).pow(self.gamma)
        m = labeled.float()
        return (loss * m).sum() / m.sum().clamp(min=1)
```

### Simulating point labels

LoveDA has full masks, so I simulated point labels by keeping a few random pixels from each mask and setting all other pixels to "ignore". For each image I shuffled the valid pixels once with a fixed seed, and a run with *n* points uses the first *n* pixels in that order. This means the 10-point set is part of the 50-point set, and so on, so the only difference between runs is how many points there are.

Table 1 shows how sparse this is. With 10 points, fewer than half of the images that contain a road get even one point on a road.

| Points per image (% of pixels) | Backgr. | Build. | Road | Water | Barren | Forest | Agric. |
|---|---|---|---|---|---|---|---|
| 10 (0.004%) | 84.8 | 52.7 | 41.8 | 47.6 | 51.3 | 58.9 | 81.5 |
| 50 (0.019%) | 95.1 | 75.3 | 76.8 | 81.5 | 76.0 | 83.6 | 92.0 |
| 200 (0.076%) | 98.1 | 87.6 | 94.7 | 94.6 | 90.2 | 93.7 | 96.1 |
| 1000 (0.381%) | 99.6 | 96.0 | 98.8 | 99.1 | 97.7 | 97.9 | 98.5 |

*Table 1. Percentage of training images containing a class that get at least one point of that class.*

![Point labels](figures/point_labels.png)

*Figure 1. A training image, its full mask, and the simulated point labels with 10 and 1000 points.*

### Model and training

I used a U-Net with a ResNet-34 encoder pre-trained on ImageNet, from the [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) library. A pre-trained encoder helps when there are very few labels because it already knows basic features like edges and textures. All runs used the same settings (Table 2), so only the number of points and γ change between runs.

| Setting | Value |
|---|---|
| Input | 512×512 RGB images, ImageNet normalisation |
| Augmentation | Random 90° rotations and horizontal flips (same transform for image and labels) |
| Optimiser | AdamW, learning rate 5e-4, weight decay 1e-4, polynomial learning rate decay |
| Training | 20 epochs, batch size 8, mixed precision |
| Hardware | Google Colab, T4 GPU (about 10 minutes per run) |
| Seed | One seed (0) for all runs |

*Table 2. Training settings used for all runs.*

### Evaluation

I evaluated every model on the full masks of the 500 test images, not only on points. I report the IoU of each class and the mean IoU (mIoU). Each model is evaluated after its last epoch.

## Experiment 1: Number of points per image

**Purpose.** To see how many points are needed and how close point labels get to training with full masks.

**Hypothesis.** More points should give a higher mIoU, but the improvement should get smaller as more points are added. Since the encoder is pre-trained and neighbouring pixels usually belong to the same class, a few hundred points per image should be enough to get close to the full-mask result. Small and rare classes should suffer the most when there are few points.

**Process.** I trained with 10, 50, 200 and 1000 points per image (γ = 0), and one model with full masks as an upper bound. Everything else was kept the same.

**Results.** Table 3 and Figures 2 and 3 show the results.

| Labels | % of pixels | mIoU (%) | % of full-mask mIoU |
|---|---|---|---|
| 10 points | 0.004 | 42.61 | 89.3 |
| 50 points | 0.019 | 46.14 | 96.8 |
| 200 points | 0.076 | 47.10 | 98.8 |
| 1000 points | 0.381 | 47.88 | 100.4 |
| Full mask | 100 | 47.69 | 100 |

*Table 3. Test mIoU for different numbers of points (γ = 0).*

![mIoU vs density](figures/miou_vs_density.png)

*Figure 2. mIoU against the number of points per image (log scale) for γ = 0 and γ = 2. The dashed line is the full-mask model. ("val" in the plots is the validation split, used here as the test set.)*

![Per-class IoU vs density](figures/per_class_vs_density.png)

*Figure 3. IoU of each class against the number of points (γ = 0). Dotted lines show the full-mask model.*

**Discussion.** The results agree with the hypothesis. mIoU goes up with more points but levels off quickly. Going from 10 to 50 points adds 3.5 mIoU, while going from 200 to 1000 points adds less than 1. With 50 points (0.019% of the pixels) the model reaches 97% of the full-mask mIoU.

Buildings and roads gained the most from extra points (+13.2 and +9.9 IoU from 10 to 1000 points). These are small or thin objects, and with 10 points many images get no point on them at all (Table 1). Their biggest jump is between 10 and 50 points, which is where their point coverage goes from about half to about three quarters. Water and forest hardly changed, probably because they're easy to recognise from colour and texture. Barren was the worst class in every run (19–24 IoU). It looks similar to bare fields and background, and it's also the lowest class in the LoveDA paper.

The full-mask model didn't beat the 1000-point model (47.7 vs 47.9). I think there are two reasons. First, neighbouring pixels are very similar, so after a certain number of points extra labels don't add much new information. Second, the mIoU was still increasing at epoch 20 in all runs (Figure 6), so the models weren't fully trained and couldn't make use of the extra labels. The 0.2 difference is also smaller than the noise between runs (see Other observations).

## Experiment 2: Focal loss parameter γ

**Purpose.** The loss puts a focal term inside the partial cross-entropy, so I wanted to check whether that focal part actually helps compared to plain partial cross-entropy.

**Hypothesis.** Focal loss with γ = 2 gives less weight to pixels that are already predicted correctly with high confidence, which are mostly from the large classes. So I expected it to help the rare and difficult classes, especially with few points. On the other hand, with very few points the model may learn them quickly, and focal loss would then make the training signal even smaller, which could make the results worse.

**Process.** I trained with γ = 0 and γ = 2 for each number of points (the γ = 0 runs are the same as in Experiment 1). Everything else was kept the same. The training loss values can't be compared between γ values because focal loss changes the scale of the loss, so I only compare test results.

**Results.** Table 4 and Figures 4 and 5 show the results.

| Points | mIoU γ=0 | mIoU γ=2 | Δ mIoU | Δ road | Δ building | Δ water | Δ backgr. |
|---|---|---|---|---|---|---|---|
| 10 | 42.61 | 41.77 | −0.83 | +6.0 | +1.7 | −8.9 | −1.5 |
| 50 | 46.14 | 46.80 | +0.66 | +1.5 | +2.9 | −1.7 | −0.4 |
| 200 | 47.10 | 46.20 | −0.90 | +1.1 | +1.2 | −1.1 | −1.4 |
| 1000 | 47.88 | 47.15 | −0.73 | +2.4 | −2.3 | −1.0 | −1.3 |
| Mean | 45.93 | 45.48 | −0.45 | +2.8 | +0.9 | −3.2 | −1.2 |

*Table 4. Effect of focal loss (γ = 2 minus γ = 0), in IoU points, for some of the classes. All classes are shown in Figure 4 and the Appendix.*

![Focal loss effect per class](figures/focal_delta.png)

*Figure 4. Change in IoU for each class when using focal loss (γ = 2 minus γ = 0). Blue means focal loss helped and red means it made the class worse.*

**Discussion.** Focal loss didn't improve the mIoU. The differences are −0.8, +0.7, −0.9 and −0.7 (mean −0.45). They go in both directions and are all smaller than the variation I saw within a single run (about 1 point), so I can't say that γ = 2 is better or worse overall.

Looking at the individual classes is more interesting. Road IoU went up for all four numbers of points (+6.0 with 10 points), while water and background went down for all four (water −8.9 with 10 points). This fits how focal loss works: roads are hard and get more weight, while water is easy and gets less. In Figure 5, the 10-point model with γ = 2 predicts large areas of water that are actually vegetation or shadow. So focal loss mainly moves accuracy from easy classes to hard classes, and the total stays about the same. For this setup I would use plain partial cross-entropy (γ = 0), unless roads were the most important class.

![Qualitative predictions](figures/qualitative.png)

*Figure 5. Predictions on test images: ground truth, the full-mask model, 1000 points (γ = 0), 10 points (γ = 0) and 10 points (γ = 2).*

## Other observations

- My full-mask model reached 47.7 mIoU. The LoveDA paper reports 47.84 mIoU for U-Net with a ResNet-50 encoder on its test set. My setup is different (different split, lower resolution, smaller encoder), so this is only a rough check, but it suggests the training pipeline works as expected.
- I used only one seed. The full-mask model's mIoU went from 46.6 at epoch 10 to 45.6 at epoch 15 and then to 47.7 at epoch 20, so differences below about 1 point are probably noise. This matters for Experiment 2, but not for the main trend in Experiment 1, where the spread is about 5 points.
- The mIoU was still increasing at epoch 20 (Figure 6), so longer training would probably give higher numbers.

![Training curves](figures/training_curves.png)

*Figure 6. Test mIoU during training, measured every 5 epochs. Solid lines: γ = 0, dashed lines: γ = 2.*

## Conclusion

Partial cross-entropy works well with point labels. With 10 points per image the model reached 89% of the full-mask mIoU, and with 50 points it reached 97%. Using more than about 50 points per image helped only a little in my setup. The classes that needed more points were small and thin objects such as buildings and roads. Focal loss with γ = 2 didn't improve the overall result: it helped roads but made water and background worse.

## Limitations and future work

**Limitations.** I used only one seed, a subset of the data at half resolution, and only 20 epochs. I didn't tune the hyperparameters for each setting. The simulated points are random, while real annotators would usually click in the middle of objects and avoid edges.

**Future work.** Run more seeds to measure the noise properly; train for longer; try class-balanced point sampling so that every class in an image gets points; use the unlabelled pixels with semi-supervised methods such as pseudo-labels; and try test-time augmentation, ensembles, and other γ values or class weights.

## Running the code

1. Open [`partial_ce_point_segmentation.ipynb`](partial_ce_point_segmentation.ipynb) in [Google Colab](https://colab.research.google.com/) and pick a **T4 GPU** runtime.
2. Click *Runtime → Run all*.

The first run downloads LoveDA (~6.4 GB) from Zenodo and caches a 512 px subset on Google Drive. Each finished training run is also saved to Drive, so if Colab disconnects, *Run all* picks up where it stopped. The full grid (9 runs) fits in a free Colab session.

To run locally instead, install `torch`, `segmentation-models-pytorch`, `numpy`, `pandas`, `matplotlib`, `pillow` and `tqdm`. Data and results then go to `./pfce_loveda/`.

## References

- Wang, J., Zheng, Z., Ma, A., Lu, X. and Zhong, Y. (2021). [LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation](https://arxiv.org/abs/2110.08733). NeurIPS Datasets and Benchmarks Track.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollár, P. (2017). [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). ICCV.
- Ronneberger, O., Fischer, P. and Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). MICCAI.

## Appendix: IoU (%) of each class for all runs

| Run | mIoU | Backgr. | Build. | Road | Water | Barren | Forest | Agric. |
|---|---|---|---|---|---|---|---|---|
| 10 pts, γ=0 | 42.6 | 47.1 | 42.1 | 39.8 | 65.2 | 19.1 | 40.3 | 44.5 |
| 50 pts, γ=0 | 46.1 | 51.1 | 48.3 | 47.9 | 63.7 | 21.0 | 40.7 | 50.4 |
| 200 pts, γ=0 | 47.1 | 52.4 | 50.5 | 48.7 | 64.7 | 20.3 | 41.7 | 51.4 |
| 1000 pts, γ=0 | 47.9 | 51.8 | 55.3 | 49.7 | 61.4 | 24.2 | 42.3 | 50.5 |
| Full mask | 47.7 | 50.9 | 53.2 | 49.4 | 64.1 | 23.9 | 41.5 | 50.7 |
| 10 pts, γ=2 | 41.8 | 45.6 | 43.9 | 45.8 | 56.3 | 21.2 | 36.7 | 42.9 |
| 50 pts, γ=2 | 46.8 | 50.7 | 51.2 | 49.3 | 61.9 | 26.5 | 38.8 | 49.2 |
| 200 pts, γ=2 | 46.2 | 51.1 | 51.7 | 49.8 | 63.6 | 21.3 | 35.5 | 50.4 |
| 1000 pts, γ=2 | 47.2 | 50.5 | 53.0 | 52.2 | 60.4 | 20.3 | 43.0 | 50.7 |

## License

Code: [MIT](LICENSE). The LoveDA dataset has its own license (CC BY-NC-SA 4.0).
