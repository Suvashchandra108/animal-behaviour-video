# animal-behaviour-video

**Recognising giraffe behaviour from drone video: does motion matter, and do the
results hold on videos the model has never seen?**
Frozen DINOv2 and CLIP features on the KABR drone dataset, four ways of using
time, a fair leakage test, zero-shot CLIP from the ethogram, and an efficiency
study. Everything runs on a 4-core laptop CPU.

New to the topic? Read the **[beginner's guide](docs/GUIDE.md)** first.

![Models on new videos](figures/models.png)

## The question

Ecologists measure welfare and habitat use through **time budgets**: how long an
animal spends feeding, moving or watching for danger. Drones now record far more
video than anyone can label by hand. This project asks four practical questions
about automating that, with small models on top of frozen foundation features:

1. Is one frame enough, or does **motion** carry the behaviour?
2. How much do scores drop when tested on **new videos** instead of a random split of clips?
3. Can **zero-shot CLIP**, given only the behaviour names or ethogram-style descriptions, replace labelled data?
4. How few frames per clip can we embed (**cost**) before accuracy drops?

## Setup

* **Data:** [KABR](https://huggingface.co/datasets/imageomics/KABR) (Kholiavchenko et al., WACV workshops 2024),
  giraffe mini-scenes: 400x300 crops that follow one animal, with a behaviour label for every frame.
  Four giraffe behaviours occur: Head Up, Walk, Browse, Run.
* **Clips:** every 2nd frame, windows of 16 such frames (about 1 s), stride 8, single-label windows only.
  5,019 training clips from 60 drone sessions, 1,646 test clips from **20 different sessions** (official split).
  Run is rare: 56 training clips.
* **Features:** DINOv2 ViT-S/14 on every embedded frame, CLIP ViT-B/16 on every 8th raw frame. Both frozen.
* **Models:** logistic regression on the middle frame, the clip mean, or the mean plus a motion descriptor
  (std and mean absolute frame-to-frame change); a 100k-parameter temporal ConvNet over the 16 frames;
  a fusion of DINOv2 motion features with CLIP.
* **Scores:** macro-F1 (each behaviour counts equally) and balanced accuracy. 95% intervals come from a
  bootstrap over **test videos**, and model comparisons use a paired video bootstrap.
* **No tuning on the test set:** the temporal ConvNet's early stopping and the fusion model's regularisation
  are chosen on 12 held-out *training* videos.

## Results

### 1. Motion matters; a fancier temporal model does not beat a cheap motion descriptor

| Model (test = 20 new videos) | Macro-F1 | 95% CI | Walk | Head Up | Browse | Run |
|---|---|---|---|---|---|---|
| linear: middle frame | 0.43 | 0.33 to 0.53 | 0.64 | 0.60 | 0.44 | 0.06 |
| linear: mean of 16 frames | 0.44 | 0.34 to 0.55 | 0.67 | 0.61 | 0.44 | 0.02 |
| **linear: mean + motion** | **0.51** | 0.41 to 0.60 | 0.78 | 0.69 | 0.48 | 0.08 |
| temporal ConvNet | 0.49 | 0.40 to 0.63 | 0.73 | 0.66 | 0.54 | 0.04 |
| linear: CLIP (frame average) | 0.45 | 0.36 to 0.50 | 0.69 | 0.65 | 0.31 | 0.17 |
| **fusion: DINOv2 motion + CLIP** | **0.54** | 0.45 to 0.64 | 0.83 | 0.72 | 0.51 | 0.11 |

* Adding motion to the same frames gains **+0.08 macro-F1** over one frame (paired 95% CI +0.05 to +0.12)
  and +0.07 over a plain average. Averaging frames alone gains nothing: the gain is from *change over time*.
* The temporal ConvNet is not better than the three-statistic motion descriptor (difference -0.17 to +0.08):
  with 5,000 clips, a small hand-made summary is as good as a learned one.
* Fusing DINOv2 motion with CLIP appearance is the best model (+0.03 over mean+motion; paired CI +0.00 to +0.19,
  better in 98% of resamples). It is a modest gain on 20 test videos, so read it as promising, not settled.

![Confusion matrix](figures/confusion.png)

**Where it fails.** Browse and Head Up are confused about a quarter of the time: both are a standing giraffe,
and the difference is whether the head is in the foliage. Run is predicted as Walk 92% of the time: with
56 training clips, running looks like fast walking. Both point to what is needed next (see below).

### 2. Random clip splits overstate accuracy

Same pool of clips, same model, five splits each, only the way clips are split differs:

| Split | Macro-F1 (mean +- sd) | Balanced accuracy |
|---|---|---|
| by video (honest) | 0.60 +- 0.02 | 0.60 |
| at random (leaky) | 0.75 +- 0.02 | 0.88 |

![Leakage](figures/leakage.png)

Neighbouring clips overlap and share the animal, the light and the ground, so a random split puts near-copies
in train and test. Balanced accuracy jumps from 0.60 to 0.88. Any behaviour result should say how it was split.

### 3. Zero-shot CLIP does not work for these behaviours

| Text given to CLIP | Macro-F1 |
|---|---|
| class names ("a giraffe browsing") | 0.22 |
| ethogram-style descriptions | 0.21 |

Both are near chance (0.25 for four classes). CLIP never predicts Head Up: a single still frame from above does
not show "vigilance". Descriptions do not help. Behaviour needs either labelled clips or a model that sees time.

### 4. Four frames are enough

![Efficiency](figures/efficiency.png)

Embedding 4 frames per clip gives the same macro-F1 as 16 (0.52 vs 0.51), so the expensive step can be cut
**four-fold**. On this CPU, DINOv2-S takes about 43 ms per frame, so 4 frames per second of video is about
0.17 s of compute per second of footage per animal.

### What did not help (kept on purpose)

| Tried | Macro-F1 | vs mean+motion 0.51 |
|---|---|---|
| Smoothing predictions over 5 neighbouring windows | 0.50 | no gain |
| Per-video centring of embeddings (label-free normalisation) | 0.49 | worse; Walk drops 0.78 to 0.65 |

Per-video centring removes each video's average look, which also removes how much *moving* happens in that
video, so it hurts Walk. This matches the camera-trap project in this portfolio, where per-site normalisation
also did not help.

## What this means

* For behaviour, the honest unit of evaluation is the **video**, not the clip.
* Cheap motion statistics on frozen features capture most of what a learned temporal model does at this data size.
* Text-only (zero-shot) behaviour recognition is far from usable for posture-and-motion behaviours seen from above.
* The hard cases are fine-grained (head in foliage vs head up) and rare (Run). Both are open problems that
  match the Bristol Animal Biometrics Lab's work on chimpanzee behaviour (PanAf20K, PanAf-FGBG, ChimpVLM).

## Next steps

* Use DINOv2 **patch tokens** around the head, not just the global embedding, to separate Browse from Head Up.
* Handle the long tail (Run) with class-balanced sampling, few-shot prototypes or synthetic motion augmentation.
* Repeat on KABR zebras and on PanAf chimpanzee video to see whether the leakage gap and the motion gain transfer.
* Test across **sites and seasons**, the behaviour version of the camera-trap background problem.

## Reproduce

```bash
pip install -r requirements.txt
# KABR giraffe mini-scenes and annotations from huggingface.co/datasets/imageomics/KABR
python scripts/extract.py --zip giraffes.zip --ann-dir KABR/annotation   # about 1.5 h on 4 CPU cores, resumable
python scripts/evaluate.py      # about 5 min: results/*.csv
python scripts/make_figures.py  # figures/*.png and results/paired_differences.csv
pytest -q
```

## Layout

```
src/behave/windows.py    frames -> 16-frame clips, pooling (middle / mean / mean+motion)
src/behave/temporal.py   temporal ConvNet over frozen frame features
src/behave/features.py   frozen DINOv2 and CLIP encoders
scripts/                 extract, evaluate, make_figures
results/                 every number in this README
docs/GUIDE.md            beginner's guide, 60-second pitch, interview questions
```

## References

* Kholiavchenko et al. *KABR: In-situ dataset for Kenyan animal behavior recognition from drone videos.* WACV workshops 2024.
* Oquab et al. *DINOv2: Learning robust visual features without supervision.* TMLR 2024.
* Radford et al. *Learning transferable visual models from natural language supervision (CLIP).* ICML 2021.
* Brookes et al. *PanAf20K: A large video dataset for wild ape detection and behaviour recognition.* IJCV 2024.
* Brookes et al. *The PanAf-FGBG dataset: Understanding the impact of backgrounds in wildlife behaviour recognition.* CVPR 2025.

## License

Code: MIT. KABR data: see its dataset card (CC0 1.0 at the time of writing).
