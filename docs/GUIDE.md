# A beginner's guide to this project

This guide assumes no background in computer vision. Read it top to bottom once,
then use sections 10 to 12 to prepare for an interview. Numbers quoted here come
from `results/` and are also in the README.

## 1. Why recognise animal behaviour from video?

Ecologists want to know what animals *do*: how long a giraffe spends feeding,
walking or watching for predators. Those "time budgets" change with drought,
tourism or predators, so they are a direct measure of welfare and habitat
quality. Today people watch hours of video and write down a behaviour every few
seconds. That does not scale to the thousands of hours that drones and camera
traps now record. A model that labels behaviour automatically would let
researchers study far more animals.

The Bristol Animal Biometrics Lab works on exactly this for chimpanzees
(PanAf20K, ChimpVLM, PanAf-FGBG). This project is a small, CPU-sized study of the
same questions on a public dataset of giraffes filmed by drones.

## 2. The dataset: KABR

KABR (Kenyan Animal Behavior Recognition, Kholiavchenko et al., WACV workshops 2024)
was filmed with drones at the Mpala Research Centre in Kenya. Each video was cut
into **mini-scenes**: a 400x300 crop that follows one animal, so the animal stays
in the middle of the frame. Every frame has a behaviour label from an ethogram
(a fixed list of behaviours). For giraffes, four behaviours appear:

| Behaviour | What it looks like |
|---|---|
| Head Up | standing, neck upright, looking around (vigilance) |
| Browse | eating leaves from a tree or bush |
| Walk | slow movement, legs moving one after another |
| Run | galloping, long strides (rare: 56 of 5,019 training clips) |

The official split puts whole drone **sessions** (videos) into train (60) or
validation (20), so testing happens on videos the model has never seen.

## 3. From frames to clips

A behaviour happens over time, so we classify **clips**, not single images.
We take every 2nd frame of a mini-scene, then cut it into windows of 16 of those
frames (about one second of video), moving 8 frames at a time. A window is kept
only if all 16 frames carry the same label, so every clip has one clean answer.

## 4. Frozen features

Training a video network from scratch needs GPUs and much more data. Instead,
every frame goes once through **DINOv2** (a vision transformer trained by Meta
on 142 million images without labels). It turns each frame into a list of 384
numbers, an *embedding*, that describes what the frame looks like. The encoder
is **frozen**: we never change it. All learning happens in small models on top,
which train in seconds on a laptop CPU. This is the same recipe as the other two
projects in this portfolio.

## 5. Four ways to turn a clip into a prediction

| Model | Input | What it can "see" |
|---|---|---|
| linear: middle | the embedding of the middle frame | posture only, no motion |
| linear: mean | the average of the 16 embeddings | a smoother posture, still no motion |
| linear: mean+motion | average, spread, and average frame-to-frame change | posture **and** how much it changes |
| temporal ConvNet | all 16 embeddings in order | posture, motion and its order |

"Linear" means logistic regression: one weight per number, the simplest
classifier there is. The **motion descriptor** is a cheap trick: if the giraffe
moves, consecutive embeddings differ, so the average absolute difference is
large. The temporal ConvNet is a tiny neural network (about 100k parameters)
that slides small filters along the time axis.

## 6. Zero-shot CLIP: no training clips at all

CLIP (OpenAI, 2021) embeds images and sentences in the same space. To classify
without training, we embed sentences such as "an aerial drone photo of a giraffe
browsing." and pick the behaviour whose sentence is closest to the clip. We try
two kinds of sentence: just the class name, and a short description of what the
behaviour looks like. This mirrors the lab's ChimpVLM idea of using the
ethogram's descriptions as text.

## 7. The leakage experiment

Neighbouring windows overlap by half, and windows from one video share the same
animal, light, ground and camera height. If clips are split into train and test
**at random**, the test set contains near-copies of training clips and the model
can score well by memorising the video. Splitting **by video** removes that. We
run both on the same pool of clips, with the same model, five times each, and
compare.

## 8. How we score

* **Macro-F1**: compute F1 (a balance of precision and recall) for each behaviour
  separately and average them. A model that ignores the rare Run class is
  punished, unlike plain accuracy, where Head Up alone would dominate.
* **Balanced accuracy**: the average of per-class recall.
* **95% confidence intervals** come from resampling whole test videos 200 times
  (a video bootstrap), because clips from one video are not independent.

## 9. Efficiency

Embedding frames is the expensive step. We measure how macro-F1 changes when only
1, 2, 4, 8 or all 16 frames of each clip are embedded. If 4 frames are nearly as
good as 16, a field system can process four times more video for the same cost.

## 10. What we found, in plain words

1. **Motion matters.** The same 16 frames score macro-F1 0.51 when we add simple
   motion statistics, against 0.43 for one frame and 0.44 for a plain average.
   The paired bootstrap says the gain is real (+0.05 to +0.12). Averaging alone
   does nothing: what helps is *how much the picture changes*.
2. **A learned temporal model is not better than the cheap motion summary**
   (0.49 vs 0.51). With 5,000 clips there is not enough data for it to learn more.
3. **Combining DINOv2 (shape and motion) with CLIP (appearance) is best: 0.54.**
   The gain is small and the interval is wide, because there are only 20 test videos.
4. **Random splits lie.** The same model scores 0.60 when clips are split by
   video and 0.75 when split at random. Balanced accuracy goes from 0.60 to 0.88.
5. **Zero-shot CLIP fails** (0.21 to 0.22, chance is 0.25). Better text
   descriptions did not help. A still frame from above cannot show "vigilance".
6. **Four frames are enough.** 4 frames per clip score the same as 16, so the
   costly step can be cut four-fold.
7. **Where it fails:** Browse vs Head Up (is the head in the leaves or above
   them?) and Run, which is predicted as Walk 92% of the time because there are
   only 56 training examples.
8. **Two ideas that did not help:** smoothing predictions over neighbouring
   clips, and subtracting each video's average embedding. Reporting what did not
   work is part of honest research.

## 11. The project in 60 seconds (practise saying this out loud)

> "I wanted to know what it takes to recognise animal behaviour from drone video
> without a GPU. I used the KABR giraffe dataset, embedded frames with a frozen
> DINOv2 model and trained small classifiers on top. Three things came out.
> First, motion matters: adding simple frame-to-frame change statistics raised
> macro-F1 from 0.43 to 0.51 on videos never seen in training, and a learned
> temporal network did no better than that cheap summary. Second, evaluation
> design matters more than the model: splitting clips at random instead of by
> video inflated balanced accuracy from 0.60 to 0.88. Third, zero-shot CLIP was
> at chance, even with ethogram-style descriptions. The open problems are
> fine-grained behaviours like browsing versus vigilance and rare ones like
> running, which is exactly where I would like to work in a PhD, for example
> on the PanAf chimpanzee data." 

## 12. Questions you may be asked, with short answers

**Why frozen features and not a video network like X3D or SlowFast?**
No GPU, and the question was what you can learn cheaply. Frozen features also
make comparisons fair: every model sees exactly the same numbers. A fine-tuned
video model is the obvious next step, and the KABR paper reports such baselines.

**Why macro-F1 and not accuracy?**
Head Up is 48% of clips. A model that always says Head Up gets 48% accuracy but
is useless. Macro-F1 gives each behaviour equal weight, so Run counts as much as
Head Up.

**How do you know the fusion model is really better?**
I compared it to the mean+motion model on the same test clips with a paired
bootstrap over videos. It was better in 98% of resamples, but the lower end of
the interval is about zero, so I call it promising, not settled. I also chose its
settings on held-out *training* videos, never on the test videos.

**What is data leakage here?**
Neighbouring clips overlap by half and come from the same video. A random split
puts almost the same clip in train and test. The model then recognises the video,
not the behaviour. Splitting by video fixes it, and the gap was 0.15 macro-F1.

**Why did zero-shot CLIP fail?**
CLIP learned from internet photos with captions. Drone views of giraffes from
above are rare there, and behaviours like vigilance are about posture over time,
not about objects in one frame. It never predicted Head Up.

**Why does Run fail, and how would you fix it?**
Only 56 training clips, and running looks like fast walking in a single frame.
Fixes: more data, class-balanced sampling, few-shot prototypes, or motion
features at a higher frame rate.

**How does this connect to the lab's work?**
PanAf20K and PanAf-FGBG study chimpanzee behaviour in camera-trap video and
show that backgrounds and sites can mislead models. ChimpVLM uses the ethogram
with a vision-language model. This project is a small version of those three
questions on giraffes: does the model use motion, is the evaluation honest, and
can text replace labels.

**What would you do with more time?**
Use DINOv2 patch tokens around the head for Browse vs Head Up, test across sites
and seasons, and repeat the study on PanAf chimpanzee video.

## 13. Glossary

* **Ethogram**: the fixed list of behaviours, with definitions, that observers use.
* **Mini-scene**: a crop of the drone video that follows one animal.
* **Embedding**: a list of numbers that summarises an image; similar images get similar lists.
* **Frozen encoder**: a pretrained network used as is, without further training.
* **Linear probe**: logistic regression trained on frozen embeddings.
* **Macro-F1**: the average of per-class F1 scores, so rare classes count equally.
* **Data leakage**: when test examples are near-copies of training examples, making results look better than they are.
* **Bootstrap**: resampling the test set many times to see how much a score could vary.
* **Zero-shot**: classifying with no training examples, using text descriptions instead.
