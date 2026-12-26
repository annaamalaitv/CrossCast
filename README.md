# CrossCast

**Predicting, 1 to 2 seconds in advance, whether a pedestrian at the roadside will step into the path of a vehicle.**

Road Safety Hackathon 2027. Theme: protecting two-wheeler riders and pedestrians.

Demo video: [Google Drive link: DEMO_VIDEO_LINK](DEMO_VIDEO_LINK). Pitch deck: [`docs/pdf/pitch_deck.pdf`](docs/pdf/pitch_deck.pdf). Idea submission: [`docs/pdf/idea_submission.pdf`](docs/pdf/idea_submission.pdf).

---

## 1. Theme and problem

Pedestrians accounted for 20.6% of road deaths in India in 2024 (figures quoted by CoERS, IIT Madras). A large share of these collisions occur away from controlled crossings, where a pedestrian steps into the carriageway and the driver has less than the perception-reaction time (about 1.5 s) to respond. Driver-assistance systems react once the pedestrian is in the vehicle's path; at that point the remaining time is often shorter than the time needed to stop.

**Problem statement.** Given a 0.5 s observation of a pedestrian from a forward-facing camera, estimate the probability that the pedestrian will cross in front of the vehicle within the following 1 to 2 s, using only signals that are observable at run time, so that a warning can precede the crossing rather than follow it.

## 2. Solution overview

CrossCast is a pedestrian crossing-intention predictor for forward cameras: dashcams, phones mounted in vehicles, and cameras on buses and fleet vehicles.

1. A pose model detects each pedestrian with 17 body keypoints; a multi-object tracker maintains identities.
2. For each pedestrian, a 0.5 s window of boxes and keypoints is converted into 28 features in four groups (Section 3).
3. A gradient-boosted classifier returns P(cross within 1-2 s).
4. The vehicle's speed and the estimated distance give the time to reach the pedestrian; a warning is raised when the probability is high and that time is short.

The intended users are fleet operators (buses, delivery and ride-hailing vehicles), aftermarket dashcam manufacturers and driver-assistance developers. Aggregated warnings also locate mid-block crossing hotspots for road authorities.

## 3. How it works

### 3.1 Signs that precede a crossing

The decision to cross is not observable, but its precursors are. Pedestrian-behaviour research on gap acceptance and driver-pedestrian communication identifies four groups of observable signs, and the datasets annotate the outcome (whether the person actually crossed) as ground truth.

| Group | Features | Source at run time |
|---|---|---|
| Motion | distance from the road centre in the image; lateral velocity towards the road centre; looming (relative growth of the box per second); vertical motion; positional jitter; aspect ratio; occlusion | pedestrian track |
| Distance | distance to the vehicle from box height (pinhole model, 1.7 m stature) | pedestrian track |
| Scene | crosswalk visible; pedestrian sign; traffic light red or green; junction or mid-block; signalised; designated crossing; number of lanes; one- or two-way | object detector and map |
| Attention cues | fraction of the window spent looking towards the vehicle; looking in the last frame; walking versus standing; starting to walk; hand gesture | pose keypoints |

Lateral motion is measured towards the image centre, so the features are mirror-invariant and apply equally to left-hand traffic (India) and right-hand traffic (Canada).

**Vehicle speed is excluded from the prediction.** With the vehicle's speed alone the classifier reaches AUC 0.92 on PIE, because the human driver slows down when they see a pedestrian about to cross. A model that relies on this signal learns the driver's reaction and fails in the case that matters, when the driver has not seen the pedestrian. Vehicle speed is used only to convert the prediction into a time to reach the pedestrian.

### 3.2 Pipeline

```
 camera frame ─► YOLO11n-pose + ByteTrack ─► per-person 0.5 s window ─┐
              └► YOLO11n: bicycles, motorcycles (rider filter), traffic lights + colour ─┤
 map (junction, signal, lanes, direction) ───────────────────────────────────────────────┤
                                                                                          ▼
                                    28 features ─► gradient-boosted trees ─► P(cross in 1-2 s)
                                                                                          │
                              vehicle speed + distance ─► time to reach ─► warning if P ≥ 0.5 and time ≤ 3 s
```

At run time the attention cues are estimated from keypoints: *looking* when the nose and both eyes are visible (face turned towards the camera), *walking* when the gap between the ankles oscillates over the window, *gesture* when a wrist is raised above its shoulder. People whose box sits on a bicycle or motorcycle in at least 30% of their frames are treated as riders and excluded.

## 4. Setup and run

Python 3.10 or later; no GPU is required.

```bash
git clone https://github.com/annaamalaitv/CrossCast.git && cd CrossCast
pip install -r requirements.txt
bash scripts/get_data.sh                 # PIE and JAAD annotations from GitHub, databases built locally
python -m crosscast.train                # trains, evaluates, writes outputs/metrics.json and the model
python -m pytest -q                      # 8 tests
python scripts/figures.py                # docs/img/*.png
```

Run on any forward-facing video:

```bash
python -m crosscast.live --video my_dashcam.mp4 --out outputs/demo/out.mp4 --speed 30 \
       --intersection 0 --signal 0 --designated 0 --lanes 2 --two-way 1
```

The output is an annotated video (box colour from green to red with P, warning banner) and a JSON log of per-frame probabilities and warnings. A trained model is included in `outputs/crosscast_model.pkl`.

## 5. Data and components

| Data | Content | Use | Licence |
|---|---|---|---|
| PIE (Rasouli et al., ICCV 2019) | 6 h of on-board video, Toronto; 1,842 pedestrians with frame-level action, look, gesture and crossing labels; vehicle OBD speed | training and test | MIT (annotations) |
| JAAD (Rasouli et al., 2017) | 346 clips from North America and Europe; behaviour labels for 686 pedestrians | training, cross-dataset test, cue validation | MIT (annotations) |
| Field ride, Chennai (own) | 6 min of pillion-camera video, Tambaram Eastern Bypass | qualitative test on Indian roads (unlabelled) | own |

| Component | Implementation |
|---|---|
| Person detection and keypoints | Ultralytics YOLO11n-pose (COCO) |
| Rider filter, traffic lights | Ultralytics YOLO11n (COCO) |
| Tracking | ByteTrack |
| Classifier | scikit-learn HistGradientBoostingClassifier, balanced class weights |

The software is free and runs on a laptop CPU.

## 6. Results

Protocol: Kotseruba, Rasouli and Tsotsos (WACV 2021). Observation of 16 frames (0.5 s); the crossing event lies 30 to 60 frames (1 to 2 s) after the observation; windows sampled with overlap 0.6 (PIE) and 0.8 (JAAD). PIE splits: sets 01, 02, 04 for training, 05, 06 for validation (merged into training here), 03 for testing (636 pedestrians, 3,816 windows). JAAD: behaviour subset, default split (206 test pedestrians, 2,094 windows).

### 6.1 What each group of signs adds (PIE test)

| Features | Accuracy | AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Motion and distance | 0.886 | 0.927 | 0.801 | 0.789 | 0.813 |
| + scene and map | 0.897 | 0.953 | 0.823 | 0.798 | 0.850 |
| + attention cues | 0.889 | 0.935 | 0.798 | 0.814 | 0.784 |
| **All (CrossCast)** | **0.904** | **0.958** | **0.837** | 0.805 | 0.872 |
| *Reference: all + vehicle speed (excluded, Section 3.1)* | 0.917 | 0.975 | 0.858 | 0.831 | 0.886 |

![ablation](docs/img/ablation.png)

Motion alone carries most of the signal. Scene context adds 2.6 AUC points. Attention cues add less than expected once motion is known: a pedestrian who is about to cross is usually already moving towards the road.

### 6.2 Prediction horizon (PIE test)

| Time before the crossing | 0.5-1.0 s | 1.0-1.5 s | 1.5-2.0 s | 2.0-3.0 s |
|---|---|---|---|---|
| AUC | 0.986 | 0.970 | 0.953 | 0.928 |
| F1 | 0.908 | 0.862 | 0.811 | 0.754 |

![horizon](docs/img/horizon.png)

### 6.3 Generalisation across cities and countries

| Training data | Test data | Accuracy | AUC | F1 |
|---|---|---|---|---|
| PIE only (Toronto) | JAAD, all splits (no retraining) | 0.621 | 0.703 | 0.693 |
| PIE + JAAD training splits | PIE test | 0.908 | 0.966 | 0.843 |
| PIE + JAAD training splits | JAAD test | 0.746 | 0.779 | 0.819 |

The shipped model is trained on both datasets. Cross-dataset transfer is the known weakness of this task: Gesnouin et al. (2022) report that all tested architectures lose substantially when trained on PIE and tested on JAAD. For reference, published results on the JAAD behaviour split range from accuracy 0.58-0.60 and AUC 0.54-0.58 for recurrent baselines to accuracy 0.74, AUC 0.70 and F1 0.83 for a recent attention model; SF-GRU reaches accuracy 0.82, AUC 0.79 and F1 0.69 on PIE. These figures are not directly comparable with ours: here the scene and attention inputs are the datasets' annotations rather than features extracted from images, and the shipped model sees both datasets in training.

### 6.4 Signs the model relies on

![importance](docs/img/importance.png)

Permutation importance on the PIE test set: lateral motion towards the road centre, a visible red light, looming, a designated crossing, and position relative to the road centre.

### 6.5 Run-time cue estimation

`scripts/validate_cues.py` compares the keypoint-based estimates of *looking* and *walking* with JAAD's human labels on test pedestrians. Results: see `outputs/cue_validation.json` (CUE_VALIDATION).

### 6.6 Tests

`tests/test_crosscast.py`: benchmark windowing, exclusion of vehicle-speed features, mirror invariance between left- and right-hand traffic, distance monotonic in box height, label balance, pose cues, rider filter, traffic-light colour.

### 6.7 Limitations

- Scene and attention inputs in the benchmark results are annotations; at run time they are estimated, and the estimates are less accurate (Section 6.5).
- Training data come from Canada, the United States and Europe. Indian traffic differs in density, two-wheeler share and the absence of crossings; IDD-PeD (IIIT Hyderabad, 2025) reports a drop of up to 15% for state-of-the-art intention models on Indian roads. Training on IDD-PeD is the first next step.
- Night-time footage is under-represented in both datasets.
- The distance estimate assumes adult stature and a fixed field of view.

## 7. Demo and pitch links

- Demo video (2 min): [Google Drive link: DEMO_VIDEO_LINK](DEMO_VIDEO_LINK)
- Pitch deck: [`docs/pdf/pitch_deck.pdf`](docs/pdf/pitch_deck.pdf)
- Idea submission: [`docs/pdf/idea_submission.pdf`](docs/pdf/idea_submission.pdf)

## 8. Team

Annaamalai (B.Arch, Indian Institute of Technology Kharagpur; micro-specialisation in AI and Applications): problem formulation, feature design, training and evaluation, run-time pipeline, documents.

---

**References.** Kotseruba, I., Rasouli, A. and Tsotsos, J.K. (2021) Benchmark for evaluating pedestrian action prediction, *WACV*. Rasouli, A., Kotseruba, I., Kunic, T. and Tsotsos, J.K. (2019) PIE: a large-scale dataset and models for pedestrian intention estimation and trajectory prediction, *ICCV*. Rasouli, A., Kotseruba, I. and Tsotsos, J.K. (2017) Are they going to cross? A benchmark dataset and baseline for pedestrian crosswalk behavior, *ICCV Workshops*. Gesnouin, J. et al. (2022) Assessing cross-dataset generalization of pedestrian crossing predictors, *IEEE IV*. Bokkasam, R., Gangisetty, S., Hafez, A.H.A. and Jawahar, C.V. (2025) Pedestrian intention and trajectory prediction in unstructured traffic using IDD-PeD, *ICRA*.
