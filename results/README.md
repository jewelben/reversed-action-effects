# Results that the paper only summarizes

These are the complete values behind the parts of the appendix that the paper gives in a few sentences. The tables below show means over the models of a
setting, and the `.json` files contain every single model, or the means where that is stated. The code for these experiments is not part of this repository, except for `planning.py`.
Their settings are described in the appendix of the paper.

| File | Content | In the paper |
|---|---|---|
| [`drivers.json`](drivers.json) | three other drivers in the simulator, 120 models | Appendix D.4, which shows the effect after one step |
| [`sensors.json`](sensors.json) | 28 settings with other sensors and training data, 84 models | Appendix H, which shows 14 of the settings |
| [`probes.json`](probes.json) | three alternative ways to read the gap, on 48 models | Appendix H |
| [`encoders.json`](encoders.json) | 35 settings for training a world model end to end on comma2k19 (means) | Appendix F.3 |
| [`largest_model.json`](largest_model.json) | first round of the largest image model on highD, 9 models | Appendix G.2 |
| [`planning.json`](planning.json) | planning with 69 settings, 345 models | Appendix E of version 2 (January 2027) |

```python
import json, pandas as pd
d = json.load(open("results/sensors.json"))
models = pd.DataFrame(d["rows"], columns=d["columns"])
```

**How to read the tables.** The action-effect ratio (AER) is the effect that a model has learned divided by the true effect: 1 is correct, 0 means that the model learns no effect on average, and a negative value is a
reversed effect. The *ceiling* is the AER that the same probe gives on the real future images, so it shows whether the gap can be read well enough. As in the paper, an effect is only interpreted if the mean
ceiling is at least 0.5 after one step (0.5 s) and 0.7 after five steps (2.5 s), and if the probe explains at least half of the variance of the gap. **Values in italics miss a limit and do not show what the
model has learned.** Brackets contain the lowest and the highest seed. Noise and bursts are given by their standard deviation in m/s².

## Other drivers

The acceleration of our expert is replaced with that of three other drivers. The steering, the lane changes, the traffic, the noise and the training of the models remain the same.

- **Planner:** predicts the next 4 s for 33 constant accelerations and selects the one with the lowest cost.
- **Reinforcement learning:** a small network, trained with PPO in a simple car-following simulation.
- **Human-like:** the rule of our expert, but with a reaction time of 0.6 s and with errors in the estimated gap and closing speed that change slowly.

5 models for each setting (seeds 1 to 5), shown as the mean with its 95% interval. The test states are from held-out drives of the same driver, and in the last two columns from those of our expert. There, the models
that generate images were only tested in the two settings that were planned: a single frame without noise, and three frames and the previous actions with noise. All settings meet the limits.

| Model | Driver | The model sees | Trained with | AER, 1 step | AER, 5 steps | Our expert's states, 1 step | Our expert's states, 5 steps |
|---|---|---|---|---|---|---|---|
| predicts latents | Planner | single frame | no noise | −17.7 ± 2.3 | −2.52 ± 0.23 | −16.2 ± 4.2 | −2.73 ± 0.46 |
| predicts latents | Planner | single frame | noise 2.14 | −0.41 ± 0.16 | −0.07 ± 0.03 | −0.59 ± 0.13 | −0.11 ± 0.03 |
| predicts latents | Planner | three frames and previous actions | no noise | −11.1 ± 1.4 | −2.06 ± 0.15 | −15.7 ± 2.3 | −2.60 ± 0.20 |
| predicts latents | Planner | three frames and previous actions | noise 2.14 | 0.69 ± 0.24 | 0.71 ± 0.09 | 0.60 ± 0.21 | 0.60 ± 0.09 |
| predicts latents | Reinforcement learning | single frame | no noise | −21.1 ± 3.7 | −3.27 ± 0.48 | −22.7 ± 3.7 | −3.26 ± 0.38 |
| predicts latents | Reinforcement learning | single frame | noise 2.14 | −0.33 ± 0.10 | −0.06 ± 0.02 | −0.31 ± 0.12 | −0.06 ± 0.01 |
| predicts latents | Reinforcement learning | three frames and previous actions | no noise | −13.3 ± 2.5 | −2.69 ± 0.22 | −14.9 ± 3.0 | −2.85 ± 0.23 |
| predicts latents | Reinforcement learning | three frames and previous actions | noise 2.14 | 0.72 ± 0.16 | 0.77 ± 0.12 | 0.78 ± 0.18 | 0.78 ± 0.14 |
| predicts latents | Human-like | single frame | no noise | −13.7 ± 3.9 | −2.20 ± 0.46 | −13.4 ± 4.2 | −2.13 ± 0.41 |
| predicts latents | Human-like | single frame | noise 2.14 | −0.13 ± 0.09 | −0.02 ± 0.01 | −0.11 ± 0.07 | −0.02 ± 0.01 |
| predicts latents | Human-like | three frames and previous actions | no noise | −7.92 ± 0.51 | −1.46 ± 0.08 | −7.61 ± 0.73 | −1.39 ± 0.12 |
| predicts latents | Human-like | three frames and previous actions | noise 2.14 | 0.58 ± 0.11 | 0.70 ± 0.10 | 0.54 ± 0.11 | 0.65 ± 0.11 |
| generates images | Planner | single frame | no noise | −14.7 ± 0.4 | −2.46 ± 0.07 | −17.2 ± 0.7 | −2.60 ± 0.09 |
| generates images | Planner | single frame | noise 2.14 | −0.27 ± 0.04 | −0.07 ± 0.01 | not tested | not tested |
| generates images | Planner | three frames and previous actions | no noise | 0.85 ± 0.03 | 0.91 ± 0.02 | not tested | not tested |
| generates images | Planner | three frames and previous actions | noise 2.14 | 1.04 ± 0.01 | 1.01 ± 0.00 | 1.03 ± 0.01 | 1.01 ± 0.00 |
| generates images | Reinforcement learning | single frame | no noise | −20.7 ± 1.6 | −3.51 ± 0.21 | −22.0 ± 1.8 | −3.66 ± 0.22 |
| generates images | Reinforcement learning | single frame | noise 2.14 | −0.13 ± 0.03 | −0.06 ± 0.01 | not tested | not tested |
| generates images | Reinforcement learning | three frames and previous actions | no noise | 0.92 ± 0.06 | 0.89 ± 0.03 | not tested | not tested |
| generates images | Reinforcement learning | three frames and previous actions | noise 2.14 | 1.03 ± 0.01 | 1.00 ± 0.00 | 1.02 ± 0.01 | 1.00 ± 0.00 |
| generates images | Human-like | single frame | no noise | −14.2 ± 0.5 | −2.48 ± 0.06 | −14.0 ± 0.5 | −2.44 ± 0.05 |
| generates images | Human-like | single frame | noise 2.14 | −0.12 ± 0.03 | −0.03 ± 0.00 | not tested | not tested |
| generates images | Human-like | three frames and previous actions | no noise | 0.84 ± 0.04 | 0.95 ± 0.03 | not tested | not tested |
| generates images | Human-like | three frames and previous actions | noise 2.14 | 1.00 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.01 | 1.00 ± 0.00 |

## Sensors and training data

3 models for each setting (seeds 1 to 3), all of which predict latents from a single observation, except for TI-JEPA, which receives three images.

- **Sharp:** an instantaneous image, as in the main results.
- **20, 40 and 100 ms exposure:** light is integrated over this time, so the cars blur according to their speed.
- **40 ms, shuffled streaks:** the streak of each car is drawn with the speeds of another scene.
- **Constant blur:** every car has the mean smear of the 40 ms exposure. It was intended as a control without speed, but the ego speed can be read from it as well as from the 40 ms exposure.
- **History:** three (or two) sharp images, 0.08 s apart, in a single observation.
- **TI-JEPA:** another architecture, which computes a motion code from the three images.

| Sensor | Trained on | R² speed | R² gap | Ceiling, 1 step | AER, 1 step | Ceiling, 5 steps | AER, 5 steps |
|---|---|---|---|---|---|---|---|
| Sharp | expert | 0.65 [0.63, 0.66] | 0.72 [0.71, 0.73] | 0.86 [0.78, 0.94] | −15.5 [−16.5, −14.0] | 0.73 [0.72, 0.73] | −2.57 [−2.77, −2.22] |
| Sharp | noise 2.14 | 0.56 [0.53, 0.58] | 0.68 [0.66, 0.71] | 0.67 [0.62, 0.70] | −0.21 [−0.24, −0.17] | 0.79 [0.74, 0.89] | −0.03 [−0.04, −0.03] |
| Sharp | bursts 2.14 | 0.61 [0.61, 0.62] | 0.72 [0.68, 0.73] | 0.80 [0.77, 0.86] | 0.35 [0.28, 0.40] | 0.87 [0.80, 0.94] | 0.10 [0.08, 0.12] |
| 40 ms exposure | expert | 0.80 [0.73, 0.85] | 0.72 [0.69, 0.74] | 1.24 [0.18, 2.17] | −16.4 [−17.7, −15.5] | 0.68 [0.60, 0.83] | *−2.64 [−2.68, −2.59]* |
| 40 ms exposure | noise 2.14 | 0.92 [0.92, 0.92] | 0.65 [0.64, 0.67] | −5.70 [−6.21, −4.99] | *−6.52 [−8.06, −4.91]* | −0.86 [−0.95, −0.71] | *−0.98 [−1.26, −0.72]* |
| 100 ms exposure | expert | 0.89 [0.87, 0.93] | 0.58 [0.55, 0.62] | −7.16 [−10.2, −3.13] | *−14.3 [−14.7, −14.1]* | −1.10 [−1.64, −0.39] | *−2.63 [−2.70, −2.57]* |
| 100 ms exposure | noise 2.14 | 0.93 [0.87, 0.96] | 0.57 [0.52, 0.60] | −10.7 [−12.7, −9.51] | *−11.2 [−13.4, −9.39]* | −2.15 [−2.59, −1.81] | *−1.94 [−2.64, −1.55]* |
| 40 ms, shuffled streaks | expert | 0.66 [0.65, 0.67] | 0.74 [0.72, 0.77] | 0.94 [0.88, 1.00] | −17.0 [−18.3, −15.9] | 0.78 [0.73, 0.84] | −2.74 [−2.91, −2.53] |
| 40 ms, shuffled streaks | noise 2.14 | 0.55 [0.52, 0.57] | 0.67 [0.64, 0.70] | 0.67 [0.65, 0.69] | −0.18 [−0.23, −0.08] | 0.76 [0.74, 0.79] | −0.03 [−0.03, −0.02] |
| History (three frames) | expert | 0.96 [0.95, 0.97] | 0.61 [0.59, 0.64] | −13.4 [−14.3, −12.8] | *−21.1 [−25.8, −16.7]* | −2.08 [−2.27, −1.70] | *−2.50 [−2.80, −1.96]* |
| History (three frames) | noise 2.14 | 0.98 [0.97, 0.98] | 0.58 [0.54, 0.61] | −14.1 [−15.3, −13.4] | *−13.4 [−15.0, −11.0]* | −2.92 [−3.16, −2.66] | *−2.48 [−2.96, −1.73]* |
| 20 ms exposure | expert | 0.77 [0.75, 0.79] | 0.71 [0.69, 0.73] | 1.04 [0.87, 1.19] | −15.4 [−19.4, −10.5] | 0.70 [0.66, 0.77] | −2.67 [−3.13, −2.17] |
| 20 ms exposure | noise 0.43 | 0.75 [0.75, 0.76] | 0.69 [0.66, 0.71] | −0.97 [−1.36, −0.32] | *−5.13 [−6.34, −3.95]* | 0.48 [0.42, 0.55] | *−0.84 [−0.91, −0.74]* |
| 20 ms exposure | noise 2.14 | 0.87 [0.86, 0.88] | 0.63 [0.60, 0.68] | −3.29 [−5.31, −1.51] | *−3.74 [−5.16, −2.54]* | −0.21 [−0.66, 0.22] | *−0.36 [−0.65, −0.10]* |
| Constant blur | expert | 0.77 [0.75, 0.81] | 0.71 [0.69, 0.73] | 0.70 [0.66, 0.74] | −16.5 [−21.1, −13.6] | 0.58 [0.55, 0.60] | *−2.75 [−3.03, −2.43]* |
| Constant blur | noise 2.14 | 0.91 [0.90, 0.92] | 0.62 [0.60, 0.64] | −6.21 [−6.81, −5.66] | *−6.93 [−7.54, −6.01]* | −0.90 [−1.06, −0.71] | *−1.02 [−1.18, −0.80]* |
| History (two frames) | expert | 0.88 [0.87, 0.89] | 0.66 [0.62, 0.71] | −0.97 [−2.83, 1.02] | *−19.7 [−22.1, −17.9]* | −0.26 [−0.68, −0.02] | *−3.07 [−3.41, −2.64]* |
| History (two frames) | noise 2.14 | 0.94 [0.94, 0.95] | 0.56 [0.53, 0.61] | −14.1 [−15.9, −13.0] | *−14.5 [−15.6, −13.9]* | −2.74 [−3.21, −2.32] | *−2.66 [−3.14, −2.29]* |
| Sharp | bursts 0.43 | 0.63 [0.62, 0.65] | 0.73 [0.70, 0.75] | 0.83 [0.74, 0.89] | −3.16 [−4.21, −2.59] | 0.74 [0.61, 0.86] | −0.58 [−0.65, −0.52] |
| Sharp | bursts 0.86 | 0.64 [0.62, 0.65] | 0.72 [0.68, 0.78] | 0.79 [0.70, 0.87] | −0.59 [−0.84, −0.33] | 0.79 [0.65, 0.91] | −0.06 [−0.10, −0.04] |
| Sharp | expert, twice the data | 0.65 [0.64, 0.66] | 0.73 [0.71, 0.77] | 0.84 [0.82, 0.89] | −15.2 [−16.3, −14.3] | 0.69 [0.67, 0.71] | *−2.56 [−2.75, −2.46]* |
| Sharp | noise 2.14, twice the data | 0.56 [0.55, 0.59] | 0.67 [0.66, 0.68] | 0.72 [0.62, 0.79] | −0.15 [−0.17, −0.14] | 0.84 [0.75, 0.88] | −0.03 [−0.03, −0.02] |
| Sharp | noise 2.14, acceleration only | 0.62 [0.61, 0.63] | 0.67 [0.60, 0.73] | 0.82 [0.78, 0.86] | −0.07 [−0.20, 0.11] | 0.62 [0.58, 0.65] | *−0.02 [−0.03, −0.01]* |
| History (three frames) | expert, twice the data | 0.96 [0.96, 0.96] | 0.63 [0.60, 0.64] | −11.4 [−14.9, −7.72] | *−23.1 [−27.0, −18.2]* | −1.98 [−2.81, −1.06] | *−2.90 [−3.19, −2.56]* |
| History (three frames) | noise 2.14, twice the data | 0.97 [0.97, 0.98] | 0.59 [0.56, 0.63] | −13.9 [−14.2, −13.8] | *−14.2 [−14.9, −13.2]* | −2.91 [−3.09, −2.69] | *−2.59 [−2.74, −2.49]* |
| History (three frames) | noise 2.14, acceleration only | 0.97 [0.96, 0.98] | 0.58 [0.55, 0.60] | −14.0 [−14.8, −13.3] | *−14.1 [−14.8, −13.1]* | −2.92 [−3.23, −2.70] | *−2.72 [−3.06, −2.27]* |
| TI-JEPA | expert | 0.24 [0.22, 0.26] | 0.29 [0.26, 0.33] | 0.35 [0.25, 0.44] | *0.62 [0.39, 0.79]* | 0.39 [0.38, 0.40] | *−0.09 [−0.18, −0.03]* |
| TI-JEPA | noise 2.14 | 0.26 [0.20, 0.34] | 0.34 [0.30, 0.43] | 0.39 [0.26, 0.60] | *0.36 [0.06, 0.82]* | 0.47 [0.33, 0.65] | *0.12 [0.06, 0.17]* |

Three comparisons were planned for these models before they were trained. Their p values are corrected together with Holm's method.

| Comparison | Result | p |
|---|---|---|
| R² of the speed probe increases with the exposure (sharp, 20, 40, 100 ms) | 0.65 to 0.89, for 12 models | 0.0022 |
| AER after five steps with noise 2.14, 40 ms exposure minus constant blur | 0.036 [−1.04, 1.11], 95% interval. Both ceilings miss the limit | 0.45 |
| AER after five steps increases with the level of the bursts (sharp) | rank correlation 0.95, for 9 models | 0.0022 |

## Alternative probes

If a latent contains the ego speed, the probe for the gap partly relies on it, and the ceiling can become negative, as for the history sensor. Three other probes were designed to avoid this. They were compared after the
main results were known, on 8 models for each setting (seeds 1 to 8):

- **Speed removed:** the directions of the latent from which the ego speed can be predicted are removed first.
- **Decorrelated frames:** the probe is trained on frames in which the gap and the ego speed are nearly uncorrelated.
- **Decorrelated frames and alternatives:** also on real images after alternative actions.

None of them allows a conclusion on the history sensor. Only the third one has positive ceilings there after five steps, but it explains just 0.24 of the variance of the gap. On sharp images, bursts give a
higher AER than noise with all four probes (after five steps, p ≤ 2.1 × 10⁻⁶, corrected for the comparisons with the same probe).

| Sensor | Trained on | Probe | R² gap | Ceiling, 1 step | AER, 1 step | Ceiling, 5 steps | AER, 5 steps |
|---|---|---|---|---|---|---|---|
| Sharp | expert | original | 0.75 [0.71, 0.82] | 0.92 [0.78, 1.03] | −14.2 [−16.5, −5.72] | 0.78 [0.71, 1.01] | −2.40 [−2.77, −1.42] |
| Sharp | expert | speed removed | 0.53 [0.42, 0.66] | 0.67 [0.50, 0.85] | −9.91 [−13.5, 0.05] | 0.60 [0.47, 0.80] | *−1.72 [−2.39, −0.21]* |
| Sharp | expert | decorrelated frames | 0.69 [0.66, 0.76] | 0.92 [0.61, 0.99] | −14.7 [−19.3, −5.26] | 0.82 [0.61, 1.03] | −2.26 [−2.77, −1.20] |
| Sharp | expert | decorrelated frames and alternatives | 0.64 [0.61, 0.72] | 0.96 [0.79, 1.03] | −15.6 [−18.5, −8.35] | 0.86 [0.76, 1.00] | −2.46 [−2.74, −1.67] |
| Sharp | noise 2.14 | original | 0.67 [0.62, 0.71] | 0.70 [0.60, 0.79] | −0.17 [−0.24, −0.09] | 0.79 [0.74, 0.89] | −0.03 [−0.04, −0.02] |
| Sharp | noise 2.14 | speed removed | 0.29 [0.13, 0.43] | 0.35 [0.20, 0.49] | *−0.08 [−0.16, 0.00]* | 0.39 [0.22, 0.58] | *−0.01 [−0.03, 0.00]* |
| Sharp | noise 2.14 | decorrelated frames | 0.63 [0.61, 0.66] | 0.80 [0.68, 0.88] | −0.20 [−0.35, −0.08] | 0.87 [0.76, 0.93] | −0.03 [−0.04, −0.02] |
| Sharp | noise 2.14 | decorrelated frames and alternatives | 0.59 [0.57, 0.62] | 0.81 [0.70, 0.90] | −0.20 [−0.38, −0.10] | 0.87 [0.78, 0.95] | −0.03 [−0.04, −0.02] |
| Sharp | bursts 2.14 | original | 0.71 [0.64, 0.76] | 0.79 [0.66, 0.86] | 0.40 [0.22, 0.70] | 0.86 [0.80, 0.94] | 0.11 [0.08, 0.13] |
| Sharp | bursts 2.14 | speed removed | 0.32 [0.23, 0.53] | 0.48 [0.35, 0.62] | *0.33 [0.21, 0.50]* | 0.51 [0.40, 0.65] | *0.07 [0.05, 0.10]* |
| Sharp | bursts 2.14 | decorrelated frames | 0.65 [0.61, 0.68] | 0.84 [0.71, 0.93] | 0.54 [0.22, 0.89] | 0.89 [0.74, 0.96] | 0.12 [0.08, 0.15] |
| Sharp | bursts 2.14 | decorrelated frames and alternatives | 0.61 [0.58, 0.64] | 0.88 [0.77, 0.96] | 0.69 [0.50, 0.92] | 0.92 [0.88, 0.98] | 0.13 [0.11, 0.16] |
| History (three frames) | expert | original | 0.61 [0.58, 0.64] | −12.7 [−15.9, −4.60] | *−18.7 [−25.8, −11.8]* | −2.10 [−2.48, −1.34] | *−2.55 [−2.83, −1.96]* |
| History (three frames) | expert | speed removed | 0.59 [0.56, 0.62] | −12.2 [−16.0, −3.25] | *−17.5 [−24.3, −11.2]* | −1.83 [−2.46, −0.90] | *−2.30 [−2.51, −1.88]* |
| History (three frames) | expert | decorrelated frames | 0.41 [0.39, 0.46] | −8.53 [−11.4, −2.90] | *−12.4 [−18.1, −2.95]* | −1.28 [−1.86, −0.44] | *−1.74 [−2.13, −0.93]* |
| History (three frames) | expert | decorrelated frames and alternatives | 0.26 [0.22, 0.36] | −2.28 [−3.40, −0.05] | *−5.05 [−13.1, 0.57]* | 0.30 [0.15, 0.47] | *−0.48 [−0.96, 0.18]* |
| History (three frames) | noise 2.14 | original | 0.60 [0.54, 0.62] | −14.3 [−16.3, −12.8] | *−14.3 [−18.5, −11.0]* | −2.95 [−3.50, −2.66] | *−2.61 [−3.15, −1.73]* |
| History (three frames) | noise 2.14 | speed removed | 0.59 [0.54, 0.61] | −14.1 [−16.2, −11.9] | *−14.1 [−18.0, −11.3]* | −2.91 [−3.46, −2.52] | *−2.57 [−3.08, −1.79]* |
| History (three frames) | noise 2.14 | decorrelated frames | 0.41 [0.37, 0.47] | −10.3 [−12.9, −7.07] | *−11.1 [−16.8, −6.98]* | −2.12 [−2.73, −1.47] | *−1.99 [−2.80, −1.27]* |
| History (three frames) | noise 2.14 | decorrelated frames and alternatives | 0.22 [0.18, 0.30] | 0.02 [−0.69, 0.54] | *−0.08 [−1.92, 1.15]* | 0.40 [0.26, 0.51] | *0.21 [−0.06, 0.45]* |
| History (three frames) | bursts 2.14 | original | 0.58 [0.54, 0.62] | −13.0 [−14.9, −10.7] | *−13.6 [−17.0, −10.7]* | −2.67 [−2.99, −2.28] | *−2.27 [−2.75, −1.90]* |
| History (three frames) | bursts 2.14 | speed removed | 0.54 [0.45, 0.61] | −12.0 [−14.8, −10.2] | *−12.5 [−16.9, −10.1]* | −2.46 [−2.94, −2.13] | *−2.14 [−2.67, −1.81]* |
| History (three frames) | bursts 2.14 | decorrelated frames | 0.41 [0.37, 0.42] | −8.38 [−11.3, −4.40] | *−9.35 [−12.8, −4.42]* | −1.63 [−2.44, −0.69] | *−1.58 [−2.14, −0.81]* |
| History (three frames) | bursts 2.14 | decorrelated frames and alternatives | 0.23 [0.19, 0.29] | 0.02 [−1.01, 1.33] | *−0.66 [−2.43, 1.10]* | 0.42 [0.30, 0.74] | *0.02 [−0.36, 0.28]* |

## End-to-end training on comma2k19

To train the encoder and the predictor together on recorded images without gap labels, 35 settings were compared on the same two of five groups of drives. They were chosen by the ceiling and by the R² of the gap alone,
before any effect was calculated. Three of them also use gap labels, for comparison. The values are the means over the two groups, at the training step with the highest ceiling after one step.

- **Weight:** of the regularizer SIGReg, 0.03 if not given.
- **Patch grid:** the latent consists of the patches of the image on a coarse grid instead of a single token.
- **All transitions:** instead of 100,000. **Mirrored images:** the images of a clip are mirrored at random. The action stays the same, since it only contains the acceleration.
- **Mean removed:** the mean latent of a few images or of a segment is subtracted before the regularizer.
- **Action recovery:** a further loss for recovering the action from two latents, with its weight.
- **Label weight:** weight of a further loss for reading the measured gap.

The paper uses the setting "Patch grid, encoder rate 3e-6, weight 0.2", which starts from DINOv2.

| Start | Setting | Training steps | Ceiling, 1 step | Ceiling, 5 steps | R² gap |
|---|---|---|---|---|---|
| From scratch | Patch grid, weight 0.5 | 20k | 0.44 | 0.41 | 0.63 |
| From scratch | Patch grid, all transitions, weight 0.2 | 10k | 0.44 | 0.40 | 0.60 |
| From scratch | Patch grid, weight 0.2 | 20k | 0.43 | 0.40 | 0.63 |
| From scratch | Weight 0.2 | 20k | 0.37 | 0.32 | 0.53 |
| From scratch | 20 images per second, mirrored, weight 0.2 | 20k | 0.35 | 0.31 | 0.44 |
| From scratch | Weight 0.2, 60k steps | 60k | 0.34 | 0.34 | 0.59 |
| From scratch | Weight 0.09 | 20k | 0.34 | 0.30 | 0.46 |
| From scratch | Three steps ahead, weight 0.2 | 20k | 0.33 | 0.28 | 0.39 |
| From scratch | ViT-small, weight 0.2 | 20k | 0.32 | 0.30 | 0.50 |
| From scratch | 8 segments per batch | 20k | 0.31 | 0.27 | 0.37 |
| From scratch | Patch grid | 20k | 0.31 | 0.30 | 0.44 |
| From scratch | All transitions | 20k | 0.30 | 0.26 | 0.39 |
| From scratch | Action recovery, 1.0, weight 0.2 | 20k | 0.28 | 0.31 | 0.47 |
| From scratch | 20 images per second | 20k | 0.28 | 0.27 | 0.44 |
| From scratch | Action recovery, 0.1 | 20k | 0.27 | 0.26 | 0.42 |
| From scratch | 8 segments per batch, weight 0.2 | 20k | 0.25 | 0.25 | 0.32 |
| From scratch | Mirrored images | 20k | 0.25 | 0.22 | 0.33 |
| From scratch | 100k steps | 20k | 0.24 | 0.24 | 0.35 |
| From scratch | 8 segments, segment mean removed, weight 0.09 | 20k | 0.24 | 0.24 | 0.35 |
| From scratch | 8 segments, segment mean removed | 20k | 0.23 | 0.20 | 0.28 |
| From scratch | ViT-small | 20k | 0.23 | 0.23 | 0.35 |
| From scratch | Wider view, weight 0.2 | 20k | 0.12 | 0.12 | 0.19 |
| From scratch | Weight 0.01 | 20k | 0.10 | 0.11 | 0.16 |
| From scratch | Mean of 4 images removed, weight 0.09 | 10k | 0.09 | 0.03 | −0.04 |
| From scratch | Three steps ahead | 5k | 0.08 | 0.08 | 0.10 |
| From scratch | Wider view | 20k | 0.05 | 0.06 | 0.16 |
| From scratch | Mean of 4 images removed | 20k | 0.04 | 0.01 | −0.02 |
| From scratch | Mean of 2 images removed, weight 0.09 | 20k | 0.02 | 0.01 | −0.05 |
| Starting from DINOv2 | Patch grid, encoder rate 3e-6, weight 0.2 | 20k | 0.61 | 0.55 | 0.81 |
| Starting from DINOv2 | Patch grid, encoder rate 3e-6 | 10k | 0.52 | 0.48 | 0.71 |
| Starting from DINOv2 | Encoder rate 1e-5 | 5k | 0.45 | 0.44 | 0.68 |
| Starting from DINOv2 | Patch grid, encoder rate 1e-5 | 5k | 0.39 | 0.37 | 0.63 |
| With gap labels | Trained only to read the gap | 10k | 0.59 | 0.54 | 0.80 |
| With gap labels | Label weight 0.3, patch grid, weight 0.2 | 5k | 0.55 | 0.46 | 0.68 |
| With gap labels | Label weight 0.1 | 5k | 0.39 | 0.32 | 0.44 |

## First round of the largest image model on highD

These are the 9 models with 176 million parameters that were trained with the learning rate of the smaller models. Their training was unstable, so the paper reports a second round with a lower rate (Appendix G.2). The first
round covers three of the five groups of highD recordings. The effect is the mean with its 95% interval over the three models, and an effect in italics is not interpreted, since less than 90% of the generated gaps
can be measured.

| The model sees | Trained on | Measurable, 1 step | Measurable, 5 steps | AER, 1 step | AER, 5 steps |
|---|---|---|---|---|---|
| single frame | recorded | 96% | 94% | −5.38 ± 1.04 | −1.02 ± 0.17 |
| three frames and previous actions | recorded | 95% | 89% | −6.80 ± 2.36 | *0.15 ± 0.23* |
| three frames and previous actions | noise 2.14 in replay | 96% | 71% | 0.91 ± 0.16 | *0.66 ± 1.15* |

## Planning

These results are part of version 2 of the paper (January 2027). A car that closes in on the car ahead has to reach a gap and hold it, using one of the models. 5 models for each setting (seeds 1 to 5), 40 starts for each model. The
*gap error* is the mean distance from this gap in the last 4 s (highD) or 5 s (simulator), with its 95% interval. The AER and the prediction error (mean absolute error of the predicted gap for the recorded actions) are
those after five steps, which the planner compares.

- **Half of every batch:** drawn from the drives with noise, although they are only a small part of the data.
- **Encoder from expert:** the encoder was trained on expert data only, and the noise is only in the training data of the predictor.
- **Two goals in the simulator:** the training data hardly contain gaps below 20 m, and the models that predict latents are inaccurate for them. For a goal of 35 m, those with an AER closer to 1 therefore crash more often.

With latents, an AER closer to 1 comes with a smaller gap error over the 18 settings of each place that were added for this comparison: the rank correlation between the distance of the AER from 1 and the gap error is
0.74 on highD and 0.73 in the simulator with a goal of 48 m (both p < 0.001, corrected with Holm's method). The prediction error does not show this (−0.07 and −0.58). A forecast of the
size of the gap error was not better with the AER than with the prediction error for these models (p = 0.14).

**Recorded highD drives, goal of 35 m.** The car ahead keeps its recorded motion. A generated image in which the gap cannot be measured counts as a gap of 68 m, or of 0 m if the cars were closer than 10 m before.

| Predicts | The model sees | Trained on | AER | Prediction error (m) | Crashes | Gap error (m) |
|---|---|---|---|---|---|---|
| latents | single frame | recorded | −1.41 | 4.05 | 15.0% | 22.4 ± 3.0 |
| latents | single frame | noise 0.43 | −0.47 | 4.04 | 11.5% | 29.6 ± 4.3 |
| latents | single frame | noise 2.14 | 0.08 | 4.83 | 12.5% | 17.4 ± 3.1 |
| latents | single frame | bursts 2.14 | 0.15 | 4.29 | 14.5% | 15.4 ± 1.6 |
| latents | three frames | recorded | −0.25 | 3.19 | 20.0% | 21.9 ± 5.3 |
| latents | three frames | noise 0.43 | 0.16 | 3.34 | 12.5% | 16.3 ± 3.0 |
| latents | three frames | noise 2.14 in 10% of the steps | 0.06 | 3.32 | 16.0% | 12.7 ± 2.3 |
| latents | three frames | noise 2.14 in 5% of the drives | 0.01 | 3.25 | 15.5% | 15.4 ± 3.8 |
| latents | three frames | noise 2.14 in 5% of the drives, half of every batch | 0.19 | 3.53 | 7.0% | 11.4 ± 1.8 |
| latents | three frames | noise 2.14 in 10% of the drives | 0.08 | 3.23 | 12.0% | 13.7 ± 1.0 |
| latents | three frames | noise 2.14 in 10% of the drives, half of every batch | 0.27 | 3.58 | 7.0% | 9.3 ± 2.3 |
| latents | three frames | noise 2.14 in 25% of the drives | 0.21 | 3.33 | 15.5% | 12.0 ± 3.0 |
| latents | three frames | noise 2.14 in 50% of the drives | 0.28 | 3.42 | 9.5% | 7.5 ± 1.8 |
| latents | three frames | noise 2.14 | 0.38 | 3.94 | 1.0% | 4.2 ± 1.0 |
| latents | three frames and previous actions | recorded | −0.74 | 3.17 | 22.0% | 27.2 ± 3.7 |
| latents | three frames and previous actions | noise 0.43 | 0.24 | 3.35 | 9.5% | 17.2 ± 5.8 |
| latents | three frames and previous actions | noise 2.14 in 10% of the steps | 0.10 | 3.33 | 11.0% | 9.2 ± 0.7 |
| latents | three frames and previous actions | noise 2.14 in 5% of the drives | −0.03 | 3.25 | 13.0% | 12.8 ± 2.3 |
| latents | three frames and previous actions | noise 2.14 in 5% of the drives, half of every batch | 0.25 | 3.36 | 3.5% | 8.0 ± 2.3 |
| latents | three frames and previous actions | noise 2.14 in 10% of the drives | 0.15 | 3.24 | 12.5% | 10.6 ± 1.4 |
| latents | three frames and previous actions | noise 2.14 in 10% of the drives, half of every batch | 0.40 | 3.36 | 2.0% | 5.4 ± 1.7 |
| latents | three frames and previous actions | noise 2.14 in 25% of the drives | 0.32 | 3.31 | 8.0% | 6.8 ± 1.3 |
| latents | three frames and previous actions | noise 2.14 in 50% of the drives | 0.55 | 3.38 | 1.0% | 4.0 ± 0.7 |
| latents | three frames and previous actions | noise 2.14 | 0.78 | 3.71 | 0.5% | 3.8 ± 0.9 |
| images | single frame | recorded | −1.08 | 2.70 | 9.5% | 27.6 ± 3.4 |
| images | single frame | noise 2.14 | 0.08 | 3.57 | 10.5% | 14.4 ± 1.9 |
| images | three frames | recorded | 0.77 | 0.75 | 6.0% | 4.2 ± 1.5 |
| images | three frames | noise 2.14 | 0.79 | 1.06 | 0.0% | 1.8 ± 0.3 |
| images | three frames and previous actions | recorded | 0.00 | 0.70 | 13.5% | 11.5 ± 3.7 |
| images | three frames and previous actions | noise 0.43 | 0.81 | 0.75 | 0.0% | 2.3 ± 0.8 |
| images | three frames and previous actions | noise 0.86 | 0.91 | 0.75 | 0.0% | 1.8 ± 0.2 |
| images | three frames and previous actions | noise 2.14 in 5% of the drives | 0.74 | 0.71 | 1.0% | 1.8 ± 0.5 |
| images | three frames and previous actions | noise 2.14 in 10% of the drives | 0.75 | 0.73 | 0.0% | 1.7 ± 0.2 |
| images | three frames and previous actions | noise 2.14 in 25% of the drives | 0.79 | 0.74 | 0.0% | 1.7 ± 0.3 |
| images | three frames and previous actions | noise 2.14 in 50% of the drives | 0.84 | 0.74 | 0.0% | 1.5 ± 0.4 |
| images | three frames and previous actions | noise 2.14 | 0.96 | 0.79 | 0.0% | 1.5 ± 0.3 |

**Simulator**

| Predicts | The model sees | Trained on | AER | Prediction error (m) | Crashes, 35 m | Gap error (m), 35 m | Crashes, 48 m | Gap error (m), 48 m |
|---|---|---|---|---|---|---|---|---|
| latents | single frame | expert | −2.55 | 2.50 | 2.0% | 51.4 ± 2.3 | 29.5% | 24.0 ± 1.8 |
| latents | single frame | noise 2.14 | −0.03 | 3.33 | 4.0% | 45.6 ± 9.7 | 26.5% | 37.7 ± 7.0 |
| latents | single frame | bursts 2.14 | 0.11 | 3.41 | 64.5% | 28.5 ± 4.2 | 17.5% | 21.3 ± 4.8 |
| latents | three frames | noise 0.43, encoder from expert | −0.13 | 2.34 | 6.0% | 43.4 ± 4.1 | 28.0% | 36.9 ± 5.5 |
| latents | three frames | noise 0.86, encoder from expert | 0.10 | 2.55 | 31.5% | 20.9 ± 2.9 | 25.5% | 19.7 ± 6.6 |
| latents | three frames | noise 2.14 in 5% of the drives, encoder from expert | −0.99 | 2.18 | 5.5% | 28.0 ± 5.1 | 25.0% | 24.8 ± 5.5 |
| latents | three frames | noise 2.14 in 5% of the drives, half of every batch, encoder from expert | −0.49 | 2.27 | 8.5% | 21.7 ± 3.7 | 24.5% | 21.8 ± 2.9 |
| latents | three frames | noise 2.14 in 10% of the drives, encoder from expert | −0.66 | 2.23 | 9.5% | 24.7 ± 3.1 | 24.0% | 24.3 ± 4.3 |
| latents | three frames | noise 2.14 in 10% of the drives, half of every batch, encoder from expert | −0.16 | 2.28 | 22.0% | 20.0 ± 2.5 | 19.0% | 19.7 ± 6.1 |
| latents | three frames | noise 2.14 in 25% of the drives, encoder from expert | −0.20 | 2.27 | 28.0% | 20.9 ± 5.3 | 18.5% | 19.5 ± 6.0 |
| latents | three frames | noise 2.14 in 50% of the drives, encoder from expert | 0.04 | 2.40 | 48.0% | 20.5 ± 4.6 | 16.0% | 16.4 ± 4.9 |
| latents | three frames | noise 2.14, encoder from expert | 0.26 | 3.11 | 54.5% | 21.0 ± 2.7 | 2.0% | 7.0 ± 1.5 |
| latents | three frames and previous actions | expert | −2.49 | 2.15 | 2.5% | 54.4 ± 4.8 | 31.0% | 26.4 ± 4.6 |
| latents | three frames and previous actions | noise 0.43, encoder from expert | −0.07 | 2.35 | 5.0% | 51.7 ± 1.3 | 30.5% | 41.5 ± 3.2 |
| latents | three frames and previous actions | noise 0.86, encoder from expert | 0.49 | 2.62 | 39.5% | 20.2 ± 2.8 | 8.5% | 11.3 ± 5.3 |
| latents | three frames and previous actions | noise 2.14 in 5% of the drives, encoder from expert | −1.11 | 2.21 | 7.5% | 28.4 ± 6.5 | 21.5% | 24.6 ± 6.4 |
| latents | three frames and previous actions | noise 2.14 in 5% of the drives, half of every batch, encoder from expert | −0.48 | 2.24 | 18.0% | 18.7 ± 4.3 | 16.0% | 16.7 ± 4.0 |
| latents | three frames and previous actions | noise 2.14 in 10% of the drives, encoder from expert | −0.66 | 2.26 | 24.0% | 20.6 ± 3.5 | 18.0% | 20.4 ± 5.0 |
| latents | three frames and previous actions | noise 2.14 in 10% of the drives, half of every batch, encoder from expert | −0.02 | 2.28 | 41.0% | 19.1 ± 2.8 | 6.5% | 9.4 ± 3.4 |
| latents | three frames and previous actions | noise 2.14 in 25% of the drives, encoder from expert | −0.05 | 2.32 | 54.5% | 20.7 ± 1.3 | 9.0% | 10.5 ± 4.1 |
| latents | three frames and previous actions | noise 2.14 in 50% of the drives, encoder from expert | 0.39 | 2.43 | 53.0% | 20.1 ± 2.4 | 2.0% | 6.5 ± 1.5 |
| latents | three frames and previous actions | noise 2.14 | 0.62 | 3.21 | 47.0% | 19.3 ± 2.8 | 1.5% | 6.5 ± 0.6 |
| latents | three frames and previous actions | noise 2.14, encoder from expert | 0.80 | 3.32 | 42.5% | 17.5 ± 1.7 | 0.0% | 5.6 ± 1.4 |
| latents | three frames and previous actions | bursts 2.14 | −0.27 | 2.73 | 5.5% | 43.6 ± 10.0 | 28.0% | 34.4 ± 6.9 |
| images | single frame | expert | −2.99 | 0.76 | 2.0% | 43.0 ± 2.0 | – | – |
| images | single frame | noise 2.14 | −0.02 | 1.80 | 4.0% | 40.0 ± 2.3 | – | – |
| images | single frame | bursts 2.14 | 0.16 | 1.74 | 26.0% | 23.1 ± 1.0 | – | – |
| images | three frames | expert | 0.68 | 0.47 | 3.0% | 2.1 ± 1.2 | – | – |
| images | three frames | noise 2.14 | 0.78 | 0.89 | 0.0% | 1.6 ± 0.3 | – | – |
| images | three frames | bursts 2.14 | 0.72 | 0.45 | 0.0% | 1.2 ± 0.3 | – | – |
| images | three frames and previous actions | expert | 0.83 | 0.45 | 2.5% | 1.8 ± 1.4 | – | – |
| images | three frames and previous actions | noise 2.14 | 1.01 | 0.50 | 0.0% | 1.2 ± 0.3 | – | – |
| images | three frames and previous actions | bursts 2.14 | 1.00 | 0.47 | 1.0% | 1.8 ± 0.9 | – | – |
