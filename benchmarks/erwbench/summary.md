# ERWBench Visual RSI `2.0-rsi5`

December 2, 2026 · Full pack: 38 PET-generated cases + 12 reused A1 cases (N=50).

| Rank | Model | Input | Overall ↑ | Fidelity | Temporal | Sharpness | Endpoint |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Echo-RoboWorld | Action | **75.32** | 68.74 | 83.01 | 66.79 | 65.98 |
| 2 | Cosmos 3 Nano | Open I2V | 71.55 | 69.78 | 74.76 | 87.07 | 66.19 |
| 3 | DreamDojo | Action | 58.79 | 69.73 | 49.50 | 82.23 | 65.60 |
| 4 | LingBot-Video | Open I2V | 57.62 | 63.47 | 49.04 | 84.05 | 55.69 |
| 5 | Ctrl-World | Action | 57.17 | 59.21 | 55.46 | 15.43 | 58.42 |
| 6 | IRASim | Action | 44.85 | 56.40 | 34.59 | 22.28 | 53.19 |

Frozen videos were rescored without re-inference. Predictions are bicubically resized to the untouched 640×480 reference raster. The matched window scores 1–4 s futures plus the 5 s endpoint. Overall is 30% canonical fidelity, 50% temporal quality, and 20% endpoint quality; sharpness is reported only. Within temporal quality, flow-warp MAE, flow-warp p95, macro drift, and FPS have weights 55%, 25%, 15%, and 5% respectively.

Echo leads Cosmos by 3.77 points and wins 40/50 cases. This is a mixed-input comparison: the two open I2V models receive the first frame and PE-v3 caption, but no EEF control. Scores are local diagnostics (`official_leaderboard=false`, `globally_held_out=false`), not generalization claims. Action-only and 38-case subsets are available in `scores.json`.
