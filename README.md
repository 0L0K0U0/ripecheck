# RipeCheck

Grade an oil palm fresh fruit bunch (FFB) as **unripe, ripe or overripe** from one photo, using classical
computer vision (OpenCV, no trained model). A Flask web app with a hand-built front end.
Built for AIT204 Assignment 2, based on Udos & Lim (2026), *Seeing ripeness differently*, Bernama.

It is a decision aid, not a replacement for a harvester's judgement. Part of that judgement (loose fruit on the
ground, empty sockets) is only partly visible in one photo.

## Quick start

- **Windows with Anaconda:** double-click `start_windows.bat`.
- **macOS:** double-click `start_mac_linux.command` (if nothing happens, run `chmod +x start_mac_linux.command` once).
- **By hand** (any system, Python 3.10 or newer):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The first launcher run creates a conda environment called `ripecheck` and installs the packages (a few minutes).
The app opens at http://127.0.0.1:5057. Set `PORT=8000` to use another port, `NO_BROWSER=1` to stop it opening a
browser. To stop it, press Ctrl+C.

## Using the app

1. **Grade a bunch.** Take a photo or use **Choose a file** to upload an outdoor sample from `data/demo_easy/`. Drag a box around the whole bunch (arrow keys
   move the box, Shift+arrows resize it). The grade, the reasons and the photo checks appear on the slip.
   The tabs under the photo show the outline, the colour map, the edges, a before/after slider and every
   processing step.
2. **Views of a bunch.** Add two or three photos of the same bunch. Their features are averaged before grading.
3. **Block planner.** Save a bunch to a block (A1, B2...). Blocks are ordered by a simple illustrative rule. Saved in
   the browser only; download a CSV.
4. **Test a set.** Upload many photos. File names containing `unripe`, `ripe` or `overripe` (including the bundled `data/demo_easy/` samples via **Use the sample photos**) are scored.

## How the grade is made

| Step | Technique | What it does |
|---|---|---|
| 1 | Bilateral filter | Smooths noise and keeps edges |
| 2 | CLAHE on LAB lightness | Local contrast boost, used for the edge map |
| 3 | HSV and LAB colour spaces | Colour classes and redness |
| 4 | GrabCut from your box (or HSV rules, or k-means) | Cuts the bunch out; foliage removed by hue |
| 5 | Opening, closing, largest component | Cleans the cut-out |
| 6 | Canny edges | Edge density inside the bunch |
| 7 | Contours | Holes (empty sockets, gaps) and solidity; features; rules |

Features (measured inside the bunch, away from its outline, ignoring glare and deep shadow):
`dark_ratio`, `orange_ratio`, `red_ratio`, `hole_ratio`, `edge_density`.

Rules, checked in this order:
1. dark share >= `t_dark` -> **unripe**
2. over-ripe score >= `t_over` -> **overripe** (score = weighted deep red, gaps and rough surface, each scaled to 0-1)
3. orange share >= `t_orange` -> **ripe**
4. otherwise -> **uncertain**

The **margin** is how far the deciding value is past its threshold. Below `margin_min` the result is **uncertain**.
Before grading, **photo checks** (bunch size, evenly lit pixels, sharpness, exposure, foliage, fruit-like colour)
can return **not gradable** with a reason and a fix, instead of guessing.

Two design choices to know about:
- **Colour is measured before CLAHE by default.** CLAHE equalises each tile, so it changes absolute brightness,
  which the dark rule relies on. Tick *Measure colour after the contrast boost* to compare.
- **Gray-world white balance is off by default.** It assumes the scene averages to grey, which an orange bunch
  filling the frame breaks.

## Evaluation

The bundled outdoor photos are split into `data/train/`, `data/test/`, and `data/demo_easy/` (each arranged into `unripe/`, `ripe/`, and `overripe/` folders, with `labels.csv` grouping photos by bunch).

- **Reproduce the report's offline decision-tree evaluation (with HSV fallback):**
  ```bash
  python evaluate_shallow_tree.py --hsv-fallback
  ```
- **Calibrate grading thresholds on the training split (writes `thresholds.json`):**
  ```bash
  python calibrate.py data/train
  ```
- **Evaluate the rule-based pipeline on the test split (writes `results/`):**
  ```bash
  python evaluate.py data/test
  python evaluate.py data/test --fuse-views                    # one grade per bunch
  python evaluate.py data/test --ablation --train data/train   # per-technique ablation
  python evaluate.py data/test --tree data/train               # depth-3 decision tree (needs scikit-learn)
  ```

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask server (the only web code in Python) |
| `cv_pipeline.py` | All computer vision and the grading rules |
| `templates/index.html`, `static/style.css`, `static/app.js` | The front end |
| `calibrate.py`, `evaluate.py`, `dataset.py`, `metrics.py` | Calibration and evaluation |
| `evaluate_shallow_tree.py` | Offline decision-tree evaluation |
| `evaluate_demo_boxes.py` | Whole-image and manual-box comparison |
| `thresholds.json` | Current grading thresholds |
| `data/demo_easy/`, `data/train/`, `data/test/` | Outdoor demo, training, and test photos |
| `start_windows.bat`, `start_mac_linux.command` | One-click launchers |

## Known limits

- Light, shadow and the phone camera change colour. Thresholds are calibrated for one set of conditions.
- Ripe versus overripe is hard to separate from colour alone.
- GrabCut can include background that looks like fruit, and the k-means mode is experimental.
- One photo shows one side of the bunch. Use several views.
- It grades colour and texture only. It does not count loose fruit on the ground.
- The block planner order is an illustration, not an agronomic rule.

## Acknowledgements

- OpenCV, NumPy and Flask are open-source libraries.
- Outdoor photos are from the [Outdoor Tenera Oil Palm Fruit Image dataset](https://doi.org/10.5281/zenodo.11114885).

## Reference

Udos, W., & Lim, K. S. (2026, July 22). Seeing ripeness differently. *Bernama*. https://bernama.com/en/thoughts/news.php?id=2581455
