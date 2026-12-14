# Finding Unrecorded Shipwrecks in Irish Waters with Machine Learning

EE 460 final project, Rochan Kavulli

Ireland has about 18,000 shipwreck records but most have no known position. This project looks for wrecks in INFOMAR's
free sonar depth maps. It compares simple models on hand made features against a CNN, tests them on survey areas they
never saw, and adds an agent that decides which models are worth running on each object. The write-up is in
[`report/report.pdf`](report/report.pdf).

| Held out survey legs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Logistic regression | 0.797 | 0.95 | 0.66 |
| RBF SVM | 0.825 | 0.92 | 0.69 |
| CNN | 0.748 | 0.81 | 0.62 |
| Boosted trees | 0.832 | 0.99 | 0.66 |
| Boosted trees + CNN | 0.842 | 0.99 | 0.67 |

## Setup

Python 3.12. The dataset and trained models are in the repo, so no downloads and no API keys are needed.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run it

```
python src/demo.py             # live demo: input, preprocessing, inference, metrics, agent (about a minute)
python src/demo.py --pause     # same, waits for Enter between steps
```

The demo also writes `results/demo.html`, a page showing each object and what the agent did with it.

To reproduce everything in the report:

```
python src/train.py            # all models and experiments, 10 to 20 minutes on a laptop
python src/agent.py --train    # train the agent and compare it with fixed strategies
python src/figures.py          # redraw the figures
```

Seeds are fixed. The CNN trains on a GPU if there is one, so its numbers can move slightly between machines.

## What's in here

| Path | What it is |
|---|---|
| `src/features.py` | the 49 hand made features |
| `src/data.py` | loading and the split by survey leg |
| `src/models.py` | logistic regression, SVMs, random forest, boosted trees, PCA anomaly, CNN |
| `src/train.py` | cross validation, test scores, extra experiments |
| `src/agent.py` | the agent |
| `src/demo.py`, `src/figures.py` | live demo, report figures |
| `data/` | 7,557 seabed objects: measurements, 64x64 chips, labels |
| `models/`, `results/` | trained models, and every number used in the report |
| `pipeline/` | the national scan that produced the dataset |

### The national scan (optional)

`pipeline/` has the scripts that download INFOMAR's survey grids, find raised objects and match them to loss records.
It needs about 20 GB of disk plus `rasterio geopandas pyproj pyarrow requests tqdm`. Order: `build_inventory.py`, `fetch_and_convert.py`,
`build_raster_index.py`, `detect.py`, `candidates.py`, `cnn_rerank.py`, `stage2.py`, `geocode_nms.py`, `match_nms.py`.
`export_dataset.py` then makes `data/`. It also reads a list of candidate sites that is not in this repo, so the
national results in the report can't be fully rebuilt from here. The model results can.

## Why there are no coordinates

Wreck looting is a real problem. Survey names are replaced with numbers, and unlabelled objects that looked like possible new
wrecks were left out.

## Sources

- INFOMAR bathymetry and surveyed shipwrecks (Geological Survey Ireland and Marine Institute), CC BY 4.0, https://www.infomar.ie
- Wreck Inventory of Ireland (National Monuments Service), CC BY 4.0, https://www.archaeology.ie
- UKHO Wrecks and Obstructions, Open Government Licence, from a public copy on ArcGIS Online
- GeoNames, CC BY 4.0, https://www.geonames.org
- Libraries: NumPy, pandas, SciPy, scikit-learn, scikit-image, PyTorch, Matplotlib, rasterio, GeoPandas

## AI use

I used Claude Code to write the code for this project, and to help with the write-up and slides. I also continually used
Claude to ask questions and learn as I went.
