# The BananaSeg paper: settings and analysis code

[Sakano, Hirabayashi & Kawai (2026)](https://doi.org/10.64898/2026.12.15.774033). This page gives the settings used in the paper, so you can run BananaSeg the same way on your own images, and the scripts behind every figure and table.

## Segment your images with the paper's settings

The plugin keeps the behaviour used in the paper, including the points listed under
[Known behaviour](../README.md#known-behaviour), so these settings run the same pipeline as in the paper.
The model's output itself varies from run to run.

The commands below are the settings used in the paper, one run per image.
For the contact-site statistics the paper merged three runs per image. That step is in [Run order](#run-order) below.

### 2D electron micrographs (as in Fig. 2)

SEM images of thin sections of cultured cells, mitochondria and ER:

```bash
bananaseg images/*.png \
    --target "mitochondria, endoplasmic reticulum" \
    --context "Scanning electron micrograph (backscattered electrons, membranes appear dark) of a mouse embryonic fibroblast, 5.26 nm/pixel. In this thin section the endoplasmic reticulum appears as long thin tubules and sheets, but also as short segments and small round or oval profiles (cross-sections of tubules), often lying right next to or touching mitochondria. Mitochondria have a double membrane and cristae." \
    --exclude-helpers vesicle,ribosome \
    --thinking high --size 2K --strict --out results/
```

`--exclude-helpers vesicle,ribosome` drops look-alike classes that took small ER profiles in the paper's images.
Change the cell type, the pixel size and the contrast in `--context` to match your images.

### FIB-SEM volumes of cells (as in Fig. 1b–d)

Mitochondria, ER, nucleus and lysosomes in a HeLa cell, every fourth slice:

```bash
bananaseg stack.tif \
    --target "mitochondria, endoplasmic reticulum, nucleus, lysosome" \
    --context "FIB-SEM slice of a HeLa cell, 4 nm/pixel, membranes appear dark. The nuclear envelope counts as endoplasmic reticulum, not nucleus. Mitochondria include their outer membrane. Endoplasmic reticulum must be painted as solid filled shapes covering both membranes and the lumen between them, never as thin outlines." \
    --slices all --stride 4 --stretch 1,99.8 --vote3d "mitochondria, lysosome" \
    --thinking high --size 2K --strict --out results/
```

- `--stretch 1,99.8` stretches the contrast of each slice (8-bit FIB-SEM data are often low in contrast).
- `--stride 4` sends every fourth slice and fills the slices in between by interpolation. The paper scored only the slices that were sent.
- `--vote3d` makes each mitochondrion and lysosome one class through z (Methods of the paper).
- The last three sentences of `--context` state the labelling conventions of the OpenOrganelle annotation. Replace them with your own conventions.
- Slices are downscaled to 2,048 px on the long side. In the paper each slice was a field about 1,500 px wide, so crop large slices into fields of that size if small structures matter.

### FIB-SEM of tissues (as in Fig. 1e)

One field per volume, with at most three look-alike classes:

```bash
bananaseg field.png \
    --target "mitochondria, endoplasmic reticulum, nucleus" \
    --context "FIB-SEM image of mouse liver tissue, 8 nm/pixel, membranes appear dark." \
    --stretch 1,99.8 --max-helpers 3 \
    --thinking high --size 2K --strict --out results/
```

The same one-sentence description was used for every tissue, with the organism, tissue and pixel size changed.

### The same settings in napari

| Command line | napari widget |
|---|---|
| `--target` | **Segment** |
| `--context` | **Context** |
| `--mode auto` | **Mode**: auto |
| `--stretch 1,99.8` | **Post-processing**: Stretch contrast |
| `--slices all --stride 4` | **Slices**: Scope `All slices`, Every N-th slice `4` |
| `--vote3d "mitochondria, lysosome"` | **Slices**: 3D object vote |
| `--size 2K --thinking high` | **Model / API**: Output size `2K`, Thinking `high` |

`--exclude-helpers`, `--max-helpers` and `--strict` are available on the command line only.
In the widget the chat model may propose up to four look-alike classes, and none is excluded.

### Writing the sample description

The description is the main thing you tune. In the paper it said:

1. what the image is (microscope, contrast, for example "membranes appear dark"),
2. the cell or tissue and the pixel size,
3. how the targets look in these images, if they can be mistaken for something else,
4. labelling conventions that matter for your analysis (for example whether the nuclear envelope counts as ER).

Check the result on a few images and change the description before running many.
Every result folder has `prompt.txt` with the instruction that was sent and `helpers` in `report.json` with the look-alike classes the chat model chose.

## Analysis code

Scripts used for the figures and tables of Sakano, Hirabayashi & Kawai (2026). They are kept as run;
they are not part of the plugin.

- `hela_heinrich/`: HeLa (OpenOrganelle jrc_hela-2) comparison with COSEM networks (Fig. 1b–d)
- `public/`: other annotated public volumes (Fig. 1e)
- `nagao_fig6c/`: ER–mitochondria contact experiment, 200 SEM images (Fig. 2)
- `baselines/`: baseline tools (µSAM2, SAM 3, DeepContact, MitoNet, QuantEM)
- `supp_fig2/`: output-format conditions on one public HeLa slice (Supplementary Fig. 2)
- `figures/`: figure and table scripts (`readme_media.py` makes the README screenshot)

Paths: the scripts expect the data under `~/dataset/`.

## Run order

Contact-site experiment (Fig. 2, Supplementary Figs 3 and 4, Supplementary Tables 1 and 2):

```bash
cd paper/nagao_fig6c
bash run_ensemble.sh 1 2 3        # three BananaSeg runs of the images in runs/final_r1_todo.txt (Gemini API; costs money)
python ensemble.py final_r1 final_r2 final_r3 --out final_ens200          # merge
python eval6c.py ~/dataset/159_nagao_llps/runs/{final_r1,final_r2,final_r3,final_ens200,deepcontact,quantem,musam2_s0.5}
python supp_stats.py                                                       # statistics in the text, Supp. Table 1
python supp_table2.py                                                      # tokens and run time, Supp. Table 2
cd ../figures
python fig2.py --sharey --cap=0.2                                          # Fig. 2 as submitted
python supp_table1.py; python supp_figs.py                                 # Supp. Table 1, Supp. Figs 2-4
```

Supplementary Fig. 2 (public HeLa slice of Fig. 1b, one call per output condition; Gemini API, costs money):

```bash
python paper/supp_fig2/run_hela.py     # writes ~/BananaSeg_supp_fig2_hela_raw, read by figures/supp_figs.py
```

HeLa and public volumes (Fig. 1, Supplementary Table 3):

```bash
cd paper/hela_heinrich; python fetch_wide.py CROP Z ...   # wide fields around the eval crops (then bananaseg, see Methods)
cd ../public; python fetch_gt_fields.py; bash run_gt_fields.sh runs/r2_max3 3   # Fig. 1e fields and runs
cd ../figures
python source_fig1c.py      # Fig. 1c source data (needed by fig1.py)
python fig1.py; python supp_table3.py
```

Baseline commands used (outputs scored by `eval6c.py` and `hela_heinrich/eval_baselines.py`):

```bash
# contact-site images (input_blind) and HeLa wide slices (input)
python baselines/run_deepcontact.py input_blind runs/deepcontact 5.26 cell+sem   # 5.26 nm/px as in the sample description
python baselines/run_deepcontact.py input baselines/deepcontact 4 cell+sem       # HeLa, 4 nm/px
python baselines/run_musam2.py input_blind runs/musam2_s0.5 0.5                 # and 1.0; HeLa likewise
python baselines/run_sam3.py input_blind runs/sam3                               # thresholds 0.5 and 0.3; 0.3 used
python baselines/run_quantem.py nagao; python baselines/run_quantem.py hela
python baselines/run_mitonet.py hela 0.25 stretch   # best of 5 settings (0.25 + stretch; 0.5 and 1 with and without)
```

The runs themselves are not deterministic (the Gemini models give different results on repeated calls);
everything from the saved label images on is deterministic.
