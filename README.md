<p align="center"><img src="https://raw.githubusercontent.com/neurobiology-ut/napari-bananaseg/main/docs/logo.png" alt="BananaSeg" width="480"></p>

English | [日本語](https://github.com/neurobiology-ut/napari-bananaseg/blob/main/README.ja.md)

# BananaSeg

**BananaSeg** (`napari-bananaseg`) segments organelles and other structures in microscopy images **without training**.
You type what to segment ("mitochondria, endoplasmic reticulum") and a one-sentence description of the sample.
A chat model (`gemini-4-neon`) writes the instruction, and an image-generation model (`gemini-nano-banana-3`)
repaints each structure in its own colour. BananaSeg turns the colours back into a Labels layer.

- No annotation, no training, no local GPU
- Works in [napari](https://napari.org) (2D, 3D and nD) and from the command line
- Saves every request (input, prompt, raw output) so each result can be checked
- The method of the paper by [Sakano, Hirabayashi & Kawai (2026)](https://doi.org/10.64898/2026.12.15.774033), with the code for every figure in [`paper/`](https://github.com/neurobiology-ut/napari-bananaseg/blob/main/paper/README.md)

![EM slice and BananaSeg labels](https://raw.githubusercontent.com/neurobiology-ut/napari-bananaseg/main/docs/example_hela.jpg)

*Left, a FIB-SEM slice of a HeLa cell (OpenOrganelle jrc_hela-2, CC BY 4.0). Right, BananaSeg labels in automatic mode without training: mitochondria (green), ER including the nuclear envelope (magenta) and nucleus (blue).*

## Installation

Install into its own environment, not into your system Python. With conda (or mamba):

```bash
conda create -n bananaseg -c conda-forge python=3.11 napari pyqt
conda activate bananaseg
pip install napari-bananaseg
napari
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 bananaseg-env
source bananaseg-env/bin/activate          # Windows: bananaseg-env\Scripts\activate
uv pip install "napari[pyqt6]" napari-bananaseg
napari
```

napari itself is not a dependency of the package, so the command-line tool (`bananaseg`) can be
installed without it; leave out `napari` above if you only need the command line.

For development (tests included):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[testing]"   # includes napari[pyqt6]
.venv/bin/napari -w napari-bananaseg
```

Open it from `Plugins → BananaSeg`.

### API key
Paste the key you got from [Google AI Studio](https://aistudio.google.com/apikey) into the **Gemini API key** box at the top of the widget,
then press **Save & test**. With "Remember in Keychain" checked, the key is saved to the system keychain (macOS Keychain,
Windows Credential Manager or the Linux Secret Service, via `keyring`; never to a plain file),
and it is loaded automatically the next time you start napari. **Test** checks the key and model access without generating an image (no image cost).
**Forget** deletes it from the keychain. Setting the environment variable `GEMINI_API_KEY` also works
(the command-line tool tries the environment variable first, the widget the keychain first).
For Gemini for business / Vertex, enter a GCP project in "Project" (or set `BANANA_GCP_PROJECT`).

### Your images are sent to Google

Every slice you segment is uploaded to the Gemini API (Google). Check that your data may be sent to
an external service (unpublished or patient data, agreements with collaborators) before you use it,
and check Google's terms for your account type on whether inputs are used for training.

### Cost

In the paper's runs (auto mode, one 2D EM image, thinking high), one image cost about
US$0.27 (Gemini chat model plus image model, December 2026 prices). Prices change; `report.json`
records the token counts of every call so you can recompute the cost.

## Quick start

In napari:

![The BananaSeg panel in napari, filled in with the settings for a HeLa FIB-SEM volume, before pressing Segment](https://raw.githubusercontent.com/neurobiology-ut/napari-bananaseg/main/docs/napari_hela.png)

1. Open an image and start `Plugins → BananaSeg`.
2. Paste your Gemini API key and press **Save & test** (see [API key](#api-key)).
3. In **Segment**, type the targets, for example `mitochondria, endoplasmic reticulum`.
4. In **Context**, describe the sample in one or two sentences (see [Writing the sample description](https://github.com/neurobiology-ut/napari-bananaseg/blob/main/paper/README.md#writing-the-sample-description)).
5. Leave **Mode** on `auto` and press **Segment**.

From the command line:

```bash
export GEMINI_API_KEY=...
bananaseg em.png --target "mitochondria, endoplasmic reticulum" \
    --context "Scanning electron micrograph of a cultured cell, 5 nm/pixel, membranes appear dark." \
    --out results/
```

The labels are in `results/em/labels.tif` (1, 2, ... in the order of `--target`, 0 background).

## How it works

Nano Banana 3 is an image *generation* model. Its API has no mode that returns segmentation results
(the `mask` input is for specifying which region to edit). So this plugin:

1. Normalizes the slice to 8-bit RGB using the layer's contrast limits.
2. Downscales the long side to 2048 px or less and **pads it with black** to the nearest supported aspect ratio, so there is no stretching.
3. Draws Points and Boxes on the image as **magenta markers** (visual prompts).
4. Requests a lossless PNG output in one of the modes below and converts the colours back to labels.
5. Removes the padding, resamples back to the original size, fills tiny holes (optionally all holes) and removes small objects.

### Flow of one run

![Flow of one run: in auto mode Gemini 4 Neon finds look-alike structures and writes the prompt (you may edit it), in the other modes the built-in prompt or your own prompt is used, then Nano Banana 3 repaints every slice and the colours become labels](https://raw.githubusercontent.com/neurobiology-ut/napari-bananaseg/main/docs/flow.png)

The prompt is decided once per run and used for every slice. Every prompt that is sent is saved
with the result (see [Logs](#logs)).

**auto mode** runs the three steps (helpers, prompt, painting) in one go when you press Segment,
and writes its own prompt. The prompt is shown, read-only, in the panel's prompt box. To see it
before painting, press **Ask Gemini (Neon) to write it** first. Segment then uses that prompt and
the same helpers.

To edit Neon's prompt before painting, tick **Edit Neon's prompt before painting** and press
**Ask Gemini (Neon) to write it**. The panel shows the colour of each class (targets and helpers),
for example *#00FF00 mitochondria (target) · #FF0000 vesicle (helper)*. Edit the prompt, keep every
colour, and press Segment. The same helpers are used, and BananaSeg will not run if a colour is
missing. On the command line:

```bash
bananaseg em.tif --target "mitochondria" --plan-only --out plan       # writes plan/em/prompt.txt and helpers.txt
# edit plan/em/prompt.txt, then
bananaseg em.tif --target "mitochondria" --helpers "$(cat plan/em/helpers.txt)" \
    --prompt-file plan/em/prompt.txt --out results
```

**Custom prompt** (the other modes; `--prompt-file` on the command line) replaces the
built-in prompt. **Load built-in prompt** gives a starting point. In the text,

- `{target}` becomes the Segment field and `{context}` the Context field
- `{classes}` becomes the colour of each class, for example *every mitochondria in solid green
  (#00FF00); every endoplasmic reticulum in solid red (#FF0000); the other pixels will be solid black*.
  It names the classes and colours only. Describe each class in your own sentences around it.

The output is still read according to the mode: white in binary, green in overlay, and in classes
and auto mode the class colours in the order of the Segment field (then the helpers). So in those
modes the prompt must contain `{classes}` or name every class colour, or BananaSeg will not run it.

### Modes

| Mode | What the model is asked for | Output |
|---|---|---|
| **auto** (default) | Gemini 4 Neon looks at the image, picks up to 4 look-alike structures as *helper classes* and writes a multi-class prompt; Nano Banana 3 paints every class in its own solid colour on black | only your target class(es); helpers optionally as a separate layer |
| classes | the comma-separated classes you list, one colour each on black | one label per class |
| overlay | target painted bright green on the unchanged image | binary |
| binary | target white, everything else black | binary (optionally split into components) |
| instances | each object in a distinct colour on black | instance labels |
| cutout | target kept, background transparent | binary |

Why auto: asked for a single class (white on black), the model tends to paint the *outlines of
similar structures* as the target (e.g. mitochondrial membranes as ER). Giving those structures
their own colour removes this (see the paper).

### Command line / scripts (no napari needed)

```bash
export GEMINI_API_KEY=...
bananaseg em.png --target "endoplasmic reticulum" --thinking high --out results/
bananaseg stack.tif --target mitochondria --slices all --stride 4      # 3D
bananaseg em.tif --target "mitochondria, endoplasmic reticulum" --context "cultured neurons, SEM" \
    --stretch 1,99.8 --max-helpers 4 --exclude-helpers vesicle,ribosome --strict
bananaseg stack.tif --target "mitochondria, endoplasmic reticulum" --slices all --vote3d mitochondria
```

Options used in the paper:

| Option | Meaning |
|---|---|
| `--mode auto` (default) | the chat model picks helper classes and writes the prompt |
| `--thinking high` (default) | the image model's reasoning level |
| `--stretch LO,HI` | stretch each slice to these percentiles of its non-zero pixels before sending (low-contrast 8-bit EM) |
| `--max-helpers N` | most helper classes the chat model may propose (default 4); targets plus helpers are capped at 7 colours |
| `--helpers A,B` / `--exclude-helpers A,B` | give the helper classes yourself / drop proposed helpers whose name contains these words |
| `--strict` | fail instead of falling back (built-in prompt, generic helper or another chat model) when the chat model fails |
| `--vote3d A,B` | 3D: object vote over the slices for compact classes (see "Known behaviour") |
| `--chat-model` | chat model (default `gemini-4-neon`; without `--strict` the newest available Flash model is used if your key cannot use it) |

When processing several images, a failed image is reported and the run continues; the exit code is 1
if any image or slice failed.

Each image gets `labels.tif`, `helpers.tif` (auto), `prompt.txt`, `report.json` and a
`requests/` folder with every request (input, exact prompt, parameters, raw output).

### 3D / nD

- The **slice axis** can be any leading axis. The other leading axes (such as T and C) stay fixed at the viewer's current position.
- `Current slice`, `All slices` or `Slice range`.
- **Every N-th slice**: only every N slices are sent to the model, and the slices in between are filled by **signed distance (shape) interpolation**. This cuts the cost to 1/N.
- **Link object ids through slices**: matches labels between adjacent slices by IoU, so one object keeps the same label id through z.
- Parallel requests, a retry on 429/5xx, and an in-memory cache (re-running the same slice with the same prompt is free).
- A slice that fails is interpolated from the slices on either side, and the failure is reported.
- Asks for confirmation before sending more than 20 requests.

### Logs

The widget saves every request (input image, exact prompt, parameters, raw output) under
`~/BananaSeg_logs/<session>/` by default; untick "Save every request" under Model / API to turn it off.
The command-line tool writes the same to the `requests/` folder of each result.

### Known behaviour

- **3D vote**: only the classes named in the vote (for example mitochondria and lysosomes) and the
  helper classes take part. Their pixels are joined into 3D components, and each component takes its
  majority class. A small target object touching a large helper region can therefore be removed.
  Pixels of other classes, and unpainted pixels, are never changed. So if a mitochondrion is painted
  as ER, or left out, in one slice, the vote does not correct it.
- **Clean-up**: holes of up to 64 px inside a class are filled with that class, even if another class
  sits in the hole. With "Fill holes", any enclosed region is filled.
- **Points and boxes** are used by the built-in prompts only. In auto mode and with a custom prompt
  they are drawn on the image but not mentioned in the prompt.
- If the model returns another aspect ratio than requested, its output is resized to fit.

## Using the paper's settings

The commands and sample descriptions used in the paper (2D electron micrographs, FIB-SEM volumes of cells and of tissues),
the matching napari settings and how to write the sample description are in [`paper/README.md`](https://github.com/neurobiology-ut/napari-bananaseg/blob/main/paper/README.md#segment-your-images-with-the-papers-settings).

## Development

```bash
xvfb-run -a .venv/bin/python -m pytest tests   # runs offline, without the real API (Linux: xvfb for the widget tests)
NAPARI_BANANA_MOCK=1 .venv/bin/napari # check the UI with the mock backend (a threshold)
```

Note: on macOS, `QT_QPA_PLATFORM=offscreen` crashes the napari viewer with a segfault, so run the widget tests on the normal platform.

## Citation

If you use BananaSeg, please cite: T. Sakano, Y. Hirabayashi & H. Kawai, "BananaSeg: training-free
organelle segmentation in electron microscopy with a generative image model", bioRxiv (2026), https://doi.org/10.64898/2026.12.15.774033.
See `CITATION.cff`.

## Limitations and caveats

- Like any automatic segmentation, the labels can contain errors. Check them and correct them with napari's Labels editing tools.
- Slice-by-slice processing does not see 3D context. The linking and interpolation steps add consistency.

---

BananaSeg is an independent project. It is not affiliated with, sponsored by or endorsed by Google.
"Gemini" and "Nano Banana" are trademarks of Google LLC.
