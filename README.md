# Micro-copilot

Micro-copilot is a research software platform for agentic fluorescence microscopy. It combines adaptive microscope acquisition, cell segmentation, lysosome and puncta quantification, channel co-localization, and optional large-language-model-assisted analysis in one desktop interface.

![Human-in-the-loop agentic microscopy research framework](images/Main_framework.png)

*Micro-copilot connects automatic imaging, real-time analysis, and researcher-guided interpretation in a human-in-the-loop agentic microscopy research cycle.*

![Micro-copilot graphical interface](images/imaging_setting_gui.png)

*The graphical interface brings Smart Imaging, Real-Time Analysis, and Co-Scientist functions into one workspace.*

[Watch the Micro-copilot demonstration on YouTube](https://youtu.be/gY-msnV3gRY)

The internal Python package retains the historical name `cellquant` for compatibility.

## Software capabilities

| Component               | Current function                                                                                                                                           |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Smart Imaging           | Combines multi-scale cell segmentation, persistent external spatial tracking, readout-intensity-agnostic phenotype feedback, and batch information-gain adaptive stopping during live microscope acquisition. |
| Real-Time Analysis      | Segments cells via a dual-scale attention network, reconstructs solid and ring-like lysosomes via a two-stage ResNet-50 pipeline, and computes k-d tree multi-channel co-localization. |
| VLM-calibrated synthesis | Translates natural-language requests into reusable Python scripts or FIJI/ImageJ macros with static AST safety checks and VLM visual verification on pilot test frames. |
| Co-Scientist interface  | Integrates distribution profiles and representative cell overlays with two-stage PubMed/Europe PMC retrieval and experiment-conditioned Elo hypothesis ranking. |

The bundled lysosome pipeline proposes candidates with Laplacian-of-Gaussian blob detection, removes false positives and merges ring-like detections with a trained classifier, and refines detected regions locally. Co-localization is calculated from the surface-to-surface distance between structures using a k-d tree search.

## Installation

Micro-copilot requires Python 3.9 or newer and Git LFS. Install and initialize Git LFS before cloning so that the bundled model weights are downloaded instead of their small pointer files:

```bash
git lfs install
git clone https://github.com/Luchixiang/Micro-Copilot.git
cd Micro-Copilot
git lfs pull
```

If the repository was cloned before Git LFS was installed, run `git lfs install` followed by `git lfs pull` inside the repository.

Create and activate a virtual environment, then install the desktop application from the project directory:

```bash
python -m pip install ".[gui]"
```

Install optional integrations only when needed:

```bash
python -m pip install ".[microscope]"  # Micro-Manager and Pycro-Manager integration
python -m pip install ".[llm]"         # OpenAI, Azure OpenAI, and Anthropic Claude VLM/LLM features
python -m pip install ".[image]"       # Additional ND2 and NRRD image readers
```

After a successful Git LFS download, Micro-copilot automatically loads the bundled cell-segmentation model from `cellquant/weights/model_0528_resize` and the puncta classifier from `cellquant/weights/model.pth`. Users do not need to edit either model path. The `CELLQUANT_CELLPOSE_MODEL` and `CELLQUANT_PUNCTA_MODEL` environment variables are optional overrides.

Cloning with Git is recommended. GitHub source ZIP archives may contain only Git LFS pointer files rather than the actual model weights, depending on the repository archive settings.

## Starting the application

Run Micro-copilot from the project directory:

```bash
python main.py
```

The installed commands and module entry point are equivalent:

```bash
micro-copilot
cellquant
python -m cellquant
```

## Image analysis

The primary offline workflow is simple: drag a microscopy image into the window, select the analysis channels, and click **Run**. Note that current segmentation model is trained for super-resolution (60 x; 100 x fluorscence microscopy image).

### Current analysis limitations

> - **4D images are not supported.** The current analysis workflow is intended for 2D images with up to four channels. Multichannel 3D stacks and time-lapse datasets are not processed volume-by-volume or slice-by-slice.
> - **Language mode and the built-in lysosome workflow are separate modes.** Enabling **Use language** disables the fixed-selector, built-in lysosome workflow. Leave **Use language** unchecked for the bundled lysosome analysis.
> - **Multi-provider VLM/LLM support.** Both custom analysis synthesis and Co-Scientist reasoning support Azure OpenAI, OpenAI, and Anthropic Claude endpoints via `cellquant/llm_config.py`.

### Built-in lysosome workflow

The built-in workflow is the recommended starting point for a 2D fluorescence image.

1. Drag a `.tif`, `.tiff`, `.png`, or `.jpg` image into the window.
2. In **Segmentation**, select the cell channel and confirm the segmentation model and diameter.
3. In **Analysis**, select the channel containing the lysosome or puncta signal. Select one or two additional channels when co-localization measurements are required.
4. Keep **Use language** unchecked.
5. Adjust the puncta and co-localization distance thresholds if required.
6. Click **Run**.

Micro-copilot segments the cells, performs puncta analysis, restores the cell mask in the display, and writes the results beside the input image. Selecting two or more puncta channels produces both directional co-localization comparisons.

![Segmentation and analysis settings](images/analysis_setting_gui.png)

### VLM-calibrated custom analysis

Language mode is intended for user-defined analysis that is not handled by the built-in lysosome workflow. It requires a configured VLM/LLM endpoint (Azure OpenAI, OpenAI, or Anthropic Claude) and the `llm` optional dependency.

1. Enter the provider endpoint, API key, optional API version, and model name in the **Analysis** panel, then click **Save**.
2. Enter an instruction that identifies the target structure and channel, for example: `segment the nucleus in channel 1 and calculate its morphology`.
3. Select **LLM Python script** or **LLM FIJI macro**.
4. Enable **Use language**, then click **Run**.

Python mode validates generated scripts via static AST safety checks, executes candidate scripts on pilot test frames, and uses a VLM critic to inspect side-by-side raw fluorescence and segmentation contour overlays (up to three calibration rounds) before caching the verified routine for direct streaming across incoming frames. FIJI mode requires `FIJI_PATH` or `IMAGEJ_PATH` to point to a working Fiji/ImageJ executable. Generated scripts, verification metadata, masks, previews, and per-cell tables are saved with the experiment outputs.

Generated analysis code must be reviewed and validated for each biological context. Use this mode only with a trusted endpoint and trusted instructions. The current release does not display the custom segmentation mask as a GUI overlay; the result is saved to disk.

#### LLM / VLM configuration

Settings can be entered in the GUI or supplied through environment variables (Azure OpenAI, OpenAI, or Anthropic Claude):

```bash
# Option 1: OpenAI / OpenAI-compatible
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-5.6"

# Option 2: Azure OpenAI
export AZURE_OPENAI_API_KEY="..."
export AZURE_OPENAI_ENDPOINT="https://..."
export AZURE_OPENAI_API_VERSION="2024-10-21"
export AZURE_OPENAI_MODEL="your-deployment-name"

# Option 3: Anthropic Claude
export ANTHROPIC_API_KEY="..."
export CELLQUANT_LLM_PROVIDER="anthropic"
```

Do not store credentials in the repository. GUI settings are written outside the source tree under `~/.cellquant/` with restricted file permissions (`0600`).

## Smart Imaging and microscope control

Smart Imaging uses Micro-Manager through Pycro-Manager to configure channels, exposure times, time-lapse acquisition, Z acquisition, output paths, and target cell counts. During live acquisition, inspected and imaged stage bounding boxes are recorded in persistent external spatial records (`ImagedAreaTracker`) for exact rectangle-union overlap queries, while streaming organelle counts from Real-Time Analysis update a readout-intensity-agnostic spatial yield weight (`PhenotypeFeedbackController`). Setting `CELLQUANT_ADAPTIVE_STOP=1` enables online batch-to-batch distributional information-gain stopping (Jensen–Shannon divergence across successive 25-cell batches).

![Smart Imaging configuration](images/supp_imaging.png)

Microscope control requires a compatible Micro-Manager configuration and must be validated for each hardware setup. The application handles a disconnected microscope safely, but acquisition behavior has not been verified on every instrument.

## Output files

Analysis outputs are written beside the input image unless noted otherwise.

| Output                              | Description                                                                                        |
| ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `*_analysis_cell_seg.png`           | Cell-segmentation overlay for visual review.                                                       |
| `*_analysis_cell_mask.npy`          | Labeled cell mask used for analysis.                                                               |
| `*_structure_chan*_cell*_time*.csv` | Per-punctum position, pixel count, intensity, nuclear distance, and channel co-localization flags. |
| `*_colocalization.csv`              | Per-cell directional co-localization counts, ratios, intensities, and distance threshold.          |
| `*structure_chan*.png`              | Puncta detection preview for each analyzed channel.                                                |
| `*_<object>_chan*_llm_seg.png`      | Preview generated by an LLM-customized analysis.                                                   |
| `*_<object>_chan*_cell*_time*.csv`  | Per-cell measurements from an LLM-customized analysis.                                             |
| `llm_custom_analysis/`              | Cached generated Python scripts or FIJI macros and their metadata.                                 |
| `llm_custom_analysis_outputs/`      | Intermediate inputs and masks produced by custom analysis.                                         |

## Bundled models

The default model files are included in `cellquant/weights/`:

- `model_0528_resize` is the cell-segmentation model shown in the GUI as **Micro-copilot (bundled)**.  Its saved 170.89-pixel diameter is loaded automatically.
- `model.pth` is the puncta classifier used to distinguish true detections, false positives, and ring-like structures.

The following environment variables override the bundled weights:

```bash
export CELLQUANT_CELLPOSE_MODEL="/path/to/cell-segmentation-model"
export CELLQUANT_PUNCTA_MODEL="/path/to/puncta-classifier.pth"
```

Other Cellpose models listed in the interface may require network access when first selected.

## Testing

Install the test dependencies and run the suite from the project directory:

```bash
python -m pip install ".[test]"
python -m pytest -q
```

The current release passed the 2D drag-and-run GUI smoke test, the bundled segmentation and puncta-model checks, two-channel co-localization export tests, and the local automated suite.

## Citation and attribution

If Micro-copilot contributes to published work, please cite the software repository and release version. Publication citation details will be added when available.

The segmentation engine is derived from [Cellpose](https://github.com/MouseLand/cellpose). Retain the included copyright notice and cite the relevant Cellpose publications when using or redistributing this software.

## License

This repository is distributed under the BSD 3-Clause License. See [LICENSE](LICENSE) for the complete terms.
