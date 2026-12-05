#!/usr/bin/env python3
"""Website static assets: brain mesh (uint16 quantised) + web copies of the camera-ready NeurIPS 2026 figures.

Figures (2026-12-05): camera-ready numbering, versions and short captions.
- Figs 2-5 are vector in the published PDF. They are rendered from the matching PDFs in the preservation bundle
  (PRES); each was checked number-for-number against the published camera-ready PDF.
- Figs 7, 9, 11 and 15 are raster in the published PDF. build/cr_figures/ holds each embedded image at native size and
  the figure area cropped from its page (see build/cr_figures/README.txt).
figures.json carries only what the page shows (no source paths); source paths go to build/static_manifest.json.
Usage: python3 make_static.py [--figures-only]   (needs PyMuPDF/fitz, Pillow, numpy)
"""
import argparse, json, os
import numpy as np
from PIL import Image
import fitz

W = "/scratch/sd5963/AlphaBrain/Alphabrain_staging/website_lfpformer_2026-11-05"
PRES = "/scratch/sd5963/NeurIPS_2026_preservation_20261112/final"
CRF = f"{W}/build/cr_figures"
MESH = "/scratch/sd5963/AlphaBrain/Alphabrain_staging/data/allen_ccf/ccf_full_mesh_step5.npz"
S = f"{W}/site"
MAX_W = 2000

ap = argparse.ArgumentParser()
ap.add_argument("--figures-only", action="store_true", help="rebuild only figures/ and data/figures.json")
args = ap.parse_args()

mesh_meta = dict(source="Allen CCF v3 root, marching cubes step 5 (ccf_full_mesh_step5.npz)")
if not args.figures_only:
    # brain mesh: CCF um (AP, DV, ML); vertices quantised to 1 um in uint16, faces uint16
    m = np.load(MESH)
    v, f = m["v"].astype(np.float64), m["f"].astype(np.int64)
    assert v.max() < 65535 and len(v) < 65535
    vq = np.round(v).astype(np.uint16)
    with open(f"{S}/data/brain_mesh.bin", "wb") as fh:
        fh.write(vq.tobytes()); fh.write(f.astype(np.uint16).tobytes())
    mesh_meta.update(n_vertices=int(len(v)), n_faces=int(len(f)), order="AP,DV,ML", unit="um")

FIGS = [  # id, group, pdf, png (None = render the pdf), title, short camera-ready caption
    ("fig2", "Main", f"{PRES}/fig3/fig3_new_composite.pdf", None, "Figure 2 · IBL 3D localization",
     "IBL 3D localization. The frozen 75k MaskPred + ManipDistc encoder with linear and Transformer (TF) readouts; "
     "“manip.” means micromanipulator coordinates are given to the readout. Error is left-hemisphere-folded 3D RMSE in µm, "
     "averaged over decoder seeds with probes weighted equally. Kabsch refinement fits the known probe geometry and uses no "
     "test-set brain coordinates. (a) Regional Kabsch RMSE on sagittal, coronal and axial views. (b) Per-channel error by "
     "Allen major division. (c) Per-probe RMSE. (d) Error before pooling, after inverse-variance channel pooling and after "
     "Kabsch. (e–h) Comparison with ViT and AnyNet by region, subject, probe and lab. Micromanipulator analyses use 118 probes "
     "because one test trajectory has zero recorded depth."),
    ("fig3", "Main", f"{PRES}/fig4/fig4_final.pdf", None, "Figure 3 · Brain-region classification across datasets and probe types",
     "Brain-region classification across datasets and probe types. (a) Balanced accuracy on Allen (116 classes), IBL (309 "
     "classes) and NeuroNexus (5 classes). Dotted lines show chance; striped bars are zero-shot transfer with no fitting on the "
     "target dataset. (b) Macro-averaged one-versus-rest ROC curves; each panel gives the highest macro AUC among the LFPformer "
     "variants. Error bars are sample SD across folds, decoder seeds or held-out sessions. IBL uses per-probe Kabsch "
     "refinement; Allen uses a per-probe PCA line fit."),
    ("fig4", "Main", f"{PRES}/fig6/fig6_scaling.pdf", None, "Figure 4 · Data, decoder and compute scaling",
     "Data, decoder and compute scaling. Colours identify MaskPred and the three geometry-aware variants; dashed lines are the "
     "base encoder (95.1M parameters), solid lines the large encoder (317.5M). Lower Kabsch-refined 3D RMSE is better. "
     "(a) Frozen linear readout vs cumulative pretraining chunks (steps × batch size 512). (b) Readout capacity at a matched "
     "budget of 17.92M chunks: linear, per-channel MLP and probe-level Transformer readouts, ordered by trainable parameters. "
     "(c) Frozen linear readout vs estimated pretraining compute."),
    ("fig5", "Main", f"{PRES}/fig5/fig_5_final.pdf", None, "Figure 5 · Coordinate predictions during self-supervised pretraining",
     "Coordinate predictions during self-supervised pretraining. Predicted vs true channel coordinates (AP, DV, ML) for a "
     "frozen base wav2vec 2.0 encoder with a linear Gaussian readout: the audio-pretrained initialization, then checkpoints "
     "after 5k (2.56M chunks) and 115k (58.88M chunks) steps for MaskPred and MaskPred with ChanDistc, ManipDistc or CCFDistc. "
     "Points are coloured by Allen major division; insets give Pearson r and RMSE in µm. Every panel uses the same 500,000 "
     "held-out IBL windows (39,615 channels) with inverse-variance pooling."),
    ("fig7", "Supplementary", f"{CRF}/fig7.pdf", f"{CRF}/fig7.png", "Figure 7 · Datasets and evaluation splits",
     "Datasets and evaluation splits. (a) 3-s LFP chunks in the Allen and IBL 75k pretraining sets and in the largest scaling "
     "run. (b–c) Session and subject splits for the Allen Brain Observatory and the IBL Brain-Wide Map; the five held-out "
     "folds hold 474k Allen and 500k IBL windows. (d) NeuroNexus sessions, class coverage and the three rotating "
     "held-out-session folds. (e) Macaque prefrontal probes: macaque A for training and validation, macaque B held out for "
     "testing. Splits are disjoint by session, subject or probe."),
    ("fig9", "Supplementary", f"{CRF}/fig9.pdf", f"{CRF}/fig9.png", "Figure 9 · Group-wise localization with Gaussian linear readouts",
     "Group-wise localization with Gaussian linear readouts. Each point compares MaskPred+ManipDistc (x axis) with a "
     "comparator (y axis): MaskPred only, ChanDistc only, CCFDistc only and MaskPred+ChanDistc, per Allen fine region, subject, "
     "probe and lab. Points above the diagonal have lower error for MaskPred+ManipDistc; the numbers count them. Window "
     "predictions are pooled per channel with inverse-variance weights, the known probe geometry is Kabsch-fitted and errors "
     "are left-hemisphere-folded; probes are weighted equally within each group. Combined objectives average eight decoder seeds."),
    ("fig11", "Supplementary", f"{CRF}/fig11.pdf", f"{CRF}/fig11.png", "Figure 11 · Depth-5 anatomical classification with Gaussian linear readouts",
     "Depth-5 anatomical classification with Gaussian linear readouts. Rows are true categories; columns are the categories "
     "obtained by mapping predicted coordinates to the Allen atlas (six regions shown, the rest pooled as Other). Cells are "
     "row-normalized percentages; values below 10% are omitted. All five systems use inverse-variance channel pooling and "
     "Kabsch fitting, with coordinates folded into the left hemisphere, on the same 362,314 test windows from the 309 fine "
     "regions. Titles give balanced accuracy (mean ± SD over eight decoder seeds for the combined objectives)."),
    ("fig15", "Supplementary", f"{CRF}/fig15.pdf", f"{CRF}/fig15.png", "Figure 15 · Combining LFP representations with the micromanipulator record",
     "Combining LFP representations with the micromanipulator record. (a) An example IBL probe on a coronal section, with its "
     "logged micromanipulator trajectory (m, dashed) and histology trajectory (y, solid); four 3-s LFP chunks from increasing "
     "depths pass through the frozen LFPformer encoder. (b) A linear readout predicts each chunk's location from its embedding "
     "and micromanipulator coordinates; a Transformer readout takes the ordered chunks of a whole probe and can use other "
     "depths through self-attention. For both, chunk predictions are inverse-variance pooled per channel and the probe geometry "
     "is fitted with Kabsch; RMSE values are for this example probe."),
]


def render(pdf, width):
    """First page of a vector PDF rendered at `width` px."""
    page = fitz.open(pdf)[0]
    z = width / page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def clean_pdf(src, dst):
    """Copy a PDF without its document metadata (no file paths or tool strings in the public copy)."""
    doc = fitz.open(src)
    doc.set_metadata({})
    doc.del_xml_metadata()
    doc.save(dst, garbage=4, deflate=True)


figs, manifest = [], []
for fid, group, pdf, png, title, caption in FIGS:
    im = Image.open(png).convert("RGB") if png else render(pdf, MAX_W)
    if im.size[0] > MAX_W:
        im = im.resize((MAX_W, round(im.size[1] * MAX_W / im.size[0])), Image.LANCZOS)
    im.save(f"{S}/figures/{fid}.webp", "WEBP", quality=90, method=6)
    sm = im.copy(); sm.thumbnail((900, 900 * 4), Image.LANCZOS)
    sm.save(f"{S}/figures/{fid}_sm.webp", "WEBP", quality=86, method=6)
    clean_pdf(pdf, f"{S}/figures/{fid}.pdf")
    for ext in (".webp", "_sm.webp", ".pdf"):
        os.chmod(f"{S}/figures/{fid}{ext}", 0o644)
    figs.append(dict(id=fid, group=group, title=title, w=im.size[0], h=im.size[1], caption=caption,
                     bytes_webp=os.path.getsize(f"{S}/figures/{fid}.webp")))
    manifest.append(dict(id=fid, title=title, pdf=pdf, png=png))
    print(fid, im.size, os.path.getsize(f"{S}/figures/{fid}.webp") // 1024, "KB")

json.dump(figs, open(f"{S}/data/figures.json", "w"), indent=0, ensure_ascii=False)
mf = f"{W}/build/static_manifest.json"
old = json.load(open(mf)) if (args.figures_only and os.path.exists(mf)) else {}
json.dump(dict(mesh=old.get("mesh", mesh_meta), figures=manifest), open(mf, "w"), indent=1)
if not args.figures_only:
    print("mesh", mesh_meta, os.path.getsize(f"{S}/data/brain_mesh.bin") // 1024, "KB")
