# vesuvius-gpchain: from a fitted scroll surface to a folder that passes the Grand Prize format check of villa #2401

gpchain takes the per-winding meshes of a fitted scroll surface and makes, with **0 human minutes**, the folder that
the format check of villa pull request #2401 (`vesuvius.gp_submission check`; a draft pull request by phippsrtyler,
closed by the repository's time limit on 2026-11-29, not merged, continued as villa #2799; not in villa, not an
organiser tool) accepts: flattened mesh pieces
(`column_NN.tifxyz`, which VC3D opens unchanged), a 16-layer CT render of each piece, an ink map per piece, and a
record of every stage (inputs, outputs, sha256, decisions, human minutes).

- **In:** one winding of a fitted surface (villa tifxyz, CT voxel coordinates), the CT (OME-Zarr), the scroll's
  umbilicus (and, optional, organiser segment meshes as a layer-order reference), an ink checkpoint.
- **Out:** per winding `OUT/wNNN/` (pieces, renders, maps, `chain.json`); across windings, one submission folder and
  the check's report.
- **Tested on:** PHerc. Paris 4 at 9.6 µm only, from our own spiral fit. Paris 4 is **not** a Grand Prize 2027
  volume; this is a rehearsal of the chain, not an entry.

![one held-out winding as the check sees it](figure.png)

## Numbers

Each number has its baseline, its data and a results file in `results/`.

| number | baseline | data | kind | file |
|---|---|---|---|---|
| **120 of 120** windings covered (every piece passes the frame check, gets a layer order and an ink map) | the same band with the first frame-check rule: 113 of 120; the **first held-out read failed, 101 of 120** (bar 108) on another band | Paris 4, fit T-B-s2, z 13000-14000, 208 pieces | held-out (read once) | `f626_heldout_band_z13000-14000.json` (`C_COV3`, `held_out_reading`); `f623_fail_first_heldout_read_z12000-13000.json` (`C_COV3`) |
| format check of villa #2401 **PASS**, 3 of 3 required gates, on the 208-piece folder; **0 human minutes** | the prize allows at most 8 hours of human input | same band | held-out | `f626_…json` (`P1`, `ledger`) |
| layer order: S ink AUC **0.930** in the order the chain picks, **0.560** in the flipped order | the flipped order | same band, 2 pieces with organiser ink labels (514 654 ink, 1 197 774 no-ink px) | held-out band; the labels had been read by other work | `f626_…json` (`C_ORD`) |
| repeat from a fresh clone, in our Docker image: **6 of 6** windings byte-equal (11 pieces, 13 ink maps), 0.39 GPU-h | the comparator flags 6 of 6 swapped winding pairs | 6 windings of the same band | repeat | `f637_fresh_clone_repeat_6_windings.json` |

On its dev band (z 11000-12000, another fit) the same chain covered 117 of 120
(`f610_dev_band_z11000-12000.json`).

## What you need on your machine

| item | need |
|---|---|
| OS | x86-64 Linux |
| villa VC3D tools | `vc_tifxyz2obj`, `flatboi`, `vc_obj2tifxyz` from villa `6bbe6e21` and `vc_render_tifxyz` from villa `47111d1a`. `scripts/build_villa.sh` builds them from source with Docker (build only; ≈ 1 h of CPU, needs network); or build them yourself and lay them out as that script does |
| Python | `uv` 0.11.16; `scripts/make_venvs.sh` makes two environments from the hash-locked lists in `env/` (6.1 GB: `w2401` 0.8 GB for the chain and the check, `gpu` 5 GB for the ink maps) |
| GPU | the ink maps only: one CUDA card, driver with CUDA 13 (torch cu130); 2.1 GB VRAM peak measured, book 10 GB. 27-130 s per piece |
| RAM | 16 GB (15.8 GiB peak for six windings incl. maps) |
| CPU | 8 threads |
| disk | villa tools 1 GB (+ the Docker build cache); CT 8.49 GB (4390 chunks) for the three example windings (`f644_…json`, `B_IN.ct`), more for the whole band; outputs 20-220 MB per winding, 21 GB for the band |
| network | the public bucket (CT, segment meshes), GitHub (villa), PyPI, Hugging Face |

**Tested this way:** the shortest path below was run on one host (villa built from source, chain on the host, no
image of ours) for w011, w108 and w129: same per-piece decisions as the stored held-out run, meshes, renders, CT cuts
and ink maps byte-equal on 7 of 7 pieces, the format check of villa #2401 passed (`f644_outside_path_check_3_windings.json`). Not
yet tried on another machine.

No Docker image of ours is needed. At run time nothing runs in a container: the chain calls villa as
`docker run IMAGE …`, and `scripts/docker-shim.py` (put on `PATH` as `docker` by `run_winding.sh`) runs the tool
built in `VCB` instead.

## Shortest path (the Paris 4 example, three windings)

```bash
bash scripts/build_villa.sh vcb                          # villa tools from source (Docker for the build only)
bash scripts/make_venvs.sh venvs                         # hash-locked Python environments
venvs/w2401/bin/python scripts/get_inputs.py in --windings w011 w108 w129 \
    --fit-from FIT_DIR --ckpt-from S.pth                 # every input, sha256-checked (inputs/manifest.json)
venvs/w2401/bin/python scripts/fetch_ct.py ct in/fit/w011_spliced in/fit/w108_spliced in/fit/w129_spliced
for w in w011 w108 w129; do
  bash scripts/run_winding.sh --fit in/fit/${w}_spliced --out out/$w --ct ct --inputs in --venvs venvs --vcb vcb
done
venvs/w2401/bin/python scripts/make_folder.py sub out/w011 out/w108 out/w129     # folder + the format check of villa #2401
venvs/w2401/bin/python scripts/coverage.py out/w011 out/w108 out/w129            # the coverage rule
```

`S.pth`: the file `hecate_onsheet_S.pth` from https://huggingface.co/jo-tud/hecate-onsheet; `FIT_DIR`: the fit meshes (see "Hosting"). For your own
fit, skip `get_inputs.py`: give `run_winding.sh` your winding mesh, your CT root (group `0` = the mesh's voxel frame),
and an `--inputs` folder with `umbilicus.json`, `models/hecate.py`, `models/S.pth` and `segments/` (may be empty;
then the layer order comes from the umbilicus alone).

**Outside-path check** (this tree, run as above from a fresh clone, villa built from source, no image of ours):
see "Tested this way" above; every number is in `results/f644_outside_path_check_3_windings.json`.

## Stages (per winding, `tools/gpchain/chain.py`)

1. **Isometric stage**: the winding mesh is flattened (villa `vc_tifxyz2obj` → `flatboi` → `vc_obj2tifxyz`).
2. **Band cuts**: the flat mesh is cut into pieces of at most 300 grid cells (57.6 mm at 9.6 µm; `band_cuts.py`).
3. **CT cut** (`--ct-cut --ct-cut-px`): quads whose render pixels would all be empty CT are removed (`ct_cut.py`).
4. **Render**: villa `vc_render_tifxyz`, 16 layers along each piece's normal (`render_contract.py`).
5. **Layer order**: the piece normal is compared with nearby organiser segment meshes (`--segments`), else with the
   umbilicus (`--umbilicus`), so the ink model reads the layers in the right direction.
6. **Frame check**: the render must match the CT sampled at the piece positions (Pearson r ≥ 0.95). Empty pixels may
   lie only in the piece's edge band, which villa leaves unrendered: half a node cell (`render_config.json`
   `frame.rim_limit = "edge_band"`).
7. **Ink map** (`render_contract.py infer`): a hecate-architecture 2D ink model on the ordered layers, one uint8 map
   per piece. A piece that fails the frame check or has no layer order gets no map; the reason is written down.
8. **Folder and check** (`scripts/make_folder.py`): pieces + maps → `meshes/column_NN.tifxyz`,
   `images/column_NN.tif` → `vesuvius.gp_submission check`.

`chain.json` holds every stage's inputs, outputs and sha256, the route taken, the layer order with its reason, the
frame-check numbers, the CT-cut counts and the **human-input ledger** (`human_inputs`, `human_minutes`).
`tools/gpchain/package.py` is our fuller package step (banner, scale bar, false-positive form); it is included as
used, but its `--orient measure` needs code that is not in this tree.

## Wall time (one machine: 8 CPU threads, one RTX PRO 6000)

| step | time |
|---|---|
| villa tools from source (`build_villa.sh --jobs 8 --no-cache`, cold) | 30 min (25 min `6bbe6e21`, 5 min `47111d1a`) |
| CT fetch from the public bucket | 8.49 GB in 17 min for the three example windings (`f644_…json`, `B_IN.ct.fetch_s`) |
| `chain.py` (stage → frame check) | 8-35 s per winding (1-3 pieces) |
| ink map | 27-130 s of GPU per piece |
| 120-winding band (208 pieces) | 8.8 GPU-h for the maps; the CPU stages ≈ 1 h |

## Optional stage: L1, a half snap that flips no triangle (`tools/snapmesh`)

L1 is not part of the chain above: `run_winding.sh` does not call it and none of the numbers above use it. It takes a winding mesh and a full snap of that same mesh (the same tifxyz grid and scale, moved by a snap tool onto a surface prediction) and writes a mesh whose nodes move half way from the input to the snap. Where a triangle would flip (its normal turns by 90° or more against the input mesh), the nodes within one grid step of its three corners (where the snap exists) move less, in fixed steps from 0.5 down to 0, until no triangle flips. L1 reads no CT, needs no GPU and asks for 0 human minutes.

L1 refuses (exit code 2; the output and its `limiter.json` stay on disk) when a triangle still flips, when a node gains or loses validity, or when it had to limit more than 1 % of the valid nodes. Then keep the input mesh.

```bash
# L1 alone needs only the w2401 environment (numpy, scipy, tifffile), the same one scripts/make_venvs.sh makes
uv venv --python 3.14.5 venvs/w2401
uv pip sync --python venvs/w2401/bin/python --require-hashes env/requirements-w2401.txt
venvs/w2401/bin/python -m pytest tools/snapmesh/tests tools/gpchain/tests -q        # all tests of this tree
PYTHONPATH=tools/snapmesh/src venvs/w2401/bin/python -m snapmesh.limit EXPORT.tifxyz SNAP.tifxyz OUT.tifxyz
```

`OUT.tifxyz` is written in the same tifxyz layout as the input (`x/y/z.tif`, `meta.json`). Next to `x/y/z.tif` it holds `snap_fraction.tif` (the step applied, 0 to 0.5; nodes with `snap_missing` = 1 did not move), `limited.tif` (1 = less than half), `snap_missing.tif` (1 = the snap has no position there; the node keeps its input position), `displacement.tif` (voxels) and `limiter.json` (the counts behind the refusal rules).

**The full snap is an input.** The measurements below made it with Erwin Nieuwlaar's `mesh/snap_meshes.py` (https://github.com/Nieuwlaar/pherc343-first-letters, commit `e8370f1`, MIT) with its defaults (`--max-off 15 --jump 6 --sigma 1 --level 0`) onto the scroll's m7 surface prediction from the public bucket. Another snap tool works if it keeps the grid and the scale of the input mesh.

**Nearest work** (each read on 2026-12-11; numbers about these tools are their authors', in their pull requests and READMEs). villa pull request #2712 (https://github.com/ScrollPrize/villa/pull/2712; `spiral-fitting/snap_to_surface.py` by TAUIL-Abd-Elilah; a draft pull request, not merged (read 2026-12-11), head `76c847c7`) moves all windings of a finished fit onto the surface prediction together, with at most one winding per sheet. recto-field-snap (https://github.com/stephen-side/recto-field-snap by stephen-side) refines the windings of a finished fit onto the recto surface and the CT; its README section for villa (pull request #2842) was closed by its author on 2026-12-04, not merged. villa pull request #2620 (https://github.com/ScrollPrize/villa/pull/2620; `lasagna-offset-ct-snap` by nathanvendrell-cpu, merged into villa `main` on 2026-12-07) moves a Lasagna Offset fit onto the papyrus with the CT and withholds the vertices it cannot support. All three move the surface of a finished fit. L1 does not snap: it limits a snap that already exists, one winding at a time, by a local triangle-flip check only, and it does not look at other windings. villa pull request #2901 (https://github.com/ScrollPrize/villa/pull/2901; by ericnyt; not merged (read 2026-12-11), head `b088df15`) is a different step: inside the fit, it picks one whole winding number for each group of linked patches. It does not move a surface onto the CT, L1 does not change the winding, and I have not tested #2901.

| number | baseline | data | kind | file |
|---|---|---|---|---|
| on-sheet coverage **0.644** [0.599, 0.686] with L1, paired gain **+0.129** [0.108, 0.149] | no snap: 0.515 [0.464, 0.561] | PHerc. 0211 (scan `20250821151803`, 9.362 µm), a spiral fit (villa `spiral-fitting`) by the author of this repository, all 130 windings in z 7300-9600; reference: one mesh of the 0211 First Letters winner's published submission folder (`PHerc0211-P737m01st3-grown`, an archived, superseded mesh), its 290 mm² inside z 7300-9600 (98 blocks); on its full 381 mm² (120 blocks) the gain is +0.098 [0.080, 0.117]. The full snap without L1 reached 0.739 [0.697, 0.778] (+0.224 [0.189, 0.261]) on the same 290 mm²; across the 130 windings it flipped 488 triangles. L1 keeps 57 % of the snap's gain and flips none | one read, pass (bar: lower end of the paired interval > 0) | `f822_f825_l1_coverage_0211.json` (`f825`) |
| paired gain **+0.035** [0.020, 0.050]; L1 was run on the 4 windings under this reference (w033-036); the other 126 kept the input | no snap: 0.725 [0.703, 0.746] | same scroll and fit; reference: the winner's published v9 mesh (it holds the prize area), 784 mm², 225 blocks | second try, **inconclusive** (the first, a plain half snap, flipped 2 of 36,636 triangles and failed before scoring; the fold limit of L1 came from that fail): the gain passed, but none of 6 saved measures predicted where the full snap helps (best AUC 0.619 [0.571, 0.666], bar: lower end > 0.60), and the gain needed a second place | `f822_f825_l1_coverage_0211.json` (`f822`) |
| L1 from a fresh clone of this tree vs the source it was copied from: **9 of 9** output files byte-equal (sha256), both exit code 0; on this input L1 limited 0 of 2,761 nodes, so this one winding covers only the plain half-snap path (the next row covers the limiting path) | the same snap with one node moved by +0.01 voxel: 3 of 9 files differ (the comparison can see a change) | PHerc. Paris 4 `w011_spliced` of the example fit, snapped by `snap_meshes.py` onto the public m7 prediction of scan `20260411134726` | software check, not a quality measure | `l1_public_check_paris4_w011.json` |
| the same check on all 120 windings of the example fit: **120 of 120** windings with 9 of 9 output files byte-equal and equal exit codes; L1 limited nodes in 1 winding (`w043_spliced`, 15 of 10,455 nodes; the half snap's 1 flipped triangle there → 0 after L1), refused 0 | the control of the row above (one setup, same comparison) | PHerc. Paris 4 `w010_spliced` to `w129_spliced` of the example fit, same snap tool, arguments and m7 prediction (3,713 of 3,730 needed chunks exist in the bucket; absent chunks read as empty, as in zarr) | software check, not a quality measure | `l1_public_check_paris4_120_windings.json` |
| row score after L1: excess over windows without text rows **+0.045** [−0.133, +0.213]; **did not decide** (the interval includes 0). Pooled with 8 earlier target rows of two other areas of the same scroll: +0.088 [−0.070, +0.254], also not decided. An earlier read on those two areas gave +0.109 with no interval; this test was its confirmation and did not confirm it | 0 (no change beyond the windows without text rows) | same scroll and fit, windings w090 and w091 under the reference `PHerc0211-P737m01st3-grown`; 4 windows with text rows marked on that mesh by its author, 47 windows without text rows on other windings of the same fit; row score = the text-row power of the Studio ink model's map (by Priyank Aranke, release `studio-softloss-20261023`) in a 24 × 12 mm window of the flattened winding, same reader, chart and mask with and without L1 | one read; the direct test of "does L1 help reading"; it did not decide | `l1_row_score_0211_p737.json` |

On-sheet coverage = the share of the reference mesh's area that lies within 2 voxels of the candidate mesh (cells without CT data count as misses; here all cells had CT data); intervals are 95 % bootstrap intervals over 2 mm blocks (2000 draws). Out of 130 windings in the first row, L1 refused 3 and they kept their input mesh; the full snap without L1 had 488 flipped triangles.

The 0211 fit, its L1 outputs and the scoring code are not in this tree: anyone can repeat the tool from it, not yet the 0211 measurement.

`results/l1_cross_section_0211.png`: raw CT of PHerc. 0211 (scan `20250821151803`, level 0, no filter), horizontal slice z 8384, with my exported windings w090 and w091 (orange, dashed, drawn on top), the same windings after L1 (blue) and the reference `PHerc0211-P737m01st3-grown` (yellow). The upper line is the next winding of my fit, not the reference sheet. Grey = no CT data. The coverage numbers are over all 130 windings, not this slice.

**Not tested:** another scroll, whether each winding still lies on its own sheet (winding identity), crossings between windings, letters after L1, and human minutes saved. Ink after L1 was tested once, with the row score in the table, and the test did not decide. No ink or reading claim is made for L1.

**Learned parts and their training data.** The only learned parts behind these numbers are not mine: the organisers' m7 surface prediction (the snap target), the Lasagna prediction (my 0211 fit uses its surface coordinates for the row-score maps) and the Studio ink model (the row score). The training scrolls of m7 and of the Lasagna prediction are not published, so I cannot say whether PHerc. 0211 is among them; Studio's list names no 0211; its author used labelled 0211 segments only to evaluate it. No part reads a scan finer than its volume.

## Known limits and named fails

- **Paris 4 only, one resolution, our own fit.** Not tested on another scroll, another scan or another fit method.
  Paris 4 is not eligible for the 2027 Grand Prize.
- **The first held-out read failed** (101 of 120, bar 108): a fixed limit on empty render pixels did not fit villa's
  unrendered edge band. The rule was changed once (limit sized by each piece's own edge band) and read once on a new
  band: 120 of 120. That is one band of one scroll after one change.
- **Columns are not papyrus columns.** Pieces are cut at a fixed length. Our automatic column-edge finder failed its
  unseen test and was stopped after 4 attempts (`f622_fail_column_finder.json`), so the chain makes no column cuts.
- **No reading orientation.** Pieces and maps are stored as villa lays them out; text can read mirrored (see the
  figure). Our orientation rule is not confirmed on a second scroll and is not part of the tested path.
- **Legibility is not tested.** The chain makes ink maps; whether letters can be read on them is a separate question.
- **The fit is an input.** It was made with villa `spiral-fitting` (`6bbe6e21`, no human winding input); the fit
  runs are not part of this tree.
- **CT originals.** The CT step (`scripts/fetch_ct.py`) reads the uncompressed original `...-masked.zarr`. If that answers 403/404 (the organisers have said the uncompressed originals may be removed later, now that lossless copies exist), it reads their lossless vc-delta3d copy (`...-masked-fast-q1-c64-v0.3.2.vcd3d.zarr`) and writes the same local files; this needs vc-delta3d 0.3.2 (pinned in `env/requirements-w2401.txt`). The copies leave out empty shards, and the bucket listing is the only record of which shards exist: a copy shard that was deleted and also dropped from the listing reads as fill value 0.
- **villa pins.** Two VC3D commits and the head of a closed, unmerged pull request (`VILLA.md`). Newer villa is not tested; the edge-band frame
  check depends on villa's half-cell no-data rim.
- **The format check is not villa's.** `vesuvius.gp_submission` is code from a closed, unmerged community pull
  request: villa #2401, a draft by phippsrtyler, closed by the repository's time limit on 2026-11-29, not merged,
  continued as villa #2799; not in villa, not an organiser tool. `scripts/make_venvs.sh` fetches its head commit `ea48ce6b` by hash; GitHub may stop serving it. A pass means
  the folder meets that pull request's gates, nothing more.
- **Float drift in one intermediate.** flatboi's OBJ texture coordinates differ between runs by ≤ about 1e-11 of
  their size; the meshes, renders and maps made from them were byte-equal in the tested windings.
- **One GPU model** for byte-equal maps (the card of the stored run).

## Hosting

- Code: this repository, https://github.com/jo-tud/vesuvius-gpchain (3.2 MB; 1.4 MB of it the two figures, 0.9 MB
  result files).
- S checkpoint (523 MB, CC BY-NC 4.0): https://huggingface.co/jo-tud/hecate-onsheet. `get_inputs.py` checks its
  sha256 (`4b84fdf2f90cb369b254f04415d474bac8ab087a47022badd2d20fa32205b4f2`).
- Fit meshes of the example (120 tifxyz folders, 32 MB; CC BY-NC 4.0): release asset of this repository,
  https://github.com/jo-tud/vesuvius-gpchain/releases/download/v0.1/gpchain-fit-T-B-s2-z13000-14000.tar.gz
  (18.8 MB, sha256 `95506fb01ca7bd265f29828ca31dfb6a612db53556a9fe802bbf261fe9d63e85`). Unpack it and give the folder as `FIT_DIR`; `get_inputs.py` checks every file against
  `inputs/manifest.json`.

## Licence

Code: MIT (`LICENSE`). Inputs, villa and models keep their own licences: `THIRD_PARTY.md`, `VILLA.md`.
Where each file came from: `PROVENANCE.md`.
