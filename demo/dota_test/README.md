# DOTA test scenes

Full DOTA v1.0 **test** images singled out while reading Task 1 scores. Validation tiles live in [`../dota_samples/`](../dota_samples/).

The PNGs are not in git. Fetch them with [`fetch_images.py`](fetch_images.py). Dataset terms are copied in [`LICENSE`](LICENSE).

The same four PNGs are published as [DOTA Test Samples](https://huggingface.co/datasets/dl4eo/dota-test-samples). That dataset is a copy of a few images from the official [DOTA v1.0 test split](https://captain-whu.github.io/DOTA/dataset.html), under the same terms, so oriented-det examples and tutorials can download them. It is not the DOTA dataset.

## License and use

See [`LICENSE`](LICENSE), copied from the official DOTA dataset page: <https://captain-whu.github.io/DOTA/dataset.html>.

Academic use only. Commercial use is prohibited. Google Earth images must also follow the Google Earth terms of use.

## Fetch

On a machine that already has the DOTA checkout, the script copies from `/path/to/data/DOTA-v1.0/test/images`, or from `DOTA_TEST_IMAGES`, or from `$DOTA_ROOT/test/images`. Otherwise it downloads the four PNGs from [DOTA Test Samples](https://huggingface.co/datasets/dl4eo/dota-test-samples). Files already present are left as they are.

```bash
python demo/dota_test/fetch_images.py
```

## Files

| File | What it is | In git |
|------|------------|--------|
| `P1402.png` | 4112×4793, about 39 MB. Desert airfield. `P1402.jpg` is a local JPEG of the same image. | no |
| `P1400.png` | 6471×4479, about 49 MB. Large parked aircraft. | no |
| `P2774.png` | 3182×3723, about 18 MB. Tank farm with a seam through the water. | no |
| `P0059.png` | 3668×3348, about 25 MB. Suburb of pools, canals, and blue roofs. | no |

Counts below are YOLO-OBB 12× MS/MS boxes at score ≥ 0.5 (`work_dirs/Task1_yolo_obb_12x_s_ms`).

## Why these four

**P1402.** 238 of 364 confident helicopter boxes, and all 228 of those under 24 px (median long side about 17 px). Also 788 of the confident planes. The single-scale Hub weights kept 9 helicopters here. Dropping helicopter boxes under 24 px moved helicopter AP50 from 0.55 to 0.75. The rows are real aircraft under the size the class was trained at, so a detector that fires on them is scored as wrong. Test labels are hidden.

**P1400.** The control. 28 helicopter boxes, median long side 123 px, none under 24 px. Single-scale and multi-scale submits agree (31 and 28).

**P2774.** 951 of 4,010 confident storage-tank boxes sit in this one site.

**P0059.** 285 of 1,390 confident swimming-pool boxes. Pools sit next to canals and blue roofs.
