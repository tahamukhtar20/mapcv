# Migrating to mapcv 0.4

## Python 3.11 or newer

Python 3.10 reached end of life in October 2026 and no longer gets security fixes, so mapcv 0.4 needs **Python 3.11 or newer**. On Python 3.10, `pip install mapcv` keeps installing mapcv 0.3.2, the last version that supports it.

To upgrade, create an environment with a newer Python and install mapcv there. Configs, datasets and code that uses mapcv need no changes: datasets made by 0.3 open and resume as before.

# Migrating to mapcv 0.3

## Manifest version 3

New datasets are written with manifest version 3. It records what the dataset is for (`task`), the imagery as a list of `sources`, the annotation as a `target`, and for each patch the paths of its files and a summary of its annotation, so that every task (segmentation, detection, instance, classification, change, regression) and output layout fits one format. The folder layout and the split lists' format are unchanged. What changed in images and masks is listed under [Datasets made by mapcv 0.2](#datasets-made-by-mapcv-02) and [Pixels without imagery](#pixels-without-imagery).

| Version 2 (mapcv 0.2) | Version 3 (mapcv 0.3) |
| --- | --- |
| `patches[i].filename` | `patches[i].files.image`, a path relative to the dataset folder: `"Images/patch_0000000.png"` |
| `patches[i].mask_filename` | `patches[i].files.mask` (`"Masks/patch_0000000.png"`); absent without labels instead of `null` |
| `patches[i].per_class_pixel_counts` | `patches[i].summary.class_pixels` (absent without labels) |
| `patches[i].empty_ratio` | `patches[i].summary.empty_ratio` |
| `patches[i].strip_index` | `patches[i].chunk` |
| `class_map` | `target.class_map` |
| `labels` (settings and `sha256`) | `target.labels`; `labels.ignore_index` is now `target.ignore_index` |
| `source_type`, `product_id`, `bands`, `dtype`, `crs`, `transform`, `patch_shape` | the same keys in `sources[0]` (named `"image"`) |
| `writer` | `writer`, plus `layout: files`, `mask_format: png` and `jpg_subsampling` |
| (none) | `task`, `mapcv_version`, `complete`, `target.type`, `target.dtype`, `target.options`, and in each source `width`, `height` and `fingerprint` |

An image-only dataset has `"target": null`. Split lists are unchanged: one image file name per line. Each patch is one line of `manifest.json`, which makes large manifests about a third smaller. The full schema is in the [dataset format reference](https://tahamukhtar20.github.io/mapcv/reference/dataset-format/).

Training code that reads `manifest.json` directly needs the new keys:

```python
import json
from pathlib import Path

root = Path("dataset")
manifest = json.loads((root / "manifest.json").read_text())
target = manifest["target"] or {}  # null for an image-only dataset
class_map = target.get("class_map", {})  # was: manifest["class_map"]
ignore_index = target.get("ignore_index")  # was: manifest["labels"]["ignore_index"]
bands = manifest["sources"][0]["bands"]  # was: manifest["bands"]
for patch in manifest["patches"]:
    image = root / patch["files"]["image"]  # was: root / "Images" / patch["filename"]
    mask = root / patch["files"]["mask"]  # was: root / "Masks" / patch["mask_filename"]
    counts = patch["summary"]["class_pixels"]  # was: patch["per_class_pixel_counts"]
```

`mapcv.Manifest.load(path)` reads versions 1, 2 and 3 and returns version 3 without touching the file. To convert an existing manifest on disk (for example so the new loader above can read a 0.2 dataset), run `mapcv.Manifest.load(path).save(path)`. 0.2 code cannot read a version-3 manifest.

Python API changes: `Manifest` has `task`, `sources`, `target` (`SourceRecord`, `TargetRecord`), `writer`, `sampler` and `patches`, with the read-only shortcuts `manifest.source`, `manifest.class_map` and `manifest.ignore_index`, and `patch_transform(entry)` / `patch_bounds(entry)` for georeferencing. `ManifestEntry` has `row`, `col`, `padded`, `chunk`, `files` and `summary`. `load_or_create_manifest(path, expected)` takes the expected `Manifest` instead of one keyword per field, `write_patches(..., chunk_index=0)` replaces `strip_index`, and the manifest classes live in `mapcv.manifest` (still importable from `mapcv` and `mapcv.writer`). For custom targets, `Target.fingerprint()` became `Target.record()`, which returns a `TargetRecord`, and targets and writers have a `type` and `layout` with `Writer.supports(target_type)`.

## Datasets made by mapcv 0.2

`mapcv info`, `mapcv split` and `Manifest.load` read 0.2 datasets as before and never rewrite their manifest.

`mapcv generate` resumes a 0.2 dataset when the imagery, labels, sampler and writer settings match, with one addition: **set `labels.ignore_index: null`**. mapcv 0.2 wrote background (`0`) where there was no imagery; 0.3 writes `labels.ignore_index` (default `255`) there, and a resumed run must keep the dataset consistent. Without it, generation stops with a message that says so. A finished 0.2 dataset resumes as a no-op and is left as it is; one that gains patches is saved as version 3. New masks come from 0.3's rasterizer, which follows GDAL's rules exactly, so pixels on polygon edges can differ slightly from masks 0.2 wrote.

JPEG patches are encoded with 4:2:0 chroma subsampling by default (`writer.jpg_subsampling: "4:2:0"`), as Pillow and libjpeg do, which makes them up to half the size of 0.2's 4:4:4 patches at the same quality. A 0.2 dataset written as JPEG resumes only with **`writer.jpg_subsampling: "4:4:4"`**, so that old and new patches match; without it, generation stops and names the `writer` settings. New datasets need no change.

Two kinds of datasets cannot be resumed and need a new `writer.staging_dir`: 0.1 datasets (as in 0.2), and 0.2 datasets made with `sampler.mode: random`, because 0.3 draws random positions without repeats and would mix two different samples. Both can still be split and inspected.

## Pixels without imagery

Masks now mark pixels without imagery (padding, failed tiles, NoData, the area outside a GeoTIFF) with `labels.ignore_index`, `255` by default, instead of background `0`. Pass the same value to your loss (`ignore_index=255` in PyTorch's `CrossEntropyLoss`), or set `labels.ignore_index: null` to keep 0.2's behaviour. The manifest records it as `target.ignore_index`.

## Imagery inputs

Imagery settings are checked more strictly. `imagery.max_connections` is at most 64 and `sampler.patch_size` at most 16384 (larger values exhausted sockets or memory). An `imagery.url_template` needs a host, a valid port and each of `{x}`, `{y}` and `{z}` written once, without doubled braces. A GeoTIFF whose CRS is geocentric or vertical is refused, and an `imagery.nodata` its data type cannot hold now warns. An `imagery.path` that exists is read as that file even when its name has `[`, `*` or `?` in it (0.2 read it as a glob pattern, and could pick up a different file); a pattern is used only when no such path exists. XYZ tiles that are fully transparent now count as empty (their pixels are black), and 16-bit grayscale PNG tiles are scaled to 8 bits instead of clipped to white; datasets made from such tiles can differ from 0.2's.

## Removed 0.1 config keys

`tiles:` and `region.zoom`, deprecated in 0.2, are no longer accepted: a config that still has them fails validation and says what to change. Move them into the `imagery` block as described under [Imagery configuration](#imagery-configuration) below.

## Patch footprints

Every dataset now also gets `patches.geojson`: one WGS-84 footprint polygon per patch with its file name, split, row and column, to open in QGIS. It is rewritten by `mapcv split`. Set `writer.footprints: false` to leave it out.

## The `task` setting

Configs take an optional top-level `task`: `segmentation` (the default, so existing configs need no change), `detection`, `instance`, `classification`, `change` or `regression`. The manifest records the task, and a resumed run must use the same one.

## Library output

`run_generate` no longer draws a progress bar or prints resume messages, and `download_region`/`stitch_region` no longer print: the library writes nothing to stdout. Messages go to the `mapcv` logger (`logging.basicConfig(level=logging.INFO)` shows them), and progress is reported through `progress(done, total)` callbacks (`on_chunk` for `run_generate`). The CLI shows its spinner and progress bars as before. New: `mapcv.generate`, `mapcv.split` and `mapcv.iter_patches`, which yields the patches a config describes without writing them ([Python API](https://tahamukhtar20.github.io/mapcv/reference/python-api/)).

## Saving progress

`mapcv generate` saves `manifest.json` every 10 seconds and whenever a run stops (Ctrl-C, an error, a progress callback that raises) instead of after every chunk, which cost more than the chunk itself on large datasets. An interrupted run still resumes after its last finished chunk. A process killed outright (`kill -9`, a power cut) can lose up to the last 10 seconds of chunks; the next run writes them again, and the dataset ends up byte for byte the same.

## Label files read differently

A few label files give other class IDs or masks than with 0.2. `mapcv plan` prints the class map; pin IDs with `labels.classes` to keep the ones a model was trained with.

- **Numbers sort by value.** When the labels are not all integers in 1–255 (for example `0, 2, 10`), they are numbered in sorted order, and numbers now sort by value: `0 → 1, 2 → 2, 10 → 3`. 0.2 sorted them as text (`0 → 1, 10 → 2, 2 → 3`). Only the digits 0–9 make a number: a full-width `１` or a superscript `²` is a name of its own, not the class `1`.
- **A `label_field` that no feature has is an error** in GeoJSON and KML too, as it was for GeoPackage and Shapefile, instead of a dataset whose masks are all background. KML labels come from `<ExtendedData>` fields, not from the placemark's `<name>`.
- **A label raster's NoData tag no longer overrides `labels.classes`.** A value the file tags as NoData but `labels.classes` maps to a class is that class (with a warning), not `labels.ignore_index`.
- **Buffered lines that cross UTM zones** (since 0.3.1). With `labels.buffer`, a single line that crosses a zone edge is cut there and each piece is buffered in its own zone, so the band has the given width along the whole line; 0.3.0 buffered it in the zone of its centre, so the band got narrower away from that zone (3% too narrow at the ends of a line spanning 30° of longitude). Lines within one zone give the same masks as before. A dataset made by 0.3.0 with such lines does not record this, so generate it again into a new folder rather than resuming it.
- **Polygons that reach the poles** are cut at latitude ±85.0511° on XYZ imagery instead of being left out of the masks, and a feature with a coordinate that is not a number (`NaN`, infinite) or a latitude beyond ±90° is skipped and counted in a warning.
- **Longitudes in 0–360°** (since 0.3.1). A vector label or `region.path` feature east of 180° is moved by −360° (one that crosses 180° is cut there), and a region box in 0–360° is moved the same way, so it lands where the same data in −180…180 would. 0.3.0 left such labels out of the masks on GeoTIFF imagery in EPSG:4326 and on XYZ imagery, and refused such a region box. A feature across 0° in 0–360° (an edge from 355° to 5°) becomes the feature around 0°, and a region box such as `west: 350, east: 10` becomes −10…10; a label across both 0° and 180° is skipped and counted in a warning. A dataset made by 0.3.0 from 0–360° labels does not record this, so generate it again into a new folder rather than resuming it. A `region.path` in 0–360° whose polygons cross 180° or lie on both sides of it is refused, as its box would span every longitude; one cut at 180° in −180…180 is read as before.

## Patches without imagery

A patch without a single pixel of imagery (all its tiles failed, or it lies wholly in a GeoTIFF's NoData or outside the file) is no longer written, whatever `sampler.max_empty_ratio` is; `generate` says how many were left out. Its image was all black and its mask all `labels.ignore_index`, so it taught a model nothing. A dataset made by 0.3 can therefore have fewer patches than one made by 0.2 from the same config, and a 0.2 dataset resumed by 0.3 keeps the empty patches it already has. Partly empty patches still follow `max_empty_ratio`.

## Dataset folders

`writer.staging_dir` must be new, empty or a mapcv dataset: `generate` refuses a folder that holds other files and no `manifest.json` (for example the folder of the config, with `staging_dir: .`), so none of them is overwritten or removed. Hidden entries (`.git`, `.gitkeep`, ...) and a top-level `README.md` do not count. `generate` and `split` lock the folder while they write, and a second run into it stops at once. An interrupted `generate` records `"complete": false` in the manifest until a run finishes it, and `mapcv verify` fails on such a dataset. Resuming also refuses a custom `url_template` other than the dataset's (also on the same host), another region on the same grid, and a local GeoTIFF whose modification time changed: copy imagery with `cp -p` or `rsync -a` to resume with the copy. Since 0.3.1 a new dataset also records the SHA-256 of each whole local GeoTIFF (`sha256` in its source), so a file whose time alone changed (a copy without its times, a fresh git-LFS or DVC checkout, `touch`) is hashed and resumes when its content matches; the first run reads each file once more to record it (of a mosaic, only the files the region overlaps). A dataset made by 0.3.0 has no hash, nor has a mosaic file outside the region: restore the time with the command the message names.

## Runs that write nothing, and YAML booleans

A `generate` whose plan holds no patch stops before it starts (exit code 1), and one that finds every patch dropped leaves no `manifest.json`, split lists or `patches.geojson`: mapcv 0.2 wrote an empty dataset that `verify`, `stats` and `export` accepted. A number field now refuses a YAML boolean (`patch_size: true`, `zoom: yes`), which mapcv 0.2 read as 1; write the number.

## Repeated config keys

A key written twice in the same mapping of a config (for example `stride` twice under `sampler`) is now an error that names the key and both lines; YAML used to keep the last one silently. Delete the one you do not mean. An empty `imagery.path` for a Sentinel-2 product is rejected as well.

## Links and redirects

A dataset folder that holds a symbolic link pointing outside it is refused by `generate`, `split`, `stats`, `card`, `verify` and `export` (they would write or read through it), and since 0.3.1 also by `mapcv.generate`, `mapcv.split`, `run_generate`, `run_split` and the functions behind `stats`, `card`, `verify` and `export` (`dataset_stats`, `write_stats`, `card_text`, `write_card`, `verify_dataset`, `write_checksums`, `export_hf_parquet`, `terratorch_config`, `export_terratorch`, `export_webdataset`, `export_zarr`) called from Python (`LinkEscapeError`, a `ValueError`); `mapcv info` and `MapcvDataset` refuse a manifest, split list or patch file they would read through such a link, and `MapcvDataset` any such link in a Zarr store. Replace the link with the file itself. A manifest whose patch files are absolute paths or contain `..` no longer loads. Tile and GeoTIFF requests send no `Referer` header, and a redirect is checked like the configured URL: a `url_template` with a query string follows redirects only within its own host, so if your tile server sends tiles from another host, put that final URL in `url_template`. The query values of `labels.osm.overpass_url` are recorded in the manifest as `***`.

The host a URL in your config names is still connected wherever it resolves (a docker-compose service or an on-prem server works as before). Another host, reached through a redirect or named by a STAC catalog, may not be on this machine or a private network (`10.x`, `192.168.x`, `127.x`, link-local, ...) by its address or by the addresses its name resolves to; neither may another port of your host that resolves there. Put the final URL in the config if a server sends you on to such a host.

## Tile helpers check their input

`mapcv.bounds` and `mapcv.snap_bbox` (and `tile`, `xy`, `xy_bounds`, `tile_transform` of `mapcv._mapcv_rs`) used to clamp invalid input and return a plausible answer: a `NaN` position became a real tile, zoom 64 became 32, and tile column 8 at zoom 3 got the bounds of column 7. They raise `ValueError` now: for a coordinate that is not a number, for a zoom above 32, and for a tile column or row that does not exist at its zoom. Valid input gives what it gave before, and a position beyond the world (longitude 200) is still moved onto the edge.

## Smaller PNG masks

Since 0.3.1, `uint8` PNG masks written next to PNG or JPG images are encoded with zlib's default level and no row filter instead of the fastest level and the Sub filter: they are a quarter to 40 % of their 0.3.0 size, and no larger than the masks written next to `npy` and `tif` images. The pixels are the same. A dataset started by mapcv 0.3.0 or 0.2 resumes as before and keeps the old encoding for the masks it still needs, so it ends up byte for byte what the old version would have written. The same config generated again from scratch gives different mask bytes than 0.3.0 did, so a `SHA256SUMS` made for the 0.3.0 dataset does not match it; write a new one with `mapcv verify --write-checksums`.

# Migrating to mapcv 0.2

## Imagery configuration

The imagery source is now a discriminated `imagery` block. Move the XYZ zoom out of `region` and replace `tiles` with `imagery`:

```yaml
region:
  west: 4.883
  south: 52.371
  east: 4.896
  north: 52.378

imagery:
  type: xyz
  zoom: 17
  source: esri_satellite
```

mapcv 0.2 still accepted `region.zoom` plus `tiles` with a deprecation notice. **That compatibility path was removed in 0.3.0:** a config with `tiles:` or `region.zoom` now fails validation with an error that points here. Move `tiles` and `region.zoom` into the `imagery` block as shown above, and delete `region.zoom`. `imagery.type` is required.

## Stricter configs

Unknown keys are now errors: a typo such as `stide:` or an option from a newer mapcv stops validation instead of being ignored. Remove keys that 0.2 does not know; `mapcv validate` names each one. An XYZ `imagery` block takes either `source` or `url_template`, not both.

Relative paths (`labels.path`, `writer.staging_dir`, a local EOPF `imagery.path`) now resolve against the folder that contains the config file, not the directory you run mapcv from. Configs kept next to their data are unaffected; otherwise use absolute paths.

`mapcv init` writes `mapcv.yaml` unless you give it a path. Use `mapcv init --stdout` to print the config instead.

## Google imagery preset

The built-in `google_satellite` preset has been removed, and configs that still use it fail validation with a pointer to this guide. mapcv cannot determine whether a use of Google imagery is licensed for downloading, caching, or machine-learning dataset creation. Authorized custom XYZ templates remain supported through `imagery.url_template`; do not put credentials or signed query strings in committed YAML.

## OpenStreetMap preset

The built-in `osm` preset has also been removed. OpenStreetMap data is open (ODbL), but the OpenStreetMap Foundation's tile servers run on donated capacity and their [tile usage policy](https://operations.osmfoundation.org/policies/tiles/) forbids bulk downloading, which is what dataset generation does. To use OSM-styled tiles, point `imagery.url_template` at a commercial OSM tile service whose terms allow it (with your API key kept out of committed YAML) or at a tile server you host. To use OSM *features* as labels, export them (for example with Overpass or QuackOSM) to GeoJSON and pass them as `labels.path`, with ODbL attribution.

## EOPF output and manifests

EOPF Sentinel-2 L2A input requires `pip install "mapcv[zarr]"` and `writer.image_format: npy` (or `tif`). Each image patch has shape `(bands, height, width)` and decoded `float32` values. Band order is exactly the order configured in `imagery.bands`.

New datasets use manifest version 2. It records the source type, product identifier, bands, dtype, patch shape, CRS, and dataset affine transform. Patch rows and columns are global raster coordinates. Version 1 manifests remain readable by `mapcv split`, but **0.1.x datasets cannot be resumed by `mapcv generate`**: their row coordinates were per strip, while 0.2 uses global coordinates. Generate into a new `writer.staging_dir` instead.

Resuming any dataset now requires the same imagery, label file, label settings, sampler and writer settings that created it. A mismatch stops generation with an error instead of mixing incompatible patches. The manifest is saved after every chunk, so an interrupted run resumes from the last completed chunk.

## Sampling changes

Anchors are now computed once over the whole raster instead of per strip:

- `sampler.mode: random` draws `random_count` patches **in total**. In 0.1 it drew `random_count` per strip, so the same config now yields fewer patches; raise `random_count` to compensate.
- Grid patches can cross the old strip seams, and `edge_strategy` applies only at the raster's outer edges. Patch positions and counts can therefore differ from a 0.1 run over the same region.
- For XYZ, all-black pixels (including tiles that failed under `policy: lenient` or `ignore`) count as empty for `max_empty_ratio`, as in 0.1.

## Splitting

The default `split.strategy` is now `spatial`: whole blocks of the raster (4 × `patch_size` by default, set with `split.block_size`) go to one split, and train/val patches that overlap a held-out patch are left out. Random patch-level splits overstate accuracy when patches overlap or neighbour each other. Set `strategy: stratified` or `random` to keep a patch-level split; mapcv warns when that leaks overlapping pixels. Manifests from 0.1 do not record the patch size, so `spatial` falls back to `stratified` unless `block_size` is set.

## Class IDs

With `labels.label_field`, class IDs used to follow the order labels first appeared in the file, so the same classes could get different IDs in different files. Now integer labels in 1..255 are used as their own IDs and other labels are numbered in sorted order. Set `labels.classes` (for example `{building: 1, road: 2}`) to pin IDs explicitly, for instance to match a dataset created with 0.1.

## Removed Python APIs

`download_region_strips`, `iter_tile_strips`, `TilesConfig` and the `hello()` stub are removed; `mapcv generate` reads imagery in chunks without them. `download_region`, `stitch_region` and `sample_patches` remain for in-memory workflows.
