# Changes in 1.0.1 and 1.0.0

If you used 1.0.0, read only the first part. If you used `wsi_data` before 1.0.0, read the whole page.

## From 1.0.0 to 1.0.1

Version 1.0.1 corrects cases in which 1.0.0 gave wrong labels or images without an error. **If one of them applies
to you, check the results that you made with 1.0.0.**

### Numbers of the labels in masks

- **`MultiResWholeSlideImage` and `MyWholeSlideImage` with `annotation_path`:** `labels` had no effect. Now only these
  labels are read, with your numbers. If the file has none of them, there is a `ValueError`.
- **`create_batch_sampler` with `annotation_files` that have no parser object:** the numbers in `labels` were replaced by
  1, 2, ... in the order of `labels`. Now your numbers are used. If you did not give `labels`, nothing changes: `tissue`
  is 1 and `tumor` is 2. To get the old masks, number your labels 1, 2, ... in the same order. **Do not use the number
  0:** in a mask, 0 means no annotation. With `labels={"tissue": 0, "tumor": 1}`, tissue was 1 in the masks of 1.0.0, and
  now it looks like background.
- **Annotations read without `labels`** (by the slide classes, or by a `QuPathAnnotationParser` of this package): the
  numbers started at 0 and could change from run to run. Now the QuPath classes of the file get 1, 2, ... in alphabetical
  order. If you use `renamed_labels` without `labels`, change its numbers too. If no annotation in the file has a class,
  all of them get the label `annotation`, with number 1. Another file can have other classes, and so other numbers: give
  `labels` if you read several files.

### Transforms in `DatasetHDF5` with several resolutions

This is also about `ImageOnlyDatasetHDF5`, `SegmentationDatasetHDF5` and `ClassificationDatasetHDF5`. The transform must
be an `albumentations.Compose` that declares every image and mask except those of `target`, otherwise the dataset raises
`ValueError`. In 1.0.0, those not declared came back unchanged, so a flipped tile could have a mask that was not flipped.

```python
transform = A.Compose(
    [A.HorizontalFlip()],
    additional_targets={"context": "image", "context_mask": "mask"},  # context_mask only if masks are returned
)
```

### Class labels in `DatasetHDF5` and `ClassificationDatasetHDF5`

One label in the file is the label of the whole slide, and every tile returns it, as before. To label each tile, store as
many labels as tiles. Any other number of labels now raises `ValueError`. In 1.0.0, tiles without a label got the first
one, and extra labels were ignored.

A label is one value. A label with several values, such as `[[0, 1, 0]]`, raises `ValueError` too: store other kinds of
labels in their own HDF5 datasets.

## From older versions to 1.0.0

The old code is on the branch `legacy-wsi`, for reading only: it cannot be installed from GitHub, because it needs
packages that are private or not declared. Existing environments keep working if you do not update them.

**Training labels can change.** Before you compare with older runs, read [Masks of tiles](#masks-of-tiles),
[Merging labels in `DatasetHDF5`](#merging-labels-in-datasethdf5) and
[Unclosed outlines in QuPath files](#unclosed-outlines-in-qupath-files).

## Removed and renamed

- **Removed modules**: Graphs, stain normalization (`normalization.py`), `FakeDataset`, HED/stain augmentation and the weak-shuffling loader and samplers (`samplers/weak.py`) were removed in the rewrite.
- **Removed names**: `wsi_data.utils.setall`, and in `MultiResWholeSlideDataSet` the arguments `load_images` and `copy_path`, which had no effect, and `close_images`, which always failed. Its old statistics have other names: use `annotation_counts_per_label`, `annotation_counts_per_key`, `annotation_counts_per_label_per_key` and `pixels` instead of `annotations_per_label`, `annotations_per_key`, `annotations_per_label_per_key` and `pixels_count`. `MultiResWholeSlideImage` keeps its names.
- **he_preprocessing v2**: Tissue filtering and `normalized` or `masked` blur need tiles of at least 21x21 pixels. `filters2apply` must contain all 15 settings of `he_preprocessing.pipeline.config.FilterConfig`, even for disabled filters; `stain_normalizer` and `stain_norm_reference` are optional, and unknown keys are rejected. Stain normalization needs a fitted he_preprocessing v2 normalizer, its `.npz` file, or reference CSVs in `stain_norm_reference`; old `.pickle` files are rejected. `stain_norm_mask` has the same 21x21 limit.

## Labels in `FeatureDatasetHDF5`

Slides are sorted by file name. If you saved train/test splits as index numbers, check them: older versions used the order of the file system, which can differ between machines.

| `data_cols` | File | Item label |
|---|---|---|
| names `labels` | has it | the label, minus `base_label` |
| names `labels` | lacks it | `KeyError`; `None` with `require_label=False` |
| no `labels` | any | `None` |

The same holds for `labels_group`, without `base_label`. Text, empty or linked labels always raise `ValueError`. Older versions returned -100 for a missing label. If no slide in a batch has a label, the collate functions return `None`; if only some do, they raise `ValueError`.

## Transforms and open files in `Single_H5_Image_Dataset`

A transform must be an `albumentations.Compose` that declares every image in `data_cols`, also when there is only one;
otherwise the dataset raises `ValueError`. Older versions returned the undeclared images untransformed.

```python
transform = A.Compose([A.HorizontalFlip()], additional_targets={"x_target": "image", "x_context": "image"})
```

`channels_last`, which had no effect, was removed. Reading after `close()` opens the file again. This dataset and
`DatasetHDF5` can be used in `DataLoader` workers after an item was read; every worker opens the file for
itself. A worker started with `fork` still shares the file if your own code keeps it open with `h5py.File`.

## Merging labels in `DatasetHDF5`

Every rule in `merge_labels` applies to the stored labels, so the order of the rules does not matter: `{1: 2, 2: 3}`
changes 1 to 2 and 2 to 3, and `{1: 2, 2: 1}` swaps the two labels. Older versions applied a rule to the result of the
rule before it, so with `{1: 2, 2: 3}` label 1 became 3. Such chained rules now give other labels, without a warning.
Other rules, such as `{4: 1, 3: 1}`, give the same labels as before. (Only if two old labels are the same as `uint8`,
such as -1 and 255, does the order matter: the first rule is used.) Check your configs before you compare with older runs.

## Finding slides and annotations

`create_batch_sampler`, `get_files` and `whole_slide_files_from_folder_factory` return files in a fixed order: by
extension, then in natural order (`2` before `10`, capitals before small letters; with `recursive=True`, by full path). Older versions changed the order from run to run, even
with a fixed `seed`.

Texts to look for or leave out, such as `mask` for slides and `tif` for annotations, are compared with the file name only.
Older versions compared the whole path, so slides in a folder such as `masks/` were left out without a warning. They are
now found; check the number of slides if you have such folders.

## Capitals in label names

Capitals in `labels` and `label_names` no longer matter. Before, `labels={"Tumor": 1}` gave one huge tile for every
annotation, without a warning; only `{"tumor": 1}` worked.

## Unclosed outlines in QuPath files

QuPath can save an outline without closing it, for example one drawn with the line tool. In older versions it became a
single point without a warning and gave no tiles, or the file could not be read, depending on the installed
`wholeslidedata`. The outline is now closed, which can add training tiles, and a warning gives the number of such
outlines in the file. Everything inside is used, also places that the line goes around twice; an outline that crosses
itself can give several areas. An outline without an area, such as one with only two points, is left out, and the warning
counts these too.

If you create a parser yourself, use the one of this package; the one of `wholeslidedata` stops with an error:

```python
from wsi_data.wholeslidedata.parser import QuPathAnnotationParser
```

## One resolution in `create_batch_sampler`

`create_batch_sampler(file_type="wsi")` now works; without `spacing` it uses 0.5. As with `"mrwsi"`, a tile is read from
a finer level and resized if the slide has no level close to `spacing`; without a finer level it is an error.
If you pass `image_files` with `"wsi"`, use `MyWholeSlideImageFile`; the `WholeSlideImageFile` of `wholeslidedata` cannot
resize and is rejected.

`create_batch_sampler` and `MultiResPatchSampler` no longer accept `tissue_percentage` and `blurriness_threshold`, which
never had any effect there. Remove them from your calls, also where arguments are passed by position; the tiles stay the
same. `Single_WSI_Dataset` still filters tiles with both.

## Holes in annotation tiles

`MaskedTiledAnnotationCallback` now also keeps the holes of an annotation. `tile.mask_coordinates` has the outer outlines,
as before; `tile.mask_holes` has a list of hole outlines for each of them, in the same order.
`draw_relative_annotations(plot_mask=True)` no longer fills these holes, and draws `outline_color` around them too.
Tiles outside the annotation or completely inside a hole have empty lists; drawing them used to fail with a `TypeError`.
Before, `mask_coordinates` had one empty outline for them, so check that the list is not empty before using its first item.

## Masks of tiles

The masks of `create_batch_sampler` now have the label of the annotation at each pixel. If label 1 covers 40% of a tile,
label 2 covers 30% and the rest has no annotation, the mask shows these areas, with 0 for the rest. A hole is 0 too,
unless another annotation lies there: then it has that label. Pixels on the border of an annotation belong to it, so the
pixel counts can be slightly higher. Where annotations overlap, the highest label is used.

Before, the masks were drawn from the kept tiles, so the whole tile got one label. **This changes training labels, also
with the default `intersection_percentage=1.0`:** another label inside a tile was missing where it had no kept tile of
its own, and context masks were 0 outside the kept tiles. `intersection_percentage` still decides which tiles are kept,
for each annotation separately.

`get_data(with_mask=True)` of the slide classes does the same if their annotations come from
`MaskedTiledAnnotationCallback`. Put callbacks that scale annotations before that one; otherwise the masks show whole
tiles again.

Pixels without annotation are 0, so do not use 0 as the value of a label if you need to tell them apart. The default
`labels` of `create_batch_sampler` uses 0 for `tissue`.

## Names of spacings

`create_batch_sampler(file_type="mrwsi")` needs a spacing named `target`; `Single_WSI_Dataset` with several resolutions
needs `target` and `context`. You can add others, for example `{"target": 0.5, "context": 2.0, "10x": 1.0}`.

With several resolutions, `Single_WSI_Dataset` and `DatasetHDF5` now raise `ValueError` for the names `image`, `mask` and
any name containing `_mask`. Before, they could mix up tiles and masks without an error. In `DatasetHDF5` this is about
the keys of `data_cols`; the columns in the file can have any name.

The name `details` no longer has a special meaning. Its tile was skipped, which made `create_batch_sampler` fail; now it
is read like any other. If you use `details` in `Single_WSI_Dataset`, declare it in the transform, and add it to
`tissue_percentage` and `blurriness_threshold` if you set them. `get_num_details` was removed.

The name `graph` no longer has a special meaning either. `create_batch_sampler` returned its tile without a mask; now it
returns both, as for any other name.

## Transforms in `Single_WSI_Dataset`

An `albumentations.Compose` changes all images and masks of a tile together. With several resolutions it must declare
the others, otherwise the dataset raises `ValueError`:

```python
transform = get_augmentor(
    patch_size=512,
    additional_targets={"context": "image", "context_mask": "mask"},  # context_mask only with segmentation=True
)
```

Other transforms, such as torchvision ones, are accepted only for one resolution without masks.

The dataset checks that every input is declared, not what each transform does with it. The flips, rotations, resizing,
affine and elastic transforms of albumentations also move masks. `SelectiveChannelTransform`, or a custom transform
written only for images, does not, so do not move pixels with those.

## Training augmentation

`get_augmentor` resizes a tile to `patch_size`, replaces its black background with `constant_pad_value`, and then, only
with `split="train"`, applies these random transforms in this order:

| Transform | Tiles | Default |
|---|---|---|
| Horizontal flip, vertical flip, right-angle rotation | 50% each (a quarter of the rotations are by 0 degrees) | on |
| `affine`: scale, rotation up to 30 degrees, shear, and shift up to 10% in any direction | 15% | off |
| Brightness and contrast, up to 20% | 30% | on |
| `hsv`: hue and saturation | 30% | off |
| `sharpen` | 30% | off |
| `noise`: standard deviation of 3 to 7 grey levels | 30% | off |

Turn on the optional ones by name, for example `get_augmentor(512, hsv=True, affine=True)`. Transpose and elastic were
removed. Affine borders get `constant_pad_value`, or 0 with `replace_background=False`; masks always get 0 there.

Only `patch_size` can be passed by position. `enable_stain_augmentation` is now `hsv`, off by default.
`ReplaceBackgroundColor` no longer takes `always_apply`: `p` alone decides, passed by keyword. The removed names, and
other arguments passed by position, raise `TypeError`.

## Random draws in training

A training pipeline from `get_augmentor` makes different random draws in every `DataLoader` worker and epoch. To repeat a
run, seed both generators in a new process, before the first tile:

```python
random.seed(0)
torch.manual_seed(0)
```

- A used pipeline continues its draws; seeding `random` again does not restart it. The same holds for each worker with
  `persistent_workers=True`. Create a new pipeline, or call `transform.set_random_seed(None)`, to start again; for
  persistent workers, also create a new `DataLoader`.
- `transform.set_random_seed(n)` works in the current process only, not in workers. It gives every transform the same
  stream, so they tend to be applied together.
- This does not cover pipelines built directly with `A.Compose`: in albumentations 2 all workers then make the same draws.
- In distributed training, give each rank its own seed.
