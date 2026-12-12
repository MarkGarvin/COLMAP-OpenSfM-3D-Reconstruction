#!/usr/bin/env python3
"""Import learned_features.py output into an OpenSfM v0.5.1 dataset.

Runs inside the OpenSfM container (run_opensfm.py --frontend learned does this):
    python3 /scripts/opensfm_import_learned.py /data /data/learned

Writes features/<image>.features.npz and matches/<image>_matches.pkl.gz with
OpenSfM's own functions, so the rest of the pipeline (create_tracks,
reconstruct, ...) reads them as if detect_features and match_features had made
them. Must stay Python 3.8 compatible.

Feature points are stored in OpenSfM's normalised coordinates:
    x_n = (x + 0.5 - w / 2) / max(w, h),  y_n = (y + 0.5 - h / 2) / max(w, h)
The feature "size" is OpenSfM's measurement scale in bundle adjustment. ALIKED has
no scale, so every keypoint gets SIZE_PX pixels at the processing resolution
(feature_process_size), normalised the same way; the angle is 0.
"""
import os
import sys

import numpy as np

SIZE_PX = 4.0


def main(data_path, learned_path):
    sys.path.insert(0, "/source/OpenSfM")
    from opensfm import dataset, features, matching

    data = dataset.DataSet(data_path)
    process_size = float(data.config["feature_process_size"])
    images = data.images()

    for image in images:
        f = np.load(os.path.join(learned_path, "features", image + ".npz"))
        kpts = f["keypoints"].astype(np.float64)
        w, h = int(f["width"]), int(f["height"])
        points = np.zeros((len(kpts), 4), dtype=np.float64)
        points[:, :2] = features.normalized_image_coordinates(kpts, w, h)
        scale = min(process_size, max(w, h)) if process_size > 0 else max(w, h)
        points[:, 2] = SIZE_PX / scale
        points[:, 3] = 0.0
        data.save_features(image, points, f["descriptors"].astype(np.float32), f["colors"])
        print("{}: {} features".format(image, len(kpts)))

    m = np.load(os.path.join(learned_path, "matches.npz"))
    names = [str(n) for n in m["images"]]
    pairs, offsets, all_matches = m["pairs"], m["offsets"], m["matches"]
    missing = sorted(set(names) - set(images))
    if missing:
        print("WARNING: {} matched images are not in the dataset, e.g. {}".format(len(missing), missing[0]))

    pair_matches = {}
    for k in range(len(pairs)):
        i, j = int(pairs[k, 0]), int(pairs[k, 1])
        im1, im2 = names[i], names[j]
        if im1 not in images or im2 not in images:
            continue
        pair_matches[im1, im2] = np.asarray(all_matches[offsets[k]:offsets[k + 1]], dtype=np.int32)
    matching.save_matches(data, images, pair_matches)
    print("Imported matches for {} image pairs".format(len(pair_matches)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: opensfm_import_learned.py <dataset> <learned folder>")
    main(sys.argv[1], sys.argv[2])
