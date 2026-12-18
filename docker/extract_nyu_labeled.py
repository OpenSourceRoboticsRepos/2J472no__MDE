"""Extract the official NYU-Depth-v2 labeled split (795 train / 654 test) from
nyu_depth_v2_labeled.mat + splits.mat into the BTS / Monocular-Depth-Estimation
-Toolbox layout used by configs/_base_/datasets/nyu.py:
    <out>/<sceneType>/rgb_<idx:05d>.jpg, <out>/<sceneType>/sync_depth_<idx:05d>.png
(1-based index into the labeled set, depth in millimetres, uint16; the white
border outside [7:474, 7:632] is zeroed as in the BTS extraction script).
Writes official_train.txt and official_test.txt and checks the test list
against the repository's splits/nyu_test.txt.

usage: python extract_nyu_labeled.py <labeled.mat> <splits.mat> <out_dir> [repo_test_split]
"""
import os
import sys

import cv2
import h5py
import numpy as np
import scipy.io


def main(mat_path, splits_path, out_dir, repo_split=None):
    splits = scipy.io.loadmat(splits_path)
    train_idx = set(int(i) for i in splits['trainNdxs'].ravel())
    test_idx = set(int(i) for i in splits['testNdxs'].ravel())
    lines = {'train': [], 'test': []}
    with h5py.File(mat_path, 'r') as f:
        images = f['images']          # (N, 3, 640, 480)
        depths = f['depths']          # (N, 640, 480), metres
        scene_refs = f['sceneTypes'][0]
        n = images.shape[0]
        for i in range(n):
            idx = i + 1
            scene = ''.join(chr(c) for c in f[scene_refs[i]][:].ravel())
            rgb = np.transpose(images[i], (2, 1, 0))      # 480x640x3 RGB
            depth = np.transpose(depths[i], (1, 0))       # 480x640
            rgb_out = np.zeros_like(rgb)
            rgb_out[7:474, 7:632] = rgb[7:474, 7:632]
            depth_out = np.zeros(depth.shape, np.uint16)
            depth_out[7:474, 7:632] = np.round(depth[7:474, 7:632] * 1000.0).astype(np.uint16)
            os.makedirs(os.path.join(out_dir, scene), exist_ok=True)
            rgb_name = f'{scene}/rgb_{idx:05d}.jpg'
            depth_name = f'{scene}/sync_depth_{idx:05d}.png'
            cv2.imwrite(os.path.join(out_dir, rgb_name), rgb_out[:, :, ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(out_dir, depth_name), depth_out)
            key = 'train' if idx in train_idx else 'test' if idx in test_idx else None
            if key:
                lines[key].append(f'{rgb_name} {depth_name} 518.8579')
    for key, items in lines.items():
        with open(os.path.join(out_dir, f'official_{key}.txt'), 'w') as fh:
            fh.write('\n'.join(items) + '\n')
    print(f'[extract] train {len(lines["train"])}, test {len(lines["test"])}')
    if repo_split:
        with open(repo_split) as fh:
            repo = set(line.split()[0] for line in fh if line.strip())
        ours = set(line.split()[0] for line in lines['test'])
        print(f'[extract] test list equals repo splits/nyu_test.txt: {repo == ours} '
              f'(repo {len(repo)}, ours {len(ours)}, common {len(repo & ours)})')


if __name__ == '__main__':
    main(*sys.argv[1:5])
