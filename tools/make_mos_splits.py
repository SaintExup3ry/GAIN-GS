"""
Write splits.json for every Messy Rooms scene: the first 80% of the frames (sorted color/*.png) are train and the last
20% are test, the split of Contrastive Lift (dataset/many_object_scenes.py).

Usage:
    python tools/make_mos_splits.py --data_root data/mos
"""

import os
import json
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/mos")
    args = parser.parse_args()

    for scene in sorted(os.listdir(args.data_root)):
        color_dir = os.path.join(args.data_root, scene, "color")
        if not os.path.isdir(color_dir):
            continue
        frames = sorted(f[:-4] for f in os.listdir(color_dir) if f.endswith(".png"))
        n_train = int(len(frames) * 0.8)
        with open(os.path.join(args.data_root, scene, "splits.json"), "w") as f:
            json.dump({"train": frames[:n_train], "test": frames[n_train:]}, f, indent=2)
        print(f"[{scene}] train {n_train}, test {len(frames) - n_train}")


if __name__ == "__main__":
    main()
