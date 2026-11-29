#!/usr/bin/env python3
"""Prepare the images used by the experiments. Everything is written under data/.

Subcommands
  inputs    the fixed inputs of the scaling experiments, taken from super-resolution
            outputs: the first N images (name order, --count, default 10) of --sr-dir,
            normally data/sr/div2k_val/bicubic_x4. Every image is written twice:
              crop1080x800_<stem>  1080x800 (width x height) centre crop
              full2k_<stem>        the complete image
            The manifest lists crop and full image of image 1, then of image 2, and so on;
            every entry carries its size class and the image it comes from. Images smaller
            than the crop are passed over (and listed in the manifest).
            Without such images a synthetic stand-in of the same sizes is built for up to N
            bundled images by mirror-tiling them, so the pipeline still runs offline; the
            manifest records which source was used. --quick writes a second manifest with
            two small bundled images, each as a centre crop and as the complete image.
  describe  print a one-line note when the fixed inputs of a manifest are not what the
            experiment design asks for (synthetic stand-ins, or fewer images than requested);
            prints nothing otherwise. Used by run_all.sh for its warnings.
  bicubic   x4 "super-resolution" outputs of a directory of HR images: the image is cropped
            (top-left) to a multiple of 4, reduced by 4 and enlarged by 4 again.
            Resampler: Pillow Image.resize(..., Image.BICUBIC) in both directions, applied
            to 8-bit RGB (Keys cubic kernel, a = -0.5, with Pillow's antialiasing support
            scaling when reducing). This is NOT MATLAB's imresize, so scores differ slightly
            from numbers published with MATLAB-generated bicubic images.
  extract   unpack a .zip / .tar(.gz) archive safely (no paths outside the target),
            optionally only the first N image members in name order.
  collect   copy the images of every directory of an unpacked tree into
            data/hr/<prefix>_<dir> or data/sr/<prefix>_<dir>/<method>.

The outputs are deterministic for a given Pillow version, which is recorded in the manifests.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile

from PIL import Image
import PIL

IMAGE_EXT = (".png", ".bmp", ".jpg", ".jpeg")
CROP_W, CROP_H = 1080, 800
FULL_W, FULL_H = 2040, 1356  # size of the synthetic stand-in for a 2K image
QUICK_CROP_W, QUICK_CROP_H = 320, 240  # crop of the smoke-test inputs
SIZE_CROP, SIZE_FULL = "crop1080x800", "full2k"


def is_image(name):
    return name.lower().endswith(IMAGE_EXT) and not os.path.basename(name).startswith(".")


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if is_image(f))


def centre_crop(im, w, h):
    if im.width < w or im.height < h:
        raise SystemExit(f"image {im.width}x{im.height} is smaller than the {w}x{h} crop")
    left, top = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((left, top, left + w, top + h))


def mirror_tile(im, w, h):
    """Fill a w x h canvas with reflected copies of im (no seams, deterministic)."""
    flips = [[im, im.transpose(Image.FLIP_LEFT_RIGHT)],
             [im.transpose(Image.FLIP_TOP_BOTTOM), im.transpose(Image.ROTATE_180)]]
    out = Image.new("RGB", (w, h))
    for j in range(0, (h + im.height - 1) // im.height):
        for i in range(0, (w + im.width - 1) // im.width):
            out.paste(flips[j % 2][i % 2], (i * im.width, j * im.height))
    return out


def entry(ident, path, source, size_class, image):
    with Image.open(path) as im:
        return {"id": ident, "path": os.path.abspath(path), "width": im.width, "height": im.height, "source": source,
                "size_class": size_class, "image": image}


def stem_of(path):
    """File name without extension, reduced to characters that are safe in report names."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_")


def save_if_stale(make, path, source):
    """Write path with make() unless it exists and is newer than its source."""
    if os.path.isfile(path) and os.path.getsize(path) > 0 and os.path.getmtime(path) >= os.path.getmtime(source):
        return
    make().save(path + ".tmp.png")
    os.replace(path + ".tmp.png", path)


def write_pair(out, stem, src, load, source):
    """Write the centre crop and the complete image of one source; returns their two entries."""
    crop_path = os.path.join(out, f"{SIZE_CROP}_{stem}.png")
    full_path = os.path.join(out, f"{SIZE_FULL}_{stem}.png")
    save_if_stale(lambda: centre_crop(load(), CROP_W, CROP_H), crop_path, src)
    save_if_stale(load, full_path, src)
    return [entry(f"{SIZE_CROP}_{stem}", crop_path, source + ", centre crop", SIZE_CROP, stem),
            entry(f"{SIZE_FULL}_{stem}", full_path, source, SIZE_FULL, stem)]


def bundled_seeds(a):
    """(paths, description) of the bundled images: their x4 bicubic versions when they exist."""
    seeds = list_images(a.fallback_sr_dir) if a.fallback_sr_dir else []
    if seeds:
        return seeds, "x4 bicubic version of bundled test image"
    seeds = [p for p in list_images(a.fallback_dir) if re.search(r"(?<!x4bicubic)_rgb\.png$", os.path.basename(p))]
    if not seeds:
        raise SystemExit(f"no bundled images in {a.fallback_dir}")
    return seeds, "bundled test image"


def cmd_inputs(a):
    os.makedirs(a.out, exist_ok=True)
    inputs, info = [], {}
    if a.quick:
        classes = ("quick_crop", "quick_full")
        seeds, kind = bundled_seeds(a)
        for seed in seeds[:2]:
            stem = re.sub(r"_rgb$", "", stem_of(seed))
            source = f"{kind} {os.path.basename(seed)}"
            crop_path = os.path.join(a.out, f"quick_crop_{stem}.png")
            full_path = os.path.join(a.out, f"quick_full_{stem}.png")
            save_if_stale(lambda: centre_crop(Image.open(seed).convert("RGB"), QUICK_CROP_W, QUICK_CROP_H), crop_path, seed)
            save_if_stale(lambda: Image.open(seed).convert("RGB"), full_path, seed)
            inputs.append(entry(f"quick_crop_{stem}", crop_path, source + ", centre crop", "quick_crop", stem))
            inputs.append(entry(f"quick_full_{stem}", full_path, source, "quick_full", stem))
        path = os.path.join(a.out, "manifest_quick.json")
    else:
        classes = (SIZE_CROP, SIZE_FULL)
        picked, skipped = [], []
        for p in (list_images(a.sr_dir) if a.sr_dir else []):
            if len(picked) >= a.count:
                break
            with Image.open(p) as im:
                if im.width < CROP_W or im.height < CROP_H:
                    skipped.append(f"{os.path.basename(p)} ({im.width}x{im.height})")
                    continue
            picked.append(p)
        if picked:
            info = {"source": os.path.abspath(a.sr_dir), "synthetic": False}
            for p in picked:
                stem = stem_of(p)
                source = f"super-resolution output {os.path.basename(os.path.dirname(os.path.abspath(a.sr_dir)))}/" \
                         f"{os.path.basename(os.path.abspath(a.sr_dir))}/{os.path.basename(p)}"
                inputs += write_pair(a.out, stem, p, lambda p=p: Image.open(p).convert("RGB"), source)
        else:
            # offline stand-ins: one per bundled image, never more than there are
            info = {"source": "synthetic stand-ins (no super-resolution outputs of DIV2K available)", "synthetic": True}
            seeds, kind = bundled_seeds(a)
            for seed in seeds[:a.count]:
                stem = "synthetic_" + re.sub(r"_rgb$", "", stem_of(seed))
                source = f"synthetic stand-in: mirror-tiled {kind} {os.path.basename(seed)} (DIV2K not available)"
                inputs += write_pair(a.out, stem, seed,
                                     lambda seed=seed: mirror_tile(Image.open(seed).convert("RGB"), FULL_W, FULL_H), source)
        info.update({"requested": a.count, "used": len(inputs) // 2, "too_small_for_the_crop": skipped})
        path = os.path.join(a.out, "manifest.json")
    if not inputs:
        raise SystemExit("no input image could be prepared")
    # files of an earlier layout or of a longer list must not be picked up by accident
    keep = {os.path.basename(e["path"]) for e in inputs}
    for f in os.listdir(a.out):
        if f.endswith(".png") and f not in keep and re.match(rf"({'|'.join(classes)})(_|\.)", f):
            os.remove(os.path.join(a.out, f))
    manifest = {"quick": bool(a.quick), "pillow": PIL.__version__, "size_classes": list(classes), "inputs": inputs}
    if info:
        manifest["scaling_images"] = info
    with open(path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(path + ".tmp", path)
    for e in inputs:
        print(f"input {e['id']}: {e['width']}x{e['height']}  {e['path']}  [{e['source']}]")


def cmd_describe(a):
    info = json.load(open(a.manifest)).get("scaling_images", {})
    want = a.requested or 10
    if info.get("synthetic"):
        print(f"the scaling inputs are {info.get('used')} synthetic stand-in(s) built from the bundled images, because no x4 "
              "bicubic output of DIV2K is available: good for testing the pipeline, not the inputs of the experiment design")
    elif info.get("used", want) < want:
        print(f"only {info.get('used')} of the {want} requested scaling images are available")


def bicubic_x4(src, dst, factor=4):
    im = Image.open(src).convert("RGB")
    w, h = im.width // factor * factor, im.height // factor * factor
    if w < factor or h < factor:
        raise ValueError("image too small")
    im = im.crop((0, 0, w, h))
    small = im.resize((w // factor, h // factor), Image.BICUBIC)
    small.resize((w, h), Image.BICUBIC).save(dst)


def cmd_bicubic(a):
    images = list_images(a.src)
    if a.exclude:
        images = [p for p in images if not re.search(a.exclude, os.path.basename(p))]
    if a.limit:
        images = images[:a.limit]
    os.makedirs(a.dst, exist_ok=True)
    made = 0
    for src in images:
        dst = os.path.join(a.dst, os.path.splitext(os.path.basename(src))[0] + ".png")
        if os.path.isfile(dst) and os.path.getsize(dst) > 0:
            continue
        try:
            bicubic_x4(src, dst + ".tmp.png")
            os.replace(dst + ".tmp.png", dst)
            made += 1
        except (OSError, ValueError) as e:
            print(f"skipped {src}: {e}", file=sys.stderr)
    with open(os.path.join(a.dst, "README.txt"), "w") as f:
        f.write("x4 bicubic outputs generated by tools/make_inputs.py bicubic:\n"
                "crop to a multiple of 4 (top-left), Pillow Image.BICUBIC down by 4, Pillow Image.BICUBIC up by 4,\n"
                f"8-bit RGB, Pillow {PIL.__version__}. Not MATLAB imresize.\nsource: {os.path.abspath(a.src)}\n")
    print(f"bicubic x4: {len(images)} image(s) in {a.dst} ({made} new)")


def safe_target(dest, name):
    target = os.path.realpath(os.path.join(dest, name))
    if not target.startswith(os.path.realpath(dest) + os.sep):
        raise SystemExit(f"archive member escapes the target directory: {name}")
    return target


def cmd_extract(a):
    os.makedirs(a.dest, exist_ok=True)
    count = 0
    if zipfile.is_zipfile(a.archive):
        with zipfile.ZipFile(a.archive) as z:
            names = sorted(n for n in z.namelist() if not n.endswith("/"))
            if a.images_only:
                names = [n for n in names if is_image(n)]
            if a.first:
                names = names[:a.first]
            for n in names:
                target = safe_target(a.dest, os.path.basename(n) if a.flat else n)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(n) as src, open(target, "wb") as out:  # CRC is verified while reading
                    shutil.copyfileobj(src, out)
                count += 1
    elif tarfile.is_tarfile(a.archive):
        with tarfile.open(a.archive) as t:
            members = sorted((m for m in t.getmembers() if m.isfile()), key=lambda m: m.name)
            if a.images_only:
                members = [m for m in members if is_image(m.name)]
            if a.first:
                members = members[:a.first]
            for m in members:
                target = safe_target(a.dest, os.path.basename(m.name) if a.flat else m.name)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with t.extractfile(m) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
                count += 1
    else:
        raise SystemExit(f"{a.archive}: not a zip or tar archive")
    if count < a.expect:
        raise SystemExit(f"{a.archive}: extracted {count} file(s), expected at least {a.expect}")
    print(f"extracted {count} file(s) into {a.dest}")


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def cmd_collect(a):
    """Every directory below --src that directly holds images becomes one image set."""
    found = 0
    for root, _dirs, files in sorted(os.walk(a.src)):
        images = sorted(f for f in files if is_image(f))
        if a.match:
            images = [f for f in images if re.search(a.match, f)]
        rel = os.path.relpath(root, a.src)
        if not images or (a.skip_dirs and re.search(a.skip_dirs, rel, re.I)):
            continue
        name = "_".join(x for x in (a.prefix, slug("" if rel == "." else rel)) if x)
        if a.kind == "hr":
            dest = os.path.join(a.data, "hr", name)
        elif a.method:
            dest = os.path.join(a.data, "sr", name, a.method)
        else:  # the directory name is the method, the prefix is the set
            dest = os.path.join(a.data, "sr", a.prefix, slug(rel) or "published")
        os.makedirs(dest, exist_ok=True)
        for f in images:
            target = os.path.join(dest, f)
            if not os.path.isfile(target):
                shutil.copyfile(os.path.join(root, f), target)
        print(f"collected {len(images)} image(s): {dest}")
        found += 1
    if not found:
        raise SystemExit(f"no images found below {a.src}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inputs")
    p.add_argument("--sr-dir", help="directory of super-resolution outputs, e.g. data/sr/div2k_val/bicubic_x4")
    p.add_argument("--count", type=int, default=10, help="number of images (default 10)")
    p.add_argument("--fallback-sr-dir", help="x4 bicubic versions of the bundled images, e.g. data/sr/bundled/bicubic_x4")
    p.add_argument("--fallback-dir", default="tests/images")
    p.add_argument("--out", default="data/inputs")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_inputs)

    p = sub.add_parser("describe")
    p.add_argument("--manifest", required=True)
    p.add_argument("--requested", type=int, default=0, help="number of images asked for (0 = the default of 10)")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("bicubic")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--exclude", help="regular expression on the file name")
    p.set_defaults(func=cmd_bicubic)

    p = sub.add_parser("extract")
    p.add_argument("archive")
    p.add_argument("dest")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--flat", action="store_true", help="drop the directories stored in the archive")
    p.add_argument("--images-only", action="store_true")
    p.add_argument("--expect", type=int, default=1, help="minimum number of extracted files")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("collect")
    p.add_argument("--src", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--kind", choices=("hr", "sr"), required=True)
    p.add_argument("--prefix", default="")
    p.add_argument("--method", help="sr: method name (default: the directory name)")
    p.add_argument("--match", help="regular expression a file name must match")
    p.add_argument("--skip-dirs", help="regular expression of directories to ignore")
    p.set_defaults(func=cmd_collect)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
