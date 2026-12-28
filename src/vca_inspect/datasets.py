"""Reproducible, lean stratified dataset builders & loaders for RDD2022 and CODEBRIM.

Downloads ONLY the exact deterministic benchmark splits directly onto the project drive
(never full 11–12 GB raw archives, never touching C:) and writes SHA-256 verified
CSV manifests to `data/manifests/`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
import yaml
from huggingface_hub import HfApi, hf_hub_url
from PIL import Image
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from .env_guard import enforce_project_caches, project_root
from .schemas import CODEBRIM_CLASSES, RDD2022_CLASSES, InspectionSample, code_to_letter

enforce_project_caches()

# Canonical severity ordering (most severe first) when multiple defects co-occur
RDD2022_PRIORITY = ["D40", "D20", "D10", "D00", "NO_DAMAGE"]
CODEBRIM_PRIORITY = ["ExposedBars", "Spallation", "Crack", "CorrosionStain", "Efflorescence", "Background"]
CANONICAL_RDD_CODES = {"D00", "D10", "D20", "D40"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_session(pool_size: int = 32) -> requests.Session:
    sess = requests.Session()
    retry = Retry(total=4, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "VCA-Inspect/0.1"})
    return sess


_SESSION = _make_session(32)


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    resp = _SESSION.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


class _RemoteRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests (for remote ZIP extraction)."""

    def __init__(self, url: str) -> None:
        resp = _SESSION.head(url, allow_redirects=True, timeout=30)
        resp.raise_for_status()
        self.length = int(resp.headers["Content-Length"])
        self.final_url = resp.url
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self.length + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        end = self.length - 1 if n == -1 else min(self.length - 1, self._pos + n - 1)
        if self._pos > end:
            return b""
        resp = _SESSION.get(
            self.final_url,
            headers={"Range": f"bytes={self._pos}-{end}"},
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data


def save_manifest(samples: list[InspectionSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "dataset",
        "region",
        "split",
        "image_path",
        "label_code",
        "label_letter",
        "all_label_codes",
        "is_multi_defect",
        "is_severe",
        "sha256",
        "width",
        "height",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            row = s.to_dict()
            row["all_label_codes"] = json.dumps(s.all_label_codes)
            writer.writerow(row)


def load_manifest(path: Path) -> list[InspectionSample]:
    samples: list[InspectionSample] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            samples.append(
                InspectionSample(
                    sample_id=row["sample_id"],
                    dataset=row["dataset"],
                    region=row["region"],
                    split=row["split"],
                    image_path=row["image_path"],
                    label_code=row["label_code"],
                    label_letter=row["label_letter"],
                    all_label_codes=json.loads(row["all_label_codes"]),
                    is_multi_defect=row["is_multi_defect"] in ("True", "true", "1"),
                    is_severe=row["is_severe"] in ("True", "true", "1"),
                    sha256=row["sha256"],
                    width=int(row["width"]),
                    height=int(row["height"]),
                )
            )
    return samples


def _figshare_slice_download(url: str, start: int, end: int, dest: Path) -> None:
    """Download an exact byte slice from Figshare via curl --http1.1 with stall auto-retry."""
    import subprocess

    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_bytes = end - start + 1
    for attempt in range(5):
        if dest.exists():
            dest.unlink()
        cmd = [
            "curl.exe",
            "--http1.1",
            "-L",
            "--fail",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "30000",
            "--speed-time",
            "12",
            "-r",
            f"{start}-{end}",
            "-o",
            str(dest),
            url,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size == expected_bytes:
            return
        print(f"  [retry {attempt+1}/5] slice download stalled or incomplete, retrying...")
    raise RuntimeError(f"Failed to download byte slice {start}-{end} to {dest}")


def build_rdd2022_benchmark(
    seed: int = 2026,
    figshare_url: str = "https://ndownloader.figshare.com/files/38030910",
) -> Path:
    """Build deterministic stratified RDD2022 benchmark directly from official Figshare archive.

    Streams each stored country sub-archive (`Japan`, `India`, `Czech`, `United_States`)
    into `.cache/tmp/`, parses canonical Pascal VOC XML annotations (`D00`, `D10`, `D20`, `D40`,
    and `NO_DAMAGE`), extracts ONLY the deterministic stratified splits, and deletes each
    temporary zip immediately (~160 MB final disk footprint on G:, 0 bytes on C:).

    Splits:
      - Japan + India (Asian source domain):
          * cal:       300 images (30/class/country x 5 classes x 2 countries)
          * test_id:   500 images (50/class/country x 5 classes x 2 countries)
          * train_ref: 300 images (30/class/country x 5 classes x 2 countries)
      - Czech + United_States (Western OOD cross-region shift):
          * test_ood:  400 images (40/class/country x 5 classes x 2 countries)
    """
    root = project_root()
    out_img_dir = root / "data" / "raw" / "rdd2022"
    tmp_dir = root / ".cache" / "tmp"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "data" / "manifests" / "rdd2022_manifest.csv"

    rng = random.Random(seed)

    # Read outer Figshare ZIP central directory via HTTP Range
    r0 = _SESSION.get(figshare_url, headers={"Range": "bytes=0-0"}, timeout=30)
    r0.raise_for_status()
    total_len = int(r0.headers["Content-Range"].split("/")[1])

    class _OuterFigshareRange(io.RawIOBase):
        def __init__(self) -> None:
            self._pos = 0
        def readable(self) -> bool: return True
        def seekable(self) -> bool: return True
        def tell(self) -> int: return self._pos
        def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
            if whence == io.SEEK_SET: self._pos = offset
            elif whence == io.SEEK_CUR: self._pos += offset
            elif whence == io.SEEK_END: self._pos = total_len + offset
            return self._pos
        def read(self, n: int = -1) -> bytes:
            end = total_len - 1 if n == -1 else min(total_len - 1, self._pos + n - 1)
            if self._pos > end: return b""
            resp = _SESSION.get(figshare_url, headers={"Range": f"bytes={self._pos}-{end}"}, timeout=60)
            resp.raise_for_status()
            data = resp.content
            self._pos += len(data)
            return data

    country_plan: dict[str, dict[str, int]] = {
        "Japan": {"cal": 30, "test_id": 50, "train_ref": 30},
        "India": {"cal": 30, "test_id": 50, "train_ref": 30},
        "Czech": {"test_ood": 40},
        "United_States": {"test_ood": 40},
    }

    with zipfile.ZipFile(_OuterFigshareRange()) as outer_zf:
        country_offsets: dict[str, tuple[int, int]] = {}
        for country in country_plan:
            zi = outer_zf.getinfo(f"RDD2022/{country}.zip")
            r_hdr = _SESSION.get(
                figshare_url,
                headers={"Range": f"bytes={zi.header_offset}-{zi.header_offset + 256}"},
                timeout=30,
            )
            r_hdr.raise_for_status()
            hdr = r_hdr.content
            fn_len = int.from_bytes(hdr[26:28], "little")
            ex_len = int.from_bytes(hdr[28:30], "little")
            data_start = zi.header_offset + 30 + fn_len + ex_len
            data_end = data_start + zi.file_size - 1
            country_offsets[country] = (data_start, data_end)

    samples: list[InspectionSample] = []

    for country, split_quotas in country_plan.items():
        data_start, data_end = country_offsets[country]
        tmp_zip = tmp_dir / f"rdd2022_{country}.zip"
        size_mb = (data_end - data_start + 1) / 1e6
        print(f"[RDD2022] Streaming official {country}.zip ({size_mb:.1f} MB) -> {tmp_zip.name} ...")
        _figshare_slice_download(figshare_url, data_start, data_end, tmp_zip)

        try:
            with zipfile.ZipFile(tmp_zip, "r") as czf:
                names = czf.namelist()
                xml_by_stem: dict[str, str] = {}
                img_by_stem: dict[str, str] = {}
                for nm in names:
                    if "/train/annotations/xmls/" in nm and nm.endswith(".xml"):
                        xml_by_stem[Path(nm).stem] = nm
                    elif "/train/images/" in nm and nm.lower().endswith((".jpg", ".jpeg", ".png")):
                        img_by_stem[Path(nm).stem] = nm

                class_buckets: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
                for stem in sorted(img_by_stem.keys()):
                    codes: set[str] = set()
                    xml_entry = xml_by_stem.get(stem)
                    if xml_entry:
                        xml_root = ET.fromstring(czf.read(xml_entry))
                        for obj in xml_root.findall("object"):
                            name_el = obj.find("name")
                            if name_el is not None and name_el.text:
                                code = name_el.text.strip()
                                if code in CANONICAL_RDD_CODES:
                                    codes.add(code)
                    if not codes:
                        primary = "NO_DAMAGE"
                        all_codes = ["NO_DAMAGE"]
                    else:
                        primary = next(c for c in RDD2022_PRIORITY if c in codes)
                        all_codes = [c for c in RDD2022_PRIORITY if c in codes]
                    class_buckets[primary].append((stem, img_by_stem[stem], all_codes))

                print(
                    f"[RDD2022 {country}] parsed {len(img_by_stem)} train images -> "
                    + ", ".join(f"{c}:{len(class_buckets[c])}" for c in RDD2022_PRIORITY)
                )

                for c in RDD2022_PRIORITY:
                    pool = class_buckets[c]
                    rng.shuffle(pool)
                    cursor = 0
                    for split_name, q in split_quotas.items():
                        take = pool[cursor : cursor + q]
                        cursor += len(take)
                        for stem, img_entry, all_codes in take:
                            ext = Path(img_entry).suffix.lower() or ".jpg"
                            local_rel = Path("data") / "raw" / "rdd2022" / country / f"{stem}{ext}"
                            local_abs = root / local_rel
                            local_abs.parent.mkdir(parents=True, exist_ok=True)
                            raw = czf.read(img_entry)
                            local_abs.write_bytes(raw)
                            with Image.open(io.BytesIO(raw)) as im:
                                w, h = im.size
                            letter = code_to_letter("rdd2022", c)
                            samples.append(
                                InspectionSample(
                                    sample_id=f"rdd2022_{country}_{stem}",
                                    dataset="rdd2022",
                                    region=country,
                                    split=split_name,
                                    image_path=local_rel.as_posix(),
                                    label_code=c,
                                    label_letter=letter,
                                    all_label_codes=all_codes,
                                    is_multi_defect=len(all_codes) > 1,
                                    is_severe=bool(RDD2022_CLASSES[letter]["severe"]),
                                    sha256=_sha256_bytes(raw),
                                    width=w,
                                    height=h,
                                )
                            )
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink()

    samples.sort(key=lambda s: (s.split, s.region, s.sample_id))
    save_manifest(samples, manifest_path)
    print(f"[RDD2022] Saved {len(samples)} official Figshare samples -> {manifest_path}")
    return manifest_path


def build_codebrim_benchmark(
    seed: int = 2026,
    repo_id: str = "h4tem/codebrim",
    zip_filename: str = "CODEBRIM_classification_balanced_dataset.zip",
    train_ref_per_class: int = 50,
    max_workers: int = 20,
) -> Path:
    """Build deterministic CODEBRIM benchmark via HTTP Range streaming (no 12 GB download!).

    Uses:
      - cal:       100% of official CODEBRIM `val` split  (616 images)
      - test_id:   100% of official CODEBRIM `test` split (632 images)
      - train_ref: stratified sample from official `train` split (50/class x 6 = 300 images)
                   strictly for the lightweight supervised ConvNeXt baseline.
    """
    root = project_root()
    out_img_dir = root / "data" / "raw" / "codebrim"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "data" / "manifests" / "codebrim_manifest.csv"

    zip_url = hf_hub_url(repo_id, zip_filename, repo_type="dataset")
    rng = random.Random(seed)

    # Read ZIP directory + metadata XMLs via HTTP Range
    rf = _RemoteRangeFile(zip_url)
    with zipfile.ZipFile(rf) as zf:
        defects_xml = zf.read("classification_dataset_balanced/metadata/defects.xml").decode("utf-8", errors="replace")
        bg_xml = zf.read("classification_dataset_balanced/metadata/background.xml").decode("utf-8", errors="replace")

        # Parse multi-label annotations
        ann_map: dict[str, list[str]] = {}
        for xml_str in (defects_xml, bg_xml):
            xml_root = ET.fromstring(xml_str)
            for node in xml_root.findall("Defect"):
                fname = node.attrib["name"]
                present = []
                for tag in CODEBRIM_PRIORITY:
                    el = node.find(tag)
                    if el is not None and (el.text or "").strip() == "1":
                        present.append(tag)
                if not present:
                    present = ["Background"]
                ann_map[fname] = present

        # Enumerate official splits inside ZIP
        val_entries: list[str] = []
        test_entries: list[str] = []
        train_by_primary: dict[str, list[str]] = defaultdict(list)

        for name in zf.namelist():
            if name.startswith("__MACOSX") or name.endswith("/") or not name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            parts = name.split("/")
            if len(parts) < 4:
                continue
            split_folder = parts[1]  # train / val / test
            fname = parts[-1]
            codes = ann_map.get(fname, ["Background"] if parts[2] == "background" else ["Crack"])
            primary = next((c for c in CODEBRIM_PRIORITY if c in codes), "Background")

            if split_folder == "val":
                val_entries.append(name)
            elif split_folder == "test":
                test_entries.append(name)
            elif split_folder == "train":
                train_by_primary[primary].append(name)

        # Deterministically sample train_ref
        train_selected: list[str] = []
        for cls in CODEBRIM_PRIORITY:
            pool = sorted(train_by_primary[cls])
            rng.shuffle(pool)
            train_selected.extend(pool[:train_ref_per_class])

        # Build extraction plan with byte offsets so workers can fetch in parallel over HTTP Range
        plan: list[tuple[str, str, zipfile.ZipInfo]] = []
        for entry in sorted(val_entries):
            plan.append(("cal", entry, zf.getinfo(entry)))
        for entry in sorted(test_entries):
            plan.append(("test_id", entry, zf.getinfo(entry)))
        for entry in sorted(train_selected):
            plan.append(("train_ref", entry, zf.getinfo(entry)))

        final_url = rf.final_url

    print(
        f"[CODEBRIM] Plan: cal(official val)={len(val_entries)}, "
        f"test_id(official test)={len(test_entries)}, train_ref={len(train_selected)} "
        f"(total={len(plan)} images)"
    )

    # Extract each selected entry directly via its exact ZIP local-header byte range
    def _extract_entry(job: tuple[str, str, zipfile.ZipInfo]) -> InspectionSample:
        split_name, entry_name, zinfo = job
        fname = Path(entry_name).name
        local_rel = Path("data") / "raw" / "codebrim" / split_name / fname
        local_abs = root / local_rel
        local_abs.parent.mkdir(parents=True, exist_ok=True)

        if not local_abs.exists():
            # Fetch local file header + compressed payload with ZIP64 2^32 offset-wrap recovery & CRC32 check
            import zlib as _z

            hdr_pad = 1024
            fn_bytes = zinfo.filename.encode("utf-8")
            raw = None
            cur_url = final_url

            # macOS Archive Utility on >4GB archives can shift central-dir offsets by multiples of 2^32
            base_off = zinfo.header_offset
            candidate_offsets = [
                base_off + k * (2**32)
                for k in (0, -2, -1, 1, 2)
                if 0 <= base_off + k * (2**32) < rf.length
            ]

            for start in candidate_offsets:
                end = min(rf.length - 1, start + 30 + len(fn_bytes) + hdr_pad + zinfo.compress_size)
                for _attempt in range(3):
                    resp = _SESSION.get(
                        cur_url,
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=60,
                    )
                    if resp.status_code in (401, 403):
                        hresp = _SESSION.head(zip_url, allow_redirects=True, timeout=30)
                        hresp.raise_for_status()
                        cur_url = hresp.url
                        continue
                    resp.raise_for_status()
                    chunk = resp.content
                    if not chunk.startswith(b"PK\x03\x04"):
                        break  # wrong 2^32 wrap candidate; try next offset
                    fn_len = int.from_bytes(chunk[26:28], "little")
                    ex_len = int.from_bytes(chunk[28:30], "little")
                    if chunk[30 : 30 + fn_len] != fn_bytes:
                        break  # collided on another file header; try next offset
                    data_start = 30 + fn_len + ex_len
                    need_end = data_start + zinfo.compress_size
                    if len(chunk) < need_end:
                        extra_start = start + len(chunk)
                        extra_end = start + need_end - 1
                        r2 = _SESSION.get(cur_url, headers={"Range": f"bytes={extra_start}-{extra_end}"}, timeout=60)
                        r2.raise_for_status()
                        chunk = chunk + r2.content
                    comp_data = chunk[data_start:need_end]
                    if zinfo.compress_type == zipfile.ZIP_STORED:
                        cand = comp_data
                    elif zinfo.compress_type == zipfile.ZIP_DEFLATED:
                        cand = _z.decompress(comp_data, -_z.MAX_WBITS)
                    else:
                        raise ValueError(f"Unsupported ZIP compression type: {zinfo.compress_type}")
                    if (_z.crc32(cand) & 0xFFFFFFFF) != zinfo.CRC:
                        continue
                    raw = cand
                    break
                if raw is not None:
                    break
            if raw is None:
                raise RuntimeError(f"Failed to stream valid CRC entry {entry_name}")
            local_abs.write_bytes(raw)
        else:
            raw = local_abs.read_bytes()

        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
        codes = ann_map.get(fname, ["Background"])
        primary = next((c for c in CODEBRIM_PRIORITY if c in codes), "Background")
        # Exclude Background from multi-defect count if somehow co-tagged
        defect_codes = [c for c in codes if c != "Background"]
        letter = code_to_letter("codebrim", primary)
        return InspectionSample(
            sample_id=f"codebrim_{split_name}_{Path(fname).stem}",
            dataset="codebrim",
            region="Germany_Bridges",
            split=split_name,
            image_path=local_rel.as_posix(),
            label_code=primary,
            label_letter=letter,
            all_label_codes=codes,
            is_multi_defect=len(defect_codes) > 1,
            is_severe=bool(CODEBRIM_CLASSES[letter]["severe"]),
            sha256=_sha256_bytes(raw),
            width=w,
            height=h,
        )

    samples: list[InspectionSample] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_extract_entry, job) for job in plan]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Streaming CODEBRIM images", unit="img"):
            samples.append(fut.result())

    samples.sort(key=lambda s: (s.split, s.sample_id))
    save_manifest(samples, manifest_path)
    print(f"[CODEBRIM] Saved {len(samples)} samples -> {manifest_path}")
    return manifest_path
