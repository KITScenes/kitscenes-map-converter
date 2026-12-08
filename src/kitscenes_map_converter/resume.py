"""Resumable runs: per-scene results and finished splits cached under the output folder.

``<out>/.resume/<key>/`` (one folder per *key*, a hash of everything a scene's result depends on: the options
except the run's selection (``workers``, ``splits``, ``split_definition``, ``scenes``, ``include_*``), the dataset
root and release manifest, the split definition's name and id, and the versions and source code of this package and the kitscenes API, the lanelet2, numpy and
Python versions; ``key.json`` says what went in; and per scene its data fingerprint, :func:`scene_fingerprint`):

- ``scenes/<split>/<scene>.pkl``: the scene's summary and record (two pickles in one file: the summary is read
  without the record), written as each scene finishes; the split is written from these files, one scene at a
  time. Used only while the scene's data fingerprint is the one it was computed with. Removed when its split is
  written with every scene (kept while the split has failed scenes, so that a rerun only retries those;
  ``keep_cache`` keeps them all, ``drop_cache`` removes them in any case).
- ``splits/<split>.pkl``: a written split (its scenes, failed scenes, files, stats, the per-scene summaries the
  city GT and the manifest need, the run's ``labels_provenance``, the split's ``labels_id`` and the size and
  SHA-256 of every output file). A rerun
  does not redo the split only if it has the same scenes and ``labels_provenance`` (settings, code versions and the data
  fingerprints of every scene of the run) and every output file still has the recorded size and digest (another
  run, e.g. with other options writing the same file names, makes it redo the split).
- ``city/<City>.json``: a written city GT (its scenes, city map, the city map's fingerprint and
  ``labels_provenance``).

Every file is written to a temporary name and renamed, so a run killed at any point leaves only whole entries.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from kitscenes_map_converter.config import ExportConfig

RESUME_DIR = ".resume"
#: Options that only select what a run does, not what a scene's record holds.
_RUN_FIELDS = ("workers", "splits", "split_definition", "scenes", "include_map_change", "include_overlap")
#: The list of scenes that failed (``--skip-failed`` reads it), in the output folder.
FAILED_LIST = "failed_scenes.txt"


#: The files of a scene folder whose size and mtime_ns make its data fingerprint (missing ones are recorded as
#: None): what poses, frame times, calibration, image corrections, the HD map and the IMU (ego motion) read.
FINGERPRINT_FILES = ("timestamp.reference.txt", "poses.txt", "calibration/calib.json",
                     "calibration/image_corrections.json", "maps/map.osm", "maps/origin.json",
                     "gnss_ins/imu.parquet", "gnss_ins.zip", "index.parquet")


def file_stat(path: str) -> Optional[List[int]]:
    """``[size, mtime_ns]`` of *path*, None if it does not exist."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [int(st.st_size), int(st.st_mtime_ns)]


def scene_fingerprint(root: str, folder_split: str, scene_id: str) -> Dict[str, Optional[List[int]]]:
    """Size and mtime_ns of the scene's :data:`FINGERPRINT_FILES` (and of a scene archive ``<scene>.zip`` next
    to the folder): changes when the data a scene's labels and poses depend on is replaced in place."""
    folder = os.path.join(root, "data", folder_split, scene_id)
    out = {rel: file_stat(os.path.join(folder, rel)) for rel in FINGERPRINT_FILES}
    out["../<scene>.zip"] = file_stat(folder + ".zip")
    return out


def digest(obj) -> str:
    """A short hex digest (16 characters of SHA-256) of a JSON-able object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_digest(path: str) -> Optional[dict]:
    """``{"size", "sha256"}`` of a file (None if it does not exist)."""
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                h.update(block)
    except OSError:
        return None
    return {"size": int(size), "sha256": h.hexdigest()}


def afmn_infos_check(path: str, label_set: str) -> Optional[dict]:
    """What a split entry records of an AFMN infos file instead of its digest (a run with the other grouping
    rewrites the shared file, adding its label set): this label set's ``labels_id`` there and the samples' tokens."""
    from kitscenes_map_converter import pickling

    try:
        doc = pickling.load(path)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError):
        return None
    sets = (doc.get("metadata") or {}).get("label_sets") or {}
    in_id2map = all(label_set in v for v in doc.get("id2map", {}).values())
    return {"afmn_infos": label_set, "labels_id": sets.get(label_set) if in_id2map else None,
            "tokens": digest([s["token"] for s in doc.get("samples", [])])}


def outputs_unchanged(recorded: Dict[str, Optional[dict]]) -> bool:
    """Whether every recorded output still has its size and digest (the size first: cheap); an AFMN infos file
    still has the label set's ``labels_id`` and the same samples (:func:`afmn_infos_check`)."""
    plain = {p: w for p, w in recorded.items() if not (isinstance(w, dict) and "afmn_infos" in w)}
    for path, want in plain.items():
        if want is None or file_stat(path) is None or os.path.getsize(path) != want["size"]:
            return False
    if not all(file_digest(path) == want for path, want in plain.items()):
        return False
    return all(afmn_infos_check(p, w["afmn_infos"]) == w for p, w in recorded.items() if p not in plain)


def _source_sha(package_dir: Optional[str]) -> Optional[str]:
    if not package_dir or not os.path.isdir(package_dir):
        return None
    h = hashlib.sha256()
    for path in sorted(Path(package_dir).rglob("*.py")):
        h.update(str(path.relative_to(package_dir)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _versions() -> dict:
    import importlib.metadata as md

    import numpy as np

    import kitscenes
    import kitscenes_map_converter
    from kitscenes_map_converter.writers.infos import FORMAT_VERSION

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    return {"converter": kitscenes_map_converter.__version__,
            "converter_source": _source_sha(os.path.dirname(kitscenes_map_converter.__file__)),
            "format_version": FORMAT_VERSION,
            "kitscenes": getattr(kitscenes, "__version__", None) or version("kitscenes"),  # the source's
            "kitscenes_source": _source_sha(os.path.dirname(kitscenes.__file__)),
            "lanelet2": version("lanelet2"), "numpy": np.__version__,
            "python": f"{sys.version_info[0]}.{sys.version_info[1]}"}


def key_description(root: str, cfg: ExportConfig, dataset: dict) -> dict:
    """What the cache key hashes."""
    config = {k: v for k, v in cfg.to_dict().items() if k not in _RUN_FIELDS}
    return {"versions": _versions(), "dataset_root": os.path.abspath(root), "dataset": dataset, "config": config}


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


class ResumeStore:
    """The cache of one key under ``<out_dir>/.resume/``."""

    def __init__(self, out_dir: str, description: dict):
        self.description = description
        blob = json.dumps(description, sort_keys=True, default=str).encode()
        self.key = hashlib.sha256(blob).hexdigest()[:16]
        self.base = os.path.join(out_dir, RESUME_DIR)
        self.dir = os.path.join(self.base, self.key)

    # -- the folder ---------------------------------------------------------------------------------------------
    def open(self, fresh: bool = False) -> None:
        if fresh:
            self.clear()
        _atomic_write(os.path.join(self.dir, "key.json"),
                      json.dumps({"key": self.key, **self.description}, indent=1, sort_keys=True, default=str).encode())

    def other_keys(self) -> List[str]:
        if not os.path.isdir(self.base):
            return []
        return sorted(k for k in os.listdir(self.base) if k != self.key and os.path.isdir(os.path.join(self.base, k)))

    def clear(self) -> None:
        """Remove this key's entries (only the files this module writes)."""
        if not os.path.isdir(self.dir):
            return
        for sub, suffixes in (("scenes", (".pkl",)), ("splits", (".pkl",)), ("city", (".json",))):
            top = os.path.join(self.dir, sub)
            if not os.path.isdir(top):
                continue
            for dirpath, _, names in os.walk(top, topdown=False):
                for name in names:
                    if name.endswith(suffixes) or ".tmp" in name:
                        os.unlink(os.path.join(dirpath, name))
                _rmdir(dirpath)
        key = os.path.join(self.dir, "key.json")
        if os.path.isfile(key):
            os.unlink(key)
        _rmdir(self.dir)

    # -- scenes -------------------------------------------------------------------------------------------------
    def _scene_path(self, split: str, scene_id: str) -> str:
        return os.path.join(self.dir, "scenes", split, f"{scene_id}.pkl")

    def has_scene(self, split: str, scene_id: str) -> bool:
        return os.path.isfile(self._scene_path(split, scene_id))

    def save_scene(self, split: str, scene_id: str, record: dict, summary: dict) -> None:
        """Write the scene's *summary* and *record* (written to a temporary file, then renamed)."""
        path = self._scene_path(split, scene_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:  # protocol 4: loaded arrays own their data (5: views of a bytes object each)
            pickle.dump(summary, fh, protocol=4)
            pickle.dump(record, fh, protocol=4)
        os.replace(tmp, path)

    def _load(self, split: str, scene_id: str, record: bool, fingerprint=None) -> Optional[dict]:
        try:
            with open(self._scene_path(split, scene_id), "rb") as fh:
                obj = pickle.load(fh)
                if obj.get("scene_id") != scene_id or obj.get("output_split") != split or "frames" in obj:
                    return None  # another scene, or a record without its summary
                if fingerprint is not None and obj.get("fingerprint") != fingerprint:
                    return None  # computed from other data (replaced in place since)
                if record:
                    obj = pickle.load(fh)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError):
            return None
        return obj if obj.get("scene_id") == scene_id else None

    def load_summary(self, split: str, scene_id: str, fingerprint=None) -> Optional[dict]:
        """The cached summary (not the record), or None (missing, unreadable or of another *fingerprint*
        (:func:`scene_fingerprint`): the scene is computed again)."""
        return self._load(split, scene_id, record=False, fingerprint=fingerprint)

    def load_scene(self, split: str, scene_id: str, fingerprint=None) -> Optional[dict]:
        """The cached record, or None."""
        return self._load(split, scene_id, record=True, fingerprint=fingerprint)

    def scene_ids(self, split: str) -> List[str]:
        """The scenes with a cached result in *split* (also of scenes this run leaves out)."""
        folder = os.path.join(self.dir, "scenes", split)
        return sorted(n[:-4] for n in os.listdir(folder) if n.endswith(".pkl")) if os.path.isdir(folder) else []

    def drop_scenes(self, split: str, scene_ids: Iterable[str]) -> None:
        for sid in scene_ids:
            path = self._scene_path(split, sid)
            if os.path.isfile(path):
                os.unlink(path)
            folder = os.path.dirname(path)  # partial writes of a killed run
            for name in os.listdir(folder) if os.path.isdir(folder) else ():
                if name.startswith(f"{sid}.pkl.tmp"):
                    os.unlink(os.path.join(folder, name))
        _rmdir(os.path.join(self.dir, "scenes", split))
        _rmdir(os.path.join(self.dir, "scenes"))

    # -- splits -------------------------------------------------------------------------------------------------
    def _split_path(self, split: str) -> str:
        return os.path.join(self.dir, "splits", f"{split}.pkl")

    def save_split(self, split: str, entry: dict) -> None:
        _atomic_write(self._split_path(split), pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL))

    def finished_split(self, split: str, scene_ids: List[str], labels_provenance: str) -> Optional[dict]:
        """The entry of *split* if it was written with exactly *scene_ids* and *labels_provenance* and every output file
        still has the size and SHA-256 recorded for it (not overwritten by another run since)."""
        try:
            with open(self._split_path(split), "rb") as fh:
                entry = pickle.load(fh)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, ValueError):
            return None
        outputs = entry.get("outputs")
        if (entry.get("scenes") != list(scene_ids) or entry.get("labels_provenance") != labels_provenance
                or not isinstance(outputs, dict) or not outputs or not outputs_unchanged(outputs)):
            return None
        return entry

    # -- city GT ------------------------------------------------------------------------------------------------
    def _city_path(self, city: str) -> str:
        return os.path.join(self.dir, "city", f"{city}.json")

    def finished_city(self, city: str, desc: dict) -> Optional[str]:
        try:
            with open(self._city_path(city), encoding="utf-8") as fh:
                entry = json.load(fh)
        except (OSError, ValueError):
            return None
        path = entry.get("path", "")
        if entry.get("desc") != desc or not outputs_unchanged({path: entry.get("file")}):
            return None
        return path

    def save_city(self, city: str, desc: dict, path: str) -> None:
        _atomic_write(self._city_path(city), json.dumps({"desc": desc, "path": path, "file": file_digest(path)},
                                                        indent=1).encode())


def _rmdir(path: str) -> None:
    try:
        os.rmdir(path)
    except OSError:  # not empty or missing
        pass


# -- the list of failed scenes ----------------------------------------------------------------------------------
def read_scene_list(path: str) -> Dict[str, str]:
    """``{scene_id: comment}`` of a scene list: one id per line, ``#`` starts a comment (AFMN's
    ``known_crash_scenes.txt`` / ``crashed_scenes.txt`` format, and :data:`FAILED_LIST`)."""
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            sid, _, comment = line.partition("#")
            sid = sid.strip()
            if sid:
                out[sid] = comment.strip()
    return out


def write_failed_list(out_dir: str, entries: Dict[str, str]) -> Optional[str]:
    """Write :data:`FAILED_LIST` (``scene  # reason``); none left: remove it. Returns the path or None."""
    path = os.path.join(out_dir, FAILED_LIST)
    if not entries:
        if os.path.isfile(path):
            os.unlink(path)
        return None
    lines = ["# kitscenes-map-converter: scenes that failed (retried by the same command; --skip-failed leaves them "
             "out)\n"] + [f"{sid}  # {reason}\n".replace("\n", " ").rstrip() + "\n" for sid, reason in
                          sorted(entries.items())]
    _atomic_write(path, "".join(lines).encode())
    return path
