"""Which scenes go into which output split."""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

from kitscenes_map_converter.config import TEST_SPLITS, ExportConfig


@dataclasses.dataclass
class ScenePlan:
    """The scenes to export per output split, and what was left out (with the reason)."""

    splits: Dict[str, List[Tuple[str, str]]]  # output split -> [(scene_id, split folder)], ordered
    skipped_splits: Dict[str, str]  # split -> reason
    notes: List[str]
    label_free: Tuple[str, ...] = ()  # output splits without maps: test infos (no GT, has_labels False)
    split_definition: Optional[Dict[str, str]] = None  # {"name", "id"} of the split definition

    def scene_ids(self) -> List[str]:
        return [sid for scenes in self.splits.values() for sid, _ in scenes]


def plan_scenes(ds, cfg: ExportConfig) -> ScenePlan:
    """Scenes of *ds* (a ``kitscenes.Dataset`` opened without a split definition) per output split.

    With another split definition than the default (``cfg.split_definition``) see :func:`plan_definition`.
    A split's scenes are the scenes in its folder (the API's rule); the scene
    table (:func:`kitscenes.splits.scene_table`) says how many the release
    has, which the notes compare with the copy on disk. The splits without maps
    of :data:`config.TEST_SPLITS` (``test``, ``map_change_test``) are planned as
    label-free test infos (``ScenePlan.label_free``).

    Raises:
        ValueError: An unknown split, ``test-e2e`` (no map split), a ``--scenes`` id that is not a scene of
            the requested splits on disk (ids are matched exactly, not as prefixes), or a requested split
            without any scene.
    """
    from kitscenes.splits import default_split, known_split, scene_table

    if not cfg.default_split_definition:
        return plan_definition(ds, cfg)
    default = default_split()
    table = scene_table()
    requested = list(dict.fromkeys(cfg.splits))
    if cfg.include_overlap and "overlap_train_val" not in requested:
        requested.append("overlap_train_val")
    on_disk = set(ds.splits)
    out: Dict[str, List[Tuple[str, str]]] = {}
    skipped: Dict[str, str] = {}
    notes: List[str] = []
    label_free: List[str] = []
    for name in requested:
        info = known_split(name)
        if info is None:
            raise ValueError(f"unknown split {name!r}")
        name = info.name
        if not info.has_maps and name not in TEST_SPLITS:
            raise ValueError(f"split {name} is not a map split (its poses are relative to the first pose and it "
                             "ships no maps): no map labels and no test infos; see kitscenes-e2e")
        if not info.has_maps:
            label_free.append(name)
        sources = [name]
        if cfg.include_map_change and info.family == "default":
            sources.append("map_change_" + name)
        scenes: List[Tuple[str, str]] = []
        for source in sources:
            in_table = sorted(sid for sid, row in table.items() if row.split == source)
            if source not in on_disk:
                notes.append(f"{source}: no scenes on disk (the release has {len(in_table)})")
                continue
            ids = sorted(scene.id for scene in ds.filter(splits=source))
            missing = len(set(in_table) - set(ids))
            unlisted = len(set(ids) - set(in_table))
            notes.append(f"{source}: {len(ids)} scenes on disk, {len(in_table)} in the scene table"
                         + (f", {missing} of them not on disk" if missing else "")
                         + (f"; {unlisted} on disk not in the table" if unlisted else "")
                         + ("; no maps: test infos without labels" if not info.has_maps else ""))
            scenes += [(sid, source) for sid in ids if cfg.scenes is None or sid in cfg.scenes]
        if not cfg.include_map_change and info.family == "default":
            twin = "map_change_" + name
            if twin in on_disk:
                notes.append(f"{twin}: excluded (the map differs from the road on purpose; include_map_change=True "
                             "adds it)")
        out[name] = scenes
    if not cfg.include_overlap and "overlap_train_val" in on_disk and "overlap_train_val" not in out:
        notes.append("overlap_train_val: excluded (between train and val; include_overlap=True exports it as its "
                     "own split)")
    if cfg.scenes is not None:
        planned = {sid for scenes in out.values() for sid, _ in scenes}
        unknown = [sid for sid in dict.fromkeys(cfg.scenes) if sid not in planned]
        if unknown:
            where = {}
            for source in sorted(on_disk):
                for scene in ds.filter(splits=source):
                    where.setdefault(scene.id, source)
            raise ValueError("--scenes: " + "; ".join(_unknown_scene(sid, where, table) for sid in unknown)
                             + f" (requested splits: {', '.join(out)})")
    empty = [name for name, scenes in out.items() if not scenes]
    if empty:
        why = "none of the --scenes" if cfg.scenes is not None else "no scenes on disk"
        raise ValueError(f"split(s) {', '.join(empty)}: {why}; nothing to convert there (leave them out of "
                         "--splits)")
    return ScenePlan(out, skipped, notes, tuple(label_free), {"name": default.name, "id": default.id})


def plan_definition(ds, cfg: ExportConfig) -> ScenePlan:
    """Scenes of *ds* per output split of the split definition ``cfg.split_definition``.

    A split's scenes are the definition's that are on disk, in its order, each with its release folder. Its
    release folders' conventions decide: a labelled split gets labels, a label-free one test infos, and the
    test-e2e scenes (poses relative to the first pose) are refused, as for the default.

    Raises:
        ValueError: A split the definition does not have, a test-e2e split, a ``--scenes`` id that is not a
            scene of the requested splits on disk, or a requested split without any scene on disk.
    """
    from kitscenes.splits import SPLITS, SplitDefinition, scene_table

    definition = SplitDefinition.load(cfg.split_definition)
    requested = list(dict.fromkeys(cfg.splits))
    unknown = [s for s in requested if s not in definition.splits]
    if unknown:
        raise ValueError(f"split(s) {', '.join(unknown)} are not in the split definition {definition.name} "
                         f"(its splits: {', '.join(definition.splits)})")
    folder_of = {sid: ds.split_of(sid) for sid in ds.scene_ids}
    out: Dict[str, List[Tuple[str, str]]] = {}
    notes: List[str] = [f"split definition {definition.name} (id {definition.id})"]
    label_free: List[str] = []
    table = scene_table()
    for name in requested:
        listed = definition.scene_ids(name)
        folders = sorted({table[sid].split for sid in listed}, key=list(SPLITS).index)  # the release folders
        info = SPLITS[folders[0]]  # all of a split's scenes share has_labels and pose_frame
        if info.pose_frame == "first_pose":
            raise ValueError(f"split {name} of {definition.name} holds test-e2e scenes (poses relative to the first "
                             "pose, no maps): no map labels and no test infos; see kitscenes-e2e")
        if not info.has_maps:
            label_free.append(name)
        here = [sid for sid in listed if sid in folder_of]
        notes.append(f"{name}: {len(here)} scenes on disk, {len(listed)} in the definition (from "
                     f"{', '.join(folders)})" + (f", {len(listed) - len(here)} of them not on disk"
                                                 if len(here) < len(listed) else "")
                     + ("; no maps: test infos without labels" if not info.has_maps else ""))
        out[name] = [(sid, folder_of[sid]) for sid in here if cfg.scenes is None or sid in cfg.scenes]
    if cfg.scenes is not None:
        planned = {sid for scenes in out.values() for sid, _ in scenes}
        unknown = [sid for sid in dict.fromkeys(cfg.scenes) if sid not in planned]
        if unknown:
            def why(sid: str) -> str:
                if sid in folder_of and sid in definition:
                    return f"{sid} is a scene of {definition.split_of(sid)}, not of the requested splits"
                if sid in folder_of:
                    return f"{sid} is not in the split definition {definition.name}"
                return _unknown_scene(sid, {}, scene_table())

            raise ValueError("--scenes: " + "; ".join(why(sid) for sid in unknown)
                             + f" (requested splits: {', '.join(out)})")
    empty = [name for name, scenes in out.items() if not scenes]
    if empty:
        why = "none of the --scenes" if cfg.scenes is not None else "no scenes on disk"
        raise ValueError(f"split(s) {', '.join(empty)}: {why}; nothing to convert there (leave them out of "
                         "--splits)")
    return ScenePlan(out, {}, notes, tuple(label_free), {"name": definition.name, "id": definition.id})


def _unknown_scene(sid: str, on_disk: Dict[str, str], table) -> str:
    if sid in on_disk:
        return f"{sid} is a scene of {on_disk[sid]}, not of the requested splits"
    if sid in table:
        return f"{sid} ({table[sid].split}) is not in this copy"
    near = sorted(k for k in on_disk if k.startswith(sid))
    return f"{sid} is not a scene id" + (f" (ids are matched exactly; did you mean {', '.join(near[:3])}?)"
                                         if near else "")


def check_scene_ids(ds, ids, what: str) -> None:
    """ValueError if any of *ids* is neither a scene of the release (the scene table) nor on disk."""
    from kitscenes.splits import scene_table

    table = scene_table()
    on_disk = {}
    for source in sorted(ds.splits):
        for scene in ds.filter(splits=source):
            on_disk.setdefault(scene.id, source)
    unknown = [sid for sid in dict.fromkeys(ids) if sid not in table and sid not in on_disk]
    if unknown:
        raise ValueError(f"{what}: " + "; ".join(_unknown_scene(sid, on_disk, table) for sid in unknown))
