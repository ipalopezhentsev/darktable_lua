"""Remove auto_retouch's own retouch instances from darktable XMP sidecars.

auto_retouch applies its healing as retouch module INSTANCES labelled with a
`multi_name` — "film dust" (AutoRetouch / Apply From Folder) and "sensor dust"
(AutoRetouch_SensorDust), localized by the Lua side, which passes the labels in.
This module takes those instances out again: the AutoRetouch_Remove action.

What a clean removal has to do (darktable's XMP layout):
  * history: drop every retouch entry carrying one of the labels, renumber the
    rest 0..n-1 in their order and move history_end down by the removed entries
    below it (as auto_negadoctor's Remove does);
  * masks_history: its rows (the drawn forms) are SNAPSHOTS keyed by the history
    step they belong to (`mask_num` = that step's `num`; each step's snapshot
    lists every form alive at that point). A row of a removed step goes with it,
    the others take their step's NEW number — a row whose number names no step
    is dropped by darktable when it loads the history, so a surviving retouch
    would silently stop healing — and our instances' forms (their brushes +
    their group) are taken out of every snapshot, also out of rows whose number
    names no step at all (left behind by an older rewrite that renumbered
    history without its masks);
  * iop_order_list: the `retouch,<priority>` pair our apply added for an extra
    instance goes too (never priority 0, the module's base instance).

Which forms are ours: the form ids in the removed entries' retouch params, their
blend group (blendop `mask_id`) and that group's members — minus anything a
surviving entry still references (its retouch forms, its blend group and the
group's members), so a hand-made instance is never touched.

CLI (run by auto_retouch.lua):
    remove_retouch.py <manifest> [--backup-dir DIR]
manifest lines: `LABEL|<label>` (one per label) and `<key>|<xmp path>`.
stdout, one line per sidecar:
    REMOVED|<key>|entries=<n>|forms=<n>|by_label=<n,n,...>   (instances per label,
                                                             in manifest order)
    NONE|<key>
    ERR|<key>|<message>
A changed XMP is rewritten in place (atomically, after a copy into --backup-dir)
with a new change_timestamp + history_current_hash, so darktable reloads it on
`image:apply_sidecar()`.
"""

import os
import re
import secrets
import shutil
import struct
import sys
import time

import import_retouch as ir

_LI_RE = re.compile(r"(\s*)(<rdf:li\b.*?/>)", re.DOTALL)
_NUM_RE = re.compile(r'darktable:num="\d+"')
_MASK_NUM_RE = re.compile(r'darktable:mask_num="\d+"')

_MASK_GROUP = 4            # dt_masks_type_t DT_MASKS_GROUP
_GROUP_MEMBER_STRIDE = 16  # formid, parentid, state, opacity
_BLEND_MASK_ID_OFFSET = 24  # dt_develop_blend_params_t.mask_id (blendop v14)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _section(xmp_text, tag):
    """(start, end) of the inner text of <darktable:TAG>…</darktable:TAG>, or None."""
    m = re.search(rf"<darktable:{tag}>(.*?)</darktable:{tag}>", xmp_text, re.DOTALL)
    return (m.start(1), m.end(1)) if m else None


def _items(body):
    """[(match, attrs)] of the <rdf:li/> items in a section body."""
    return [(m, ir._attrs(m.group(2))) for m in _LI_RE.finditer(body)]


def _int(value, default=-1):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _retouch_forms(attrs):
    """Form ids a retouch history entry's params reference."""
    try:
        blob = ir._dt_decode_blob(attrs.get("params", ""))
    except Exception:   # noqa: BLE001 - an unreadable blob references nothing we know
        return set()
    return {fid for fid, _algo in ir._parse_retouch_params(blob)}


def _blend_group(attrs):
    """The mask group id an entry's blend params point at (0 = none)."""
    try:
        blob = ir._dt_decode_blob(attrs.get("blendop_params", ""))
    except Exception:   # noqa: BLE001
        return 0
    if len(blob) < _BLEND_MASK_ID_OFFSET + 4:
        return 0
    return struct.unpack_from("<i", blob, _BLEND_MASK_ID_OFFSET)[0]


def _group_members(mask_rows, groups):
    """Every form reachable from `groups` through the group rows (any snapshot)."""
    members = {}
    for _m, a in mask_rows:
        if _int(a.get("mask_type"), 0) & _MASK_GROUP:
            try:
                pts = ir._dt_decode_blob(a.get("mask_points", ""))
            except Exception:   # noqa: BLE001
                continue
            ids = members.setdefault(_int(a.get("mask_id")), set())
            for off in range(0, len(pts) - _GROUP_MEMBER_STRIDE + 1, _GROUP_MEMBER_STRIDE):
                ids.add(struct.unpack_from("<i", pts, off)[0])
    out, todo = set(), [g for g in groups if g]
    while todo:
        g = todo.pop()
        for f in members.get(g, ()):
            if f not in out:
                out.add(f)
                todo.append(f)     # nested groups
    return out


def _rebuild(body, items, edit):
    """Rewrite a section body: edit(match, attrs) -> new li text, or None to drop
    the item (with the whitespace before it). An emptied <rdf:Seq> becomes
    darktable's self-closing <rdf:Seq/>."""
    parts, pos = [], 0
    for m, a in items:
        parts.append(body[pos:m.start()])
        new = edit(m, a)
        if new is not None:
            parts.append(m.group(1) + new)
        pos = m.end()
    parts.append(body[pos:])
    out = "".join(parts)
    if "<rdf:li" not in out:
        out = re.sub(r"<rdf:Seq>\s*</rdf:Seq>", "<rdf:Seq/>", out)
    return out


def _drop_iop_instances(xmp_text, operation, priorities):
    """Take `operation,<p>` out of darktable:iop_order_list for each p."""
    m = re.search(r'darktable:iop_order_list="([^"]*)"', xmp_text)
    if not m or not priorities:
        return xmp_text
    toks = m.group(1).split(",")
    if len(toks) % 2:
        return xmp_text                   # not a list of pairs: leave it alone
    pairs = list(zip(toks[0::2], toks[1::2]))
    keep = [(o, p) for o, p in pairs if not (o == operation and _int(p) in priorities)]
    if len(keep) == len(pairs):
        return xmp_text
    new = ",".join(f"{o},{p}" for o, p in keep)
    return xmp_text[:m.start(1)] + new + xmp_text[m.end(1):]


# ---------------------------------------------------------------------------
# The removal
# ---------------------------------------------------------------------------

def remove_instances(xmp_text, labels):
    """Remove the retouch instances labelled with any of `labels`.

    Returns (new_text, info); new_text is None when the XMP has no such entry.
    info: entries (history entries removed), forms (mask rows removed),
    by_label ({label: instances removed}).
    """
    labels = list(labels)
    hist = _section(xmp_text, "history")
    if hist is None:
        return None, {"entries": 0, "forms": 0, "by_label": {}}
    h_body = xmp_text[hist[0]:hist[1]]
    h_items = _items(h_body)
    entries = [(m, a) for m, a in h_items if "operation" in a]
    gone = [(m, a) for m, a in entries
            if a.get("operation") == "retouch" and a.get("multi_name") in labels]
    if not gone:
        return None, {"entries": 0, "forms": 0, "by_label": {}}
    gone_at = {m.start() for m, _a in gone}
    kept = [(m, a) for m, a in entries if m.start() not in gone_at]

    masks = _section(xmp_text, "masks_history")
    m_body = xmp_text[masks[0]:masks[1]] if masks else ""
    m_items = _items(m_body)
    rows = [(m, a) for m, a in m_items if "mask_id" in a]

    # our forms = the removed entries' forms + their groups (+ members), minus
    # anything a surviving entry still references
    ours_groups = {_blend_group(a) for _m, a in gone} - {0}
    ours = set().union(*(_retouch_forms(a) for _m, a in gone)) | ours_groups
    ours |= _group_members(rows, ours_groups)
    keep_groups = {_blend_group(a) for _m, a in kept} - {0}
    keep = set().union(set(), *(_retouch_forms(a) for _m, a in kept
                                if a.get("operation") == "retouch")) | keep_groups
    keep |= _group_members(rows, keep_groups)
    ours -= keep

    # renumber the surviving history in its order; history_end follows
    removed_nums = {_int(a.get("num")) for _m, a in gone}
    survivors = sorted(kept, key=lambda ma: _int(ma[1].get("num")))
    new_num_of = {_int(a.get("num")): i for i, (_m, a) in enumerate(survivors)}
    m_end = re.search(r'darktable:history_end="(\d+)"', xmp_text)
    old_end = int(m_end.group(1)) if m_end else len(entries)
    new_end = max(old_end - sum(1 for n in removed_nums if n < old_end), 0)

    def edit_entry(m, a):
        if m.start() in gone_at:
            return None
        if "operation" not in a:
            return m.group(2)
        return _NUM_RE.sub(f'darktable:num="{new_num_of[_int(a.get("num"))]}"',
                           m.group(2), count=1)

    dropped_rows = 0

    def edit_row(m, a):
        nonlocal dropped_rows
        if "mask_id" not in a:
            return m.group(2)
        num = _int(a.get("mask_num"))
        if num in removed_nums or _int(a.get("mask_id")) in ours:
            dropped_rows += 1
            return None
        if num in new_num_of:
            return _MASK_NUM_RE.sub(f'darktable:mask_num="{new_num_of[num]}"',
                                    m.group(2), count=1)
        return m.group(2)           # names no step: not ours to renumber

    new_h = _rebuild(h_body, h_items, edit_entry)
    new_m = _rebuild(m_body, m_items, edit_row) if masks else ""

    # splice back-to-front so the earlier offsets stay valid
    out = xmp_text
    spans = [(hist, new_h)] + ([(masks, new_m)] if masks else [])
    for (s, e), text in sorted(spans, key=lambda x: -x[0][0]):
        out = out[:s] + text + out[e:]
    if m_end:
        out = re.sub(r'darktable:history_end="\d+"', f'darktable:history_end="{new_end}"',
                     out, count=1)

    prios_gone = {_int(a.get("multi_priority"), 0) for _m, a in gone}
    prios_kept = {_int(a.get("multi_priority"), 0) for _m, a in kept
                  if a.get("operation") == "retouch"}
    out = _drop_iop_instances(out, "retouch", prios_gone - prios_kept - {0})

    by_label = {}
    for label in labels:
        by_label[label] = len({a.get("multi_priority") for _m, a in gone
                               if a.get("multi_name") == label})
    return out, {"entries": len(gone), "forms": dropped_rows, "by_label": by_label}


def stamp(xmp_text):
    """New change_timestamp + history_current_hash, as the Lua finalize does —
    darktable then reloads the sidecar on apply_sidecar()."""
    ts = (int(time.time()) + 62135596800) * 1000000   # µs since 0001-01-01
    out = re.sub(r'darktable:change_timestamp="-?\d+"',
                 f'darktable:change_timestamp="{ts}"', xmp_text, count=1)
    return re.sub(r'darktable:history_current_hash="[0-9a-fA-F]+"',
                  f'darktable:history_current_hash="{secrets.token_hex(16)}"', out, count=1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def read_manifest(path):
    """→ (labels, [(key, xmp_path)])"""
    labels, frames = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if "|" not in line:
                continue
            key, val = line.split("|", 1)
            if key == "LABEL":
                labels.append(val)
            else:
                frames.append((key, val))
    return labels, frames


def process(labels, frames, backup_dir=None, out=sys.stdout):
    for key, xmp_path in frames:
        try:
            with open(xmp_path, "r", encoding="utf-8", newline="") as f:
                text = f.read()
            new, info = remove_instances(text, labels)
            if new is None:
                print(f"NONE|{key}", file=out, flush=True)
                continue
            if backup_dir:
                os.makedirs(backup_dir, exist_ok=True)
                shutil.copy2(xmp_path, os.path.join(
                    backup_dir, f"{key}_{os.path.basename(xmp_path)}"))
            tmp = xmp_path + ".autoretouch_tmp"
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(stamp(new))
            os.replace(tmp, xmp_path)
            counts = ",".join(str(info["by_label"].get(lb, 0)) for lb in labels)
            print(f"REMOVED|{key}|entries={info['entries']}|forms={info['forms']}"
                  f"|by_label={counts}", file=out, flush=True)
        except Exception as e:   # noqa: BLE001 - report per frame, keep going
            msg = str(e).replace("\n", " ").replace("|", "/")
            print(f"ERR|{key}|{type(e).__name__}: {msg}", file=out, flush=True)


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    backup_dir = None
    if "--backup-dir" in argv:
        i = argv.index("--backup-dir")
        backup_dir = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    labels, frames = read_manifest(argv[0])
    if not labels:
        print("ERR|-|manifest names no LABEL", flush=True)
        return 1
    process(labels, frames, backup_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
