"""Read the baked five-link table a ``ReplayReference`` plays.

The table is an ``.npz`` written by ``.probe/bake755.py``: FK of a recorded
match through the competition URDF, reduced to the five links the 225D action
addresses. It is read here with the standard library rather than numpy so the
module can be exercised (and its layout asserted) on a box with no scientific
stack -- the same reason ``.probe/h5mini.py`` exists. Numpy is only needed at
the point the values become tensors, which is ``ReplayReference.__init__``.

Layout, and why each array is shaped the way it is:

* ``position`` (frames, 5, 3): world metres, ``INPUT_LINK_NAMES`` order. World
  and not root-relative, because the fold to root-relative depends on where the
  sandbag spawned, which the baker cannot know; ``ReplayReference`` folds it per
  episode instead.
* ``quaternion`` (frames, 5, 4): ``(w, x, y, z)``, same order. Present because
  the contract carries a 6D rotation per link: moving the rows without them
  tells the tracker to put its wrists where 755's were while holding the old
  orientation, i.e. two contradictory commands on one joint.
* ``fps`` (): frames per second of the recording. The control step is 20 ms and
  the replay is 50 fps, so one control step is one frame. Kept in the file
  rather than hardcoded because a 30 fps recording would silently play at 0.6x.
"""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

from holoboxing.evaluation.runtime.model_contract import INPUT_LINK_NAMES

# Taken from the contract rather than typed out again: the baker writes these
# five rows in this order, and a duplicated tuple is one rename away from a
# table whose wrists are its ankles. The contract module is stdlib-only, so
# this costs nothing on a box without torch.
LINKS = INPUT_LINK_NAMES


def _header(raw, name):
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{name} is not an .npy member")
    version = raw[6]
    if version == 1:
        length, start = struct.unpack("<H", raw[8:10])[0], 10
    elif version == 2:
        length, start = struct.unpack("<I", raw[8:12])[0], 12
    else:
        raise ValueError(f"{name} uses npy version {version}, not 1 or 2")
    text = raw[start:start + length].decode("latin-1")

    def field(key):
        # ``'descr': '<f8'`` -- the value sits between the quotes after the
        # key, and ``shape`` is the parenthesised tuple. Splitting the header
        # on commas does not work: ``(3000, 5, 3)`` contains two.
        at = text.index("'" + key + "'")
        tail = text[at + len(key) + 2:]
        if key == "shape":
            return tail[tail.index("(") + 1:tail.index(")")]
        tail = tail[tail.index("'") + 1:]
        return tail[:tail.index("'")]

    if field("fortran_order").strip() == "True":
        raise ValueError(f"{name} is Fortran-ordered")
    shape = tuple(int(v) for v in field("shape").replace(",", " ").split())
    return field("descr"), shape, raw[start + length:]


def load(path):
    """Return ``{"position", "quaternion", "fps"}`` and, if baked, ``"joint"``.

    Each array comes back as ``(shape, flat values)`` -- the pair, not a nested
    list and not an array. The caller reshapes; ``ReplayReference`` does it in
    ``_table_tensor``. Building the nested structure here would cost a Python
    loop over every element for no gain, and returning an array would need the
    numpy this module exists to avoid.

    ``joint`` is optional because it arrived later than the five-link table and
    a run may still want the old one: a table baked before it existed is a
    valid five-link table, not a corrupt one. What is *not* allowed is silence
    -- ``JointReplay`` refuses a table without the key by name, so "the joints
    did not arrive" reads as that, instead of as a body that would not crouch.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"replay table is missing: {path}")
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".npy"):
                continue
            descr, shape, payload = _header(
                archive.read(member), member
            )
            if descr not in ("<f8", "<f4"):
                raise ValueError(
                    f"{member} is {descr}; a replay table is float64"
                )
            count = 1
            for extent in shape:
                count *= extent
            code = "d" if descr == "<f8" else "f"
            width = 8 if descr == "<f8" else 4
            arrays[member[:-4]] = (
                shape,
                struct.unpack("<" + code * count, payload[:count * width]),
            )
    for name in ("position", "quaternion", "fps"):
        if name not in arrays:
            raise ValueError(f"replay table {path} has no {name!r} array")
    table = {
        "position": (arrays["position"][0], list(arrays["position"][1])),
        "quaternion": (arrays["quaternion"][0], list(arrays["quaternion"][1])),
        "fps": float(arrays["fps"][1][0]),
    }
    if "joint" in arrays:
        table["joint"] = (arrays["joint"][0], list(arrays["joint"][1]))
    return table

