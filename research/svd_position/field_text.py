"""Store the evaluated flow fields as indexed, plain decimal JSON."""
import json

import numpy as np

LIMIT = 100_000


def _json_rows(array):
    rows = array if array.ndim == 2 else array[None]
    values = ((("true" if value else "false" for value in row) if array.dtype.kind == "b"
               else map(str, row)) for row in rows)
    return ["[" + ",".join(row) + "]" for row in values]


def _write_plane(root, prefix, plane):
    rows = _json_rows(plane)
    if plane.ndim == 1:
        chunks = [(0, len(plane), rows[0] + "\n")]
    else:
        chunks = []
        start, size = 0, 3  # Opening bracket, closing bracket and newline.
        for row_index, row in enumerate(rows):
            cost = len(row) + int(row_index > start)
            if size + cost > LIMIT and row_index > start:
                chunks.append((start, row_index, "[" + ",".join(rows[start:row_index]) + "]\n"))
                start, size, cost = row_index, 3, len(row)
            size += cost
        chunks.append((start, len(plane), "[" + ",".join(rows[start:]) + "]\n"))
    index = []
    for start, stop, content in chunks:
        if len(content) > LIMIT:
            raise ValueError(f"JSON row exceeds {LIMIT} bytes: {prefix}")
        path = prefix + (f"/rows_{start:04d}.json" if len(chunks) > 1 else ".json")
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        index.append([path, start, stop])
    return index


def write_fields(root, shared, correctors, configs):
    leads = [int(lead) for lead in shared["lead"]]
    index = {}

    def record(name, prefix, array):
        planes = (array if array.ndim == 3 else [array])
        labels = [f"lead_{lead:02d}" for lead in leads] if array.ndim == 3 else ["grid"]
        index[name] = {"dtype": str(array.dtype), "shape": list(array.shape),
                       "planes": {label: _write_plane(root, f"{prefix}/{label}", plane)
                                  for label, plane in zip(labels, planes)}}

    for name, array in shared.items():
        record(name, f"fields/shared/{name}", array)
    for row in configs:
        slot = row["array_index"]
        if slot not in ("", None):
            prefix = f"fields/{row['position']}/lambda_{row['lambda']}/{row['config_id']}/corrector_v"
            record(row["config_id"], prefix, correctors[int(slot)])
    return index


def read_field(root, spec, lead=None):
    """Read a complete field or one prediction lead from the manifest index."""
    shape, dtype = spec["shape"], spec["dtype"]
    planes = spec["planes"]
    if lead is not None:
        planes = {f"lead_{lead:02d}": planes[f"lead_{lead:02d}"]}
    plane_shape = shape[-2:] if len(shape) == 3 else shape
    arrays = []
    for chunks in planes.values():
        cursor = 0
        rows = []
        for path, start, stop in chunks:
            if start != cursor or stop <= start:
                raise ValueError(f"Incorrect row bounds: {path}")
            chunk = np.asarray(json.loads((root/path).read_text(encoding="utf-8")), dtype=dtype)
            if chunk.shape != (stop-start, *plane_shape[1:]):
                raise ValueError(f"Incorrect chunk shape: {path}")
            rows.append(chunk)
            cursor = stop
        if cursor != plane_shape[0]:
            raise ValueError("Missing rows")
        arrays.append(np.concatenate(rows))
    return np.stack(arrays) if len(shape) == 3 and lead is None else arrays[0]
