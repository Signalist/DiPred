"""Acquire publisher-checked opaque PIV archives and inspect metadata without velocity values."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv("DIPRED_INDEPENDENT_CYLINDER_CACHE", "/tmp/dipred-independent-cylinder-v1"))
API = "https://entrepot.recherche.data.gouv.fr/api"
IDENTIFIER = "doi:10.57745/HPA87O"
VERSION = (1, 0)
CASES = ("0463", "0556", "0679", "0803", "1359")
METADATA = HERE / "publisher.json"
GRID = HERE / "poitiers_geometry.json"
MAX_MEMBER_BYTES = 1_015_000_000
BLOCK = 1 << 20


def sha_file(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    t = path.with_suffix(f".{os.getpid()}.part")
    t.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    t.replace(path)


def metadata():
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / "dataverse.json"
    if not path.exists():
        r = requests.get(f"{API}/datasets/:persistentId/", params={"persistentId": IDENTIFIER}, timeout=(12, 25))
        r.raise_for_status()
        path.write_bytes(r.content)
    record = json.loads(path.read_text())["data"]
    version = record["latestVersion"]
    assert record["persistentUrl"].endswith("10.57745/HPA87O")
    assert (version["versionNumber"], version["versionMinorNumber"]) == VERSION
    files = {}
    for f in version["files"]:
        q = f["dataFile"]
        key = Path(q["filename"]).stem.replace("reduced_velocity_", "")
        if key not in CASES and q["filename"] != "README.md":
            continue
        assert not f["restricted"] and q["checksum"]["type"] == "MD5"
        files[key] = dict(id=q["id"], name=q["filename"], md5=q["checksum"]["value"], bytes=q["filesize"])
    assert set(files) == {*CASES, "README"}
    proof = dict(doi=IDENTIFIER, version=list(VERSION), released=version["releaseTime"], license=version["license"],
                 metadata_sha256=sha_file(path), files=files, velocity_values_read=0,
                 upstream_model_membership="unknown")
    if METADATA.exists():
        assert json.loads(METADATA.read_text()) == proof
    else:
        write(METADATA, proof)
    return proof


def download_once(case, identity, attempt):
    out = CACHE / identity["name"]
    if out.exists() and out.stat().st_size == identity["bytes"] and sha_file(out, "md5") == identity["md5"]:
        print(case, "archive checksum verified", flush=True)
        return out
    # The publisher can wrap this original in a ZIP served from the catalogue host.
    # This keeps opaque velocity payloads separate from registration and scoring.
    zip_tmp = out.with_suffix(".download.zip")
    npz_tmp = out.with_suffix(".verified.part")
    if not zip_tmp.exists() or not valid_zip(zip_tmp, identity):
        with requests.get(f"{API}/access/datafiles/{identity['id']}", params={"transfer_attempt": attempt},
                          timeout=(15, 55), stream=True) as r:
            r.raise_for_status()
            if "application/zip" not in r.headers.get("content-type", ""):
                raise OSError("publisher archive route did not return a ZIP")
            tmp = zip_tmp.with_suffix(".part")
            length = 0
            next_report = 64*BLOCK
            with tmp.open("wb") as f:
                for data in r.iter_content(chunk_size=BLOCK):
                    if data:
                        f.write(data)
                        length += len(data)
                        if length > MAX_MEMBER_BYTES + 5*BLOCK:
                            raise OSError("unexpected publisher ZIP length")
                        if length >= next_report:
                            print(case, "received MiB", length // BLOCK, flush=True)
                            next_report += 64*BLOCK
            tmp.replace(zip_tmp)
    with ZipFile(zip_tmp) as z:
        file = z.getinfo(identity["name"])
        assert file.file_size == identity["bytes"] < MAX_MEMBER_BYTES
        checksum = hashlib.md5()
        with z.open(file) as src, npz_tmp.open("wb") as dest:
            for data in iter(lambda: src.read(BLOCK), b""):
                checksum.update(data)
                dest.write(data)
        assert checksum.hexdigest() == identity["md5"]
    npz_tmp.replace(out)
    zip_tmp.unlink()
    print(case, "downloaded as an opaque archive, matched publisher checksum", flush=True)
    return out


def download(case, identity):
    partial = (CACHE / identity["name"]).with_suffix(".download.part")
    for attempt in range(1, 4):
        if partial.exists():
            partial.replace(partial.with_suffix(f".{os.getpid()}.{attempt}.incomplete"))
        try:
            return download_once(case,identity,attempt)
        except (requests.RequestException, OSError, BadZipFile) as error:
            print(case, "transport attempt", attempt, type(error).__name__, flush=True)
            if attempt == 3:
                raise


def valid_zip(path, identity):
    try:
        with ZipFile(path) as z:
            return z.getinfo(identity["name"]).file_size == identity["bytes"]
    except (BadZipFile, OSError, ValueError, KeyError, RuntimeError):
        return False


def array_header(zipper, name):
    with zipper.open(f"{name}.npy") as member:
        _, minor = version = np.lib.format.read_magic(member)
        assert minor == 0 and version[0] in (1, 2, 3)
        read = np.lib.format.read_array_header_1_0 if version[0] == 1 else np.lib.format.read_array_header_2_0
        shape, layout, dtype = read(member)
        return dict(shape=list(shape), dtype=dtype.str, fortran=layout, encoding=zipper.getinfo(f"{name}.npy").compress_type)


def coordinates(path):
    with ZipFile(path) as z:
        headers = {k: array_header(z, k) for k in ("velocities", "mask")}
    with np.load(path, allow_pickle=False) as payload:
        x, y, t = (payload[k] for k in ("x", "y", "time"))
    assert all(v.ndim == 1 and np.isfinite(v).all() for v in (x, y, t))
    assert headers["velocities"]["shape"] == [len(t), len(y), len(x), 2]
    assert headers["mask"]["shape"] == [len(t), len(y), len(x)]
    interval = np.diff(t)
    assert np.all(interval > 0)
    return dict(headers=headers, first_time=float(t[0]), last_time=float(t[-1]),
                sample_interval_s=dict(min=float(interval.min()), median=float(np.median(interval)), max=float(interval.max())),
                x_mm=[float(x.min()), float(x.max())], y_mm=[float(y.min()), float(y.max())],
                axis_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in (("x", x), ("y", y), ("time", t))},
                source_equivalent_interval_at_equal_nu_s=float(np.median(interval)*(.03/.05)**2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--download", action="store_true")
    p.add_argument("--geometry", action="store_true")
    args = p.parse_args()
    manifest = metadata()
    if args.download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            tasks = [executor.submit(download, case, manifest["files"][case]) for case in args.cases]
            for task in tasks:
                task.result()
    if args.geometry:
        report = {}
        for c in args.cases:
            file = manifest["files"][c]
            path = CACHE / file["name"]
            assert sha_file(path, "md5") == file["md5"]
            report[c] = coordinates(path)
            print(c, report[c]["sample_interval_s"], report[c]["x_mm"], report[c]["y_mm"], flush=True)
        write(GRID, dict(cases=report, publisher=sha_file(METADATA), velocity_values_read=0))


if __name__ == "__main__":
    main()
