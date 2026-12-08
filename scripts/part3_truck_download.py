"""Download only Truck members from the public Graphdeco dataset archive."""

from concurrent.futures import ThreadPoolExecutor
import io
import hashlib
import json
from pathlib import Path
import struct
import zipfile

from download_omega416_ranges import fetch


URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
BYTES = 682628995
CHUNK = 16 << 20
ASSETS = Path(__file__).resolve().parents[1] / "runs/deps/part3_extra"


def main():
    chunks = ASSETS / "truck-ranges"
    chunks.mkdir(exist_ok=True)
    end = fetch(URL, BYTES - 65536, BYTES - 1, BYTES, chunks).read_bytes()
    index = end.rfind(b"PK\x05\x06")
    assert index >= 0
    closing = struct.unpack_from("<4s4H2LH", end, index)
    central_size, central_start, comment = closing[-3:]
    assert closing[1] == closing[2] == comment == 0
    central = fetch(URL, central_start, central_start + central_size - 1, BYTES, chunks)
    closing = end[index:index + 22]
    # A virtual archive consisting of just its directory still exposes the table.
    record = zipfile.ZipFile(io.BytesIO(central.read_bytes() + closing))
    entries = sorted(record.infolist(), key=lambda item: item.header_offset)
    for info in entries:
        info.header_offset += central_start
    selected = []
    for info in entries:
        name = Path(info.filename)
        is_image = name.parts[:3] == ("tandt", "truck", "images") and name.suffix.lower() in {".jpg", ".png"}
        is_camera = name.as_posix() in {"tandt/truck/sparse/0/images.bin", "tandt/truck/sparse/0/cameras.bin"}
        if is_image or is_camera:
            selected.append(info)
    assert len(selected) == 253
    start = selected[0].header_offset
    stop = next(info.header_offset for info in entries if info.header_offset > selected[-1].header_offset)
    out = ASSETS / "truck.partial"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda offset: fetch(URL, offset, min(offset + CHUNK, stop) - 1,
                                                  BYTES, chunks), range(start, stop, CHUNK)))
    raw = ASSETS / "truck-members.raw"
    with raw.open("wb") as stream:
        for part in parts:
            stream.write(part.read_bytes())
    with raw.open("rb") as stream:
        for member in selected:
            # ZipExtFile verifies CRC from the original archive directory on EOF.
            member.header_offset -= start
            relative = Path(member.filename).relative_to("tandt/truck")
            member_path = out / relative
            member_path.parent.mkdir(exist_ok=True, parents=True)
            raw_record = zipfile.ZipFile(io.BytesIO(central.read_bytes() + closing))
            raw_record.fp = stream
            raw_record._fpclose = lambda _: None
            # The recorded central-directory location is relative to the original file.
            member._end_offset = stop - start
            with raw_record.open(member) as handle:
                member_path.write_bytes(handle.read())
            raw_record.close()
    with raw.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"url": URL, "original_archive_bytes": BYTES, "members": len(selected),
              "range_start": start, "range_end_inclusive": stop - 1, "range_sha256": sha256,
              "zip_crc_verified": True}
    (ASSETS / "truck_source.json").write_text(json.dumps(report, indent=2) + "\n")
    out.rename(ASSETS / "truck")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
