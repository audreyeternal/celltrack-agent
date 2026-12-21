#!/usr/bin/env python
"""Unpack a zip archive over 4 GB that was written without the zip64 extension (macOS Archive Utility does this).

    unzip_wrapped.py <archive.zip> <out dir>

In such an archive the position of every entry is stored in 32 bits, so positions past 4 GB come out reduced by a
multiple of 2**32, and `unzip` refuses the file ("extra bytes at beginning", "overlapped components"). The entries are
listed in the order they were written, so the true position is found by adding 2**32 each time the stored position
falls. Every position is checked against the entry header found there (signature and file name) before anything is
written, and zipfile checks the CRC of every file it unpacks. A normal archive passes through unchanged.
Prints the number of files and bytes written.
"""
import os
import struct
import sys
import zipfile

WRAP = 2 ** 32


def main(archive, out):
    with zipfile.ZipFile(archive) as z, open(archive, "rb") as raw:
        infos = z.infolist()
        base, before = 0, -1
        for info in infos:
            stored = info.header_offset % WRAP
            if stored < before:
                base += WRAP
            before = stored
            info.header_offset = base + stored
        for info, following in zip(infos, infos[1:] + [None]):
            raw.seek(info.header_offset)
            head = raw.read(30)
            if head[:4] != b"PK\x03\x04":
                sys.exit(f"{archive}: no entry header at {info.header_offset} for {info.filename}")
            name = raw.read(struct.unpack("<H", head[26:28])[0])
            if name != info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437"):
                sys.exit(f"{archive}: entry at {info.header_offset} is {name!r}, expected {info.filename!r}")
            if hasattr(info, "_end_offset"):  # newer Pythons refuse entries that seem to overlap
                info._end_offset = following.header_offset if following else z.start_dir
        files = size = 0
        for info in infos:
            z.extract(info, out)
            if not info.is_dir():
                files += 1
                size += info.file_size
    print(f"{os.path.basename(archive)}: {files} files, {size} bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
