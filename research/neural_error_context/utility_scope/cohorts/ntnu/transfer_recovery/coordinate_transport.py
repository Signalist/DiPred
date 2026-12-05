"""Read-through cache for the exact registered X/Y/T ZIP header and compressed payload ranges."""
import hashlib
import struct
import zlib
from pathlib import Path

from velocity_sources import RAW


def folder(record):
    return RAW.parent / 'ntnu_coordinates' / Path(record['file']).stem


def offset(member, header):
    sig, _, _, method, *rest = struct.unpack('<4s5H3I2H', header)
    if sig != b'PK\x03\x04' or method != member['method']:
        raise ValueError('Coordinate ZIP local header disagrees with registration')
    return member['header'] + 30 + rest[-2] + rest[-1]


def pair(record, key):
    directory = folder(record)
    header = (directory / (key + '.header')).read_bytes()
    data = (directory / (key + '.compressed')).read_bytes()
    member = record['members'][key]
    start = offset(member, header)
    if len(data) != member['compressed'] or member['method'] not in (0, 8):
        raise ValueError('Coordinate compressed member disagrees with registration')
    unpacked = zlib.decompress(data, -15) if member['method'] == 8 else data
    if (len(unpacked) != member['size'] or zlib.crc32(unpacked) != member['crc32']
            or hashlib.sha256(unpacked).hexdigest() != record['coordinates_sha'][key]):
        raise ValueError(f"Unexpected original bytes for {record['file']} {key}")
    return ((member['header'], header), (start, data))


def present(record):
    try:
        for key in 'XYT':
            pair(record, key)
    except FileNotFoundError:
        return False
    return True


def stage_axes(session, signed_url, record, fetch):
    directory = folder(record)
    directory.mkdir(parents=True, exist_ok=True)
    for key in 'XYT':
        try:
            pair(record, key)
            continue
        except FileNotFoundError:
            pass
        member = record['members'][key]
        size = record['file_bytes']
        head = fetch(session, signed_url, member['header'], 30, size)
        data = fetch(session, signed_url, offset(member, head), member['compressed'], size)
        for name, buf in (('header', head), ('compressed', data)):
            temp = directory / f'{key}.{name}.partial'
            temp.write_bytes(buf)
            temp.replace(directory / f'{key}.{name}')
        pair(record, key)
        print('verified original coordinate', record['file'], key, record['coordinates_sha'][key], flush=True)


def local_ranges(records):
    ranges = {}
    for record in records:
        url = 'https://dataverse.no/api/access/datafile/' + str(record['file_id'])
        for key in 'XYT':
            for start, buf in pair(record, key):
                ranges[url, start, len(buf), record['file_bytes']] = buf

    def bounded(url, start, length, size):
        try:
            return ranges[url, start, length, size]
        except KeyError:
            raise ValueError('Unexpected range outside the registered cached coordinates') from None
    return bounded
