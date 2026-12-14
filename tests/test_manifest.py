"""Tests for the SHA256 manifest."""

from nids.manifest import hash_file, hash_files, write_manifest

KNOWN = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'


def test_hash_file_matches_known_digest(tmp_path) -> None:
    path = tmp_path / 'abc.txt'
    path.write_bytes(b'abc')
    assert hash_file(path) == KNOWN


def test_manifest_round_trip(tmp_path) -> None:
    path = tmp_path / 'abc.txt'
    path.write_bytes(b'abc')
    target = tmp_path / 'MANIFEST.sha256'
    write_manifest(target, hash_files([str(path)]))
    expected = '{0}  abc.txt'.format(KNOWN)
    assert target.read_text(encoding='utf-8') == expected
