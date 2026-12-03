"""Restore only the two approved model checkpoints; never unpickle archive inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def restore(archive, target, expected_sha256):
    archive, target = Path(archive), Path(target)
    if target.exists():
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual == expected_sha256:
            return 'already verified'
        raise ValueError(f'Existing checkpoint differs; save it separately first: {target}')
    with ZipFile(archive) as source:
        candidates = [m for m in source.infolist()
                      if not m.is_dir() and m.filename.replace('\\', '/').endswith('run/weights/best.pt')]
        if len(candidates) != 1:
            raise ValueError('Expected exactly one run/weights/best.pt in the archive')
        member = candidates[0]
        if member.file_size > 200 * 1024 * 1024:
            raise ValueError('Checkpoint exceeds the allowed size')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.partial', delete=False) as output:
                temporary = Path(output.name)
                digest = hashlib.sha256()
                with source.open(member) as input_file:
                    for chunk in iter(lambda: input_file.read(1024 * 1024), b''):
                        digest.update(chunk)
                        output.write(chunk)
            if digest.hexdigest() != expected_sha256:
                raise ValueError('Checkpoint SHA-256 does not match the approved model')
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return 'restored and verified'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yolo-archive', type=Path, required=True)
    parser.add_argument('--rtdetr-archive', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'app/models/manifest.json').read_text())
    for model, archive in [('yolo11s', args.yolo_archive), ('rtdetr_l', args.rtdetr_archive)]:
        info = manifest[model]
        result = restore(archive, ROOT / 'app/models' / info['file'], info['sha256'])
        print(f'{model}: {result}')


if __name__ == '__main__':
    main()
