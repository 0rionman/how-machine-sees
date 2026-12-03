import hashlib
import importlib.util
from pathlib import Path
from zipfile import ZipFile
import pytest

spec = importlib.util.spec_from_file_location('restore_weights', Path(__file__).parents[1] / 'scripts/restore_weights.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(tmp_path, contents=b'verified checkpoint'):
    path = tmp_path / 'result.zip'
    with ZipFile(path, 'w') as z:
        z.writestr('run/weights/best.pt', contents)
        z.writestr('../../must_not_extract.txt', 'ignore this archive member')
    return path, hashlib.sha256(contents).hexdigest()


def test_restore_only_verified_checkpoint(tmp_path):
    source, digest = archive(tmp_path)
    target = tmp_path / 'models/model.pt'
    assert module.restore(source, target, digest) == 'restored and verified'
    assert target.read_bytes() == b'verified checkpoint'
    assert module.restore(source, target, digest) == 'already verified'
    assert not (tmp_path / 'must_not_extract.txt').exists()


def test_wrong_hash_leaves_no_checkpoint(tmp_path):
    source, _ = archive(tmp_path)
    target = tmp_path / 'models/model.pt'
    with pytest.raises(ValueError, match='SHA-256'):
        module.restore(source, target, '0' * 64)
    assert not target.exists()
    assert list(target.parent.iterdir()) == []


def test_existing_different_checkpoint_is_preserved(tmp_path):
    source, digest = archive(tmp_path)
    target = tmp_path / 'model.pt'
    target.write_bytes(b'old weights')
    with pytest.raises(ValueError, match='Existing checkpoint differs'):
        module.restore(source, target, digest)
    assert target.read_bytes() == b'old weights'


def test_ambiguous_checkpoint_is_rejected(tmp_path):
    path = tmp_path / 'result.zip'
    with ZipFile(path, 'w') as z:
        z.writestr('one/run/weights/best.pt', b'a')
        z.writestr('two/run/weights/best.pt', b'a')
    with pytest.raises(ValueError, match='exactly one'):
        module.restore(path, tmp_path / 'model.pt', hashlib.sha256(b'a').hexdigest())
