import io
import tarfile
import hashlib
import pytest
from src.acquire import safe_extract, verify


def test_verify(tmp_path):
    p=tmp_path/'a'; p.write_bytes(b'abc')
    verify(p,{'bytes':'3','md5':hashlib.md5(b'abc').hexdigest()})
    with pytest.raises(ValueError): verify(p,{'bytes':'4','md5':'x'})


def test_safe_extract(tmp_path):
    a=tmp_path/'a.tar.bz2'
    with tarfile.open(a,'w:bz2') as t:
        m=tarfile.TarInfo('nested/test.txt'); m.size=3; t.addfile(m,io.BytesIO(b'abc'))
    dest=tmp_path/'dest'; safe_extract(a,dest)
    assert (dest/'nested/test.txt').read_bytes()==b'abc'


def test_traversal_blocks(tmp_path):
    a=tmp_path/'a.tar.bz2'
    with tarfile.open(a,'w:bz2') as t:
        m=tarfile.TarInfo('../escape'); m.size=3; t.addfile(m,io.BytesIO(b'abc'))
    with pytest.raises(ValueError): safe_extract(a,tmp_path/'dest')
    assert not (tmp_path/'escape').exists()
