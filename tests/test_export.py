import sys
import pytest
from src.audit import json_write
from src.export_audit import main


def test_export(tmp_path,monkeypatch):
    pytest.importorskip('polars'); duckdb=pytest.importorskip('duckdb')
    src=tmp_path/'audit.json'; out=tmp_path/'export'
    json_write(src,{'release_summaries':[{'release':'r4.2','observed_event_users':2,'matched_events':1,'coverage':'pending','status':'blocked'}]})
    monkeypatch.setattr(sys,'argv',['export','--report',str(src),'--out',str(out)])
    main()
    with duckdb.connect() as con:
        assert con.execute('select count(*) from read_parquet(?)',[str(out/'release_summary.parquet')]).fetchone()==(1,)
