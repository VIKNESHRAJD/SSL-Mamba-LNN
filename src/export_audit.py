"""Export audit metadata to Parquet with Polars; query using DuckDB."""
import argparse
import json
from pathlib import Path


def main():
    import polars as pl
    import duckdb
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('reports/audit.json'))
    p.add_argument('--out',type=Path,default=Path('reports'))
    a=p.parse_args(); data=json.loads(a.report.read_text()); a.out.mkdir(parents=True,exist_ok=True)
    # Use JSON for nested per-modality statistics; avoid unstable inferred struct schemas.
    rows=[{k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in data['release_summaries']]
    df=pl.DataFrame(rows,infer_schema_length=None)
    path=a.out/'release_summary.parquet'; df.write_parquet(path)
    with duckdb.connect() as con:
        con.execute("SET memory_limit='2GB'")
        con.execute('SET threads=2')
        print(con.execute('SELECT release, observed_event_users, matched_events, coverage, status FROM read_parquet(?) ORDER BY release',[str(path)]).fetchall())

if __name__=='__main__':
    main()
