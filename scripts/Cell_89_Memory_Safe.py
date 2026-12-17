# Cell 89 — memory-safe replacement (employee sharding, no change to feature semantics)
import pyarrow.parquet as pq
import pyarrow as pa
COUNT_COLS=[f'n_{m}' for m in MODS]
SHARD_EMPLOYEES=48

def build_feature_tables(r):
    inputs={m:sha(block_path(r,m)) for m in MODS}
    obsrel=f'data/phase3_v1/{r}_observed_days.parquet'; obs=verify(obsrel,f3[obsrel]); inputs['observed_days']=f3[obsrel]
    def compute():
        final_daily=OUT/f'{r}_daily_features.parquet'; final_sessions=OUT/f'{r}_session_features.parquet'
        all_keys=sorted(trainmaps[r].employee_key.unique().tolist())
        need(len(all_keys)>0 and all(isinstance(k,str) for k in all_keys),'Invalid TRAIN employee keys')
        totals=dict(daily_rows=0,session_rows=0,recorded_events=0,phase3_daily_mismatches=0,session_count_mismatches=0,invalid_sessions=0)
        with tempfile.TemporaryDirectory(prefix='ssl6-sharded-',dir='/content') as temp:
            temp=Path(temp)
            # Copy the precomputed blocks once, NOT the raw activity data. Sorted block files support row-group pruning.
            local_blocks={}
            for m in MODS:
                dest=temp/f'{m}_blocks.parquet'; shutil.copyfile(block_path(r,m),dest); need(sha(dest)==inputs[m],'Local block copy hash mismatch'); local_blocks[m]=dest
            local_daily=temp/'daily_complete.parquet'; local_sessions=temp/'sessions_complete.parquet'
            writers={}; schemas={}
            def append_parquet(kind,src,dst):
                pf=pq.ParquetFile(src)
                if kind not in writers:
                    schemas[kind]=pf.schema_arrow
                    writers[kind]=pq.ParquetWriter(dst,schemas[kind],compression='zstd')
                need(pf.schema_arrow.equals(schemas[kind],check_metadata=False),'Shard schema mismatch')
                for batch in pf.iter_batches(batch_size=32768):
                    writers[kind].write_table(pa.Table.from_batches([batch],schema=schemas[kind]))
            try:
                for i in range(0,len(all_keys),SHARD_EMPLOYEES):
                    keys=all_keys[i:i+SHARD_EMPLOYEES]
                    with tempfile.TemporaryDirectory(prefix='part-',dir=temp) as sd:
                        shard=Path(sd); daily=shard/'daily.parquet'; sessions=shard/'sessions.parquet'
                        con=connect(shard)
                        try:
                            # Each employee belongs to exactly one shard. A session never spans employees.
                            con.register('shard_keys',pd.DataFrame({'employee_key':keys}))
                            con.execute('CREATE TEMP TABLE train_keys AS SELECT employee_key FROM shard_keys')
                            unions=[]
                            for m in MODS:
                                counts=', '.join(f'{"n" if k==m else "0"}::BIGINT AS n_{k}' for k in MODS)
                                unions.append(f'SELECT employee_key,bucket,first_event,last_event,n_offhours,{counts} FROM read_parquet({sqlq(local_blocks[m])}) WHERE employee_key BETWEEN {sqlq(keys[0])} AND {sqlq(keys[-1])} AND employee_key IN (SELECT employee_key FROM train_keys)')
                            sums=', '.join(f'sum({c})::BIGINT AS {c}' for c in COUNT_COLS)
                            sumcols='+'.join(COUNT_COLS)
                            union=' UNION ALL '.join(unions)
                            blocksql=f"""SELECT employee_key,bucket,date_trunc('day',bucket) AS day,min(first_event) AS first_event,max(last_event) AS last_event,
                                sum(n_offhours)::BIGINT AS n_offhours,{sums} FROM ({union}) GROUP BY employee_key,bucket,day"""
                            # Store the merged block table locally; avoid repeatedly reading the modality files.
                            merged=shard/'merged.parquet'; copy_query(con,blocksql,merged)
                            base=f'read_parquet({sqlq(merged)})'
                            sesssql=f"""WITH lagged AS (
                                SELECT *,lag(last_event) OVER (PARTITION BY employee_key,day ORDER BY bucket) AS prev_end FROM {base}
                            ), numbered AS (
                                SELECT *,sum(CASE WHEN prev_end IS NULL OR first_event>prev_end+INTERVAL '30 minutes' THEN 1 ELSE 0 END)
                                OVER (PARTITION BY employee_key,day ORDER BY bucket ROWS UNBOUNDED PRECEDING) AS session_no FROM lagged
                            ), grouped AS (
                                SELECT employee_key,day,session_no,min(first_event) AS first_event,max(last_event) AS last_event,
                                sum(n_offhours)::BIGINT AS n_offhours,{sums} FROM numbered GROUP BY employee_key,day,session_no
                            ) SELECT *,({sumcols})::BIGINT AS n_total,epoch(last_event-first_event)/60.0 AS duration_minutes,
                                epoch(first_event-day)/60.0 AS start_minute,
                                epoch(first_event-lag(last_event) OVER (PARTITION BY employee_key ORDER BY first_event))/60.0 AS gap_minutes
                                FROM grouped ORDER BY employee_key,first_event"""
                            copy_query(con,sesssql,sessions)
                            dsql=f"""WITH a AS (SELECT employee_key,day,min(first_event) AS first_event,max(last_event) AS last_event,
                                count(*)::BIGINT AS n_blocks,sum(n_offhours)::BIGINT AS n_offhours,{sums} FROM {base} GROUP BY employee_key,day),
                                b AS (SELECT employee_key,day,count(*)::BIGINT AS n_sessions FROM read_parquet({sqlq(sessions)}) GROUP BY employee_key,day)
                                SELECT a.*,b.n_sessions,({sumcols})::BIGINT AS n_total,epoch(first_event-day)/60.0 AS first_minute,
                                epoch(last_event-day)/60.0 AS last_minute FROM a JOIN b USING(employee_key,day) ORDER BY employee_key,day"""
                            copy_query(con,dsql,daily)
                            # Exact independent reconciliation against the previous observed-day source.
                            expected=f'SELECT o.employee_key,o.day,o.event_count,o.first_event,o.last_event,o.modality_bits FROM read_parquet({sqlq(obs)}) o JOIN train_keys k USING(employee_key)'
                            bits='+'.join(f'(CASE WHEN n_{m}>0 THEN {1<<i} ELSE 0 END)' for i,m in enumerate(MODS))
                            actual=f'SELECT employee_key,day,n_total AS event_count,first_event,last_event,({bits}) AS modality_bits FROM read_parquet({sqlq(daily)})'
                            bad=con.execute(f'SELECT count(*) FROM (({expected} EXCEPT ALL {actual}) UNION ALL ({actual} EXCEPT ALL {expected}))').fetchone()[0]
                            need(bad==0,'Daily counts, modality evidence or timestamps differ from Phase 3')
                            # Counts must also be conserved between the daily and session views, by employee/day and modality.
                            daily_projection=','.join(['employee_key','day',*COUNT_COLS,'n_total','n_offhours','n_sessions'])
                            sesproj=f"SELECT employee_key,day,{sums},sum(n_total)::BIGINT AS n_total,sum(n_offhours)::BIGINT AS n_offhours,count(*)::BIGINT AS n_sessions FROM read_parquet({sqlq(sessions)}) GROUP BY employee_key,day"
                            dayproj=f'SELECT {daily_projection} FROM read_parquet({sqlq(daily)})'
                            bad2=con.execute(f'SELECT count(*) FROM (({dayproj} EXCEPT ALL {sesproj}) UNION ALL ({sesproj} EXCEPT ALL {dayproj}))').fetchone()[0]
                            need(bad2==0,'Session/day count reconciliation failed')
                            inv=con.execute(f"SELECT count(*) FROM read_parquet({sqlq(sessions)}) WHERE first_event>last_event OR first_event<day OR last_event>=day+INTERVAL '1 day' OR n_total<=0 OR gap_minutes<0 OR n_offhours>n_total").fetchone()[0]
                            need(inv==0,'Invalid session boundary')
                            nday,nevents=con.execute(f'SELECT count(*),sum(n_total) FROM read_parquet({sqlq(daily)})').fetchone()
                            nsession=con.execute(f'SELECT count(*) FROM read_parquet({sqlq(sessions)})').fetchone()[0]

                        finally:
                            con.close()
                        append_parquet('daily',daily,local_daily); append_parquet('session',sessions,local_sessions)
                        for k,v in dict(daily_rows=nday,session_rows=nsession,recorded_events=nevents or 0,phase3_daily_mismatches=bad,session_count_mismatches=bad2,invalid_sessions=inv).items(): totals[k]+=int(v)
                    print(f'[SHARD] {r}: {min(i+SHARD_EMPLOYEES,len(all_keys))}/{len(all_keys)} employees; events={totals["recorded_events"]:,}',flush=True)
                    gc.collect()
            finally:
                for writer in writers.values(): writer.close()
            # Shards and rows within shards are sorted by employee and time. Stream-check global totals before publishing.
            need(pq.ParquetFile(local_daily).metadata.num_rows==totals['daily_rows'] and pq.ParquetFile(local_sessions).metadata.num_rows==totals['session_rows'],'Final shard row count mismatch')
            for src,dst in ((local_daily,final_daily),(local_sessions,final_sessions)):
                tmp=dst.with_suffix('.parquet.partial'); tmp.unlink(missing_ok=True); shutil.copyfile(src,tmp)
                need(sha(src)==sha(tmp),'Final output copy hash mismatch'); os.replace(tmp,dst)
        report=OUT/f'{r}_feature_reconciliation.json'; atomic_json(report,{'release':r,**totals})
        return [final_daily,final_sessions,report]
    # Keep the original semantic stage signature so verified r4.2 is reused.
    return stage(f'{r}_feature_tables',inputs,compute)

# Record the operational revision separately; no changes to run_id or upstream checkpoints.
patch_note=OUT/'cell89_execution_revision.json'
atomic_json(patch_note,{'revision':'cell89-employee-sharded-v1','employee_shard_size':SHARD_EMPLOYEES,'feature_semantics_changed':False,'original_run_id_preserved':True,'raw_activity_rescan':False})
for r in DEV:
    build_feature_tables(r)
    display(pd.DataFrame([load(OUT/f'{r}_feature_reconciliation.json')]))
    gc.collect()
