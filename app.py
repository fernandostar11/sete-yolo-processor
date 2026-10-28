"""Private async API with durable SQLite queue. One worker owns model state.

Start one Uvicorn process; shared/multiple replicas require a real job broker.
No Supabase key, Gemini key or customer identity is sent to this processor.
"""
from contextlib import asynccontextmanager, contextmanager
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
from fastapi import FastAPI, Depends, Header, HTTPException, Request

DATA=Path(os.getenv('SETE_DATA_DIR','/tmp/sete-yolo'));DATA.mkdir(parents=True,exist_ok=True)
DB=DATA/'queue.sqlite3'
stop=threading.Event();wake=threading.Event();model_ready=threading.Event()


def failure_code(error):
    """Classify failures without exposing subprocess output, URLs or secrets."""
    if isinstance(error,subprocess.TimeoutExpired):return 'source_timeout'
    if isinstance(error,subprocess.CalledProcessError):
        output=error.output or b''
        message=(output.decode('utf-8',errors='replace') if isinstance(output,bytes) else str(output)).lower()
        if any(s in message for s in ('not a bot','confirm you\u2019re not','confirm you\'re not','sign in to confirm')):return 'source_verification_required'
        if 'certificate_verify_failed' in message:return 'source_certificate_error'
        if any(s in message for s in ('private video','video unavailable','video has been removed','not available in your country')):return 'source_unavailable'
        if 'requested format is not available' in message:return 'source_format_unavailable'
        if 'ffmpeg' in message and 'not found' in message:return 'source_dependency_missing'
        return 'source_download_failed'
    return 'processing_failed'


@contextmanager
def db():
    c=sqlite3.connect(DB,timeout=10);c.row_factory=sqlite3.Row
    try:
        c.execute('PRAGMA journal_mode=WAL')
        with c:yield c
    finally:c.close()


def initialize():
    with db() as c:
        c.execute('create table if not exists jobs(id text primary key, fingerprint text, params text,status text,progress integer,result text,updated real)')
        c.execute("update jobs set status='queued' where status='processing'")


def authenticate(request:Request,authorization: str=Header(default='')):
    # Render needs an unauthenticated readiness probe. It exposes only a boolean;
    # processing requests and the diagnostic /health endpoint still require a key.
    if request.url.path=='/readyz':return
    key=os.getenv('YOLO_API_KEY','')
    if len(key)<32 or not hmac.compare_digest(authorization,'Bearer '+key):raise HTTPException(401,'Unauthorized')


def work():
    from analyzer import Analyzer
    analyzer=None
    while not stop.is_set():
        try:
            if analyzer is None:analyzer=Analyzer();model_ready.set()
            with db() as c:
                row=c.execute("select * from jobs where status='queued' order by updated limit 1").fetchone()
                if row:c.execute("update jobs set status='processing',updated=? where id=? and status='queued'",(time.time(),row['id']))
            model_ready.set()
            if not row:wake.wait(1);wake.clear();continue
            key=row['id']
            deadline=time.monotonic()+float(os.getenv('YOLO_JOB_TIMEOUT_SECONDS','1800'))
            def progress(value):
                with db() as c:c.execute("update jobs set progress=?,updated=? where id=? and status='processing'",(value,time.time(),key))
            def canceled():
                if time.monotonic()>deadline:raise TimeoutError('Video processing deadline')
                with db() as c:state=c.execute('select status from jobs where id=?',(key,)).fetchone()
                return stop.is_set() or not state or state['status']!='processing'
            try:
                result=analyzer.process(json.loads(row['params']),progress,canceled)
                with db() as c:c.execute("update jobs set status='completed',progress=100,result=?,updated=? where id=? and status='processing'",(json.dumps(result),time.time(),key))
            except InterruptedError:
                # Redeploys requeue unfinished work; explicit cancellation stays
                # canceled. Rebooting must not permanently poison an idempotent ID.
                state='queued' if stop.is_set() else 'canceled'
                with db() as c:c.execute("update jobs set status=?,updated=? where id=? and status='processing'",(state,time.time(),key))
            except Exception as error:
                # Never return download URLs, logs, credentials or stack traces.
                code=failure_code(error)
                logging.getLogger('sete.processor').warning('job_failed id=%s code=%s',key,code)
                with db() as c:c.execute("update jobs set status='failed',result=?,updated=? where id=? and status='processing'",(json.dumps({'error_code':code}),time.time(),key))
        except Exception:
            model_ready.clear();stop.wait(5)


@asynccontextmanager
async def lifespan(app):
    if len(os.getenv('YOLO_API_KEY',''))<32:raise RuntimeError('Configure YOLO_API_KEY com pelo menos 32 caracteres.')
    initialize();stop.clear();model_ready.clear();thread=threading.Thread(target=work,daemon=True);thread.start()
    yield
    stop.set();wake.set();thread.join(timeout=2);model_ready.clear()


app=FastAPI(title='SETE video processor',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None,dependencies=[Depends(authenticate)])


@app.get('/readyz')
def ready():
    if not model_ready.is_set():raise HTTPException(503,'Starting')
    return {'ready':True}


@app.get('/health')
def health():return {'ready':model_ready.is_set(),'schema':'sete-tracking/1'}


def validate_id(identity):
    if not re.fullmatch(r'[a-fA-F0-9-]{36}-\d{1,5}',identity):raise HTTPException(400,'Invalid job ID')


@app.put('/v1/jobs/{identity}')
async def submit(identity:str,request:Request):
    validate_id(identity)
    body=await request.body()
    if len(body)>2000:raise HTTPException(413,'Payload too large')
    try:
        p=json.loads(body)
        if set(p)!={'video_id','start','end','color'}:raise ValueError()
        if not isinstance(p['video_id'],str) or not re.fullmatch(r'[A-Za-z0-9_-]{11}',p['video_id']):raise ValueError()
        if type(p['start']) is not int or type(p['end']) is not int or not 0<=p['start']<p['end']<=21600 or p['end']-p['start']>300:raise ValueError()
        if not isinstance(p['color'],str) or not 1<=len(p['color'])<=60:raise ValueError()
    except (ValueError,KeyError,TypeError):raise HTTPException(400,'Invalid input')
    payload=json.dumps(p,sort_keys=True);fingerprint=hashlib.sha256(payload.encode()).hexdigest()
    with db() as c:
        row=c.execute('select * from jobs where id=?',(identity,)).fetchone()
        if row and row['fingerprint']!=fingerprint:raise HTTPException(409,'Job input conflict')
        if not row:
            c.execute("delete from jobs where updated<? and status in ('completed','failed','canceled')",(time.time()-86400,))
            if c.execute("select count(*) from jobs where status in ('queued','processing')").fetchone()[0]>=20:raise HTTPException(429,'Queue full')
            c.execute('insert into jobs values(?,?,?,?,?,?,?)',(identity,fingerprint,payload,'queued',0,None,time.time()))
            row=c.execute('select * from jobs where id=?',(identity,)).fetchone()
    wake.set()
    result={'status':row['status'],'progress':row['progress']}
    if row['status']=='completed':result['result']=json.loads(row['result'])
    elif row['status']=='failed' and row['result']:result['error_code']=json.loads(row['result']).get('error_code','processing_failed')
    return result


@app.delete('/v1/jobs/{identity}')
def cancel(identity:str):
    validate_id(identity)
    with db() as c:c.execute("update jobs set status='canceled',updated=? where id=? and status in ('queued','processing')",(time.time(),identity))
    return {'status':'canceled'}
