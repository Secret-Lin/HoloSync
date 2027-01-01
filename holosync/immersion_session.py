"""Station-independent experimental state, opaque display packets and durable audit record.

No robot, sensor, Stack9 or simulator imports. The presentation server never scores a response.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import time
from .immersion_evidence import STUDY_V3, check_approval, choice_digest, evidence_error

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "immersion"
PROTOCOL = {"version": 1, "fixation_ms": 800, "display_ms": 2400, "deadline_ms": 4000}
SCALES = {**dict.fromkeys("mreq23 mreq11 mreq15".split(), (1, 7)),
          **dict.fromkeys("quesi_workload quesi_goal quesi_learning quesi_familiarity quesi_error".split(), (1, 5)),
          **dict.fromkeys("tlx_mental tlx_physical tlx_temporal tlx_performance tlx_effort tlx_frustration".split(), (0, 100)),
          "discomfort": (0, 10)}
QUESI_ITEMS = tuple(f'quesi_item_{i:02}' for i in range(1,15))
TRIAL_EXTRA = ("trial_id", "status", "display_end_ns", "timing_source", "displayed_frames",
               "frame_gap_ms", "telemetry_json")
V3_EXTRA = ("prompt_ns", "early_count", "conflict_count", "presentation_order",
            "attempt_order", "pose_count", "tracking_valid", "reference_id", "choice_saved")
FILES = ('metadata.json', 'stimuli.json', 'key.csv', 'condition_order.csv', 'observer_trials.csv',
         'private_stimulus_manifest.csv')


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextmanager
def writing(path, encoding="utf-8"):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding=encoding, newline="") as fp:
        yield fp
    os.replace(temp, path)


def number(x, low, high, integer=False):
    if type(x) not in (float, int) or not low <= x <= high or (integer and type(x) is not int):
        raise ValueError(f"Expected a number in [{low},{high}]")
    return x


def checked_text(x, length=128):
    if not isinstance(x, str) or len(x)>length or any(ord(c)<32 for c in x):
        raise ValueError("Invalid text field")
    if x.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + x
    return x


def validated_ratings(values):
    clean = {}
    for k, limits in SCALES.items():
        clean[k] = number(values.get(k), *limits, integer=k.startswith('mreq'))
    clean['notes'] = checked_text(values.get('notes', ''), 300)
    # Optional verbatim numeric responses, kept separately from the keyed subscales.
    # The authorised questionnaire version determines the keys and reversals.
    items=values.get('quesi_items')
    if items is not None:
        if not isinstance(items,list) or len(items)!=len(QUESI_ITEMS):
            raise ValueError("Expected 14 raw items or an omitted field")
        clean.update({k:number(x,1,5,integer=True) for k,x in zip(QUESI_ITEMS,items)})
    return clean


def material_sources(bank: Path):
    """Keep the original design and verified answers private, separate from stimulus messages."""
    # Frozen schedules travel with new banks and with archived cohorts. Never mix
    # a partial copy and the legacy schedule.
    local = any((bank / f).exists() for f in FILES[3:])
    return {name: (bank if i < 3 or local else DESIGN) / name for i, name in enumerate(FILES)}


def fingerprint(files):
    return {name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()}


class Bank:
    def __init__(self, folder: Path):
        self.files = material_sources(folder)
        self.hashes = fingerprint(self.files)
        self.order = read_csv(self.files['condition_order.csv'])
        self.trials = read_csv(self.files['observer_trials.csv'])
        self.slots = sorted({r["slot"] for r in self.order})
        self.stimuli = json.loads(self.files['stimuli.json'].read_text(encoding='utf-8-sig'))
        self.meta = json.loads(self.files['metadata.json'].read_text(encoding='utf-8-sig'))
        self.version=self.meta.get('bank_version',1)
        if self.version not in (1,3):
            raise ValueError("Unsupported bank version")
        self.protocol=STUDY_V3 if self.version==3 else PROTOCOL
        self.counts=self.meta['counts'] if self.version==3 else dict(
            formal=48, practice=4, reserve=12, slots=48, blocks_per_slot=4, per_block=12)
        self.reserve = {}
        self.validate()

    def validate(self):
        counts=self.counts
        n,blocks,k=counts['slots'],counts['blocks_per_slot'],counts['per_block']
        if (n<=0 or n%16 or blocks!=4 or counts['formal']!=blocks*k or counts['practice']!=4
            or len(self.slots)!=n or len(self.order)!=n*blocks or len(self.trials)!=n*blocks*k):
            raise ValueError("Incomplete or unbalanced participant design")
        if Counter((b["condition"], b["period"], b["stimulus_set"]) for b in self.order) != Counter(
            {(a,str(i),str(j)):n//16 for a in "ABCD" for i in range(1,5) for j in range(1,5)}):
            raise ValueError("Unbalanced schedule")
        target = {r['stimulus']:r for r in read_csv(self.files['private_stimulus_manifest.csv'])}
        key = read_csv(self.files['key.csv'])
        size=sum(counts[col] for col in ('formal','practice','reserve'))
        if len(key)!=size or len(self.stimuli)!=size or {r['stimulus'] for r in key}!=set(self.stimuli):
            raise ValueError("Missing or duplicate key or stimulus")
        if self.version==3:
            from .immersion_study_bank import validate_study_bank
            validate_study_bank(self.meta,self.stimuli,key,self.order,self.trials)
        def pairing(row, col):
            profile = row['profile']
            return ('middle' if profile=='mid' else profile, row[col])
        def stratum(r):
            return pairing(r,'correct') + ((r['difficulty'],) if self.version==3 else ())
        spare = {stratum(r):r['stimulus'] for r in key if r['stimulus'].startswith('R')}
        if len(spare)!=counts['reserve'] or not {f'W{i:03d}' for i in range(1,5)}.issubset(self.stimuli):
            raise ValueError("Invalid reserve or practice set")
        for r in key:
            sid = r['stimulus']
            if sid.startswith("V"):
                if pairing(target[sid],'design_target')!=pairing(r,'correct') or stratum(r) not in spare:
                    raise ValueError("Independent geometry does not match design " + sid)
                self.reserve[sid]=spare[stratum(r)]
            stim=self.stimuli[sid]
            def digest(data):
                return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),
                                                 allow_nan=False).encode()).hexdigest()
            if r['stimulus_hash']!=digest(stim) or r['view_hash']!=digest(self.meta):
                raise ValueError("Stimulus or reference view differs from its geometry check")
            for attr,n in [('points',714),('left',3),('right',3)]:
                if len(stim[attr])!=n or not all(type(f) in (int,float) and abs(f)<4 for f in stim[attr]):
                    raise ValueError("Bad geometry " + sid)
            number(stim['radius'], .001,.20)
        for slot in self.slots:
            a,b = self.schedule(slot)
            if [x['period'] for x in a]!=list('1234') or sorted(x['condition'] for x in a)!=list('ABCD'):
                raise ValueError("Missing block")
            if len(b)!=counts['formal'] or {x['stimulus'] for x in b}!=set(target):
                raise ValueError("Missing or duplicate trial")
            for i,x in enumerate(b):
                block=a[i//k]
                if (x['condition']!=block['condition'] or x['period']!=block['period']
                    or int(x['trial'])!=i%k+1 or target[x['stimulus']]['set_id']!=block['stimulus_set']):
                    raise ValueError("Schedule mismatch")
        for k in ['eye','look']:
            if len(self.meta[k])!=3 or not all(math.isfinite(f) for f in self.meta[k]):
                raise ValueError("Invalid camera")
        number(self.meta["fovy"],10,120)

    def schedule(self, slot):
        return ([r.copy() for r in self.order if r['slot']==slot],
                [r.copy() for r in self.trials if r['slot']==slot])

    def packet(self, row):
        # Allowlist, no stimulus code, key, target identity, file name, phase or correct region.
        src=self.stimuli[row['stimulus']]
        animated=row['condition'] in ('B','D')
        points=src['points']
        if not animated:
            # End markers use node 9. Do not leak the other 14 poses in the static condition.
            mid=points[8*42:9*42]
            points=mid*17
            for offset in (27,16*42+27):
                points[offset:offset+3]=src['points'][offset:offset+3]
        return dict(type="trial",token=row["trial_id"],period=int(row['period']),index=int(row['trial']),
                    total=self.counts['practice' if row['period']=='0' else 'per_block'],practice=row['period']=='0',
                    panel=row['condition'] in ('A','B'),animated=animated,
                    points=points,left=src['left'],right=src['right'],radius=src['radius'],
                    eye=self.meta['eye'],look_at=self.meta['look'],fovy=self.meta['fovy'],
                    **{k:v for k,v in self.protocol.items() if k!='version' or self.version==3})


class Record:
    """SQLite commits include progress and event together. CSVs are regenerable snapshots."""
    def __init__(self, root: Path, bank: Bank, mode: str, study_id="",approval=None):
        if mode not in ('simulated','rehearsal','study') or (mode=='study' and not study_id):
            raise ValueError('Define a study ID for a formal run')
        if mode=='study' and any(r.get('status')!='reviewed' or not r.get('reviewer','').strip()
                                 for r in read_csv(bank.files['key.csv'])):
            raise ValueError("Simulation-only bank. Review actual presentation before formal collection.")
        if mode=='study':
            check_approval(bank,approval,study_id)
        self.approval=approval if mode=='study' else None
        self.root, self.bank, self.mode = root, bank, mode
        self.manifest=dict(simulated=mode!='study', mode=mode, study_id=study_id,
                           sources=bank.hashes, protocol=bank.protocol, timing="Quest render submission proxy")
        if bank.version==3:
            self.manifest.update(approval=self.approval,counts=bank.counts,
                                 timing="Synthetic clock" if mode=='simulated' else "Quest render submission proxy")
        manifest=root/'manifest.json'
        self.db=None
        if manifest.exists():
            if json.loads(manifest.read_text(encoding='utf8'))!=self.manifest:
                raise ValueError("Different cohort, protocol or bank. Choose a separate folder.")
            if fingerprint({n:root/'private'/n for n in FILES})!=bank.hashes:
                raise ValueError("Archived material was modified")
            if not (root/'private/sessions.sqlite').is_file():
                raise ValueError("Missing database")
        else:
            if root.exists() and any(root.iterdir()):
                raise ValueError("Output must be an empty study directory")
            (root/'private').mkdir(parents=True,exist_ok=True)
            for n,p in bank.files.items():
                (root/'private'/n).write_bytes(p.read_bytes())
        self.db=sqlite3.connect(root/'private/sessions.sqlite', timeout=5)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL" if mode=='simulated' else "PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS progress(slot TEXT PRIMARY KEY, revision INTEGER, body TEXT);
        CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY, ts_ns INTEGER, slot TEXT, event TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS evidence(token TEXT PRIMARY KEY, payload TEXT NOT NULL);
        """)
        if not manifest.exists():
            with writing(manifest) as f:
                json.dump(self.manifest,f,indent=2)

    def close(self):
        self.db.close()

    def save(self, body, event, detail, evidence=None):
        rev=body['revision']
        body['revision']+=1
        slot=body['slot']
        with self.db:
            if evidence is not None:
                self.db.execute("INSERT OR REPLACE INTO evidence VALUES(?,?)",(detail['token'],evidence))
            if rev==0:
                self.db.execute("INSERT INTO progress VALUES(?,?,?)",(slot,1,packed(body)))
            else:
                update=self.db.execute("UPDATE progress SET revision=?, body=? WHERE slot=? AND revision=?",
                                       (rev+1,packed(body),slot,rev))
                if update.rowcount!=1:
                    raise RuntimeError('Concurrent writer. Close other sessions.')
            self.db.execute("INSERT INTO audit(ts_ns,slot,event,detail) VALUES(?,?,?,?)",
                            (time.time_ns(),slot,event,packed(detail)))

    def export(self):
        with self.db:
            self.db.execute('BEGIN')
            bodies=[json.loads(v) for v, in self.db.execute('SELECT body FROM progress ORDER BY slot')]
            columns=list(dict.fromkeys([*self.bank.trials[0],*TRIAL_EXTRA,
                                        *(V3_EXTRA if self.bank.version==3 else ())]))
            for name,fields,key in [('observer_trials',columns,'rows'),
                                    ('practice',columns,'practice'),
                                    ('condition_order',list(self.bank.order[0])+list(QUESI_ITEMS),'blocks')]:
                with writing(self.root/(name+'.csv'),'utf-8-sig') as f:
                    w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
                    w.writeheader()
                    for b in bodies:
                        for row in b[key]:
                            if self.bank.version==3 and key!='blocks':
                                data=self.db.execute("SELECT payload FROM evidence WHERE token=?",
                                                     (row['trial_id'],)).fetchone()
                                if data:
                                    row=dict(row,telemetry_json=data[0])
                            w.writerow(row)
            with writing(self.root/'events.jsonl') as f:
                for seq,ts,slot,event,detail in self.db.execute("SELECT * FROM audit ORDER BY seq"):
                    f.write(packed(dict(seq=seq,pc_utc_ns=ts,slot=slot,event=event,detail=json.loads(detail)))+'\n')


def check_result(msg, *, row=None, approval=None):
    invalid=checked_text(msg.get('invalid_reason') or '')
    first=number(msg.get('first_present_ns',0),0,2**63-1,True)
    end=number(msg.get('display_end_ns',0),0,2**63-1,True)
    at=number(msg.get('response_ns',0),0,2**63-1,True)
    answer=msg.get('answer') or ''
    if answer not in ('L','R','N','U','T',''):
        raise ValueError("Unknown choice")
    conf=number(msg.get('confidence',0),0,5,True)
    if row is not None:
        invalid=evidence_error(msg,row,approval)
    elif not invalid:
        if not first or not answer or (answer!='T' and conf<1):
            raise ValueError("Incomplete result")
        if end-first < PROTOCOL['display_ms']*1_000_000-1_000_000:
            invalid='incomplete_display'
        if answer!='T' and at < first:
            invalid='response_clock'
        if answer=='T' and at and at-first < PROTOCOL['deadline_ms']*1_000_000:
            invalid='timeout_with_press'
        if msg.get("tracking_valid") is False:
            invalid='tracking_lost'
        if msg.get('device_drop',0)>0:
            invalid='missing_keyframes'
    fields=dict(status='invalid' if invalid else 'completed',invalid_reason=invalid,
                first_present_ns=first or '',response_ns=at or '',display_end_ns=end or '',
                answer=answer,confidence=conf or '',
                interruption=checked_text(msg.get('interruption') or ''),
                device_drop=number(msg.get('device_drop',0),0,100000,True),
                headset_pose_age_ms=number(msg.get('headset_pose_age_ms',-1),-1,1e6))
    if fields['headset_pose_age_ms']<0:
        fields['headset_pose_age_ms']=''
    if row is not None:
        for k in ('prompt_ns','early_count','conflict_count','pose_count'):
            fields[k]=number(msg[k],0,2**63-1,True) if k in msg else ''
        fields['tracking_valid']=int(msg['tracking_valid']) if type(msg.get('tracking_valid')) is bool else ''
        if msg.get('invalid_reason')=='user_pause':
            fields['interruption']='user_pause'
    extra={k:v for k,v in msg.items() if k not in (*fields,'type','token')}
    for k in ('timing_source','displayed_frames','frame_gap_ms'):
        if k in extra:
            fields[k]=checked_text(extra[k]) if k=='timing_source' else number(extra[k],0,1e9)
    fields['telemetry_json']=packed(extra)
    return fields


class Session:
    """One slot, four practice trials followed by four manually released blocks."""
    def __init__(self, record:Record, slot:str):
        self.store=record
        bank=record.bank
        if slot not in bank.slots:
            raise ValueError("Unknown anonymous slot")
        found=record.db.execute("SELECT body FROM progress WHERE slot=?",(slot,)).fetchone()
        if found:
            self.data=json.loads(found[0])
        else:
            blocks,rows=bank.schedule(slot)
            practice=[]
            for i,block in enumerate(blocks,1):
                practice.append(dict(slot=slot,period='0',trial=str(i),condition=block['condition'],
                                     stimulus=f'W{i:03d}'))
            for r in rows+practice:
                r.update(status='planned',trial_id=secrets.token_hex(16))
            self.data=dict(slot=slot,stage='ready',revision=0,period=0,blocks=blocks,
                           rows=rows,practice=practice,paused=False,current=None)
            self.log('created',{})
        self.hello_info=None

    def log(self,event,detail,evidence=None):
        self.store.save(self.data,event,detail,evidence)

    def current(self):
        d=self.data
        if d['current']:
            return next(x for x in d['rows']+d['practice'] if x['trial_id']==d['current'])

    def status(self):
        d=self.data
        r=self.current()
        return dict(slot=d['slot'],stage=d['stage'],period=d['period'],paused=d['paused'],
                    version=self.store.bank.version,planned=len(self.store.bank.trials)//len(self.store.bank.slots),
                    practice_valid=sum(x['status']=='completed' for x in d['practice']),
                    mode=self.store.mode,client=self.hello_info,revision=d['revision'],
                    trial=int(r['trial']) if r else None,periods=[b['condition'] for b in d['blocks']],
                    completed=sum(x['status']=='completed' for x in d['rows']),
                    invalid=sum(x['status']=='invalid' for x in d['rows']),
                    practice_done=sum(x['status'] in ('completed','invalid') for x in d['practice']))

    def operator(self,action,values=None):
        d=self.data
        period=d['period']
        if d['stage'] in ('complete','withdrawn'):
            raise ValueError("Closed session")
        if action=='pause' and not d['paused']:
            d['paused']=True
        elif action=='continue' and d['paused']:
            d['paused']=False
        elif action=='withdraw':
            if self.current() and self.current()['status']=='started':
                self.current().update(status='invalid',invalid_reason='withdrawn')
            d.update(stage='withdrawn',current=None)
        elif not d['paused'] and action=='start' and d['stage']=='ready':
            if self.store.bank.version==3:
                if not self.hello_info or not isinstance(values,dict) or values.get('display_checked') is not True:
                    raise ValueError("Verify headset alignment before release")
                if period==1 and (values.get('understood') is not True or
                                  any(x['status']!='completed' for x in d['practice'])):
                    raise ValueError("Incomplete practice or unconfirmed task comprehension")
                values=dict(display_checked=True,understood=period==1,**self.hello_info)
            d['stage']='running'
            self.next_trial()
        elif not d['paused'] and action=='ratings' and d['stage']=='ratings':
            values=validated_ratings(values or {})
            d['blocks'][d['period']-1].update(values)
            if d['period']==4:
                d['stage']='complete'
            else:
                d.update(stage='ready',period=d['period']+1)
        else:
            raise ValueError("Action not available at this point")
        self.log('operator_'+action,dict(values=values,period=period))

    def next_trial(self):
        d=self.data
        r=next((x for x in (d['rows'] if d['period'] else d['practice'])
                if x['period']==str(d['period']) and x['status']=='planned'),None)
        if r:
            d['current']=r['trial_id']
        elif not d['period']:
            d.update(current=None,period=1,stage='ready')
        else:
            d.update(current=None,stage='ratings')

    def choice(self,msg):
        """Checkpoint the immutable first answer before waiting for confidence."""
        row=self.current()
        if (not row or row['status']!='started' or row['trial_id']!=msg.get('token')
            or msg.get('confidence') or msg.get('invalid_reason')):
            raise ValueError("Unexpected first choice")
        digest=choice_digest(msg)
        if row.get('choice_saved'):
            if row['choice_hash']!=digest:
                raise ValueError("Choice already locked")
            return
        fields=check_result(msg,row=row,approval=self.store.approval)
        # Keep faulty submissions for the final technical audit. A later
        # confidence entry cannot repair a missing presentation or change the key.
        evidence=fields.pop('telemetry_json')
        row.update(fields,choice_saved=1,choice_hash=digest)
        row['status']='started'
        self.log('choice',dict(token=row['trial_id'],**fields),evidence)

    def result(self, msg):
        t=msg.get('token')
        r=self.current()
        if not r or r['trial_id']!=t:
            old=next((x for x in self.data['rows']+self.data['practice'] if x['trial_id']==t),None)
            if old and old.get('digest')==self.digest(msg):
                return
            raise ValueError("Stale trial")
        if r['status']!='started' and not msg.get('invalid_reason'):
            raise ValueError("No trial onset")
        v3=self.store.bank.version==3
        evidence=None
        if v3 and r.get('choice_saved') and msg.get('invalid_reason')=='disconnected':
            # The durable checkpoint outlives the connection, even when the
            # headset lost its pending file. A missing confidence stays missing.
            fields=dict(status='invalid' if r['invalid_reason'] else 'completed',
                        invalid_reason=r['invalid_reason'],interruption='after_choice',
                        answer=r['answer'],response_ns=r['response_ns'],
                        prompt_ns=r['prompt_ns'],confidence='')
        elif v3:
            if r.get('choice_saved') and choice_digest(msg)!=r['choice_hash']:
                raise ValueError("Conflicting first choice")
            fields=check_result(msg,row=r,approval=self.store.approval)
            if r.get('choice_saved') and r['invalid_reason']:
                fields.update(status='invalid',invalid_reason=r['invalid_reason'])
            evidence=fields.pop('telemetry_json')
        else:
            fields=check_result(msg)
        if r.get("first_present_ns"):
            if fields.get("first_present_ns") and r["first_present_ns"]!=fields["first_present_ns"]:
                fields.update(status='invalid',invalid_reason='inconsistent_clock')
            fields["first_present_ns"]=r["first_present_ns"]
        # A voluntary skip after seeing the trial is not equipment failure. Keep the
        # first response if present, otherwise retain the nonresponse as a miss.
        if not v3 and fields['invalid_reason']=='user_pause' and fields['first_present_ns']:
            fields.update(status='completed',invalid_reason='',interruption='user_pause')
            if not fields['answer'] or not fields['response_ns']:
                fields.update(answer='T',response_ns='')
        if not v3 and fields['status']=='completed' and not fields['interruption']:
            expected = 17 if r['condition'] in 'BD' else 1
            if msg.get('pose_count',expected)!=expected:
                fields.update(status='invalid',invalid_reason='incomplete_pose_set')
        r.update(fields,digest=self.digest(msg))
        d=self.data
        if (fields['status']=='invalid' and d['period'] and not r.get('replacement_for')
            and fields['invalid_reason']!='user_pause'):
            reserve=self.store.bank.reserve[r['stimulus']]
            if not any(x['stimulus']==reserve for x in d['rows']):
                d['rows'].append(dict(slot=d['slot'],trial_id=secrets.token_hex(16),status='planned',
                                      condition=r['condition'],trial=r['trial'],period=r['period'],
                                      stimulus=reserve,replacement_for=t))
        self.next_trial()
        self.log('result',dict(token=t,**fields),evidence)

    @staticmethod
    def digest(msg):
        return hashlib.sha256(json.dumps(msg,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def respond(self):
        d=self.data
        if d['stage'] in ('complete','withdrawn'):
            return dict(type='complete',message='Session closed. Thank you.')
        if d['paused'] or d['stage']!='running':
            return dict(type='wait',message='Rest. Wait for the researcher.',token='')
        return self.store.bank.packet(self.current())

    def process(self,msg):
        if not isinstance(msg,dict):
            raise ValueError('Expected a message')
        kind=msg.get('type')
        row=self.current()
        if kind=='hello':
            if msg.get('version')!=self.store.bank.version or msg.get('slot')!=self.data['slot']:
                raise ValueError("Incorrect session")
            build=checked_text(msg.get('build') or 'unknown')
            calibration=checked_text(msg.get('calibration_id') or 'rehearsal')
            if self.store.mode=='study' and (calibration in ('rehearsal','unknown') or build=='unknown'):
                raise ValueError("Research mode requires registered display and build ID")
            identity={'build':build,'calibration_id':calibration}
            if self.store.bank.version==3:
                identity['reference_id']=checked_text(msg.get('reference_id') or '')
                approved=self.store.approval
                if approved and any(approved[k]!=v for k,v in identity.items()):
                    raise ValueError("Display identity does not match study approval")
                if self.data.get('identity',identity)!=identity:
                    raise ValueError("Do not mix displays within a participant slot")
                self.data['identity']=identity
            self.hello_info=identity
            self.log('connected',self.hello_info)
            pending=msg.get('pending_token')
            if pending and row and pending==row['trial_id']:
                return dict(type='resend',token=pending)
            if pending and not any(x['trial_id']==pending and x['status'] in ('completed','invalid')
                                   for x in self.data['rows']+self.data['practice']):
                raise ValueError('Pending result belongs to a different run')
            if row and row['status']=='started':
                # A lost client must never be offered the same exposure a second time.
                self.result(dict(type='result',token=row['trial_id'],invalid_reason='disconnected'))
        elif not self.hello_info:
            raise ValueError('Missing hello')
        elif self.data['stage']=='withdrawn':
            # An observer may still have a locally buffered response when the
            # researcher withdraws the slot. Close without ingesting that data.
            return self.respond()
        elif kind=='began':
            if not row or row['trial_id']!=msg.get('token') or row['status']!='planned':
                raise ValueError('Stale onset')
            row.update(status='started',scene_id=row['stimulus'],**self.hello_info)
            row['attempt_order']=self.ordinal(row,'attempt_order')
            self.log('began',dict(token=row['trial_id'],attempt_order=row['attempt_order'],**self.hello_info))
            return None
        elif kind=='presented':
            if not row or row['trial_id']!=msg.get('token') or row['status']!='started' or row.get('first_present_ns'):
                raise ValueError('Stale presentation')
            row['first_present_ns']=number(msg.get('first_present_ns'),1,2**63-1,True)
            row['presentation_order']=self.ordinal(row,'presentation_order')
            self.log('presented',dict(token=row['trial_id'],first_present_ns=row['first_present_ns'],
                                      presentation_order=row['presentation_order']))
            return None
        elif kind=='choice' and self.store.bank.version==3:
            self.choice(msg)
            return None
        elif kind=='result':
            self.result(msg)
        elif kind!='poll':
            raise ValueError("Unexpected study message")
        if kind=='poll' and self.current() and self.current()['status']=='started':
            raise ValueError("Trial already shown")
        return self.respond()

    def ordinal(self,row,field):
        trials=self.data['practice' if row['period']=='0' else 'rows']
        return 1+sum(x['period']==row['period'] and bool(x.get(field)) for x in trials)
