"""Check original data, generated links and anchors. --online checks public destinations."""
import argparse
import concurrent.futures
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit, urldefrag, unquote
from urllib.request import Request, urlopen
import zipfile

ROOT=Path(__file__).resolve().parents[1]
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.ids=set()
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a: self.ids.add(a['id'])
        for k in ('href','src'):
            if k in a: self.links.append(a[k])
def read(name): return json.loads((ROOT/name).read_bytes())
def walk(obj):
    if isinstance(obj,dict):
        for val in obj.values(): yield from walk(val)
    elif isinstance(obj,list):
        for val in obj: yield from walk(val)
    elif isinstance(obj,str) and obj.startswith('https://'): yield obj
def check_remote(url):
    req=Request(url,method='HEAD',headers={'User-Agent':'RWSP-public-website-link-verifier'})
    with urlopen(req,timeout=25) as result: assert 200<=result.status<400
def run(online):
    docs={}
    for file in ROOT.glob('*.html'):
        parser=Links()
        parser.feed(file.read_text(encoding='utf8'))
        docs[file.name]=parser
    external=set()
    for name,doc in docs.items():
        for link in doc.links:
            u=urlsplit(link)
            if u.scheme=='https': external.add(urldefrag(link).url); continue
            assert not u.scheme,link
            path=unquote(u.path) or name
            assert (ROOT/path).is_file(),(name,link)
            if u.fragment and path in docs:
                target='v1-preview.html' if path=='index.html' and u.fragment in docs['v1-preview.html'].ids and u.fragment!='main' else path
                assert u.fragment in docs[target].ids or (path,u.fragment)==('leaderboard.html','resources'),(name,link)
    h=read('data/history.json')
    archive=ROOT/'rwsp-v1-preview-46.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==h['archiveSha256']
    with zipfile.ZipFile(archive) as z:
        orig=json.loads(z.read('docs/results/preview-v1-profile.json'))
    assert len(orig)==len(h['rows'])==21
    catalog=read('data/catalog.json')
    for o,r in zip(orig,h['rows']):
        assert o['model'].lower().replace('-', ' ')==catalog['models'][r['model']]['name'].lower().replace('-', ' ')
        assert (o['outcome'],o['status'],o['cost'])==(r['result'],r['status'],r['costLabel'])
        if 'metrics' in o: assert o['metrics']==r['metrics']
        else:
            expected=[int(word.split('/')[0]) for word in o['outcome'].split() if '/' in word]
            assert expected==[r['metrics'][k] for k in ('valid_tasks','exact_tasks','correct_instances')]
    l=read('data/learning.json')
    for key,admitted,exact in [('learn-r1',10,7),('learn-r2',5,4)]:
        rows=[r for r in l['rows'] if r['protocol']==key]
        assert len(rows)==12 and sum(r['exact'] is not None for r in rows)==admitted and sum(r['exact'] is True for r in rows)==exact
        assert all((r['loss'] is None)==(r['exact'] is None) for r in rows)
    m=read('data/mwis.json')
    assert len(m['rows'])==6 and sum(r['legalOptimal'] or 0 for r in m['rows'])==8832
    ids=set()
    for spec in catalog['datasets']:
        ds=read('data/'+spec['file'])
        for row in ds['rows']:
            assert row['id'] not in ids and row['model'] in catalog['models']
            ids.add(row['id'])
        external.update(urldefrag(u).url for u in walk(ds))
    if online:
        failures=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            pending={pool.submit(check_remote,u):u for u in sorted(external)}
            for future,u in pending.items():
                try: future.result()
                except Exception as exc: failures.append((u,str(exc)))
        if failures: raise SystemExit('\n'.join(str(f) for f in failures))
    print(f'{len(docs)} HTML pages; local links and anchors verified; {len(ids)} sourced records; {len(external)} public destinations'+(' checked online.' if online else '.'))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--online',action='store_true')
    run(ap.parse_args().online)
