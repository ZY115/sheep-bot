"""Run the precommitted stress test separately from all policy comparisons."""
import json
import os
import subprocess
from run import BASE,indexed,sha
from forecast_report import summarize
from pathlib import Path

WEIGHT='e01c685b209f5782e518f30842ffc8824d99ab39d2a44c7996373d06a86b8537'
EXECUTABLE='479253dd3034ca57ead1b8599f55478ea3cc364b4bc9db73d30d3d1ff7204be9'
INPUT='32454e7d1a7b57c53fcb6b99286d387d14cd47318b5a68f8aff851385b276e42'


def main():
    net=BASE/'reader4/symbol-8.bin'
    program=BASE/'forecast2.exe'
    folder=BASE/'pressure-test'
    manifest=folder/'manifest.csv'
    order=folder/'all.ids'
    result=BASE/'reader4-8-pressure-test.csv'
    teacher=json.loads((BASE/'pilot24/vs16000n3/meta.json').read_text())
    config=teacher['parameters']
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    for k in ('AGENT','HEIGHT','RESTORE','FRONT','RULE','BONUS'):
        env['STUDY_'+k]=str(config['STUDY_'+k])
    sources={Path(env['STUDY_'+k]):teacher[k.lower()] for k in ('AGENT','HEIGHT')}
    sources.update({net:WEIGHT,program:EXECUTABLE,manifest:INPUT})
    assert all(sha(f)==h for f,h in sources.items())
    cases=indexed(manifest)
    assert len(cases)==5760 and list(cases)==list(map(int,order.read_text().split()))==list(range(5760))
    assert all(sha(folder/f'{i}.txt')==r['sha256'] for i,r in cases.items())
    if result.exists():raise FileExistsError(result)
    subprocess.run([program,folder,order,result,'4',net],check=True,env=env)
    assert all(sha(f)==h for f,h in sources.items())
    diffs=summarize(BASE/'prequential','pressure-test','reader4-8')
    for r in diffs:
        if r['group']=='total' and r['model']=='learned' and r['outcome']=='all_log':
            print(r,flush=True)
        if r['group']=='total' and r['model']=='direct' and r['outcome']=='found' and r['denominator']=='queries':
            print(r,flush=True)


if __name__=='__main__':main()
