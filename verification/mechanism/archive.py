"""Export only previously reviewed aggregate hashes, or recheck the exported evidence offline.

A fresh build can differ in Git metadata. The publication allowlist is intentionally
limited to this snapshot. Verification never needs a recorded game or a binary.
"""
import argparse
import json
import sys
from evidence import HERE, WORK, digest

DEST = HERE/'results'/'audit'
LOCKS = dict(line.split() for line in """
evidence 1e838c59b05192ee4999df6d1d633bdae03334db9d368ebf5e9a4a389dc71e75
inverse 15c3864287cf8f5284a4c3f20be755e8145ca74dd3b08bd8d7710ac25c687447
bounds bee3803a9cf5e5ef21072beff3356cc754e83164f0fac5214d286ad4bc33c569
permutations 19e83630f2f949368d89ee1b86cbe1b4eb3185837dabecd8d7ea8200b2f3bd61
minimum 035394d15e0cab4e6ea7c58a9183099babcd17e01357ce3eace36003da890afc
suffix a75f19d59573105a12a91242644eb89e735176cc8fac01fc1bc3659a53071354
forecast_audit 42ef250bdac1597f7581d3568d51f7852a53fc04c9b07501f8f072938476b907
transfer 0d90b5a6c708eaf536d93f86d7fdd9f05f2bc8bf517b5ed98ed7b928bf6a8da8
coverage_train bc86c3b2724a5fe8e071493a3a949a9e167c58ec8e2f600830bd875756f2a484
coverage_pilot 24fde58e3ebf6f35060161f7d2c631b2843670405be0ab0aa36dd3a684dde680
proof3m a8b7264805ad1f87f8f20acc1edbcd3ab9e19214ff84bdc7ca3d3745c17dd61f
selection_bias 1045358a81834cc9607c927f3731eb5c8e36e66456789382f31430ef28dde7e2
checked dd6cf787e948316645444527db5322fb5a99f621a438e593488e4407834d9199
sample/build e01f93edd43699b5f600246b7a6b52150c4ad3d82e92143b5fcf8e74b9630abe
validate/build d7117428dceec7c977b02eb9e250e5c28bd2eb1ce46858d4ba94d5bd2021acf7
confirm/build be855a17eb64b87380878324cdbbea24a9f6840780de25360ae1ac182d8b5308
sample/previous/info 896676edee483b6fcdaf7bd09276198bcaff9b7d7d355955a4e9e38b20d6474b
slot1 ccf2e8da700d0442b1f947cf7f9cc8aa832426fdec6be323e590eb5e7657bb65
slot2 3e0fe7577edfa05563af2c2e334a0295a02e7f1bb7b7f09ac3bc8f220a649f28
""".strip().splitlines())


def check(folder,export):
    assert __debug__
    objects = {}
    for key,want in LOCKS.items():
        rel = key+'.json'
        source = folder/rel
        assert digest(source)==want, key
        objects[key] = json.loads(source.read_bytes())
        if export:
            target = DEST/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert digest(target)==want
            else:target.write_bytes(source.read_bytes())
    a = objects['evidence']
    assert a['recent_union']==199 and a['recent_intersection']==69
    assert [d['opening']['n'] for d in a['recent'].values()]==[29]*4
    assert a['evidence']['round234_states_exhausted']==25286
    assert a['evidence']['round234_original_157_cap']==204
    assert objects['slot1']['exe']==objects['slot2']['exe']==objects['minimum']['build']['exe']
    assert objects['slot1']['sha256']==objects['slot2']['sha256']
    assert objects['minimum']['tests']==2420
    small = {(v['n'],v['cap']):v for v in objects['suffix']}
    large = {(v['n'],v['cap']):v for v in objects['minimum']['results']}
    for k,s in small.items():
        r = large[k]
        assert s['status']==r['status']=='impossible'
        assert r['visits']==s['total']==sum(s['counts']) and r['deepest']==s['max_suffix']
    for n,cap in [(174,3),(234,5)]:
        assert (n,cap-1) in small and large[n,cap]['peak']==cap and large[n,cap]['status']=='found'
        bias = objects['selection_bias']
        assert sum(bias[str(n)]['result'].values())==bias['trials_per_shape']==4096
        event = objects['bounds'][str(n)][bias[str(n)]['statistic']]
        assert bias[str(n)]['conditional_ceiling']==2*event['bonferroni_board']/bias[str(n)]['lower']
    assert objects['forecast_audit']['descriptive']['all']['observations']==345
    assert objects['transfer']['combined_games']['combined']['all_matched']==330
    assert objects['permutations']['n']==10**6 and objects['permutations']['holm_tests']==57
    assert objects['proof3m']['groups']['all']['found']==1570
    for s,n in [('sample',320),('validate',640),('confirm',1280)]:
        m = objects[s+'/build']
        assert m['manifest']==objects['checked'][s]['manifest'] and m['decks']==7*n
        assert objects['checked'][s]['triples']==n
    assert objects['sample/previous/info']['geometry_only']
    print('checked',len(objects),'reviewed summaries')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--export',action='store_true')
    args = p.parse_args()
    if args.export:
        assert sys.platform=='win32'
        check(WORK,True)
    check(DEST,False)
