"""A finite counterexample, using two columns of letters and an inventory.

No real game data. Every distinct placement of the remaining multiset in
the labelled positions is equally likely. The inventory holds six letters.
A seventh is permitted exactly when a triple leaves immediately.
"""
from collections import Counter
from functools import cache
from itertools import permutations
from math import factorial

START = 'ABCDE'
HIDDEN = 'ABCCDDEE'


def take(tray, letter):
    if tray.count(letter) == 2:
        return tray.replace(letter, '')
    return ''.join(sorted(tray + letter))


@cache
def omniscient(tray, left, right):
    """A bit mask of first moves that admit some winning continuation."""
    if len(tray) > 6:
        return 0
    if not left and not right:
        return 3 if not tray else 0
    return sum(1 << i for i, (a, b) in enumerate(((left, right), (right, left)))
               if a and omniscient(take(tray, a[0]), a[1:], b))


@cache
def public(tray, left, right, bag):
    """Number of wins of an optimal strategy among compatible placements.

    Each column is a top letter followed by question marks. Once a player
    selects a column they see its next letter. Different revealed letters
    form disjoint sets of placements. Add their win counts, THEN compare
    columns. This is why the recurrence has no probabilities or multiplicity
    factors for duplicate letters. The number of compatible layouts with a
    given letter on top already accounts for its remaining multiplicity.
    """
    if len(tray) > 6:
        return 0, 0
    if not left and not right:
        assert not bag
        return int(not tray), 0
    choices = []
    for a, b in ((left, right), (right, left)):
        if not a:
            choices.append(-1)
            continue
        after = take(tray, a[0])
        if len(a) == 1:
            choices.append(public(after, '', b, bag)[0])
        else:
            choices.append(sum(public(after, face + a[2:], b, bag.replace(face, '', 1))[0]
                               for face in sorted(set(bag))))
    return max(choices), int(choices[1] > choices[0])


def play(left, right):
    """Independent rollout. Only the revealed tops, lengths and bag go to the policy."""
    tray, bag = START, HIDDEN
    while left or right:
        if len(tray) > 6:
            return False
        def mask(col):
            return col[:1] + '?' * (len(col) - 1)
        _, i = public(tray, mask(left), mask(right), bag)
        col = [left, right]
        tray = take(tray, col[i][0])
        col[i] = col[i][1:]
        if col[i]:
            bag = bag.replace(col[i][0], '', 1)
        left, right = col
    return not tray


def audit():
    assert omniscient(START, 'AACCB', 'BDDEE') == 1
    assert omniscient(START, 'ADDEE', 'BBCCA') == 2
    wins, _ = public(START, 'A????', 'B????', HIDDEN)
    masks = Counter()
    actual = 0
    for a in sorted(set(permutations(HIDDEN))):
        s = ''.join(a)
        l, r = 'A' + s[:4], 'B' + s[4:]
        key = omniscient(START, l, r)
        masks[key] += 1
        ok = play(l, r)
        assert not ok or key
        actual += ok
    assert sum(masks.values()) == factorial(8) // 8
    assert masks == {0: 4050, 1: 450, 2: 450, 3: 90}
    assert actual == wins == 414
    print('Impossible, only left, only right, either:', [masks[i] for i in range(4)])
    print('Uniform layouts:', sum(masks.values()), 'full information:',
          sum(masks.values()) - masks[0], 'public only:', wins)


if __name__ == '__main__':
    audit()
