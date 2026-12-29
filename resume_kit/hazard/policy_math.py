"""Common public action restrictions and one exercise per episode."""
def accepted(view,old):
    # Feature positions match the public names and are checked in verify_net.
    first=view.features[0]
    if first[0]!=5 or first[1]!=5:return tuple(range(len(view.ids)))
    ids=tuple(j for j,v in enumerate(view.features) if v[24])
    return ids if old in ids else (old,)


def trigger(prices,turn,delta):
    return delta>(prices[turn] if turn<len(prices) else 0.)


def scheduled(prices,gains):
    return next((k for k,d in enumerate(gains) if trigger(prices,k,d)),None)


def bounds(previous,new):
    if previous==new and previous!=-1:return (0,0)
    return (int(new==1)-int(previous!=0),int(new!=0)-int(previous==1))
