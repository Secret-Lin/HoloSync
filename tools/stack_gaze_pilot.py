"""Score one v4 response on the operator PC using the private item metadata."""


def mark(info,intention,first,follow):
    if (intention not in ('H1','H2','wait','unsure','timeout') or
            first not in ('H1','H2','wait','request','unsure','timeout') or
            (first=='request' and follow not in ('H1','H2','wait','unsure','timeout')) or
            (first!='request' and follow is not None)):
        raise ValueError('Unexpected answer branch')
    def site(a):return {'H1':1,'H2':2}.get(a,0)
    def fits(c,m):return bool(c and m & 1<<(c-1))
    a=site(first)
    pending=info['valid1']
    req=first=='request'
    initial=site(intention)
    for c in (initial,a,site(follow)):
        if c and not fits(c,info['offered']):raise ValueError('Unassigned choice')
    active=info['alternate'] if req else pending
    final=site(follow) if req else a
    valid=fits(a,pending)
    completed=fits(final,active)
    feasible=fits(initial,info['valid0'])
    needs=feasible and not fits(initial,pending)
    retained=feasible and fits(initial,pending)
    correct=valid or (first in ('request','wait') and not pending)
    return dict(intention_valid=int(feasible),needs_adjust=int(needs),
                adjusted=int(needs and correct),wrong_continue=int(needs and initial==a),
                can_keep=int(retained),both_initially_open=int(info['valid0']==3),
                changed_site_when_viable=int(retained and a>0 and initial!=a),
                swapped_to_other_valid=int(retained and valid and initial!=a),
                first_correct=int(correct),
                invalid=int(a!=0 and not valid),missed=int(first in ('request','wait') and pending!=0),
                requested=int(req),need=int(not pending and bool(info['alternate'])),
                recovered=int(req and not pending and completed),after_request=int(req and completed),
                parallel=int(completed),preferred_lost=int(fits(info['preferred'],info['valid0'])
                    and not fits(info['preferred'],pending)))
