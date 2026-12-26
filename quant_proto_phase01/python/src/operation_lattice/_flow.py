"""Allocate integral memory flow on a finite DAG with lower bounds per edge."""
from collections import deque


def minimum(n,edges,floor):
    """Vertices 0,...,n-1 in topological order. Give an integral flow and tight cut."""
    head=[[] for _ in range(n)]
    tail=[[] for _ in range(n)]
    for e,(u,v) in enumerate(edges):
        assert u<v
        tail[u].append(e)
        head[v].append(e)
    assert all(head[1:]) and all(tail[:-1])
    m=[0]*len(edges)
    # Extend copies of each required edge to complete paths.
    for e,(u,v) in enumerate(edges):
        extra=max(0,floor[e]-m[e])
        m[e]+=extra
        while u:
            f=head[u][0]
            m[f]+=extra
            u=edges[f][0]
        while v<n-1:
            f=tail[v][0]
            m[f]+=extra
            v=edges[f][1]
    while True:
        parent={0:None}
        todo=deque([0])
        while todo:
            u=todo.popleft()
            for f in tail[u]+head[u]:
                a,b=edges[f]
                if a==u and m[f]==floor[f]: continue
                v=b if a==u else a
                if v not in parent:
                    parent[v]=(u,f,1 if a==u else -1)
                    todo.append(v)
        if n-1 not in parent: break
        v=n-1
        path=[]
        while v!=0:
            v,f,direction=parent[v]
            path.append((f,direction))
        step=min(m[f]-floor[f] for f,d in path if d==1)
        assert step>0
        for f,d in path:
            m[f]-=step*d
    cut=set(parent)
    value=sum(m[f] for f in tail[0])
    assert all(x>=r for x,r in zip(m,floor))
    for v in range(1,n-1):
        assert sum(m[f] for f in head[v])==sum(m[f] for f in tail[v])
    assert all(v not in cut or u in cut for u,v in edges)
    assert value==sum(floor[f] for f,(u,v) in enumerate(edges) if u in cut and v not in cut)
    return value,m,cut
