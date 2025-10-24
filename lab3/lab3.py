import json
from dataclasses import dataclass, asdict
from collections import deque


@dataclass
class Person:
    first_name: str
    sec_name: str 
    addres: str 
    zip_code: str
    per_ID: int


    def write_data(self, path="./file.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
                data = []

        if isinstance(data, dict):
            data = [data]
        data.append(asdict(self))

        with open(path, 'w', encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def read_data(cls, path="./file.json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            items = [data] if isinstance(data, dict) else data if isinstance(data, list) else None
        return [cls(**a) for a in items]


graph = {
    'A': {'B': 4, 'C': 2},
    'B': {'C': 5, 'D': 10}, 
    'C': {'E': 3},
    'D': {},
    'E': {'D': 4},
}


def dijkstra(graph, start):
    INF = float('inf')
    dist = {v: INF for v in graph}
    prev = {v: None for v in graph}
    dist[start] = 0
    unvisited = set(graph.keys())

    while unvisited:
        u = min(unvisited, key=lambda v: dist[v])
        if dist[u] == INF:
            break 
        print(f"\n>>> node {u}")
        unvisited.remove(u)

        for v, w in graph[u].items():
            print(f"   edge {u} -> {v} cost {w}")
            if dist[u] + w < dist[v]:
                old = dist[v]
                dist[v] = dist[u] + w
                prev[v] = u
                print(f"   update{v} {old} -> {dist[v]} (via {u})")
            else:
                print(f"   no improvement{v} = {dist[v]}")

    return dist, prev


def reconstruct(prev, start, goal):
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        if cur == start:
            break
        cur = prev[cur]
    path.reverse()
    return path if path and path[0] == start else None




def build_ac(patterns):
    # trie jako zagnieżdżone dicty; meta: '_f' (fail), '_o' (out)
    root = {'_f': None, '_o': []}
    for p in patterns:
        n = root
        for ch in p:
            n = n.setdefault(ch, {'_f': None, '_o': []})
        n['_o'].append(p)
    # BFS: ustaw fail
    q = deque()
    for ch, child in list(root.items()):
        if ch.startswith('_'): continue
        child['_f'] = root
        q.append(child)
    while q:
        u = q.popleft()
        for ch, v in list(u.items()):
            if ch.startswith('_'): continue
            f = u['_f']
            while f is not None and ch not in f:
                f = f['_f']
            v['_f'] = f[ch] if (f and ch in f) else root
            v['_o'] += v['_f']['_o']
            q.append(v)
    return root

def search_ac(root, text):
    res, n = [], root
    for i, ch in enumerate(text):
        while n is not None and ch not in n:
            n = n['_f']
        n = n[ch] if (n and ch in n) else root
        for p in n['_o']:
            res.append((i - len(p) + 1, i + 1, p))  # [start, end)
    return res


patterns = ["he"]
root = build_ac(patterns)
text = "she"
for s, e, p in search_ac(root, text):
    print(f"{p!r} -> [{s}:{e}] '{text[s:e]}'")



dist, prev = dijkstra(graph, 'A')
path_AD = reconstruct(prev, 'A', 'D')

print("\nDystanse końcowe:", dist)
print("Poprzednicy:", prev)
print("Najkrótsza ścieżka A -> D:", path_AD)
print("Koszt A -> D:", dist['D'])    







p = Person("Ala", "Nowak", "Kwiatowa 3", "00-001", 123)
b = Person("Filip", "bak", "Czarnowiejska", "01-001", 124)
p.write_data("file.json")
b.write_data("file.json")

people = Person.read_data("file.json")
print(len(people))
for person in people:
    print(person)



 