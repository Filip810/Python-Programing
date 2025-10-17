import os
import sys
import fileinput
import re
import random
import unittest


def count_file(path: str, recursive: bool):
    if os.path.exists(path) and os.path.isdir(path):
        if not recursive:
            files = [file for file in os.listdir(path) if os.path.isfile(os.path.join(path, file))]
            print(f"Liczba plików w katalogu '{path}': {len(files)}")
        else:
            for root, dirs, files in os.walk(path):
                print(f"\nKatalog: {root}")
                print(len(files))
    else:
        print(f"Katalog '{path}' nie istnieje lub nie jest katalogiem.")
    return 0


def read_f(path: str):
    with open(path, "r") as f:
        print(f.read(), "\n")


def remove_words(path: str, words: list):
    for line in fileinput.input(path, inplace=True):
        new_line = line
        for word in words:
            new_line = new_line.replace(word, "")
            new_line = new_line.replace(word.capitalize(), "")
            new_line = new_line.replace(word.upper(), "")
        sys.stdout.write(new_line)


def replace_words(path: str, words: dict):
    for line in fileinput.input(path, inplace=True):
        new_line = line
        for key, value in words.items():
            new_line = new_line.replace(key, value)

        sys.stdout.write(new_line)


def remove_words_regex(path: str, words: list):
    pattern = r'\b(' + '|'.join(words) + r')\b'
    for line in fileinput.input(path, inplace=True):
        new_line = re.sub(pattern, '', line, flags=re.IGNORECASE)
        sys.stdout.write(new_line)


def replace_words_regex(path: str, replacements: dict):
    for line in fileinput.input(path, inplace=True):
        new_line = line
        for key, value in replacements.items():
            pattern = r'\b' + re.escape(key) + r'\b'
            new_line = re.sub(pattern, value, new_line, flags=re.IGNORECASE)
        sys.stdout.write(new_line)


def create_random_list():
    return [random.randint(0, 100) for _ in range(random.randint(5, 20))]


def bubble_sort(list: list):
    for i in range(len(list) - 1):
        for j in range(len(list) - 1 - i):
            if list[j] > list[j + 1]:
                list[j], list[j + 1] = list[j + 1], list[j]
    return list


def merge_sort(lista):
    if len(lista) <= 1:
        return lista

    mid = len(lista) // 2
    left = merge_sort(lista[:mid])
    right = merge_sort(lista[mid:])

    return merge(left, right)


def merge(left, right):
    out = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1

    out.extend(left[i:])
    out.extend(right[j:])
    return out


class Node:
    def __init__(self, value):
        self.value = value 
        self.children = []  

    def add_child(self, child_node, edge_value=None):
        self.children.append((child_node, edge_value))


class Tree:
    def __init__(self, root: Node):
        self.root = root

    def traverse(self):
        def dfs(node, depth=0):
            print("  " * depth + f"Node: {node.value}")
            for child, edge_value in node.children:
                print("  " * (depth + 1) + f"Edge: {edge_value}")
                dfs(child, depth + 2)
        dfs(self.root)

    def __str__(self):
        lines = []

        def dfs(node, depth=0):
            lines.append("  " * depth + f"[{node.value}]")
            for child, edge_value in node.children:
                lines.append("  " * (depth + 1) + f"--{edge_value}---")
                dfs(child, depth + 2)

        dfs(self.root)
        return "\n".join(lines)


class TestTree(unittest.TestCase):
    def test_node_and_edge(self):
        a = Node("A")
        b = Node("B")
        a.add_child(b, edge_value=5)
        self.assertEqual(a.value, "A")
        self.assertEqual(a.children[0][0].value, "B")
        self.assertEqual(a.children[0][1], 5)

    def test_str_output(self):
        a = Node("A")
        b = Node("B")
        a.add_child(b, edge_value=1)
        tree = Tree(a)
        output = str(tree)
        self.assertIn("[A]", output)
        self.assertIn("--1---", output)
        self.assertIn("[B]", output)


print("\n ==========zad1============== \n")
count_file(path="./dir_test", recursive=True)
print("\n ==========zad2============== \n")
read_f("./tekst.txt")
remove_words("./tekst.txt", ["czas", "i"])
read_f("./tekst.txt")
replace_words("./tekst.txt", {"znowu": "3"})
read_f("./tekst.txt")


print("\n ==========zad3============== \n")
read_f("./tekst_re.txt")
remove_words_regex("./tekst_re.txt", ["czas", "noc", "marzenia"])
read_f("./tekst_re.txt")
replace_words_regex("./tekst_re.txt", {"znowu": "3", "ty": "X"})
read_f("./tekst_re.txt")

print("\n ==========zad4============== \n")

list1 = create_random_list()
list2 = create_random_list()

print(list1)
print(list2)

bubble_sort(list1)
print(list1)
print(merge_sort(list2))

print("\n ==========zad5============== \n")

a = Node("A")
b = Node("B")
c = Node("C")
d = Node("D")
e = Node("E")

a.add_child(b, edge_value=5)
a.add_child(c, edge_value=3)
b.add_child(d, edge_value=2)
d.add_child(e, edge_value=7)

tree = Tree(a)
tree.traverse()
print(tree)

if __name__ == "__main__":
    unittest.main()