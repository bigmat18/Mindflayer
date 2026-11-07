---
Data: 2026-11-02T23:57:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Searching String by Prefix]]"
Area:
  - "[[Master's Degree.base]]"
---
# Compacted Trie

We have seen the Trie in [[MSD-First (Uncompacted Tries)]] and in [[MW Quick-Sort for String#Ternary Search Tree|Ternary Search Tree]]. In this context the tire is used for indexing the sampled strings $D_B$ in internal memory to induce a speed-up in the first stage of [[Prefix Search Problem|Lexiographic Search]] of string $Q$ in $D_B$

The trie that We have seen are called **Uncompacted Tries** and they have the following characteristics:
- A trie is a muli-way tree whose edge are labeled by characters of the indexed strings
- An internal node $u$ is associated with a string $s[u]$, **which is prefix of dictionary string**.
- String $s[u]$ is obtained by concatenating the characters found on the downward path that connects the trie's root with the node $u$
- A leaf is associated with a dictionary string
- All leaves that descend from a node $u$ are prefixed by $s[u]$
- The trie has $n$ leaves and at most $N$ nodes (one per string character)

If we want to check if a string $P$ prefixes some dictionary string, we just have to check if there is a downward path starting from trie's root and spelling out $P$. All leaves descending form reached node provide the dictionary strings correctly answering the prefix search.

To find the outgoing edge corresponding to a query character, several node data structures can be adopted:
- **Linked Lists**: Optimal space $O(N)$, but slow branching time $O(\sigma)$ per node $\implies O(p \cdot \sigma)$ search time.
- **Fixed Arrays of size** $\sigma$: Fast $O(1)$ branching, but space explodes to $O(N \cdot \sigma)$.
- **Perfect Hash Tables**: Best compromise, offering $O(1)$ branching time and optimal $O(N)$.

This approach has some limitations:
- **Space Inefficiency (Unary Paths)**:
    - An **uncompacted trie** preserves all **unary paths** (chains of nodes with a single child).
    - If strings are long and share short common prefixes, the total number of nodes can explode up to $O(N)$ (where $N = \sum_{s \in \mathcal{D}} |s|$ is the sum of the lengths of all indexed strings).
    - The total space occupancy can reach $O(N \cdot \sigma)$ using plain arrays at each node.
- **I/O Bottleneck in Two-Level Indexing**:
    - When indexing a sampled dictionary $\mathcal{D}_B$ in RAM to route disk searches, traversing edges in an uncompacted trie can require up to $O(p)$ **random disk I/O operations** if character comparisons require reading string data from secondary memory

To eliminate the space overhead caused by unary nodes, the **Compacted Trie** compresses all contiguous unary paths into **single edges**. Edge labels then become substrings rather than single characters, and the resulting trie.

![[Pasted image 20261103001241.png|561]]

it will have the following characteristic:
- **N of nodes** $\leq 2n - 1$
- **N of edges** $\leq$ 2n - 2
- **Tree Structure Space**: $O(n)$ space for nodes and edges (plus $N$ space for the underlying dictionary strings referenced by the triples).
- **Prefix Search Time**: $O(p + n_{occ})$ time (alternating $O(1)$ character-branches out of internal nodes via perfect hashing and substring matches along edges).
- **I/O Complexity**: $O(p + n_{occ}/B)$ I/Os (assuming contiguous and sorted string layout on disk).

Although the Compacted Trie reduces the number of nodes to $O(n)$ in RAM, it still suffers from an I/O bottleneck in a **Two-Level Indexing** architecture. To avoid this issue we can use a [[Patricia Trie]]
# References