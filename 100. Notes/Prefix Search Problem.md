---
Data: 2026-11-02T19:57:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Prefix Search Problem]]"
Area:
  - "[[Master's Degree.base]]"
---
# Prefix Search Problem

This is a very common problem in many application, like the auto-completion feature in the search engines. The formal definition of the problem is the following:

> [!NOTE] Definition
> **The prefix-search Problem**: given a dictionary $D$ consisting of $n$ strings of total length $N$, drawn from an alphabet of size $\sigma$, the problem consists of preprocessing $D$ in order to retrive (or just count) the strings $D$ that have $P$ as a prefix.

The search can be:
- an **exact-search**: where $P \in S$ (so the prefix is fully contains in the sets of strings, this can be solved by hashing)
- or a **prefix-search** where $P*\in S$ (a completion of $P$ is in the set $S$, this can not be solved by hashing)

**Example**: WE are given a set of strings, for example let's assume:
- $S=\{aab, ababab, ababb, abb\}$, 
- $P= aba$ 

![[Pasted image 20261102201806.png]]

The strings are alphabetically ordered. If we want to do a prefix search. Than we need to find all the strings that are completion of $aba$, and the only two are $ababab$ and $ababb$

In this case we notice that the **lexicographic position** of $P$ is between $aab$ and $ababab$. So a property are:
- **block of occurrences follows the lexicographic position of P**
- **occurrences are in block**

### Array of String Pointers
Let's start with a simple, common solution to the prefix-search problem which consists of the assumption that $S$ **is an array of pointers** to strings in arbitrary locations in memory. Let's call $A[1,n]$ the array of pointer, which are **indirectly** sorted according to the strings pointed to by its entries. 

> [!NOTE] Definition
> La **ricerca lessicografica** (_lexicographic search_) è l'operazione fondamentale che individua la posizione di ordinamento alfabetico (da dizionario) di una stringa query $Q$ all'interno di una sequenza o di un insieme ordinato di stringhe $D = (s_1, s_2, \dots, s_n)$. Anziché limitarsi a verificare la presenza esatta di una stringa, la ricerca lessicografica determina **dove la stringa** $Q$ **si colloca o si collocherebbe** nell'ordine alfabetico, identificandone il predecessore e il successore immediati

There are two crucial properties that the array $A$ of pointers to strings satisfies:
1. All dictionary strings prefixed by $P$ occur contiguously when they are **lexicographically sorted**. So their pointers occupy a subarray, say $A[l, r],$ which is empty if $P$ does not prefix any dictionary string.
2. The string P is **lexicographically located** between $A[l − 1]$ and $A[l]$.

Since the prefix search returns either the number of dictionary strings prefixed by $P$, hence the value $n_{occ} = r -l + 1$, or reports these strings, the key problem to solve is to identify the two positions $l$ and $r$ efficiently

> [!NOTE] Observation
> To this aim, we reduce the prefix search problem to the problem of searching for the lexicographic position of a proper pattern string $Q$ among $D$'s strings, know as **lexiographic search**. 
> Il problema della ricerca per prefisso si riduce quindi a due sole ricerche lessicografiche:
> - **Inizio del blocco (**$l$**)**: Si esegue una ricerca lessicografica per la stringa $Q_1 = P$, posizionandosi immediatamente prima della prima occorrenza.
> - **Fine del blocco (**$r$**)**: Si esegue una ricerca lessicografica per la stringa $Q_2 = P\#$ (dove $\#$ è un carattere speciale considerato convenzionalmente maggiore di qualsiasi altro carattere dell'alfabeto), posizionandosi immediatamente dopo l'ultima occorrenza.


So the complexity  is given by two binary searches, and each of them is logarithmic in the number of position $n$, and every time we do a binary check the new need to compare the pattern witch the strings. In this way the **total time complexity** is:
$$
O(p \cdot \log_2 n)
$$
The problem with this approach is that the strings are sorted somewhere and, every time we do a binary search step, we have a cache miss. We have no control on the memory and the strings are allocated dynamically

### Front-Coding
In this context, we have an important aspect to consider that that are the **repetition of character**, and we can reduce this number by **squeezing the strings**, and to do this we can use a compression algorithm that is front coding

![[Pasted image 20261102205959.png]]

Given a sequence of sorted strings, it's common that **adjacent strings share a common prefix**. if $l$ is the number of shared characters, then we can substitute them with a proper variable-length binary encoding of $l$ which saves some bits with respect to the classic fixed-size encoding based on four or eight-bytes.

The **encoder** pads the binary representation of $l$ with 0s until an integer number of bytes is used, and then sets the first two bits of the padding to encode the number of used bytes.
- This encoding is prefix-free
- it guarantees unique decoding properties
- it's byte alignment ensures fast decoding speed in modern processors
- the final impact of this solution depends of the amount of shard characters

Front coding is a **delta-compression algorithm**, which can be easily defined in an incremental way: Given a sequence of strings $(s_1, s_2, \dots, s_n)$ we encode the string $s_i$ using the pair $(l_i, \hat{s}_i)$, where
- $l_i$ is the length of the shared prefix between $s_i$ and its predecessor $s_{i-1}$
- $\hat{s}_i = s_i[l_i + 1, |s_i|]$ is the remaining suffix of the string $s_i$

**Example**: 
- $D = \{alcatraz, alcol, alcyone, anacleto, ananas, aster, astral, astronomy\}$
- front-coded representation is: $(0, alcatraz), (3, ool), (3, yone), (1, nacleto), (3, nas), (1, ster), (3, ral), (4, onomy)$

![[Pasted image 20261102211256.png|555]]

Decoding a string of pair $(l, \hat{s})$ is symmetric; we have to copy $l$ characters from the preceding string and then append the remaining suffix $\hat{s}$. This takes $O(|s|)$ time and $O(1 + |s|/B)$ I/Os

The **decoding can be a problem** because in the worst case we have to go back to the first string which is too constly. The typical approach to avoid this problem is the **blocking**: we apply front coding to blocks of string.

We have different blocks, where **each block contains different strings and it is front coded along**. So, the first string of the block is represented explicitly, while the other are front coded with respect to the previous ones. In this way, when we retrieve a block then we decompress just one block (we are limited to a block).

### Two-Level Indexing
The bad part is that we are still jumping around. So, one idea to improve this is to use **internal memory**. We copy the first string of every block in internal memory, and in this way the binary search is done in the internal memory. 

So, the binary search is only of the first string of the block, and when we find the position of the string then continue the search in the block (where we don’t do a binary search, but we scan). In this way we are mixing a binary search with a 1-block scan.

So, we consider a **two-level indexing**, one on disk and one on internal memory:
- On disk we have the strings stored in blocks, where each of these blocks is front coded and the first string of every block is explicit
- Of very block, the first string is connected to an array of pointers

![[Pasted image 20261102235533.png|447]]

We cannot put strings in the hash-table instead of an array of strings pointers, because we will lose the order (and we must support a lexicographic search for $P_s$ and $P_\#$)



# References