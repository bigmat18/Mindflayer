---
Data: 2026-11-03T21:44:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Substring Search]]"
Area:
  - "[[Master's Degree.base]]"
---
# Suffix Tree

The **suffix tree** is a fundamental data structure used in many algorithms that process variable-length strings. It's essence it is a [[Compacted Trie]] that stores all suffices of an input string where each suffix is represented by a unique path from the root of the trie to one of its leaves

![[Pasted image 20261103215215.png|603]]

Let's denotate the **suffix tree** built over an input string $T[1,n]$ as $ST_T$ and assume, as done for suffix arrays, that the last character of $T$ is the special symbol $\$$ which is smaller than any other. The tree has the following properties:
1. Each suffix of $T$ is represented by a **unique path descending form the root of $ST$ to one of its leave**. So there are $n$ leabes, one per text suffix, and each leaf is labelad with the starting position in $T$ of its corresponding suffix
2. Each **internal node** of $ST$ has at least two outgoing edges, since it is a compacted trie. So:
	- there are less than $n$ internal nodes
	- there are less than $2n-1$ edges
	- Every internal nodes $u$ spells out text substring, denoted by $s[u]$, which prefixes all of the suffixes descending from $u$ in the suffix tree
3. The **edge labels** are nonempty substring of $T$. The labels of the edges leaving any internal node start with different characters, called **branching characters**. Edges are assumed to be ordered alphabetically according to their branching characters. So every node has at most $\sigma$ outgoing edges.

### The Substring-Search Problem
To search for a pattern $P[1, p]$ as a substring of the text $T[1, n]$ with the help of the suffix tree $ST$, consists of a tree traversal that start from its root and proceeds downward as pattern characters are matched against character labeling the tree edges.

**Fase 1: Discesa nell'Albero (Downward Traversal / Pattern Matching)**
1. Si parte dalla radice dell'albero e si scende verso il basso confrontando i caratteri di $P[1, p]$ con i caratteri che compongono le etichette degli archi.
2. Ad ogni nodo interno, si seleziona l'unico arco il cui _branching character_ (primo carattere) coincide con il carattere corrente di $P$.
3. **Esito del confronto**:
    - **Mismatch**: Se ad un certo punto si incontra un carattere discordante, significa che $P$ **non compare mai** come sottostringa in $T$ ($0$ occorrenze).
    - **Match Completo**: Se tutti i $p$ caratteri di $P$ vengono riscontrati con successo lungo il cammino, la ricerca ha successo.

**Fase 2: Individuazione del** **Locus** **e Raccolta delle Occorrenze**
- Il punto dell'albero in cui termina la scansione di $P$ viene chiamato **locus** (se coincide con un nodo interno) o **extended locus** (se cade a metà dell'etichetta di un arco).
- **Tutte e sole le foglie del sottoalbero che discende da questo punto** corrispondono ai suffissi di $T$ che iniziano con il prefisso $P$.
- I valori memorizzati in queste foglie rappresentano esattamente le **posizioni di inizio di** $P$ **all'interno di** $T$

**Example**: $T = banana\$$ and the pattern $P_1 = anas$ and $P_2 = na$
![[Pasted image 20261104000904.png]]

The cost of pattern searching is $O(pt_{\sigma} + occ)$ **time complexity** in worst case where $t_{\sigma}$ is the time of branch out of a node during the tree traversal (this cost depend on the alphabet size $\sigma$ and on the data structure used to store branching characters of the edges leaving each node).

### Construction from Suffix Arrays and Vice Versa
It's not difficult to observe that [[Suffix Array]] $SA$ and corresponding $lcp$ of the text $T$ can be obtained via an in-order visit of its suffix tree $ST$. 
- Each time a leaf is encoterd the suffix index stored in this lea is written into the suffix array $SA$.
- each time an internal node u is encountered, its associated value (i.e. $|s[u]|$) is written into the array $lcp$.

Vice versa we can derive the **suffix tree** $ST$ from the two arrays $SA$ and LCP in $O(n)$ time as follows:
1. **Inizializzazione**: Si parte dal sottoalbero $ST_1$ formato solo dalla radice (stringa vuota) e dalla prima foglia contenente il suffisso più piccolo $SA$.
2. **Passo** $i$ **(Risalita e Inserimento)**: All'iterazione $i$, dobbiamo inserire il suffisso $SA[i]$ nell'albero parziale $ST_{i-1}$:
    - **Invece di scendere dalla radice** (che richiederebbe tempo variabile), si effettua una **risalita (upward traversal)** partendo dall'ultima foglia inserita $SA[i-1]$ (che si trova all'estrema destra di $ST_{i-1}$).
    - Si risale la catena dei padri finché non si incontra un nodo $x$ la cui lunghezza di stringa soddisfa: 
	$$
    |s[x]| \le LCP[i-1]
$$
	 - Si verificano due casi per determinare dove agganciare la nuova foglia:
	    - **Caso 1 (**$|s[x]| = LCP[i-1]$**)**: Il nodo padre $x$ esiste già. Si collega direttamente la nuova foglia $SA[i]$ come figlio destro di $x$.
	    - **Caso 2 (**$|s[x]| < LCP[i-1]$**)**: Il punto di ramificazione cade lungo l'arco sopra $x$. Si spezza l'arco inserendo un nuovo nodo interno $u$ con etichetta $|s[u]| = LCP[i-1]$. Il nodo $x$ diventa il figlio sinistro di $u$, e la nuova foglia $SA[i]$ diventa il figlio destro.


# References