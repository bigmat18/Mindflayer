---
Data: 
Tags:
  - note
  - youngling
Connection:
Area:
---
# MW Quick-Sort for String

This variants of the traditional [[Multi-Way Quick-Sort]] (in 3-way partition version) extended to manage items of variable length that it goes to match the [[String Sorting Problem#Lower Bound|Lower Bound]] of $\Omega(d + n \log n)$

For a recap, the **Quicksort** hinges on two main ingredients:
1. The pivot-selection procedure $\Longrightarrow$ We will use **random pivot selection**
2. The algorithm to partition the input array according  to the selected pivot $\Longrightarrow$ We will use **three-way partition**

The key here is that items are not considered to be atomic, but as strings to be split into their constituent characters.
- Now the pivot is a character
- The partitioning of the input strings is done according to the single character that occupies a given position within them.

![[Pasted image 20261102185915.png]]

In the algorithm above we assume that: input string set $R$ is **prefix free**, so no string in $R$ prefixes any other string in the set, this condition can be guaranteed **by assuming that strings in $R$ are distinct and logically padded with a dummy chart**
- this conditions garantisce that any pair of strings in $R$ admits a bounded **longest common prefix (LCP)**
- it also garantisce that the mismatch character following the LCP exists in both strings


> [!NOTE] Invariant
> To work this algorithm use the following invariant: at each call of `MULTIKEYQS(R,1)`  **all strings in $R$ are lexicographical sorted up to their length-(i-1) prefix**


The algorithm work in the following way:
- **Scelta del Pivot**: Si sceglie casualmente una stringa pivot $p \in R$ e si estrae il suo $i$-esimo carattere $p[i]$.
- **Partizionamento a 3 Vie**: Si suddivide l'insieme $R$ in **3 sotto-insiemi** confrontando solo l'$i$-esimo carattere di ciascuna stringa con $p[i]$:
    - $R_<$: stringhe il cui $i$-esimo carattere è minore di $p[i]$ ($s[i] < p[i]$).
    - $R_=$: stringhe il cui $i$-esimo carattere è uguale a $p[i]$ ($s[i] = p[i]$).
    - $R_>$: stringhe il cui $i$-esimo carattere è maggiore di $p[i]$ ($s[i] > p[i]$).
- **Chiamate Ricorsive (La regola dell'offset)**: La gestione del parametro dell'offset $i$ nelle tre chiamate ricorsive è l'aspetto più cruciale e ingegnoso dell'algoritmo:
    - $MULTIKEYQS(R_<, i):$ L'offset **rimane** $i$ (non avanza). Sappiamo solo che $s[i] < p[i]$, ma non possiamo ancora fare assunzioni sull'ordine reciproco di queste stringhe alla posizione $i$.
    - $MULTIKEYQS(R_=, i + 1)$: L'offset **avanza a** $i + 1$. Poiché tutte le stringhe in $R_=$ condividono lo stesso carattere $p[i]$ alla posizione $i$, quel carattere è già "ordinato" e si può passare ad analizzare il carattere successivo
    - $MULTIKEYQS(R_>, i$): L'offset **rimane** $i$ (non avanza).
- **Concatenazione**: I tre risultati ordinati vengono concatenati semplicemente nell'ordine $A, B, C$ per ottenere la sequenza ordinata finale.

**Example**: Running example for `MULTIKEY(R,2)`

![[Pasted image 20261102191656.png|421]]

To analyze the **Time Complexity** let's understand the recursive call for two different cases:
1. **I caratteri sono UGUALE (**$s[i] = p[i]$**)**
    - La stringa $s$ finisce nel sottoinsieme $R_=$.
    - L'offset avanza di uno ($i \rightarrow i+1$).
    - **Cosa significa?** Quel carattere $s[i]$ è stato "sistemato" e **non verrà mai più confrontato** per il resto dell'algoritmo
2. **I caratteri sono DIVERSI (**$s[i] \neq p[i]$**)**
    - La stringa $s$ finisce in $R_<$ o in $R_>$.
    - L'offset **non avanza** (rimane $i$).
    - **Cosa significa?** Non abbiamo avanzato nel carattere, ma la stringa $s$ è finita in un **sottoinsieme di stringhe più piccolo** ($R_<$ o $R_>$).

If we analyze deeply how many time we have a comparison for the two cases we obtain that:
1. Ogni volta che i caratteri coincidono, l'indice $i$ cresce di $1$. L'indice $i$ smette di avanzare non appena la stringa $s$ si distingue da tutte le altre, ovvero dopo $d_s$ caratteri (dove $d_s$ è la lunghezza del suo _distinguishing prefix_)
$$\text{Confronti (Caso 1)} \le d_s$$
	La somma dei prefissi distinguibili di tutte le stringhe dà il prefisso distinguibile totale dell'insieme: $\sum_{s \in S} d_s = d$

2. Quando i caratteri differiscono, l'indice $i$ non cresce, ma la dimensione dell'insieme di stringhe $R$ si riduce. Poiché il pivot è scelto a caso, ad ogni confronto "diverso" il numero di stringhe concorrenti diminuisce in media di un fattore costante (esattamente come accade nel QuickSort classico)2. Una stringa $s$ può finire in un sottoinsieme più piccolo al massimo $O(\log n)$ volte in media prima che l'insieme si riduca a $1$ sola stringa.
$$\text{Confronti (Caso 2)} = O(\log n)$$
	La somma dei costi di partizionamento per $n$ elementi dà: $\sum_{s \in S} O(\log n) = O(n \log n)$.

So in the end, if we sum the two parts we have that  the total is:$$\mathbf{O(d + n \log n)}$$
### Ternary Search Tree
There is an interesting parallel between the **Multi-Way Quicksort** and another data structure called **Ternary Search Trees**. These are search data structures in which:
- **each node contains a split character**
- **three types of pointers**: low, equal, high (or left, middle, right)

In some sense ternary search tree is obtained from a [[MSD-First (Uncompacted Tries)|Trie]] by collapsing together the children whose first character on their leading edges is smaller/greater than the split character.

Ternary search trees **may be balanced either by inserting strings in random order or by applying a variety of known schemes**. Searching proceeds by following edges according to the split character of the encountered nodes.

**Example:** We consider $S=\{CAR, ABI, AT, CAST, CAT\}$. We want create a ternary search trees data structure by inserting the elements of this sequence, on after the other

![[Pasted image 20261102193934.png|335]]       ![[Pasted image 20261102193957.png|211]]


**Example**: In the picture we have an example of a ternary search tree for 12 two-letter strings. 
![[Pasted image 20261102194304.png|427]]

The low and high pointers are shown as solid lines, while the pointers to the equal split-character child are shown as dashed lines. The split character is indicated within the internal nodes. The search for the pattern $P=ir$ starts at the root, which is labeled with the character $H$, and initializes the iterator $H = 1$ . 

Since $P[1] = 1$ , the search proceeds down to the middle child, increments $H$ to 2, and thus reaches the node with split character $s$. Here $P[2] = r < s$, so the search goes to the left child and keeps H unchanged. 

At that node the search stops, because it is a leaf pointing to string in. So, the search concludes that $P$ does not belong to the string set indexed by the ternary search tree, and it could actually also determine the lexicographic position of $P$ just to the right of in

# References