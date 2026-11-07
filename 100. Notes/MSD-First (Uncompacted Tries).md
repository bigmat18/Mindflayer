---
Data: 2026-11-01T21:16:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[String Sorting]]"
Area:
  - "[[Master's Degree.base]]"
---
# MSD-FIrst (Uncompacted Tries)

This algorithm follows the [[Divide & Conquer]] approach in that it process the strings character by character from heir beginning, and distributes than recursively into $\sigma$ buckets, taking a constant-time per character

![[Pasted image 20261101233954.png|586]]

It's not difficult to notice that **distribution-based approaches** generate a **search trees**. In particular it generate a $\sigma$-ary tree, bacause of the $\sigma$-ary partition of $S$'s strings executed at every distribution step it is also called **Uncompacted Tries**

![[Pasted image 20261101234209.png]]

From an trie point of view we have:
- **Nodi di ramificazione (Branching nodes)**: Corrispondono ai bucket in cui sono presenti stringhe che si dividono su caratteri diversi.
- **Nodi unari (Unary nodes)**: Corrispondono a bucket in cui tutte le stringhe presenti condividono lo stesso carattere.
- Le foglie dell'albero rappresentano le stringhe finali. Visitando le foglie dell'albero da sinistra a destra (_pre-order visit_), si ottengono le stringhe perfettamente ordinate in modo lessicografico.

To use this data structure for sorting the idea is:
1. All'inizio ($i=1$, prima posizione), l'algoritmo esamina il primo carattere di tutte le $n$ stringhe e le **distribuisce in** $\sigma$ **bucket** distinti.
2. For each bucket:
    - Se un bucket contiene **1 sola stringa** (o è vuoto), quella stringa è posizionata in modo univoco per quel prefisso.
    - Se un bucket contiene **2 o più stringhe**, significa che quelle stringhe condividono lo stesso prefisso corrente. L'algoritmo viene chiamato **ricorsivamente sul bucket**, passando ad analizzare il carattere successivo ($i+1$).
3. Una volta ordinate ricorsivamente le sotto-sequenze di ciascun bucket, le stringhe ordinate si ottengono semplicemente **concatenando i bucket da sinistra a destra**

To speak about time and space complexity let's define:
$$d = \sum_{s \in S} d_s$$
che è il **distinguishing prefix totale** dell'insieme (ossia la somma delle lunghezze dei prefissi minimi necessari a distinguere ciascuna stringa dalle altre).

La complessità dell'MSD-first dipende da come viene implementato ciascun nodo del Trie per gestire i $\sigma$ figli:
1. **Implementazione con Array statici di dimensione** $\sigma$ **per nodo**:
    - Se ogni nodo del Trie alloca un array fisso di dimensione $\sigma$, il costo in **tempo e spazio** è: $$\mathbf{O(d \cdot \sigma)}$$
2. **Implementazione con Tabella Hash nei nodi**:
    - Per evitare di sprecare memoria allocando array di dimensione $\sigma$ anche dove ci sono pochi figli, si usano tabelle Hash locali con dimensione pari agli archi realmente uscenti.
    - In questo caso, lo spazio scende a:
	    $$O(d)$$ e il tempo atteso diventa: $$\mathbf{O(d \log \sigma)}$$
The space allocated for the trie can be furher reduced to $O(n)$ and the construction time to $O(d + n\log \sigma)$ by using [[Compacted Trie]], namely tries in which the unary paths have been compacted into single edges whose length is equal to the number of characters forming the compacted unary path.
# References