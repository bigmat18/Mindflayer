---
Data: 2026-11-03T00:44:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Searching String by Prefix]]"
Area:
  - "[[Master's Degree.base]]"
---
# Patricia Trie

This data structure built a string dictionary $D$ of $n$ strings of total length $N$ and it is a derivation from [[Compacted Trie]] in which:
- edge labels consist just of their initial **single character**
- **internal nodes** are labeled with integers denoting the **length** of associated strings

In the figure below there is a conversion from a **compacted trie** (left) to a **patricia trie** (right):

![[Pasted image 20261103171839.png|581]]

This data structure is still able to support the search for **lexicographic position of a pattern P among a (sorted) sequence of strings**, but, at different from classic compact trie, with a significant advantage that this search needs to access only one single string, and hence execute typically 1 I/Os instead of $p$ (potentially incurred by the edge-resolution step)

### Blind Search
The algorithm to use this data structure is called **blind search**. In consist in three stages:
1. **Downward Traversal**:
	- Si parte dalla radice e si scende nel Patricia Trie confrontando i caratteri della query $P$ **soltanto con i singoli caratteri di ramificazione** presenti sugli archi e si fa sommando il valore del nodo all'indice del carattere che stiamo confrontando, partendo da 0 (che vuoi dire appunto saltare quelli intermedi)
	- La discesa termina quando si raggiunge una foglia $l$ oppure quando non è più possibile proseguire. Se la discesa si arresta in un nodo interno, si seleziona una **qualsiasi foglia discendente** $l$ da quel nodo
	- La foglia $l$ individua una stringa "candidata" $s_l$ del dizionario che condivide con $P$ il prefisso comune più lungo.
2. **LCP Computation**:
	- Si accede a disco per caricare **l'unica stringa reale** $s_l$ puntata dalla foglia $l$ (eseguendo **1 solo I/O casuale**)
	- Si confronta $P$ carattere per carattere con $s_l$ per calcolare la vera lunghezza del loro **Longest Common Prefix** $LCP(P, s_l) = \ell$
	- Si identificano i due caratteri di mismatch alla posizione $\ell + 1$: $P[\ell + 1]$ e $s_l[\ell + 1]$.
3. **Upward Traversal**: Usando la lunghezza $\ell$ trovata nella Fase 2, si risale il Patricia Trie a partire dalla foglia $l$ (operazione in RAM, **0 I/O**): Si individua l'arco $e = (u, v)$ che "scavalla" la posizione del mismatch, ossia tale che: 
$$|s[u]| < \ell + 1 \le |s[v]|$$
	 - **Se** $\ell = |s[u]|$ **(Mismatch su nodo di ramificazione** $u$**)**: Il carattere $s_l[\ell+1]$ è uno dei caratteri di ramificazione del nodo $u$. Si cerca la posizione di $P[\ell+1]$ tra le etichette degli archi uscenti da $u$. La posizione lessicografica di $P$ si trova immediatamente a sinistra del sottoalbero del figlio corrispondente
	 - **Se** $|s[u]| < \ell + 1 < |s[v]|$ **(Mismatch all'interno dell'arco** $e$**)**: Il mismatch cade a metà dell'arco $e$. Si confrontano i caratteri di mismatch:
		- Se $P[\ell+1] > s_l[\ell+1]$, $P$ si colloca **a destra** del sottoalbero che discende da $e$.
		- Se $P[\ell+1] < s_l[\ell+1]$, $P$ si colloca **a sinistra** del sottoalbero che discende da $e$.

##### Example
We have the pattern $P=bcbabcba$. Let's try to execute the patrictia tree.

![[Pasted image 20261103193354.png|607]]

###### Fase 1
L'algoritmo parte dalla radice e scende nell'albero **senza confrontare le sottostringhe intermedie**, ma controllando solo i caratteri di $P$ che si trovano nelle posizioni di ramificazione specificate dai nodi:
1. **Radice (Nodo** **0****)**:
    - Controlla il carattere di ramificazione alla posizione $0 + 1 = 1$.
    - Il carattere in $P$ è **'b'**
    - L'arco uscente verso destra ha etichetta `'b'` $\rightarrow$ **match**, l'algoritmo scende al nodo `4`.
2. **Nodo** **4**:
    - Controlla il carattere di ramificazione alla posizione $4 + 1 = 5$.
    - Il carattere in $P$ è **'b'**
    - L'arco uscente verso destra ha etichetta `'b'` $\rightarrow$ **match**, l'algoritmo scende al nodo `6`.
3. **Nodo** **6**:
    - Controlla il carattere di ramificazione alla posizione $6 + 1 = 7$.
    - Il carattere in $P$ è **'b'**
    - L'arco uscente verso destra ha etichetta `'b'` $\rightarrow$ **match**, l'algoritmo scende e raggiunge la foglia $s_7 = \text{"bcbcbbba"}$.

###### Fase 2
Una volta raggiunta la foglia candidata $s_7$, l'algoritmo esegue **1 solo accesso I/O a disco** per caricare la stringa reale $s_7 = \text{"bcbcbbba"}$ e la confronta carattere per carattere con $P = \text{"bcbabcba"}$:
- **Confronto esplicito**:
    - $P = \text{"}\mathbf{bcb}\mathbf{a}\text{bcba"}$
    - $s_7 = \text{"}\mathbf{bcb}\mathbf{c}\text{bbba"}$
- **Calcolo del Longest Common Prefix**:
    - Condividono i primi 3 caratteri (`"bcb"`), quindi $\ell = \text{LCP}(P, s_7) = 3$
- **Rilevamento del Mismatch**:
    - Il primo carattere dove differiscono è alla posizione $\ell + 1 = 4$:
        - $P$ = $\text{'a'}$
        - $s_7$ = $\text{'c'}$
###### Fase 3
Ora che l'algoritmo conosce l'esatta posizione del mismatch reale (posizione 4), risale la struttura del Patricia Trie in RAM a partire dalla foglia $s_7$:
1. Cerca l'arco $e = (u, v)$ che attraversa la posizione di mismatch 4, ossia l'arco per cui $|s[u]| < 4 \le |s[v]|$.
2. Questo arco è esattamente quello che collega la **radice (nodo 0)** al **nodo** **4** (infatti $0 < 4 \le 4$).
3. **Determinazione dell'ordine lessicografico**:
    - Confronta i caratteri di mismatch: $P = \text{'a'}$ contro $s_7 = \text{'c'}$.
    - Poiché $\text{'a'} < \text{'c'}$, l'algoritmo conclude che la stringa query $P$ deve essere posizionata **immediatamente a sinistra** del sottoalbero che discende da quell'arco.
# References