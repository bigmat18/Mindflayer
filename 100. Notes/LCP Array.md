---
Data: 2026-11-03T23:57:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Substring Search]]"
Area:
  - "[[Master's Degree.base]]"
---
# LCP Array

Mentre il **[[Suffix Array]]** ($SA$) contiene gli indici di partenza dei suffissi del testo ordinati alfabeticamente, la cella $LCP[i]$ memorizza la **lunghezza del più lungo prefisso comune** condiviso tra due suffissi **adiacenti** nel Suffix Array:
$$LCP[i] = \text{LCP}(T[SA[i]..n], T[SA[i+1]..n])$$
**Example**: Se nel Suffix Array due suffissi consecutivi sono:
- $SA[i] \rightarrow$ `"sissippi$"`
- $SA[i+1] \rightarrow$ `"sissippi$"`
Il loro prefisso comune più lungo è `"sissippi"` (lungo 8 caratteri), quindi $LCP[i] = 8$.


Construction of the **longest-common-prefix** array for [[Suffix Array]] (the `lcp[1, n-1]`) seems simple and efficient:
1. Scan the $n-1$ contiguous pairs of text suffixes in $SA$
2. Compare them by character

This would take:
$$
\Theta(\sum_{i=1}^{n-1} (lcp[i] + 1)) = \Theta(\sum_{i=1}^{n-1} (i+1)) = \Theta(n^2)
$$
where the $+1$ comes from the comparison o the mismatched character between $SA[i]$ and $SA[i+1]$. This time bound can be $\Theta(n^2)$ for some pathological inputs.

### Kasai Algorithm
This algorithm help to reduce the time complexity to **linear time**, the idea is: scans the text suffixes from left to right in the order that they appear in the text $T$ ($T[1 \dots n], T[2 \dots n], \dots, T[n \dots n]$) instead of the lexiographic order in SA

**Proprietà chiave (Invariante):** Consideriamo un suffisso $suff_{i-1} = T[i-1 \dots n]$ ed esaminiamo il valore del suo LCP calcolato al passo precedente, che chiamiamo $h = lcp[p-1]$:
1. Se $h > 0$, significa che $suff_{i-1}$ e il suo precedente nel $SA$ condividono i primi $h$ caratteri.
2. Se rimuoviamo il primo carattere da entrambi i suffissi, otteniamo il suffisso successivo $suff_i = T[i \dots n]$ e un secondo suffisso che condividono **almeno** $h - 1$ **caratteri**.
3. Anche se $suff_i$ e il suo nuovo precedente nel $SA$ ($SA[q-1]$) non sono necessariamente i medesimi del passo precedente, le proprietà dell'ordinamento lessicografico garantiscono che il loro LCP non può essere inferiore a $h - 1$:
$$lcp[q-1] \ge \max\{h - 1, 0\}$$
Grazie a questa disuguaglianza, quando calcoliamo l'LCP per il suffisso $suff_i$, **non dobbiamo ripartire da zero**, ma possiamo saltare direttamente i primi $h - 1$ caratteri e iniziare il confronto a partire dall'offset $h - 1$.


![[Pasted image 20261104004422.png|532]]

The **Time Complexity** is linear $O(n)$ because at each interation of the for loop the value $h$ is decremented at most $1$ unit, so, in the end of the execution, $h$ can be decreased at most $n$ times. 

**Example**: To understand why $lcp[q-1] \ge lcp[p-1] - 1$, let's trace the relation between two consecutive text suffixes:
1. **Consider two consecutive suffixes in the text** $T$: 
$$
suff_{i-1} = T[i-1 \dots n] \quad \text{and} \quad suff_i = T[i \dots n]
$$
	Let $p$ and $q$ be their respective positions (ranks) in the Suffix Array $SA$: 
$$
	SA[p] = i-1 \implies T[SA[p] \dots n] = suff_{i-1}
$$
$$
	SA[q] = i \implies T[SA[q] \dots n] = suff_i
	$$
2. **Predecessor of** $suff_{i-1}$ **in** $SA$: Let $SA[p-1] = j-1$ be the suffix that immediately precedes $suff_{i-1}$ in lexicographical order: 
$$
suff_{j-1} = T[j-1 \dots n] 
$$
	Assume we know inductively the value of $lcp[p-1]$, which stores the length of the longest common prefix between $SA[p-1]$ and $SA[p]$: 
$$
	lcp[p-1] = \text{LCP}(suff_{j-1}, suff_{i-1})
$$
3. **Predecessor of** $suff_i$ **in** $SA$: Similarly, let $SA[q-1] = k$ be the text suffix $suff_k = T[k \dots n]$ that lexicographically precedes $suff_i$ in $SA$. By definition, the entry $lcp[q-1]$ stores their longest common prefix: 
$$
lcp[q-1] = \text{LCP}(suff_k, suff_i)
$$

![[Pasted image 20261104005658.png|365]]

Some conclusion:
- **Stripping the first character**: If $lcp[p-1] > 0$, dropping the first character from both $suff_{j-1}$ (`abcdef...`) and $suff_{i-1}$ (`abchi...`) yields $suff_j$ (`bcdef...`) and $suff_i$ (`bchi...`). These two suffixes preserve their relative lexicographical order ($suff_j < suff_i$) and share a common prefix of length $lcp[p-1] - 1$.

- **Bounding** $lcp[q-1]$: In $SA$, $suff_j$ occurs somewhere before $suff_i$ (at a position $< q$). Since $suff_k$ is the **immediate predecessor** of $suff_i$ in $SA$ (at position $q-1$), $suff_k$ lies between $suff_j$ and $suff_i$: 
$$
suff_j \le suff_k < suff_i
$$
	Therefore, $suff_k$ must share **at least as many matching characters** with $suff_i$ as $suff_j$ does:
$$
 lcp[q-1] = \text{LCP}(suff_k, suff_i) \ge \text{LCP}(suff_j, suff_i) = lcp[p-1] - 1
$$
	Hence, we derive the fundamental inequality used by Kasai's algorithm: 
$$
 lcp[q-1] \ge \max\{lcp[p-1] - 1, ; 0\}
$$
# References