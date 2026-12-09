---
Data: 2026-12-08T02:20:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Integer Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Interpolative Coding

This tenchnique can be applied to an **increasing sequence** of **positive integers**. That means we have to change the formulation of our [[Introduction Integer Coding|integer-coding problem]]

> [!NOTE] Problem
> The **Interpolative Coding** solve a problem we we set $S'[i] = \sum_{j=1}^i S[j]$ so every integer of $S'$ is obtained as a prefix sum of integers in $S$

This algorithm is very efficient in space compression whenever $S'$ shoes **clustered** occurrences of integers, that is, sub sequences that are concentrated in small ranges.

The design of this algorithm is **recursive** and proceeds as follows: At each iteration the algorithm process the (uncompressed) subsequence $S'_{l,r}$ and knows **inductively** four parameters relating to it:
- the **left index** $l$ and the **right index $r$** delimiting the subsequence to be encoded
- a **lower bound** $low$ to the lowest value in $S'_{l,r}$ and a **upper bound** $hi$ to the highest value in $S'_{l,r}$ hence
$$low \leq s'_l < \dots < s'_r \leq hi$$
	The values $low$ and $hi$ do not necessarily coincide with $s'_l$ and $s'_r$, they just represent some lower and upper estimates obtained during the recursive calls

The algorithm is initialized with the full sequence $S'[1,n]$ so we have $l=1, r=n, low=s'_1$ and $hi = s'_n$. These four values are stored in the compressed file so that the decoder can read them at the beginning of the decompression phase.

![[Pasted image 20261208234101.png]]

A ogni chiamata ricorsiva:
1. **Scelta dell'elemento mediano:** calcola $m = \left\lfloor \frac{l+r}{2} \right\rfloor$ per codificare $s'_m$.
2. **Calcolo dell'intervallo ammissibile:** poiché gli elementi sono tutti distinti e crescenti, a sinistra di $s'_m$ ci sono $m - l$ elementi $\ge low$ e a destra $r - m$ elementi $\le hi$. Quindi $s'_m$ deve necessariamente cadere nell'intervallo: $$[low + m - l,\;\; hi - r + m]$$
3. **Codifica compatta:** emette in binario la differenza tra $s'_m$ e il suo limite inferiore $(low + m - l)$ usando esattamente $\lceil \log_2 B \rceil$ **bit**, dove $B = hi - low - r + l + 1$ è l'ampiezza dell'intervallo. Dato l'intervallo ammissibile $[a, b] = [low + m - l,\; hi - r + m]$:
	1. **Si trasla il numero a partire da** $a$**:** invece di codificare $x$ direttamente, si calcola lo scarto $x - a$12. Poiché $x \in [a, b]$, questo scarto è sempre un intero compreso tra $0$ e $b - a$2.
	2. **Si calcola quanti bit servono:** nell'intervallo $[a, b]$ ci sono esattamente $B = b - a + 1$ valori possibili12. Per rappresentare un qualsiasi intero tra $0$ e $b - a$ in binario a lunghezza fissa servono quindi: $$k = \lceil \log_2(b - a + 1) \rceil \text{ bit}$$
	3. **Si scrive in binario su** $k$ **bit:** si converte $(x - a)$ in binario usando esattamente $k$ bit (aggiungendo eventuali zeri a sinistra).
	
4. **Chiamate ricorsive:** prosegue in pre-ordine sulle due metà aggiornando i limiti:
    - **Sinistra:** $\langle l,\; m-1,\; low,\; s'_m - 1 \rangle$.
    - **Destra:** $\langle m+1,\; r,\; s'_m + 1,\; hi \rangle$.

**Caso speciale a 0 bit:** se una sottosequenza è completamente densa, ossia ha la forma $(low, low+1, \dots, low+n-1)$, i valori sono obbligati e l'algoritmo **non emette alcun bit**.


**Example**: with $S' = (1,2,3,5,7,9,11,15,18,19,20,21)$

![[Pasted image 20261208234952.png|650]]

# References