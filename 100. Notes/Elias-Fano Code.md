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
# Elias-Fano Code

This algorithm, unlike [[Interpolative Coding]], provides a space occupancy that does not depend on the distribution of the input data, and, more importantly, can be indexed (by a proper data structures) in order to efficiently access the encoded integers randomly. This feature has pro and cons:
- **Pro**: it's positive in the context of storing inverted lists of search engines and adjacency lists of large graphs
- **Cons**: it's negative whenever integers are **clustered** and space is a main concern of the underlying application.

Elias-Fano works on a **monotonically increasing** sequence $S' = s'_1, \dots, s'_n$ with $s'_i < s'_{i+1}$. To explain the algorithm let's assume:
- the size of the universe $u = s'_n + 1$ 
- And that each integer $s'_i$ represented in binary with $b = \lceil \log_2 u \rceil$

We partition the binary representation of $s'_i$ into two block:
- **Parte bassa** $L(s'_i)$: i $l = \lceil \log_2(u/n) \rceil$ bit meno significativi (a destra).
- **Parte alta** $H(s'_i)$: i restanti $h = b - l$ bit più significativi (a sinistra).

The algorithm then consists of two binary sequences:
- **Array** $L$ **(bit bassi):** concatena semplicemente in ordine tutti i blocchi $L(s'_i)$ per $i = 1, \dots, n$, occupando esattamente $$n \cdot l = n\lceil \log_2(u/n) \rceil \text{ bits}$$
- **Array** $H$ **(bit alti a bucket)**: itera su tutte le $2^h$ possibili configurazioni di $h$ bit (i _bucket_, da $j = 0$ a $2^h - 1$) e codifica in **unario negato** ($1^x 0$) quanti elementi $x$ cadono in ciascun bucket. Un bucket vuoto è codificato con `0`.

**Example**: $S' = 1,4,7,18,24,26,30,31$

![[Pasted image 20261209001819.png]]

Consideriamo $S' = (1, 4, 7, 18, 24, 26, 30, 31)$ con $n = 8$ e $u = 32$ ($b = 5$ bit, $l = \lceil \log_2(32/8) \rceil = 2$, $h = 3$):

- Scomponendo i numeri in `(parte alta | parte bassa)`: 
	- `1` $\to$ `000|01`
	- `4` $\to$ `001|00`
	- `7` $\to$ `001|11`
	- `18` $\to$ `100|10`
	- `24` $\to$ `110|00`
	- `26` $\to$ `110|10`
	- `30` $\to$ `111|10`
	- `31` $\to$ `111|11`

- $L$ (16 bit): `01 00 11 10 00 10 10 11`.
- $H$ (16 bit): i conteggi per i bucket da `000` a `111` sono `1, 2, 0, 0, 1, 0, 2, 2`9, che in unario negato diventano **10 110 0 0 10 0 110 110**.

**Decoding** the Elias-Fano code is easy: just reverse the process we followed to encode $S'$
- Select groups of bits from L to form the least significant part of the integers of $S'$. Actually, the i-th group provides the least significant bits of $S'$. 
- For the h most significant bits of $s'_i$ we iterate over the binary sequence H and, if the i-th bit set to 1 belongs to the j-th negative unary sequence.
- then we encode $j$ in binary using h bits. 

Regarding the bit complexity:

> [!success] Theorem
> The **Elias-Fano** encoding of a monotonically increasing sequence of $n$ integers in the range $[0,u)$ rakes less than  $2n + n \lceil \log_2 \frac{u}{n} \rceil$ bits, regardless of their distribution. Compressing and decompressing that integer sequence takes $O(n)$ time. The space bound is almost optimal if the integers are uniformly distributed in $[0,u)$; to be precise, this encoding takes less than two bits per integer in addition to the optimal encoding of $\lceil \log_2 (u/n)\rceil$ bits

The most interesting property of the Elias-Fano code is that it can be augmented with proper data structures to efficiently support the following two operations:

- `Access(i)` in $O(1)$: restituisce l'$i$-esimo elemento $S'_i$ concatenando parte alta e parte bassa:
    - I $l$ bit bassi si leggono direttamente accedendo al blocco $L[i]$.
    - I $h$ bit alti corrispondono all'indice del bucket che contiene l'$i$-esimo `1` in $H$: basta calcolare **Select_1(i, H) - i** (che conta quanti `0` precedono quell'`1`) e scriverlo in binario su $h$ bit.

- `NextGEQ(x)` in $O(\log(u/n))$: restituisce il più piccolo elemento $S'_i \ge x$:
    - Estraendo i $h$ bit alti $v_h$ di $x$, si individua il bucket corrispondente in $H$ tra le posizioni $p = \text{Select}_0(v_h) + 1$ (o $0$ se $v_h = 0$) e $q = \text{Select}_0(v_h + 1)$.
    - Se il bucket è vuoto ($H[p] = 0$), la risposta è il primo elemento del bucket non vuoto successivo, di rango $i = p - v_h$, recuperato con `Access(i)`.
    - Se il bucket non è vuoto, si esegue una **ricerca binaria** tramite `Access` sugli elementi del bucket (che sono al più $2^l = \Theta(u/n)$) in tempo $O(\min\{\log n, \log(u/n)\})$.
# References