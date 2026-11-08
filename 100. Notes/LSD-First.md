---
Data: 2026-11-01T21:15:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[String Sorting]]"
Area:
---
# LSD-First

This algorithm sort digit by digit starting from the least significant one ans using a **stable** sorter as a black box

> [!NOTE] Definition
> We call a **stable** sort if and only if equal keys maintain in the final sorted order the one they had in the input.

In ower case we use **Counting Sort** and we assume that all strings have the same length $L$ (if not they are logically padded at their front with a special digit which is assumed to be smaller than any other alphabet)

The logic is that:
1. The algorithm consists of $L$ phases, say $i = 1, 2, \dots, L$.
2. In each phase we stably sort all strings according to their $i-th$ least significant digit
	1. **Scansione per il conteggio (**$O(n)$**):** L'algoritmo legge uno per uno i caratteri correnti delle $n$ stringhe per incrementare il relativo contatore nell'array delle frequenze.
	2. **Piazzamento nell'array di output (**$O(n)$**):** Dopo aver calcolato le posizioni di inserimento, l'algoritmo ri-scansiona i dati di input per posizionare ciascuna delle $n$ stringhe nell'array di destinazione finale in modo **stabile** (cioè preservando l'ordine relativo precedente).


![[Pasted image 20261101223535.png|561]]

Each phase produces a new sorted string order which deploys the order in the input sequence, obtained from the previous phases, to resolved the ordering of the strings that show equal digits in the currently compared position $i$

The **time complexity** can be easy estimated as $L$ times the cost of executing `COUNTING-SORT` over the $n$ integer digits, hence it is $O(L(n+\sigma))$ (with a range of digits that can be $\{0, 1, \dots, \sigma-1\}$)

> [!success] Proof
> To prove the **correctness**:
> 1. let's assume to have $\alpha$ and $\beta$ two strings of $S$
> 2. assume that $\alpha < \beta$ according to their lexicographic order
> 
> Since we assumed that $S$'s strings have the same length $\Longrightarrow$ we can decompose these two strings into three parts:
> $$
> \alpha = \gamma a \alpha_1 \text{ and } \beta = \gamma b \beta_1
> $$
> where we have:
> - $\gamma$ is the longest common prefix between $\alpha$ and $\beta$
> - $a < b$ are the first mismatch characters
> - $\alpha_1$ and $\beta_1$ are the two remaining suffices (which may be empty)
> 
> So the three parts are: $\gamma, \alpha_1$ and $\beta_1$. 
> 1. Since the algorithm starts from the least significant digit, it starts comparing digits in $\alpha_1$ and $\beta_1$
> 2. We do not care about the ordering after the first $|\alpha_1| < |\beta_1|$ phases, because in the immediately following phase $\alpha$ and $\beta$ are sorted in accordance to characters $a$ and $b$
> 3. Since $a < b$ this sorting places $\alpha$ before $\beta$ 
> 4. All other $|\gamma|$  sorting steps will compare the digits falling in $\gamma$ which are equal in both strings, so their order will no change for `COUNTING-SORT` property
> 
> So, at the end, we will correctly have $\alpha < \beta$, since this holds for any pair of strings in $S$ the **LSD-FIrst** will be lexicographical ordered.

An important fact of this algorithm is that: **longer the group of digits that LSD sort, larger the time complexity of a phase is, but the smaller the number of phases is.**

So we can analyse this trade-off. To do that we assume that the strings in $S$ are binary and have an equal length of $b$ bits. So we have:
$$
N\log \sigma = bn
$$

> [!success] Theorem
> LSD-First RadixSort takes $\Theta(\frac{b}{r}(n + 2^r))$ time and $O(nb) = O(N\log \sigma)$ space to sort $n$ strings of $b$ bits each. Here $r \leq b$ is a positive integer fixed in advace.

> [!success] Proof
> To proof this complexity we have to:
> 1. Decompose each string into $g = \frac{b}{r}$ groups of $r$ bits each
> 2. Each phase will order the strings according to a group of $r$ bits
> 
> Hence `COUNTING-SORT` is asked to order $n$ integers between $0$ and $2^r - 1$ (extremes included), it will takes $O(n + 2^t)$ time. As there are $g$ phases, the total time is:
> $$
> O(g(n + 2^r)) = O(\frac{b}{r}(n + 2^r))
> $$
> 

Given $n$ and $b$, we need to choose a proper value for $r$ such that the time complexity is minimized. 
1. Since the `COUTING-SORT` uses $O(n+2^r)$ time to sort each group of $r$ digits, it is useless to use groups shorter than $\log n$, given that $O(n)$ time has to be paid in any case. This because: Vogliamo scegliere $r$ nell'intervallo $[1, b]$ per **minimizzare $T(n, b, r)$**:
	- **Se** $r < \log_2 n$ (es. $r = 1$ bit alla volta):
	    - Ciascuna fase costa poco ($O(n + 2^1) = O(n)$), ma facciamo **troppe fasi** ($b$ fasi).
	    - Il costo complessivo diventa $O(b \cdot n)$.
	- **Se** $r > \log_2 n$ (es. $r = 2 \log_2 n$):
	    - Riduciamo il numero di fasi ($\frac{b}{2\log_2 n}$), ma il costo di ogni singola fase **esplode** a causa dell'array dei bucket: $$n + 2^{2\log_2 n} = n + n^2 = O(n^2)$$
	    - Il costo totale diventa $O\left(\frac{b}{2\log_2 n} \cdot n^2\right)$, che è molto peggiore.
	
2. So we have to choose $s$ in the interval $[\log n, b]$. A $r$ grows larger than $\log n$ the time complexity in the theorem above also increases because of the ratio $2^r / r$. So the best choise is:
$$
r = \Theta(\log n)
$$
	and the final time complexity is $$O\bigg(\frac{bn}{\log n}\bigg)$$
# References