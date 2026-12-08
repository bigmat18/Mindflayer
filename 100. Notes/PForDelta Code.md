---
Data: 2026-12-08T01:30:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Integer Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# PForDelta Code

This method for compressing integers supports extremely fast decompression and achieves a small size in the compressed output whenever $S$'s integers follow a **[[Variabili Aleatorie Notevoli#Variabile Gaussiana|Gaussian Distribution]]**.

- Let's assume that most of $S$'s integers fall in an interval $[base, base + 2^b - 2]$.
- We translate the integers in the new interval $[0, 2^b - 2]$ in order to encode them in $b$ bits
- the other integers outside this range are called **exceptions**, they are represented in the compressed list with a **escape symbol** and stored in a separate list using a fixed-size representation of $w$ bits
- The **escape symbol** can be encoded in binary using the $b$ bits representing the configuration $2^b - 1$ which is not part of the range of the encodable integers

The **good property** of this code is that all integers in $S$ are encoded in fixed length, either $b$ bits or $w + b$ bits, so they can be decoded fast and possibly in parallel by packing a few of them in a memory word

**Example**: Consideriamo la sequenza $S = (1, 2, 10, 16, 2, 6, 0, 5, 22, 2)$ con **b = 3** e **base = 0**:
- L'intervallo codificabile su 3 bit è $[0, 2^3 - 2] =$, mentre l'escape è $2^3 - 1 = 7 = \texttt{111}_2$.
- I numeri normali vengono scritti direttamente su 3 bit (`1` $\to$ `001`, `2` $\to$ `010`, `6` $\to$ `110`, `0` $\to$ `000`, `5` $\to$ `101`), mentre `10`, `16` e `22` ricevono l'escape `111` e finiscono nella lista separata delle eccezioni:
    - **Lista principale (3 bit ciascuno):** `001 010 111 111 010 110 000 101 111 010`
    - **Lista eccezioni (**$w$ **bit ciascuno):** `10, 16, 22`

![[Pasted image 20261208020434.png|514]]

An important aspect is the **trade-off of $b$**:
- aumentare $b$ riduce il numero di eccezioni (costose, perché occupano $b+w$ bit), ma spreca bit se i numeri sono piccoli; diminuire $b$ risparmia spazio sui numeri piccoli ma genera più eccezioni
- **Come si sceglie** $b$**:**
	- **Regola pratica (90/10):** si sceglie $b$ in modo che circa il **90%** degli interi rientri in $[base, base + 2^b - 2]$ e solo il **10%** finisca nelle eccezioni5more_horiz.
	- **Programmazione dinamica:** si calcola il valore massimo di $b$ che soddisfa un determinato rapporto di compressione, massimizzando così la velocità di decompressione entro il vincolo di spazio


# References