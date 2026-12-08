---
Data: 2026-12-08T01:17:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[Integer Coding]]"
Area:
  - "[[Master's Degree.base]]"
---
# Rice Code

There are situations in which integers are concentrated around some value, different from zero. In this case, the larger this value is, the worse the performance of $\gamma$- and $\delta$-codes. 

In this situations Rice coding becomes advantageous both in compression ratio and decoding speed. It's special feature is being a **parametric code** that means that depends on a positive integer $k$, which may be fixed according to the distribution of the integers in the set $S$.

The Rice Code $R_k(x)$ of a integer $x > 0$, given a parameter $k$, consists of two parts:
1. The quotient $q = \lceil \frac{x-1}{2^k}\rceil$
2. And the remainder $r = x - 1 - 2^k q$

> [!NOTE] Note
> **Scegliere la "scala" giusta:** impostando $k$ in modo che $2^k$ sia vicino alla media dei dati (per una distribuzione geometrica, $2^k \simeq 0.69 \times \text{mean}(S)$), il quoziente $q$ diventa **piccolissimo**. Così la parte unaria (lenta da decodificare) resta cortissima.

We subtract 1 in the quotient and the remainder in order to transform a strictly positive integer sequence into a 0-based  one. For sequence $x \geq 0$ there is no need to perform this bustraction

![[Pasted image 20261208012316.png]]

The final length is structured as follow:
1. the quotient is stored in unary using $q+1$ bits (the +1 is needed because $q$ may be 0)
2. the remainder $r$ is in the range $[0, 2^k)$ and thus it is stored in binary using $k$ bits, denoted with $B_k(r)$

This means that the quotient is encoded in variable length, whereas the remainder is encoded in fixed length. So the final total length is $\left\lfloor \frac{x - 1}{2^k} \right\rfloor + 1 + k$

# References