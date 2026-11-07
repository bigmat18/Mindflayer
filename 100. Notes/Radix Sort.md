---
Data: 2026-11-01T21:07:00
Tags:
  - note
  - youngling
Connection:
  - "[[Algorithm Engineering]]"
  - "[[String Sorting]]"
Area:
  - "[[Master's Degree.base]]"
---
# Radix Sort

One of the best algorithm for [[String Sorting Problem]] is the **Radix Sort**, first of all we need to applay the **Naming Porcess**. In consists into:
- look at strings as **sequence of charachters** draws from an integer alphabet ${0, 1, 2, \dots, \sigma - 1}$. This can be done:
	- sorting in advance che characters occurring in S
	- asign to each of them an integer in that range

This process takes $O(N\log \sigma)$ time because we can use a [[Binary Search]] tree built over at most $\sigma$ distinct characters occurring in $S$.

From here we can devise two main variants of this algorithm:
- **MSD-first** processes the strings rightward starting from the most significant digit
- **LSD-first** processes the strings leftward staring from the least significant digit.

### [[MSD-First (Uncompacted Tries)]]
### [[LSD-First]]
# References