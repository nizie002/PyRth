.. _polynomial_long_division:

Polynomial Long-Division
=========================================
A Foster model assigns resistances to time scales. A Cauer model arranges
resistances and heat capacities in sequence from the heated terminal towards
the sink. The conversion constructs a ladder with the same impedance seen
at that terminal. Relating a particular rung to a package layer needs
independent information about the heat path.

.. _worked_cauer_conversion:

Extracting two rungs by hand
----------------------------

Use the :ref:`two-branch example <two_branch_step>`. Each Foster resistance
is 1 K/W, and the time constants are 1 and 3 s. It is convenient to write
the response as a fraction in :math:`s`, the Laplace variable with units of
inverse seconds. One branch has impedance :math:`R/(1+s\tau)`. Add the two
terms over a common denominator:

.. math::

   Z(s)=\frac{1}{1+s}+\frac{1}{1+3s}
       =\frac{2+4s}{1+4s+3s^2}.

At the first Cauer node a heat capacity and the remaining path are in
parallel. Their **admittances** (reciprocals of impedance) add. A capacitor
contributes :math:`sC` to this sum, so take the reciprocal of :math:`Z`.
The leading terms of the division are :math:`3s^2/(4s)=0.75s`.
Subtract that term explicitly:

.. math::

   \frac{1}{Z(s)}-0.75s
    =\frac{1+4s+3s^2-0.75s(2+4s)}{2+4s}
    =\frac{1+2.5s}{2+4s}.

We have extracted the first capacity, 0.75 J/K. Invert the remaining
admittance to return to impedance. The first resistance is in series with
the rest, so its contribution is a constant. Dividing the leading terms
gives :math:`4/2.5=1.6` K/W. Subtracting it leaves

.. math::

   \frac{2+4s}{1+2.5s}-1.6=\frac{0.4}{1+2.5s}.

This last expression is one resistor and capacitor in parallel. Reading
off :math:`R_2'=0.4` K/W and :math:`R_2'C_2'=2.5` s gives
:math:`C_2'=2.5/0.4=6.25` J/K. At steady state the Cauer resistances
add to :math:`1.6+0.4=2` K/W, the same as the two Foster resistances.
The algebra preserves the full impedance during the rise as well.

The general continued fraction
------------------------------

The conversion is an exercise in **network synthesis**: rewrite the Foster
impedance

.. math::
   :label: eq:foster_impedance

   Z(s)=\sum_{i=1}^{n}\frac{R_i}{1+sR_iC_i}

as the Stieltjes continued fraction

.. math::
   :label: eq:stieltjes_fraction

   Z(s)=
   \cfrac{1}{
     sC'_1+
     \cfrac{1}{
       R'_1+
       \cfrac{1}{
         sC'_2+
         \cfrac{1}{
           R'_2+\ddots+
           \cfrac{1}{sC'_n+\cfrac{1}{R'_n}}
         }
       }
     }
   }.


**Polynomial Long-Division algorithm**

The standard procedure extracts the Cauer elements **one at a time** via
repeated polynomial division (Euclid algorithm).

**Notation**

* Foster elements :math:`R_i,\,C_i`
* Cauer elements :math:`R'_k,\,C'_k`
* :math:`Z_k(s)` – remaining impedance after the first *k−1* Cauer pairs
  have been stripped (start with :math:`Z_n(s)=Z(s)`).

**Recursive step**

For each iteration :math:`k = n, n-1, \ldots, 1`:

#. **Split** :math:`Z_k(s)=p_k(s)/q_k(s)` with
   deg :math:`q_k` = deg :math:`p_k` + 1.
#. **Divide**

   .. math::
      :label: eq:division_step

      \frac{q_k(s)}{p_k(s)}
      \;=\;
      sC'_k\;+\;\frac{1}{R'_k}\;+\;\frac{r_k(s)}{p_k(s)}.

   The quotient coefficients give immediately  

   .. math::
      :label: eq:cauer_elements

      C'_k=\text{(coefficient of }s),
      \qquad
      R'_k=\bigl[\text{constant term}\bigr]^{-1}.

#. **Form new impedance**

   .. math::
      :nowrap:
      :label: eq:new_impedance

      \begin{aligned}
      p_{k-1}(s)&=-\,R'_k\,r_k(s),\\
      q_{k-1}(s)&=\dfrac{p_k(s)}{R'_k}+r_k(s),\\
      Z_{k-1}(s)&=\dfrac{p_{k-1}(s)}{q_{k-1}(s)}.
      \end{aligned}

#. **Stop** when :math:`p_0(s)=0`; all Cauer elements have been found.

**Why the division always works**

Because each distinct branch in the Foster sum :eq:`eq:foster_impedance` adds
one real **pole** and (after the first branch) one interlacing **zero**,
deg :math:`q_k` is exactly one higher than deg :math:`p_k` for distinct poles.
Hence the quotient of polynomials always reduces to a *linear* term plus a
remainder, making the extraction of a single RC pair straightforward.

**Numerical considerations**

* **Coefficient growth** – Polynomial coefficients explode rapidly
  (typically beyond 50–100 terms).  Use arbitrary-precision arithmetic once
  double-precision runs out of mantissa bits.
* **Conditioning** – Rescale :math:`s` (e.g. by the dominant time-constant)
  before the first division to keep coefficients near unity.

**When to stop early?**

If only the front section of the structure function is required, terminate
the division once the cumulative resistance exceeds the target layer, but
retain the transformed remainder :math:`Z_{k-1}` as the termination model.

**Summary**

The Foster-to-Cauer transformation is nothing more than **repeated Euclidean
division** of two polynomials whose degrees differ by one.  
Each quotient yields one thermal resistance and one thermal capacitance;
the remainder becomes the dividend of the next step.  Starting from the
positive-real Foster impedance guarantees convergence and keeps every
intermediate network physically meaningful in exact arithmetic.
