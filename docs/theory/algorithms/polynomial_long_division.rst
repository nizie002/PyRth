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
contributes :math:`sC'_1`. Call the impedance after the first series
resistor :math:`Z_\mathrm{tail}`. The connections at this node give

.. math::

   \frac{1}{Z(s)}=sC'_1+\frac{1}{R'_1+Z_\mathrm{tail}(s)}.

Why divide the *leading* polynomial terms? As :math:`s` increases along
the positive real axis, the tail's shunt capacitor has impedance
:math:`1/(sC'_2)` tending to zero. The tail impedance therefore tends
to zero too. The path through the resistor contributes a finite
:math:`1/R'_1` to the admittance. Only the first capacitor supplies a
term growing in proportion to :math:`s`. In the example, that term is
:math:`3s^2/(4s)=0.75s`. Subtract it:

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

as a continued fraction. The first pair looks into the second pair,
which looks into the third, and so on. Let :math:`Z_k` be the impedance
looking into rung :math:`k`. Applying the same parallel and series rules
at each node gives the Stieltjes continued fraction in recursive form:

.. math::
   :label: eq:stieltjes_fraction

   Z_k(s)=\frac{1}{sC'_k+1/(R'_k+Z_{k+1}(s))},\qquad
   Z_1=Z,\quad Z_{n+1}=0.

The last rung sees the fixed-temperature sink. Setting :math:`Z_{n+1}=0`
there leaves a resistor and capacitor in parallel, as in the worked example.

**Polynomial Long-Division algorithm**

The standard procedure extracts the Cauer elements **one at a time** via
repeated polynomial division (Euclid algorithm).

**Notation**

* Foster elements :math:`R_i,\,C_i`
* Cauer elements :math:`R'_k,\,C'_k`
* :math:`Z_k(s)` – remaining impedance after the first *k−1* Cauer pairs
  have been stripped (start with :math:`Z_1(s)=Z(s)`).

**Recursive step**

For each iteration :math:`k = 1, 2, \ldots, n`, starting at the heated terminal:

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

#. **Remove the extracted pair.** Call the admittance left after removing
   the capacitor :math:`Y=q_k/p_k-sC'_k=1/R'_k+r_k/p_k`, where :math:`r_k`
   is the polynomial remainder. Invert it and subtract the series resistor:

   .. math::

      Z_{k+1}=\frac{1}{Y}-R'_k
             =\frac{p_k}{p_k/R'_k+r_k}-R'_k
             =\frac{-R'_k r_k}{p_k/R'_k+r_k}.

   Reading off the numerator and denominator gives

   .. math::
      :nowrap:
      :label: eq:new_impedance

      \begin{aligned}
      p_{k+1}(s)&=-\,R'_k\,r_k(s),\\
      q_{k+1}(s)&=\dfrac{p_k(s)}{R'_k}+r_k(s),\\
      Z_{k+1}(s)&=\dfrac{p_{k+1}(s)}{q_{k+1}(s)}.
      \end{aligned}

#. **Stop** when :math:`p_{k+1}(s)=0`; all Cauer elements have been found.

**Why the division always works**

The first quotient is linear because a sum of :math:`m` distinct
Foster terms has denominator degree :math:`m` and decays as
:math:`1/s`. To show that the same degree relation holds at the next
step, write the current impedance as :math:`Z_k(s)=\sum_i w_i/(s+p_i)`
with positive weights :math:`w_i` and rates :math:`p_i`. Put
:math:`S_0=\sum_i w_i` and :math:`S_1=\sum_i w_i p_i`. Expanding at
large positive :math:`s` gives

.. math::

   Z_k(s)=\frac{S_0}{s}-\frac{S_1}{s^2}+\mathcal O(s^{-3}),\qquad
   \frac{1}{Z_k(s)}=\frac{s}{S_0}+\frac{S_1}{S_0^2}+\mathcal O(s^{-1}).

Thus the extracted capacity is :math:`1/S_0` and the extracted
conductance :math:`g=S_1/S_0^2` is positive. For :math:`m>1`,
:math:`Z_k` decreases from positive to negative infinity between each
pair of adjacent poles, since its derivative is strictly negative.
It has one simple zero in each gap. At those zeros, :math:`1/Z_k`
has negative residues :math:`1/Z_k'(s)`. Therefore the remaining
admittance :math:`Y=1/Z_k-s/S_0` is a constant :math:`g` plus
:math:`m-1` simple terms with negative residues. Its derivative is
positive away from its poles. It crosses zero between successive poles
and once between its last pole and :math:`s=0`, where
:math:`Y(0)=1/Z_k(0)>0`.

The next impedance :math:`Z_{k+1}=1/Y-1/g` then has :math:`m-1`
negative poles and positive residues :math:`1/Y'(s)`. Its constant
part vanishes, so it has the same Foster form with one fewer term.
For :math:`m=1`, :math:`Y=g` is constant and the next impedance is
zero. This is why the division removes one positive RC pair at a time.

Branches with exactly the same time constant share the same denominator
:math:`1+s\tau`. PyRth adds their resistances before building the
polynomials, representing the common pole with one term.

**Numerical considerations**

* **Coefficient growth** – Polynomial coefficients explode rapidly
  (typically beyond 50–100 terms).  Use arbitrary-precision arithmetic once
  double-precision runs out of mantissa bits.
* **Conditioning** – Rescale :math:`s` (e.g. by the dominant time-constant)
  before the first division to keep coefficients near unity.

**When to stop early?**

If only the front section of the structure function is required, terminate
the division once the cumulative resistance exceeds the target layer, but
retain the transformed remainder :math:`Z_{k+1}` as the termination model.

**Summary**

The Foster-to-Cauer transformation is nothing more than **repeated Euclidean
division** of two polynomials whose degrees differ by one.  
Each quotient yields one thermal resistance and one thermal capacitance;
the remainder becomes the dividend of the next step.  Starting from the
positive-real Foster impedance guarantees convergence and keeps every
intermediate network physically meaningful in exact arithmetic.
