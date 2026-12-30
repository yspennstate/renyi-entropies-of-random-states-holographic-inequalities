## Programs

Python 3 with numpy, scipy and matplotlib. Run from this folder, for example `python finite_orders.py`. Some searches take hours.

- `finite_orders.py`: Which integer orders p have a concave slope for every dimension D >= 1/dmax?
- `finite_orders_check.py`: Independent checks for finite_orders.py, and the cases it does not cover.
- `finite_orders_direct.py`: Direct exact test of orders 2..44: monogamy and subadditivity for four systems of many dimensions.
- `noisy_fig.py`: Figure: monogamy of mutual information of four noisy qubits, and what the pure state shortcut gives.
- `qubits_real_order.py`: Four qubits at real order p. E Tr W^p for an a x b complex Gaussian matrix, continued in p: (1/p) sum_{j=1}^{a} (-1)^(j-1) G(a-j+1+p) G(b-j+1+p) / (G(a-j+1) G(b-j+1) (j-1)! G(p-j+1)), E Tr rho^p = that * G(ab) / G(ab+p). Checked against sampled states, then monogamy and subadditivity are scanned over p.
- `refined_above_one.py`: Does F(x)/x stay concave for the refined curve when p > 1?
- `refined_below_one.py`: Refined entropies for 0 < p <= 1 at large dimension.
- `refined_below_one_check.py`: Independent numerical checks of each step for the refined entropies with 0 < p < 1.
- `refined_below_one_proof.py`: Two checks behind the proof for 0 < p < 1.
- `refined_mmi.py`: Monogamy of mutual information for refined Renyi entropies of random states.
- `refined_renyi.py`: Refined Renyi entropy p^2 d/dp ((p-1) S_p / p) of a random state at large dimension.
- `refined_thresholds.py`: First order at which the refined large dimension curve fails the size only test for n equal qudits.
- `renyi_below_one.py`: Orders 0 < p < 1: check each step of the barrier argument.
- `renyi_certificate.py`: Exact proof that four random qubits satisfy monogamy of mutual information for the order-p entropies of the average moment exactly when p <= 44. Integer and rational arithmetic only.
- `renyi_dims_check.py`: -ln of the average purity of a random state, parties of any dimensions: S(a) = ln((D+1)/(a+D/a)). In x = ln a its derivative is tanh(ln D / 2 - x), concave up to the middle, so it should be holographic. Check monogamy over many dimension choices.
- `renyi_figs.py`: Figures of the paper on the Renyi entropies of random states. Run: python renyi_figs.py [name ...]
- `renyi_finite.py`: (1) Exact finite dimension, orders 4..30: moments from the Haagerup-Thorbjornsen recursion (p+2) C(p+1) = (2p+1)(a+b) C(p) + (p-1)(p^2 - (a-b)^2) C(p-1), as exact polynomials in a, b. With ab = D, a = sqrt(D) e^-y, the test is g >= 0, g' >= 0, g'' <= 0 for y >= 0, g = d/dy ln C / (p-1). (2) Large dimensions, non-integer order n > 0: the moment as 2F1(1-n, -n; 2; e^-2y).
- `renyi_orders.py`: Which Renyi orders of the average moment are holographic for all dimensions?
- `renyi_qubits.py`: Monogamy of mutual information for the order-p Renyi entropy of the average moment of n random qubits.
- `renyi_sign.py`: Mixed differences of the Renyi entropy of eigenstates in two momentum occupations, all states.

Programs that need an input file or a number take it on the command line; the docstring of each says which.
