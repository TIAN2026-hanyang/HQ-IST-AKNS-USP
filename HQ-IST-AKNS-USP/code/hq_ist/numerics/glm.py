"""Matrix-free Nyström GLM with low-rank reflectionless preconditioning."""

import numpy as np


class FastGLM:
    """The columns of each input/output batch correspond to physical sites."""

    def __init__(self, continuum_basis, discrete_basis, weights, continuum_coeff, discrete_coeff):
        self._continuum = np.asarray(continuum_basis, dtype=complex)
        self._discrete = np.asarray(discrete_basis, dtype=complex)
        self._continuum_bar = self._continuum.conj()
        self._discrete_bar = self._discrete.conj()
        self._weights = np.asarray(weights, dtype=float)[:, None]
        self._continuum_coeff = np.asarray(continuum_coeff, dtype=complex)
        self._discrete_coeff = np.asarray(discrete_coeff, dtype=complex)
        self._continuum_coeff_bar = self._continuum_coeff.conj()
        self._discrete_coeff_bar = self._discrete_coeff.conj()
        self.n, self.rank = self._discrete.shape
        self.sites = self._continuum_coeff.shape[1]
        if (self._continuum.shape != (self.n, self._continuum_coeff.shape[0])
            or self._discrete_coeff.shape != (self.rank, self.sites)
            or self._weights.shape != (self.n, 1)):
            raise ValueError('Incompatible GLM quadrature and coefficient arrays.')
        if not all(np.isfinite(a).all() for a in (
            self._continuum, self._discrete, self._weights,
            self._continuum_coeff, self._discrete_coeff,
        )):
            raise ValueError('GLM input arrays must be finite.')

        # A_d = I+UV. Only the (2r)-dimensional matrix I+VU is inverted.
        gram = self._discrete_bar.T @ (self._weights * self._discrete)
        r = self.rank
        self._small = np.broadcast_to(np.eye(2 * r, dtype=complex), (self.sites, 2 * r, 2 * r)).copy()
        self._small[:, :r, r:] = -self._discrete_coeff.T[:, :, None] * gram.conj()
        self._small[:, r:, :r] = self._discrete_coeff_bar.T[:, :, None] * gram
        self._small_adjoint = self._small.conj().transpose(0, 2, 1)

        f_cont = self._continuum @ self._continuum_coeff
        f_poles = self._discrete @ self._discrete_coeff
        self.rhs = np.concatenate((np.zeros_like(f_cont), -(f_cont + f_poles).conj()))
        self._continuum_rhs = np.concatenate((np.zeros_like(f_cont), -f_cont.conj()))
        self.effective_rhs = self._precondition(self._continuum_rhs)
        if r:
            # The pole RHS lies in the range of U. Apply (I+UV)^-1 U as
            # U(I+VU)^-1 to avoid subtracting nearly equal large pole terms.
            pole_rhs = np.concatenate((np.zeros_like(self._discrete_coeff), -self._discrete_coeff_bar))
            solved = np.linalg.solve(self._small, pole_rhs.T[..., None])[:, :, 0].T
            self._effective_pole_rhs = np.concatenate((
                self._discrete @ solved[:r], self._discrete_bar @ solved[r:],
            ))
            self.effective_rhs += self._effective_pole_rhs
        else:
            self._effective_pole_rhs = np.zeros_like(self.rhs)

    def _coupling(self, z, basis, basis_bar, coeff, coeff_bar, adjoint=False):
        upper, lower = z[:self.n], z[self.n:]
        if adjoint:
            return np.concatenate((
                self._weights * (basis @ (coeff * (basis.T @ lower))),
                -self._weights * (basis_bar @ (coeff_bar * (basis_bar.T @ upper))),
            ))
        return np.concatenate((
            -(basis @ (coeff * (basis.T @ (self._weights * lower)))),
            basis_bar @ (coeff_bar * (basis_bar.T @ (self._weights * upper))),
        ))

    def _precondition(self, z, adjoint=False):
        if self.rank == 0:
            return z
        r = self.rank
        p = self._discrete
        pbar = self._discrete_bar
        c = self._discrete_coeff
        cbar = self._discrete_coeff_bar
        upper, lower = z[:self.n], z[self.n:]
        if adjoint:
            projection = np.concatenate((pbar.T @ upper, p.T @ lower))
            solved = np.linalg.solve(self._small_adjoint, projection.T[..., None])[:, :, 0].T
            return z - np.concatenate((
                self._weights * (p @ (c * solved[r:])),
                -self._weights * (pbar @ (cbar * solved[:r])),
            ))
        projection = np.concatenate((
            -c * (p.T @ (self._weights * lower)),
            cbar * (pbar.T @ (self._weights * upper)),
        ))
        solved = np.linalg.solve(self._small, projection.T[..., None])[:, :, 0].T
        return z - np.concatenate((p @ solved[:r], pbar @ solved[r:]))

    def _continuous_coupling(self, z, adjoint=False):
        return self._coupling(z, self._continuum, self._continuum_bar,
                              self._continuum_coeff, self._continuum_coeff_bar, adjoint)

    def apply_original(self, z):
        return z + self._continuous_coupling(z) + self._coupling(
            z, self._discrete, self._discrete_bar,
            self._discrete_coeff, self._discrete_coeff_bar,
        )

    def apply_effective(self, z):
        return z + self._precondition(self._continuous_coupling(z))

    def apply_effective_adjoint(self, z):
        return z + self._continuous_coupling(self._precondition(z, adjoint=True), adjoint=True)

    def effective_deviation_bounds(self):
        """Upper-bound ||A_eff-I||_2 at every site without assembling A_eff."""
        e = self._continuum
        right = e.T * self._weights.T
        gram = (self._continuum_bar.T @ e) * (right @ right.conj().T).T
        c = self._continuum_coeff
        frobenius_squared = np.einsum('ix,ij,jx->x', self._continuum_coeff_bar, gram, c,
                                       optimize=True).real
        # Both off-diagonal blocks have the same spectral norm. Its Frobenius
        # bound therefore needs only one of the blocks.
        coupling_bound = np.sqrt(np.maximum(frobenius_squared, 0))
        if self.rank == 0:
            return coupling_bound

        # A_d^{-1} is identity outside the joint range of U and V^H. The
        # upper block of that range is spanned by p and diag(w) p, and the
        # lower block by their conjugates. Restrict to this small subspace.
        p = self._discrete
        q, _, _ = np.linalg.svd(np.column_stack((p, self._weights * p)), full_matrices=False)
        r = self.rank
        m = q.shape[1]
        us = np.zeros((2 * m, 2 * r), dtype=complex)
        us[:m, :r] = q.conj().T @ p
        us[m:, r:] = us[:m, :r].conj()
        vs = np.zeros((self.sites, 2 * r, 2 * m), dtype=complex)
        vs[:, :r, m:] = -self._discrete_coeff.T[:, :, None] * (p.T @ (self._weights * q.conj()))
        vs[:, r:, :m] = -vs[:, :r, m:].conj()
        small_inverse = np.eye(2 * m) - us @ np.linalg.solve(self._small, vs)
        p_norm = np.maximum(1, np.linalg.svd(small_inverse, compute_uv=False)[:, 0])
        return coupling_bound * p_norm

    def _dense_kernels(self, index):
        p = self._discrete
        e = self._continuum
        weight_row = self._weights.T
        hc = ((e * self._continuum_coeff[:, index]) @ e.T) * weight_row
        hd = ((p * self._discrete_coeff[:, index]) @ p.T) * weight_row
        return hc, hd

    def dense_original(self, index):
        """Return A,h at one site without a dense preconditioner solve."""
        hc, hd = self._dense_kernels(index)
        kernel = hc + hd
        eye = np.eye(self.n, dtype=complex)
        return np.block([[eye, -kernel], [kernel.conj(), eye]]), self.rhs[:, index]

    def dense(self, index):
        """Return A,h,Ad,Ae,he at one site using the full Nyström matrices."""
        hc, hd = self._dense_kernels(index)
        eye = np.eye(self.n, dtype=complex)
        zeros = np.zeros_like(eye)
        dc = np.block([[zeros, -hc], [hc.conj(), zeros]])
        ad = np.block([[eye, -hd], [hd.conj(), eye]])
        identity = np.eye(2 * self.n, dtype=complex)
        h = self.rhs[:, index]
        e_plus_rhs = np.linalg.solve(ad, np.column_stack((dc, self._continuum_rhs[:, index])))
        return ad+dc, h, ad, identity+e_plus_rhs[:, :-1], e_plus_rhs[:, -1]+self._effective_pole_rhs[:, index]
