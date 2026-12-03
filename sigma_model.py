"""Pauli coordinates in the Peskin–Schroeder chiral representation."""

from dataclasses import dataclass

import numpy as np


I2 = np.eye(2, dtype=complex)
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
PAULI_BASIS = np.concatenate(([I2], SIGMA))


def pauli_matrix(scalar, vector):
    return scalar * I2 + np.einsum("i,ijk->jk", vector, SIGMA)


def density_coordinates(spinor):
    rho = np.outer(spinor, spinor.conj())
    scalar = np.trace(rho).real / 2
    vector = np.trace(SIGMA @ rho, axis1=1, axis2=2).real / 2
    return scalar, vector


def pauli_coordinates(matrix):
    """Real coefficients (time, x, y, z) of a Hermitian matrix."""
    return np.einsum("aij,ji->a", PAULI_BASIS, matrix).real / 2


def spin_step(axis, amount, *, rotation=False):
    """Active SL(2,C) step in fixed lab axes; amount is rapidity or radians."""
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("方向须为非零的三维向量")
    generator = pauli_matrix(0, axis / norm)
    half = amount / 2
    if rotation:
        return np.cos(half) * I2 - 1j * np.sin(half) * generator
    return np.cosh(half) * I2 + np.sinh(half) * generator


class LorentzFrame:
    """Ordered spin transform and its induced real action on Pauli coefficients."""

    def __init__(self, right=I2):
        self.right = right
        self.left = np.linalg.inv(right).conj().T
        images = right @ PAULI_BASIS @ right.conj().T
        self.lorentz = np.einsum("aij,bji->ab", PAULI_BASIS, images).real / 2

    def then(self, step):
        product = step @ self.right
        # Large boosts amplify cancellation when extracting the mass or undoing a step.
        if np.vdot(product, product).real / 2 > 1000:
            raise ValueError("累计 γ 超出双精度演示范围（1000），请降低快度")
        return LorentzFrame(product / np.sqrt(np.linalg.det(product)))

    def seed_event(self, lab_time):
        """Inverse Lorentz image of the displayed laboratory event (t,0)."""
        row = self.lorentz[0]
        return lab_time * np.r_[row[0], -row[1:]]

    def observe(self, mass, theta, phi, lab_time):
        # A null momentum has no rest frame. Use a fixed nonzero light-cone seed.
        seed_p = [0., 0., 1. if mass == 0 else 0.]
        seed = plane_wave(mass, seed_p, theta, phi, 0.)
        energy, *momentum = self.lorentz @ np.r_[seed.energy, seed_p]
        phase = np.exp(-1j * energy * lab_time)
        left = phase * (self.left @ seed.left)
        right = phase * (self.right @ seed.right)
        densities, radii = [], []
        for transform, spin in ((self.left, seed.left), (self.right, seed.right)):
            rho = np.outer(spin, spin.conj())
            densities.append(pauli_coordinates(transform @ rho @ transform.conj().T))
            radii.append(np.trace(rho).real / 2)
        residual = dirac_residual(mass, energy, momentum, left, right)
        return PlaneWave(energy, left, right, residual), np.array(momentum), densities, radii

    def back_to_rest(self):
        """Remove the net boost of a massive rest seed, retaining the spin rotation."""
        boost_vector = self.lorentz[1:, 0]
        length = np.linalg.norm(boost_vector)
        if length < 1e-12:
            return self
        return self.then(spin_step(boost_vector, -np.arcsinh(length)))

    def rest_rotation(self):
        """Axis and angle of the SU(2) factor after stripping the final canonical boost."""
        u, _, vh = np.linalg.svd(self.right)
        rotation = u @ vh
        half_sine_axis = -np.einsum("aij,ji->a", SIGMA, rotation).imag / 2
        sine = np.linalg.norm(half_sine_axis)
        angle = 2 * np.arctan2(sine, np.trace(rotation).real / 2)
        return angle, half_sine_axis / sine if sine > 1e-12 else None


@dataclass
class PhaseFlag:
    angle: float
    component: int
    zero: np.ndarray
    direction: np.ndarray


def phase_flag(spinor):
    """A tangent flag making one turn for each 2π change of common phase."""
    length = np.linalg.norm(spinor)
    if length < 1e-14:
        return None
    unit = spinor / length
    component = 0 if abs(unit[0]) > 1e-8 else 1
    angle = np.angle(unit[component])
    reference = unit * np.exp(-1j * angle)
    partner = np.array([-reference[1].conj(), reference[0].conj()])
    # The real and negative imaginary parts are the reference x and y tangent axes.
    tangent = reference.conj() @ SIGMA @ partner
    direction = tangent.real * np.cos(angle) - tangent.imag * np.sin(angle)
    return PhaseFlag(angle, component, tangent.real, direction)


@dataclass
class PlaneWave:
    energy: float
    left: np.ndarray
    right: np.ndarray
    residual: float


def dirac_residual(mass, energy, momentum, left, right):
    s = pauli_matrix(0, momentum)
    return np.linalg.norm(np.r_[(energy * I2 - s) @ right - mass * left,
                                (energy * I2 + s) @ left - mass * right])


def plane_wave(mass, momentum, theta, phi, time):
    """Return the normalized positive-frequency solution at (time, 0). Angles in radians."""
    if mass < 0:
        raise ValueError("质量须为非负值")
    energy = np.hypot(mass, np.linalg.norm(momentum))
    if energy == 0:
        raise ValueError("E = 0 时无法归一化。请增加质量或动量。")
    xi = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
    p_sigma = pauli_matrix(0, momentum)
    base = (energy + mass) * I2
    scale = np.exp(-1j * energy * time) / (2 * np.sqrt(energy * (energy + mass)))
    left = scale * ((base - p_sigma) @ xi)
    right = scale * ((base + p_sigma) @ xi)
    residual = dirac_residual(mass, energy, momentum, left, right)
    return PlaneWave(energy, left, right, residual)


def axis_angle(axis, angle):
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * np.eye(3)[axis]]


def multiply(q, other):
    """Hamilton product of q and one or several quaternions (last axis w,x,y,z)."""
    other = np.asarray(other)
    w, v = q[0], q[1:]
    s, u = other[..., :1], other[..., 1:]
    return np.concatenate((w * s - (u @ v)[..., None],
                           w * u + s * v + np.cross(v, u)), axis=-1)


def su2(q):
    return pauli_matrix(q[0], -1j * q[1:])


def rotate_basis(q):
    """Rows are the Pauli coefficients of U sigma_j U† for j = 1,2,3."""
    unitary = su2(q)
    rotated = unitary @ SIGMA @ unitary.conj().T
    return np.einsum("aij,bji->ab", rotated, SIGMA).real / 2


def stereographic(q):
    """Map the south pole to NaNs so a renderer can break the curve there."""
    denom = 1 + q[..., :1]
    return np.divide(q[..., 1:], denom, out=np.full_like(q[..., 1:], np.nan, dtype=float),
                     where=denom > 1e-12)
