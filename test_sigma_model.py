import unittest

import numpy as np
from numpy.testing import assert_allclose

from sigma_model import (I2, SIGMA, LorentzFrame, axis_angle, density_coordinates,
                         multiply, pauli_coordinates, pauli_matrix, phase_flag,
                         plane_wave, rotate_basis, spin_step, stereographic, su2)


class PauliTests(unittest.TestCase):
    def test_off_axis_matrix_and_density_reconstruction(self):
        assert_allclose(pauli_matrix(2, [1, 2, 3]), [[5, 1-2j], [1+2j, -1]])
        state = np.array([1+2j, 3-1j])
        t, v = density_coordinates(state)
        assert_allclose(t, np.linalg.norm(v))
        assert_allclose(pauli_matrix(t, v), np.outer(state, state.conj()))

    def test_on_shell_chiral_hamiltonian(self):
        for m in (0, 0.0001, 1, 2.4):
            for p in ([0.2, -1.1, 0.4], [-2, 0, 0], [0, 0, 3]):
                wave = plane_wave(m, p, 1.3, 0.7, 2)
                state = np.r_[wave.left, wave.right]
                # Hamiltonian in Peskin's (L,R) basis, independent of residual evaluator.
                px, py, pz = p
                s = np.array([[pz, px-1j*py], [px+1j*py, -pz]])
                h = np.block([[-s, m*I2], [m*I2, s]])
                assert_allclose(h @ state, np.linalg.norm([m, *p]) * state, atol=2e-14)
                assert_allclose(np.linalg.norm(state), 1)
                self.assertLess(wave.residual, 2e-14)

    def test_weights_and_massless_limit(self):
        for m, pz in ((1, 0), (1, 1), (0, 1), (0, -1)):
            wave = plane_wave(m, [0, 0, pz], 0, 0, 0)
            for state, sign in ((wave.left, -1), (wave.right, 1)):
                a0, _ = density_coordinates(state)
                self.assertAlmostEqual(a0, (1 + sign * pz/wave.energy) / 4)
        with self.assertRaises(ValueError):
            plane_wave(0, [0, 0, 0], 0, 0, 0)

    def test_density_and_flag_during_time_evolution(self):
        args = (1, [1, 2, 0], 0.6, 1.3)
        start = plane_wave(*args, 0)
        end = plane_wave(*args, 1.1)
        for a, b in ((start.left, end.left), (start.right, end.right)):
            assert_allclose(b, np.exp(-1.1j*end.energy) * a)
            assert_allclose(density_coordinates(a)[1], density_coordinates(b)[1])
            before, after = phase_flag(a), phase_flag(b)
            assert_allclose(before.zero, after.zero, atol=1e-14)
            assert_allclose(np.exp(1j*(after.angle - before.angle)), np.exp(-1.1j*end.energy))

    def test_phase_flag_axes_and_reconstruction(self):
        for state in (np.array([1., 0.]), np.array([0., 1j]),
                      np.array([1e-12j, 1]), np.array([0.3-0.7j, -0.6j])):
            scalar, point = density_coordinates(state)
            normal = point / scalar
            flag = phase_flag(state)
            self.assertIsNotNone(flag)
            assert_allclose(np.dot(normal, flag.direction), 0, atol=1e-14)
            assert_allclose(np.linalg.norm(flag.direction), 1)
            for angle in (np.pi/2, np.pi, 2*np.pi):
                turned = phase_flag(np.exp(1j*angle) * state)
                assert_allclose(turned.zero, flag.zero, atol=1e-14)
                expected = flag.direction*np.cos(angle) + np.cross(normal, flag.direction)*np.sin(angle)
                assert_allclose(turned.direction, expected, atol=1e-14)
            rho = pauli_matrix(scalar, point)
            j = flag.component
            restored = np.exp(1j*flag.angle) * rho[:, j] / np.sqrt(rho[j, j])
            assert_allclose(restored, state, atol=1e-14)
        assert_allclose(phase_flag(np.array([1, 0])).zero, [1, 0, 0])
        self.assertIsNone(phase_flag(np.zeros(2)))

    def test_rotation_order_and_double_cover(self):
        a, b = axis_angle(0, 1.1), axis_angle(1, 0.8)
        assert_allclose(su2(multiply(a, b)), su2(a) @ su2(b))
        self.assertFalse(np.allclose(multiply(a, b), multiply(b, a)))
        assert_allclose(su2(axis_angle(2, 2*np.pi)), -I2, atol=1e-15)
        assert_allclose(su2(axis_angle(2, 4*np.pi)), I2, atol=1e-15)
        assert_allclose(rotate_basis(axis_angle(2, np.pi/2))[0], [0, 1, 0], atol=1e-15)
        assert_allclose(SIGMA[0] @ SIGMA[1], 1j * SIGMA[2])

    def test_stereographic_projection_and_left_action(self):
        q = axis_angle(1, 1.4)
        orbit = multiply(q, np.array([axis_angle(2, t) for t in (0, 1, 2)]))
        pos = stereographic(orbit)
        length2 = np.sum(pos**2, axis=1, keepdims=True)
        back = np.hstack((1-length2, 2*pos)) / (1+length2)
        assert_allclose(back, orbit, atol=1e-15)
        self.assertTrue(np.isnan(stereographic(np.array([-1., 0, 0, 0]))).all())


class LorentzTests(unittest.TestCase):
    def test_two_time_bases_and_ellipsoids(self):
        frame = LorentzFrame().then(spin_step([0, 0, 1], 1))
        c, s, r = np.cosh(1), np.sinh(1), 0.25
        wave, p, densities, radii = frame.observe(1, 0, 0, 0)
        assert_allclose(p, [0, 0, s])
        assert_allclose(wave.energy, c)
        assert_allclose(radii, [r, r])
        for sign, spin_map, density in zip((-1, 1), (frame.left, frame.right), densities):
            assert_allclose(pauli_coordinates(spin_map @ spin_map.conj().T), [c, 0, 0, sign*s])
            assert_allclose(density, r*np.exp(sign)*np.array([1., 0, 0, 1]))
            for n in np.vstack((np.eye(3), -np.eye(3), np.ones(3)/np.sqrt(3))):
                rho = pauli_matrix(r, r*n)
                t, x, y, z = pauli_coordinates(spin_map @ rho @ spin_map.conj().T)
                self.assertAlmostEqual(t*t, x*x + y*y + z*z)
                self.assertAlmostEqual((x*x + y*y)/r**2 + ((z-sign*s*r)/(r*c))**2, 1.)
        assert_allclose(frame.seed_event(1), [c, 0, 0, -s])

    def test_composed_covariance_and_spacetime_phase(self):
        frame = LorentzFrame().then(spin_step([1,2,3], -.7)).then(
            spin_step([-2,0,1], .8, rotation=True)).then(spin_step([0,1,1], .4))
        metric = np.diag([1., -1., -1., -1.])
        assert_allclose(frame.lorentz.T @ metric @ frame.lorentz, metric, atol=2e-14)
        for mass in (0, 1.7):
            lab_t = 1.6
            wave, p, densities, _ = frame.observe(mass, .8, .5, lab_t)
            self.assertLess(wave.residual, 1e-14)
            self.assertAlmostEqual(wave.energy**2 - p@p, mass**2)
            event = frame.seed_event(lab_t)
            seed_phase = mass*event[0] if mass else event[0]-event[3]
            self.assertAlmostEqual(wave.energy*lab_t, seed_phase)
            for density, spin in zip(densities, (wave.left, wave.right)):
                assert_allclose(pauli_matrix(density[0], density[1:]), np.outer(spin, spin.conj()))

    def test_wigner_rotation_survives_return_to_rest(self):
        z = spin_step([0,0,1], 1)
        x = spin_step([1,0,0], 1)
        for first, second, axis_sign in ((z, x, 1), (x, z, -1)):
            frame = LorentzFrame().then(first).then(second)
            omega = 2*np.arctan(np.tanh(.5)**2)
            angle, axis = frame.rest_rotation()
            self.assertAlmostEqual(angle, omega)
            assert_allclose(axis, [0,axis_sign,0], atol=1e-14)
            rest = frame.back_to_rest()
            assert_allclose(rest.right, spin_step([0,axis_sign,0], omega, rotation=True), atol=1e-14)
            wave, p, densities, _ = rest.observe(1,0,0,0)
            assert_allclose(p, np.zeros(3), atol=1e-14)
            assert_allclose(wave.left, wave.right, atol=1e-14)
            assert_allclose(densities[0][1:], .25*np.array([axis_sign*np.sin(omega), 0, np.cos(omega)]))

    def test_spatial_rotation_and_double_cover_on_both_spheres(self):
        for angle in (np.pi/2, 2*np.pi, 4*np.pi):
            frame = LorentzFrame().then(spin_step([0,1,0], angle, rotation=True))
            assert_allclose(frame.lorentz[:,0], [1,0,0,0], atol=1e-14)
            wave, _, densities, _ = frame.observe(1,0,0,0)
            for density, spin in zip(densities, (wave.left, wave.right)):
                assert_allclose(density, .25*np.array([1, np.sin(angle), 0, np.cos(angle)]), atol=1e-14)
                assert_allclose(spin, np.array([np.cos(angle/2), np.sin(angle/2)])/np.sqrt(2), atol=1e-14)


if __name__ == "__main__":
    unittest.main()
