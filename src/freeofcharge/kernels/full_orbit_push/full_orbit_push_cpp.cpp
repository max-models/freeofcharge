// Boris full orbits on a gridded field, without collisions.
//
// The C++ version (CPU); full_orbit_push_numpy.py next to this file documents the arguments.

#include <cmath>
#include <cstdint>

#include "mpiparticles/kernels/boris.hpp"

namespace {

// The cubic B-spline weights of the four nodes around a point.
inline void spline_weights(double t, double w[4]) {
    const double u = 1.0 - t, t2 = t * t, t3 = t2 * t;
    w[0] = u * u * u / 6.0;
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    w[3] = t3 / 6.0;
}

// The 4 x 4 x 4 nodes around a point and their weights.
struct Stencil {
    int64_t first;  // node index of the first of them in the padded grid
    double wr[4], wp[4], wz[4];
};

struct Grid {
    double r0, z0, dr, dphi, dz, period;
    int64_t pad, nr, nz, stride_r, stride_phi;

    Grid(const double* grid, const int64_t* shape)
        : r0(grid[0]), z0(grid[1]), dr(grid[2]), dphi(grid[3]), dz(grid[4]),
          period(grid[5]), pad((int64_t)grid[6]), nr(shape[0]), nz(shape[2]),
          stride_r(shape[4] * shape[5]), stride_phi(shape[5]) {}

    // false off the grid
    bool locate(double r, double x, double y, double z, Stencil& s) const {
        const double fi = (r - r0) / dr, fk = (z - z0) / dz;
        if (!(fi >= 0.0 && fi <= (double)(nr - 1) && fk >= 0.0 && fk <= (double)(nz - 1)))
            return false;
        double phi = std::atan2(y, x);
        phi -= period * std::floor(phi / period);
        const double fj = phi / dphi;
        const double i = std::floor(fi), j = std::floor(fj), k = std::floor(fk);
        spline_weights(fi - i, s.wr);
        spline_weights(fj - j, s.wp);
        spline_weights(fk - k, s.wz);
        s.first = ((int64_t)i + pad - 1) * stride_r + ((int64_t)j + pad - 1) * stride_phi
                  + (int64_t)k + pad - 1;
        return true;
    }

    // `components` interleaved components at the point
    template <int components>
    void interpolate(const double* c, const Stencil& s, double (&value)[components]) const {
        double sum[components] = {};
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                const double wab = s.wr[a] * s.wp[b];
                const double* node =
                    c + components * (s.first + a * stride_r + b * stride_phi);
                for (int k = 0; k < 4; ++k) {
                    const double weight = wab * s.wz[k];
                    for (int q = 0; q < components; ++q)
                        sum[q] += weight * node[components * k + q];
                }
            }
        for (int q = 0; q < components; ++q) value[q] = sum[q];
    }
};

}  // namespace

extern "C" void full_orbit_push(
    double* positions, const int64_t* positions_shape,
    double* velocities, const int64_t* /*velocities_shape*/,
    double* dt, const int64_t* /*dt_shape*/,
    int64_t* steps, const int64_t* /*steps_shape*/,
    double* c, const int64_t* /*c_shape*/,
    double* grid_values, const int64_t* /*grid_shape*/,
    int64_t* shape, const int64_t* /*shape_shape*/,
    double qm, double rho2_stop,
    double* wall, const int64_t* wall_shape,
    double* elapsed, const int64_t* /*elapsed_shape*/,
    int64_t* status, const int64_t* /*status_shape*/) {
    const int64_t n = positions_shape[1];
    const Grid grid(grid_values, shape);
    const bool has_wall = wall_shape[0] > 1;
#pragma omp parallel for schedule(dynamic, 4)
    for (int64_t m = 0; m < n; ++m) {
        double x = positions[m], y = positions[n + m], z = positions[2 * n + m];
        double vx = velocities[m], vy = velocities[n + m], vz = velocities[2 * n + m];
        const double half = 0.5 * dt[m], turn = qm * half;
        int64_t code = 0, done = 0;
        for (; done < steps[m]; ++done) {
            x += half * vx;
            y += half * vy;
            z += half * vz;
            const double r = std::sqrt(x * x + y * y);
            Stencil s;
            if (!grid.locate(r, x, y, z, s)) {
                code = 2;
                break;
            }
            double value[4];  // rho^2, B_R, B_phi, B_Z
            grid.interpolate(c, s, value);
            if (value[0] >= rho2_stop) {
                code = 1;
                break;
            }
            if (has_wall) {
                double distance[1];
                grid.interpolate(wall, s, distance);
                if (distance[0] < 0.0) {
                    code = 3;
                    break;
                }
            }
            const double cos_p = x / r, sin_p = y / r;
            mpiparticles_boris(vx, vy, vz, 0.0, 0.0, 0.0,
                               turn * (cos_p * value[1] - sin_p * value[2]),
                               turn * (sin_p * value[1] + cos_p * value[2]),
                               turn * value[3]);
            x += half * vx;
            y += half * vy;
            z += half * vz;
        }
        positions[m] = x;
        positions[n + m] = y;
        positions[2 * n + m] = z;
        velocities[m] = vx;
        velocities[n + m] = vy;
        velocities[2 * n + m] = vz;
        elapsed[m] = ((double)done + (code ? 0.5 : 0.0)) * dt[m];
        status[m] = code;
    }
}
