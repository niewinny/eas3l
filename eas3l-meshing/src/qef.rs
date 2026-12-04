// Quadratic Error Function solver for finding optimal vertex positions.
// Ported from Python: convert/dual_contouring/qef.py
//
// Solves: argmin_x sum_i (n_i . (x - p_i))^2

/// QEF solver for dual-contouring vertex placement.
pub struct QEFSolver {
    /// A^T A matrix (3x3, symmetric — only upper triangle filled during add()).
    pub ata: [[f64; 3]; 3],
    /// A^T b vector.
    pub atb: [f64; 3],
    /// Accumulated mass point (sum of intersection positions).
    pub mass_point: [f64; 3],
    /// Number of constraints added.
    pub count: usize,
}

impl QEFSolver {
    pub fn new() -> Self {
        Self {
            ata: [[0.0; 3]; 3],
            atb: [0.0; 3],
            mass_point: [0.0; 3],
            count: 0,
        }
    }

    /// Reset the solver for a new vertex.
    pub fn reset(&mut self) {
        self.ata = [[0.0; 3]; 3];
        self.atb = [0.0; 3];
        self.mass_point = [0.0; 3];
        self.count = 0;
    }

    /// Add a surface point constraint.
    ///
    /// `position`: surface intersection point.
    /// `normal`: surface normal (will be normalized internally).
    #[inline]
    pub fn add(&mut self, position: [f64; 3], normal: [f64; 3]) {
        let mag_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        if mag_sq < 1e-20 {
            return;
        }
        let inv_mag = 1.0 / mag_sq.sqrt();
        let nx = normal[0] * inv_mag;
        let ny = normal[1] * inv_mag;
        let nz = normal[2] * inv_mag;

        // ATA symmetric: 6 unique entries (lower triangle filled in solve())
        self.ata[0][0] += nx * nx;
        self.ata[0][1] += nx * ny;
        self.ata[0][2] += nx * nz;
        self.ata[1][1] += ny * ny;
        self.ata[1][2] += ny * nz;
        self.ata[2][2] += nz * nz;

        let d = nx * position[0] + ny * position[1] + nz * position[2];
        self.atb[0] += nx * d;
        self.atb[1] += ny * d;
        self.atb[2] += nz * d;

        self.mass_point[0] += position[0];
        self.mass_point[1] += position[1];
        self.mass_point[2] += position[2];
        self.count += 1;
    }

    /// Solve the QEF and return `(position, error)`.
    ///
    /// `bias_strength`: regularization toward mass point (0.0–1.0).
    pub fn solve(&self, bias_strength: f64) -> ([f64; 3], f64) {
        if self.count == 0 {
            return ([0.0; 3], f64::INFINITY);
        }

        let inv_count = 1.0 / self.count as f64;
        let mp = [
            self.mass_point[0] * inv_count,
            self.mass_point[1] * inv_count,
            self.mass_point[2] * inv_count,
        ];

        // Fill symmetric entries (deferred from add() to save 3 stores per crossing)
        let mut ata = self.ata;
        ata[1][0] = ata[0][1];
        ata[2][0] = ata[0][2];
        ata[2][1] = ata[1][2];

        // Regularized system: ATA_reg = ATA + reg * I, ATb_reg = ATb + reg * mp
        let reg = bias_strength * self.count as f64;
        let mut a = ata;
        let mut b = self.atb;
        for i in 0..3 {
            a[i][i] += reg;
            b[i] += reg * mp[i];
        }

        // Solver chain: Cholesky (fast) → SVD (handles near-degenerate) → Cramer's → mass point
        let position = if let Some(x) = solve_cholesky(a, b) {
            x
        } else if let Some(x) = solve_svd(a, b) {
            x
        } else if let Some(x) = solve_3x3_cramers(a, b) {
            x
        } else {
            mp
        };

        // Compute error: sum of squared residuals (ATA * x - ATb)
        let mut error = 0.0;
        for i in 0..3 {
            let residual =
                ata[i][0] * position[0] + ata[i][1] * position[1] + ata[i][2] * position[2]
                    - self.atb[i];
            error += residual * residual;
        }

        (position, error)
    }
}

impl Default for QEFSolver {
    fn default() -> Self {
        Self::new()
    }
}

/// Solve a 3x3 system using SVD (handles near-degenerate cases).
///
/// Primary solver — truncates singular values below threshold for stability.
fn solve_svd(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let m = nalgebra::Matrix3::new(
        a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2],
    );
    let bv = nalgebra::Vector3::new(b[0], b[1], b[2]);
    let svd = m.svd(true, true);
    svd.solve(&bv, 1e-6).ok().map(|v| [v[0], v[1], v[2]])
}

/// Solve a 3x3 symmetric positive semi-definite system using Cholesky
/// decomposition (LL^T).  ~2x fewer multiplications than Cramer's rule.
///
/// Returns `None` if the matrix is not positive definite (near-singular).
#[inline]
fn solve_cholesky(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    // L = lower triangular: A = L * L^T
    let l00 = a[0][0].sqrt();
    if l00 < 1e-10 {
        return None;
    }
    let inv_l00 = 1.0 / l00;
    let l10 = a[1][0] * inv_l00;
    let val = a[1][1] - l10 * l10;
    if val < 0.0 {
        return None;
    }
    let l11 = val.sqrt();
    if l11 < 1e-10 {
        return None;
    }
    let inv_l11 = 1.0 / l11;
    let l20 = a[2][0] * inv_l00;
    let l21 = (a[2][1] - l20 * l10) * inv_l11;
    let val = a[2][2] - l20 * l20 - l21 * l21;
    if val < 0.0 {
        return None;
    }
    let l22 = val.sqrt();
    if l22 < 1e-10 {
        return None;
    }
    let inv_l22 = 1.0 / l22;

    // Forward substitution: L * y = b
    let y0 = b[0] * inv_l00;
    let y1 = (b[1] - l10 * y0) * inv_l11;
    let y2 = (b[2] - l20 * y0 - l21 * y1) * inv_l22;

    // Back substitution: L^T * x = y
    let x2 = y2 * inv_l22;
    let x1 = (y1 - l21 * x2) * inv_l11;
    let x0 = (y0 - l10 * x1 - l20 * x2) * inv_l00;

    Some([x0, x1, x2])
}

/// Solve a 3x3 linear system `A * x = b` using Cramer's rule.
///
/// Returns `None` if the determinant is near zero (singular).
/// Kept as fallback when Cholesky fails.
fn solve_3x3_cramers(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    // Compute determinant via cofactor expansion along first row
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;

    if det.abs() < 1e-10 {
        return None;
    }

    let inv_det = 1.0 / det;

    // Cofactors of A^T (adjugate rows = cofactor columns)
    let c10 = a[0][2] * a[2][1] - a[0][1] * a[2][2];
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = a[0][1] * a[2][0] - a[0][0] * a[2][1];

    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = a[0][2] * a[1][0] - a[0][0] * a[1][2];
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];

    Some([
        (c00 * b[0] + c10 * b[1] + c20 * b[2]) * inv_det,
        (c01 * b[0] + c11 * b[1] + c21 * b[2]) * inv_det,
        (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv_det,
    ])
}
