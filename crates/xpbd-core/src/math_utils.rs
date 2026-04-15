use crate::types::{Real, Vec3};

const EPSILON: Real = 1e-12;

/// Returns a normalized vector, or zero if the input is near-zero length.
pub fn safe_normalize(v: Vec3) -> Vec3 {
    let len = v.norm();
    if len < EPSILON {
        Vec3::zeros()
    } else {
        v / len
    }
}

/// Area of the triangle formed by vertices a, b, c.
pub fn triangle_area(a: Vec3, b: Vec3, c: Vec3) -> Real {
    0.5 * (b - a).cross(&(c - a)).norm()
}

/// Signed volume of the tetrahedron formed by vertices a, b, c, d.
///
/// `V = (1/6) · (b-a) × (c-a) · (d-a)`
pub fn tet_volume(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Real {
    (1.0 / 6.0) * (b - a).cross(&(c - a)).dot(&(d - a))
}
